"""Apex export, training semantics, cloud isolation and real planner checks."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import onnx
from safetensors import safe_open
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as functional

from blazeface import CompileTarget, DetectorConfig, compile_detector
from blazeface.compile import load_safetensors_weights
from blazeface.compile.megart_backend import _locate_megart
from blazeface.config import ARCHITECTURE_FIELDS
from blazeface.errors import ConfigurationError
from blazeface.integrations import export_huggingface_bundle
from workloads.detection import RepBlazeDetector
from workloads.training import omni_collate, trainer
from workloads.training.dataset import WiderFaceLandmarkDataset, WiderSample
from workloads.training.distillation import ScaleBalancedDistillationLoss, ScrfdPyramidTeacher
from workloads.training.losses import DetectionAssignments, HeadAssignments, TinyAwareDetectionLoss
from workloads.training.matching import match_sparse
from workloads.training.trainer import TrainConfig, _build_optimizer


class ApexTest(unittest.TestCase):
    """Exercise both detector tiers without reading any training artifacts."""

    def test_locate_megart_replaces_cached_namespace(self):
        sibling = Path(__file__).resolve().parents[2] / "megakernel" / "src" / "megart"
        if not (sibling / "__init__.py").is_file():
            self.skipTest("Sibling megakernel checkout required")
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(sys.modules):
            (Path(root) / "megart" / "runtime").mkdir(parents=True)
            for name in tuple(sys.modules):
                if name == "megart" or name.startswith("megart."):
                    sys.modules.pop(name)
            original_path = sys.path
            with mock.patch.object(sys, "path", [root]):
                namespace = importlib.import_module("megart.runtime")
                sys.path.extend(original_path)
                mod = _locate_megart()
                self.assertTrue(hasattr(mod, "Target"))
                self.assertEqual(Path(mod.__file__).resolve(), sibling / "__init__.py")
                self.assertIsNot(sys.modules.get("megart.runtime"), namespace)

    def test_nano_strict_legacy_and_invalid_heads(self):
        self.assertEqual(DetectorConfig(), DetectorConfig.nano())
        legacy = RepBlazeDetector().state_dict()
        self.assertIn("head3.pred.bias", legacy)
        self.assertTrue(any(name.startswith("head3.stem.") for name in legacy))
        self.assertFalse(any("log_box_scale" in name for name in legacy))
        RepBlazeDetector(DetectorConfig.nano()).load_state_dict(legacy, strict=True)
        for cls_width, reg_width in [(0, 8), (8, 0), (7, 8), (8, -8), (False, 0), (8, 8.0)]:
            with self.assertRaises(ConfigurationError):
                DetectorConfig(head_cls_channels=cls_width, head_reg_channels=reg_width)

    @torch.no_grad()
    def test_fold_scales_and_split_selector(self):
        torch.manual_seed(21)
        model = RepBlazeDetector(DetectorConfig.apex()).eval()
        image = torch.rand(1, 3, 640, 640)
        for branch in ("o2o", "o2m"):
            suffix = "" if branch == "o2o" else "_o2m"
            for level, scale in zip((3, 4, 5), (-3.5, 0.4, -0.25)):
                head = getattr(model, f"head{level}{suffix}")
                self.assertEqual(float(head.log_box_scale), 0.0)
                head.log_box_scale.fill_(scale)
                features = torch.randn(1, 48, 640 >> level, 640 >> level)
                folded = head.export_deploy_head()
                self.assertEqual(len(folded.cls_stem), 2)
                self.assertEqual(len(folded.reg_stem), 2)
                self.assertEqual(tuple(folded.cls_pred.weight.shape), (1, 32, 1, 1))
                self.assertEqual(tuple(folded.reg_pred.weight.shape), (31, 32, 1, 1))
                self.assertLess(float((folded(features) - head(features)).abs().max()), 1e-5)
            outputs = model.forward_train_full(image)
            low, middle, high = getattr(outputs, f"heads_{branch}")
            expected = torch.cat((model.selector(low[:, :16]), model.selector(low[:, 16:]),
                                  middle, functional.interpolate(high, scale_factor=2)), dim=1)
            if branch == "o2o":
                torch.testing.assert_close(expected, model(image))
            deploy = model.export_deploy_model(head_source=branch)
            self.assertEqual(sum(param.numel() for param in deploy.parameters()), 620_280)
            self.assertEqual(deploy.head3.reg_pred.out_channels, 15)
            self.assertEqual(deploy.head3.reg_high.out_channels, 16)
            actual = deploy(image)
            self.assertEqual(tuple(actual.shape), (1, 192, 40, 40))
            self.assertLess(float((expected - actual).abs().max()), 1e-5)

    def test_apex_bundle(self):
        model = RepBlazeDetector(DetectorConfig.apex()).eval()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            export_huggingface_bundle(model, root, export_dual_head=False)
            config = json.loads((root / "config.json").read_text())
            self.assertEqual(config["tier"], "apex")
            self.assertEqual(config["deploy_params"], 620_280)
            weights = root / "model.safetensors"
            with safe_open(weights, framework="pt") as stream:
                for key, width in (("stem_channels", 24), ("neck_channels", 48),
                                   ("stage3_depth", 5), ("head_reg_depth", 2),
                                   ("head_cls_channels", 32), ("head_reg_channels", 32),
                                   ("stage4_depth", 3), ("stage5_depth", 3), ("head_cls_depth", 2)):
                    self.assertEqual(config[key], width)
                    self.assertEqual(stream.metadata()[key], str(width))
            self.assertLess(weights.stat().st_size, 1_260_000)
            self.assertLess((root / "onnx/detector-fp16.onnx").stat().st_size, 1_260_000)
            self.assertLess((root / "onnx/detector.onnx").stat().st_size, 2_520_000)
            restored = RepBlazeDetector(DetectorConfig.apex()).eval().export_deploy_model()
            load_safetensors_weights(restored, weights)
            for name, param in model.export_deploy_model().named_parameters():
                torch.testing.assert_close(restored.get_parameter(name), param.half().float())

    def test_real_persistent_plans(self):
        for tier, count in ((DetectorConfig.nano, 234_080), (DetectorConfig.apex, 620_280)):
            model = RepBlazeDetector(tier(target=CompileTarget.MEGART_CUDA_SM89)).eval()
            self.assertEqual(sum(param.numel() for param in model.export_deploy_model().parameters()), count)
            plan = compile_detector(model).metadata
            self.assertEqual(plan["num_stages"], 1)
            self.assertEqual(plan["spill_hbm_bytes"], 0)
            self.assertGreater(plan["num_tasks"], 0)
            if tier == DetectorConfig.apex:
                self.assertEqual(plan["l2_arena_bytes"], 13_196_800)

    def test_matching_anneals_and_preserves_zero_iou(self):
        criterion = TinyAwareDetectionLoss(tal_topk=1)

        def assign(epoch, overlap):
            return criterion._assign_o2m_sparse(
                1, 2, torch.tensor([0]), torch.tensor([[0, 1]]), torch.ones(1, 2, dtype=torch.bool),
                torch.full((1, 2), overlap), torch.tensor([[1.0, 0.01]]), torch.full((1, 2), 0.5),
                epoch=epoch, gt_scale=torch.tensor([9.0]), c_str=torch.tensor([[32.0, 8.0]]),
            )

        self.assertEqual(assign(1, 0.0)[2].sum(), 0)
        self.assertEqual(assign(5, 0.4)[0].tolist(), [[True, False]])
        self.assertEqual(assign(30, 0.4)[0].tolist(), [[False, True]])
        mask, _, quality = assign(30, 0.0)
        self.assertEqual(mask.tolist(), [[True, False]])
        self.assertEqual(quality.sum(), 0)

    def test_fixed_shape_solver_against_scipy(self):
        generator = torch.Generator().manual_seed(974)
        for count, anchors in ((7, 4), (9, 9), (12, 22)):
            for _ in range(12):
                costs = torch.rand(count, anchors, generator=generator, dtype=torch.float64)
                valid = torch.rand(count, anchors, generator=generator) > 0.65
                ids = torch.arange(anchors).expand_as(costs).masked_fill(~valid, -1)
                expected = costs.masked_fill(~valid, 1e9).numpy()
                rows, cols = linear_sum_assignment(expected)
                optimal = expected[rows, cols]
                selected = match_sparse(ids, costs, torch.zeros(count, dtype=torch.long), 1,
                                        anchors, (anchors,) * 3)
                if torch.cuda.is_available():
                    gpu_selected = match_sparse(
                        ids.cuda(), costs.cuda(), torch.zeros(count, dtype=torch.long, device="cuda"),
                        1, anchors, (anchors,) * 3,
                    )
                    torch.testing.assert_close(gpu_selected.cpu(), selected)
                found = selected[selected >= 0]
                self.assertEqual(len(found), int((optimal < 1e9).sum()))
                self.assertEqual(len(found.unique()), len(found))
                self.assertEqual(len((found % anchors).unique()), len(found))
                self.assertAlmostEqual(float(costs.flatten()[found].sum()), optimal[optimal < 1e9].sum())

    def test_adaptive_expansion_and_pure_o2o_quality(self):
        criterion = TinyAwareDetectionLoss()
        levels = ((32, 32, 8), (16, 16, 16), (8, 8, 32))
        centers, strides, bases = criterion._get_grid(torch.device("cpu"), levels)
        targets = torch.tensor([[120., 120., 132., 132.]]).repeat(131, 1)
        images = torch.tensor([0] * 130 + [2])
        ids, valid = criterion._build_sparse_candidates(targets, levels, bases, centers)
        zeros = torch.zeros_like(ids, dtype=torch.float32)
        args = (3, len(centers), targets, images, ids, valid, zeros, torch.ones_like(zeros),
                torch.full((3, len(centers)), 0.5), torch.zeros(3, len(centers), 4),
                centers, strides, levels, bases)
        mask, owners, quality, unmatched = criterion._match_device_windows(*args, [])
        self.assertEqual(unmatched, 0)
        self.assertEqual(mask.sum(1).tolist(), [130, 0, 1])
        self.assertEqual(owners[mask].sort().values.tolist(), list(range(131)))
        self.assertEqual(quality[2].sum(), 0)
        reference = criterion._assign_o2o_hall_adaptive(*args, epoch=0)
        torch.testing.assert_close(mask, reference[0])
        torch.testing.assert_close(quality, reference[2])

    def test_auxiliary_mask_and_all_auxiliary_fallback(self):
        target = torch.ones(1, 38)
        target[:, :4] = torch.tensor([14, 15, 27, 28])
        target[:, 4:14] = 19.0
        target[:, 29:35] = torch.tensor([0, 1, 0, -1, 0, 0])
        for flags in ([True, False], [False, False]):
            heads = tuple(torch.zeros(2, 32, side, side) for side in (8, 4, 2))
            for head in heads:
                head[:, 1:5] = 1.0
                head[:, [25, 29]] = 1.0
                head.requires_grad_()
            aux = tuple(head.detach().clone().requires_grad_() for head in heads)
            result = TinyAwareDetectionLoss()(heads, None, [target, target], heads_o2m=aux,
                                               bg_valid_flags=flags, epoch=10)
            result.total.backward()
            for branch in (heads, aux):
                grad = sum(head.grad.abs().sum((2, 3)) for head in branch)
                self.assertGreater(grad[0, 0], 0)
                self.assertEqual(bool(grad[1, 0] == 0), flags[0])
                for start, end in ((1, 5), (5, 15), (15, 20), (20, 25), (25, 31), (31, 32)):
                    self.assertGreater(grad[1, start:end].sum(), 0)

    def test_stage_b_effective_learning_rates(self):
        model = RepBlazeDetector(DetectorConfig.apex())
        cfg = TrainConfig("", "", "", stage="b", tier="apex", weight_decay=0.0)
        optimizer = _build_optimizer(model, cfg, torch.device("cpu"))
        params = [model.head3.cls_pred.bias, model.head3.reg_pred.bias, model.head5_o2m.log_box_scale]
        before = [param.detach().clone() for param in params]
        for param in params:
            param.grad = torch.ones_like(param)
        optimizer.step()
        cls, reg, scale = [old - param for old, param in zip(before, params)]
        self.assertFalse(model.head3.cls_pred.bias.requires_grad)
        for delta, rate in ((cls, 0.0), (reg[:19], 0.0), (reg[19:], 2e-3), (scale, 0.0)):
            torch.testing.assert_close(delta, torch.full_like(delta, rate), atol=5e-7, rtol=0)

    def test_stage_b_skips_teacher_and_anchor_but_keeps_adapters(self):
        with tempfile.TemporaryDirectory() as directory:
            teacher_path = Path(directory) / "teacher.onnx"
            teacher_path.touch()
            previous = Path(directory) / "best_stage_a2_ema.pt"
            state = RepBlazeDetector(DetectorConfig.apex(), teacher_channels=56).state_dict()
            torch.save({
                "stage": "a2", "config": {"tier": "apex", "epochs": 54}, "epoch": 54, "deploy_params": 620_280,
                "stage_a2_epochs": 54,
                "curriculum": "apex_620k_e2", "profile": "omni", "assign_epoch_offset": 476,
                "ema": state, "model": state, "quality_calibration_source": "wider_train",
                "quality_calibration": {"flags": 7, "vote_iou_threshold": 0.6,
                                        "coefficients": [0, 1, 0, 0, 0, 0]},
            }, previous)
            config = TrainConfig(directory, directory, directory, stage="b", tier="apex",
                                 input_size=64, epochs=1, batch_size=2, num_workers=0,
                                 max_steps=2, resume_from=str(previous),
                                 eval_interval=-1, device="cpu", scrfd_onnx_path=str(teacher_path))
            image = torch.rand(3, 64, 64)
            auxiliary = (torch.zeros_like(image), torch.empty(0, 38), False, torch.empty(0, 4))
            batches = [omni_collate([auxiliary, auxiliary]),
                       omni_collate([auxiliary, (image, torch.empty(0, 38), True, torch.empty(0, 4))])]
            with mock.patch.object(trainer, "_build_training_loader", return_value=(mock.Mock(), batches, {}, [])), \
                    mock.patch.object(trainer, "ScrfdPyramidTeacher") as factory, \
                    mock.patch.object(trainer, "ScaleBalancedDistillationLoss") as distill, \
                    mock.patch.object(trainer, "consistency_loss") as consistency, \
                    mock.patch.object(trainer, "export_huggingface_bundle"):
                trainer.train_detector(config)
            factory.assert_not_called()
            distill.assert_not_called()
            consistency.assert_not_called()
            saved = torch.load(Path(directory) / "latest_checkpoint.pt", weights_only=True)
            self.assertEqual(saved["deploy_params"], 624_290)
            for key in ("model", "ema", "anchor_ema"):
                for level in range(3):
                    name = f"kd_adapters.{level}.weight"
                    self.assertTrue(torch.equal(saved[key][name], state[name]))
                self.assertIn("perc_head_o2m.pred.weight", saved[key])

    @staticmethod
    def _synthetic_teacher(with_boxes=False):
        nodes, weights, outputs = [], [], []
        for stride, feature, score in zip((8, 16, 32), ("423", "430", "431"), ("441", "464", "487")):
            projection = np.zeros((56, 3, 1, 1), np.float32)
            projection[:, 0] = 1
            classifier = np.zeros((2, 56, 1, 1), np.float32)
            classifier[:, 0, 0, 0] = [-1, 1]
            for name, source, matrix, step in ((feature, "rgb", projection, stride),
                                               (score, feature, classifier, 1)):
                weights.append(onnx.numpy_helper.from_array(matrix, name + "w"))
                nodes.append(onnx.helper.make_node("Conv", [source, name + "w"], [name], strides=[step, step]))
                outputs.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT,
                                                                  [1, len(matrix), 64 // stride, 64 // stride]))
            if with_boxes:
                box = str(int(score) + 2)
                kernel = np.zeros((8, 56, 1, 1), np.float32)
                bias = np.arange(1, 9, dtype=np.float32)
                for value, suffix in ((kernel, "w"), (bias, "b"), (np.array(0.5, np.float32), "s")):
                    weights.append(onnx.numpy_helper.from_array(value, box + suffix))
                nodes.append(onnx.helper.make_node("Conv", [feature, box + "w", box + "b"], [box + "raw"]))
                inputs = [box + "raw", box + "s"]
                nodes.append(onnx.helper.make_node("Mul", inputs[::-1] if stride == 16 else inputs, [box]))
                outputs.append(onnx.helper.make_tensor_value_info(
                    box, onnx.TensorProto.FLOAT, [1, 8, 64 // stride, 64 // stride]))
        rgb = onnx.helper.make_tensor_value_info("rgb", onnx.TensorProto.FLOAT, [1, 3, 64, 64])
        graph = onnx.helper.make_graph(nodes, "teacher", [rgb], outputs, weights)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scrfd.onnx"
            onnx.save(onnx.helper.make_model(graph), path)
            return ScrfdPyramidTeacher(path)

    def test_teacher_anchor_max_then_half_shift(self):
        teacher = self._synthetic_teacher()
        image = torch.rand(1, 3, 64, 64)
        with self.assertRaisesRegex(RuntimeError, "boxes"):
            teacher.forward_with_predictions(image)
        features, scores = teacher.forward_with_scores(image, False)
        shifted, probabilities = teacher.forward_with_scores(image)
        torch.testing.assert_close(shifted, teacher(image))
        for feature, raw, aligned in zip(features, scores, probabilities):
            torch.testing.assert_close(raw, feature[:, :1].abs().sigmoid())
            expected = functional.avg_pool2d(functional.pad(raw, (0, 1, 0, 1), mode="replicate"), 2, 1)
            torch.testing.assert_close(aligned, expected)

    def test_teacher_scaled_winning_boxes_before_alignment(self):
        teacher = self._synthetic_teacher(with_boxes=True)
        image = torch.zeros(2, 3, 64, 64)
        image[0, :, 0, 0] = 0.75
        image[1] = 1 - image[0]
        features, scores, boxes = teacher.forward_with_predictions(image, False)
        shifted, probabilities, aligned = teacher.forward_with_predictions(image)
        torch.testing.assert_close((features, scores), teacher.forward_with_scores(image, False))
        torch.testing.assert_close((shifted, probabilities), teacher.forward_with_scores(image))
        for stride, raw, actual in zip((8, 16, 32), boxes, aligned):
            axis = torch.arange(64 // stride, dtype=torch.float32)
            y, x = torch.meshgrid(axis, axis, indexing="ij")
            winner = (image[:, 0, ::stride, ::stride] > 0.5).float()
            expected = torch.stack((x - 0.5 - 2 * winner, y - 1 - 2 * winner,
                                    x + 1.5 + 2 * winner, y + 2 + 2 * winner), dim=1) * stride
            torch.testing.assert_close(raw, expected)
            padded = functional.pad(expected, (0, 1, 0, 1), mode="replicate")
            torch.testing.assert_close(actual, functional.avg_pool2d(padded, 2, 1))

    def test_positive_ciou_weights_masks_and_dual_head_gradients(self):
        criterion = ScaleBalancedDistillationLoss()
        features = tuple(torch.ones(3, 4, side, side) for side in (8, 4, 2))
        adapters = torch.nn.ModuleList(torch.nn.Identity() for _ in features)
        heads = tuple(torch.zeros(3, 32, side, side) for side in (8, 4, 2))
        aux = tuple(torch.zeros_like(head) for head in heads)
        scores = tuple(torch.full_like(head[:, :1], 0.449) for head in heads)
        boxes = tuple(torch.zeros_like(head[:, 1:5]) for head in heads)
        positive = torch.zeros(3, 84, dtype=torch.bool)
        for b, (stride, base, confidence) in enumerate(((8, 0, 0.45), (16, 64, 0.8), (32, 80, 0.65))):
            positive[b, base] = True
            scores[b][b, 0, 0, 0] = confidence
            boxes[b][b, :, 0, 0] = torch.tensor([4., 4., 28., 28.])
            # More confident but ignored. It must not win the GT association.
            scores[b][b, 0, -1, -1] = 0.95
            boxes[b][b, :, -1, -1] = torch.tensor([0., 0., 32., 32.])
            for branch, half in ((heads, 20.), (aux, 16.)):
                center = stride / 2
                offsets = [center - (16 - half)] * 2 + [16 + half - center] * 2
                branch[b][b, 1:5, 0, 0] = torch.tensor(offsets) / stride
        for head in heads + aux:
            head.requires_grad_()
        matches = [HeadAssignments(positive, positive.long() * 0, positive.float() * q, torch.ones(3))
                   for q in (1.0, 0.64)]
        state = DetectionAssignments(*matches, positive, torch.zeros_like(positive), 0.2)
        targets = [torch.tensor([[0., 0., 32., 32.]]) for _ in range(3)]
        args = (features, features, adapters, heads, targets)
        kwargs = dict(teacher_scores=scores, student_heads_aux=aux, kd_logit_scale=0.4, assignments=state)
        baseline = criterion(*args, **kwargs)
        with mock.patch.object(torch.Tensor, "item", side_effect=AssertionError), \
                mock.patch.object(torch.Tensor, "cpu", side_effect=AssertionError):
            delta = criterion(*args, teacher_boxes=boxes, **kwargs) - baseline
            delta.backward()
        # Concentric squares give pure area-ratio CIoU, weighted by the native peak.
        expected = 0.5 * 0.4 * (1 - ((24 / 40) ** 2 + (24 / 32) ** 2) / 2) * (0.45 + 0.8 + 0.65) / 3
        self.assertAlmostEqual(float(delta.detach()), expected, places=6)
        for branch in (heads, aux):
            for level, head in enumerate(branch):
                gradient = head.grad[:, 1:5]
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertTrue((gradient[level, :, 0, 0].abs() > 0).all())
                self.assertEqual(gradient.count_nonzero(), 4)

    def test_ema_default_and_explicit_decay(self):
        for options, expected_decay in (({}, 0.9988), ({"decay": 0.75}, 0.75)):
            model = torch.nn.Linear(1, 1, bias=False)
            torch.nn.init.zeros_(model.weight)
            ema = trainer.ModelEma(model, **options)
            ema.updates = 599
            torch.nn.init.ones_(model.weight)
            ema.update(model)
            expected = 1 - expected_decay * (1 - math.exp(-1))
            self.assertAlmostEqual(float(ema.ema.weight[0, 0]), expected, places=6)

    def test_zoom_out_schedule_uses_stage_horizon_on_resume(self):
        for epochs, close, epoch, mosaic_off, zoom_off in (
            (224, 28, 195, False, False),
            (224, 28, 196, True, False),
            (224, 28, 208, True, False),
            (224, 28, 209, True, True),
            (60, 20, 54, True, True),
            (60, 7, 52, False, False),
            (60, 7, 53, True, True),
            (60, 0, 59, False, False),
        ):
            with self.subTest(epochs=epochs, close=close, epoch=epoch):
                config = TrainConfig("", "", "", epochs=epochs, close_mosaic_epochs=close,
                                     stop_at_epoch=epoch + 1)
                dataset = mock.Mock(spec=WiderFaceLandmarkDataset)
                trainer._update_wider_augmentation(dataset, config, epoch)
                self.assertEqual(dataset.set_mosaic_prob.call_args_list, [mock.call(0.0)] if mosaic_off else [])
                self.assertEqual(dataset.set_zoom_out_enabled.call_args_list, [mock.call(False)] if zoom_off else [])

    def test_wider_zoom_out_switch(self):
        with mock.patch("workloads.training.dataset.parse_retinaface_label_txt", return_value=[]):
            dataset = WiderFaceLandmarkDataset("unused", input_size=640)
        with mock.patch.object(dataset, "_load_raw", return_value=(None,) * 6), \
                mock.patch.object(dataset, "_letterbox_sample") as letterbox, \
                mock.patch("random.random", return_value=0.9), \
                mock.patch("random.uniform", return_value=1.8) as uniform:
            dataset._prepare_sample(0, 640)
            self.assertEqual(letterbox.call_args.args[-1], 1.8)
            dataset.set_zoom_out_enabled(False)
            dataset._prepare_sample(0, 640)
            self.assertEqual(letterbox.call_args.args[-1], 1.0)
            uniform.assert_called_once_with(1.0, 1.8)
            dataset.set_zoom_out_enabled(True)
            dataset._prepare_sample(0, 640)
            self.assertEqual(letterbox.call_args.args[-1], 1.8)

    def test_dense_and_sniper_masks_and_weights(self):
        criterion = ScaleBalancedDistillationLoss()
        features = tuple(torch.ones(2, 4, side, side) for side in (8, 4, 2))
        adapters = torch.nn.ModuleList(torch.nn.Identity() for _ in features)
        heads = tuple(torch.zeros(2, 32, side, side, requires_grad=True) for side in (8, 4, 2))
        aux = tuple(torch.zeros_like(head, requires_grad=True) for head in heads)
        scores = tuple(torch.full_like(feat[:, :1], 0.05) for feat in features)
        targets = [torch.tensor([[0., 0., 8., 8.]]), torch.empty(0, 4)]
        ignored = [torch.tensor([[56., 56., 64., 64.]]), torch.empty(0, 4)]
        args = (features, features, adapters, heads, targets, [True, False], ignored)
        baseline = criterion(*args)
        with self.assertRaisesRegex(ValueError, "assignments"):
            criterion(*args, teacher_scores=scores, student_heads_aux=aux)
        halo = torch.zeros(2, 84, dtype=torch.bool)
        for base, width in ((0, 8), (64, 4), (80, 2)):
            halo[0, [base, base + 1, base + width, base + width + 1]] = True
        branches = []
        for indices in ([3, 4], [2]):
            mask = torch.zeros_like(halo)
            mask[0, indices] = True
            branches.append(HeadAssignments(mask, mask.long() * 0, mask.float() * 0.1, torch.tensor([1., 0.])))
        valid = torch.ones_like(halo)
        valid[1] = False
        state = DetectionAssignments(*branches, valid, halo, 0.2)
        with mock.patch.object(torch.Tensor, "item", side_effect=AssertionError), \
                mock.patch.object(torch.Tensor, "cpu", side_effect=AssertionError):
            loss = criterion(*args, teacher_scores=scores, student_heads_aux=aux,
                             assignments=state, kd_logit_scale=0.25)
            loss.backward()
        # Of 84 cells, 12 lie in the halo, two more are ignored, three are assigned.
        count = 67
        dense_slope = (0.45 ** 3 + 2 * 0.45 * 0.25 * math.log(2)) / 2
        slope = dense_slope + 0.45 / count
        gain = 1 / (math.sqrt(count) * slope)
        expected = 0.25 * gain * (1 + count * 0.45 ** 2 / 2) * math.log(2)
        self.assertAlmostEqual(float((loss - baseline).detach()), expected, places=5)
        safe = valid & ~halo & ~branches[0].positive & ~branches[1].positive
        safe[0, [63, 79, 83]] = False
        for branch in (heads, aux):
            observed = torch.cat([head.grad[:, 0].flatten(1) for head in branch], 1)
            torch.testing.assert_close(observed, safe.float() * (0.25 * gain * slope / 2))

    def test_wider_sampling_and_negative_crop(self):
        dataset = object.__new__(WiderFaceLandmarkDataset)
        dataset.augment, dataset.input_size = True, 64
        dataset.pad_value = 114
        points = np.zeros((1, 5, 2), np.float32)
        dataset.samples = [WiderSample(Path("unused"), np.array([[0, 0, width, height]], np.float32),
                                       points, np.full((1, 5), valid, np.float32))
                           for width, height, valid in [(10, 24, 1), (32, 32, 0), (8, 18, 0), (32, 32, 1)]]
        self.assertEqual(dataset.sample_weights(), [1.5, 1.5, 1., 1.])
        image = np.zeros((256, 256, 3), np.uint8)
        image[128:, 128:] = 85
        sample = dataset.samples[0]
        raw = (image, sample.boxes_xyxy, points, sample.landmark_valid,
               np.array([[128, 0, 140, 40]], np.float32), np.zeros((1, 5), np.float32))
        with mock.patch.object(dataset, "_load_raw", return_value=raw), mock.patch("random.random", return_value=0):
            with mock.patch("random.randint", side_effect=[128, 0, 0, 128, 128, 0, 128, 128, 128]):
                crop, *annotations = dataset._prepare_sample(0, 64)
                self.assertTrue((crop == 85).all())
                self.assertTrue(all(len(array) == 0 for array in annotations))
            with mock.patch("random.randint", side_effect=[128, 0, 0] * 10) as draws:
                self.assertEqual(len(dataset._prepare_sample(0, 64)[1]), 1)
                self.assertEqual(draws.call_count, 30)

    @staticmethod
    def _orchestration():
        path = Path(__file__).resolve().parents[1] / "artifacts/colab_l4/orchestrate_l4.py"
        remote = types.ModuleType("orchestration")
        remote.__file__ = str(path)
        exec(compile(path.read_text(), str(path), "exec"), vars(remote))
        return remote

    def test_download_retries_ssl_eof(self):
        remote = self._orchestration()
        failure = types.SimpleNamespace(returncode=1, stdout="", stderr="SSLEOFError")
        success = types.SimpleNamespace(returncode=0, stdout="done", stderr="")
        with mock.patch.object(remote.subprocess, "run", side_effect=[failure, success]) as run, \
                mock.patch.object(remote.time, "sleep") as sleep:
            self.assertEqual(remote.run_colab(["download"], check=True, quiet=True), (0, "done"))
            self.assertEqual(run.call_count, 2)
            sleep.assert_called_once_with(2.0)

    def test_download_ssl_eof_exhausts_retries(self):
        remote = self._orchestration()
        failure = types.SimpleNamespace(returncode=1, stdout="", stderr="SSLEOFError")
        with mock.patch.object(remote.subprocess, "run", return_value=failure) as run, \
                mock.patch.object(remote.time, "sleep") as sleep:
            with self.assertRaisesRegex(remote.TransportError, "SSLEOFError"):
                remote.run_colab(["download"], check=True, quiet=True)
            self.assertEqual(run.call_count, 5)
            self.assertEqual(sleep.call_args_list, [mock.call(t) for t in (2.0, 4.0, 8.0, 12.0)])

    def test_l4_only_skips_every_fallback_sweep(self):
        remote = self._orchestration()
        with mock.patch.object(remote, "build_source_tarballs"), \
                mock.patch.object(remote, "local_stage_epoch", return_value=0), \
                mock.patch.object(remote, "teardown_own_session"), \
                mock.patch.object(remote, "run_colab", return_value=(1, "busy")) as cli, \
                mock.patch.object(remote.time, "sleep", side_effect=[None] * 3 + [StopIteration]):
            with self.assertRaises(StopIteration):
                remote.main(["--l4-only", "--l4-priority-every", "2"])
        requests = [call.args[0] for call in cli.call_args_list if call.args[0][0] == "new"]
        self.assertEqual(requests, [["new", "--gpu", "L4", "-s", remote.SESSION]] * 4)

    def test_apex_acceptance_strict_boundaries(self):
        remote = self._orchestration()
        remote.TIER = "apex"
        modes = ("o2m_nms", "o2o_nms", "o2o_nms_free")
        quality = {"coefficients": [0, 1, 0, 0, 0, 1], "vote_iou_threshold": 0.60, "flags": 7}
        reports = {
            "tier": "apex",
            "quality_calibration_source": "wider_train",
            "stage_a_epochs": 224, "stage_a2_epochs": 54, "stage_b_epochs": 60,
            "curriculum": "apex_620k_e2",
            "fixed_640_protocol": {
                "artifact": "o2m/onnx/detector-fp16.onnx", "input_size": 640, "passes": 1,
                "tta": False, "quality_calibration": quality,
                "sha256": hashlib.sha256(b"x").hexdigest(),
            },
            "artifact_sizes": {},
            "megart_cuda": {"compiled": True, "available": True, "num_stages": 1,
                            "spill_hbm_bytes": 0, "gpu_capability": [8, 9], "megart_cuda_ms": 1.0,
                            "relative_l2_vs_pytorch_fp16": 0.01},
            "aflw2000_3d": {
                mode: {"total_images": 1988, "angle_eligible_images": 1965, "euler_mae_deg": 7.49,
                       "yaw_bucket_euler_mae_deg": {"0_30": 1, "30_60": 2, "60_99": 3}}
                for mode in modes
            },
        }
        for resolution in ("wider_fixed_640", "wider_dynamic"):
            reports[resolution] = {
                mode: {"images_evaluated": 3226, "workspace_overflow_total": 0,
                       "nms_free": mode == "o2o_nms_free", "output_overflow_total": 0,
                       "easy_ap": 0.9057, "medium_ap": 0.8723, "hard_ap": 0.7018}
                for mode in modes
            }
        with tempfile.TemporaryDirectory() as directory:
            remote.OUT_ROOT = Path(directory)
            summary = remote.OUT_ROOT / "final_omni32_acceptance.json"
            bundle = remote.OUT_ROOT / "hub_bundle"
            cfg = DetectorConfig.apex_perception()
            for source, folder in (("o2o", bundle), ("o2m", bundle / "o2m")):
                (folder / "onnx").mkdir(parents=True)
                (folder / "config.json").write_text(json.dumps({
                    "tier": "apex", "deploy_params": 624_290, "o2o_capable": source == "o2o",
                    "profile": "omni", "input_width": 640, "input_height": 640,
                    **{key: getattr(cfg, key) for key in ARCHITECTURE_FIELDS},
                    "quality_calibration": quality,
                }))
                reports["artifact_sizes"][source] = {}
                for key, name in (("onnx_fp32_bytes", "onnx/detector.onnx"),
                                  ("onnx_fp16_bytes", "onnx/detector-fp16.onnx"),
                                  ("safetensors_fp16_bytes", "model.safetensors")):
                    reports["artifact_sizes"][source][key] = (folder / name).write_bytes(b"x")
            summary.write_text(json.dumps(reports))
            self.assertTrue(remote.has_verified_final_acceptance())
            config = bundle / "o2m/config.json"
            correct = json.loads(config.read_text())
            for key, old in (("stage3_depth", 4), ("head_reg_depth", 1), ("neck_channels", 40),
                             ("deploy_params", 620_280), ("perception_channels", 0),
                             ("deploy_params", 565_472), ("deploy_params", 493_600)):
                config.write_text(json.dumps({**correct, key: old}))
                self.assertFalse(remote.has_verified_final_acceptance(), key)
            config.write_text(json.dumps(correct))
            reports["wider_fixed_640"]["o2m_nms"]["easy_ap"] = 0.90
            summary.write_text(json.dumps(reports))
            self.assertFalse(remote.has_verified_final_acceptance())
            reports["wider_fixed_640"]["o2m_nms"]["easy_ap"] = 0.91
            fixed = reports["wider_fixed_640"]["o2m_nms"]
            for key, floor in (("easy_ap", 0.9057), ("medium_ap", 0.8723), ("hard_ap", 0.7018)):
                for invalid in (math.nextafter(floor, 0.0), True, 1.01, None):
                    fixed[key] = invalid
                    summary.write_text(json.dumps(reports))
                    self.assertFalse(remote.has_verified_final_acceptance())
                fixed[key] = floor
            for obj, key, invalid in (
                (reports["aflw2000_3d"]["o2m_nms"], "euler_mae_deg", [7.5, None, True, -1, math.nan]),
                (reports["megart_cuda"], "gpu_capability", [[9, 0], [8, 0]]),
                (reports["megart_cuda"], "available", [False]),
                (reports["megart_cuda"], "relative_l2_vs_pytorch_fp16", [0.051, 1., None, math.nan]),
                (reports["fixed_640_protocol"], "tta", [True]),
                (reports["fixed_640_protocol"], "passes", [2]),
                (reports["fixed_640_protocol"], "sha256", ["stale"]),
                (reports, "quality_calibration_source", ["wider_val", None]),
                (reports, "curriculum", ["native", "square_crop", "apex_565k_d3b", None]),
                (reports, "stage_a2_epochs", [72, 108]),
                (reports["megart_cuda"], "spill_hbm_bytes", [1]),
                (reports["megart_cuda"], "num_stages", [2]),
                (quality, "flags", [0, 1, 3, 5]),
            ):
                previous = obj[key]
                for value in invalid:
                    obj[key] = value
                    summary.write_text(json.dumps(reports))
                    self.assertFalse(remote.has_verified_final_acceptance(), (key, value))
                obj[key] = previous
            for key, name, limit in (("onnx_fp32_bytes", "onnx/detector.onnx", 2_520_000),
                                     ("safetensors_fp16_bytes", "model.safetensors", 1_260_000),
                                     ("onnx_fp16_bytes", "onnx/detector-fp16.onnx", 1_260_000)):
                for size in (limit, limit - 1):
                    if key == "onnx_fp16_bytes":
                        reports["fixed_640_protocol"]["sha256"] = hashlib.sha256(bytes(size)).hexdigest()
                    reports["artifact_sizes"]["o2m"][key] = size
                    (bundle / "o2m" / name).write_bytes(bytes(size))
                    summary.write_text(json.dumps(reports))
                    self.assertEqual(remote.has_verified_final_acceptance(), size < limit, key)

    def test_stage_a_horizon_and_mosaic_by_tier(self):
        remote = self._orchestration()
        for tier, horizon, close in (("apex", 224, 28), ("nano", 140, 25)):
            progress = {"stage_a": 0, "stage_a2": 0, "stage_b": 0}
            chunks = []

            def advance(stage, start, stop, total):
                chunks.append((stage, start, stop, total))
                progress["stage_" + stage] = stop
                return True

            with tempfile.TemporaryDirectory() as directory, \
                    mock.patch.object(remote, "STAGE_DIR", Path(directory)), \
                    mock.patch.object(remote, "build_source_tarballs"), \
                    mock.patch.object(remote, "local_stage_epoch", side_effect=progress.get), \
                    mock.patch.object(remote, "REPO_ROOT", Path(directory)), \
                    mock.patch.object(remote, "provision_and_bootstrap", return_value=True), \
                    mock.patch.object(remote, "teardown_own_session"), \
                    mock.patch.object(remote, "has_verified_final_acceptance", return_value=True), \
                    mock.patch.object(remote, "run_stage_chunk_on_vm", side_effect=advance), \
                    mock.patch("builtins.print"):
                self.assertEqual(remote.main(["--tier", tier]), 0)
            self.assertEqual(chunks, [("a", i, i + 14, horizon) for i in range(0, horizon, 14)]
                             + ([("a2", i, i + 18, 54) for i in range(0, 54, 18)] if tier == "apex" else [])
                             + [("b", i, i + 10, 60) for i in range(0, 60, 10)])
            self.assertEqual(remote.STAGE_A_EPOCHS, 140)
            with tempfile.TemporaryDirectory() as directory, \
                    mock.patch.object(remote, "STAGE_DIR", Path(directory)), \
                    mock.patch.object(remote, "TIER", tier), \
                    mock.patch.object(remote, "run_detached_remote_script", return_value=False) as launch:
                remote.run_stage_chunk_on_vm("a", 0, 14, horizon)
                self.assertEqual(launch.call_args.kwargs["sync_stage"], "a")
                script = (Path(directory) / "_remote_chunk_a.py").read_text()
                self.assertIn(f'"--close-mosaic-epochs", "{close}"', script)

    def test_apex_remote_scripts_are_isolated(self):
        remote = self._orchestration()

        def inspect_chunks(args, parser):
            self.assertEqual(remote.OUT_ROOT.name, "train_omni_apex")
            self.assertEqual(remote.SRC_TAR.name, "blazeface_omni32_apex_src.tar.gz")
            for stage, epochs in (("a", 224), ("a2", 54), ("b", 60)):
                self.assertFalse(remote.run_stage_chunk_on_vm(stage, 0, epochs, epochs))
                script = remote.STAGE_DIR / f"_remote_chunk_apex_{stage}.py"
                text = script.read_text()
                compile(text, str(script), "exec")
                self.assertIn('"stage_a_epochs": 224', text)
                self.assertIn('"stage_a2_epochs": 54', text)
                self.assertIn("best_apex_stage_a2_ema.pt", text)
                if stage == "b":
                    self.assertIn('"--lr", "0.002"', text)
                    self.assertIn("cfg = DetectorConfig.apex_perception(", text)
                if stage == "a2":
                    self.assertIn('"--lr", "0.00045"', text)
                    self.assertIn('"--warmup-epochs", "3"', text)
                    self.assertLess(text.index("_discard_stale_apex_a2(Path"), text.index("newest = max"))
                for value in (f"/content/out_apex_{stage}", f"resume_apex_stage_{stage}.pt",
                              "best_apex_stage_a_ema.pt", "--scrfd-onnx-path", '"--tier", "apex"',
                              "final_omni32_apex_bundle.tar.gz", "CompileTarget.MEGART_CUDA_SM89"):
                    self.assertIn(value, text)
            return 0

        with tempfile.TemporaryDirectory() as directory, mock.patch.object(remote, "STAGE_DIR", Path(directory)), \
                mock.patch.object(remote, "_run", inspect_chunks), \
                mock.patch.object(remote, "run_detached_remote_script", return_value=False):
            self.assertEqual(remote.main(["--tier", "apex"]), 0)
            self.assertEqual(remote.TIER, "nano")

    @staticmethod
    def _live_snapshot(stage, horizon, epoch):
        return {
            "stage": stage, "curriculum": "apex_620k_e2", "profile": "omni",
            "optimizer": {}, "assign_epoch_offset": 224, "ema_updates": epoch, "stage_a2_epochs": 54,
            "config": {"tier": "apex", "epochs": horizon}, "epoch": epoch,
            "deploy_params": 620_280 if stage == "a2" else 624_290,
            "model": {"w": 1}, "ema": {"w": 2}, "anchor_ema": {"w": 3},
            "calibration_images": [f"{i}.jpg" for i in range(2560)],
            "quality_calibration": {"flags": 7, "vote_iou_threshold": 0.6, "coefficients": [0, 1, 0, 0, 0, 0]},
            "quality_calibration_source": "wider_train",
        }

    def test_reused_vm_discards_only_old_apex_polish_before_resume(self):
        remote = self._orchestration()
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        out = root / "out_apex_a2"
        out.mkdir()
        old = {"config": {"tier": "apex", "epochs": 16}, "stage": "a2", "epoch": 16}
        fresh = self._live_snapshot("a2", 54, 4)
        previous = root / "best_apex_stage_a_ema.pt"
        previous.write_bytes(b"stage A unchanged")
        uploaded = root / "resume_apex_stage_a2.pt"
        torch.save(fresh, uploaded)
        obsolete = root / "best_apex_stage_a2_ema.pt"
        torch.save(old, obsolete)
        other = root / "other_stage_a2.pt"
        torch.save({"stage": "a2", "config": {"tier": "nano", "epochs": 16}}, other)
        unrelated = root / "notes_stage_a2.pt"
        unrelated.write_bytes(b"unrelated")
        torch.save(old, root / "previous_stage_a2_copy.pt")
        torch.save(old, out / "best_stage_a2_ema.pt")
        torch.save(dict(old, epoch=8), out / "latest_checkpoint.pt")
        (out / "metrics.jsonl").write_text("obsolete")
        remote._discard_stale_apex_a2(root)
        self.assertFalse(out.exists())
        self.assertFalse(obsolete.exists())
        self.assertTrue(other.exists())
        self.assertEqual(unrelated.read_bytes(), b"unrelated")
        self.assertEqual(torch.load(root / "previous_stage_a2_copy.pt", weights_only=True), old)
        self.assertEqual(previous.read_bytes(), b"stage A unchanged")
        self.assertEqual(torch.load(uploaded, weights_only=True), fresh)
        out.mkdir()
        torch.save(fresh, out / "latest_checkpoint.pt")
        torch.save(old, out / "best_stage_a2_ema.pt")
        torch.save(old, uploaded)
        (out / "metrics.jsonl").write_text("current")
        remote._discard_stale_apex_a2(root)
        self.assertFalse(uploaded.exists())
        self.assertFalse((out / "best_stage_a2_ema.pt").exists())
        self.assertEqual((out / "metrics.jsonl").read_text(), "current")
        self.assertEqual(torch.load(out / "latest_checkpoint.pt", weights_only=True), fresh)
        incompatible = dict(old, config={"tier": "apex", "epochs": 40})
        torch.save(incompatible, uploaded)
        with mock.patch("builtins.print"):
            remote._discard_stale_apex_a2(root)
        self.assertFalse(uploaded.exists())
        archived = [torch.load(f, weights_only=True)
                    for f in root.glob(".incompatible_apex_a2_*/resume_apex_stage_a2.pt")]
        self.assertIn(incompatible, archived)
        self.assertEqual((out / "metrics.jsonl").read_text(), "current")

    def test_generated_apex_polish_restart_and_resume_arguments(self):
        remote = self._orchestration()
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with mock.patch.object(remote, "STAGE_DIR", root), mock.patch.object(remote, "TIER", "apex"), \
                mock.patch.object(remote, "PREFIX", "apex_"), \
                mock.patch.object(remote, "run_detached_remote_script", return_value=False):
            remote.run_stage_chunk_on_vm("a2", 0, 18, 54)
        script = (root / "_remote_chunk_apex_a2.py").read_text()
        # Exercise the actual VM selection and argument construction locally,
        # stopping before the subprocess launches any training or evaluation.
        launch = script.split('print("[remote] Running:"')[0].replace("/content", str(root))
        (root / "omni_paths.json").write_text(json.dumps({"train_base": "train", "heldout_base": "pose"}))
        prior = root / "best_apex_stage_a_ema.pt"
        torch.save({"config": {"tier": "apex"}, "stage": "a", "profile": "omni",
                    "epoch": 224, "ema": {"a": 1}}, prior)
        resumed = root / "resume_apex_stage_a2.pt"
        for horizon, params in ((16, None), (20, 376_264), (108, 493_600), (72, 493_600),
                                (72, 376_264), (72, None), (72, 565_472), (108, 565_472),
                                (54, 565_472), (108, 620_280), (54, 620_280)):
            restart = horizon != 54 or params != 620_280
            torch.save(dict(self._live_snapshot("a2", horizon, 8), deploy_params=params), resumed)
            env = {}
            with mock.patch.object(sys, "path", list(sys.path)), mock.patch("subprocess.run"):
                exec(compile(launch, "remote.py", "exec"), env)
            command = env["cmd"]
            self.assertEqual(command[command.index("--resume-from") + 1], str(prior if restart else resumed))
            self.assertEqual("--reset-optimizer" in command, restart)
            self.assertEqual(command[command.index("--epochs") + 1], "54")
            self.assertEqual(command[command.index("--stop-at-epoch") + 1], "18")

    def test_legacy_b_cannot_override_expanded_handoff(self):
        remote = self._orchestration()
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        old = root / "out_apex_b"
        old.mkdir()
        prior = root / "best_apex_stage_a2_ema.pt"
        prior.write_bytes(b"A2 must not be touched by B cleanup")
        obsolete = {"stage": "b", "config": {"tier": "apex", "epochs": 60},
                    "deploy_params": 376_264, "epoch": 51}
        torch.save(obsolete, old / "latest_checkpoint.pt")
        (old / "metrics.jsonl").write_text("old B")
        valid = root / "resume_apex_stage_b.pt"
        torch.save(self._live_snapshot("b", 60, 8), valid)
        with mock.patch("builtins.print"):
            remote._archive_incompatible_stage(root, "b", 60)
        self.assertFalse(old.exists())
        self.assertTrue(valid.exists())
        self.assertEqual(prior.read_bytes(), b"A2 must not be touched by B cleanup")
        archive, = root.glob(".incompatible_apex_b_*")
        self.assertEqual(torch.load(archive / "out_apex_b/latest_checkpoint.pt", weights_only=True),
                         obsolete)
        self.assertEqual((archive / "metrics.jsonl").read_text(), "old B")
