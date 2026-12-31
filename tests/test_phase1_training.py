"""Regression tests for sparse assignment, image geometry and curriculum state."""

from __future__ import annotations

import ast
import json
import math
import os
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

from blazeface.config import DetectorConfig
from blazeface.types import HeadProfile
from workloads.detection import RepBlazeDetector
from workloads.evaluation import WiderEvalReport
from workloads.training import dataset, losses, trainer


class TrainingTests(unittest.TestCase):
    def test_numeric_scatter_destinations_repo_wide(self):
        # Require every new reduction site to have an explicit numeric allocation.
        root = Path(__file__).resolve().parents[1]
        count = 0
        sources = []
        for folder, dirs, files in os.walk(root):
            dirs[:] = [name for name in dirs if name not in {".venv", "build", ".git", "node_modules"}
                       and Path(folder, name) not in (root / "artifacts", root / "web/model")]
            sources.extend(Path(folder, name) for name in files if name.endswith(".py"))
        for path in sources:
            source = path.read_text(encoding="utf-8")
            if "scatter_" not in source:
                continue
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                    continue
                if node.func.attr not in {"scatter_add_", "scatter_reduce_"}:
                    continue
                count += 1
                receiver = node.func.value
                if isinstance(receiver, ast.Subscript):
                    receiver = receiver.value
                name = ast.unparse(receiver)
                with self.subTest(site=f"{path}:{node.lineno}"):
                    if name == "area" and path.name == "distillation.py":
                        # Function argument, verified at the boundary.
                        self.assertIn("if area.dtype != torch.float32:", source)
                        continue
                    definitions = [
                        n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                        and n.lineno < node.lineno and ast.unparse(n.targets[0]) == name
                    ]
                    self.assertTrue(definitions)
                    init = max(definitions, key=lambda n: n.lineno).value
                    if isinstance(init, ast.ListComp):
                        init = init.elt
                    self.assertIsInstance(init, ast.Call)
                    dtype = next((ast.unparse(k.value) for k in init.keywords if k.arg == "dtype"), "")
                    self.assertIn(dtype, {"torch.long", "torch.int32", "torch.float32"})
        self.assertGreaterEqual(count, 6)

    def test_hall_requires_seven_by_seven_on_all_levels(self):
        loss = losses.TinyAwareDetectionLoss()
        specs = ((32, 32, 8), (16, 16, 16), (8, 8, 32))
        centers, strides, offsets = loss._get_grid(torch.device("cpu"), specs)
        # At most 75 distinct cells through 5x5, and 123 with only two 7x7 grids.
        n = 130
        for span in (8, 80, 200):
            boxes = torch.tensor([[128 - span / 2] * 2 + [128 + span / 2] * 2]).repeat(n, 1)
            idx, valid = loss._build_sparse_candidates(boxes, specs, offsets, centers)
            scores = torch.ones_like(idx, dtype=torch.float32) * 0.5
            mask, ids, _, unmatched = loss._assign_o2o_hall_adaptive(
                1, len(centers), boxes, torch.zeros(n, dtype=torch.long), idx, valid,
                scores, scores, torch.full((1, len(centers)), 0.5),
                torch.zeros(1, len(centers), 4), centers, strides, specs, offsets, epoch=120,
            )
            self.assertEqual(unmatched, 0)
            self.assertEqual(sorted(ids[mask].tolist()), list(range(n)))
            for stride in (8, 16, 32):
                self.assertGreater(int((strides[mask[0]] == stride).sum()), 25)

    def test_bounded_scale_and_positive_intersection(self):
        scale = torch.tensor([[1.0], [32.0], [64.0], [96.0], [160.0], [320.0], [1e5]])
        penalty = losses._scale_preference(scale, torch.tensor([8, 16, 32]))
        for i, span in enumerate(scale.flatten().tolist()):
            for j, (lo, hi) in enumerate(((0, 64), (32, 160), (96, math.inf))):
                expected = min(0.6, 0.15 * math.log(span / min(max(span, lo), hi)) ** 2)
                self.assertAlmostEqual(float(penalty[i, j]), expected, places=6)
        mask = losses.TinyAwareDetectionLoss()._build_background_valid_mask_grid(
            1, torch.device("cpu"), ((2, 2, 8),), torch.tensor([True]),
            torch.tensor([[7.99, 7.99, 8.0, 9.0]]), torch.tensor([0]),
        )
        self.assertEqual(mask.tolist(), [[False, True, False, True]])

    def test_crop_retains_fragments_and_masks_landmarks(self):
        ds = object.__new__(dataset.WiderFaceLandmarkDataset)
        ds.input_size, ds.pad_value = 100, 114
        raw = (np.zeros((100, 100, 3), np.uint8),
               np.array([[20, 20, 60, 60], [0, 0, 54, 54], [5, 35, 25.1, 50]], np.float32),
               np.full((3, 5, 2), 40, np.float32), np.ones((3, 5), np.float32),
               np.zeros((0, 4), np.float32), np.eye(3, 5, dtype=np.float32))
        raw[2][0, 0] = (23, 30)
        with mock.patch.object(dataset.random, "uniform", return_value=0.5), \
             mock.patch.object(dataset.random, "randint", return_value=25):
            crop = ds._random_crop_single(*raw)
        self.assertEqual(crop[1].shape[0], 1)
        self.assertEqual(crop[4].shape[0], 2)
        self.assertEqual(crop[3][0].tolist(), [0, 1, 1, 1, 1])
        np.testing.assert_array_equal(crop[5], raw[5][:1])
        with mock.patch.object(dataset.random, "randint", return_value=0):
            image, boxes, *_ = ds._letterbox_sample(*raw, 100, 1.6)
        np.testing.assert_allclose(boxes[0], raw[1][0] / 1.6)
        self.assertTrue((image[63:] == 114).all())
        ds.augment = True
        with mock.patch.object(ds, "_load_raw", return_value=raw), \
             mock.patch.object(dataset.random, "random", return_value=0.9), \
             mock.patch.object(dataset.random, "uniform", return_value=1.2) as draw:
            ds._prepare_sample(0, 50)
            draw.assert_called_once_with(1.0, 1.5)

    def test_pose_bimodal_quota_and_small_input_cap(self):
        with mock.patch.object(dataset.random, "random", side_effect=[0.299, 0.80, 0.5, 0.5, 0.5]), \
             mock.patch.object(dataset.random, "uniform", side_effect=lambda a, b: (a + b) / 2):
            self.assertIsNone(dataset._sample_pose_span(640))
            self.assertAlmostEqual(dataset._sample_pose_span(640), math.sqrt(48 * 192))
            self.assertEqual(dataset._sample_pose_span(160), 0.90 * 160)
            self.assertEqual(dataset._sample_pose_span(479), (192 + 0.90 * 479) / 2)
            self.assertEqual(dataset._sample_pose_span(480), (192 + 0.90 * 480) / 2)

    def test_pose_portrait_translation_and_stride_phase(self) -> None:
        """Vary both P5 phases with a fixed 320 px face and no padding or flip."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (450, 450)).save(root / "face.jpg")
            path = root / "pose.json"
            path.write_text(json.dumps({"face.jpg": {
                "bbox": [125, 125, 325, 325], "landmarks": [[225] * 68] * 2, "pose": [0, 0, 0],
            }}))
            ds = dataset.Pose300wLpDataset(path, root, uint8_output=True)
            with mock.patch.object(dataset, "_sample_pose_span", return_value=320), \
                 mock.patch.object(dataset.random, "random", return_value=0.9), \
                 mock.patch.object(dataset.random, "randint", side_effect=random.Random(53).randint):
                targets = np.stack([ds[0][1][0].numpy() for _ in range(6)])
        boxes = targets[:, :4]
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        np.testing.assert_allclose(boxes[:, 2:] - boxes[:, :2], 320, atol=1e-4)
        np.testing.assert_allclose(targets[:, 4:6], centers, atol=1e-4)
        self.assertTrue(((boxes >= 0) & (boxes <= 640)).all())
        self.assertTrue((np.ptp(centers, axis=0) > 32).all())
        self.assertTrue((np.ptp(centers % 32, axis=0) > 8).all())

    def test_pose_crop_keeps_fractional_edges(self) -> None:
        """Use inclusive integer bounds and center an oversized face."""
        with mock.patch.object(dataset.random, "randint", side_effect=lambda lo, hi: hi) as draw:
            self.assertEqual(dataset._pose_crop_origin(82.8, 211.2, 450, 180), 82)
            draw.assert_called_once_with(32, 82)
            self.assertEqual(dataset._pose_crop_origin(82, 282, 450, 180), 92)
            self.assertEqual(dataset._pose_crop_origin(82, 282, 450, 480), 0)

    def test_pose_angle_weights_and_clean_geometry(self) -> None:
        """Keep weighting aligned with filtered four-field records and preserve pose validity."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "pose.json"
            meta = {"missing.jpg": {}}
            for i, angles in enumerate(((34.99, 0, 0), (-35, 0, 0), (0, 60, 0), (0, 0, -99))):
                name = f"{i}.jpg"
                Image.new("RGB", (64, 64)).save(root / name)
                meta[name] = {"bbox": [8, 8, 56, 56], "landmarks": [[32] * 68] * 2, "pose": angles}
            path.write_text(json.dumps(meta), encoding="utf-8")
            ds = dataset.Pose300wLpDataset(path, root, input_size=64)
            self.assertEqual(ds.sample_weights(), [1.0, 1.0, round(1.15 * 1.45, 6), round(1.15 * 1.45, 6)])
            self.assertEqual(ds.frontal_vis_flags, [True, True, False, True])
            self.assertTrue(all(len(record) == 4 for record in ds.records))
            with mock.patch.object(dataset.random, "random", return_value=0.7), \
                 mock.patch.object(dataset, "_apply_synthetic_occlusion_and_blur",
                                   wraps=dataset._apply_synthetic_occlusion_and_blur) as corrupt:
                _, target, _, _ = ds[1]
            self.assertEqual(corrupt.call_args.kwargs, {"occlude_prob": 0.12, "blur_prob": 0.08})
            self.assertEqual(float(target[0, 35]), 1.0)
            np.testing.assert_allclose(target[0, 29:35], ds.records[1][3])

    def test_stage_b_clean_and_synthetic_perception(self) -> None:
        """Check both classes, the three-pixel border, and untouched mouth landmarks."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (100, 100)).save(root / "face.jpg")
            points = [(32, 38), (68, 38), (50, 53), (35, 70), (65, 70)]
            labels = root / "label.txt"
            labels.write_text("# face.jpg\n10 10 80 80 " + " ".join(f"{x} {y} 0" for x, y in points))
            wider = dataset.WiderFaceLandmarkDataset(
                labels, images_dir=root, input_size=100, augment=False, stage_b_perception_aug=True,
            )
            landmarks = np.zeros((2, 68))
            for indices, point in zip((slice(36, 42), slice(42, 48), [30], [48], [54]), points):
                landmarks[:, indices] = np.asarray(point)[:, None]
            pose_json = root / "pose.json"
            pose_json.write_text(json.dumps({"face.jpg": {
                "bbox": [10, 10, 90, 90], "landmarks": landmarks.tolist(), "pose": [-35, 30, 50],
            }}))
            pose = dataset.Pose300wLpDataset(pose_json, root, input_size=100)
            for ds in (wider, pose):
                with self.subTest(source=type(ds).__name__), \
                     mock.patch.object(dataset, "_sample_pose_span", return_value=80), \
                     mock.patch.object(dataset, "_sample_pose_angle", return_value=0.0), \
                     mock.patch.object(dataset.random, "choice", return_value="glasses"):
                    with mock.patch.object(dataset.random, "random", return_value=0.9):
                        clean = ds[0][1][0]
                    np.testing.assert_array_equal(clean[19:29], np.ones(10))
                    np.testing.assert_array_equal(clean[36:38], [0, 1])
                    with mock.patch.object(dataset.random, "random", return_value=0.0):
                        corrupt = ds[0][1][0]
                    np.testing.assert_array_equal(corrupt[19:24], [0, 0, 1, 1, 1])
                    np.testing.assert_array_equal(corrupt[24:29], [1, 1, 0, 1, 1])
                    np.testing.assert_array_equal(corrupt[36:38], [1, 1])

    def test_pose_profile_and_canvas_size_masks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = {}
            for i, (yaw, pitch, size) in enumerate(((36, 0, 64), (0, -31, 64), (0, 0, 63))):
                name = f"{i}.jpg"
                Image.new("RGB", (128, 128)).save(root / name)
                meta[name] = {"bbox": [0, 0, size, 80], "landmarks": [[30] * 68] * 2,
                              "pose": [yaw, pitch, 0]}
            meta["2.jpg"]["landmarks"][0][30] = -1
            path = root / "pose.json"
            path.write_text(json.dumps(meta))
            ds = dataset.Pose300wLpDataset(path, root, input_size=64, augment=False)
            for i in (0, 1):
                target = ds[i][1][0]
                np.testing.assert_array_equal(target[24:29], np.zeros(5))
                np.testing.assert_array_equal(target[36:38], [0, 1])
            target = ds[2][1][0]
            np.testing.assert_array_equal(target[24:29], [1, 1, 0, 1, 1])
            self.assertEqual(float(target[37]), 0.0)

    def test_wider_clear_status_size_and_flip(self) -> None:
        """Coordinate validity, clear visibility and sharpness have distinct eligibility."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (128, 128)).save(root / "face.jpg")
            path = root / "label.txt"
            rows = [f"0 0 {size} 60 5 5 0 15 5 0 10 10 0 6 16 0 14 16 0"
                    for size in (23, 24, 39, 40)]
            rows.extend(["0 0 50 60 5 5 0 15 5 1 10 10 -1 -1 16 0 14 16 0", "0 0 50 60"])
            path.write_text("# face.jpg\n" + "\n".join(rows))
            ds = dataset.WiderFaceLandmarkDataset(
                path, images_dir=root, input_size=128, mosaic_prob=0, stage_b_perception_aug=True,
            )
            sample = ds.samples[0]
            np.testing.assert_array_equal(sample.landmark_valid[4], [1, 1, 0, 0, 1])
            np.testing.assert_array_equal(sample.landmark_clear[4], [1, 0, 0, 0, 1])
            with mock.patch.object(dataset.random, "random", side_effect=[0.8, 0.1, 0.1] + [0.9] * 7):
                target = ds[0][1]
            np.testing.assert_array_equal(target[:, 24:29].sum(1), [0, 5, 5, 5, 2, 0])
            np.testing.assert_array_equal(target[4, 24:29], [0, 1, 0, 1, 0])
            np.testing.assert_array_equal(target[:, 37], [0, 0, 0, 1, 0, 0])
            ds.augment = False
            ds.stage_b_perception_aug = False
            target = ds[0][1]
            self.assertFalse(target[:, 24:29].any() or target[:, 37].any())
            ds.stage_b_perception_aug = True
            ds.samples[0] = replace(sample, landmark_clear=None)
            with mock.patch.object(dataset.random, "random", return_value=0.9):
                target = ds[0][1]
            self.assertFalse(target[:, 24:29].any() or target[:, 37].any())

    def test_wider_mosaic_keeps_clear_flags_aligned(self) -> None:
        """Drop a tiny first box per tile without moving its flags onto the remaining face."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "label.txt"
            rows = []
            for i in range(4):
                Image.new("RGB", (100, 100)).save(root / f"{i}.jpg")
                points = " ".join(f"{20 + 10*k} 30 {int(k == i)}" for k in range(5))
                rows.extend([f"# {i}.jpg", "0 0 2 2", f"5 5 90 90 {points}"])
            path.write_text("\n".join(rows))
            ds = dataset.WiderFaceLandmarkDataset(
                path, images_dir=root, input_size=128, mosaic_prob=1.0, stage_b_perception_aug=True,
            )
            with mock.patch.object(dataset.random, "randrange", side_effect=[1, 2, 3]), \
                 mock.patch.object(dataset.random, "random", side_effect=[0.0] + [0.1] * 4 + [0.9] * 7):
                target = ds[0][1]
            np.testing.assert_array_equal(target[:, 24:29], 1 - np.eye(4, 5))
            np.testing.assert_array_equal(target[:, 37], np.zeros(4))

    def test_sampler_mass_and_cuda_loader_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source"
            path.touch()
            cfg = trainer.TrainConfig(tmp, tmp, tmp, stage="b", pose_300w_lp_json=str(path),
                                      pose_300w_lp_dir=tmp, wflw_list_txt=str(path),
                                      wflw_images_dir=tmp, num_workers=2)
            wider, pose, blur = (mock.MagicMock() for _ in range(3))
            wider.__len__.return_value = 7
            pose.__len__.return_value = 3
            blur.__len__.return_value = 5
            with mock.patch.object(trainer, "WiderFaceLandmarkDataset", return_value=wider), \
                 mock.patch.object(trainer, "Pose300wLpDataset", return_value=pose), \
                 mock.patch.object(trainer, "WflwBlurDataset", return_value=blur):
                _, loader, _, _ = trainer._build_training_loader(cfg, torch.device("cuda"))
            weights = loader.sampler.weights
            masses = [float(w.sum() / weights.sum()) for w in weights.split((7, 3, 5))]
            np.testing.assert_allclose(masses, [0.55, 0.25, 0.20], atol=1e-14)
            self.assertTrue(loader.pin_memory and loader.persistent_workers)
            self.assertEqual(loader.prefetch_factor, 4)

    def test_adamw_resume_nchw_into_channels_last(self) -> None:
        """Align restored moments and fresh gradients before the first update."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = trainer.TrainConfig("", "", "", stage="a")
        source = RepBlazeDetector(DetectorConfig()).to(device)
        original = trainer._build_optimizer(source, cfg, device)
        for param in source.parameters():
            if param.requires_grad:
                param.grad = torch.ones_like(param)
        original.step()

        model = RepBlazeDetector(DetectorConfig()).to(device, memory_format=torch.channels_last)
        model.load_state_dict(source.state_dict())
        optimizer = trainer._build_optimizer(model, cfg, device)
        with tempfile.TemporaryFile() as checkpoint:
            torch.save(original.state_dict(), checkpoint)
            checkpoint.seek(0)
            optimizer.load_state_dict(torch.load(checkpoint, weights_only=True))

        weights = [p for p in model.parameters() if p.requires_grad and p.ndim == 4]
        keys = ("exp_avg", "exp_avg_sq")
        self.assertTrue(any(optimizer.state[p]["exp_avg"].stride() != p.stride() for p in weights))
        trainer._align_optimizer_layouts_(optimizer)
        mismatched = set()
        for param in weights:
            for key in keys:
                self.assertEqual(optimizer.state[param][key].stride(), param.stride())
            param.grad = torch.ones_like(param, memory_format=torch.contiguous_format)
            if param.grad.stride() != param.stride():
                mismatched.add(tuple(param.shape[2:]))
        self.assertTrue({(1, 1), (3, 3)} <= mismatched)
        optimizer.step()
        for param in weights:
            state = optimizer.state[param]
            for tensor in (param.grad, state["exp_avg"], state["exp_avg_sq"]):
                self.assertEqual(tensor.stride(), param.stride())
                self.assertEqual(tensor.dtype, param.dtype)
                self.assertEqual(tensor.device, param.device)

    def test_adamw_layered_update_including_decay(self):
        cfg = trainer.TrainConfig("", "", "", stage="b")
        self.assertEqual(cfg.lr, 0.001)
        model = RepBlazeDetector(DetectorConfig(profile=HeadProfile.OMNI), with_dual_o2m=True)
        opt = trainer._build_optimizer(model, cfg, torch.device("cpu"))
        self.assertEqual({g["lr"] for g in opt.param_groups}, {0.0002, 0.001})
        params = [p for n, p in model.named_parameters() if n.startswith("head") and ".pred." in n]
        self.assertEqual(len(params), 12)
        before = [p.detach().clone() for p in params]
        for p in params:
            p.grad = torch.ones_like(p)
        opt.step()
        for old, p in zip(before, params):
            update = 0.001 * (1 + (old * cfg.weight_decay if p.ndim > 1 else torch.zeros_like(old)))
            update[:20] *= 0.2
            torch.testing.assert_close(old - p, update, atol=5e-7, rtol=0)

    def test_final_validation_uncapped_supersedes_best_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "val/images").mkdir(parents=True)
            cfg = trainer.TrainConfig(tmp, tmp, tmp, input_size=64, epochs=3, batch_size=2,
                                      num_workers=0, device="cpu", eval_interval=1)
            batch = dataset.omni_collate([(torch.rand(3, 64, 64), torch.zeros(0, 38))] * 2)
            results = [
                WiderEvalReport(0.8, 0.7, hard, count, 1.0)
                for hard, count in ((0.9, 400), (0.5, 400), (0.4, 3226))
                for _ in range(3 if count == 3226 else 2)
            ]
            with mock.patch.object(trainer, "_build_training_loader", return_value=(mock.Mock(), [batch], {}, [])), \
                 mock.patch.object(trainer, "export_huggingface_bundle"), \
                 mock.patch.object(trainer, "compile_detector") as compile_mock, \
                 mock.patch.object(trainer, "evaluate_session_on_widerface", side_effect=results) as evaluate:
                trainer.train_detector(cfg)
            self.assertEqual([c.kwargs["max_images"] for c in evaluate.call_args_list],
                             [400] * 4 + [None] * 3)
            self.assertEqual(compile_mock.call_args.kwargs["head_source"], "o2m")
            best = torch.load(root / "best_stage_a_ema.pt")
            self.assertEqual(best["epoch"], 3)
            self.assertAlmostEqual(best["best_full_score"], 0.6)
            self.assertAlmostEqual(best["best_subset_score"], 0.9)
            self.assertEqual(torch.load(root / "latest_checkpoint.pt")["epoch"], 3)

    def test_nonfinite_loss_fails_at_first_telemetry_and_epoch_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = trainer.TrainConfig(tmp, tmp, tmp, input_size=64, epochs=1, batch_size=2,
                                      num_workers=0, device="cpu", eval_interval=-1)
            good = dataset.omni_collate([(torch.rand(3, 64, 64), torch.zeros(0, 38))] * 2)
            bad = replace(good, images=torch.full_like(good.images, torch.nan))
            for batches in ([bad], [good, bad]):
                with mock.patch.object(trainer, "_build_training_loader",
                                       return_value=(mock.Mock(), batches, {}, [])):
                    with self.assertRaisesRegex(RuntimeError, f"Non-finite training loss detected at epoch=1 global_step={len(batches)}"):
                        trainer.train_detector(cfg)
            self.assertFalse((Path(tmp) / "latest_checkpoint.pt").exists())

    def test_best_ema_handoff_and_resumed_assignment_age(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = trainer.TrainConfig(tmp, tmp, str(root / "a"), input_size=64, epochs=1,
                                      batch_size=2, num_workers=0, device="cpu", eval_interval=-1)
            batch = dataset.omni_collate([(torch.rand(3, 64, 64), torch.zeros(0, 38))] * 2)
            loader = (mock.Mock(), [batch], {}, [])
            epochs, initial = [], []
            original = trainer.TinyAwareDetectionLoss.forward
            def capture(module, *args, **kwargs):
                epochs.append(kwargs["epoch"])
                return original(module, *args, **kwargs)
            def observe(module, *args):
                initial.append(module.head3.pred.bias.detach().clone())
            forward = RepBlazeDetector.forward_train_full
            def train_forward(module, images):
                observe(module)
                return forward(module, images)
            with mock.patch.object(trainer, "_build_training_loader", return_value=loader), \
                 mock.patch.object(trainer, "export_huggingface_bundle"), \
                 mock.patch.object(trainer.TinyAwareDetectionLoss, "forward", capture), \
                 mock.patch.object(RepBlazeDetector, "forward_train_full", train_forward):
                trainer.train_detector(cfg)
                best = root / "a/best_stage_a_ema.pt"
                a = torch.load(best, map_location="cpu")
                self.assertIn("optimizer", a)
                self.assertIn("head3_o2m.pred.bias", a["ema"])
                a.update(epoch=119, best_full_hard_ap=0.8, best_subset_hard_ap=0.9)
                a["model"]["head3.pred.bias"].add_(1)
                torch.save(a, best)
                b = replace(cfg, stage="b", output_dir=str(root / "b"), resume_from=str(best),
                            lr=0.001, reset_optimizer=True, epochs=2, stop_at_epoch=1)
                trainer.train_detector(b)
                latest = root / "b/latest_checkpoint.pt"
                ckpt = torch.load(latest, map_location="cpu")
                self.assertTrue(torch.equal(initial[1], a["ema"]["head3.pred.bias"]))
                self.assertEqual(ckpt["ema_updates"], 1)
                self.assertEqual((ckpt["best_full_hard_ap"], ckpt["best_subset_hard_ap"]), (-1, -1))
                trainer.train_detector(replace(b, resume_from=str(latest), reset_optimizer=False,
                                               stop_at_epoch=2))
                self.assertEqual(torch.load(latest, map_location="cpu")["ema_updates"], 2)
                self.assertEqual(epochs, [0, 119, 120])
