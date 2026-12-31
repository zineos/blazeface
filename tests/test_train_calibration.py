"""Train-only quality fitting, grouping, fail-closed provenance and deployment tests."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from contextlib import closing, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import onnx
import torch
from blazeface import DecodeConfig, DetectorConfig, Executable, Session
from blazeface.compile import load_safetensors_weights
from blazeface.config import QualityCalibration
from blazeface.errors import ConfigurationError, VerificationError
from blazeface.integrations import export_huggingface_bundle
from blazeface.types import PrecisionMode
from PIL import Image
from workloads.detection import RepBlazeDetector
from workloads.evaluation import acceptance
from workloads.evaluation.pose_eval import PoseEvalReport
from workloads.evaluation.widerface import WiderEvalReport
from workloads.training import calibration, trainer
from workloads.training.distillation import SCRFD_PYRAMID_CHANNELS
from workloads.training.protection import epoch_224_checkpoint


class TrainCalibrationTest(unittest.TestCase):
    """Verify the split boundary before the first detector invocation."""

    def setUp(self):
        # Exercise the actual manifest parser and completeness check hermetically.
        names = [f"scene_{i}" for i in range(3226)]
        event = [[[name]] for name in names]
        self.manifest = self.enterContext(
            mock.patch.object(calibration, "loadmat", return_value={"file_list": [[event]]})
        )
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.images = self.root / "train/images"
        self.images.mkdir(parents=True)
        self.labels = self.root / "train/label.txt"
        self.labels.write_text("# a.jpg\n1 2 3 4\n# b.jpg\n")
        for name in ("a.jpg", "b.jpg"):
            (self.images / name).touch()

    def test_train_guard_rejects_split_and_hidden_aliases(self):
        calibration.validate_train_paths(self.images, self.labels)
        self.assertEqual(len(calibration._scenes(self.images, self.labels)), 2)
        validation = self.root / "WIDER_VAL"
        validation.mkdir()
        (validation / "secret.jpg").touch()
        (self.images / "alias.jpg").symlink_to(validation / "secret.jpg")
        for split in ("val", "valid", "VaLidation", "WiderFace_val", "wider-val", "val2017",
                      "AFLW2000-3D", "aflw_2000"):
            with self.subTest(split=split), self.assertRaises(ValueError):
                calibration.validate_train_paths(self.images / split, self.labels)
        for bad_label in ("val.txt", "WIDER_val_annotations.txt", "test.txt"):
            with self.assertRaises(ValueError):
                calibration.validate_train_paths(self.images, self.labels.with_name(bad_label))
        for header in ("../a.jpg", "val/event.jpg", "C:\\WIDER_VAL\\a.jpg", "alias.jpg",
                       "scene_317.jpg", "a.jpg", str(self.images / "b.jpg")):
            self.labels.write_text(f"# a.jpg\n1 2 3 4\n# {header}\n")
            with self.subTest(header=header), self.assertRaises(ValueError), \
                    mock.patch.object(calibration.Image, "open") as read:
                calibration.fit_train_quality_calibration(None, self.images, self.labels, device="cpu")
                read.assert_not_called()

    def test_incomplete_manifest_and_unknown_split_fail_closed(self):
        with mock.patch.object(calibration, "loadmat", return_value={"file_list": []}):
            with self.assertRaisesRegex(ValueError, "exclusion list"):
                calibration.validate_train_paths(self.images, self.labels)
        with self.assertRaisesRegex(ValueError, "explicit train"):
            calibration.validate_train_paths(self.root / "unspecified", self.labels)
        self.manifest.reset_mock()
        calibration.validate_train_paths(self.images, self.labels)
        self.manifest.assert_called_once_with(mock.ANY, variable_names=["file_list"])

    def test_only_reserved_annotations_and_images_enter_fitting(self):
        self.labels.write_text("# a.jpg\ninvalid unreserved coordinates\n# b.jpg\n1 2 3 4\n")
        reserved = frozenset({self.images / "b.jpg"})
        scenes = calibration._scenes(self.images, self.labels, reserved)
        self.assertEqual([p for p, _ in scenes], list(reserved))
        np.testing.assert_array_equal(scenes[0][1], [[1., 2., 4., 6.]])
        # A held-out header still invalidates the entire source manifest.
        for header in ("scene_3225.JPG", "AFLW2000-3D/image00001.jpg"):
            self.labels.write_text(f"# b.jpg\n1 2 3 4\n# {header}\n")
            with self.subTest(header=header), self.assertRaises(ValueError):
                calibration._scenes(self.images, self.labels, reserved)

    def test_all_negatives_duplicates_and_small_true_positives(self):
        truth = np.array([[0, 0, 30, 30], [60, 60, 100, 100]], np.float32)
        boxes = np.array([truth[0], truth[0], truth[1], [1, 1, 7, 7]], np.float32)
        labels, weights = calibration._targets(boxes, truth, 0.5)
        np.testing.assert_array_equal(labels, [1, 0, 1, 0])
        np.testing.assert_allclose(weights, [2 / 3, 1, 1, 1])
        labels, weights = calibration._targets(boxes, truth[:0], 0.5)
        np.testing.assert_array_equal(labels, [0] * 4)
        np.testing.assert_array_equal(weights, [1] * 4)

    def test_grouped_cross_fit_and_constraints(self):
        rng = np.random.default_rng(12)
        groups = [[], [], []]
        for image in range(9):
            x = rng.normal(size=(36, 6))
            x[:, 0] = 1
            x[:, 2] = image
            y = (rng.random(len(x)) < 0.35).astype(float)
            groups[image % 3].append(np.column_stack((x, y, np.ones_like(y))))
        with mock.patch.object(calibration, "minimize", wraps=calibration.minimize) as fit:
            result = calibration._cross_fit(groups).quality
        self.assertEqual(fit.call_count, 3)
        for held, call in enumerate(fit.call_args_list):
            rows = np.concatenate(call.kwargs["args"][0])
            self.assertEqual(len(rows), 6 * 36)
            self.assertEqual(set(rows[:, 2]), {i for i in range(9) if i % 3 != held})
        self.assertEqual(result.flags, 7)
        _, slope, size, capped, uncertainty, agreement = result.coefficients
        self.assertGreater(slope, 0)
        self.assertGreaterEqual(min(size, capped, agreement), 0)
        self.assertLessEqual(uncertainty, 0)
        groups[0][0][0, 4] = np.nan
        with self.assertRaises(ValueError):
            calibration._cross_fit(groups)

    def test_unreserved_bce_has_one_decode_and_no_rank_search(self):
        self.labels.write_text("".join(f"# {name}.jpg\n0 0 30 30\n" for name in "abc"))
        for name in "abc":
            Image.new("RGB", (64, 64)).save(self.images / f"{name}.jpg")
        predict = mock.Mock(return_value=np.empty(0))
        samples = (np.array([[1., 1., 0, 0, 0, 0], [1., 0., 0, 0, 0, 0]]),
                   np.array([[0, 0, 30, 30], [40, 40, 50, 50]]))
        with mock.patch.object(calibration, "_predictor", return_value=nullcontext(predict)) as predictor, \
                mock.patch.object(calibration, "calibration_samples", return_value=samples) as decode, \
                mock.patch.object(calibration, "_rank_pairs", side_effect=AssertionError), \
                mock.patch.object(calibration, "_select_candidate", side_effect=AssertionError), \
                mock.patch.object(calibration, "minimize", wraps=calibration.minimize) as fit:
            result = calibration.fit_train_quality_calibration(
                SimpleNamespace(config=DetectorConfig.apex()), self.images, self.labels, device="cpu",
            )
        self.assertFalse(predictor.call_args.kwargs["serialized"])
        self.assertEqual((predict.call_count, decode.call_count, fit.call_count), (3, 3, 3))
        self.assertTrue(all(call.args[3].quality_calibration is None for call in decode.call_args_list))
        self.assertEqual(result.vote_iou_threshold, .60)

    def test_invalid_descriptors(self):
        for q in ((0, 0, 0, 0, 0, 0), (0, 1, 0, -1, 0, 0), (0, 1, 0, 0, 1, 0),
                  (0, 1, 0, 0, 0, -1), (0, 1, np.inf, 0, 0, 0), (1, 2)):
            with self.assertRaises(ConfigurationError):
                QualityCalibration(q)
        for flags in (True, -1, 8):
            with self.assertRaises(ConfigurationError):
                QualityCalibration(flags=flags)
        with self.assertRaises(ConfigurationError):
            QualityCalibration.from_metadata({})

    def test_best_or_terminal_ema_must_be_epoch_224(self):
        self.assertEqual(trainer.TrainConfig("", "", "", tier="apex").epochs, 224)
        best, last = self.root / "best.pt", self.root / "latest.pt"
        header = {"stage": "a", "config": {"tier": "apex"}, "profile": "omni", "ema": {"a": 1}}
        torch.save(dict(header, epoch=196), best)
        with self.assertRaises(ValueError):
            epoch_224_checkpoint((best, last))
        torch.save(dict(header, epoch=224), last)
        self.assertEqual(epoch_224_checkpoint((best, last)), last)
        torch.save(dict(header, epoch=224), best)
        self.assertEqual(epoch_224_checkpoint((best, last)), best)


class RecalibrateCheckpointTest(unittest.TestCase):
    """Exercise terminal checkpoint validation and transactional replacement."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "terminal.pt"
        self.images = self.root / "train/images"
        self.images.mkdir(parents=True)
        self.names = [f"event/frame_{i}.jpg" for i in range(2560)]
        self.enterContext(mock.patch.object(calibration, "_denylist", return_value={"excluded"}))
        self.quality = QualityCalibration((-.3, .8, .2, .4, -.5, .1), .55)

    def _checkpoint(self, stage="a2", teacher_channels=0):
        factory = DetectorConfig.apex_perception if stage == "b" else DetectorConfig.apex
        state = RepBlazeDetector(factory(), teacher_channels=teacher_channels).state_dict()
        epochs = 54 if stage == "a2" else 60
        return {
            "stage": stage, "profile": "omni", "epoch": epochs,
            "config": {"tier": "apex", "epochs": epochs, "stage": stage, "dataset_root": "unused/val"},
            "ema": state, "model": state, "anchor_ema": state, "calibration_images": self.names,
            "optimizer": {"step": 1200}, "quality_calibration_source": "wider_train",
            "quality_calibration": {"coefficients": (0., 1., 0., 0., 0., 0.), "flags": 7,
                                    "vote_iou_threshold": .65},
        }

    def test_terminal_ema_exact_split_and_atomic_replacement(self):
        for stage, channels in (("a2", SCRFD_PYRAMID_CHANNELS), ("b", 0)):
            checkpoint = self._checkpoint(stage, channels)
            checkpoint.pop("quality_calibration_source")
            checkpoint.pop("quality_calibration")
            checkpoint["model"] = dict(checkpoint["ema"])
            key = "stem.0.conv3.weight"
            checkpoint["model"][key] = torch.zeros_like(checkpoint["ema"][key])
            torch.save(checkpoint, self.path)
            original = self.path.stat().st_ino
            with self.subTest(stage=stage), \
                    mock.patch.object(calibration, "fit_train_quality_calibration", return_value=self.quality) as fit:
                quality = calibration.recalibrate_apex_checkpoint(str(self.path), self.root)
            self.assertEqual(quality, self.quality)
            self.assertNotEqual(original, self.path.stat().st_ino)
            fit.assert_called_once_with(
                mock.ANY, self.images, self.root / "train/label.txt", device="cpu",
                calibration_paths=frozenset(self.images / name for name in self.names),
            )
            model = fit.call_args.args[0]
            self.assertFalse(model.training)
            torch.testing.assert_close(model.state_dict()[key], checkpoint["ema"][key])
            saved = torch.load(self.path, map_location="cpu", weights_only=True)
            self.assertEqual(QualityCalibration.from_metadata(saved.pop("quality_calibration")), self.quality)
            self.assertEqual(saved.pop("quality_calibration_source"), "wider_train")
            self.assertEqual(saved.keys(), checkpoint.keys())
            for field in ("model", "ema", "anchor_ema"):
                torch.testing.assert_close(saved.pop(field), checkpoint.pop(field), rtol=0, atol=0)
            self.assertEqual(saved, checkpoint)

    def test_invalid_checkpoint_or_reservation_fails_before_fitting(self):
        good = self._checkpoint()
        config = good["config"]
        invalid = [
            {"stage": "a"}, {"profile": "core"}, {"epoch": 53}, {"epoch": True},
            {"config": dict(config, tier="nano")}, {"config": dict(config, epochs=54.)},
            {"config": dict(config, stage="b")}, {"config": dict(config, max_steps=1)},
            {"quality_calibration_source": "wider_val"}, {"config": None},
            {"ema": {}}, {"model": None}, {"anchor_ema": {}},
            {"calibration_images": self.names[:-1]}, {"calibration_images": None},
        ]
        for bad_name in (self.names[1], "", None, "../escaped.jpg", "/train/x.jpg", "event/./x.jpg",
                         "val/x.jpg", "event/EXCLUDED.jpg", "AFLW2000-3D/face.jpg", "a\\b.jpg"):
            invalid.append({"calibration_images": [bad_name, *self.names[1:]]})
        with mock.patch.object(calibration, "fit_train_quality_calibration") as fit, \
                mock.patch.object(torch, "save") as save:
            for index, update in enumerate(invalid):
                with self.subTest(case=index), mock.patch.object(torch, "load", return_value=good | update), \
                        self.assertRaises(ValueError):
                    calibration.recalibrate_apex_checkpoint(self.path, self.root)
            fit.assert_not_called()
            save.assert_not_called()

    def test_absent_train_member_rejected_before_inference(self):
        torch.save(self._checkpoint(), self.path)
        original = self.path.read_bytes()
        (self.images / "only.jpg").touch()
        (self.root / "train/label.txt").write_text("# only.jpg\n1 1 2 3\n")
        with mock.patch.object(calibration, "_predictor") as predict, self.assertRaisesRegex(ValueError, "reservation"):
            calibration.recalibrate_apex_checkpoint(self.path, self.root)
        predict.assert_not_called()
        self.assertEqual(original, self.path.read_bytes())

    def test_failed_fit_save_or_replace_leaves_original_intact(self):
        torch.save(self._checkpoint(), self.path)
        original = self.path.read_bytes()
        siblings = set(self.root.iterdir())

        def fail_save(payload, path):
            Path(path).write_bytes(b"interrupted")
            raise OSError("interrupted")

        with mock.patch.object(calibration, "fit_train_quality_calibration", return_value=self.quality) as fit:
            for failure in (mock.patch.object(fit, "side_effect", RuntimeError("fit")),
                            mock.patch.object(torch, "save", side_effect=fail_save),
                            mock.patch.object(Path, "replace", side_effect=OSError("replace"))):
                with failure, self.assertRaises((RuntimeError, OSError)):
                    calibration.recalibrate_apex_checkpoint(self.path, self.root)
                self.assertEqual(self.path.read_bytes(), original)
                self.assertEqual(set(self.root.iterdir()), siblings)


class CalibrationDeploymentTest(unittest.TestCase):
    """Exercise the actual serialized branch and forbid a second graph export."""

    def test_fp16_session_bundle_and_acceptance(self):
        quality = QualityCalibration((0.1, 1.1, 0.2, 0.3, -0.2, 0.3))
        cfg = DetectorConfig.apex(decode=DecodeConfig(quality_calibration=quality))
        model = RepBlazeDetector(cfg).eval()
        with tempfile.TemporaryDirectory() as directory:
            bundle = export_huggingface_bundle(model, directory, config=DetectorConfig.apex())
            for folder in (bundle, bundle / "o2m"):
                metadata = json.loads((folder / "config.json").read_text())
                self.assertEqual(QualityCalibration.from_metadata(metadata["quality_calibration"]), quality)
                self.assertEqual(metadata["deploy_params"], 620_280)
                self.assertEqual(metadata["stage3_depth"], 5)
                self.assertEqual(metadata["head_reg_depth"], 2)
                root = folder == bundle
                path = folder / "onnx/detector-fp16.onnx"
                with closing(Session.from_onnx(path)) as session:
                    self.assertEqual(session.executable.o2o_capable, root)
                    self.assertEqual(session.executable.config.precision, PrecisionMode.FP16)
                    self.assertEqual(session.executable.weight_bytes, 1_240_560)
                    self.assertEqual(session.decode_config.quality_calibration, None if root else quality)
                    if root:
                        self.assertIsNone(session._resolve_decode_config(DecodeConfig(
                            nms_free=True, quality_calibration=quality
                        )).quality_calibration)
                    else:
                        self.assertEqual(session._resolve_decode_config(DecodeConfig(
                            score_threshold=0.02
                        )).quality_calibration, quality)
                        stored = session.executable.save(bundle / "saved")
                        self.assertEqual(Executable.load(stored).config.decode.quality_calibration, quality)
                    packed = session.run_raw(np.zeros((1, 3, 640, 640), np.float32))
                    self.assertEqual(packed.shape, (1, 192, 40, 40))
            restored = RepBlazeDetector(DetectorConfig.apex()).eval().export_deploy_model("o2m")
            load_safetensors_weights(restored, bundle / "o2m/model.safetensors")
            self.assertEqual(restored.config.decode.quality_calibration, quality)
            fixed = WiderEvalReport(0.99, 0.98, 0.97, 1, 0.1)
            pose = PoseEvalReport(**{key: 1 for key in PoseEvalReport.__dataclass_fields__})
            with mock.patch.object(acceptance, "export_huggingface_bundle",
                                   side_effect=AssertionError("re-exported")), \
                    mock.patch.object(acceptance, "evaluate_session_on_widerface", return_value=fixed) as visit, \
                    mock.patch.object(acceptance, "evaluate_deploy_on_widerface_dynamic", return_value=fixed), \
                    mock.patch.object(acceptance, "evaluate_session_on_aflw2000", return_value=pose):
                report = acceptance.evaluate_folded_branches(
                    model, cfg, bundle, bundle, bundle, bundle,
                    device=torch.device("cpu"), max_images=1, bundle_dir=bundle,
                )
            self.assertFalse(report["single_pass_targets_met"])
            self.assertEqual(visit.call_count, 3)
            payload = (bundle / "o2m/onnx/detector-fp16.onnx").read_bytes()
            self.assertEqual(visit.call_args_list[0].args[0].executable.onnx_payload, payload)
            self.assertEqual(report["fixed_640_protocol"]["sha256"], hashlib.sha256(payload).hexdigest())
            graph = onnx.load_model_from_string(payload)
            for prop in graph.metadata_props:
                if prop.key == "precision":
                    prop.value = "fp32"
            with self.assertRaisesRegex(VerificationError, "precision"):
                Session.from_onnx(graph.SerializeToString())
