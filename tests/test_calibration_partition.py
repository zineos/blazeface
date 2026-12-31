"""A2 split quotas, exclusion of aliases and loader boundaries."""

from __future__ import annotations

import io
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image
import torch
from workloads.training import WiderSample, trainer
from workloads.training.partition import calibration_holdout


class CalibrationPartitionTest(unittest.TestCase):
    """Exercise image grouping without relying on an installed dataset."""

    def test_exact_and_order_independent_stratification(self) -> None:
        count = 12_876
        samples = []
        for index in range(count):
            path = Path(f"event-{index % 4}") / f"{index}.jpg"
            side = (10, 32, 48)[(index // 4) % 3]
            box = np.array([[0, 0, side, side]], np.float32)
            samples.append(WiderSample(path, box, np.zeros((1, 5, 2)), np.zeros((1, 5))))
        with mock.patch.object(Path, "read_bytes", lambda p: p.name.encode()), \
                mock.patch("workloads.training.partition.Image.open") as image:
            image.return_value.__enter__.return_value.size = (640, 480)
            held = calibration_holdout(samples)
            self.assertEqual(held, calibration_holdout(samples[::-1]))
        self.assertEqual(len(held), 2560)
        sizes = Counter((s.image_path.parent, int(s.boxes_xyxy[0, 2]))
                        for s in samples if s.image_path in held)
        self.assertEqual(len(sizes), 12)
        self.assertLessEqual(max(sizes.values()) - min(sizes.values()), 1)

    def test_real_loader_split_guard_and_small_fixtures(self) -> None:
        self.enterContext(mock.patch.object(trainer.calibration, "_denylist", return_value={"synthetic_holdout"}))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        train = root / "train"
        images = train / "images"
        images.mkdir(parents=True)
        labels = []
        for idx in range(512):
            name = f"{idx}.png"
            labels.append(f"# {name}\n1 1 5 6\n")
            # Two byte-identical images with different names and inodes.
            color = max(0, idx - 1)
            Image.new("RGB", (12, 16), (color // 256, color % 256, 0)).save(images / name)
        (train / "label.txt").write_text("".join(labels))
        cfg = trainer.TrainConfig(str(root), "", "", stage="a2", tier="apex",
                                  num_workers=0, batch_size=64)
        ds, loader, counts, paths = trainer._build_training_loader(cfg, torch.device("cpu"))
        self.assertIs(loader.dataset, ds)
        self.assertEqual(counts, {"wider_train": 410, "wider_calibration": 102})
        self.assertEqual(len(paths), len(ds))
        self.assertTrue(ds.calibration_paths.isdisjoint(paths))
        self.assertEqual(len(set(paths) | ds.calibration_paths), len(labels))
        self.assertTrue({images / "0.png", images / "1.png"}.issubset(paths))
        self.assertTrue(ds.native_augmentation)
        # Limiting optimization steps must never return reserved scenes to training.
        capped, _, capped_counts, capped_paths = trainer._build_training_loader(
            replace(cfg, max_steps=1), torch.device("cpu")
        )
        self.assertEqual(capped.calibration_paths, ds.calibration_paths)
        self.assertEqual(capped_counts, counts)
        self.assertEqual(capped_paths, paths)
        small, _, counts, paths = trainer._build_training_loader(
            replace(cfg, max_wider_samples=511), torch.device("cpu")
        )
        self.assertIsNone(small.calibration_paths)
        self.assertNotIn("wider_calibration", counts)
        self.assertEqual(len(paths), len(small))
        with mock.patch.object(trainer.calibration, "_denylist", return_value={"511"}), \
                mock.patch.object(trainer, "calibration_holdout") as split:
            with self.assertRaisesRegex(ValueError, "validation filename"):
                trainer._build_training_loader(cfg, torch.device("cpu"))
            split.assert_not_called()

    def test_unreservable_duplicate_corpus_rejected(self) -> None:
        jpeg = io.BytesIO()
        Image.new("RGB", (16, 16)).save(jpeg, "JPEG")
        samples = [WiderSample(Path(f"{index}.jpg"), np.array([[1, 2, 4, 6]]),
                               np.zeros((1, 5, 2)), np.zeros((1, 5))) for index in range(512)]
        with mock.patch.object(Path, "read_bytes", return_value=jpeg.getvalue()):
            with self.assertRaisesRegex(ValueError, "unique"):
                calibration_holdout(samples)
