"""Check deployment-aligned WIDER images, transformed labels and worker scheduling."""

from __future__ import annotations

import math
import random
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from blazeface.abi import apply_letterbox_rgb
from PIL import Image
from torch.utils.data import DataLoader
from workloads.training.dataset import WiderFaceLandmarkDataset

__all__: tuple[str, ...] = ("NativeAugmentationTest",)


def _seed_worker(worker_id: int) -> None:
    # Each of the first two three-draw sequences triggers scale jitter.
    random.seed(4 + worker_id)


def _face_width(samples: list[tuple[Any, ...]]) -> float:
    """Transfer only the measurement from the worker, without tensor IPC."""
    target = samples[0][1]
    return float(target[0, 2] - target[0, 0])


class NativeAugmentationTest(unittest.TestCase):
    """Verify the native policy independently of training and validation images.

    Attributes:
        maxDiff: Show complete array comparisons for geometry failures.
    """

    maxDiff = None

    def _dataset(
        self,
        size: int = 100,
        *,
        shape: tuple[int, int] = (80, 100),
        uint8: bool = True,
        labels: str = "20 10 40 30 22 16 0 54 16 0 38 22 0 25 34 0 55 34 0\n2 30 1 5",
    ) -> WiderFaceLandmarkDataset:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        pixels = np.random.default_rng(28).integers(0, 256, (*shape, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(root / "scene.jpg")
        path = root / "label.txt"
        path.write_text("# scene.jpg\n" + labels + "\n", encoding="utf-8")
        return WiderFaceLandmarkDataset(
            path, images_dir=root, input_size=size, native_augmentation=True,
            mosaic_prob=1.0, return_metadata=True, uint8_output=uint8,
        )

    def test_exact_native_rgb_and_transform(self) -> None:
        """Compare a large odd JPEG against full-resolution deployment preprocessing."""
        dataset = self._dataset(640, shape=(1321, 1553), uint8=False)
        dataset.set_mosaic_prob(1)
        self.assertEqual(dataset.mosaic_prob, 0.0)
        self.assertIsNone(dataset.calibration_paths)
        sample = dataset.samples[0]
        with Image.open(sample.image_path) as image:
            expected, tf = apply_letterbox_rgb(np.asarray(image.convert("RGB")), 640, 640)
        with mock.patch("random.random", side_effect=[0.25, 0.5, 0.20]), \
                mock.patch("random.uniform", side_effect=AssertionError):
            image, target, bg_valid, _ = dataset[0]
        self.assertTrue(bg_valid)
        np.testing.assert_array_equal(image.numpy(), expected[0])
        np.testing.assert_allclose(
            target[:, :4], sample.boxes_xyxy * tf.scale + [tf.pad_left, tf.pad_top] * 2
        )

    def test_zoom_in_clips_and_masks_fragments(self) -> None:
        """Check real oversize pixels, clipped boxes, ignored slivers and keypoint validity."""
        dataset = self._dataset(labels=(
            "5 20 40 35 6 22 0 38 22 0 24 28 0 12 45 0 32 45 0\n"
            "0 35 10 15\n0 0 4 3\n8 15 1 20\n98 15 1 20"
        ))
        with mock.patch("random.random", side_effect=[0.249, 0.9]), \
                mock.patch("random.uniform", return_value=1.15) as zoom:
            image, target, _, ignored = dataset[0]
        zoom.assert_called_once_with(0.85, 1.15)
        with Image.open(dataset.samples[0].image_path) as source:
            resized = np.asarray(source.resize((115, 92), Image.Resampling.BILINEAR))
        actual = image.numpy().transpose(1, 2, 0)
        np.testing.assert_array_equal(actual[4:96], resized[:, 8:108])
        self.assertTrue((actual[:4] == 114).all() and (actual[96:] == 114).all())
        np.testing.assert_allclose(target[:, :4], [[0, 27, 43.75, 67.25]])
        np.testing.assert_array_equal(target[0, 14:19], [0, 1, 1, 1, 1])
        np.testing.assert_allclose(target[0, 4:8], [0, 0, 35.7, 29.3])
        np.testing.assert_allclose(ignored, [[0, 44.25, 3.5, 61.5], [1.2, 21.25, 2.35, 44.25]],
                                   atol=1e-5)

    def test_zoom_out_uses_raster_dimensions(self) -> None:
        """Keep labels aligned on both axes despite nonintegral resized dimensions."""
        dataset = self._dataset(shape=(83, 100))
        with mock.patch("random.random", side_effect=[0.0, 0.9]), \
                mock.patch("random.uniform", return_value=0.85):
            image, target, _, ignored = dataset[0]
        self.assertTrue((image[:, :14] == 114).all() and (image[:, :, :7] == 114).all())
        factors = np.array([0.85, 71 / 83] * 2)
        offset = np.array([7, 14] * 2)
        np.testing.assert_allclose(target[:, :4], dataset.samples[0].boxes_xyxy * factors + offset)
        np.testing.assert_allclose(ignored, dataset.samples[0].ignore_boxes_xyxy * factors + offset)

    def test_all_cropped_faces_fall_back_to_native(self) -> None:
        """Do not invent background scenes by removing the last labeled face."""
        dataset = self._dataset(labels="0 35 4 15")
        with mock.patch("random.random", side_effect=[0.1, 0.9]), \
                mock.patch("random.uniform", return_value=1.15):
            _, target, _, ignored = dataset[0]
        np.testing.assert_array_equal(target[:, :4], [[0, 45, 4, 60]])
        self.assertEqual(tuple(ignored.shape), (0, 4))

    def test_mild_photometric_and_flip_only_tail(self) -> None:
        """Disable both jitters while retaining the independent flip and keypoint swap."""
        dataset = self._dataset(uint8=False)
        with mock.patch("random.random", side_effect=[0.9, 0.9, 0.199]), \
                mock.patch("random.uniform", side_effect=[1.05, -0.025]) as draw:
            perturbed, *_ = dataset[0]
        self.assertEqual(draw.call_args_list, [mock.call(0.95, 1.05), mock.call(-0.025, 0.025)])
        dataset.set_native_jitter_enabled(False)
        with mock.patch("random.random", side_effect=[0.5, 0.499]), \
                mock.patch("random.uniform", side_effect=AssertionError):
            native, *_ = dataset[0]
            flipped, target, _, ignored = dataset[0]
        np.testing.assert_allclose(perturbed, np.clip(native.numpy() * 1.05 - 0.025, 0, 1))
        np.testing.assert_array_equal(flipped, native.numpy()[:, :, ::-1])
        np.testing.assert_array_equal(target[0, :8], [40, 20, 80, 50, 46, 26, 78, 26])
        np.testing.assert_array_equal(ignored, [[97, 40, 98, 45]])

    def test_persistent_worker_observes_schedule(self) -> None:
        """Read successive epochs through the same worker after toggling shared state."""
        dataset = self._dataset()
        loader = DataLoader(dataset, batch_size=1, num_workers=1, persistent_workers=True,
                            multiprocessing_context="spawn", worker_init_fn=_seed_worker,
                            collate_fn=_face_width)
        first, = list(loader)
        dataset.set_native_jitter_enabled(False)
        second, = list(loader)
        dataset.set_native_jitter_enabled(True)
        third, = list(loader)
        np.testing.assert_allclose([first, second, third], [35.2, 40, 38.8])
        for epoch in (17, 18, 35, 36, 41, 42, 53, 35, 18):
            dataset.set_native_epoch(epoch)
            worker_width, = list(loader)
            self.assertEqual(worker_width, _face_width([dataset[0]]))

    def test_translated_square_masks_partial_faces(self) -> None:
        """Check source crop, raster interpolation, occluded landmarks and fragments."""
        dataset = self._dataset(labels=(
            "20 10 40 30 22 16 0 54 16 0 38 22 0 25 34 0 55 34 0\n"
            "20 20 6 8\n44 32 1 10\n72 15 10 10"
        ))
        dataset.set_native_epoch(35)
        rng = mock.Mock()
        rng.random.return_value = .5499
        rng.uniform.return_value = math.log(.625)
        rng.randint.side_effect = [25, 10]
        image, boxes, points, valid, ignored, clear = dataset._prepare_sample(0, 100, rng)
        np.testing.assert_array_equal(clear, [[1, 1, 1, 1, 1]])
        self.assertEqual(rng.randint.call_args_list, [mock.call(0, 50), mock.call(0, 30)])
        with Image.open(dataset.samples[0].image_path) as source:
            expected = source.crop((25, 10, 75, 60)).resize((100, 100), Image.Resampling.BILINEAR)
        np.testing.assert_array_equal(image, np.asarray(expected))
        np.testing.assert_allclose(boxes, [[0, 0, 70, 60]])
        np.testing.assert_array_equal(valid, [[0, 1, 1, 1, 1]])
        np.testing.assert_allclose(points[0, :2], [[0, 0], [58, 12]])
        np.testing.assert_allclose(ignored, [[0, 20, 2, 36], [94, 10, 100, 30], [38, 44, 40, 64]])

    def test_square_zoom_out_random_padding(self) -> None:
        """Verify independent offsets and real-pixel clipping for a padded source square."""
        dataset = self._dataset(size=116, labels=(
            "20 10 40 30 22 16 0 54 16 0 38 22 0 25 34 0 55 82 0\n98 73 1 25"
        ))
        dataset.set_native_epoch(0)
        rng = mock.Mock()
        rng.random.return_value = 0.0
        rng.uniform.return_value = math.log(1.45)
        rng.randint.side_effect = [-14, -9]
        image, boxes, points, valid, ignored, clear = dataset._prepare_sample(0, 116, rng)
        np.testing.assert_array_equal(clear, [[1, 1, 1, 1, 1]])
        self.assertEqual(rng.randint.call_args_list, [mock.call(-16, 0), mock.call(-36, 0)])
        with Image.open(dataset.samples[0].image_path) as source:
            expected = np.full((116, 116, 3), 114, dtype=np.uint8)
            expected[9:89, 14:114] = np.asarray(source)
        np.testing.assert_array_equal(image, expected)
        np.testing.assert_allclose(boxes, [[34, 19, 74, 49]])
        np.testing.assert_array_equal(valid, [[1, 1, 1, 1, 0]])
        np.testing.assert_allclose(points[0, [0, 4]], [[36, 25], [0, 0]])
        np.testing.assert_allclose(ignored, [[112, 82, 113, 89]])

    def test_square_retries_empty_crop_then_uses_native(self) -> None:
        """A bounded failed search must never introduce false negative labels."""
        dataset = self._dataset(labels="70 55 20 10")
        dataset.set_native_epoch(0)
        rng = mock.Mock()
        rng.random.return_value = 0.0
        rng.uniform.return_value = math.log(.55)
        rng.randint.return_value = 0
        _, boxes, _, _, ignored, clear = dataset._prepare_sample(0, 100, rng)
        np.testing.assert_array_equal(clear, [[0, 0, 0, 0, 0]])
        self.assertEqual(rng.uniform.call_count, 16)
        np.testing.assert_allclose(boxes, [[70, 65, 90, 75]])
        self.assertEqual(ignored.shape, (0, 4))

    def test_absolute_epoch_controls_crop_and_resume(self) -> None:
        """Replay each phase independently of worker and global RNG state."""
        dataset = self._dataset()
        for epoch in (0, 2, 3, 17, 18, 26, 27, 35, 36, 41, 42, 53):
            dataset.set_native_epoch(epoch)
            rng = mock.Mock()
            rng.random.return_value = .0
            rng.uniform.return_value = 0.
            rng.randint.return_value = 0
            dataset._prepare_sample(0, 100, rng)
            if epoch >= 36:
                rng.uniform.assert_not_called()
                rng.random.assert_not_called()
            else:
                rng.uniform.assert_called_once_with(math.log(.55), math.log(1.45))
            rng.reset_mock()
            rng.random.return_value = .55
            rng.uniform.return_value = 1.20
            _, native, *_ = dataset._prepare_sample(0, 100, rng)
            if epoch < 36:
                rng.uniform.assert_called_once_with(.80, 1.20)
                rng.randint.assert_not_called()
                np.testing.assert_allclose(native, [[14, 14, 62, 50]])
            else:
                rng.uniform.assert_not_called()
                rng.random.assert_not_called()
                np.testing.assert_allclose(native, [[20, 20, 60, 50]])
        dataset.set_native_epoch(18)
        image, target, _, _ = dataset[0]
        dataset.set_native_epoch(53)
        dataset[0]
        dataset.set_native_epoch(18)
        with mock.patch("random.random", side_effect=AssertionError):
            replay, labels, _, _ = dataset[0]
        np.testing.assert_array_equal(replay, image)
        np.testing.assert_array_equal(labels, target)

    def test_balanced_views_end_at_native_adaptation(self) -> None:
        """Exercise both exact mixture boundaries and every chunk transition."""
        dataset = self._dataset()
        for epoch in (0, 2, 3, 17, 18, 26, 27, 35, 36, 41, 42, 53):
            dataset.set_native_epoch(epoch)
            for decision in (0.54999, 0.55):
                with self.subTest(epoch=epoch, decision=decision):
                    rng = mock.Mock()
                    rng.random.return_value = decision
                    rng.uniform.return_value = 0.0 if decision < .55 else 1.15
                    rng.randint.side_effect = [10, 0]
                    _, boxes, *_ = dataset._prepare_sample(0, 100, rng)
                    if epoch >= 36:
                        rng.random.assert_not_called()
                        rng.uniform.assert_not_called()
                        np.testing.assert_allclose(boxes, [[20, 20, 60, 50]])
                    elif decision < .55:
                        rng.uniform.assert_called_once_with(math.log(.55), math.log(1.45))
                        np.testing.assert_allclose(boxes, [[12.5, 12.5, 62.5, 50]])
                    else:
                        rng.uniform.assert_called_once_with(.80, 1.20)
                        rng.randint.assert_not_called()
                        np.testing.assert_allclose(boxes, [[15, 15.5, 61, 50]])

    def test_balanced_replay_after_settling_including_color(self) -> None:
        """Resuming in the middle of the crop phase repeats the entire view."""
        dataset = self._dataset(uint8=False)
        dataset.set_native_epoch(18)
        first = dataset[0]
        for epoch in (36, 41, 42, 53):
            dataset.set_native_epoch(epoch)
            rng = mock.Mock()
            rng.random.return_value = 0.9
            with mock.patch("random.Random", return_value=rng):
                dataset[0]
            rng.random.assert_called_once_with()  # Independent flip only.
            rng.uniform.assert_not_called()
        dataset.set_native_epoch(18)
        second = dataset[0]
        for old, resumed in zip(first, second, strict=True):
            np.testing.assert_array_equal(old, resumed)
