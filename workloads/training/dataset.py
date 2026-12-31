"""Multi-source masked Omni-32 datasets (WIDER-5pt, 300W-LP pose, deduplicated WFLW blur)."""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import ConcatDataset, Dataset
from workloads.training.losses import OMNI_TARGET_COLUMNS
from workloads.training.rotation import (
    euler_ypr_deg_to_rot6d,
    pose_sample_weight,
    rotate_pose_sample_in_plane,
)

__all__: tuple[str, ...] = (
    "OmniBatch",
    "Pose300wLpDataset",
    "WflwBlurDataset",
    "WiderFaceLandmarkDataset",
    "WiderSample",
    "compute_image_dhash64",
    "deduplicate_against_wider_val",
    "euler_ypr_deg_to_rot6d",
    "omni_collate",
    "parse_retinaface_label_txt",
    "widerface_collate",
)


def _flip_rot6d_horizontal(rot6d: np.ndarray) -> np.ndarray:
    """Apply `S_x R S_x` with `S_x = diag(-1, 1, 1)` to `[N, 6]` 6D rotation targets."""
    signs = np.asarray([1.0, -1.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float32)
    return rot6d * signs[np.newaxis, :]


def compute_image_dhash64(image_path: Path) -> int:
    """Compute a 64-bit horizontal gradient perceptual hash (`dHash`) for deduplication.

    Args:
        image_path: Path to image file on disk.

    Returns:
        Unsigned 64-bit integer perceptual hash.
    """
    with Image.open(image_path) as im:
        gray = np.asarray(
            im.convert("L").resize((9, 8), resample=Image.Resampling.BILINEAR),
            dtype=np.int16,
        )
    diff = gray[:, 1:] > gray[:, :-1]
    bits = diff.reshape(-1)
    hval = 0
    for idx, b in enumerate(bits):
        if bool(b):
            hval |= 1 << idx
    return hval


def _extract_wider_stem(image_path: Path) -> str:
    """Extract embedded WIDER FACE stem from raw or PFLD-cropped (`<idx>_<wider_stem>_<aug>`) names."""
    stem = image_path.stem
    matched = re.match(r"^\d+_(\d+_.+)_\d+$", stem)
    return matched.group(1) if matched is not None else stem


def deduplicate_against_wider_val(
    candidate_paths: list[Path],
    wider_val_images_dir: str | Path,
    *,
    max_hamming_distance: int = 4,
) -> tuple[list[Path], int]:
    """Filter candidate auxiliary images against `WIDER FACE val` via stem, SHA-256, and dHash.

    Args:
        candidate_paths: List of candidate training image paths (e.g., from WFLW).
        wider_val_images_dir: Root directory of `WIDER FACE val/images`.
        max_hamming_distance: Maximum dHash Hamming distance treated as near-duplicate (`4`).

    Returns:
        Tuple `(kept_paths, removed_duplicate_count)`.

    Raises:
        ValueError: If `wider_val_images_dir` is missing or contains zero `.jpg` images.
    """
    val_root = Path(wider_val_images_dir)
    if not val_root.is_dir():
        raise ValueError(f"WIDER FACE val directory does not exist: {val_root}")
    val_files = sorted(val_root.rglob("*.jpg"))
    if not val_files:
        raise ValueError(f"WIDER FACE val directory contains zero .jpg images: {val_root}")

    val_stems: set[str] = set()
    val_sha: set[str] = set()
    val_dhashes: list[int] = []
    for p in val_files:
        val_stems.add(p.stem)
        val_sha.add(hashlib.sha256(p.read_bytes()).hexdigest())
        try:
            val_dhashes.append(compute_image_dhash64(p))
        except OSError:
            continue

    kept: list[Path] = []
    removed = 0
    for cand in candidate_paths:
        if not cand.is_file():
            continue
        if cand.stem in val_stems or _extract_wider_stem(cand) in val_stems:
            removed += 1
            continue
        sha = hashlib.sha256(cand.read_bytes()).hexdigest()
        if sha in val_sha:
            removed += 1
            continue
        try:
            dh = compute_image_dhash64(cand)
        except OSError:
            removed += 1
            continue
        is_dup = any((dh ^ vdh).bit_count() <= max_hamming_distance for vdh in val_dhashes)
        if is_dup:
            removed += 1
        else:
            kept.append(cand)
    return kept, removed


@dataclass(frozen=True, slots=True)
class WiderSample:
    """Parsed annotations for a single WIDER FACE training image.

    Attributes:
        image_path: Absolute path to JPEG image on disk.
        boxes_xyxy: `float32[N, 4]` bounding boxes `(x1, y1, x2, y2)`.
        landmarks: `float32[N, 5, 2]` five facial keypoints in pixels.
        landmark_valid: `float32[N, 5]` per-keypoint coordinate validity mask `{0.0, 1.0}`.
        ignore_boxes_xyxy: `float32[K, 4]` sub-pixel/invalid boxes masked from negative loss.
        landmark_clear: `float32[N, 5]` clear landmarks, or None if status is unknown.
    """

    image_path: Path
    boxes_xyxy: np.ndarray
    landmarks: np.ndarray
    landmark_valid: np.ndarray
    ignore_boxes_xyxy: np.ndarray | None = None
    landmark_clear: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class OmniBatch:
    """Collated multi-source training batch with orthogonal task and background masks.

    Attributes:
        images: `float32[B, 3, H, W]` normalized RGB batch in `[0.0, 1.0]`.
        targets: Per-image `float32[M_b, 38]` uncapped Omni target tensors.
        bg_valid_flags: Per-image boolean indicating whether unannotated background is negative.
        ignore_boxes: Per-image `float32[K_b, 4]` ignore-region boxes.
    """

    images: torch.Tensor
    targets: list[torch.Tensor]
    bg_valid_flags: list[bool]
    ignore_boxes: list[torch.Tensor]

    def pin_memory(self) -> OmniBatch:
        """Pin the contiguous image batch used for asynchronous CUDA upload.

        Returns:
            A batch sharing the loader-owned lists of variable-length annotations.
        """
        return OmniBatch(self.images.pin_memory(), self.targets, self.bg_valid_flags, self.ignore_boxes)


def parse_retinaface_label_txt(
    label_txt: str | Path,
    images_dir: str | Path | None = None,
) -> list[WiderSample]:
    """Parse RetinaFace `train/label.txt` preserving all valid faces and sub-pixel ignore boxes.

    Args:
        label_txt: Path to `label.txt`.
        images_dir: Optional override directory containing event folders (`0--Parade/...`).

    Returns:
        List of `WiderSample` records containing valid face annotations.
    """
    txt_path = Path(label_txt)
    img_root = Path(images_dir) if images_dir is not None else (txt_path.parent / "images")
    samples: list[WiderSample] = []

    cur_rel: str | None = None
    cur_rows: list[list[float]] = []

    def _flush() -> None:
        if cur_rel is None or not cur_rows:
            return
        full_img = img_root / cur_rel
        if not full_img.is_file():
            return
        boxes: list[list[float]] = []
        ignores: list[list[float]] = []
        kps_list: list[list[list[float]]] = []
        valid_list: list[list[float]] = []
        clear_list: list[list[float]] = []
        for vals in cur_rows:
            if len(vals) < 4:
                continue
            x1, y1, w, h = vals[0], vals[1], vals[2], vals[3]
            if w <= 0.0 or h <= 0.0:
                continue
            if w < 2.0 or h < 2.0:
                ignores.append([x1, y1, x1 + max(w, 0.5), y1 + max(h, 0.5)])
                continue
            boxes.append([x1, y1, x1 + w, y1 + h])
            pts, valid, clear = [], [], []
            for k in range(5):
                kx, ky, status = vals[4 + 3 * k : 7 + 3 * k] if len(vals) >= 19 else (-1, -1, -1)
                annotated = kx >= 0 and ky >= 0 and status >= 0
                pts.append([kx, ky] if annotated else [0.0, 0.0])
                valid.append(float(annotated))
                clear.append(float(annotated and status == 0.0))
            kps_list.append(pts)
            valid_list.append(valid)
            clear_list.append(clear)

        if boxes:
            ign_arr = (
                np.asarray(ignores, dtype=np.float32)
                if ignores
                else np.zeros((0, 4), dtype=np.float32)
            )
            samples.append(
                WiderSample(
                    image_path=full_img,
                    boxes_xyxy=np.asarray(boxes, dtype=np.float32),
                    landmarks=np.asarray(kps_list, dtype=np.float32),
                    landmark_valid=np.asarray(valid_list, dtype=np.float32),
                    ignore_boxes_xyxy=ign_arr,
                    landmark_clear=np.asarray(clear_list, dtype=np.float32),
                )
            )

    for raw_line in txt_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            _flush()
            cur_rel = line[1:].strip()
            cur_rows = []
        else:
            cur_rows.append([float(tok) for tok in line.split()])
    _flush()
    return samples


def _apply_synthetic_occlusion_and_blur(
    canvas_uint8: np.ndarray,
    boxes: np.ndarray,
    kps: np.ndarray,
    kps_valid: np.ndarray,
    vis_target: np.ndarray,
    vis_valid: np.ndarray,
    blur_target: np.ndarray,
    blur_valid: np.ndarray,
    *,
    occlude_prob: float = 0.45,
    blur_prob: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply controlled rectangular occluders and optical blur with exact ground-truth masks."""
    out_img = canvas_uint8.copy()
    h_img, w_img, _ = out_img.shape
    n_faces = int(boxes.shape[0])

    # 1. Controlled synthetic occlusion tested across ALL faces in the frame (zero fabrication!).
    drawn_rects: list[tuple[int, int, int, int]] = []
    for idx in range(n_faces):
        x1, y1, x2, y2 = (float(v) for v in boxes[idx])
        fw = x2 - x1
        fh = y2 - y1
        has_valid_pts = bool(np.any(kps_valid[idx] > 0.5))
        if fw < 20.0 or fh < 20.0 or not has_valid_pts:
            continue
        if random.random() >= occlude_prob:
            continue

        mode = random.choice(("glasses", "mask", "side"))
        if mode == "glasses":
            ox1 = int(max(0, round(x1 + 0.08 * fw)))
            ox2 = int(min(w_img, round(x2 - 0.08 * fw)))
            oy1 = int(max(0, round(y1 + 0.22 * fh)))
            oy2 = int(min(h_img, round(y1 + 0.50 * fh)))
        elif mode == "mask":
            ox1 = int(max(0, round(x1 + 0.10 * fw)))
            ox2 = int(min(w_img, round(x2 - 0.10 * fw)))
            oy1 = int(max(0, round(y1 + 0.52 * fh)))
            oy2 = int(min(h_img, round(y2 - 0.04 * fh)))
        else:
            left_half = random.random() < 0.5
            ox1 = int(max(0, round(x1 if left_half else x1 + 0.48 * fw)))
            ox2 = int(min(w_img, round((x1 + 0.52 * fw) if left_half else x2)))
            oy1 = int(max(0, round(y1 + 0.15 * fh)))
            oy2 = int(min(h_img, round(y2 - 0.10 * fh)))

        if ox2 - ox1 < 6 or oy2 - oy1 < 6:
            continue

        base_color = np.asarray(
            [random.randint(20, 235), random.randint(20, 235), random.randint(20, 235)],
            dtype=np.int16,
        )
        noise = np.random.randint(-18, 19, size=(oy2 - oy1, ox2 - ox1, 3), dtype=np.int16)
        patch = np.clip(base_color[None, None, :] + noise, 0, 255).astype(np.uint8)
        out_img[oy1:oy2, ox1:ox2] = patch
        drawn_rects.append((ox1, oy1, ox2, oy2))

    if drawn_rects:
        for f_idx in range(n_faces):
            for k in range(5):
                if kps_valid[f_idx, k] < 0.5:
                    continue
                kx = float(kps[f_idx, k, 0])
                ky = float(kps[f_idx, k, 1])
                covered = any(
                    ox1 <= kx <= ox2 and oy1 <= ky <= oy2
                    for ox1, oy1, ox2, oy2 in drawn_rects
                )
                if covered:
                    vis_target[f_idx, k] = 0.0
                    vis_valid[f_idx, k] = 1.0
                else:
                    near_border = any(
                        (ox1 - 3.0 <= kx <= ox2 + 3.0) and (oy1 - 3.0 <= ky <= oy2 + 3.0)
                        for ox1, oy1, ox2, oy2 in drawn_rects
                    )
                    if near_border:
                        vis_valid[f_idx, k] = 0.0

    # Synthetic defocus overrides clean labels for all sufficiently large faces.
    if blur_prob > 0.0 and n_faces > 0 and random.random() < blur_prob:
        radius = random.uniform(2.2, 4.8)
        out_img = np.asarray(
            Image.fromarray(out_img, mode="RGB").filter(ImageFilter.GaussianBlur(radius=radius)),
            dtype=np.uint8,
        )
        for idx in range(n_faces):
            if min(boxes[idx, 2] - boxes[idx, 0], boxes[idx, 3] - boxes[idx, 1]) >= 16.0:
                blur_target[idx] = 1.0
                blur_valid[idx] = 1.0

    return out_img, vis_target, vis_valid, blur_target, blur_valid


def _pack_omni_target(
    boxes: np.ndarray,
    kps: np.ndarray,
    kps_valid: np.ndarray,
    vis_target: np.ndarray | None = None,
    vis_valid: np.ndarray | None = None,
    rot6d: np.ndarray | None = None,
    pose_valid: np.ndarray | None = None,
    blur_target: np.ndarray | None = None,
    blur_valid: np.ndarray | None = None,
) -> np.ndarray:
    n = int(boxes.shape[0])
    if n == 0:
        return np.zeros((0, OMNI_TARGET_COLUMNS), dtype=np.float32)
    vt = np.ones((n, 5), dtype=np.float32) if vis_target is None else vis_target.astype(np.float32)
    vv = np.zeros((n, 5), dtype=np.float32) if vis_valid is None else vis_valid.astype(np.float32)
    if rot6d is None:
        r6 = np.zeros((n, 6), dtype=np.float32)
        r6[:, 0] = 1.0
        r6[:, 4] = 1.0
    else:
        r6 = rot6d.astype(np.float32)
    pv = np.zeros((n, 1), dtype=np.float32) if pose_valid is None else pose_valid.reshape(n, 1).astype(np.float32)
    bt = np.zeros((n, 1), dtype=np.float32) if blur_target is None else blur_target.reshape(n, 1).astype(np.float32)
    bv = np.zeros((n, 1), dtype=np.float32) if blur_valid is None else blur_valid.reshape(n, 1).astype(np.float32)
    return np.ascontiguousarray(
        np.concatenate(
            (
                boxes.astype(np.float32),
                kps.reshape(n, 10).astype(np.float32),
                kps_valid.astype(np.float32),
                vt,
                vv,
                r6,
                pv,
                bt,
                bv,
            ),
            axis=1,
        ),
        dtype=np.float32,
    )


# Image, boxes, landmarks, coordinate validity, ignore boxes and clear-landmark flags.
_WiderView = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


class WiderFaceLandmarkDataset(Dataset[Any]):
    """WIDER FACE dataset with shared-memory `mosaic_prob` and optional Stage B perception aug.

    Attributes:
        samples: Parsed `WiderSample` list.
        calibration_paths: Optional training images reserved for calibration by the trainer.
        input_size: Square 32-aligned target resolution (`640`).
        native_augmentation: Schedule translated square crops followed by native letterbox.
    """

    native_augmentation = False

    def __init__(
        self,
        label_txt: str | Path,
        *,
        images_dir: str | Path | None = None,
        input_size: int = 640,
        augment: bool = True,
        mosaic_prob: float = 0.25,
        stage_b_perception_aug: bool = False,
        return_metadata: bool = False,
        uint8_output: bool = False,
        pad_value: int = 114,
        max_samples: int | None = None,
        native_augmentation: bool = False,
    ) -> None:
        """Load WIDER FACE annotations and configure shared-memory Mosaic & Stage B switches.

        Args:
            label_txt: Path to RetinaFace `train/label.txt`.
            images_dir: Optional directory containing training images.
            input_size: Square 32-aligned training input dimension.
            augment: Enable random crop, flip, color jitter, and Mosaic.
            mosaic_prob: Initial `2x2` Mosaic composition probability.
            stage_b_perception_aug: Enable online controlled occlusion & blur supervision.
            return_metadata: Emit 4-tuple `(img, target38, bg_valid, ignore_boxes)` for `OmniBatch`.
            uint8_output: Emit `uint8 [3, H, W]` (`4x` lower DataLoader IPC; GPU normalizes).
            pad_value: Constant RGB border fill value `[0..255]`.
            max_samples: Optional cap for micro-loop or smoke verification.
            native_augmentation: Use full-resolution A2 geometry without Mosaic.
        """
        parsed = parse_retinaface_label_txt(label_txt, images_dir=images_dir)
        if max_samples is not None:
            parsed = parsed[:max_samples]
        self.samples = parsed
        self.calibration_paths: frozenset[Path] | None = None
        self.input_size = input_size
        self.augment = augment
        self.native_augmentation = native_augmentation
        self._shared_native_jitter = mp.Value("b", True, lock=False)
        self._native_epoch = mp.Value("i", -1, lock=False)
        init_m = mosaic_prob if augment and not native_augmentation else 0.0
        self._shared_mosaic = mp.Value("d", float(init_m), lock=False)
        self.set_zoom_out_enabled(True)
        self.stage_b_perception_aug = stage_b_perception_aug
        self.return_metadata = return_metadata
        self.uint8_output = uint8_output
        self.pad_value = pad_value

    def sample_weights(self) -> list[float]:
        """Prioritize images containing atypical medium or large faces.

        Returns:
            One sampling weight per image, in dataset order.
        """
        weights = []
        for sample in self.samples:
            widths, heights = (sample.boxes_xyxy[:, 2:] - sample.boxes_xyxy[:, :2]).T
            atypical = (widths < 0.58 * heights) | (sample.landmark_valid < 0.5).any(axis=1)
            weights.append(1.5 if ((heights >= 24) & atypical).any() else 1.0)
        return weights

    def set_mosaic_prob(self, prob: float) -> None:
        """Atomically update Mosaic probability across parent and persistent DataLoader workers.

        Args:
            prob: New probability in `[0.0, 1.0]`.
        """
        self._shared_mosaic.value = 0.0 if self.native_augmentation else max(0.0, min(1.0, float(prob)))

    def set_native_jitter_enabled(self, enabled: bool) -> None:
        """Switch A2 spatial and CPU photometric augmentation across persistent workers.

        Args:
            enabled: Allow geometric and color jitter in addition to independent flips.
        """
        self._shared_native_jitter.value = bool(enabled)

    def set_native_epoch(self, epoch: int) -> None:
        """Switch the A2 view distribution before fetching the next epoch.

        Args:
            epoch: Zero-based absolute epoch, shared with persistent workers.
        """
        self._native_epoch.value = epoch
        self.set_native_jitter_enabled(0 <= epoch < 36)

    def set_zoom_out_enabled(self, enabled: bool) -> None:
        """Update zoom-out expansion across persistent DataLoader workers.

        Args:
            enabled: Allow random letterbox expansion when augmenting.
        """
        if not hasattr(self, "_shared_zoom_out"):
            self._shared_zoom_out = mp.Value("b", bool(enabled), lock=False)
        else:
            self._shared_zoom_out.value = bool(enabled)

    @property
    def zoom_out_enabled(self) -> bool:
        """Return the shared expansion flag, defaulting to enabled for older datasets.

        Returns:
            Whether augmented samples can be shrunk before padding.
        """
        flag = getattr(self, "_shared_zoom_out", None)
        return flag is None or bool(flag.value)

    @property
    def mosaic_prob(self) -> float:
        """Return current shared-memory Mosaic probability.

        Returns:
            Float Mosaic probability in `[0.0, 1.0]`.
        """
        return float(self._shared_mosaic.value)

    def __len__(self) -> int:
        return len(self.samples)

    def _load_raw(self, index: int) -> _WiderView:
        item = self.samples[index]
        with Image.open(item.image_path) as im:
            orig_w, orig_h = im.size
            if not self.native_augmentation:
                im.draft("RGB", (self.input_size, self.input_size))
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        cur_h, cur_w, _ = rgb.shape
        boxes = item.boxes_xyxy.copy()
        kps = item.landmarks.copy()
        ign = (
            item.ignore_boxes_xyxy.copy()
            if item.ignore_boxes_xyxy is not None and item.ignore_boxes_xyxy.size > 0
            else np.zeros((0, 4), dtype=np.float32)
        )
        if (cur_w, cur_h) != (orig_w, orig_h) and orig_w > 0 and orig_h > 0:
            sx = np.float32(cur_w) / np.float32(orig_w)
            sy = np.float32(cur_h) / np.float32(orig_h)
            boxes[:, 0::2] *= sx
            boxes[:, 1::2] *= sy
            kps[:, :, 0] *= sx
            kps[:, :, 1] *= sy
            if ign.shape[0] > 0:
                ign[:, 0::2] *= sx
                ign[:, 1::2] *= sy
        clear = item.landmark_clear
        if clear is None:
            clear = np.zeros_like(item.landmark_valid)
        return rgb, boxes, kps, item.landmark_valid.copy(), ign, clear

    def _random_crop_single(
        self,
        img: np.ndarray,
        boxes: np.ndarray,
        kps: np.ndarray,
        kps_valid: np.ndarray,
        ign_boxes: np.ndarray,
        kps_clear: np.ndarray,
        target_s: int | None = None,
    ) -> _WiderView:
        h, w, _ = img.shape
        target_s = self.input_size if target_s is None else target_s
        short_side = min(h, w)
        if short_side < 32:
            return img, boxes, kps, kps_valid, ign_boxes, kps_clear

        def _clip_ign(arr: np.ndarray, x0_f: float, y0_f: float, cs_f: float) -> np.ndarray:
            if arr.shape[0] == 0:
                return np.zeros((0, 4), dtype=np.float32)
            out_a = arr.copy()
            out_a[:, 0] = np.clip(out_a[:, 0] - x0_f, 0.0, cs_f)
            out_a[:, 1] = np.clip(out_a[:, 1] - y0_f, 0.0, cs_f)
            out_a[:, 2] = np.clip(out_a[:, 2] - x0_f, 0.0, cs_f)
            out_a[:, 3] = np.clip(out_a[:, 3] - y0_f, 0.0, cs_f)
            pos_area = (out_a[:, 2] > out_a[:, 0]) & (out_a[:, 3] > out_a[:, 1])
            return out_a[pos_area]

        for _ in range(25):
            scale = random.uniform(0.30, 1.0)
            crop_s = max(16, int(round(short_side * scale)))
            x0 = 0 if w <= crop_s else random.randint(0, w - crop_s)
            y0 = 0 if h <= crop_s else random.randint(0, h - crop_s)
            x1 = x0 + crop_s
            y1 = y0 + crop_s

            cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
            cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
            keep = (cx > x0) & (cx < x1) & (cy > y0) & (cy < y1)
            if not np.any(keep):
                continue

            cs_f = float(crop_s)
            b = boxes[keep].copy()
            b[:, 0] = np.clip(b[:, 0] - x0, 0.0, cs_f)
            b[:, 1] = np.clip(b[:, 1] - y0, 0.0, cs_f)
            b[:, 2] = np.clip(b[:, 2] - x0, 0.0, cs_f)
            b[:, 3] = np.clip(b[:, 3] - y0, 0.0, cs_f)

            bw = (b[:, 2] - b[:, 0]) * (float(target_s) / cs_f)
            bh = (b[:, 3] - b[:, 1]) * (float(target_s) / cs_f)
            original = boxes[keep]
            area = (original[:, 2] - original[:, 0]) * (original[:, 3] - original[:, 1])
            retained = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            size_ok = (np.minimum(bw, bh) >= 2.0) & (retained >= 0.45 * area)
            if not np.any(size_ok):
                continue

            ign_parts: list[np.ndarray] = [
                _clip_ign(ign_boxes, float(x0), float(y0), cs_f),
                _clip_ign(boxes[~keep], float(x0), float(y0), cs_f),
            ]
            if np.any(~size_ok):
                ign_parts.append(b[~size_ok])
            non_empty_ign = [p for p in ign_parts if p.shape[0] > 0]
            new_ign = (
                np.concatenate(non_empty_ign, axis=0).astype(np.float32)
                if non_empty_ign
                else np.zeros((0, 4), dtype=np.float32)
            )

            b = b[size_ok]
            kp = kps[keep][size_ok].copy()
            kv = kps_valid[keep][size_ok].copy()
            kp[:, :, 0] -= float(x0)
            kp[:, :, 1] -= float(y0)
            in_bounds = (
                (kp[:, :, 0] >= 0.0)
                & (kp[:, :, 0] < cs_f)
                & (kp[:, :, 1] >= 0.0)
                & (kp[:, :, 1] < cs_f)
            )
            kv = kv * in_bounds.astype(np.float32)
            kp = np.where(kv[:, :, np.newaxis] > 0.5, kp, 0.0)
            return img[y0:y1, x0:x1], b, kp, kv, new_ign, kps_clear[keep][size_ok]

        return img, boxes, kps, kps_valid, ign_boxes, kps_clear

    def _letterbox_sample(
        self,
        img: np.ndarray,
        boxes: np.ndarray,
        kps: np.ndarray,
        kps_valid: np.ndarray,
        ign_boxes: np.ndarray,
        kps_clear: np.ndarray,
        target_s: int,
        expansion: float = 1.0,
    ) -> _WiderView:
        h, w, _ = img.shape
        scale = target_s / (expansion * max(h, w))
        nw = max(1, min(target_s, int(round(w * scale))))
        nh = max(1, min(target_s, int(round(h * scale))))
        if expansion > 1.0:
            pad_l = random.randint(0, target_s - nw)
            pad_t = random.randint(0, target_s - nh)
        else:
            pad_l = (target_s - nw) // 2
            pad_t = (target_s - nh) // 2

        pil_im = Image.fromarray(img, mode="RGB")
        if (nh, nw) != (h, w):
            resampling = Image.Resampling.BOX if expansion > 1.0 else Image.Resampling.BILINEAR
            pil_im = pil_im.resize((nw, nh), resample=resampling)
        canvas = np.full((target_s, target_s, 3), self.pad_value, dtype=np.uint8)
        canvas[pad_t : pad_t + nh, pad_l : pad_l + nw] = np.asarray(pil_im, dtype=np.uint8)

        b = boxes * np.float32(scale)
        b[:, 0::2] += np.float32(pad_l)
        b[:, 1::2] += np.float32(pad_t)

        ign = ign_boxes * np.float32(scale)
        if ign.shape[0] > 0:
            ign[:, 0::2] += np.float32(pad_l)
            ign[:, 1::2] += np.float32(pad_t)

        kp = kps * np.float32(scale)
        kp[:, :, 0] += np.float32(pad_l)
        kp[:, :, 1] += np.float32(pad_t)
        kp = np.where(kps_valid[:, :, np.newaxis] > 0.5, kp, 0.0)

        size_ok = np.minimum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) >= 2.0
        if np.any(~size_ok):
            ign = (
                np.concatenate((ign, b[~size_ok]), axis=0).astype(np.float32)
                if ign.shape[0] > 0
                else b[~size_ok].astype(np.float32)
            )
            b = b[size_ok]
            kp = kp[size_ok]
            kps_valid = kps_valid[size_ok]
            kps_clear = kps_clear[size_ok]
        return canvas, b, kp, kps_valid, ign, kps_clear

    @staticmethod
    def _visible_annotations(
        boxes: np.ndarray,
        kps: np.ndarray,
        kps_valid: np.ndarray,
        ign_boxes: np.ndarray,
        kps_clear: np.ndarray,
        factors: np.ndarray,
        offset: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project boxes and landmarks, converting visible rejected faces to ignores."""
        rects = np.concatenate((boxes, ign_boxes)).reshape(-1, 2, 2) * factors + offset
        visible = np.clip(rects, lo, hi)
        wh = visible[:, 1] - visible[:, 0]
        n = len(boxes)
        centers = (rects[:n, 0] + rects[:n, 1]) * 0.5
        area = (rects[:n, 1] - rects[:n, 0]).prod(axis=1)
        keep = (
            ((centers >= lo) & (centers < hi)).all(axis=1)
            & (wh[:n] >= 2.0).all(axis=1)
            & (wh[:n].prod(axis=1) >= 0.45 * area)
        )
        ignored = (wh > 0).all(axis=1)
        ignored[:n] &= ~keep
        points = kps[keep] * factors + offset
        valid = kps_valid[keep] * ((points >= lo) & (points < hi)).all(axis=2)
        points[valid <= 0.5] = 0
        clipped = visible.reshape(-1, 4)
        return clipped[:n][keep], points, valid, clipped[ignored], kps_clear[keep]

    def _native_letterbox_sample(
        self,
        img: np.ndarray,
        boxes: np.ndarray,
        kps: np.ndarray,
        kps_valid: np.ndarray,
        ign_boxes: np.ndarray,
        kps_clear: np.ndarray,
        target_s: int,
        zoom: float,
    ) -> _WiderView:
        """Center the resized raster, cropping overflow and masking partial faces."""
        h, w = img.shape[:2]
        scale = (target_s / max(h, w)) * zoom
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        left, top = (target_s - nw) // 2, (target_s - nh) // 2
        factors = np.array((scale, scale) if zoom == 1.0 else (nw / w, nh / h), np.float32)
        offset = np.array((left, top), np.float32)
        lo = np.maximum(offset, 0)
        hi = np.minimum(offset + np.array((nw, nh), np.float32), target_s)
        labels = self._visible_annotations(boxes, kps, kps_valid, ign_boxes, kps_clear, factors, offset, lo, hi)
        if zoom != 1.0 and len(boxes) and not len(labels[0]):
            return self._native_letterbox_sample(img, boxes, kps, kps_valid, ign_boxes, kps_clear, target_s, 1.0)
        resized = Image.fromarray(img)
        if (nw, nh) != (w, h):
            resized = resized.resize((nw, nh), resample=Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (target_s, target_s), (self.pad_value,) * 3)
        canvas.paste(resized, (left, top))
        return np.asarray(canvas), *labels

    def _square_view(
        self,
        img: np.ndarray,
        boxes: np.ndarray,
        kps: np.ndarray,
        kps_valid: np.ndarray,
        ign_boxes: np.ndarray,
        kps_clear: np.ndarray,
        target_s: int,
        rng: random.Random,
    ) -> _WiderView:
        """Sample a translated source square, padding either axis before one resize."""
        h, w = img.shape[:2]
        log_min, log_max = math.log(0.55), math.log(1.45)
        for _ in range(16):
            ratio = math.exp(rng.uniform(log_min, log_max))
            side = max(1, round(min(w, h) * ratio))
            left = rng.randint(min(0, w - side), max(0, w - side))
            top = rng.randint(min(0, h - side), max(0, h - side))
            # Intersect the window with real pixels so padding never receives labels.
            origin = np.array([left, top], np.float32)
            factors = np.full(2, target_s / side, np.float32)
            lo = np.maximum(-origin, 0) * factors
            hi = np.minimum((np.array([w, h], np.float32) - origin) * factors,
                            np.minimum(side * factors, target_s))
            shift = np.tile(origin, 2)
            labels = self._visible_annotations(
                boxes - shift, kps - origin, kps_valid,
                ign_boxes - shift, kps_clear, factors, np.zeros(2, np.float32), lo, hi,
            )
            if not len(labels[0]):
                continue
            square = Image.new("RGB", (side, side), (self.pad_value,) * 3)
            square.paste(Image.fromarray(img), (-left, -top))
            resized = square.resize((target_s, target_s), Image.Resampling.BILINEAR)
            return np.asarray(resized), *labels
        return self._native_letterbox_sample(img, boxes, kps, kps_valid, ign_boxes, kps_clear, target_s, 1.0)

    def _prepare_sample(self, index: int, target_s: int, rng: Any = random) -> _WiderView:
        raw = self._load_raw(index)
        if self.native_augmentation:
            epoch = self._native_epoch.value
            jitter = self.augment and self._shared_native_jitter.value
            zoom = 1.0
            if jitter and 0 <= epoch < 36:
                if rng.random() < 0.55:
                    return self._square_view(*raw, target_s, rng)
                zoom = rng.uniform(0.80, 1.20)
            elif jitter and epoch < 0 and rng.random() < 0.25:
                zoom = rng.uniform(0.85, 1.15)
            return self._native_letterbox_sample(*raw, target_s, zoom)
        expansion = 1.0
        if self.augment:
            if target_s == self.input_size and random.random() < 0.06:
                image, boxes, points, valid, ignored, clear = raw
                all_boxes = np.concatenate((boxes, ignored))
                height, width = image.shape[:2]
                short = min(height, width)
                for _ in range(10):
                    side = random.randint(min(128, short), short)
                    left = random.randint(0, width - side)
                    top = random.randint(0, height - side)
                    right, bottom = left + side, top + side
                    overlap = ((all_boxes[:, 0] < right) & (all_boxes[:, 2] > left)
                               & (all_boxes[:, 1] < bottom) & (all_boxes[:, 3] > top))
                    if not overlap.any():
                        crop = image[top:bottom, left:right]
                        return self._letterbox_sample(
                            crop, boxes[:0], points[:0], valid[:0], ignored[:0], clear[:0], target_s
                        )
            draw = random.random()
            if draw >= 0.625:
                if self.zoom_out_enabled:
                    expansion = random.uniform(1.0, 1.5 if target_s < self.input_size else 1.8)
            elif draw >= 0.25:
                raw = self._random_crop_single(*raw, target_s=target_s)
        return self._letterbox_sample(*raw, target_s, expansion)

    def _compose_mosaic(self, index: int) -> _WiderView:
        s = self.input_size
        half = s // 2
        indices = [index] + [random.randrange(len(self.samples)) for _ in range(3)]
        canvas = np.full((s, s, 3), self.pad_value, dtype=np.uint8)
        all_b: list[np.ndarray] = []
        all_kp: list[np.ndarray] = []
        all_kv: list[np.ndarray] = []
        all_clear: list[np.ndarray] = []
        all_ign: list[np.ndarray] = []

        offsets = ((0, 0), (half, 0), (0, half), (half, half))
        for idx_i, (ox, oy) in zip(indices, offsets):
            tile, b, kp, kv, ign, clear = self._prepare_sample(idx_i, half)
            canvas[oy : oy + half, ox : ox + half] = tile
            if b.shape[0] > 0:
                b[:, 0::2] += np.float32(ox)
                b[:, 1::2] += np.float32(oy)
                kp[:, :, 0] += np.float32(ox)
                kp[:, :, 1] += np.float32(oy)
                all_b.append(b)
                all_kp.append(np.where(kv[:, :, np.newaxis] > 0.5, kp, 0.0))
                all_kv.append(kv)
                all_clear.append(clear)
            if ign.shape[0] > 0:
                ign[:, 0::2] += np.float32(ox)
                ign[:, 1::2] += np.float32(oy)
                all_ign.append(ign)

        if not all_b:
            return self._letterbox_sample(*self._load_raw(index), s)

        merged_ign = (
            np.concatenate(all_ign, axis=0).astype(np.float32)
            if all_ign
            else np.zeros((0, 4), dtype=np.float32)
        )
        return (
            canvas,
            np.concatenate(all_b, axis=0),
            np.concatenate(all_kp, axis=0),
            np.concatenate(all_kv, axis=0),
            merged_ign,
            np.concatenate(all_clear),
        )

    def __getitem__(self, index: int) -> Any:
        # Epoch and scene fix native randomness independently of worker count,
        # prefetch order and whether this invocation resumed mid-schedule.
        rng = random
        if self.native_augmentation and self._native_epoch.value >= 0:
            rng = random.Random((224 + self._native_epoch.value) * len(self) + index)
        m_prob = self.mosaic_prob
        if self.augment and m_prob > 0.0 and rng.random() < m_prob:
            view = self._compose_mosaic(index)
        else:
            view = self._prepare_sample(index, self.input_size, rng)
        canvas, boxes, kps, kps_valid, ign_boxes, kps_clear = view

        n_faces = int(boxes.shape[0])
        vis_target = np.ones((n_faces, 5), dtype=np.float32)
        vis_valid = np.zeros((n_faces, 5), dtype=np.float32)
        blur_target = np.zeros((n_faces,), dtype=np.float32)
        blur_valid = np.zeros((n_faces,), dtype=np.float32)

        if self.augment and rng.random() < 0.5:
            canvas = np.ascontiguousarray(canvas[:, ::-1, :])
            w_f = np.float32(self.input_size)
            if n_faces > 0:
                old_x1 = boxes[:, 0].copy()
                boxes[:, 0] = w_f - boxes[:, 2]
                boxes[:, 2] = w_f - old_x1
                kps[:, :, 0] = np.where(kps_valid > 0.5, w_f - kps[:, :, 0], 0.0)
                if self.native_augmentation or self.stage_b_perception_aug:
                    kps_valid *= kps[:, :, 0] < w_f
                    kps[kps_valid <= 0.5] = 0
                flip = [1, 0, 2, 4, 3]
                kps = kps[:, flip, :]
                kps_valid = kps_valid[:, flip]
                kps_clear = kps_clear[:, flip]
            if ign_boxes.shape[0] > 0:
                old_ix1 = ign_boxes[:, 0].copy()
                ign_boxes[:, 0] = w_f - ign_boxes[:, 2]
                ign_boxes[:, 2] = w_f - old_ix1

        if self.stage_b_perception_aug and not self.native_augmentation and n_faces > 0:
            short = (boxes[:, 2:] - boxes[:, :2]).min(axis=1)
            vis_valid[:] = kps_clear * kps_valid * (short[:, None] >= 24.0)
            blur_valid[:] = (short >= 40.0) & (kps_clear > 0.5).all(axis=1)
            canvas, vis_target, vis_valid, blur_target, blur_valid = (
                _apply_synthetic_occlusion_and_blur(
                    canvas, boxes, kps, kps_valid, vis_target, vis_valid, blur_target, blur_valid,
                )
            )

        # Synthetic visibility cannot re-enable supervision outside the crop.
        vis_valid *= kps_valid
        if self.uint8_output:
            img_t = torch.from_numpy(np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.uint8))
        else:
            img_f = canvas.astype(np.float32) * np.float32(1.0 / 255.0)
            jitter = self.augment and (not self.native_augmentation or self._shared_native_jitter.value)
            if jitter and rng.random() < (0.20 if self.native_augmentation else 0.50):
                alpha = np.float32(rng.uniform(0.95, 1.05) if self.native_augmentation
                                   else rng.uniform(0.75, 1.25))
                beta = np.float32(rng.uniform(-0.025, 0.025) if self.native_augmentation
                                  else rng.uniform(-0.10, 0.10))
                img_f = np.clip(img_f * alpha + beta, 0.0, 1.0)
            nchw = np.ascontiguousarray(img_f.transpose(2, 0, 1), dtype=np.float32)
            img_t = torch.from_numpy(nchw)
        target = _pack_omni_target(
            boxes,
            kps,
            kps_valid,
            vis_target=vis_target,
            vis_valid=vis_valid,
            blur_target=blur_target,
            blur_valid=blur_valid,
        )
        tgt_t = torch.from_numpy(target)
        if self.return_metadata:
            return img_t, tgt_t, True, torch.from_numpy(np.ascontiguousarray(ign_boxes, dtype=np.float32))
        return img_t, tgt_t


def _sample_pose_span(input_size: int) -> float | None:
    """Draw full-frame, portrait, or small-face views from the Stage B mixture."""
    draw = random.random()
    if draw < 0.30:
        return None
    cap = min(480.0, 0.90 * input_size)
    if draw < 0.80:
        return random.uniform(min(192.0, cap), cap)
    return math.exp(random.uniform(math.log(min(48.0, cap)), math.log(min(192.0, cap))))


def _sample_pose_angle() -> float:
    """Draw the Stage B in-plane pose augmentation angle."""
    return random.uniform(-35.0, 35.0) if random.random() < 0.5 else 0.0


def _pose_crop_origin(start: float, end: float, extent: int, side: int) -> int:
    """Sample an integer origin retaining the face, centering only if it cannot fit."""
    limit = max(0, extent - side)
    lo = max(0, min(limit, math.ceil(end - side)))
    hi = max(0, min(limit, math.floor(start)))
    if lo <= hi:
        return random.randint(lo, hi)
    return min(max(0, round((start + end - side) / 2)), limit)


class Pose300wLpDataset(Dataset[tuple[torch.Tensor, torch.Tensor, bool, torch.Tensor]]):
    """Canonical unflipped `300W-LP` 3D head pose + 5-pt dataset (`detect_bg_valid = False`).

    Excludes pre-flipped `*_flip.jpg` entries whose 68-pt landmarks lacked iBUG index permutation,
    and applies exact geometric horizontal flip `S_x R S_x` + `[1, 0, 2, 4, 3]` dynamically.

    Attributes:
        records: List of `(image_path, box_xyxy, kps_5x2, rot6d)` tuples.
        pose_max_angles: Largest absolute yaw, pitch or roll in degrees per retained record.
        frontal_vis_flags: Whether to supervise positive visibility before synthetic occlusion.
        input_size: Square 32-aligned target resolution (`640`).
    """

    def __init__(
        self,
        pose_json_path: str | Path,
        images_root: str | Path,
        *,
        input_size: int = 640,
        augment: bool = True,
        uint8_output: bool = False,
        pad_value: int = 114,
        max_samples: int | None = None,
    ) -> None:
        """Load verified `train_300W_LP.json` entries whose images exist on disk.

        Args:
            pose_json_path: Path to `train_300W_LP.json`.
            images_root: Root directory containing extracted `300W_LP` JPEGs.
            input_size: Square 32-aligned network input size.
            augment: Enable crop, exact `SO(3)` horizontal flip, and synthetic occlusion.
            uint8_output: Emit `uint8 [3, H, W]` (`4x` lower DataLoader IPC).
            pad_value: Constant RGB border fill value `[0..255]`.
            max_samples: Optional sample limit.
        """
        raw_meta: dict[str, Any] = json.loads(Path(pose_json_path).read_text(encoding="utf-8"))
        root = Path(images_root)
        file_index: dict[str, Path] = {}
        if root.is_dir():
            for p in root.rglob("*.jpg"):
                if not p.name.endswith("_flip.jpg"):
                    file_index[p.name] = p

        records: list[tuple[Path, np.ndarray, np.ndarray, np.ndarray]] = []
        self.landmarks_68: list[np.ndarray] = []
        self.pose_angles: list[tuple[float, float, float]] = []
        self.pose_max_angles: list[float] = []
        self.frontal_vis_flags: list[bool] = []
        for fname, ann in raw_meta.items():
            if fname.endswith("_flip.jpg"):
                continue
            img_p = file_index.get(Path(fname).name)
            if img_p is None:
                cand = root / fname
                if cand.is_file():
                    img_p = cand
                else:
                    continue
            bbox = np.asarray(ann["bbox"], dtype=np.float32)
            if bbox[2] - bbox[0] <= 4.0 or bbox[3] - bbox[1] <= 4.0:
                continue
            lm = np.asarray(ann["landmarks"], dtype=np.float32)
            if lm.shape == (2, 68):
                xs, ys = lm[0], lm[1]
                pts5 = np.asarray(
                    [
                        [xs[36:42].mean(), ys[36:42].mean()],
                        [xs[42:48].mean(), ys[42:48].mean()],
                        [xs[30], ys[30]],
                        [xs[48], ys[48]],
                        [xs[54], ys[54]],
                    ],
                    dtype=np.float32,
                )
            else:
                continue
            yaw_d, pitch_d, roll_d = (float(v) for v in ann["pose"])
            r6 = euler_ypr_deg_to_rot6d(yaw_d, pitch_d, roll_d)
            records.append((img_p, bbox, pts5, r6))
            self.landmarks_68.append(lm.copy())
            self.pose_angles.append((yaw_d, pitch_d, roll_d))
            self.pose_max_angles.append(max(abs(yaw_d), abs(pitch_d), abs(roll_d)))
            self.frontal_vis_flags.append(abs(yaw_d) <= 35.0 and abs(pitch_d) <= 30.0)
            if max_samples is not None and len(records) >= max_samples:
                break

        self.records = records
        self.input_size = input_size
        self.augment = augment
        self.uint8_output = uint8_output
        self.pad_value = pad_value

    def __len__(self) -> int:
        return len(self.records)

    def sample_weights(self) -> list[float]:
        """Compute sampling weights from the training-only pose annotations."""
        return [pose_sample_weight(*angles) for angles in self.pose_angles]

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, bool, torch.Tensor]:
        img_p, box0, kps0, r6_0 = self.records[index]
        with Image.open(img_p) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        boxes = box0.reshape(1, 4).copy()
        kps = kps0.reshape(1, 5, 2).copy()
        rot6d = r6_0.reshape(1, 6).copy()
        span = _sample_pose_span(self.input_size) if self.augment else None
        angle = _sample_pose_angle() if self.augment else 0.0
        if angle != 0.0:
            rgb, boxes[0], kps[0], _, rot6d[0] = rotate_pose_sample_in_plane(
                rgb, boxes[0], kps[0], self.landmarks_68[index], rot6d[0],
                angle, pad_value=self.pad_value,
            )
        h, w, _ = rgb.shape

        s = self.input_size
        scale = s / max(h, w)
        if span is not None:
            x1, y1, x2, y2 = map(float, boxes[0])
            scale = span / max(x2 - x1, y2 - y1, 1.0)
            side = max(1, int(math.floor(s / scale)))
            left = _pose_crop_origin(x1, x2, w, side)
            top = _pose_crop_origin(y1, y2, h, side)
            rgb = rgb[top : top + side, left : left + side]
            boxes -= np.asarray([left, top, left, top], dtype=np.float32)
            kps -= np.asarray([left, top], dtype=np.float32)
            h, w = rgb.shape[:2]
        kps_valid = ((kps >= 0) & (kps < (w, h))).all(axis=-1).astype(np.float32)

        nw = max(1, min(s, int(round(w * scale))))
        nh = max(1, min(s, int(round(h * scale))))
        if self.augment and (s - nw > 4 or s - nh > 4):
            pad_l = random.randint(0, max(0, s - nw))
            pad_t = random.randint(0, max(0, s - nh))
        else:
            pad_l = (s - nw) // 2
            pad_t = (s - nh) // 2

        pil_im = Image.fromarray(rgb, mode="RGB").resize((nw, nh), resample=Image.Resampling.BILINEAR)
        canvas = np.full((s, s, 3), self.pad_value, dtype=np.uint8)
        canvas[pad_t : pad_t + nh, pad_l : pad_l + nw] = np.asarray(pil_im, dtype=np.uint8)

        boxes = boxes * np.float32(scale)
        boxes[:, 0::2] += np.float32(pad_l)
        boxes[:, 1::2] += np.float32(pad_t)
        kps = kps * np.float32(scale)
        kps[:, :, 0] += np.float32(pad_l)
        kps[:, :, 1] += np.float32(pad_t)

        if self.augment and random.random() < 0.5:
            canvas = np.ascontiguousarray(canvas[:, ::-1, :])
            wf = np.float32(s)
            ox1 = boxes[:, 0].copy()
            boxes[:, 0] = wf - boxes[:, 2]
            boxes[:, 2] = wf - ox1
            kps[:, :, 0] = wf - kps[:, :, 0]
            kps = kps[:, [1, 0, 2, 4, 3], :]
            kps_valid = kps_valid[:, [1, 0, 2, 4, 3]]
            kps_valid *= kps[:, :, 0] < wf
            rot6d = _flip_rot6d_horizontal(rot6d)

        # Projected profile landmarks can be self-occluded even inside the crop.
        vis_target = np.ones((1, 5), dtype=np.float32)
        vis_valid = kps_valid.copy() if self.frontal_vis_flags[index] else np.zeros_like(kps_valid)
        blur_target = np.zeros((1,), dtype=np.float32)
        blur_valid = ((boxes[:, 2:] - boxes[:, :2]).min(axis=1) >= 32.0).astype(np.float32)
        if self.augment:
            canvas, vis_target, vis_valid, blur_target, blur_valid = (
                _apply_synthetic_occlusion_and_blur(
                    canvas, boxes, kps, kps_valid, vis_target, vis_valid, blur_target, blur_valid,
                    occlude_prob=0.12,
                    blur_prob=0.08,
                )
            )

        if not self.uint8_output:
            canvas = canvas.astype(np.float32) * np.float32(1.0 / 255.0)
        img_out = torch.from_numpy(np.ascontiguousarray(canvas.transpose(2, 0, 1)))
        target = _pack_omni_target(
            boxes, kps, kps_valid, vis_target=vis_target, vis_valid=vis_valid,
            rot6d=rot6d, pose_valid=np.ones((1,), dtype=np.float32),
            blur_target=blur_target, blur_valid=blur_valid,
        )
        # Disable background negative penalty on single-face 300W-LP crops (`bg_valid = False`).
        return img_out, torch.from_numpy(target), False, torch.zeros((0, 4), dtype=torch.float32)


class WflwBlurDataset(Dataset[tuple[torch.Tensor, torch.Tensor, bool, torch.Tensor]]):
    """WFLW 98-pt landmark + real `blur` & `occlusion` dataset deduplicated vs WIDER FACE val.

    Supports both official whitespace-separated `list_98pt_rect_attr_*.txt` and PFLD-formatted
    `labels.csv` (`duongnguy/WFLW_augmented` canonical `*_0.png` entries), mapping WFLW 98-pt
    indices (`left_eye=96`, `right_eye=97`, `nose=54`, `mouth_l=76`, `mouth_r=82`), supervising
    channel 31 (`blur_logit`) from WFLW's human `blur` attribute, and supervising positive
    `vis_target = 1.0` strictly on human-verified unoccluded (`occlusion == 0`) faces.

    Attributes:
        records: Deduplicated `(image_path, rect_or_none, coords98, is_norm, occ_attr, blur_attr)`.
        removed_duplicates: Count of images rejected due to stem/SHA-256/dHash overlap with WIDER val.
    """

    def __init__(
        self,
        list_txt_path: str | Path,
        images_root: str | Path,
        wider_val_images_dir: str | Path,
        *,
        input_size: int = 640,
        augment: bool = True,
        uint8_output: bool = False,
        pad_value: int = 114,
        max_samples: int | None = None,
    ) -> None:
        """Parse WFLW annotations (`.txt` or `labels.csv`) and deduplicate fail-closed vs WIDER val.

        Args:
            list_txt_path: Path to WFLW `.txt` or `labels.csv` annotation file.
            images_root: Directory containing WFLW images (`WFLW_images/` or `imgs/`).
            wider_val_images_dir: Path to `WIDER FACE val/images` for leak-free deduplication.
            input_size: Square 32-aligned target resolution (`640`).
            augment: Enable multiscale zoom-out, flip, and controlled synthetic occlusion.
            uint8_output: Emit `uint8 [3, H, W]` (`4x` lower DataLoader IPC).
            pad_value: Constant RGB border fill value `[0..255]`.
            max_samples: Optional cap.
        """
        img_root = Path(images_root)
        ann_path = Path(list_txt_path)
        raw_entries: list[tuple[Path, np.ndarray | None, np.ndarray, bool, int, float]] = []
        cand_paths: list[Path] = []

        for raw_line in ann_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if "," in line:
                cols = line.split(",")
                if len(cols) < 206:
                    continue
                fname = Path(cols[205].strip()).name
                if not fname.endswith("_0.png"):
                    continue
                full_p = img_root / fname
                if not full_p.is_file():
                    alt_p = img_root / "imgs" / fname
                    if alt_p.is_file():
                        full_p = alt_p
                    else:
                        continue
                coords = np.asarray([float(v) for v in cols[:196]], dtype=np.float32).reshape(98, 2)
                occ_attr = int(float(cols[200]))
                blur_attr = float(int(float(cols[201])))
                raw_entries.append((full_p, None, coords, True, occ_attr, blur_attr))
                cand_paths.append(full_p)
            else:
                parts = line.split()
                if len(parts) < 207:
                    continue
                coords = np.asarray([float(v) for v in parts[:196]], dtype=np.float32).reshape(
                    98, 2
                )
                rect = np.asarray([float(v) for v in parts[196:200]], dtype=np.float32)
                occ_attr = int(parts[204])
                blur_attr = float(int(parts[205]))
                rel_img = parts[206]
                full_p = img_root / rel_img
                if not full_p.is_file():
                    continue
                if rect[2] - rect[0] <= 4.0 or rect[3] - rect[1] <= 4.0:
                    continue
                raw_entries.append((full_p, rect, coords, False, occ_attr, blur_attr))
                cand_paths.append(full_p)

        unique_paths = list(dict.fromkeys(cand_paths))
        allowed_list, removed = deduplicate_against_wider_val(unique_paths, wider_val_images_dir)
        allowed_set = set(allowed_list)

        records = [entry for entry in raw_entries if entry[0] in allowed_set]
        if max_samples is not None:
            records = records[:max_samples]
        self.records = records
        self.removed_duplicates = removed
        self.input_size = input_size
        self.augment = augment
        self.uint8_output = uint8_output
        self.pad_value = pad_value

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, bool, torch.Tensor]:
        img_p, rect0, coords0, is_norm, occ_attr, blur_lbl = self.records[index]
        with Image.open(img_p) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w, _ = rgb.shape
        coords_px = coords0.copy()
        if is_norm:
            coords_px[:, 0] *= np.float32(w)
            coords_px[:, 1] *= np.float32(h)

        pts5 = coords_px[[96, 97, 54, 76, 82]].copy()
        if rect0 is not None:
            boxes = rect0.reshape(1, 4).copy()
        else:
            min_xy = coords_px.min(axis=0)
            max_xy = coords_px.max(axis=0)
            span_w = max(4.0, float(max_xy[0] - min_xy[0]))
            span_h = max(4.0, float(max_xy[1] - min_xy[1]))
            boxes = np.asarray(
                [
                    [
                        max(0.0, float(min_xy[0]) - 0.04 * span_w),
                        max(0.0, float(min_xy[1]) - 0.12 * span_h),
                        min(float(w), float(max_xy[0]) + 0.04 * span_w),
                        min(float(h), float(max_xy[1]) + 0.02 * span_h),
                    ]
                ],
                dtype=np.float32,
            )
        kps = pts5.reshape(1, 5, 2)
        kps_valid = np.ones((1, 5), dtype=np.float32)

        s = self.input_size
        base_scale = min(float(s) / float(h), float(s) / float(w))
        if self.augment and random.random() < 0.85:
            face_span = float(max(boxes[0, 2] - boxes[0, 0], boxes[0, 3] - boxes[0, 1]))
            target_face_px = math.exp(random.uniform(math.log(12.0), math.log(320.0)))
            zoom = min(
                base_scale,
                max(10.0 / max(face_span, 1.0), target_face_px / max(face_span, 1.0)),
            )
            scale = max(min(base_scale, zoom), 12.0 / float(max(h, w, 1)))
        else:
            scale = base_scale

        nw = max(1, min(s, int(round(w * scale))))
        nh = max(1, min(s, int(round(h * scale))))
        if self.augment and (s - nw > 4 or s - nh > 4):
            pad_l = random.randint(0, max(0, s - nw))
            pad_t = random.randint(0, max(0, s - nh))
        else:
            pad_l = (s - nw) // 2
            pad_t = (s - nh) // 2

        pil_im = Image.fromarray(rgb, mode="RGB").resize((nw, nh), resample=Image.Resampling.BILINEAR)
        canvas = np.full((s, s, 3), self.pad_value, dtype=np.uint8)
        canvas[pad_t : pad_t + nh, pad_l : pad_l + nw] = np.asarray(pil_im, dtype=np.uint8)

        boxes = boxes * np.float32(scale)
        boxes[:, 0::2] += np.float32(pad_l)
        boxes[:, 1::2] += np.float32(pad_t)
        kps = kps * np.float32(scale)
        kps[:, :, 0] += np.float32(pad_l)
        kps[:, :, 1] += np.float32(pad_t)

        if self.augment and random.random() < 0.5:
            canvas = np.ascontiguousarray(canvas[:, ::-1, :])
            wf = np.float32(s)
            ox1 = boxes[:, 0].copy()
            boxes[:, 0] = wf - boxes[:, 2]
            boxes[:, 2] = wf - ox1
            kps[:, :, 0] = wf - kps[:, :, 0]
            kps = kps[:, [1, 0, 2, 4, 3], :]

        # Human-verified unoccluded WFLW faces (occ_attr == 0) provide genuine vis_target = 1.0!
        vis_target = np.ones((1, 5), dtype=np.float32)
        vis_valid = (
            np.ones((1, 5), dtype=np.float32)
            if occ_attr == 0
            else np.zeros((1, 5), dtype=np.float32)
        )
        blur_target = np.asarray([blur_lbl], dtype=np.float32)
        blur_valid = np.ones((1,), dtype=np.float32)
        if self.augment:
            canvas, vis_target, vis_valid, blur_target, blur_valid = (
                _apply_synthetic_occlusion_and_blur(
                    canvas,
                    boxes,
                    kps,
                    kps_valid,
                    vis_target,
                    vis_valid,
                    blur_target,
                    blur_valid,
                    occlude_prob=0.35,
                    blur_prob=0.0,
                )
            )

        if self.uint8_output:
            img_out = torch.from_numpy(
                np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.uint8)
            )
        else:
            img_f = canvas.astype(np.float32) * np.float32(1.0 / 255.0)
            img_out = torch.from_numpy(
                np.ascontiguousarray(img_f.transpose(2, 0, 1), dtype=np.float32)
            )
        target = _pack_omni_target(
            boxes,
            kps,
            kps_valid,
            vis_target=vis_target,
            vis_valid=vis_valid,
            blur_target=blur_target,
            blur_valid=blur_valid,
        )
        return (
            img_out,
            torch.from_numpy(target),
            False,
            torch.zeros((0, 4), dtype=torch.float32),
        )


def omni_collate(batch: list[Any]) -> OmniBatch:
    """Collate heterogeneous 2-tuple or 4-tuple samples into an `OmniBatch`.

    Args:
        batch: List of `(img, tgt)` or `(img, tgt, bg_valid, ignore_boxes)` items.

    Returns:
        Collated `OmniBatch`.
    """
    imgs: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    bg_flags: list[bool] = []
    ignores: list[torch.Tensor] = []
    for item in batch:
        if len(item) == 4:
            im, tgt, bg_ok, ign = item
            imgs.append(im)
            targets.append(tgt)
            bg_flags.append(bool(bg_ok))
            ignores.append(ign)
        else:
            im, tgt = item
            imgs.append(im)
            targets.append(tgt)
            bg_flags.append(True)
            ignores.append(torch.zeros((0, 4), dtype=torch.float32))
    return OmniBatch(
        images=torch.stack(imgs, dim=0),
        targets=targets,
        bg_valid_flags=bg_flags,
        ignore_boxes=ignores,
    )


def widerface_collate(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Backwards-compatible 2-tuple collate function for single-source WIDER FACE batches.

    Args:
        batch: List of `(image_chw_fp32, target_fp32)` pairs.

    Returns:
        Tuple `(images_bchw_fp32, list_of_targets_fp32)`.
    """
    imgs = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    return imgs, targets


_ = ConcatDataset
