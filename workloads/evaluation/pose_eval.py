"""Zero-leakage held-out 3D Head Pose (`atan2` geodesic + Euler MAE) & RLE uncertainty evaluator."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from blazeface.config import DecodeConfig
from blazeface.runtime import Session
from blazeface.types import VALID_ROTATION
from PIL import Image

__all__: tuple[str, ...] = (
    "PoseEvalReport",
    "evaluate_session_on_aflw2000",
    "geodesic_angle_degrees",
    "quaternion_xyzw_to_rotmat",
)

# Canonical 5-point indices in AFLW 21-point landmarks: (left_eye, right_eye, nose, mouth_l, mouth_r)
_AFLW21_FIVE_POINT_INDICES: tuple[int, int, int, int, int] = (7, 10, 14, 17, 19)


@dataclass(frozen=True, slots=True)
class PoseEvalReport:
    """Held-out `AFLW2000-3D` 3D head orientation and Laplace RLE uncertainty calibration report.

    Attributes:
        geodesic_mae_deg: Mean `atan2` geodesic angular error on `SO(3)` in degrees.
        euler_mae_deg: Mean `(pitch + yaw + roll) / 3` absolute Euler error in degrees.
        pitch_mae_deg: Mean absolute pitch error in degrees.
        yaw_mae_deg: Mean absolute yaw error in degrees.
        roll_mae_deg: Mean absolute roll error in degrees.
        recall_rate: Fraction of held-out faces matched by the detector (`IoU >= 0.3`).
        mean_scale_px: Mean predicted 2D Laplace uncertainty scale `b_px` in source pixels.
        empirical_cov_4px: Empirical fraction of landmarks within `||e_k||_inf <= 4 px`.
        predicted_cov_4px: Mean predicted Laplace coverage probability at `4 px` tolerance.
        images_evaluated: Total held-out benchmark images evaluated.
        total_images: Evaluated images, including misses.
        angle_eligible_images: Images satisfying the Euler angle filter before matching.
        matched_images: Matches with a valid rotation.
        matched_eligible_images: Valid matches contributing to Euler error.
        yaw_bucket_euler_mae_deg: Mean Euler error by absolute yaw, 180 for an empty bucket.
    """

    geodesic_mae_deg: float
    euler_mae_deg: float
    pitch_mae_deg: float
    yaw_mae_deg: float
    roll_mae_deg: float
    recall_rate: float
    mean_scale_px: float
    empirical_cov_4px: float
    predicted_cov_4px: float
    images_evaluated: int
    total_images: int = 0
    angle_eligible_images: int = 0
    matched_images: int = 0
    matched_eligible_images: int = 0
    yaw_bucket_euler_mae_deg: dict[str, float] | None = None


def quaternion_xyzw_to_rotmat(q_xyzw: tuple[float, float, float, float]) -> np.ndarray:
    """Convert unit quaternion `(x, y, z, w)` to `float64[3, 3]` rotation matrix `R`.

    Args:
        q_xyzw: Canonical unit quaternion `(qx, qy, qz, qw)`.

    Returns:
        `float64[3, 3]` proper orthogonal matrix.
    """
    x, y, z, w = (float(v) for v in q_xyzw)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _gt_ypr_deg_to_rotmat(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    y = math.radians(float(yaw_deg))
    p = math.radians(-float(pitch_deg))
    r = math.radians(float(roll_deg))
    cx, sx = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(r), math.sin(r)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rx @ ry @ rz


def _rotmat_to_dataset_ypr_deg(rot: np.ndarray) -> tuple[float, float, float]:
    """Invert `R = R_x(-pitch) @ R_y(yaw) @ R_z(roll)` back to `(yaw_deg, pitch_deg, roll_deg)`."""
    sy = math.hypot(float(rot[0, 0]), float(rot[0, 1]))
    yaw = math.atan2(float(rot[0, 2]), sy)
    if sy > 1e-6:
        pitch = -math.atan2(-float(rot[1, 2]), float(rot[2, 2]))
        roll = math.atan2(-float(rot[0, 1]), float(rot[0, 0]))
    else:
        pitch = -math.atan2(float(rot[2, 1]), float(rot[1, 1]))
        roll = 0.0
    rad2deg = 180.0 / math.pi
    return yaw * rad2deg, pitch * rad2deg, roll * rad2deg


def geodesic_angle_degrees(r_gt: np.ndarray, r_pred: np.ndarray) -> float:
    """Compute numerically stable `atan2` geodesic distance on `SO(3)` in degrees.

    Args:
        r_gt: Ground-truth `3x3` rotation matrix.
        r_pred: Predicted `3x3` rotation matrix.

    Returns:
        Geodesic angle `theta` in `[0.0, 180.0]` degrees.
    """
    r_delta = r_gt.T @ r_pred
    skew_x = float(r_delta[2, 1] - r_delta[1, 2])
    skew_y = float(r_delta[0, 2] - r_delta[2, 0])
    skew_z = float(r_delta[1, 0] - r_delta[0, 1])
    sin_term = 0.5 * math.sqrt(skew_x * skew_x + skew_y * skew_y + skew_z * skew_z)
    cos_term = 0.5 * (float(np.trace(r_delta)) - 1.0)
    return math.atan2(sin_term, cos_term) * (180.0 / math.pi)


def _wrap_angle_diff_deg(a: float, b: float) -> float:
    diff = (a - b + 180.0) % 360.0 - 180.0
    return abs(diff)


def _box_iou_1d(a: tuple[float, float, float, float], b: list[float]) -> float:
    ix1 = max(a[0], float(b[0]))
    iy1 = max(a[1], float(b[1]))
    ix2 = min(a[2], float(b[2]))
    iy2 = min(a[3], float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / (area_a + area_b - inter)


def evaluate_session_on_aflw2000(
    session: Session,
    aflw2000_json_path: str | Path,
    aflw2000_images_dir: str | Path,
    *,
    score_threshold: float = 0.05,
    min_match_iou: float = 0.30,
    nms_free: bool = False,
    max_images: int | None = None,
) -> PoseEvalReport:
    """Evaluate `Session.perceive_rgb` (`128B` ABI) on strictly held-out `AFLW2000-3D`.

    Follows the standard `6DRepNet / HopeNet` protocol restricting Euler evaluation to faces
    with ground-truth angles in `[-99, +99]` degrees.

    Args:
        session: Initialized Omni-32 BlazeFace `Session`.
        aflw2000_json_path: Path to `val_AFLW2000.json`.
        aflw2000_images_dir: Root directory containing extracted `AFLW2000` JPEGs.
        score_threshold: Detection confidence floor (`0.05`).
        min_match_iou: Minimum box IoU with ground-truth face (`0.30` default).
        nms_free: Evaluate using `BF_DECODE_FLAG_NMS_FREE` One-to-One decoding.
        max_images: Optional subset cap for micro-loop smoke checks.

    Returns:
        `PoseEvalReport` summarizing `SO(3)` geodesic error, Euler MAE, and RLE calibration.
    """
    meta: dict[str, Any] = json.loads(Path(aflw2000_json_path).read_text(encoding="utf-8"))
    img_root = Path(aflw2000_images_dir)
    file_map: dict[str, Path] = {}
    if img_root.is_dir():
        for p in img_root.rglob("*.jpg"):
            file_map[p.name] = p

    dec_cfg = DecodeConfig(
        score_threshold=score_threshold,
        nms_iou_threshold=0.45,
        top_k_pre_nms=4096,
        max_detections=64,
        clip_to_source=True,
        nms_free=nms_free,
    )

    geodesics: list[float] = []
    pitch_errs: list[float] = []
    yaw_errs: list[float] = []
    roll_errs: list[float] = []
    scales_px: list[float] = []
    emp_cov4: list[float] = []
    pred_cov4: list[float] = []

    evaluated = 0
    matched = 0
    eligible = 0
    bucket_errors: dict[str, list[float]] = {"0_30": [], "30_60": [], "60_99": []}

    for fname, ann in meta.items():
        if max_images is not None and evaluated >= max_images:
            break
        yaw_gt, pitch_gt, roll_gt = (float(v) for v in ann["pose"])
        img_p = file_map.get(Path(fname).name)
        if img_p is None:
            cand = img_root / fname
            if cand.is_file():
                img_p = cand
            else:
                continue

        with Image.open(img_p) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        percs = session.perceive_rgb(rgb, decode_config=dec_cfg)
        evaluated += 1
        angle_ok = max(abs(yaw_gt), abs(pitch_gt), abs(roll_gt)) <= 99.0 and abs(yaw_gt) <= 89.0
        eligible += int(angle_ok)

        gt_box = [float(v) for v in ann["bbox"]]
        best_p = None
        best_iou = 0.0
        for p in percs:
            d = p.detection
            iou = _box_iou_1d((d.x1, d.y1, d.x2, d.y2), gt_box)
            if iou > best_iou:
                best_iou = iou
                best_p = p

        if best_p is None or best_iou < min_match_iou or (best_p.valid_mask & VALID_ROTATION) == 0:
            continue

        matched += 1
        r_gt = _gt_ypr_deg_to_rotmat(yaw_gt, pitch_gt, roll_gt)
        r_pred = quaternion_xyzw_to_rotmat(best_p.rotation_xyzw)
        geodesics.append(geodesic_angle_degrees(r_gt, r_pred))

        yaw_p, pitch_p, roll_p = _rotmat_to_dataset_ypr_deg(r_pred)
        yaw_gt_c, pitch_gt_c, roll_gt_c = _rotmat_to_dataset_ypr_deg(r_gt)
        if angle_ok:
            yaw_errs.append(_wrap_angle_diff_deg(yaw_p, yaw_gt_c))
            pitch_errs.append(_wrap_angle_diff_deg(pitch_p, pitch_gt_c))
            roll_errs.append(_wrap_angle_diff_deg(roll_p, roll_gt_c))
            bucket = "0_30" if abs(yaw_gt) < 30 else "30_60" if abs(yaw_gt) < 60 else "60_99"
            bucket_errors[bucket].append((yaw_errs[-1] + pitch_errs[-1] + roll_errs[-1]) / 3.0)

        scales_px.extend(float(s) for s in best_p.scale_px if s > 0.0)
        cov_probs = best_p.landmark_coverage_probability(tolerance_px=4.0)

        lm_raw = np.asarray(ann.get("landmarks", []), dtype=np.float64)
        if lm_raw.shape == (2, 68):
            xs, ys = lm_raw[0], lm_raw[1]
            gt5 = [
                (float(xs[36:42].mean()), float(ys[36:42].mean())),
                (float(xs[42:48].mean()), float(ys[42:48].mean())),
                (float(xs[30]), float(ys[30])),
                (float(xs[48]), float(ys[48])),
                (float(xs[54]), float(ys[54])),
            ]
            for k, ((px, py), (gx, gy)) in enumerate(zip(best_p.detection.landmarks, gt5)):
                emp_cov4.append(1.0 if max(abs(px - gx), abs(py - gy)) <= 4.0 else 0.0)
                pred_cov4.append(float(cov_probs[k]))
        elif lm_raw.shape == (2, 21):
            xs, ys = lm_raw[0], lm_raw[1]
            for k, idx21 in enumerate(_AFLW21_FIVE_POINT_INDICES):
                gx = float(xs[idx21])
                gy = float(ys[idx21])
                if gx > 1.0 and gy > 1.0:
                    px, py = best_p.detection.landmarks[k]
                    emp_cov4.append(1.0 if max(abs(px - gx), abs(py - gy)) <= 4.0 else 0.0)
                    pred_cov4.append(float(cov_probs[k]))
        else:
            pred_cov4.extend(float(c) for c in cov_probs)

    if evaluated == 0:
        raise FileNotFoundError(
            f"Evaluated 0 held-out AFLW2000-3D images under {img_root} (json={aflw2000_json_path})"
        )

    p_mae = float(np.mean(pitch_errs)) if pitch_errs else 180.0
    y_mae = float(np.mean(yaw_errs)) if yaw_errs else 180.0
    r_mae = float(np.mean(roll_errs)) if roll_errs else 180.0
    return PoseEvalReport(
        geodesic_mae_deg=float(np.mean(geodesics)) if geodesics else 180.0,
        euler_mae_deg=(p_mae + y_mae + r_mae) / 3.0,
        pitch_mae_deg=p_mae,
        yaw_mae_deg=y_mae,
        roll_mae_deg=r_mae,
        recall_rate=float(matched) / float(max(1, evaluated)),
        mean_scale_px=float(np.mean(scales_px)) if scales_px else 0.0,
        empirical_cov_4px=float(np.mean(emp_cov4)) if emp_cov4 else 0.0,
        predicted_cov_4px=float(np.mean(pred_cov4)) if pred_cov4 else 0.0,
        images_evaluated=evaluated,
        total_images=evaluated,
        angle_eligible_images=eligible,
        matched_images=matched,
        matched_eligible_images=len(yaw_errs),
        yaw_bucket_euler_mae_deg={
            key: float(np.mean(values)) if values else 180.0
            for key, values in bucket_errors.items()
        },
    )
