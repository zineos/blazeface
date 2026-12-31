"""FP32 rotation geometry for six-dimensional pose supervision."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

__all__: tuple[str, ...] = (
    "euler_sincos",
    "euler_ypr_deg_to_rot6d",
    "gram_schmidt_rot6d_fp32",
    "pose_loss_elements",
    "pose_sample_weight",
    "rotate_pose_sample_in_plane",
    "select_pose_candidates",
)


def gram_schmidt_rot6d_fp32(rot6d: torch.Tensor) -> torch.Tensor:
    """Map `[N, 6]` 6D vectors to `[N, 3, 3]` right-handed `SO(3)` rotation matrices in FP32.

    Args:
        rot6d: FP32 tensor of shape `[N, 6]` containing columns `(a, b)`.

    Returns:
        Proper orthogonal matrices `[N, 3, 3]` with `det(R) = +1`.
    """
    rf = rot6d.to(dtype=torch.float32)
    a = rf[:, 0:3]
    b = rf[:, 3:6]
    # A missing first axis would amplify Euler gradients beyond FP16 range.
    na = torch.linalg.vector_norm(a, dim=-1, keepdim=True)
    unit_x = torch.zeros_like(a)
    unit_x[:, 0].fill_(1)
    u = torch.where(na >= 1e-6, a / na.clamp_min(1e-6), unit_x)
    h = b / torch.clamp(torch.linalg.vector_norm(b, ord=2, dim=-1, keepdim=True), min=1e-6)
    t = h - (u * h).sum(dim=-1, keepdim=True) * u
    t_norm = torch.linalg.vector_norm(t, ord=2, dim=-1, keepdim=True)
    # Deterministic perpendicular fallback if `a` and `b` become nearly collinear during step 0.
    use_x = torch.abs(u[:, 0]) < 0.9
    e_alt = torch.stack((use_x, ~use_x, torch.zeros_like(use_x)), dim=-1).float()
    t_fallback = e_alt - (u * e_alt).sum(dim=-1, keepdim=True) * u
    t_safe = torch.where(t_norm >= 1e-4, t, t_fallback)
    v = t_safe / torch.linalg.vector_norm(t_safe, dim=-1, keepdim=True).clamp_min(1e-6)
    w = torch.linalg.cross(u, v, dim=-1)
    return torch.stack((u, v, w), dim=-1)


def euler_sincos(r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover yaw and pitch/roll pairs for Rx(-pitch) Ry(yaw) Rz(roll).

    Args:
        r: FP32 rotation matrices of shape `[N, 3, 3]`.

    Returns:
        Yaw pairs and concatenated pitch and roll pairs, sine before cosine.
    """
    def radius(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # Clamping hypot alone still differentiates through 0/0 at an exact pole.
        y = y.masked_fill((x == 0) & (y == 0), 1e-4)
        return torch.hypot(x, y).clamp_min(1e-4)

    cy = radius(r[:, 0, 0], r[:, 0, 1])
    pitch_norm = radius(r[:, 1, 2], r[:, 2, 2])
    yaw = torch.stack((r[:, 0, 2], cy), -1)
    pr = torch.stack((r[:, 1, 2] / pitch_norm, r[:, 2, 2] / pitch_norm,
                      -r[:, 0, 1] / cy, r[:, 0, 0] / cy), -1)
    return yaw, pr


def euler_ypr_deg_to_rot6d(
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
) -> np.ndarray:
    """Convert verified dataset yaw, pitch, roll angles to the first two rotation columns."""
    y, p, r = map(lambda angle: math.radians(float(angle)), (yaw_deg, -pitch_deg, roll_deg))
    cx, sx = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(r), math.sin(r)
    rx = np.array([[1., 0., 0.], [0., cx, -sx], [0., sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0., sy], [0., 1., 0.], [-sy, 0., cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0.], [sz, cz, 0.], [0., 0., 1.]], dtype=np.float64)
    rot = rx @ ry @ rz
    return np.asarray([rot[0, 0], rot[1, 0], rot[2, 0],
                       rot[0, 1], rot[1, 1], rot[2, 1]], dtype=np.float32)


def pose_loss_elements(
    rot6d_pred: torch.Tensor, rot6d_gt: torch.Tensor, r_pred: torch.Tensor, r_gt: torch.Tensor,
) -> torch.Tensor:
    """Combine SO(3), wrapped Euler, and raw-column conditioning errors."""
    del rot6d_gt
    r_pred, r_gt = r_pred.float(), r_gt.float()
    chordal = 0.25 * (r_gt - r_pred).square().sum((-2, -1))
    geodesic_rad = (2 * chordal + 1e-6).sqrt() - 1e-3
    rot_l1 = F.smooth_l1_loss(r_pred, r_gt, beta=0.05, reduction="none").mean((-2, -1))
    a, b = rot6d_pred.float().split(3, dim=-1)
    na, nb = torch.linalg.vector_norm(a, dim=-1), torch.linalg.vector_norm(b, dim=-1)
    ortho = ((a * b).sum(-1) / (na * nb).clamp_min(1e-4)).square()
    reg = (na - 1).square() + (nb - 1).square() + ortho

    yaw_p, pr_p = euler_sincos(r_pred)
    yaw_g, pr_g = euler_sincos(r_gt)
    non_pole = (yaw_g[:, 1] >= 0.05).float()
    yaw_sc = F.smooth_l1_loss(yaw_p, yaw_g, beta=0.05, reduction="none").sum(-1)
    pr_error = F.smooth_l1_loss(pr_p, pr_g, beta=0.05, reduction="none")
    pitch_sc, roll_sc = pr_error[:, :2].sum(-1), pr_error[:, 2:].sum(-1)
    pr_sc = (1.5 * pitch_sc + roll_sc) * non_pole
    return geodesic_rad + 0.5 * chordal + 0.5 * rot_l1 + 0.10 * reg + 0.45 * (yaw_sc + pr_sc)


def pose_sample_weight(yaw_deg: float, pitch_deg: float, roll_deg: float) -> float:
    """Rebalance training samples using only their annotated pose angles."""
    yaw, pitch, roll = abs(yaw_deg), abs(pitch_deg), abs(roll_deg)
    base = 1.15 if yaw < 30.0 else (1.00 if yaw < 60.0 else 0.65)
    tilt = 1.45 if pitch >= 20.0 or roll >= 18.0 else 1.0
    return round(base * tilt, 6)


def rotate_pose_sample_in_plane(
    rgb: np.ndarray,
    box_xyxy: np.ndarray,
    kps_5x2: np.ndarray,
    lm68_2x68: np.ndarray,
    rot6d: np.ndarray,
    theta_deg: float,
    *,
    pad_value: int = 114,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rotate pixels, landmarks, box geometry, and 6D pose in the camera plane."""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = np.asarray(box_xyxy, dtype=np.float64).reshape(4)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    theta = math.radians(float(theta_deg))
    c, s = math.cos(theta), math.sin(theta)
    matrix = np.asarray([[c, -s], [s, c]], dtype=np.float64)

    rotated_rgb = np.asarray(
        Image.fromarray(rgb, mode="RGB").rotate(
            -float(theta_deg), resample=Image.Resampling.BILINEAR,
            center=(cx, cy), fillcolor=(pad_value, pad_value, pad_value),
        ),
        dtype=np.uint8,
    )

    def points(xy: np.ndarray) -> np.ndarray:
        return np.asarray((np.asarray(xy, dtype=np.float64) - (cx, cy)) @ matrix.T + (cx, cy),
                          dtype=np.float32)

    rotated_kps = points(kps_5x2).reshape(5, 2)
    landmarks = np.asarray(lm68_2x68, dtype=np.float64).reshape(2, 68)
    rotated_lm = points(landmarks.T).T
    lx1, ly1 = landmarks[0].min(), landmarks[1].min()
    lx2, ly2 = landmarks[0].max(), landmarks[1].max()
    lw, lh = lx2 - lx1, ly2 - ly1
    face_w, face_h = x2 - x1, y2 - y1
    belongs = (
        lx1 >= x1 - 0.5 * face_w and ly1 >= y1 - 0.5 * face_h
        and lx2 <= x2 + 0.5 * face_w and ly2 <= y2 + 0.5 * face_h
    )
    if lw > 1.0 and lh > 1.0 and belongs:
        margins = np.clip(
            np.asarray([(lx1 - x1) / lw, (ly1 - y1) / lh,
                        (x2 - lx2) / lw, (y2 - ly2) / lh]),
            0.02, 0.25,
        )
        rlx1, rly1 = rotated_lm[0].min(), rotated_lm[1].min()
        rlx2, rly2 = rotated_lm[0].max(), rotated_lm[1].max()
        rw, rh = rlx2 - rlx1, rly2 - rly1
        rotated_box = np.asarray(
            [rlx1 - margins[0] * rw, rly1 - margins[1] * rh,
             rlx2 + margins[2] * rw, rly2 + margins[3] * rh], dtype=np.float32,
        )
    else:
        corners = np.asarray([[x1, y1], [x2, y1], [x1, y2], [x2, y2]])
        rotated_corners = points(corners)
        rotated_box = np.asarray(
            [rotated_corners[:, 0].min(), rotated_corners[:, 1].min(),
             rotated_corners[:, 0].max(), rotated_corners[:, 1].max()], dtype=np.float32,
        )
    rotated_box[[0, 2]] = np.clip(rotated_box[[0, 2]], 0, w)
    rotated_box[[1, 3]] = np.clip(rotated_box[[1, 3]], 0, h)
    if rotated_box[2] - rotated_box[0] <= 4.0 or rotated_box[3] - rotated_box[1] <= 4.0:
        return rgb, np.asarray(box_xyxy, dtype=np.float32).copy(), \
            np.asarray(kps_5x2, dtype=np.float32).copy(), \
            np.asarray(lm68_2x68, dtype=np.float32).copy(), \
            np.asarray(rot6d, dtype=np.float32).copy()

    original_shape = np.asarray(rot6d).shape
    columns = np.asarray(rot6d, dtype=np.float32).reshape(-1, 6).copy()
    for start in (0, 3):
        ux, uy = columns[:, start].copy(), columns[:, start + 1].copy()
        columns[:, start] = c * ux - s * uy
        columns[:, start + 1] = s * ux + c * uy
    return rotated_rgb, rotated_box, rotated_kps, rotated_lm, columns.reshape(original_shape)


def _decode_candidate_boxes(
    centers: torch.Tensor, strides: torch.Tensor, ltrb: torch.Tensor,
) -> torch.Tensor:
    offset = ltrb.clamp(min=-32.0, max=64.0)
    x1 = centers[..., 0] - offset[..., 0] * strides
    y1 = centers[..., 1] - offset[..., 1] * strides
    x2 = centers[..., 0] + offset[..., 2] * strides
    y2 = centers[..., 1] + offset[..., 3] * strides
    mid_x, mid_y = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    half_w = 0.5 * (x2 - x1).clamp_min(0.25)
    half_h = 0.5 * (y2 - y1).clamp_min(0.25)
    return torch.stack((mid_x - half_w, mid_y - half_h, mid_x + half_w, mid_y + half_h), -1)


def _pose_candidate_geometry(
    probs: torch.Tensor,
    offsets: torch.Tensor,
    centers: torch.Tensor,
    strides: torch.Tensor,
    gt: torch.Tensor,
    batch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return top-K candidate cells, scores, IoUs, NMS survivors, and pose eligibility."""
    k = min(48, probs.shape[1])
    top_scores, top_cells = probs.topk(k, dim=1)
    scores, cells = top_scores[batch], top_cells[batch]
    if k == 0:
        empty = scores.bool()
        return cells, scores, scores, empty, empty
    pred = _decode_candidate_boxes(centers[cells], strides[cells], offsets[batch[:, None], cells])
    lower = torch.maximum(pred[..., :2], gt[:, None, :2])
    upper = torch.minimum(pred[..., 2:], gt[:, None, 2:4])
    inter = (upper - lower).clamp_min(0).prod(-1)
    pred_area = (pred[..., 2:] - pred[..., :2]).clamp_min(0).prod(-1)
    gt_area = (gt[:, 2:4] - gt[:, :2]).clamp_min(0).prod(-1)
    iou = inter / (pred_area + gt_area[:, None] - inter).clamp_min(1e-6)

    pair_lower = torch.maximum(pred[:, :, None, :2], pred[:, None, :, :2])
    pair_upper = torch.minimum(pred[:, :, None, 2:], pred[:, None, :, 2:])
    pair_inter = (pair_upper - pair_lower).clamp_min(0).prod(-1)
    pair_area = pred_area
    pair_iou = pair_inter / (pair_area[:, :, None] + pair_area[:, None, :] - pair_inter).clamp_min(1e-6)
    suppressed = torch.zeros_like(scores, dtype=torch.bool)
    kept: list[torch.Tensor] = []
    slots = torch.arange(k, device=probs.device)
    for col in range(k):
        keep_col = ~suppressed[:, col]
        kept.append(keep_col)
        later = slots > col
        suppressed = suppressed | (
            keep_col[:, None] & (pair_iou[:, col, :] > 0.45) & later[None, :]
        )
    keep = torch.stack(kept, dim=1)
    eligible = (iou >= 0.30) & (gt[:, 35:36] > 0)
    return cells, scores, iou, keep, eligible


@torch.no_grad()
def select_pose_candidates(
    probs: torch.Tensor,
    offsets: torch.Tensor,
    centers: torch.Tensor,
    strides: torch.Tensor,
    gt: torch.Tensor,
    batch: torch.Tensor,
    local_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select static top-K O2M pose candidates and conserve per-face pose mass.

    Returns candidate anchor IDs, per-candidate weights, pose eligibility by GT,
    and the highest-score overlapping anchor for compatibility diagnostics.
    """
    cells, scores, iou, keep, eligible = _pose_candidate_geometry(
        probs, offsets, centers, strides, gt, batch,
    )
    k = cells.shape[1]
    has_any = eligible.any(dim=1)
    if k == 0:
        return cells, scores, has_any, cells.new_zeros((gt.shape[0],), dtype=torch.long)
    score_slot = scores.masked_fill(~eligible, -1.0).argmax(dim=1, keepdim=True)
    surv_elig = eligible & keep & (scores >= 0.04)
    eval_slot = iou.masked_fill(~surv_elig, -1.0).argmax(dim=1, keepdim=True)
    eval_slot = torch.where(surv_elig.any(dim=1, keepdim=True), eval_slot, score_slot)
    multi_elig = eligible & (scores >= 0.025)
    raw_multi = torch.where(multi_elig, iou.square() * scores.clamp_min(1e-4).sqrt(), 0.0)
    multi = raw_multi / raw_multi.sum(dim=1, keepdim=True).clamp_min(1e-8)
    fallback = F.one_hot(score_slot[:, 0], num_classes=k).to(dtype=multi.dtype)
    multi = torch.where(multi_elig.any(dim=1, keepdim=True), multi, fallback)

    has_local = local_weight > 0
    scale = torch.where(has_local, local_weight, gt[:, 35] / 0.70)
    scale = scale * has_any
    eval_one_hot = F.one_hot(eval_slot[:, 0], num_classes=k).to(dtype=multi.dtype)
    score_one_hot = F.one_hot(score_slot[:, 0], num_classes=k).to(dtype=multi.dtype)
    weights = scale[:, None] * (0.30 * eval_one_hot + 0.25 * score_one_hot + 0.15 * multi)
    score_anchor = cells.gather(1, score_slot).squeeze(1)
    return cells, weights, has_any, score_anchor
