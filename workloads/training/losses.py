"""Uncapped sparse TAL + Hall adaptive O2O dual assignment + FP32 Omni-32 multi-task losses."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from blazeface.types import OMNI_FIELDS_PER_CELL
from scipy.optimize import linear_sum_assignment
from workloads.training.matching import match_sparse
from workloads.training.rotation import (
    gram_schmidt_rot6d_fp32,
    pose_loss_elements,
    select_pose_candidates,
)

__all__: tuple[str, ...] = (
    "DetectionAssignments",
    "HeadAssignments",
    "OMNI_TARGET_COLUMNS",
    "LossBreakdown",
    "TinyAwareDetectionLoss",
    "gram_schmidt_rot6d_fp32",
)

OMNI_TARGET_COLUMNS: int = 38
_CANDIDATES_PER_GT: int = 28
_ANCHOR_COST_BIAS: float = 1e-9


@dataclass(frozen=True, slots=True)
class HeadAssignments:
    """Detached matcher results and supervised logit gradient energy.

    Attributes:
        positive: Boolean winner mask, flattened across P3, P4, P5.
        gt_index: Matched row within the image's target tensor.
        iou: IoU of the winner with its matched ground truth.
        qfl_energy: Per-image sum of squared derivatives of normalized QFL.
        overlap: Optional all-GT IoU maxima and near-tiny mask shared with KD.
        primary: A2 O2M highest-IoU winner per GT, lowest anchor ID on ties.
        unrepresented_halo: A2 2x2 stencils of tiny GTs without an O2M winner.
    """

    positive: torch.Tensor
    gt_index: torch.Tensor
    iou: torch.Tensor
    qfl_energy: torch.Tensor
    overlap: tuple[torch.Tensor, torch.Tensor] | None = None
    primary: torch.Tensor | None = None
    unrepresented_halo: torch.Tensor | None = None

    def _select(self, rows: torch.Tensor) -> HeadAssignments:
        return HeadAssignments(
            self.positive.index_select(0, rows), self.gt_index.index_select(0, rows),
            self.iou.index_select(0, rows), self.qfl_energy.index_select(0, rows),
            None if self.overlap is None else tuple(t.index_select(0, rows) for t in self.overlap),
            None if self.primary is None else self.primary.index_select(0, rows),
            None if self.unrepresented_halo is None else self.unrepresented_halo.index_select(0, rows),
        )


@dataclass(frozen=True, slots=True)
class DetectionAssignments:
    """One batch's matcher state, shared without re-running assignment for KD.

    Attributes:
        o2m: One-to-many matcher results.
        o2o: Optional one-to-one matcher results.
        valid: Full-scene cells outside ignored annotations.
        tiny_halo: Union of tiny faces' clamped 2x2 candidates on each level.
        kd_weight: Outer loss multiplier used when calibrating logit gradients.
    """

    o2m: HeadAssignments
    o2o: HeadAssignments | None
    valid: torch.Tensor
    tiny_halo: torch.Tensor
    kd_weight: float

    def select(self, rows: torch.Tensor) -> DetectionAssignments:
        """Select annotated images while preserving within-image target indices.

        Args:
            rows: Image indices in teacher batch order.

        Returns:
            Assignment state restricted to the teacher batch.
        """
        return DetectionAssignments(
            self.o2m._select(rows), self.o2o._select(rows) if self.o2o is not None else None,
            self.valid.index_select(0, rows), self.tiny_halo.index_select(0, rows), self.kd_weight,
        )


@torch.no_grad()
def _focal_derivative(probability: torch.Tensor, target: torch.Tensor, bce: torch.Tensor) -> torch.Tensor:
    """Differentiate (p-y)^2 BCE directly w.r.t. the logit."""
    difference = probability - target
    return difference.pow(3) + 2 * difference * probability * (1 - probability) * bce


def _halo_mask(stencil: torch.Tensor, include: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Union selected GT stencils, preserving protection at shared cells."""
    hits = torch.zeros(grid.numel(), device=grid.device, dtype=torch.int32)
    hits.scatter_add_(0, stencil.flatten(), include.int()[:, None].expand_as(stencil).flatten())
    return hits.view_as(grid) > 0


def _scale_preference(scale: torch.Tensor, strides: torch.Tensor) -> torch.Tensor:
    """Return bounded squared log distance to each receptive-field band."""
    lower = torch.where(strides == 32, 96.0, torch.where(strides == 16, 32.0, 0.0))
    upper = torch.where(strides == 8, 64.0, torch.where(strides == 16, 160.0, torch.inf))
    nearest = torch.minimum(torch.maximum(scale, lower), upper)
    return (0.15 * torch.log(scale / nearest).square()).clamp_max(0.6)


def _anchor_cost(cost: float, anchor_id: int) -> float:
    """Apply the same FP64 anchor penalty to singleton and Hungarian edges."""
    return float(cost) + _ANCHOR_COST_BIAS * float(anchor_id)


@dataclass(frozen=True, slots=True)
class LossBreakdown:
    """Detached scalar loss components for Stage A and Stage B training telemetry.

    Attributes:
        total: Total differentiable objective tensor.
        qfl: Quality Focal Loss scalar tensor (sum of O2O and O2M when active).
        box_ciou: CIoU + positive-size box regression loss scalar tensor.
        box_nwd: Normalized Wasserstein Distance tiny-face loss scalar tensor.
        landmarks: Coordinate WingLoss + 2D Laplace RLE uncertainty loss scalar tensor.
        visibility: Masked per-landmark occlusion visibility BCE loss scalar tensor.
        pose: Masked FP32 angular, chordal and matrix loss for head rotation.
        blur: Masked face-level blur BCE loss scalar tensor.
        aux_p2: Auxiliary stride-4 tiny-face supervision loss scalar tensor.
        kd: Optional SCRFD scale-balanced feature distillation loss scalar tensor.
        o2o_unmatched_gts: Count of unmatched GTs after Hall adaptive neighborhood expansion.
    """

    total: torch.Tensor
    qfl: torch.Tensor
    box_ciou: torch.Tensor
    box_nwd: torch.Tensor
    landmarks: torch.Tensor
    visibility: torch.Tensor
    pose: torch.Tensor
    blur: torch.Tensor
    aux_p2: torch.Tensor
    kd: torch.Tensor
    o2o_unmatched_gts: int | torch.Tensor = 0


# Keep the private name for callers that used the former pose helper directly.
_pose_loss_elements = pose_loss_elements


def _pose_cell_weights(
    p_pos: torch.Tensor, pos_qtgt: torch.Tensor, selected: torch.Tensor,
    matched_gt_ids: torch.Tensor, g_total: int,
) -> torch.Tensor:
    """Weight local O2M winners per face, retaining all candidates for low-IoU faces."""
    high = (pos_qtgt >= 0.45).float()
    hits = p_pos.new_zeros(g_total, dtype=torch.float32)
    hits.scatter_add_(0, matched_gt_ids, high * selected)
    eff_q = torch.where(hits[matched_gt_ids] > 0, pos_qtgt * high, pos_qtgt)
    raw_w = (p_pos.pow(6) * eff_q.square()).clamp_min(1e-6) * selected
    gt_denom = p_pos.new_zeros(g_total, dtype=torch.float32)
    gt_denom.scatter_add_(0, matched_gt_ids, raw_w)
    return raw_w / gt_denom[matched_gt_ids].clamp_min(1e-6)


def _decode_boxes_elements(
    centers_xy: torch.Tensor,
    strides: torch.Tensor,
    ltrb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode signed `ltrb` offsets into boxes and return raw stride widths/heights."""
    ltrb_safe = torch.clamp(ltrb, min=-32.0, max=64.0)
    raw_w_s = ltrb_safe[:, 0] + ltrb_safe[:, 2]
    raw_h_s = ltrb_safe[:, 1] + ltrb_safe[:, 3]
    raw_x1 = centers_xy[:, 0] - ltrb_safe[:, 0] * strides
    raw_y1 = centers_xy[:, 1] - ltrb_safe[:, 1] * strides
    raw_x2 = centers_xy[:, 0] + ltrb_safe[:, 2] * strides
    raw_y2 = centers_xy[:, 1] + ltrb_safe[:, 3] * strides
    mid_x = 0.5 * (raw_x1 + raw_x2)
    mid_y = 0.5 * (raw_y1 + raw_y2)
    half_w = 0.5 * torch.clamp(raw_x2 - raw_x1, min=0.25)
    half_h = 0.5 * torch.clamp(raw_y2 - raw_y1, min=0.25)
    boxes = torch.stack((mid_x - half_w, mid_y - half_h, mid_x + half_w, mid_y + half_h), dim=-1)
    return boxes, raw_w_s, raw_h_s


def _overlap(boxes: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """Compare each GT row with every decoded cell from that image."""
    lower = torch.maximum(boxes[..., :2], truth[:, None, :2])
    upper = torch.minimum(boxes[..., 2:], truth[:, None, 2:])
    intersection = (upper - lower).clamp_min(0).prod(-1)
    area = (boxes[..., 2:] - boxes[..., :2]).clamp_min(0).prod(-1)
    gt_area = (truth[:, 2:] - truth[:, :2]).clamp_min(0).prod(-1)
    return intersection / (area + gt_area[:, None] - intersection).clamp_min(1e-6)


def _pose_rows(gt: torch.Tensor, device: torch.device) -> torch.Tensor:
    # Compact CPU labels before upload. Device-resident labels use a fixed-size mask
    # because nonzero() would synchronize the stream to read the number of rows.
    if gt.device.type == "cpu":
        return torch.where(gt[:, 35] > 0)[0].to(device, non_blocking=True)
    return torch.arange(gt.shape[0], device=device)


@torch.no_grad()
def _pose_leaders(
    probs: torch.Tensor, offsets: torch.Tensor, centers: torch.Tensor, strides: torch.Tensor,
    gt: torch.Tensor, batch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find the highest-scoring top-64 overlap for legacy diagnostic callers."""
    _, _, valid, leader = select_pose_candidates(
        probs, offsets, centers, strides, gt, batch,
        torch.zeros((gt.shape[0],), device=gt.device, dtype=torch.float32),
    )
    return leader, valid


@torch.no_grad()
def _overlap_summary(
    offsets: torch.Tensor, centers: torch.Tensor, strides: torch.Tensor,
    gt_boxes: torch.Tensor, gt_batch: torch.Tensor, represented: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Reduce GT chunks to per-cell maxima, near-tiny and attenuation masks."""
    batch_size, cells = offsets.shape[:2]
    maximum = offsets.new_zeros((batch_size, cells), dtype=torch.float32)
    tiny = torch.zeros_like(maximum, dtype=torch.float32)
    other = None
    if represented is not None:
        other = torch.zeros_like(maximum, dtype=torch.float32)
    if not gt_boxes.shape[0]:
        return maximum, tiny.bool(), None
    decoded, _, _ = _decode_boxes_elements(
        centers.repeat(batch_size, 1), strides.repeat(batch_size), offsets.flatten(0, 1)
    )
    boxes = decoded.view(batch_size, cells, 4)
    sizes = (gt_boxes[:, 2:] - gt_boxes[:, :2]).clamp_min(0).prod(1).sqrt()
    for start in range(0, gt_boxes.shape[0], 64):
        section = slice(start, start + 64)
        batch = gt_batch[section]
        iou = _overlap(boxes[batch], gt_boxes[section])
        index = batch[:, None].expand_as(iou)
        maximum.scatter_reduce_(0, index, iou, reduce="amax")
        tiny.scatter_reduce_(0, index, iou * (sizes[section] <= 16)[:, None], reduce="amax")
        if represented is not None and other is not None:
            ineligible = (sizes[section] < 20) | ~represented[section]
            other.scatter_reduce_(0, index, iou * ineligible[:, None], reduce="amax")
    # A tie with a smaller or unrepresented face retains the full negative loss.
    attenuate = None if other is None else (maximum >= 0.50) & (maximum > other)
    return maximum, tiny >= 0.10, attenuate


def _gather_positive_fields(
    heads: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    level_offsets: tuple[int, int, int],
    batch: torch.Tensor,
    anchors: torch.Tensor,
    *,
    start: int = 1,
    stop: int | None = None,
) -> torch.Tensor:
    """Gather non-classification fields in matcher order without reading CUDA counts."""
    channels = torch.arange(start, heads[0].shape[1] if stop is None else stop, device=batch.device)
    # Keep one slot per winner at each level. Masked slots wrap into bounds
    # instead of contending for the same border cell in the scatter backward.
    selected = None
    for head, base in zip(heads, level_offsets, strict=True):
        level = head.flatten(2)
        local = (anchors - base) % level.shape[2]
        values = level[batch[:, None], channels, local[:, None]]
        selected = values if selected is None else torch.where((anchors >= base)[:, None], values, selected)
    return selected.float()


def _elementwise_ciou_iou_nwd(
    pred_xyxy: torch.Tensor,
    gt_xyxy: torch.Tensor,
    *,
    nwd_constant: float = 12.8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lt = torch.maximum(pred_xyxy[:, :2], gt_xyxy[:, :2])
    rb = torch.minimum(pred_xyxy[:, 2:], gt_xyxy[:, 2:])
    wh = torch.clamp(rb - lt, min=0.0)
    inter = wh[:, 0] * wh[:, 1]

    pw = torch.clamp(pred_xyxy[:, 2] - pred_xyxy[:, 0], min=1e-2)
    ph = torch.clamp(pred_xyxy[:, 3] - pred_xyxy[:, 1], min=1e-2)
    gw = torch.clamp(gt_xyxy[:, 2] - gt_xyxy[:, 0], min=1e-2)
    gh = torch.clamp(gt_xyxy[:, 3] - gt_xyxy[:, 1], min=1e-2)

    union = pw * ph + gw * gh - inter + 1e-5
    iou = inter / union

    pcx = 0.5 * (pred_xyxy[:, 0] + pred_xyxy[:, 2])
    pcy = 0.5 * (pred_xyxy[:, 1] + pred_xyxy[:, 3])
    gcx = 0.5 * (gt_xyxy[:, 0] + gt_xyxy[:, 2])
    gcy = 0.5 * (gt_xyxy[:, 1] + gt_xyxy[:, 3])
    rho2 = (pcx - gcx).square() + (pcy - gcy).square()

    elt = torch.minimum(pred_xyxy[:, :2], gt_xyxy[:, :2])
    erb = torch.maximum(pred_xyxy[:, 2:], gt_xyxy[:, 2:])
    ewh = torch.clamp(erb - elt, min=1e-2)
    c2 = ewh[:, 0].square() + ewh[:, 1].square() + 1e-5

    v = (4.0 / (math.pi * math.pi)) * (torch.atan(gw / gh) - torch.atan(pw / ph)).square()
    with torch.no_grad():
        alpha = v / torch.clamp(1.0 - iou + v, min=1e-5)
    ciou = iou - (rho2 / c2) - alpha * v

    w2_sq = rho2 + 0.25 * ((pw - gw).square() + (ph - gh).square())
    nwd = torch.exp(-torch.sqrt(torch.clamp(w2_sq, min=1e-6)) / nwd_constant)
    return ciou, iou, nwd


def _wing_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    width: float = 2.0,
    curvature: float = 0.5,
) -> torch.Tensor:
    c_const = width - width * math.log(1.0 + width / curvature)
    diff = torch.abs(pred - target)
    small = width * torch.log1p(diff / curvature)
    large = diff - c_const
    elem = torch.where(diff < width, small, large) * mask
    denom = torch.clamp(mask.sum(), min=1.0)
    return elem.sum() / denom


def _normalize_target_columns(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Upgrade legacy `[M, 20]` targets seamlessly to full `[M, 38]` Omni targets."""
    if t.numel() == 0 or t.shape[0] == 0:
        return torch.zeros((0, OMNI_TARGET_COLUMNS), device=device, dtype=torch.float32)
    tf = t.to(device=device, dtype=torch.float32)
    cols = int(tf.shape[1])
    if cols == OMNI_TARGET_COLUMNS:
        return tf
    if cols == 20:
        out = torch.zeros((tf.shape[0], OMNI_TARGET_COLUMNS), device=device, dtype=torch.float32)
        out[:, 0:19] = tf[:, 0:19]
        # Identity SO(3) columns [1,0,0,0,1,0] with pose_valid=0, vis_valid=0, blur_valid=0.
        out[:, 29] = 1.0
        out[:, 33] = 1.0
        return out
    raise ValueError(f"Expected 20 or 38 target columns, got {cols}")


def _build_window_indices(
    cx_px: float,
    cy_px: float,
    hh: int,
    ww: int,
    stride: int,
    base_offset: int,
    window: int,
) -> list[int]:
    """Build clamped `window x window` distinct anchor indices without border duplication."""
    eff_w = min(window, ww)
    eff_h = min(window, hh)
    gx_f = cx_px / float(stride) - 0.5
    gy_f = cy_px / float(stride) - 0.5
    x0 = int(math.floor(gx_f - 0.5 * (eff_w - 1) + 1e-6))
    y0 = int(math.floor(gy_f - 0.5 * (eff_h - 1) + 1e-6))
    x0 = max(0, min(ww - eff_w, x0))
    y0 = max(0, min(hh - eff_h, y0))
    out: list[int] = []
    for dy in range(eff_h):
        row = base_offset + (y0 + dy) * ww
        for dx in range(eff_w):
            out.append(row + x0 + dx)
    return out


class TinyAwareDetectionLoss(nn.Module):
    """Uncapped sparse TAL (O2M) + Hall adaptive matching (O2O) + FP32 Omni-32 perception loss.

    Attributes:
        warmup_assign_epochs: Initial geometric matching epochs before the NWD anneal.
        tal_topk: Maximum aligned anchor candidates selected per GT in O2M head.
        nwd_constant: Wasserstein Gaussian scale constant in pixels.
        attenuate_o2m_negatives: Reduce penalties on well-covered redundant proposals.
    """

    def __init__(
        self,
        *,
        warmup_assign_epochs: int = 5,
        tal_topk: int = 10,
        ciou_weight: float = 2.0,
        nwd_weight: float = 0.5,
        wing_weight: float = 0.25,
        rle_weight: float = 0.10,
        vis_weight: float = 0.25,
        pose_weight: float = 2.0,
        blur_weight: float = 0.20,
        aux_weight: float = 0.10,
        kd_weight: float = 0.20,
        nwd_constant: float = 12.8,
        attenuate_o2m_negatives: bool = False,
    ) -> None:
        """Configure dual-head and multi-task Omni-32 objective weights.

        Args:
            warmup_assign_epochs: Initial geometric matching epochs before the NWD anneal.
            tal_topk: Maximum aligned anchor candidates selected per GT in O2M head.
            ciou_weight: Multiplier on `1 - CIoU` + positive-size box loss.
            nwd_weight: Multiplier on `1 - NWD` tiny-face (`< 16 px`) loss.
            wing_weight: Multiplier on masked 5-point coordinate WingLoss.
            rle_weight: Multiplier on 2D analytical Laplace RLE uncertainty likelihood.
            vis_weight: Multiplier on masked per-landmark occlusion visibility BCE.
            pose_weight: Multiplier on the masked FP32 rotation objective.
            blur_weight: Multiplier on masked face-level blur BCE.
            aux_weight: Multiplier on stride-4 `AuxP2` tiny-face supervision.
            kd_weight: Multiplier on SCRFD feature distillation loss when provided.
            nwd_constant: Wasserstein Gaussian scale constant in pixels (`12.8` @ `640`).
            attenuate_o2m_negatives: Apply selective O2M negative weighting.
        """
        super().__init__()
        self.warmup_assign_epochs = warmup_assign_epochs
        self.tal_topk = tal_topk
        self.ciou_weight = ciou_weight
        self.nwd_weight = nwd_weight
        self.wing_weight = wing_weight
        self.rle_weight = rle_weight
        self.vis_weight = vis_weight
        self.pose_weight = pose_weight
        self.blur_weight = blur_weight
        self.aux_weight = aux_weight
        self.kd_weight = kd_weight
        self.nwd_constant = nwd_constant
        self.attenuate_o2m_negatives = attenuate_o2m_negatives
        self._grid_cache: dict[
            tuple[str, tuple[tuple[int, int, int], ...]],
            tuple[torch.Tensor, torch.Tensor, tuple[int, int, int]],
        ] = {}
        self._p2_grid_cache: dict[tuple[str, int, int], torch.Tensor] = {}

    def _get_p2_centers(self, device: torch.device, hh: int, ww: int) -> torch.Tensor:
        key = (str(device), hh, ww)
        cached = self._p2_grid_cache.get(key)
        if cached is not None:
            return cached
        ys = (torch.arange(hh, device=device, dtype=torch.float32) + 0.5) * 4.0
        xs = (torch.arange(ww, device=device, dtype=torch.float32) + 0.5) * 4.0
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        pts = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)
        self._p2_grid_cache[key] = pts
        return pts

    def _get_grid(
        self,
        device: torch.device,
        level_specs: tuple[tuple[int, int, int], ...],
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int, int]]:
        key = (str(device), level_specs)
        cached = self._grid_cache.get(key)
        if cached is not None:
            return cached
        centers_list: list[torch.Tensor] = []
        strides_list: list[torch.Tensor] = []
        offsets: list[int] = []
        running = 0
        for hh, ww, stride in level_specs:
            offsets.append(running)
            ys = (torch.arange(hh, device=device, dtype=torch.float32) + 0.5) * float(stride)
            xs = (torch.arange(ww, device=device, dtype=torch.float32) + 0.5) * float(stride)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            pts = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)
            centers_list.append(pts)
            strides_list.append(
                torch.full((pts.shape[0],), float(stride), device=device, dtype=torch.float32)
            )
            running += int(pts.shape[0])
        res = (
            torch.cat(centers_list, dim=0),
            torch.cat(strides_list, dim=0),
            (offsets[0], offsets[1], offsets[2]),
        )
        self._grid_cache[key] = res
        return res

    def _build_sparse_candidates(
        self,
        gt_boxes_all: torch.Tensor,
        level_specs: tuple[tuple[int, int, int], ...],
        level_offsets: tuple[int, int, int],
        centers: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Construct `[G, 28]` uncapped sparse candidate anchor indices for all `G` faces."""
        device = gt_boxes_all.device
        g_total = int(gt_boxes_all.shape[0])
        gcx = 0.5 * (gt_boxes_all[:, 0] + gt_boxes_all[:, 2])
        gcy = 0.5 * (gt_boxes_all[:, 1] + gt_boxes_all[:, 3])

        slots: list[torch.Tensor] = []
        valid_slots: list[torch.Tensor] = []

        # 1. Fixed 2x2 neighborhood on P3, P4, P5 (12 slots, clamped to [0, n-2] so no duplicates).
        for (hh, ww, stride), base_off in zip(level_specs, level_offsets):
            max_x0 = max(0, ww - 2)
            max_y0 = max(0, hh - 2)
            ix0 = torch.clamp((gcx / float(stride) - 0.5).floor().to(torch.long), 0, max_x0)
            iy0 = torch.clamp((gcy / float(stride) - 0.5).floor().to(torch.long), 0, max_y0)
            ix1 = torch.clamp(ix0 + 1, 0, ww - 1)
            iy1 = torch.clamp(iy0 + 1, 0, hh - 1)
            for iy_c in (iy0, iy1):
                for ix_c in (ix0, ix1):
                    slots.append(base_off + iy_c * ww + ix_c)
                    valid_slots.append(torch.ones((g_total,), device=device, dtype=torch.bool))

        # 2. Additional 4x4 interior neighborhood on primary responsible scale (16 slots).
        bw = torch.clamp(gt_boxes_all[:, 2] - gt_boxes_all[:, 0], min=1.0)
        bh = torch.clamp(gt_boxes_all[:, 3] - gt_boxes_all[:, 1], min=1.0)
        sz = torch.sqrt(bw * bh)
        use_p4 = (sz >= 48.0) & (sz < 128.0)
        use_p5 = sz >= 128.0

        p3_h, p3_w, _ = level_specs[0]
        p4_h, p4_w, _ = level_specs[1]
        p5_h, p5_w, _ = level_specs[2]
        off3, off4, off5 = level_offsets

        def _grid4x4(hh: int, ww: int, stride: float, base_off: int) -> list[torch.Tensor]:
            w_eff = min(4, ww)
            h_eff = min(4, hh)
            x0 = torch.clamp((gcx / stride - 2.0).floor().to(torch.long), 0, max(0, ww - w_eff))
            y0 = torch.clamp((gcy / stride - 2.0).floor().to(torch.long), 0, max(0, hh - h_eff))
            out_l: list[torch.Tensor] = []
            for dy in range(4):
                yy = torch.clamp(y0 + min(dy, h_eff - 1), 0, hh - 1)
                for dx in range(4):
                    xx = torch.clamp(x0 + min(dx, w_eff - 1), 0, ww - 1)
                    out_l.append(base_off + yy * ww + xx)
            return out_l

        g3 = _grid4x4(p3_h, p3_w, 8.0, off3)
        g4 = _grid4x4(p4_h, p4_w, 16.0, off4)
        g5 = _grid4x4(p5_h, p5_w, 32.0, off5)
        for k in range(16):
            idx_k = torch.where(use_p5, g5[k], torch.where(use_p4, g4[k], g3[k]))
            pts_k = centers[idx_k]
            inside = (
                (pts_k[:, 0] >= gt_boxes_all[:, 0])
                & (pts_k[:, 0] <= gt_boxes_all[:, 2])
                & (pts_k[:, 1] >= gt_boxes_all[:, 1])
                & (pts_k[:, 1] <= gt_boxes_all[:, 3])
            )
            slots.append(idx_k)
            valid_slots.append(inside)

        cand_idx = torch.stack(slots, dim=1)  # [G, 28]
        cand_valid = torch.stack(valid_slots, dim=1)  # [G, 28]
        # Deduplicate repeated indices within the same GT row so no anchor is double-counted.
        dup = cand_idx[:, :, None] == cand_idx[:, None, :]
        upper_dup = torch.triu(dup, diagonal=1).any(dim=1)
        cand_valid = cand_valid & (~upper_dup)
        return cand_idx, cand_valid

    @torch.no_grad()
    def _assign_o2m_sparse(
        self,
        bsz: int,
        num_anchors: int,
        gt_batch_ids: torch.Tensor,
        cand_idx: torch.Tensor,
        cand_valid: torch.Tensor,
        ious: torch.Tensor,
        nwds: torch.Tensor,
        cls_probs: torch.Tensor,
        *,
        epoch: int,
        gt_scale: torch.Tensor | None = None,
        c_str: torch.Tensor | None = None,
        destinations: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assign O2M positives across all `G` faces without `[B, N, M]` dense allocation."""
        device = cand_idx.device
        geom_q = 0.70 * ious + 0.30 * nwds
        if epoch < self.warmup_assign_epochs:
            align = torch.where(cand_valid, geom_q, torch.zeros_like(geom_q))
            k_sel = min(6, cand_idx.shape[1])
        else:
            p_cand = cls_probs[gt_batch_ids.unsqueeze(1), cand_idx]
            beta = 0.30 * max(0.0, 1.0 - (epoch - self.warmup_assign_epochs) / 25.0)
            match_q = (1.0 - beta) * ious + beta * nwds
            align = p_cand.sqrt() * match_q.pow(3.0)
            if gt_scale is not None and c_str is not None:
                align = align * torch.exp(-_scale_preference(gt_scale[:, None], c_str))
            align = align.masked_fill(~cand_valid, 0.0)
            spatial = nwds.masked_fill(~cand_valid, -1.0).argmax(1, keepdim=True)
            fallback = torch.zeros_like(align).scatter_(1, spatial, 1e-12)
            align = torch.where(align.amax(1, keepdim=True) > 0, align, fallback * cand_valid)
            k_sel = min(self.tal_topk, cand_idx.shape[1])

        top_vals, top_pos = torch.topk(align, k=k_sel, dim=1, largest=True)
        keep_e = top_vals > 0.0
        g_rows = torch.arange(cand_idx.shape[0], device=device).repeat_interleave(k_sel)

        pos_mask = torch.zeros((bsz, num_anchors), device=device, dtype=torch.bool)
        assigned_gt = torch.zeros((bsz, num_anchors), device=device, dtype=torch.long)
        quality_tgt = torch.zeros((bsz, num_anchors), device=device, dtype=torch.float32)
        if g_rows.numel() == 0:
            return pos_mask, assigned_gt, quality_tgt

        sel_pos = top_pos.flatten()
        sel_anchor = cand_idx[g_rows, sel_pos]
        sel_batch = gt_batch_ids[g_rows]
        sel_align = top_vals.flatten()
        sel_qtgt = ious[g_rows, sel_pos].clamp(0.0, 1.0)

        # Deterministic descending priority: highest alignment first, lowest GT index on ties.
        num_edges = int(g_rows.numel())
        order = torch.argsort(sel_align, descending=True, stable=True)
        dest_sorted = sel_batch[order] * num_anchors + sel_anchor[order]
        g_sorted = g_rows[order]
        qtgt_sorted = sel_qtgt[order]

        # Race-free min-rank reduction over duplicate destination anchors across threads/devices.
        if device.type == "mps":
            dest_cpu = dest_sorted.cpu()
            best_cpu = torch.full((bsz * num_anchors,), num_edges, dtype=torch.long)
            best_cpu.scatter_reduce_(
                0,
                dest_cpu,
                torch.arange(num_edges, dtype=torch.long),
                reduce="amin",
                include_self=True,
            )
            best_rank = best_cpu.to(device=device)
        else:
            best_rank = torch.full(
                (bsz * num_anchors,), num_edges, device=device, dtype=torch.long
            )
            best_rank.scatter_reduce_(
                0,
                dest_sorted,
                torch.arange(num_edges, device=device, dtype=torch.long),
                reduce="amin",
                include_self=True,
            )

        valid = keep_e.flatten()[order][best_rank.clamp_max(num_edges - 1)] & (best_rank < num_edges)
        if device.type == "cuda":
            ranks = best_rank.clamp_max(num_edges - 1)
            pos_mask = valid.view(bsz, num_anchors)
            assigned_gt = g_sorted[ranks].masked_fill(~valid, 0).view_as(pos_mask)
            quality_tgt = qtgt_sorted[ranks].masked_fill(~valid, 0).view_as(pos_mask)
            if destinations is not None:
                destinations.append(torch.nonzero_static(
                    valid, size=min(num_edges, valid.numel()), fill_value=-1
                ).flatten())
            return pos_mask, assigned_gt, quality_tgt
        valid_dest = torch.where(valid)[0]
        if destinations is not None:
            destinations.append(valid_dest)
        win_r = best_rank[valid_dest]
        pos_flat = pos_mask.view(-1)
        gt_flat = assigned_gt.view(-1)
        qtgt_flat = quality_tgt.view(-1)

        pos_flat[valid_dest] = True
        gt_flat[valid_dest] = g_sorted[win_r]
        qtgt_flat[valid_dest] = qtgt_sorted[win_r]
        return pos_mask, assigned_gt, quality_tgt

    @torch.no_grad()
    def _assign_o2o_hall_adaptive(
        self,
        bsz: int,
        num_anchors: int,
        gt_all: torch.Tensor,
        gt_batch_ids: torch.Tensor,
        cand_idx: torch.Tensor,
        cand_valid: torch.Tensor,
        ious: torch.Tensor,
        nwds: torch.Tensor,
        cls_probs: torch.Tensor,
        ltrb_all: torch.Tensor,
        centers: torch.Tensor,
        stride_vec: torch.Tensor,
        level_specs: tuple[tuple[int, int, int], ...],
        level_offsets: tuple[int, int, int],
        *,
        epoch: int,
        destinations: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int | torch.Tensor]:
        """Solve adaptive maximum-cardinality min-cost O2O matching (`2x2->3x3->5x5->7x7`)."""
        device = cand_idx.device
        if device.type == "cuda":
            return self._match_device_windows(
                bsz, num_anchors, gt_all, gt_batch_ids, cand_idx, cand_valid, ious, nwds,
                cls_probs, ltrb_all, centers, stride_vec, level_specs, level_offsets, destinations,
            )
        pos_mask = torch.zeros((bsz, num_anchors), device=device, dtype=torch.bool)
        assigned_gt = torch.zeros((bsz, num_anchors), device=device, dtype=torch.long)
        quality_tgt = torch.zeros((bsz, num_anchors), device=device, dtype=torch.float32)

        geom_q = 0.70 * ious + 0.30 * nwds
        p_cand = cls_probs[gt_batch_ids.unsqueeze(1), cand_idx]
        gt_cx = 0.5 * (gt_all[:, 0:1] + gt_all[:, 2:3])
        gt_cy = 0.5 * (gt_all[:, 1:2] + gt_all[:, 3:4])
        c_pts = centers[cand_idx]
        c_str = stride_vec[cand_idx]
        dist_pen = 0.05 * ((c_pts[:, :, 0] - gt_cx).square() + (c_pts[:, :, 1] - gt_cy).square()) / (
            c_str.square()
        )
        size = (gt_all[:, 2:4] - gt_all[:, :2]).clamp_min(1.0)
        gt_scale = (size[:, 0] * size[:, 1]).sqrt()
        costs_all = (
            -0.5 * torch.log(torch.clamp(p_cand, min=1e-6))
            - 3.0 * torch.log(torch.clamp(geom_q, min=1e-6))
            + dist_pen
            + _scale_preference(gt_scale[:, None], c_str)
        )
        qtgt_all = ious.clamp(0.0, 1.0)

        # Vectorized device-side collision-free fast path on IEEE-754 float64-capable devices.
        sub_orig_g: torch.Tensor
        conflict_imgs: list[int]
        if device.type != "mps":
            tie_costs = torch.where(
                cand_valid,
                costs_all.double() + _ANCHOR_COST_BIAS * cand_idx.double(),
                torch.full(cand_valid.shape, 1.0e18, device=device, dtype=torch.float64),
            )
            # An exact tie after the penalty goes to the lowest anchor ID,
            # independent of candidate slot order.
            is_best = tie_costs == tie_costs.amin(dim=1, keepdim=True)
            best_pos = torch.where(is_best, cand_idx, num_anchors).argmin(dim=1, keepdim=True)
            row_has_valid = cand_valid.any(dim=1)
            row_best_a = cand_idx.gather(1, best_pos).squeeze(1)
            row_best_q = qtgt_all.gather(1, best_pos).squeeze(1)
            flat_dest = gt_batch_ids * num_anchors + row_best_a

            dest_counts = torch.zeros((bsz * num_anchors,), device=device, dtype=torch.int32)
            dest_counts.scatter_add_(0, flat_dest, row_has_valid.to(torch.int32))
            row_conflict = (~row_has_valid) | (dest_counts[flat_dest] > 1)
            img_conflict_i32 = torch.zeros((bsz,), device=device, dtype=torch.int32)
            if gt_batch_ids.numel() > 0:
                img_conflict_i32.scatter_add_(0, gt_batch_ids, row_conflict.to(torch.int32))
            if not img_conflict_i32.any():
                fast_g = torch.arange(gt_batch_ids.numel(), device=device)
                if destinations is not None:
                    destinations.append(flat_dest)
                pos_mask.view(-1)[flat_dest] = True
                assigned_gt.view(-1)[flat_dest] = fast_g
                quality_tgt.view(-1)[flat_dest] = row_best_q
                return pos_mask, assigned_gt, quality_tgt, 0

            img_conflict = img_conflict_i32 > 0
            fast_g = torch.where(~img_conflict[gt_batch_ids])[0]
            if fast_g.numel() > 0:
                fast_dest = flat_dest[fast_g]
                if destinations is not None:
                    destinations.append(fast_dest)
                pos_mask.view(-1)[fast_dest] = True
                assigned_gt.view(-1)[fast_dest] = fast_g
                quality_tgt.view(-1)[fast_dest] = row_best_q[fast_g]

            conflict_imgs = torch.where(img_conflict)[0].cpu().tolist()
            sub_orig_g = torch.where(img_conflict[gt_batch_ids])[0]
        else:
            conflict_imgs = list(range(bsz))
            sub_orig_g = torch.arange(int(gt_all.shape[0]), device=device, dtype=torch.long)

        cand_idx_cpu = cand_idx[sub_orig_g].cpu().numpy()
        cand_val_cpu = cand_valid[sub_orig_g].cpu().numpy()
        costs_cpu = costs_all[sub_orig_g].cpu().numpy()
        qtgt_cpu = qtgt_all[sub_orig_g].cpu().numpy()
        b_ids_cpu = gt_batch_ids[sub_orig_g].cpu().numpy()
        gt_boxes_cpu = gt_all[sub_orig_g, 0:4].cpu().numpy()
        orig_g_cpu = sub_orig_g.cpu().numpy()

        matched_dest_list: list[int] = []
        matched_gt_list: list[int] = []
        matched_qt_list: list[float] = []

        unmatched_total = 0
        inf_cost = 1.0e9

        for b in conflict_imgs:
            g_indices = np.where(b_ids_cpu == b)[0]
            m_b = int(g_indices.size)
            if m_b == 0:
                continue

            # Fast collision-free exact optimality check (used on MPS fallback).
            row_best_a_np = np.full((m_b,), -1, dtype=np.int64)
            row_best_q_np = np.zeros((m_b,), dtype=np.float32)
            all_nonempty = True
            for r, g_sub in enumerate(g_indices):
                val_row = cand_val_cpu[g_sub]
                if not np.any(val_row):
                    all_nonempty = False
                    break
                a_row = cand_idx_cpu[g_sub, val_row]
                c_row = costs_cpu[g_sub, val_row] + _ANCHOR_COST_BIAS * a_row.astype(np.float64)
                best_pos_i = int(np.lexsort((a_row, c_row))[0])
                row_best_a_np[r] = int(a_row[best_pos_i])
                row_best_q_np[r] = float(qtgt_cpu[g_sub, val_row][best_pos_i])

            if all_nonempty and int(np.unique(row_best_a_np).size) == m_b:
                base_b = b * num_anchors
                for r, g_sub in enumerate(g_indices):
                    matched_dest_list.append(base_b + int(row_best_a_np[r]))
                    matched_gt_list.append(int(orig_g_cpu[g_sub]))
                    matched_qt_list.append(float(row_best_q_np[r]))
                continue

            # Adjacency list per local GT row r in [0, m_b): dict[anchor_id, (cost, qtgt)]
            adj: list[dict[int, tuple[float, float]]] = []
            anchor_to_rows: dict[int, list[int]] = {}
            for r, g_sub in enumerate(g_indices):
                row_map: dict[int, tuple[float, float]] = {}
                for c_slot in range(_CANDIDATES_PER_GT):
                    if not cand_val_cpu[g_sub, c_slot]:
                        continue
                    a_id = int(cand_idx_cpu[g_sub, c_slot])
                    row_map[a_id] = (float(costs_cpu[g_sub, c_slot]), float(qtgt_cpu[g_sub, c_slot]))
                    anchor_to_rows.setdefault(a_id, []).append(r)
                adj.append(row_map)

            def _expand_rows(rows_to_expand: list[int], win: int) -> None:
                exp_pairs_g: list[int] = []
                exp_pairs_r: list[int] = []
                exp_pairs_a: list[int] = []
                for r_loc in rows_to_expand:
                    g_sub_i = int(g_indices[r_loc])
                    orig_g_i = int(orig_g_cpu[g_sub_i])
                    cx_f = float(0.5 * (gt_boxes_cpu[g_sub_i, 0] + gt_boxes_cpu[g_sub_i, 2]))
                    cy_f = float(0.5 * (gt_boxes_cpu[g_sub_i, 1] + gt_boxes_cpu[g_sub_i, 3]))
                    for (hh, ww, stride), offset in zip(level_specs, level_offsets):
                        for a_id in _build_window_indices(cx_f, cy_f, hh, ww, stride, offset, win):
                            if a_id not in adj[r_loc]:
                                exp_pairs_g.append(orig_g_i)
                                exp_pairs_r.append(r_loc)
                                exp_pairs_a.append(a_id)
                if not exp_pairs_g:
                    return
                g_t = torch.tensor(exp_pairs_g, device=device, dtype=torch.long)
                a_t = torch.tensor(exp_pairs_a, device=device, dtype=torch.long)
                p_b, _, _ = _decode_boxes_elements(
                    centers[a_t], stride_vec[a_t], ltrb_all[b, a_t]
                )
                _, iou_e, nwd_e = _elementwise_ciou_iou_nwd(
                    p_b, gt_all[g_t, 0:4], nwd_constant=self.nwd_constant
                )
                q_e = 0.70 * iou_e + 0.30 * nwd_e
                pr_e = cls_probs[b, a_t]
                gcx_e = 0.5 * (gt_all[g_t, 0] + gt_all[g_t, 2])
                gcy_e = 0.5 * (gt_all[g_t, 1] + gt_all[g_t, 3])
                dp_e = 0.05 * (
                    (centers[a_t, 0] - gcx_e).square() + (centers[a_t, 1] - gcy_e).square()
                ) / (stride_vec[a_t].square())
                cost_e = (
                    -0.5 * torch.log(torch.clamp(pr_e, min=1e-6))
                    - 3.0 * torch.log(torch.clamp(q_e, min=1e-6))
                    + dp_e
                    + _scale_preference(gt_scale[g_t], stride_vec[a_t])
                ).cpu().numpy()
                qt_e = iou_e.clamp(0.0, 1.0).cpu().numpy()
                for k_i, (r_loc, a_id) in enumerate(zip(exp_pairs_r, exp_pairs_a)):
                    adj[r_loc][a_id] = (float(cost_e[k_i]), float(qt_e[k_i]))
                    anchor_to_rows.setdefault(a_id, []).append(r_loc)

            def _solve_all_components() -> tuple[dict[int, tuple[int, float]], list[list[int]]]:
                visited_r = [False] * m_b
                matches: dict[int, tuple[int, float]] = {}
                deficient_comps: list[list[int]] = []
                for start_r in range(m_b):
                    if visited_r[start_r]:
                        continue
                    comp_rows: list[int] = []
                    comp_anchors_set: set[int] = set()
                    q_bfs: deque[int] = deque([start_r])
                    visited_r[start_r] = True
                    while q_bfs:
                        cur = q_bfs.popleft()
                        comp_rows.append(cur)
                        for a_id in adj[cur]:
                            if a_id not in comp_anchors_set:
                                comp_anchors_set.add(a_id)
                                for nbr_r in anchor_to_rows.get(a_id, ()):
                                    if not visited_r[nbr_r]:
                                        visited_r[nbr_r] = True
                                        q_bfs.append(nbr_r)
                    if len(comp_rows) == 1:
                        r0 = comp_rows[0]
                        if not adj[r0]:
                            deficient_comps.append(comp_rows)
                            continue
                        edges = adj[r0]
                        best_a = min(edges, key=lambda a: (_anchor_cost(edges[a][0], a), a))
                        matches[r0] = (best_a, edges[best_a][1])
                        continue

                    comp_anchors = sorted(comp_anchors_set)
                    a_col = {a_id: idx for idx, a_id in enumerate(comp_anchors)}
                    mat = np.full((len(comp_rows), len(comp_anchors)), inf_cost, dtype=np.float64)
                    for r_pos, r_loc in enumerate(comp_rows):
                        for a_id, (cst, _) in adj[r_loc].items():
                            mat[r_pos, a_col[a_id]] = _anchor_cost(cst, a_id)
                    row_ind, col_ind = linear_sum_assignment(mat)
                    matched_here = 0
                    for rp, cp in zip(row_ind, col_ind):
                        if mat[rp, cp] < 0.5 * inf_cost:
                            r_loc = comp_rows[int(rp)]
                            a_id = comp_anchors[int(cp)]
                            matches[r_loc] = (a_id, adj[r_loc][a_id][1])
                            matched_here += 1
                    if matched_here < len(comp_rows):
                        deficient_comps.append(comp_rows)
                return matches, deficient_comps

            matches_b, deficient = _solve_all_components()
            for win_sz in (3, 5, 7):
                if not deficient:
                    break
                rows_flat = [r_loc for comp in deficient for r_loc in comp]
                _expand_rows(rows_flat, win_sz)
                matches_b, deficient = _solve_all_components()

            unmatched_total += m_b - len(matches_b)
            base_b = b * num_anchors
            for r_loc, (a_id, qt_val) in matches_b.items():
                g_sub_m = int(g_indices[r_loc])
                matched_dest_list.append(base_b + a_id)
                matched_gt_list.append(int(orig_g_cpu[g_sub_m]))
                matched_qt_list.append(float(qt_val))

        if matched_dest_list:
            m_dest = torch.tensor(matched_dest_list, device=device, dtype=torch.long)
            m_gt = torch.tensor(matched_gt_list, device=device, dtype=torch.long)
            m_qt = torch.tensor(matched_qt_list, device=device, dtype=torch.float32)
            if destinations is not None:
                destinations.append(m_dest)
            pos_mask.view(-1)[m_dest] = True
            assigned_gt.view(-1)[m_dest] = m_gt
            quality_tgt.view(-1)[m_dest] = m_qt
        return pos_mask, assigned_gt, quality_tgt, unmatched_total

    def _match_device_windows(
        self, batch: int, anchors: int, targets: torch.Tensor, images: torch.Tensor,
        initial: torch.Tensor, valid: torch.Tensor, ious: torch.Tensor, nwds: torch.Tensor,
        probabilities: torch.Tensor, offsets: torch.Tensor, centers: torch.Tensor,
        strides: torch.Tensor, levels: tuple[tuple[int, int, int], ...],
        bases: tuple[int, int, int], destinations: list[torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Materialize bounded expansion edges and reduce fixed-size winner slots."""
        device = initial.device
        midpoint = 0.5 * (targets[:, :2] + targets[:, 2:4])
        widths = [initial.size(1)]
        windows = []
        for span in (3, 5, 7):
            for (height, width, stride), base in zip(levels, bases):
                rows, cols = min(span, height), min(span, width)
                left = (midpoint[:, 0] / stride - cols * 0.5 + 1e-6).floor().long().clamp(0, width - cols)
                top = (midpoint[:, 1] / stride - rows * 0.5 + 1e-6).floor().long().clamp(0, height - rows)
                slots = torch.arange(rows * cols, device=device)
                windows.append((base + left + top * width)[:, None] + (slots // cols) * width + slots % cols)
            widths.append(initial.size(1) + sum(window.size(1) for window in windows))
        extra = torch.cat(windows, dim=1)
        flat = extra.flatten()
        boxes = _decode_boxes_elements(centers[flat], strides[flat], offsets[images[:, None], extra].flatten(0, 1))[0]
        expanded = targets[:, None, :4].expand(-1, extra.size(1), -1).reshape(-1, 4)
        _, overlap, proximity = _elementwise_ciou_iou_nwd(boxes, expanded, nwd_constant=self.nwd_constant)
        ids = torch.cat((initial, extra), dim=1)
        quality = torch.cat((ious, overlap.view_as(extra)), dim=1).clamp(0, 1)
        geometry = 0.7 * quality + 0.3 * torch.cat((nwds, proximity.view_as(extra)), dim=1)
        scale = (targets[:, 2:4] - targets[:, :2]).clamp_min(1).prod(1).sqrt()
        distance = (centers[ids] - midpoint[:, None]).square().sum(2)
        costs = (-0.5 * probabilities[images[:, None], ids].clamp_min(1e-6).log()
                 - 3.0 * geometry.clamp_min(1e-6).log() + 0.05 * distance / strides[ids].square()
                 + _scale_preference(scale[:, None], strides[ids]))
        costs = costs.double() + ids.double() * _ANCHOR_COST_BIAS
        ids[:, :initial.size(1)].masked_fill_(~valid, -1)
        edge = match_sparse(ids, costs, images, batch, anchors, (widths[0], widths[1], widths[2]))
        missing = edge < 0
        winner = edge.clamp_min(0)
        dest = (images * anchors + ids.flatten()[winner]).masked_fill(missing, batch * anchors)
        if destinations is not None:
            destinations.append(dest.masked_fill(missing, -1))
        owner = torch.full((batch * anchors + 1,), -1, device=device, dtype=torch.long)
        owner.scatter_reduce_(0, dest, torch.arange(len(images), device=device), reduce="amax")
        positive = owner[:-1].view(batch, anchors) >= 0
        assigned = owner[:-1].view(batch, anchors).clamp_min(0)
        scores = quality.flatten()[winner][assigned].masked_fill(~positive, 0)
        return positive, assigned, scores, missing.sum()

    def _compute_single_head_loss(
        self,
        heads: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        gt_all: torch.Tensor,
        gt_batch_ids: torch.Tensor,
        bg_valid_mask: torch.Tensor,
        bg_ok_vec: torch.Tensor,
        *,
        epoch: int,
        mode: str,
        captures: list[HeadAssignments] | None = None,
        tiny_halo: torch.Tensor | None = None,
        pose_rows: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor, torch.Tensor, int | torch.Tensor]:
        device = heads[0].device
        bsz = heads[0].shape[0]
        fields = int(heads[0].shape[1])
        is_omni = fields == OMNI_FIELDS_PER_CELL
        level_specs = tuple((int(h.shape[2]), int(h.shape[3]), s) for h, s in zip(heads, (8, 16, 32)))
        centers, stride_vec, level_offsets = self._get_grid(device, level_specs)
        num_anchors = int(centers.shape[0])

        raw_logits = torch.cat([h[:, 0].flatten(1) for h in heads], dim=1).float()
        cls_logits = raw_logits.clamp(-30, 30)
        zero = torch.zeros((), device=device, dtype=torch.float32)

        attenuate = self.attenuate_o2m_negatives and mode == "o2m"
        if gt_all.shape[0] == 0:
            probs_neg = torch.sigmoid(cls_logits)
            bce_neg = F.binary_cross_entropy_with_logits(
                cls_logits, torch.zeros_like(cls_logits), reduction="none"
            )
            neg_w = bg_valid_mask.to(torch.float32)
            loss_qfl = (probs_neg.square() * bce_neg * neg_w).sum()
            if captures is not None:
                labels = torch.zeros_like(cls_logits)
                gradient = _focal_derivative(probs_neg, labels, bce_neg)
                energy = (gradient * neg_w * (raw_logits.detach().abs() <= 30)).square().sum(1)
                empty = labels.bool() if attenuate else None
                captures.append(HeadAssignments(labels.bool(), labels.long(), labels, energy,
                                                primary=empty, unrepresented_halo=empty))
            return loss_qfl, zero, zero, zero, zero, zero, zero, 0

        if attenuate and tiny_halo is None:
            tiny_halo = torch.zeros_like(bg_valid_mask)
        with torch.no_grad():
            ltrb_preds = torch.cat([h[:, 1:5].flatten(2).transpose(1, 2) for h in heads], dim=1).float()
            cand_idx, cand_valid = self._build_sparse_candidates(
                gt_all[:, 0:4], level_specs, level_offsets, centers
            )
            if tiny_halo is not None:
                tiny = (gt_all[:, 2:4] - gt_all[:, :2]).clamp_min(0).prod(1).sqrt() < 16
                # The first four slots per level are exactly the matcher's 2x2 stencil.
                stencil = gt_batch_ids[:, None] * num_anchors + cand_idx[:, :12]
                tiny_halo.copy_(_halo_mask(stencil, tiny, bg_valid_mask))
            g_total = int(gt_all.shape[0])
            flat_g = torch.arange(g_total, device=device)[:, None].expand_as(cand_idx)
            flat_b = gt_batch_ids.unsqueeze(1).expand_as(cand_idx)
            cells = cand_idx.reshape(-1)
            cand_ltrb = ltrb_preds[flat_b.reshape(-1), cells]
            cand_boxes, _, _ = _decode_boxes_elements(centers[cells], stride_vec[cells], cand_ltrb)
            gt_rep = gt_all[flat_g.reshape(-1), 0:4]
            _, ious_flat, nwds_flat = _elementwise_ciou_iou_nwd(
                cand_boxes, gt_rep, nwd_constant=self.nwd_constant
            )
            ious = ious_flat.reshape(g_total, _CANDIDATES_PER_GT)
            nwds = nwds_flat.reshape(g_total, _CANDIDATES_PER_GT)
            cls_probs = torch.sigmoid(cls_logits.detach())

            unmatched = 0
            destinations: list[torch.Tensor] = []
            if mode == "o2o":
                pos_mask, assigned_gt, quality_tgt, unmatched = self._assign_o2o_hall_adaptive(
                    bsz, num_anchors, gt_all, gt_batch_ids, cand_idx, cand_valid, ious, nwds,
                    cls_probs, ltrb_preds, centers, stride_vec, level_specs, level_offsets,
                    epoch=epoch, destinations=destinations,
                )
            else:
                pos_mask, assigned_gt, quality_tgt = self._assign_o2m_sparse(
                    bsz, num_anchors, gt_batch_ids, cand_idx, cand_valid, ious, nwds, cls_probs,
                    epoch=epoch,
                    gt_scale=(gt_all[:, 2:4] - gt_all[:, :2]).clamp_min(1).prod(1).sqrt(),
                    c_str=stride_vec[cand_idx], destinations=destinations,
                )

        soft_label = torch.where(pos_mask, quality_tgt, torch.zeros_like(cls_logits))
        cls_pos = pos_mask & (bg_ok_vec[:, None] | ~bg_ok_vec.any())
        active_cls_mask = cls_pos | bg_valid_mask
        cls_weight = active_cls_mask
        overlap = primary = unrepresented_halo = None
        if attenuate and tiny_halo is not None:
            eligible = bg_valid_mask & ~tiny_halo
            # Reduce the sparse stencil after TAL resolves competing GTs. Even a
            # zero-IoU fallback wins over an unassigned slot.
            cells = (flat_b, cand_idx)
            owned = pos_mask[cells] & (assigned_gt[cells] == flat_g)
            quality = quality_tgt[cells].masked_fill(~owned, -1)
            best = owned & (quality == quality.amax(1, keepdim=True))
            anchor = cand_idx.masked_fill(~best, num_anchors).amin(1)
            primary = pos_mask & (anchor[assigned_gt] == torch.arange(num_anchors, device=device))
            secondary = pos_mask & ~primary & (quality_tgt < 0.45)
            soft_label = torch.where(secondary, quality_tgt.square(), soft_label)
            if captures is not None:
                unrepresented_halo = _halo_mask(stencil, tiny & (anchor == num_anchors), bg_valid_mask)
            represented = ((quality >= 0.50) & eligible[cells]).any(1)
            maximum, near_tiny, redundant = _overlap_summary(
                ltrb_preds, centers, stride_vec, gt_all[:, :4], gt_batch_ids, represented
            )
            overlap = (maximum, near_tiny)
            if redundant is not None:
                cls_weight = active_cls_mask.float().masked_fill_(redundant & eligible & ~pos_mask, 0.25)
        mod_factor = (soft_label - torch.sigmoid(cls_logits)).square()
        bce = F.binary_cross_entropy_with_logits(cls_logits, soft_label, reduction="none")
        num_pos = torch.clamp(pos_mask.to(torch.float32).sum(), min=1.0)
        normalizer = cls_pos.float().sum().clamp_min(1)
        loss_qfl = (mod_factor * bce * cls_weight).sum() / normalizer
        if captures is not None:
            with torch.no_grad():
                counts = gt_batch_ids.new_zeros(bsz, dtype=torch.long)
                counts.scatter_add_(0, gt_batch_ids, torch.ones_like(gt_batch_ids))
                local = assigned_gt - (counts.cumsum(0) - counts)[:, None]
                gradient = _focal_derivative(cls_logits.sigmoid(), soft_label, bce)
                gradient *= cls_weight * (raw_logits.abs() <= 30)
                captures.append(HeadAssignments(
                    pos_mask, local.masked_fill(~pos_mask, 0), quality_tgt,
                    (gradient / normalizer).square().sum(1), overlap, primary, unrepresented_halo,
                ))

        # Reuse the matcher winners. Recomputing nonzero(pos_mask) here
        # would have to read their count back from CUDA a second time.
        if destinations:
            indices = torch.cat(destinations) if len(destinations) > 1 else destinations[0]
            if mode == "o2o":
                indices = indices.sort().values
        else:
            indices = gt_batch_ids.new_empty(0)
        selected = (indices >= 0).float()
        indices = indices.clamp_min(0)
        b_pos, a_pos = indices // num_anchors, indices % num_anchors
        matched_gt_ids = assigned_gt[b_pos, a_pos]
        matched_gts = gt_all[matched_gt_ids] * selected[:, None]
        predictions = _gather_positive_fields(heads, level_offsets, b_pos, a_pos)
        pos_ltrb, pred_kps_pos, attributes = predictions.split((4, 10, fields - 15), dim=1)
        pos_centers = centers[a_pos]
        pos_strides = stride_vec[a_pos]
        pos_pred_boxes, raw_w_s, raw_h_s = _decode_boxes_elements(pos_centers, pos_strides, pos_ltrb)
        pos_gt_boxes = matched_gts[:, 0:4]
        pos_qtgt = quality_tgt[b_pos, a_pos].detach()
        pos_weights = pos_qtgt.clamp_min(0.05) * selected

        ciou_val, _, nwd_val = _elementwise_ciou_iou_nwd(
            pos_pred_boxes, pos_gt_boxes, nwd_constant=self.nwd_constant
        )
        size_hinge = ((F.relu(0.10 - raw_w_s) + F.relu(0.10 - raw_h_s)) * selected).sum() / num_pos
        loss_ciou = (
            ((1.0 - ciou_val) * pos_weights).sum() / torch.clamp(pos_weights.sum(), min=1.0)
            + 0.25 * size_hinge
        ) * self.ciou_weight

        gt_scale = (pos_gt_boxes[:, 2:] - pos_gt_boxes[:, :2]).clamp_min(1).prod(1).sqrt()
        tiny_mask = (gt_scale < 16.0).to(torch.float32) * selected
        loss_nwd = ((1.0 - nwd_val) * tiny_mask).sum() / tiny_mask.sum().clamp_min(1) * self.nwd_weight

        gt_kps = matched_gts[:, 4:14].reshape(-1, 5, 2)
        gt_kps_valid_5 = matched_gts[:, 14:19]
        gt_kps_valid_10 = gt_kps_valid_5.unsqueeze(-1).expand(-1, 5, 2).reshape(-1, 10)
        target_kps_off = (gt_kps - pos_centers[:, None]).reshape(-1, 10) / pos_strides[:, None]
        wing = _wing_loss(pred_kps_pos, target_kps_off, gt_kps_valid_10)

        if not is_omni:
            lm_logits = attributes[:, 0].clamp(-30, 30)
            gt_has_kps = (gt_kps_valid_5.sum(dim=1) > 0.5).to(torch.float32)
            lm_bce = (
                F.binary_cross_entropy_with_logits(lm_logits, gt_has_kps, weight=selected, reduction="sum")
                / num_pos
            )
            loss_kps = (wing + 0.25 * lm_bce) * self.wing_weight
            return loss_qfl, loss_ciou, loss_nwd, loss_kps, zero, zero, zero, unmatched

        # Omni-32 channels 15..31: strictly FP32 outside autocast.
        scales, visibility, rot6d_pred, blur = attributes.split((5, 5, 6, 1), dim=1)
        log_scales = scales.clamp(-4, 4)
        err_xy = (pred_kps_pos - target_kps_off).reshape(-1, 5, 2).abs()
        l1_err = err_xy[:, :, 0] + err_xy[:, :, 1]
        # Exact 2D Laplace negative log-likelihood: (|dx| + |dy|) * exp(-s_k) + 2*s_k (+6 shift > 0).
        rle_elem = (l1_err * torch.exp(-log_scales) + 2.0 * log_scales + 6.0) * gt_kps_valid_5
        loss_rle = rle_elem.sum() / torch.clamp(gt_kps_valid_5.sum(), min=1.0)
        loss_kps = wing * self.wing_weight + loss_rle * self.rle_weight

        vis_logits = visibility.clamp(-30, 30)
        vis_targets = matched_gts[:, 19:24]
        vis_valid = matched_gts[:, 24:29]
        vis_bce = F.binary_cross_entropy_with_logits(vis_logits, vis_targets, reduction="none") * vis_valid
        loss_vis = (vis_bce.sum() / torch.clamp(vis_valid.sum(), min=1.0)) * self.vis_weight

        rot6d_gt = matched_gts[:, 29:35]
        pose_weights = matched_gts[:, 35]
        min_mass = 1.0
        if mode == "o2m" and epoch >= self.warmup_assign_epochs and matched_gt_ids.numel() > 0:
            pose_weights = pose_weights * _pose_cell_weights(
                cls_probs[b_pos, a_pos], pos_qtgt, selected, matched_gt_ids, g_total)
            min_mass = 1.0e-6
        if pose_rows is None:
            pose_rows = _pose_rows(gt_all, device)
        if pose_rows.numel():
            gt, batch = gt_all[pose_rows], gt_batch_ids[pose_rows]
            mass = pose_weights.new_zeros(g_total, dtype=torch.float32)
            mass.scatter_add_(0, matched_gt_ids, pose_weights)
            local = mass[pose_rows]
            cand_cells, cand_weights, valid, _ = select_pose_candidates(
                cls_probs, ltrb_preds, centers, stride_vec, gt, batch, local,
            )
            retain = torch.ones_like(mass)
            retain[pose_rows] = torch.where(valid, 0.30, 1.0)
            cand_batch = batch[:, None].expand_as(cand_cells).reshape(-1)
            cand_rot = _gather_positive_fields(
                heads, level_offsets, cand_batch, cand_cells.reshape(-1), start=25, stop=31,
            )
            pose_weights = torch.cat((pose_weights * retain[matched_gt_ids], cand_weights.reshape(-1)))
            rot6d_pred = torch.cat((rot6d_pred, cand_rot))
            rot6d_gt = torch.cat((rot6d_gt, gt[:, None, 29:35].expand(-1, cand_cells.shape[1], -1).reshape(-1, 6)))
        r_pred = gram_schmidt_rot6d_fp32(rot6d_pred)
        r_gt = gram_schmidt_rot6d_fp32(rot6d_gt)
        pose_elem = pose_loss_elements(rot6d_pred, rot6d_gt, r_pred, r_gt)
        loss_pose = (pose_elem * pose_weights).sum() / pose_weights.sum().clamp_min(min_mass)
        loss_pose = loss_pose * self.pose_weight

        blur_logits = blur[:, 0].clamp(-30, 30)
        blur_targets = matched_gts[:, 36]
        blur_valid = matched_gts[:, 37]
        blur_bce = F.binary_cross_entropy_with_logits(blur_logits, blur_targets, reduction="none") * blur_valid
        loss_blur = (blur_bce.sum() / torch.clamp(blur_valid.sum(), min=1.0)) * self.blur_weight

        return loss_qfl, loss_ciou, loss_nwd, loss_kps, loss_vis, loss_pose, loss_blur, unmatched

    def _compute_fast_aux_p2_loss(
        self,
        aux_p2: torch.Tensor,
        gt_all: torch.Tensor,
        gt_batch_ids: torch.Tensor,
        bg_valid_p2: torch.Tensor,
        bg_ok_vec: torch.Tensor,
    ) -> torch.Tensor:
        """Uncapped direct `2x2` grid-index auxiliary supervision on stride-4 `P2`."""
        device = aux_p2.device
        bsz, _, hh, ww = aux_p2.shape
        cls_logits = aux_p2[:, 0].float().reshape(bsz, hh * ww).clamp(-30, 30)

        if gt_all.shape[0] == 0:
            p_neg = torch.sigmoid(cls_logits)
            bce = F.binary_cross_entropy_with_logits(
                cls_logits, torch.zeros_like(cls_logits), reduction="none"
            )
            return ((p_neg.square() * bce * bg_valid_p2).mean()) * self.aux_weight

        gt_boxes = gt_all[:, 0:4]
        gcx = 0.5 * (gt_boxes[:, 0] + gt_boxes[:, 2])
        gcy = 0.5 * (gt_boxes[:, 1] + gt_boxes[:, 3])
        ix0 = torch.clamp((gcx / 4.0 - 0.5).floor().to(torch.long), 0, max(0, ww - 2))
        iy0 = torch.clamp((gcy / 4.0 - 0.5).floor().to(torch.long), 0, max(0, hh - 2))
        ix1 = torch.clamp(ix0 + 1, 0, ww - 1)
        iy1 = torch.clamp(iy0 + 1, 0, hh - 1)

        pos_target = torch.zeros((bsz * hh * ww,), device=device, dtype=torch.float32)
        base_b = gt_batch_ids * (hh * ww)
        nbrs = torch.stack(
            (
                base_b + iy0 * ww + ix0,
                base_b + iy0 * ww + ix1,
                base_b + iy1 * ww + ix0,
                base_b + iy1 * ww + ix1,
            ),
            dim=-1,
        ).reshape(-1)
        pos_target.scatter_add_(0, nbrs, torch.ones_like(nbrs, dtype=torch.float32))
        pos_target_2d = torch.clamp(pos_target.reshape(bsz, hh * ww), 0.0, 1.0)

        pos_target_2d = pos_target_2d * (bg_ok_vec[:, None] | ~bg_ok_vec.any())
        active_w = torch.clamp(pos_target_2d + bg_valid_p2, 0.0, 1.0)
        mod = (pos_target_2d - torch.sigmoid(cls_logits)).square()
        bce = F.binary_cross_entropy_with_logits(cls_logits, pos_target_2d, reduction="none")
        num_pos = torch.clamp(pos_target_2d.sum(), min=1.0)
        qfl_p2 = (mod * bce * active_w).sum() / num_pos

        sel_ltrb = aux_p2[gt_batch_ids, 1:5, iy0, ix0].float()
        if aux_p2.dtype in (torch.float16, torch.bfloat16):
            # Colliding GTs must accumulate their gradients in FP32 before the
            # gather backward casts them to the original activation dtype.
            cells = base_b + iy0 * ww + ix0
            sorted_cells, order = cells.sort()
            sel_ltrb = sel_ltrb[order[torch.searchsorted(sorted_cells, cells)]]
        sel_centers = (torch.stack((ix0, iy0), dim=-1).float() + 0.5) * 4.0
        sel_strides = torch.full((gt_all.shape[0],), 4.0, device=device, dtype=torch.float32)
        p_boxes, _, _ = _decode_boxes_elements(sel_centers, sel_strides, sel_ltrb)
        _, _, nwd_p2 = _elementwise_ciou_iou_nwd(
            p_boxes, gt_boxes, nwd_constant=self.nwd_constant
        )
        return (qfl_p2 + (1.0 - nwd_p2).mean()) * self.aux_weight

    def _build_background_valid_mask_grid(
        self,
        bsz: int,
        device: torch.device,
        grid_specs: tuple[tuple[int, int, int], ...],
        bg_ok_vec: torch.Tensor,
        ign_all: torch.Tensor | None,
        ign_bids: torch.Tensor | None,
    ) -> torch.Tensor:
        level_masks: list[torch.Tensor] = []
        for hh, ww, stride in grid_specs:
            n_lvl = hh * ww
            if ign_all is None or ign_bids is None:
                level_masks.append(bg_ok_vec.unsqueeze(1).expand(bsz, n_lvl))
                continue
            ys = torch.arange(hh, device=device, dtype=torch.float32) * stride
            xs = torch.arange(ww, device=device, dtype=torch.float32) * stride
            in_x = torch.minimum(ign_all[:, 2:3], xs + stride) > torch.maximum(ign_all[:, :1], xs)
            in_y = torch.minimum(ign_all[:, 3:4], ys + stride) > torch.maximum(ign_all[:, 1:2], ys)
            in_lvl = (in_y[:, :, None] & in_x[:, None, :]).reshape(-1, n_lvl).to(torch.float32)
            ign_hits = torch.zeros((bsz, n_lvl), device=device, dtype=torch.float32)
            ign_hits.index_add_(0, ign_bids, in_lvl)
            level_masks.append(bg_ok_vec.unsqueeze(1) & (ign_hits == 0.0))
        if len(level_masks) == 1:
            return level_masks[0].clone()
        return torch.cat(level_masks, dim=1)

    def forward(
        self,
        heads_o2o: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        aux_p2: torch.Tensor | None,
        targets: list[torch.Tensor],
        *,
        heads_o2m: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        kd_loss: torch.Tensor | Callable[[DetectionAssignments], torch.Tensor] | None = None,
        bg_valid_flags: list[bool] | None = None,
        ignore_boxes: list[torch.Tensor] | None = None,
        epoch: int = 0,
    ) -> LossBreakdown:
        """Compute uncapped dual-head + FP32 Omni-32 multi-task + optional KD objective.

        Args:
            heads_o2o: Primary deployed One-to-One `(h3, h4, h5)` tensors (`16` or `32` ch).
            aux_p2: Optional training-only `[B, 16, H/4, W/4]` auxiliary head tensor.
            targets: Per-image `[M_b, 20|38]` FP32 target tensors (uncapped face count!).
            heads_o2m: Optional training-only One-to-Many `(h3, h4, h5)` companion tensors.
            kd_loss: Scalar loss or callback evaluated once after both matchers finish.
            bg_valid_flags: Optional per-image flags disabling unannotated background penalties.
            ignore_boxes: Optional per-image `[K_b, 4]` ignore-region boxes.
            epoch: Zero-indexed epoch controlling O2M matching, never classification labels.

        Returns:
            `LossBreakdown` with total differentiable objective and detached scalar telemetry.
        """
        device = heads_o2o[0].device
        bsz = len(targets)
        norm_targets: list[torch.Tensor] = []
        batch_ids_list: list[torch.Tensor] = []
        for b, t in enumerate(targets):
            if not t.numel():
                continue
            nt = _normalize_target_columns(t, t.device)
            norm_targets.append(nt)
            batch_ids_list.append(torch.full((nt.shape[0],), b, device=t.device, dtype=torch.long))

        pose_rows = None
        if norm_targets:
            gt_all = torch.cat(norm_targets, dim=0)
            if heads_o2o[0].shape[1] == OMNI_FIELDS_PER_CELL:
                pose_rows = _pose_rows(gt_all, device)
            gt_all = gt_all.to(device=device, dtype=torch.float32, non_blocking=True)
            gt_batch_ids = torch.cat(batch_ids_list, dim=0).to(device=device, dtype=torch.long, non_blocking=True)
        else:
            gt_all = torch.zeros((0, OMNI_TARGET_COLUMNS), device=device, dtype=torch.float32)
            gt_batch_ids = torch.zeros((0,), device=device, dtype=torch.long)

        bg_ok_vec = (
            torch.ones((bsz,), device=device, dtype=torch.bool)
            if bg_valid_flags is None
            else torch.tensor(bg_valid_flags, dtype=torch.bool).to(device, non_blocking=True)
        )
        ign_chunks_raw: list[torch.Tensor] = []
        ign_bids_raw: list[torch.Tensor] = []
        if ignore_boxes is not None:
            for b, ign in enumerate(ignore_boxes):
                if ign.numel() > 0:
                    ib = ign.to(dtype=torch.float32).reshape(-1, 4)
                    ign_chunks_raw.append(ib)
                    ign_bids_raw.append(
                        torch.full((int(ib.shape[0]),), b, device=ign.device, dtype=torch.long)
                    )
        ign_all = (
            torch.cat(ign_chunks_raw, dim=0).to(device=device, dtype=torch.float32, non_blocking=True)
            if ign_chunks_raw
            else None
        )
        ign_bids = (
            torch.cat(ign_bids_raw, dim=0).to(device=device, dtype=torch.long, non_blocking=True)
            if ign_bids_raw
            else None
        )

        level_specs = tuple(
            (int(h.shape[2]), int(h.shape[3]), s) for h, s in zip(heads_o2o, (8, 16, 32))
        )
        bg_valid_mask = self._build_background_valid_mask_grid(
            bsz, device, level_specs, bg_ok_vec, ign_all, ign_bids
        )

        head_mode = "o2o" if heads_o2m is not None else "o2m"
        captures: list[HeadAssignments] = []
        halo = torch.zeros_like(bg_valid_mask) if callable(kd_loss) else None
        q1, c1, n1, k1, v1, p1, b1, unmatched = self._compute_single_head_loss(
            heads_o2o, gt_all, gt_batch_ids, bg_valid_mask, bg_ok_vec,
            epoch=epoch,
            mode=head_mode,
            pose_rows=pose_rows,
            captures=captures if halo is not None else None,
            tiny_halo=halo if heads_o2m is None or not self.attenuate_o2m_negatives else None,
        )

        if heads_o2m is not None:
            q2, c2, n2, k2, v2, p2, b2, _ = self._compute_single_head_loss(
                heads_o2m, gt_all, gt_batch_ids, bg_valid_mask, bg_ok_vec,
                epoch=epoch,
                mode="o2m",
                pose_rows=pose_rows,
                captures=captures if halo is not None else None,
                tiny_halo=halo if self.attenuate_o2m_negatives else None,
            )
            l_qfl = 0.5 * (q1 + q2)
            l_ciou = 0.5 * (c1 + c2)
            l_nwd = 0.5 * (n1 + n2)
            l_kps = 0.5 * (k1 + k2)
            l_vis = 0.5 * (v1 + v2)
            l_pose = 0.5 * (p1 + p2)
            l_blur = 0.5 * (b1 + b2)
        else:
            l_qfl, l_ciou, l_nwd, l_kps, l_vis, l_pose, l_blur = q1, c1, n1, k1, v1, p1, b1

        if aux_p2 is not None:
            _, _, p2_h, p2_w = aux_p2.shape
            bg_p2 = self._build_background_valid_mask_grid(
                bsz, device, ((int(p2_h), int(p2_w), 4),), bg_ok_vec, ign_all, ign_bids
            ).to(dtype=torch.float32)
            l_aux = self._compute_fast_aux_p2_loss(aux_p2, gt_all, gt_batch_ids, bg_p2, bg_ok_vec)
        else:
            l_aux = torch.zeros_like(l_qfl)

        if callable(kd_loss) and halo is not None:
            kd_loss = kd_loss(DetectionAssignments(
                captures[-1], captures[0] if len(captures) == 2 else None,
                bg_valid_mask, halo, self.kd_weight,
            ))
        l_kd = (
            kd_loss.to(dtype=torch.float32) * self.kd_weight
            if kd_loss is not None
            else torch.zeros_like(l_qfl)
        )
        total = l_qfl + l_ciou + l_nwd + l_kps + l_vis + l_pose + l_blur + l_aux + l_kd
        return LossBreakdown(
            total=total,
            qfl=l_qfl.detach(),
            box_ciou=l_ciou.detach(),
            box_nwd=l_nwd.detach(),
            landmarks=l_kps.detach(),
            visibility=l_vis.detach(),
            pose=l_pose.detach(),
            blur=l_blur.detach(),
            aux_p2=l_aux.detach(),
            kd=l_kd.detach(),
            o2o_unmatched_gts=unmatched,
        )
