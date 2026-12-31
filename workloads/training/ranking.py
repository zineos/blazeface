"""GT-associated native pyramid prediction distillation on annotated scenes."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from workloads.training.losses import (
    DetectionAssignments,
    HeadAssignments,
    _CANDIDATES_PER_GT,
    _decode_boxes_elements,
    _elementwise_ciou_iou_nwd,
    _focal_derivative,
    _gather_positive_fields,
    _overlap,
    _overlap_summary,
)

__all__: tuple[str, ...] = ("native_prediction_loss",)

_Pyramid = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
_STRIDES = (8, 16, 32)
_GT_CHUNK = 64
_NEGATIVES_PER_IMAGE = 16


@dataclass(frozen=True, slots=True)
class _Targets:
    score: torch.Tensor
    raw_score: torch.Tensor
    boxes: torch.Tensor
    weight: torch.Tensor
    starts: torch.Tensor
    cross_eligible: torch.Tensor


@dataclass(frozen=True, slots=True)
class _MiningGeometry:
    """Detached evidence shared by feature mining and prediction distillation."""

    centers: torch.Tensor
    strides: torch.Tensor
    teacher_peak: torch.Tensor
    o2m_overlap: tuple[torch.Tensor, torch.Tensor]


def _scale_gate(boxes: torch.Tensor) -> torch.Tensor:
    size = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0).prod(1).sqrt()
    return ((size - 16.0) / 8.0).clamp(0, 1)


@torch.no_grad()
def _associate(
    scores: torch.Tensor,
    teacher_boxes: _Pyramid | None,
    valid: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_batch: torch.Tensor,
) -> _Targets:
    # A reliable anchor can confirm a winner on any level. Neither cell indices
    # nor interpolation across SCRFD and student origins define correspondence.
    counts = gt_batch.new_zeros(scores.shape[0], dtype=torch.long)
    counts.scatter_add_(0, gt_batch, torch.ones_like(gt_batch))
    starts = counts.cumsum(0) - counts
    teacher = scores.new_zeros((gt_boxes.shape[0] + 1, 4))
    raw_score = scores.new_zeros(gt_boxes.shape[0] + 1)
    if teacher_boxes is not None:
        boxes = torch.cat([b.detach().flatten(2).transpose(1, 2) for b in teacher_boxes], 1).float()
        reliable = scores.masked_fill(~valid | (scores < 0.45), 0)
        for start in range(0, gt_boxes.shape[0], _GT_CHUNK):
            chunk = slice(start, min(start + _GT_CHUNK, gt_boxes.shape[0]))
            batch = gt_batch[chunk]
            iou = _overlap(boxes[batch], gt_boxes[chunk])
            best, cell = reliable[batch].masked_fill(iou < 0.50, 0).max(1)
            teacher[chunk] = boxes[batch, cell]
            raw_score[chunk] = best
    weight = raw_score.clone()
    weight[:-1] *= _scale_gate(gt_boxes)
    cross_eligible = torch.zeros_like(raw_score, dtype=torch.bool)
    cross_eligible[:-1] = (gt_boxes[:, 2:] - gt_boxes[:, :2]).clamp_min(0).prod(1) >= 20 ** 2
    return _Targets(scores, raw_score, teacher, weight, starts, cross_eligible)


def _grid(heads: _Pyramid) -> tuple[torch.Tensor, torch.Tensor]:
    levels = []
    for head, stride in zip(heads, _STRIDES, strict=True):
        height, width = head.shape[-2:]
        index = torch.arange(height * width, device=head.device)
        center = torch.stack((index % width, index // width), dim=1).float()
        levels.append(torch.cat(((center + 0.5) * stride, center.new_full((len(center), 1), stride)), 1))
    grid = torch.cat(levels, 0)
    return grid[:, :2], grid[:, 2]


@torch.no_grad()
def _max_iou(
    offsets: torch.Tensor,
    centers: torch.Tensor,
    strides: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_batch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP geometry in bounded GT chunks, including nearby tiny faces."""
    maximum, near_tiny, _ = _overlap_summary(offsets, centers, strides, gt_boxes, gt_batch)
    return maximum, near_tiny


@torch.no_grad()
def _student_overlap(
    heads: _Pyramid,
    centers: torch.Tensor,
    strides: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_batch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = torch.cat([head[:, 1:5].flatten(2).transpose(1, 2) for head in heads], 1).float()
    return _max_iou(offsets, centers, strides, gt_boxes, gt_batch)


@torch.no_grad()
def _mining_geometry(
    heads: _Pyramid, teacher_scores: _Pyramid, gt_boxes: torch.Tensor, gt_batch: torch.Tensor,
    overlap: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> _MiningGeometry:
    # A student center (x + 0.5, y + 0.5) lies between four native teacher
    # locations. A peak at any of them vetoes mining; never move its box.
    peaks = []
    for head, score in zip(heads, teacher_scores, strict=True):
        if score.shape != head[:, :1].shape:
            raise ValueError("Native teacher prediction shapes must match the student grid")
        padded = F.pad(score.float(), (0, 1, 0, 1), mode="replicate")
        peaks.append(F.max_pool2d(padded, 2, stride=1).flatten(1))
    centers, strides = _grid(heads)
    if overlap is None:
        overlap = _student_overlap(heads, centers, strides, gt_boxes, gt_batch)
    return _MiningGeometry(centers, strides, torch.cat(peaks, 1), overlap)


def _confident_background(teacher_peak: torch.Tensor, maximum: torch.Tensor) -> torch.Tensor:
    return (teacher_peak < 0.18) & (maximum < 0.10)


def _background(
    logits: torch.Tensor,
    teacher: torch.Tensor,
    safe: torch.Tensor,
    maximum: torch.Tensor,
    normalizer: torch.Tensor,
    *,
    extended_sniper: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    probability = logits.sigmoid()
    bce = F.binary_cross_entropy_with_logits(logits, teacher, reduction="none")
    dense = ((probability - teacher).square() * bce * safe).sum() / normalizer
    with torch.no_grad():
        threshold = torch.clamp(teacher + 0.15, min=0.20) if extended_sniper else 0.20
        sniper = safe & (probability > threshold) & (teacher < (0.18 if extended_sniper else 0.08))
        sniper &= maximum < 0.10
        count = sniper.sum().clamp_min(1)
        gradient = _focal_derivative(probability, teacher, bce) * safe / normalizer
        gradient += (probability - teacher) * sniper / count
    return dense + (bce * sniper).sum() / count, gradient


def _pair_term(
    logits: torch.Tensor,
    images: torch.Tensor,
    anchors: torch.Tensor,
    weights: torch.Tensor,
    gradient: torch.Tensor,
    rows: torch.Tensor,
    columns: torch.Tensor,
    allowed: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """Accumulate the exact logit derivatives before normalizing the combined norm."""
    with torch.no_grad():
        pairs = allowed[images] & (weights[:, None] > 0)
        factor = weights[:, None] * pairs / pairs.sum().clamp_min(1)
    delta = logits[rows, columns][images] - logits[images, anchors, None] + margin
    with torch.no_grad():
        slopes = delta.sigmoid() * factor
        gradient.index_put_((images, anchors), -slopes.sum(1), accumulate=True)
        gradient.index_put_((rows[images], columns[images]), slopes, accumulate=True)
    return (F.softplus(delta) * factor).sum()


def _paired_loss(
    logits: torch.Tensor,
    competitors: torch.Tensor,
    images: torch.Tensor,
    anchors: torch.Tensor,
    weights: torch.Tensor,
    gradient: torch.Tensor,
    cross_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rank winners against local proposals and optionally the best from other images."""
    batch, cells = logits.shape
    k = min(_NEGATIVES_PER_IMAGE, cells)
    with torch.no_grad():
        values, columns = logits.masked_fill(~competitors, -torch.inf).topk(k, dim=1)
        own = torch.arange(batch, device=logits.device)[:, None]
        rows = own.expand_as(columns)
    local = _pair_term(logits, images, anchors, weights, gradient, rows, columns,
                       values.isfinite(), 1.0)
    if cross_weights is None or batch < 2:
        return local
    with torch.no_grad():
        # An image contributes at most k entries. Keep k extra candidates
        # globally so excluding an image can never hide a better competitor.
        cross_k = min(_NEGATIVES_PER_IMAGE, (batch - 1) * cells)
        best, slots = values.flatten().topk(k + cross_k)
        sources = slots // k
        other = best.expand(batch, -1).masked_fill(own == sources, -torch.inf)
        scores, pick = other.topk(cross_k, dim=1)
        other_rows = sources[pick]
        other_columns = columns.flatten()[slots[pick]]
    return local + _pair_term(logits, images, anchors, cross_weights, gradient,
                              other_rows, other_columns, scores.isfinite(), 1.5)


@torch.no_grad()
def _positive_slots(
    mask: torch.Tensor, match: HeadAssignments, targets: _Targets,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Route padding to the empty GT row, even if cell zero is a winner."""
    sentinel = targets.weight.shape[0] - 1
    if mask.device.type == "cuda":
        capacity = min(mask.numel(), sentinel * _CANDIDATES_PER_GT)
        slots = torch.nonzero_static(mask, size=capacity, fill_value=-1)
        active = slots[:, 0] >= 0
        images, anchors = slots.clamp_min(0).unbind(1)
    else:
        images, anchors = torch.where(mask)
        active = torch.ones_like(images, dtype=torch.bool)
    index = targets.starts[images] + match.gt_index[images, anchors]
    return images, anchors, active, index.masked_fill(~active, sentinel)


def _box_loss(
    heads: _Pyramid, centers: torch.Tensor, strides: torch.Tensor,
    images: torch.Tensor, anchors: torch.Tensor, teacher: torch.Tensor, weights: torch.Tensor,
) -> torch.Tensor:
    p3, p4, _ = (head.shape[2] * head.shape[3] for head in heads)
    selected = _gather_positive_fields(
        tuple(head[:, :5] for head in heads), (0, p3, p3 + p4), images, anchors
    )
    boxes, _, _ = _decode_boxes_elements(centers[anchors], strides[anchors], selected)
    ciou, _, _ = _elementwise_ciou_iou_nwd(boxes, teacher)
    return ((1 - ciou) * weights).sum() / (weights > 0).sum().clamp_min(1)


def _branch(
    heads: _Pyramid,
    match: HeadAssignments,
    targets: _Targets,
    gt_boxes: torch.Tensor,
    gt_batch: torch.Tensor,
    safe: torch.Tensor,
    unassigned: torch.Tensor,
    valid: torch.Tensor,
    normalizer: torch.Tensor,
    centers: torch.Tensor,
    strides: torch.Tensor,
    teacher_peak: torch.Tensor | None = None,
    overlap: tuple[torch.Tensor, torch.Tensor] | None = None,
    cross_image: bool = False,
    secondary_allowed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = torch.cat([head[:, 0].flatten(1) for head in heads], 1).float()
    if overlap is None:
        overlap = _student_overlap(heads, centers, strides, gt_boxes, gt_batch)
    maximum, near_tiny = overlap
    if teacher_peak is not None:
        safe = safe & _confident_background(teacher_peak, maximum)
    background, gradient = _background(
        logits, targets.score, safe, maximum, normalizer, extended_sniper=teacher_peak is not None
    )
    if not gt_boxes.shape[0]:
        # A background-only batch has no static winner slots or ranking pairs.
        return background, gradient.square().sum(), logits.new_zeros(())
    with torch.no_grad():
        veto = targets.score if teacher_peak is None else teacher_peak
        near_miss = (maximum >= 0.10) & (veto < 0.25)
        bleed = near_miss & (maximum < 0.45) & ~near_tiny
        competitors = (safe & (maximum < 0.10)) | (unassigned & bleed)
        if secondary_allowed is not None:
            competitors |= secondary_allowed & near_miss & (maximum < 0.42)
        eligible = valid & match.positive & (match.iou >= 0.50)
        images, anchors, active, index = _positive_slots(eligible, match, targets)
        weights = targets.weight[index] * active
        cross_weights = weights * targets.cross_eligible[index] if cross_image else None
    rank = _paired_loss(logits, competitors, images, anchors, weights, gradient, cross_weights)
    logit_loss = background + rank
    if cross_image and match.primary is not None:
        selected = logits[images, anchors]
        with torch.no_grad():
            probability = selected.detach().sigmoid()
            best_p = logits.new_zeros(gt_boxes.shape[0] + 1, dtype=torch.float32)
            best_p.scatter_reduce_(0, index, probability.masked_fill(~active, 0), reduce="amax")
            raw_t = targets.raw_score[index]
            q_target = (raw_t * match.iou[images, anchors]).sqrt()
            weak_fg = (
                active & match.primary[images, anchors] & targets.cross_eligible[index]
                & (raw_t >= 0.50) & (probability >= 0.03) & (best_p[index] < 0.50)
                & (probability < q_target)
            )
            factor = 0.35 * weak_fg.float() / weak_fg.sum().clamp_min(1)
            gradient.index_put_((images, anchors), (probability - q_target) * factor, accumulate=True)
        bce = F.binary_cross_entropy_with_logits(selected, q_target, reduction="none")
        logit_loss = logit_loss + (bce * factor).sum()
    regression = _box_loss(heads, centers, strides, images, anchors, targets.boxes[index], weights)
    if cross_image:
        rescue = valid & match.positive & (match.iou >= 0.25) & (match.iou < 0.50)
        r_images, r_anchors, r_active, r_index = _positive_slots(rescue, match, targets)
        r_weights = targets.weight[r_index] * targets.cross_eligible[r_index] * r_active
        regression = regression + 0.5 * _box_loss(
            heads, centers, strides, r_images, r_anchors, targets.boxes[r_index], r_weights
        )
    return logit_loss, gradient.square().sum(), regression


def native_prediction_loss(
    primary: _Pyramid,
    auxiliary: _Pyramid | None,
    teacher_scores: _Pyramid,
    teacher_boxes: _Pyramid | None,
    assignments: DetectionAssignments,
    safe: torch.Tensor,
    valid: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_batch: torch.Tensor,
    *,
    o2m_logit_ratio: float | None = None,
    mining: _MiningGeometry | None = None,
) -> torch.Tensor:
    """Distill native predictions with pooled or per-branch supervised logit norms.

    Args:
        primary: O2O pyramid, or O2M when it is the only branch.
        auxiliary: Optional O2M companion pyramid.
        teacher_scores: Native maximum anchor probability maps.
        teacher_boxes: Native winning boxes in input pixels, when available.
        assignments: Supervised matcher outputs for the same images.
        safe: Valid background excluding assignments, overlap and tiny neighborhoods.
        valid: Valid annotation cells before foreground exclusions.
        gt_boxes: Image-major packed xyxy ground truth.
        gt_batch: Corresponding teacher batch indices.
        o2m_logit_ratio: O2M KD-to-QFL logit gradient ratio with separate O2O
            normalization at 0.20. None preserves pooled 0.20 normalization.
        mining: Optional O2M overlap and teacher veto maps from feature mining.

    Returns:
        Unannealed prediction KD before the caller's outer KD multiplier.

    Raises:
        ValueError: If layouts disagree, assignments are live or the ratio is invalid.
    """
    if o2m_logit_ratio is not None and (
        type(o2m_logit_ratio) not in (float, int)
        or not math.isfinite(o2m_logit_ratio) or o2m_logit_ratio < 0
    ):
        raise ValueError("O2M logit ratio must be finite and nonnegative")
    if mining is not None and o2m_logit_ratio is None:
        raise ValueError("Shared mining geometry requires an O2M logit ratio")
    if (auxiliary is None) != (assignments.o2o is None):
        raise ValueError("KD student branches must match the supervised assignment branches")
    for match in (assignments.o2m, assignments.o2o):
        if match is not None and (match.iou.requires_grad or match.qfl_energy.requires_grad):
            raise ValueError("Prediction distillation requires detached assignments")
    for level, head in enumerate(primary):
        if teacher_scores[level].shape != head[:, :1].shape or (
            teacher_boxes is not None and teacher_boxes[level].shape != head[:, 1:5].shape
        ):
            raise ValueError("Native teacher prediction shapes must match the student grid")
    scores = torch.cat([score.detach().flatten(1) for score in teacher_scores], 1).float()
    valid = valid & assignments.valid
    targets = _associate(scores, teacher_boxes, valid, gt_boxes.detach(), gt_batch)
    # Only A2 O2M ranking can mine inside a represented tiny face's halo.
    # Keep the full halo for background, positive selection and the O2O branch.
    secondary_allowed = None
    many = assignments.o2m
    if o2m_logit_ratio is not None and many.primary is not None:
        halo = many.unrepresented_halo if many.unrepresented_halo is not None else assignments.tiny_halo
        secondary_allowed = valid & ~halo & ~many.primary & ~(many.positive & (many.iou >= 0.42))
        if assignments.o2o is not None:
            secondary_allowed &= ~assignments.o2o.positive
    valid = valid & ~assignments.tiny_halo
    unassigned = valid & ~assignments.o2m.positive
    branches = [(primary, assignments.o2m)]
    if assignments.o2o is not None and auxiliary is not None:
        unassigned = unassigned & ~assignments.o2o.positive
        branches = [(primary, assignments.o2o), (auxiliary, assignments.o2m)]
    normalizer = assignments.o2m.positive.float().sum().clamp_min(1)
    if o2m_logit_ratio is not None and mining is None:
        mining = _mining_geometry(
            branches[-1][0], teacher_scores, gt_boxes, gt_batch, assignments.o2m.overlap
        )
    centers, strides = _grid(primary) if mining is None else (mining.centers, mining.strides)
    terms = [
        _branch(
            heads, match, targets, gt_boxes, gt_batch, safe & unassigned, unassigned, valid,
            normalizer, centers, strides,
            teacher_peak=mining.teacher_peak if mining is not None else None,
            overlap=mining.o2m_overlap if mining is not None and index == len(branches) - 1 else None,
            cross_image=o2m_logit_ratio is not None and index == len(branches) - 1,
            secondary_allowed=secondary_allowed if index == len(branches) - 1 else None,
        )
        for index, (heads, match) in enumerate(branches)
    ]
    if o2m_logit_ratio is not None:
        # Supervision and KD average heads identically. Match their logit norms
        # before that common division, cancelling only the outer KD multiplier.
        losses = []
        for index, (logit, energy, box) in enumerate(terms):
            match = branches[index][1]
            ratio = o2m_logit_ratio if index == len(branches) - 1 else 0.20
            with torch.no_grad():
                reference = match.qfl_energy.sum().sqrt()
                denominator = max(assignments.kd_weight, 1e-8) * energy.sqrt().clamp_min(1e-8)
                gain = torch.where(energy > 0, ratio * reference / denominator, 0.0)
            losses.append(gain * logit + 0.50 * box)
        return torch.stack(losses).mean()
    logit, energy, box = (torch.stack(parts).sum() for parts in zip(*terms, strict=True))
    # Both losses average the same heads. The factor cancels in their gradient norm ratio.
    with torch.no_grad():
        reference = sum(match.qfl_energy.sum() for _, match in branches)
        gain = 0.20 * reference.sqrt() / (max(assignments.kd_weight, 1e-8) * energy.sqrt().clamp_min(1e-8))
    return (gain * logit + 0.50 * box) / len(branches)
