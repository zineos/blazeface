"""Image-grouped, train-only calibration of the folded O2M detector."""

from __future__ import annotations

import logging
import re
import tempfile
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from blazeface.abi import apply_letterbox_rgb, calibration_samples
from blazeface.compile import export_onnx_bytes
from blazeface.config import DecodeConfig, DetectorConfig, QualityCalibration
from blazeface.runtime import Session
from blazeface.types import HeadProfile, PackedHeadSpec, PrecisionMode
from PIL import Image
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.special import expit
from workloads.detection import RepBlazeDetector
from workloads.evaluation.widerface import _box_iou_matrix
from workloads.training.distillation import SCRFD_PYRAMID_CHANNELS

__all__: tuple[str, ...] = (
    "fit_train_quality_calibration",
    "recalibrate_apex_checkpoint",
    "validate_train_paths",
)

_HOLDOUT = re.compile(
    r"(?:^|[^a-z])(?:val(?:idation)?|valid|test|heldout)(?=[^a-z]|$)|wider(?:face)?[_-]?val|aflw[_-]?2000"
)
_TRAIN = re.compile(r"(?:^|[^a-z])train(?:ing)?(?:[^a-z]|$)")
_FOLDS = 3
_RESERVATION_SIZE = 2560
_VOTE_IOUS = (0.55, 0.65)
# Input size >=20 px and source height strictly above 10 px, respectively.
_RETENTION = [2, 5]
_MAX_AP_DROP = np.array([0.016, 0.026])
_LOG = logging.getLogger(__name__)
_PAIR_COUNT = 40_000
_THRESHOLDS = 1.0 - np.arange(1, 1001, dtype=np.float64) / 1000.0


class _Candidate(NamedTuple):
    """One constrained fit and its monotone post-scaling."""

    b2_min: float
    b3_min: float
    rank_weight: float
    positive_weight: float
    shift: float = 0.0
    tau: float = 1.0


_BASELINE = _Candidate(0.0, 0.0, 0.0, 1.0)
_SOLVER_GRID = tuple(
    _Candidate(b2_min, b3_min, rank, weight)
    for b2_min in (0.0, 0.40, 0.60, 0.80, 1.00)
    for b3_min in (0.0, 0.45, 0.75, 1.00)
    for rank in (0.0, 0.50, 1.0, 2.0)
    for weight in (1.0, 2.0, 4.0)
)
_AFFINE = ((0.0, 1.0), (-2.5, 0.55), (-3.0, 0.45))


def _denylist() -> set[str]:
    # Read only identifiers. No annotation, difficulty, image or prediction enters the fit.
    manifest = Path(__file__).resolve().parents[2] / "benchmarks/ground_truth/wider_face_val.mat"
    events = loadmat(manifest, variable_names=["file_list"])["file_list"]
    names = {str(item[0][0]).casefold() for event in events for item in event[0]}
    if len(names) != 3226:
        raise ValueError("Cannot verify the complete WIDER validation filename exclusion list")
    return names


def _check_path(path: Path, forbidden: set[str], *, require_train: bool) -> None:
    for candidate in (path.absolute(), path.resolve()):
        parts = [part.casefold() for part in candidate.parts]
        if any(_HOLDOUT.search(part) or "\\" in part or part == ".." for part in parts):
            raise ValueError(f"Held-out or unsafe path in calibration data: {path}")
        if require_train and not any(_TRAIN.search(part) for part in parts):
            raise ValueError(f"Calibration requires an explicit train split: {path}")
        if candidate.stem.casefold() in forbidden:
            raise ValueError(f"WIDER validation filename in training data: {path}")


def validate_train_paths(images_dir: str | Path, label_path: str | Path) -> None:
    """Reject mixed splits, aliases and held-out names before opening any image.

    Args:
        images_dir: WIDER training image directory.
        label_path: RetinaFace training annotations with relative image headers.

    Raises:
        ValueError: If provenance, group uniqueness or split membership is unsafe.
        FileNotFoundError: If the manifest, labels or an image is missing.
    """
    root, labels = Path(images_dir), Path(label_path)
    forbidden = _denylist()
    _check_path(root, forbidden, require_train=True)
    _check_path(labels, forbidden, require_train=True)
    resolved_root = root.resolve(strict=True)
    seen = set()
    with labels.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.lstrip().startswith("#"):
                continue
            relative = Path(line.lstrip()[1:].strip())
            path = root / relative
            _check_path(path, forbidden, require_train=True)
            if relative.is_absolute() or not path.resolve().is_relative_to(resolved_root):
                raise ValueError(f"Image escapes training root: {relative}")
            if not path.is_file():
                raise FileNotFoundError(path)
            info = path.stat()
            group = info.st_dev, info.st_ino
            if group in seen:
                raise ValueError(f"Duplicate training image group: {relative}")
            seen.add(group)
    if not seen:
        raise ValueError("Empty WIDER train manifest")


def _scenes(
    images_dir: Path, label_path: Path, calibration_paths: frozenset[Path] | None = None,
) -> list[tuple[Path, np.ndarray]]:
    validate_train_paths(images_dir, label_path)
    requested = None if calibration_paths is None else {path.absolute() for path in calibration_paths}
    # Keep scenes with no valid faces. Every surviving detection is a negative there.
    scenes: list[tuple[Path, list[list[float]]]] = []
    selected = True
    with label_path.open(encoding="utf-8") as stream:
        for row in stream:
            line = row.strip()
            if not line:
                continue
            if line.startswith("#"):
                path = images_dir / line[1:].strip()
                selected = requested is None or path.absolute() in requested or path.resolve() in requested
                if selected:
                    scenes.append((path, []))
                continue
            if not selected:
                continue
            if not scenes:
                raise ValueError("Expected WIDER image header before boxes")
            x, y, w, h = map(float, line.split()[:4])
            if not np.isfinite([x, y, w, h]).all():
                raise ValueError("Non-finite WIDER train box")
            if min(w, h) >= 2:
                scenes[-1][1].append([x, y, x + w, y + h])
    if calibration_paths is not None and len(scenes) != len(calibration_paths):
        raise ValueError("Calibration reservation must match exact WIDER train image paths")
    return sorted((path, np.asarray(rows, np.float32).reshape(-1, 4)) for path, rows in scenes)


@dataclass(frozen=True, slots=True)
class _Matches:
    """Best GT per voted box and all GT sizes, including missed faces."""

    owner: np.ndarray  # -1 for background, -2 for a scene with no valid GT.
    sizes: np.ndarray
    source_heights: np.ndarray


def _match_boxes(boxes: np.ndarray, gt: np.ndarray, scale: float) -> _Matches:
    gt = np.asarray(gt, dtype=np.float64)
    sizes = np.sqrt((gt[:, 2:] - gt[:, :2]).prod(axis=1)) * scale
    owner = np.full(len(boxes), -1 if len(gt) else -2, dtype=np.int32)
    if not len(gt):
        return _Matches(owner, sizes, gt[:, 3] - gt[:, 1])
    # Use inclusive source-space WIDER IoU. Input-scale size does not include +1.
    for start in range(0, len(boxes), 256):
        subset = np.asarray(boxes[start:start + 256], dtype=np.float64)
        iou = _box_iou_matrix(subset, gt)
        best = iou.argmax(axis=1)
        hits = np.flatnonzero(iou[np.arange(len(subset)), best] >= 0.5)
        owner[start + hits] = best[hits]
    return _Matches(owner, sizes, gt[:, 3] - gt[:, 1])


def _join_matches(scenes: list[_Matches]) -> _Matches:
    """Make GT indices unique across images even when a scene has no proposals."""
    owners = []
    offset = 0
    for scene in scenes:
        owners.append(np.where(scene.owner >= 0, scene.owner + offset, scene.owner))
        offset += len(scene.sizes)
    return _Matches(np.concatenate(owners), np.concatenate([s.sizes for s in scenes]),
                    np.concatenate([s.source_heights for s in scenes]))


def _training_targets(matches: _Matches) -> tuple[np.ndarray, np.ndarray]:
    labels = np.zeros(len(matches.owner), np.float32)
    weights = np.ones_like(labels)
    # The first raw greedy hit owns each training positive. Later hits are duplicates.
    hits = np.flatnonzero(matches.owner >= 0)
    gt_ids, first = np.unique(matches.owner[hits], return_index=True)
    labels[hits[first]] = 1
    weights[hits[first[matches.sizes[gt_ids] < 20.0]]] = 2.0 / 3.0
    return labels, weights


def _targets(boxes: np.ndarray, gt: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    return _training_targets(_match_boxes(boxes, gt, scale))


def _rank_pairs(folds: list[np.ndarray], matches: list[_Matches], seed: int) -> np.ndarray:
    """Draw fixed cross-image positive-minus-negative pairs from fitting folds only."""
    positives, sizes = [], []
    for rows, geometry in zip(folds, matches, strict=True):
        positive = rows[:, 6] == 1
        positives.append(rows[positive, :6])
        sizes.append(geometry.sizes[geometry.owner[positive]])
    pos, size = np.concatenate(positives), np.concatenate(sizes)
    # Only each fold's top 2*Npos can reach the global pool. Avoid copying
    # every negative feature vector. Stable sorts preserve the raw tie order.
    limit = 2 * len(pos)
    negatives = []
    for rows in folds:
        ids = np.flatnonzero(rows[:, 6] == 0)
        top = np.argsort(-rows[ids, 1], kind="stable")[:limit]
        negatives.append(rows[ids[top], :6])
    neg = np.concatenate(negatives)
    hard = np.argsort(-neg[:, 1], kind="stable")[:limit]
    bins = (np.flatnonzero(size < 20), np.flatnonzero((size >= 20) & (size < 48)),
            np.flatnonzero(size >= 48))
    # Preserve relative quotas when a small training partition lacks a stratum.
    quotas = np.array([20, 35, 45]) * np.array([len(indices) > 0 for indices in bins])
    ends = np.rint(_PAIR_COUNT * np.cumsum(quotas) / quotas.sum()).astype(int)
    rng = np.random.default_rng(seed)
    selected = np.concatenate([
        rng.choice(indices, size=count) for indices, count in zip(bins, np.diff(ends, prepend=0))
        if count
    ])
    return pos[selected] - neg[rng.choice(hard, size=_PAIR_COUNT)]


def _objective(beta: np.ndarray, folds: list[np.ndarray]) -> tuple[float, np.ndarray]:
    loss = 0.0
    grad = np.zeros(6, dtype=np.float64)
    for fold in folds:
        for start in range(0, len(fold), 65536):
            rows = fold[start:start + 65536]
            x, y, weight = rows[:, :6], rows[:, 6], rows[:, 7]
            z = np.einsum("ij,j->i", x, beta)
            loss += np.einsum("i,i->", weight, np.logaddexp(0, z) - y * z)
            grad += np.einsum("ij,i->j", x, weight * (expit(z) - y))
    return float(loss), grad


def _rank_objective(
    beta: np.ndarray,
    folds: list[np.ndarray],
    positives: int,
    pairs: np.ndarray | None,
    rank_weight: float,
    positive_weight: float = 1.0,
    non_tiny: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    loss, grad = _objective(beta, folds)
    if positive_weight != 1.0:
        if non_tiny is None:
            raise ValueError("Positive reweighting needs matched >=20px features")
        # Apply only the excess weight to the sparse positive subset. Neither
        # the unweighted count nor any tiny, background or duplicate row changes.
        margin = np.einsum("ij,j->i", non_tiny, beta)
        loss += (positive_weight - 1.0) * np.logaddexp(0, -margin).sum()
        grad -= (positive_weight - 1.0) * np.einsum("ij,i->j", non_tiny, expit(-margin))
    loss /= positives
    grad /= positives
    if rank_weight:
        if pairs is None or not len(pairs):
            raise ValueError("Positive ranking weight requires train-only pairs")
        gap = np.einsum("ij,j->i", pairs, beta)
        loss += rank_weight * np.logaddexp(0, -gap).mean()
        grad -= rank_weight * np.einsum("ij,i->j", pairs, expit(-gap)) / len(gap)
    return float(loss), grad


def _proxy_counts(scores: np.ndarray, matches: _Matches) -> tuple[np.ndarray, np.ndarray]:
    """Pool proposal/TP histograms, reassigning each GT to its highest scoring hit."""
    # First qualifying WIDER threshold, with exact float64 threshold endpoints.
    bucket = np.searchsorted(-_THRESHOLDS, -np.asarray(scores, np.float64), side="left")
    hit = matches.owner >= 0
    ids, matched = matches.owner[hit], bucket[hit]
    first = np.full(len(matches.sizes), len(_THRESHOLDS), dtype=np.int32)
    np.minimum.at(first, ids, matched)
    # Unmatched proposals count for every proxy. Best hits on excluded GTs are
    # ignored, as are scenes without GT in the WIDER evaluator.
    background = np.bincount(bucket[matches.owner == -1], minlength=1001)[:1000]
    sizes = matches.sizes
    subsets = (np.ones(len(sizes), bool), sizes < 20, sizes >= 20, sizes >= 28, sizes >= 48,
               matches.source_heights > 10)
    counts = np.empty((len(subsets), 2, 1000), dtype=np.int64)
    totals = np.empty(len(subsets), dtype=np.int64)
    for index, subset in enumerate(subsets):
        totals[index] = subset.sum()
        counts[index, 0] = background + np.bincount(matched[subset[ids]], minlength=1001)[:1000]
        counts[index, 1] = np.bincount(first[subset], minlength=1001)[:1000]
    return counts, totals


def _proxy_ap(counts: np.ndarray, totals: np.ndarray) -> np.ndarray:
    """Compute AP for all, four input size bins, and source heights above 10 px."""
    proposals, hits = counts.cumsum(axis=2).transpose(1, 0, 2)
    precision = hits / np.maximum(proposals, 1)
    recall = hits / np.maximum(totals[:, None], 1)
    # Vectorized VOC precision envelope for the fixed 1,000 thresholds.
    envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
    return (np.diff(recall, prepend=0.0, axis=1) * envelope).sum(axis=1)


def _utility(ap: np.ndarray) -> float:
    return float(0.40 * ap[4] + 0.30 * ap[3] + 0.30 * ap[2])


def _affine_coefficients(beta: np.ndarray) -> np.ndarray:
    """Fold all positive logit scales and shifts into six deployment coefficients."""
    shifts, scales = np.asarray(_AFFINE).T
    coefficients = scales[:, None] * beta
    coefficients[:, 0] += shifts
    return coefficients


def _held_out_scores(features: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Score every scaling at once with FP32 coefficients, FP64 sums and FP32 output."""
    logits = np.einsum("ij,kj->ki", features, coefficients.astype(np.float32), dtype=np.float64)
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite out-of-fold logit")
    expit(logits, out=logits)
    logits *= 0.989
    logits += 0.01
    return logits.astype(np.float32)


def _select_candidate(
    aps: dict[_Candidate, np.ndarray],
    fold_retention: dict[_Candidate, np.ndarray],
) -> _Candidate:
    """Gate pooled AP and every held-out fold against the same fitted reference."""
    if _BASELINE not in aps or aps.keys() != fold_retention.keys():
        raise ValueError("Missing baseline or mismatched calibration candidates")
    for candidate, ap in aps.items():
        per_fold = fold_retention[candidate]
        if ap.shape != (6,) or per_fold.shape != (_FOLDS, 2):
            raise ValueError("Incomplete OOF calibration results")
        if not np.isfinite(ap).all() or not np.isfinite(per_fold).all():
            raise ValueError("Non-finite out-of-fold AP")
    pooled_floor = aps[_BASELINE][_RETENTION] - _MAX_AP_DROP
    fold_floor = fold_retention[_BASELINE] - _MAX_AP_DROP
    winner, best = _BASELINE, -np.inf
    # Prefer the lowest solver tuple, then the least compression on a tie.
    for candidate in sorted(aps, key=lambda c: (c[:4], -c.tau, c.shift)):
        ap = aps[candidate]
        eligible = np.all(ap[_RETENTION] >= pooled_floor) and np.all(fold_retention[candidate] >= fold_floor)
        utility = _utility(ap)
        _LOG.info("WIDER train OOF b2_min=%.2f b3_min=%.2f lambda=%.2f positive_weight=%.1f "
                  "shift=%.2f tau=%.2f "
                  "AP all=%.6f tiny=%.6f >=20=%.6f >=28=%.6f >=48=%.6f source_gt10=%.6f J=%.6f eligible=%s "
                  "fold_retention=%s", *candidate, *ap, utility, eligible, fold_retention[candidate])
        if eligible and utility > best:
            winner, best = candidate, utility
    _LOG.info("WIDER train selected b2_min=%.2f b3_min=%.2f lambda=%.2f positive_weight=%.1f "
              "shift=%.2f tau=%.2f J=%.6f", *winner, best)
    return winner


class _CrossFit(NamedTuple):
    """Deployable scorer and its pooled held-out objective for one voting IoU."""

    quality: QualityCalibration
    utility: float


def _cross_fit(
    groups: list[list[np.ndarray]],
    geometry: list[list[_Matches]] | None = None,
    *,
    vote_iou: float = 0.60,
) -> _CrossFit:
    if len(groups) != _FOLDS or any(not group for group in groups):
        raise ValueError("Three nonempty image folds are required")
    folds = [np.concatenate(group) for group in groups]
    if any((not len(rows) and geometry is None) or not np.isfinite(rows).all() for rows in folds):
        raise ValueError("Non-finite or empty calibration fold")
    matches = [_join_matches(group) for group in geometry] if geometry is not None else None
    grid = _SOLVER_GRID if matches is not None else (_BASELINE,)
    scalings = _AFFINE if matches is not None else ((0.0, 1.0),)
    variants = {solver: tuple(solver._replace(shift=s, tau=t) for s, t in scalings)
                for solver in grid}
    fits: dict[_Candidate, list[np.ndarray]] = {c: [] for group in variants.values() for c in group}
    raw_counts = np.zeros((6, 2, 1000), dtype=np.int64)
    pooled = {candidate: np.zeros_like(raw_counts) for candidate in fits}
    fold_retention = {candidate: np.full((_FOLDS, 2), np.nan) for candidate in fits}
    totals = np.zeros(6, dtype=np.int64)
    for index, held_out in enumerate(folds):
        train = [rows for i, rows in enumerate(folds) if i != index]
        positives = sum(np.count_nonzero(rows[:, 6]) for rows in train)
        if not 0 < positives < sum(len(rows) for rows in train):
            raise ValueError("Each cross-fit training partition needs both classes")
        pairs, non_tiny = None, None
        if matches is not None:
            raw_scores = expit(held_out[:, 1].astype(np.float64)).astype(np.float32)
            counts, fold_totals = _proxy_counts(raw_scores, matches[index])
            raw_counts += counts
            totals += fold_totals
            fit_matches = [m for i, m in enumerate(matches) if i != index]
            pairs = _rank_pairs(train, fit_matches, 224 + index)
            selected = []
            for rows, scene in zip(train, fit_matches, strict=True):
                hits = np.flatnonzero(rows[:, 6] == 1)
                selected.append(rows[hits[scene.sizes[scene.owner[hits]] >= 20], :6])
            non_tiny = np.concatenate(selected)
        # Warm starts are local to one training partition. Carrying solutions
        # across folds would leak information from the next held-out images.
        starts: dict[tuple[float, float, float], np.ndarray] = {}
        previous: dict[float, np.ndarray] = {}
        for solver in grid:
            b2_min, b3_min, rank, weight = solver[:4]
            initial = starts.get((b3_min, rank, weight), previous.get(weight))
            initial = np.array([0., 1., 0., 0., 0., 0.]) if initial is None else initial.copy()
            initial[2] = max(initial[2], b2_min)
            initial[3] = max(initial[3], b3_min)
            bounds = ((None, None), (1e-5, None), (b2_min, None), (b3_min, None), (None, 0), (0, None))
            fit = minimize(_rank_objective, initial,
                           args=(train, positives, pairs, rank, weight, non_tiny),
                           method="L-BFGS-B", jac=True, bounds=bounds)
            if not fit.success or not np.isfinite(fit.x).all():
                raise RuntimeError(f"Constrained quality fit failed: {fit.message}")
            loss, _ = _objective(fit.x, [held_out])
            if not np.isfinite(loss):
                raise ValueError("Non-finite out-of-fold score")
            _LOG.info("WIDER train vote_iou=%.2f fold %d, b2_min=%.2f b3_min=%.2f lambda=%.2f "
                      "positive_weight=%.1f, rows %d, held-out base log loss %.6f",
                      vote_iou, index, *solver[:4], len(held_out),
                      loss / max(held_out[:, 7].sum(), 1e-8))
            starts[b3_min, rank, weight] = previous[weight] = fit.x
            if matches is None:
                fits[_BASELINE].append(fit.x)
                continue
            coefficients = _affine_coefficients(fit.x)
            scores = _held_out_scores(held_out[:, :6], coefficients)
            for candidate, beta, score in zip(variants[solver], coefficients, scores, strict=True):
                fits[candidate].append(beta)
                counts, fold_totals = _proxy_counts(score, matches[index])
                pooled[candidate] += counts
                fold_retention[candidate][index] = _proxy_ap(counts[_RETENTION], fold_totals[_RETENTION])
    winner, utility = _BASELINE, 0.0
    if matches is not None:
        raw_ap = _proxy_ap(raw_counts, totals)
        _LOG.info("WIDER train OOF raw scores on voted boxes AP all=%.6f tiny=%.6f "
                  ">=20=%.6f >=28=%.6f >=48=%.6f source_gt10=%.6f", *raw_ap)
        aps = {c: _proxy_ap(counts, totals) for c, counts in pooled.items()}
        winner = _select_candidate(aps, fold_retention)
        utility = _utility(aps[winner])
    # Averaging the transformed folds is equivalent to transforming their mean.
    beta = np.mean(fits[winner], axis=0)
    quality = QualityCalibration(coefficients=tuple(beta.tolist()), vote_iou_threshold=vote_iou)
    return _CrossFit(quality, utility)


@contextmanager
def _predictor(
    model: Any, device: torch.device | str, spec: PackedHeadSpec, *, serialized: bool,
) -> Iterator[Callable[[np.ndarray], np.ndarray]]:
    if serialized:
        payload = export_onnx_bytes(model, model.config, head_source="o2m", precision=PrecisionMode.FP16)
        with closing(Session.from_onnx(payload)) as session:
            exe = session.executable
            if exe.o2o_capable or exe.config.precision != PrecisionMode.FP16 or exe.head_spec != spec:
                raise ValueError("Expected the fixed-640 FP16 O2M graph for reserved calibration")
            yield session.run_raw
        return

    deploy = model.export_deploy_model(head_source="o2m").to(device).eval()
    use_half = torch.device(device).type == "cuda"
    if use_half:
        deploy.half()

    def predict(x: np.ndarray) -> np.ndarray:
        inputs = torch.from_numpy(x).to(device, dtype=torch.float16 if use_half else torch.float32)
        return deploy(inputs).float().cpu().numpy()

    yield predict


@torch.inference_mode()
def fit_train_quality_calibration(
    model: Any,
    images_dir: str | Path,
    label_path: str | Path,
    *,
    device: torch.device | str,
    calibration_paths: frozenset[Path] | None = None,
) -> QualityCalibration:
    """Cross-fit a constrained logistic model on unaugmented WIDER train scenes.

    Args:
        model: Dual-head EMA network, folded here with its O2M weights.
        images_dir: WIDER train image root.
        label_path: Corresponding training label file.
        device: Device for full-train BCE calibration when no reservation is supplied.
        calibration_paths: Exact WIDER train reservation for FP16 ONNX rank calibration.
            Omit for BCE-only fitting on small fixtures without a reservation.

    Returns:
        Mean of the three image-disjoint fits with voting and calibration enabled.

    Raises:
        ValueError: If training provenance, observations or folds are invalid.
        RuntimeError: If the optimizer fails to converge.
    """
    scenes = _scenes(Path(images_dir), Path(label_path), calibration_paths)
    if len(scenes) < _FOLDS:
        raise ValueError("Need at least three WIDER train scenes")
    spec = PackedHeadSpec.from_input_hw(640, 640, profile=HeadProfile.OMNI)
    reserved = calibration_paths is not None
    votes = _VOTE_IOUS if reserved else (0.60,)
    decodes = {
        vote: DecodeConfig(
            score_threshold=0.02, top_k_pre_nms=spec.num_candidates, max_detections=spec.num_candidates,
            quality_calibration=QualityCalibration(vote_iou_threshold=vote) if reserved else None,
        ) for vote in votes
    }
    groups: dict[float, list[list[np.ndarray]]] = {v: [[] for _ in range(_FOLDS)] for v in votes}
    geometry: dict[float, list[list[_Matches]]] = {v: [[] for _ in range(_FOLDS)] for v in votes}
    with _predictor(model, device, spec, serialized=reserved) as predict:
        for index, (path, gt) in enumerate(scenes):
            with Image.open(path) as image:
                x, tf = apply_letterbox_rgb(np.asarray(image.convert("RGB")), 640, 640,
                                            pad_value=model.config.pad_value)
            raw = predict(x)
            fold = index % _FOLDS
            for vote, decode in decodes.items():
                features, boxes = calibration_samples(raw, spec, tf, decode)
                matches = _match_boxes(boxes, gt, tf.scale)
                labels, weights = _training_targets(matches)
                rows = np.column_stack((features, labels, weights))
                if reserved:
                    geometry[vote][fold].append(matches)
                else:
                    rows = rows.astype(np.float32)
                groups[vote][fold].append(rows)
            del raw
    if not reserved:
        return _cross_fit(groups[0.60]).quality

    results = []
    for vote in votes:
        _LOG.info("WIDER train cross-fit vote_iou=%.2f scenes=%d", vote, len(scenes))
        results.append(_cross_fit(groups.pop(vote), geometry.pop(vote), vote_iou=vote))
    best = max(results, key=lambda fit: (fit.utility, -fit.quality.vote_iou_threshold))
    _LOG.info("WIDER train selected vote_iou=%.2f J=%.6f", best.quality.vote_iou_threshold, best.utility)
    return best.quality


def _checkpoint_reservation(checkpoint: dict[str, Any], images: Path) -> frozenset[Path]:
    """Validate the trainer's terminal state and its canonical relative image names."""
    config = checkpoint.get("config")
    stage, epoch = checkpoint.get("stage"), checkpoint.get("epoch")
    if not (
        isinstance(config, dict) and config.get("tier") == "apex"
        and checkpoint.get("tier", "apex") == "apex"
        and stage in ("a2", "b") and config.get("stage", stage) == stage
        and checkpoint.get("profile") == "omni" and config.get("profile", "omni") == "omni"
        and type(epoch) is int and epoch > 0 and type(config.get("epochs")) is int
        and epoch == config["epochs"] and not config.get("max_steps") and not config.get("max_wider_samples")
        and checkpoint.get("quality_calibration_source", "wider_train") == "wider_train"
        and all(isinstance(checkpoint.get(key), dict) and checkpoint[key]
                for key in ("ema", "model", "anchor_ema"))
    ):
        raise ValueError("Expected a completed Apex omni A2 or B checkpoint with train-only provenance")
    names = checkpoint.get("calibration_images")
    if not (isinstance(names, list) and len(names) == _RESERVATION_SIZE
            and all(isinstance(name, str) and name.strip() for name in names)
            and len(set(names)) == _RESERVATION_SIZE):
        raise ValueError("Expected 2,560 unique WIDER train calibration images")
    forbidden = _denylist()
    for name in names:
        relative = Path(name)
        if relative.is_absolute() or relative.as_posix() != name or not relative.name:
            raise ValueError(f"Invalid relative calibration image: {name}")
        _check_path(images / relative, forbidden, require_train=True)
    return frozenset(images / name for name in names)


def recalibrate_apex_checkpoint(
    checkpoint_path: str | Path, dataset_root: str | Path, *, device: torch.device | str = "cpu",
) -> QualityCalibration:
    """Refit a completed Apex EMA on its saved WIDER train reservation in place.

    Args:
        checkpoint_path: Terminal omni A2 or B checkpoint to replace atomically.
        dataset_root: WIDER root containing train/images and train/label.txt.
        device: Device for the restored EMA. Reserved inference uses FP16 O2M ONNX.

    Returns:
        The train-fitted scorer and voting threshold written to the checkpoint.

    Raises:
        ValueError: If the checkpoint, reservation or training split is invalid.
        RuntimeError: If weights are incompatible or a constrained fit fails.
        OSError: If reading data or saving the replacement fails.
    """
    path = Path(checkpoint_path)
    train = Path(dataset_root) / "train"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected an Apex checkpoint mapping")
    reserved = _checkpoint_reservation(checkpoint, train / "images")
    state = checkpoint["ema"]
    has_adapters = any(key.startswith("kd_adapters.") for key in state)
    factory = DetectorConfig.apex_perception if "perc_head.pred.weight" in state else DetectorConfig.apex
    model = RepBlazeDetector(
        factory(), teacher_channels=SCRFD_PYRAMID_CHANNELS if has_adapters else 0,
    )
    model.load_state_dict(state, strict=True)
    quality = fit_train_quality_calibration(
        model.to(device).eval(), train / "images", train / "label.txt",
        device=device, calibration_paths=reserved,
    )
    checkpoint["quality_calibration"] = asdict(quality)
    checkpoint["quality_calibration_source"] = "wider_train"
    # Keep a unique sibling on the same filesystem until serialization succeeds.
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as directory:
        temporary = Path(directory) / path.name
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    return quality
