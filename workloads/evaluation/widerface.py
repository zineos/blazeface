"""Official WIDER FACE Easy / Medium / Hard AP evaluator (subset-exact denominator + NMS-Free)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io
import torch
from blazeface.abi import decode_and_nms_numpy_reference
from blazeface.config import DecodeConfig, QualityCalibration
from blazeface.errors import ConfigurationError
from blazeface.runtime import ExecutionWorkspace, Session
from blazeface.types import DecodeStats, Detection, HeadProfile, LetterboxTransform, PackedHeadSpec
from PIL import Image

__all__: tuple[str, ...] = (
    "OFFICIAL_WIDER_VAL_IMAGES",
    "WiderEvalReport",
    "compute_widerface_ap",
    "evaluate_deploy_on_widerface_dynamic",
    "evaluate_session_on_widerface",
)

OFFICIAL_WIDER_VAL_IMAGES: int = 3226


@dataclass(frozen=True, slots=True)
class WiderEvalReport:
    """Official WIDER FACE validation AP metrics, overflow telemetry, and latency summary.

    Attributes:
        easy_ap: Easy subset Average Precision in `[0.0, 1.0]`.
        medium_ap: Medium subset Average Precision in `[0.0, 1.0]`.
        hard_ap: Hard subset Average Precision in `[0.0, 1.0]`.
        images_evaluated: Number of validation images processed.
        mean_latency_ms: Mean end-to-end inference + decode latency in milliseconds.
        nms_free: Whether evaluation ran with `BF_DECODE_FLAG_NMS_FREE`.
        workspace_overflow_total: Sum of `workspace_overflow` across evaluated frames.
        output_overflow_total: Sum of `output_overflow` across evaluated frames.
    """

    easy_ap: float
    medium_ap: float
    hard_ap: float
    images_evaluated: int
    mean_latency_ms: float
    nms_free: bool = False
    workspace_overflow_total: int = 0
    output_overflow_total: int = 0


def _box_iou_matrix(preds_xyxy: np.ndarray, gts_xyxy: np.ndarray) -> np.ndarray:
    lt = np.maximum(preds_xyxy[:, None, :2], gts_xyxy[None, :, :2])
    rb = np.minimum(preds_xyxy[:, None, 2:4], gts_xyxy[None, :, 2:4])
    wh = np.maximum(0.0, rb - lt + 1.0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_p = (preds_xyxy[:, 2] - preds_xyxy[:, 0] + 1.0) * (
        preds_xyxy[:, 3] - preds_xyxy[:, 1] + 1.0
    )
    area_g = (gts_xyxy[:, 2] - gts_xyxy[:, 0] + 1.0) * (
        gts_xyxy[:, 3] - gts_xyxy[:, 1] + 1.0
    )
    return inter / np.maximum(area_p[:, None] + area_g[None, :] - inter, 1e-6)


def _voc_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _image_eval(
    pred: np.ndarray,
    gt_xywh: np.ndarray,
    ignore: np.ndarray,
    iou_thresh: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    gt = gt_xywh.copy().astype(np.float64)
    gt[:, 2] = gt[:, 0] + gt[:, 2]
    gt[:, 3] = gt[:, 1] + gt[:, 3]

    pred_boxes = pred.copy().astype(np.float64)
    pred_boxes[:, 2] = pred_boxes[:, 0] + pred_boxes[:, 2]
    pred_boxes[:, 3] = pred_boxes[:, 1] + pred_boxes[:, 3]

    pred_recall = np.zeros(pred_boxes.shape[0], dtype=np.float64)
    recall_list = np.zeros(gt.shape[0], dtype=np.float64)
    proposal_list = np.ones(pred_boxes.shape[0], dtype=np.float64)

    ious = _box_iou_matrix(pred_boxes[:, :4], gt)
    for h in range(pred_boxes.shape[0]):
        max_idx = int(np.argmax(ious[h]))
        max_overlap = float(ious[h, max_idx])
        if max_overlap >= iou_thresh:
            if ignore[max_idx] == 0:
                recall_list[max_idx] = -1.0
                proposal_list[h] = -1.0
            elif recall_list[max_idx] == 0.0:
                recall_list[max_idx] = 1.0
        r_keep = np.where(recall_list == 1.0)[0]
        pred_recall[h] = float(len(r_keep))
    return pred_recall, proposal_list


def compute_widerface_ap(
    predictions: dict[str, dict[str, np.ndarray]],
    ground_truth_dir: str | Path,
    *,
    max_events: int | None = None,
    evaluated_only: bool = False,
) -> tuple[float, float, float]:
    """Compute official WIDER FACE Easy, Medium, and Hard AP against `.mat` ground truths.

    Args:
        predictions: Nested mapping `event_name -> image_stem -> float64[N, 5] (x, y, w, h, score)`.
        ground_truth_dir: Directory containing `wider_{face,easy,medium,hard}_val.mat`.
        max_events: Optional event subset cap.
        evaluated_only: When `True`, count GT denominator strictly over evaluated images present
            in `predictions` (prevents partial-event recall ceiling distortion on `max_images`).

    Returns:
        Tuple `(easy_ap, medium_ap, hard_ap)`.
    """
    gt_root = Path(ground_truth_dir)
    gt_mat = scipy.io.loadmat(str(gt_root / "wider_face_val.mat"))
    easy_mat = scipy.io.loadmat(str(gt_root / "wider_easy_val.mat"))
    med_mat = scipy.io.loadmat(str(gt_root / "wider_medium_val.mat"))
    hard_mat = scipy.io.loadmat(str(gt_root / "wider_hard_val.mat"))

    facebox_list = gt_mat["face_bbx_list"]
    event_list = gt_mat["event_list"]
    file_list = gt_mat["file_list"]
    setting_gts = (easy_mat["gt_list"], med_mat["gt_list"], hard_mat["gt_list"])

    thresh_num = 1000
    aps: list[float] = []
    event_num = len(event_list) if max_events is None else min(len(event_list), max_events)

    for gt_list in setting_gts:
        count_face = 0
        pr_curve = np.zeros((thresh_num, 2), dtype=np.float64)
        for i in range(event_num):
            event_name = str(event_list[i][0][0])
            if evaluated_only and event_name not in predictions:
                continue
            img_list = file_list[i][0]
            sub_gt_list = gt_list[i][0]
            bbx_list = facebox_list[i][0]
            event_preds = predictions.get(event_name, {})

            for j in range(len(img_list)):
                img_stem = str(img_list[j][0][0])
                if evaluated_only and img_stem not in event_preds:
                    continue
                gt_boxes = bbx_list[j][0].astype(np.float64)
                keep_index = sub_gt_list[j][0]
                count_face += len(keep_index)
                if len(gt_boxes) == 0:
                    continue
                pred_info = event_preds.get(img_stem)
                if pred_info is None or len(pred_info) == 0:
                    continue

                pred_work = pred_info.copy().astype(np.float64)
                scores = pred_work[:, 4]
                order = np.argsort(-scores)
                pred_work = pred_work[order]

                ignore = np.zeros(gt_boxes.shape[0], dtype=np.int32)
                if len(keep_index) != 0:
                    ignore[keep_index - 1] = 1
                pred_recall, proposal_list = _image_eval(pred_work, gt_boxes, ignore)
                pos_cum = np.cumsum((proposal_list == 1.0).astype(np.float64))
                thresh_vec = 1.0 - np.arange(1, thresh_num + 1, dtype=np.float64) / float(
                    thresh_num
                )
                counts = np.searchsorted(-pred_work[:, 4], -thresh_vec, side="right")
                valid_t = counts > 0
                last_indices = counts[valid_t] - 1
                pr_curve[valid_t, 0] += pos_cum[last_indices]
                pr_curve[valid_t, 1] += pred_recall[last_indices]

        if count_face == 0:
            aps.append(0.0)
            continue
        prec = np.divide(
            pr_curve[:, 1],
            pr_curve[:, 0],
            out=np.zeros_like(pr_curve[:, 1]),
            where=pr_curve[:, 0] > 0,
        )
        rec = pr_curve[:, 1] / float(count_face)
        aps.append(_voc_ap(rec, prec))

    return aps[0], aps[1], aps[2]


def evaluate_session_on_widerface(
    session: Session,
    val_images_dir: str | Path,
    ground_truth_dir: str | Path,
    *,
    score_threshold: float = 0.02,
    nms_iou_threshold: float = 0.45,
    top_k_pre_nms: int = 8400,
    max_detections: int = 2048,
    nms_free: bool | None = None,
    max_images: int | None = None,
) -> WiderEvalReport:
    """Run uncapped `Session` inference over WIDER FACE `val/images` and compute official APs.

    Args:
        session: Initialized BlazeFace `Session`.
        val_images_dir: Path to `widerface/val/images`.
        ground_truth_dir: Path to `benchmarks/ground_truth`.
        score_threshold: Low confidence floor (`0.02`) for full PR-curve integration.
        nms_iou_threshold: NMS IoU threshold (`0.45`).
        top_k_pre_nms: Pre-NMS candidate cap (`8400` = uncapped at `640x640`).
        max_detections: Per-image output limit (`2048` covers 475-face Hard scenes).
        nms_free: Optional override for `BF_DECODE_FLAG_NMS_FREE` (`None` inherits session flag).
        max_images: Optional subset cap for intermediate validation epochs.

    Returns:
        `WiderEvalReport` with Easy, Medium, Hard AP, overflow counters, and mean latency.
    """
    use_nms_free = session.decode_config.nms_free if nms_free is None else bool(nms_free)
    eval_cfg = DecodeConfig(
        score_threshold=score_threshold,
        nms_iou_threshold=nms_iou_threshold,
        top_k_pre_nms=top_k_pre_nms,
        max_detections=max_detections,
        clip_to_source=True,
        nms_free=use_nms_free,
    )

    def detect(rgb: np.ndarray) -> tuple[list[Detection], DecodeStats]:
        return session.detect_rgb(rgb, decode_config=eval_cfg), session.last_stats

    return _evaluate_images(detect, val_images_dir, ground_truth_dir, use_nms_free, max_images)


@torch.inference_mode()
def evaluate_deploy_on_widerface_dynamic(
    deploy_model: torch.nn.Module,
    val_images_dir: str | Path,
    ground_truth_dir: str | Path,
    *,
    profile: HeadProfile = HeadProfile.OMNI,
    o2o_capable: bool = True,
    score_threshold: float = 0.02,
    nms_iou_threshold: float = 0.45,
    max_detections: int = 2048,
    nms_free: bool = False,
    max_images: int | None = None,
    max_long_side: int = 2048,
    pad_value: int = 114,
    quality_calibration: QualityCalibration | None = None,
) -> WiderEvalReport:
    """Evaluate a folded branch at native resolution with right and bottom padding.

    Args:
        deploy_model: Folded evaluation module on its inference device.
        val_images_dir: WIDER validation image root.
        ground_truth_dir: Official validation manifests.
        profile: Packed output layout.
        o2o_capable: Whether the caller permits suppression-free decoding.
        score_threshold: Candidate score floor.
        nms_iou_threshold: Suppression overlap threshold.
        max_detections: Per-image output capacity.
        nms_free: Disable suppression for a one-to-one branch.
        max_images: Optional validation subset count.
        max_long_side: Downsample longer sides above this length without upscaling.
        pad_value: RGB border intensity.
        quality_calibration: Same fitted O2M decoder as the fixed-size artifact.

    Returns:
        AP, latency and overflow counts for the evaluated images.

    Raises:
        ConfigurationError: For invalid geometry or unsupported suppression-free decoding.
    """
    if nms_free and not (o2o_capable and getattr(deploy_model, "o2o_capable", True)):
        raise ConfigurationError("NMS-free decoding requires an O2O branch")
    if type(max_long_side) is not int or max_long_side <= 0 or not 0 <= pad_value <= 255:
        raise ConfigurationError("Invalid dynamic resolution or padding")
    side = ((max_long_side + 31) // 32) * 32
    capacity = PackedHeadSpec.from_input_hw(side, side, profile=profile).num_candidates
    workspace = ExecutionWorkspace(capacity, max_detections)
    param = next(deploy_model.parameters(), torch.empty(0))

    def detect(rgb: np.ndarray) -> tuple[list[Detection], DecodeStats]:
        h, w = rgb.shape[:2]
        scale = min(1.0, max_long_side / max(h, w))
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        h32, w32 = (nh + 31) // 32 * 32, (nw + 31) // 32 * 32
        if (nh, nw) != (h, w):
            rgb = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR))
        canvas = np.full((h32, w32, 3), pad_value, dtype=np.uint8)
        canvas[:nh, :nw] = rgb
        transform = LetterboxTransform(w, h, w32, h32, scale, 0.0, 0.0)
        spec = PackedHeadSpec.from_input_hw(h32, w32, profile=profile)
        cfg = DecodeConfig(
            score_threshold=score_threshold, nms_iou_threshold=nms_iou_threshold,
            top_k_pre_nms=spec.num_candidates, max_detections=max_detections,
            clip_to_source=True, nms_free=nms_free,
            quality_calibration=None if o2o_capable else quality_calibration,
        )
        image = torch.from_numpy(canvas).permute(2, 0, 1).unsqueeze(0)
        packed = deploy_model(image.to(param.device, param.dtype).div_(255))
        output = packed.float().contiguous().cpu().numpy()
        lib, view = workspace.native_library, workspace.view
        if lib is not None and view is not None:
            return lib.decode_and_nms(output, spec, transform, cfg, view, workspace.output_buffer)
        return decode_and_nms_numpy_reference(output, spec, transform, cfg)

    return _evaluate_images(detect, val_images_dir, ground_truth_dir, nms_free, max_images)


def _evaluate_images(
    detect: Callable[[np.ndarray], tuple[list[Detection], DecodeStats]],
    val_images_dir: str | Path,
    ground_truth_dir: str | Path,
    use_nms_free: bool,
    max_images: int | None,
) -> WiderEvalReport:
    gt_root = Path(ground_truth_dir)
    val_root = Path(val_images_dir)
    gt_mat = scipy.io.loadmat(str(gt_root / "wider_face_val.mat"))
    event_list = gt_mat["event_list"]
    file_list = gt_mat["file_list"]

    predictions: dict[str, dict[str, np.ndarray]] = {}
    evaluated = 0
    elapsed_ms = 0.0
    ws_overflow = 0
    out_overflow = 0
    max_events_reached: int | None = None

    for i in range(len(event_list)):
        event_name = str(event_list[i][0][0])
        img_list = file_list[i][0]
        event_map: dict[str, np.ndarray] = {}
        for j in range(len(img_list)):
            if max_images is not None and evaluated >= max_images:
                max_events_reached = i + 1
                break
            stem = str(img_list[j][0][0])
            img_path = val_root / event_name / f"{stem}.jpg"
            if not img_path.is_file():
                continue
            with Image.open(img_path) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            t0 = time.perf_counter()
            dets, stats = detect(rgb)
            elapsed_ms += (time.perf_counter() - t0) * 1000.0
            evaluated += 1
            ws_overflow += int(stats.workspace_overflow)
            out_overflow += int(stats.output_overflow)

            if dets:
                rows = np.asarray(
                    [[d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1, d.score] for d in dets],
                    dtype=np.float64,
                )
            else:
                rows = np.zeros((0, 5), dtype=np.float64)
            event_map[stem] = rows
        if event_map:
            predictions[event_name] = event_map
        if max_events_reached is not None:
            break

    expected_total = sum(int(len(file_list[i][0])) for i in range(len(event_list)))
    if evaluated == 0:
        raise FileNotFoundError(f"Evaluated 0 WIDER FACE validation images under {val_root}")
    if max_images is None:
        if expected_total != OFFICIAL_WIDER_VAL_IMAGES:
            raise ValueError(
                f"Corrupted WIDER FACE val manifest: expected {OFFICIAL_WIDER_VAL_IMAGES} entries, got {expected_total}"
            )
        if evaluated != OFFICIAL_WIDER_VAL_IMAGES:
            raise FileNotFoundError(
                f"Incomplete WIDER FACE validation set: evaluated {evaluated}/{OFFICIAL_WIDER_VAL_IMAGES} images under {val_root}"
            )
    if max_images is not None and evaluated < min(max_images, expected_total):
        raise FileNotFoundError(
            f"Requested {max_images} WIDER FACE validation images, found only {evaluated} under {val_root}"
        )

    easy_ap, med_ap, hard_ap = compute_widerface_ap(
        predictions,
        gt_root,
        max_events=max_events_reached,
        evaluated_only=(max_images is not None),
    )
    mean_ms = elapsed_ms / float(max(evaluated, 1))
    return WiderEvalReport(
        easy_ap=easy_ap,
        medium_ap=med_ap,
        hard_ap=hard_ap,
        images_evaluated=evaluated,
        mean_latency_ms=mean_ms,
        nms_free=use_nms_free,
        workspace_overflow_total=ws_overflow,
        output_overflow_total=out_overflow,
    )
