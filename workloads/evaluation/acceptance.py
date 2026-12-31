"""Evaluate the exact FP16 release artifacts under fixed, dynamic and pose protocols."""

from __future__ import annotations

import hashlib
import math
import tempfile
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from blazeface.config import DecodeConfig, DetectorConfig
from blazeface.integrations import export_huggingface_bundle
from blazeface.runtime import Session
from blazeface.types import PrecisionMode
from workloads.evaluation.pose_eval import evaluate_session_on_aflw2000
from workloads.evaluation.widerface import (
    evaluate_deploy_on_widerface_dynamic,
    evaluate_session_on_widerface,
)

__all__: tuple[str, ...] = ("APEX_AP_MINIMUMS", "apex_accuracy_met", "evaluate_folded_branches")

APEX_AP_MINIMUMS = {"easy_ap": 0.9057, "medium_ap": 0.8723, "hard_ap": 0.7018}


def apex_accuracy_met(summary: dict[str, Any]) -> bool:
    """Check unrounded AP and strict Euler MAE on the same fixed O2M branch.

    Args:
        summary: Per-mode acceptance reports.

    Returns:
        True only for complete finite metrics within the physical bounds.
    """
    fixed = summary.get("wider_fixed_640", {}).get("o2m_nms", {})
    mae = summary.get("aflw2000_3d", {}).get("o2m_nms", {}).get("euler_mae_deg")
    return (type(mae) in (float, int) and math.isfinite(mae) and 0 <= mae < 7.5
            and all(type(fixed.get(metric)) in (float, int) and floor <= fixed[metric] <= 1.0
                    for metric, floor in APEX_AP_MINIMUMS.items()))


def evaluate_folded_branches(
    model: Any,
    config: DetectorConfig,
    val_images_dir: Path,
    ground_truth_dir: Path,
    pose_json: Path,
    pose_images: Path,
    *,
    device: torch.device,
    max_images: int | None = None,
    bundle_dir: Path | None = None,
) -> dict[str, Any]:
    """Run three WIDER modes at two resolutions and all three pose modes.

    Args:
        model: Unfused dual-head EMA detector for dynamic-resolution diagnostics.
        config: Fixed resolution compiler configuration.
        val_images_dir: WIDER validation image root.
        ground_truth_dir: WIDER official annotation directory.
        pose_json: Held-out pose manifest.
        pose_images: Held-out image directory.
        device: Device for native-resolution inference.
        max_images: Optional per-protocol subset size for smoke tests.
        bundle_dir: Already exported dual bundle. Omit to export into a temporary directory.

    Returns:
        Fixed, dynamic, pose and memory reports with FP16 O2M artifact provenance.

    Raises:
        RuntimeError: If an artifact, calibration or evaluation protocol is invalid.
    """
    if bundle_dir is None:
        with tempfile.TemporaryDirectory(prefix="blazeface_eval_") as directory:
            bundle = export_huggingface_bundle(model, directory, config=config)
            return evaluate_folded_branches(
                model, config, val_images_dir, ground_truth_dir, pose_json, pose_images,
                device=device, max_images=max_images, bundle_dir=bundle,
            )
    fixed, dynamic, pose = {}, {}, {}
    apex = config.head_cls_channels > 0
    protocol: dict[str, Any] = {}
    for source in ("o2m", "o2o"):
        deploy = model.export_deploy_model(head_source=source).to(device).eval()
        folder = Path(bundle_dir) / "o2m" if source == "o2m" else Path(bundle_dir)
        payload = (folder / "onnx" / "detector-fp16.onnx").read_bytes()
        decode = DecodeConfig(top_k_pre_nms=8400, max_detections=8400)
        with closing(Session.from_onnx(payload, decode_config=decode)) as session:
            exe = session.executable
            if (exe.o2o_capable != (source == "o2o") or exe.config.precision != PrecisionMode.FP16
                    or exe.config.profile != config.profile or
                    (exe.config.input_height, exe.config.input_width) != (640, 640)):
                raise RuntimeError(f"Invalid fixed-640 FP16 {source} artifact")
            quality = session.decode_config.quality_calibration
            if source == "o2m":
                if apex and (quality is None or quality.flags != 7):
                    raise RuntimeError("Apex requires O2M score calibration and both votes")
                expected = config.decode.quality_calibration
                if expected is not None and quality != expected:
                    raise RuntimeError("Checkpoint and FP16 artifact calibration differ")
                protocol = {
                    "artifact": "o2m/onnx/detector-fp16.onnx",
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "input_size": 640, "passes": 1, "tta": False,
                    "quality_calibration": asdict(quality) if quality is not None else None,
                }
            for free in ((False, True) if source == "o2o" else (False,)):
                mode = source + ("_nms_free" if free else "_nms")
                fixed[mode] = asdict(evaluate_session_on_widerface(
                    session, val_images_dir, ground_truth_dir, max_detections=8400,
                    nms_free=free, max_images=max_images,
                ))
                dynamic[mode] = asdict(evaluate_deploy_on_widerface_dynamic(
                    deploy, val_images_dir, ground_truth_dir, profile=config.profile,
                    o2o_capable=deploy.o2o_capable, nms_free=free, max_images=max_images,
                    quality_calibration=quality,
                ))
                if (fixed[mode]["output_overflow_total"] or any(
                    report[mode]["workspace_overflow_total"] for report in (fixed, dynamic)
                )):
                    raise RuntimeError(f"Decoder overflow in {mode}")
                if max_images is None and any(
                    result[mode]["images_evaluated"] != 3226 for result in (fixed, dynamic)
                ):
                    raise RuntimeError(f"Incomplete WIDER evaluation in {mode}")
                report = evaluate_session_on_aflw2000(
                    session, pose_json, pose_images, nms_free=free, max_images=max_images
                )
                if max_images is None and (
                    report.total_images != 1988 or report.angle_eligible_images != 1965
                ):
                    raise RuntimeError(f"Incomplete held-out pose evaluation: {report}")
                pose[mode] = asdict(report)
            if source == "o2m":
                ledger = asdict(session.memory_ledger())
    reports = {
        "wider_fixed_640": fixed, "wider_dynamic": dynamic,
        "aflw2000_3d": pose, "memory_ledger": ledger, "fixed_640_protocol": protocol,
    }
    if apex:
        reports["single_pass_targets_met"] = max_images is None and apex_accuracy_met(reports)
    return reports
