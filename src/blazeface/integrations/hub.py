"""Hugging Face Hub artifact packager (`safetensors`, ONNX FP16/FP32, and Model Card)."""

from __future__ import annotations

import importlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from blazeface.compile import export_onnx_bytes, save_safetensors_weights
from blazeface.compile.serialization import prepare_deploy_module
from blazeface.config import ARCHITECTURE_FIELDS, DetectorConfig
from blazeface.errors import VerificationError
from blazeface.types import (
    HeadProfile,
    PackedHeadSpec,
    PrecisionMode,
    RotationConvention,
    parse_strict_bool_flag,
)

__all__: tuple[str, ...] = (
    "MAX_DEPLOY_ARTIFACT_BYTES",
    "MAX_FP16_ARTIFACT_BYTES",
    "export_huggingface_bundle",
    "push_bundle_to_hub",
    "record_bundle_metrics",
)

MAX_DEPLOY_ARTIFACT_BYTES: int = 1_000_000
MAX_FP16_ARTIFACT_BYTES: int = 500_000


def export_huggingface_bundle(
    model: Any,
    output_dir: str | Path,
    *,
    config: DetectorConfig | None = None,
    metrics: dict[str, Any] | None = None,
    repo_id: str = "neos2008/blazeface-omni",
    head_source: str = "o2o",
    export_dual_head: bool | None = None,
) -> Path:
    """Export tier-checked artifacts and a model card ready for `push_bundle_to_hub`.

    Args:
        model: Trained PyTorch detector module (multi-branch or folded).
        output_dir: Local directory to populate with Hub release artifacts.
        config: Optional `DetectorConfig`; defaults to `model.config` or `DetectorConfig()`.
        metrics: Optional dictionary of WIDER FACE AP, 3D pose MAE, and hardware latency.
        head_source: Prediction branch for the root artifact.
        export_dual_head: Include the companion directory, automatically when available by default.
        repo_id: Canonical Hugging Face Hub repository identifier for the Model Card.

    Returns:
        Resolved `Path` to the populated bundle directory.

    Raises:
        VerificationError: If an artifact reaches its FP32 or FP16 byte limit.
    """
    model_cfg = getattr(model, "config", None)
    cfg = (
        config
        if config is not None
        else (model_cfg if isinstance(model_cfg, DetectorConfig) else DetectorConfig())
    )
    if isinstance(model_cfg, DetectorConfig) and cfg.decode.quality_calibration is None:
        cfg = replace(cfg, decode=replace(
            cfg.decode, quality_calibration=model_cfg.decode.quality_calibration
        ))
    quality = cfg.decode.quality_calibration
    if (isinstance(model_cfg, DetectorConfig) and model_cfg.decode.quality_calibration is not None
            and model_cfg.decode.quality_calibration != quality):
        raise VerificationError("Export calibration differs from the detector checkpoint")
    if isinstance(model_cfg, DetectorConfig) and any(
        getattr(model_cfg, name) != getattr(cfg, name) for name in (*ARCHITECTURE_FIELDS, "profile")
    ):
        raise VerificationError("Export configuration does not match the detector architecture")
    spec = PackedHeadSpec.from_input_hw(
        cfg.input_height, cfg.input_width, profile=cfg.profile
    )
    if export_dual_head is None:
        export_dual_head = head_source == "o2o" and getattr(model, "head3_o2m", None) is not None
    if export_dual_head and head_source != "o2o":
        raise ValueError("A dual bundle requires the O2O branch at its root")
    deploy = prepare_deploy_module(model, head_source)
    deploy.config = cfg
    apex = cfg.head_cls_channels > 0
    deploy_params = sum(param.numel() for param in deploy.parameters())
    expected_apex_params = 624_290 if cfg.perception_channels == 12 else 620_280
    if apex and deploy_params != expected_apex_params:
        raise VerificationError(
            f"Apex requires exactly {expected_apex_params:,} deploy parameters, got {deploy_params:,}"
        )
    if not apex and deploy_params > 250_000:
        raise VerificationError(f"Deploy parameter budget exceeded: {deploy_params:,}")
    fp32_limit = 2_520_000 if apex else MAX_DEPLOY_ARTIFACT_BYTES
    fp16_limit = 1_260_000 if apex else MAX_FP16_ARTIFACT_BYTES
    o2o_capable = parse_strict_bool_flag(getattr(deploy, "o2o_capable", False))
    bundle = Path(output_dir)
    onnx_dir = bundle / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    st_path = save_safetensors_weights(
        deploy,
        bundle / "model.safetensors",
        precision=PrecisionMode.FP16,
        metadata={
            "repo_id": repo_id,
            "profile": cfg.profile.value,
            "o2o_capable": "1" if o2o_capable else "0",
        },
        fold_deploy=False,
    )
    onnx_fp32 = export_onnx_bytes(deploy, cfg, precision=PrecisionMode.FP32)
    onnx_fp16 = export_onnx_bytes(deploy, cfg, precision=PrecisionMode.FP16)
    st_bytes = st_path.stat().st_size
    if len(onnx_fp32) >= fp32_limit:
        raise VerificationError(
            f"FP32 ONNX artifact size {len(onnx_fp32)} must be below {fp32_limit:,} bytes"
        )
    if max(len(onnx_fp16), st_bytes) >= fp16_limit:
        raise VerificationError(f"FP16 deploy artifacts must be below {fp16_limit:,} bytes")

    (onnx_dir / "detector.onnx").write_bytes(onnx_fp32)
    (onnx_dir / "detector-fp16.onnx").write_bytes(onnx_fp16)

    arch_json = {
        "architectures": ["RepBlazeDetector"],
        "model_type": "blazeface",
        "schema_version": spec.schema_version,
        "profile": cfg.profile.value,
        "o2o_capable": o2o_capable,
        "rotation_convention": RotationConvention.APPARENT_RAY_ALIGNED.value,
        "input_height": cfg.input_height,
        "input_width": cfg.input_width,
        **{key: getattr(cfg, key) for key in ARCHITECTURE_FIELDS},
        "tier": "apex" if apex else "nano",
        "deploy_params": deploy_params,
        "quality_calibration": asdict(quality) if quality is not None else None,
        "calibration_head": "o2m" if quality is not None else None,
        "packed_head_spec": asdict(spec),
        "artifacts": {
            "safetensors_fp16_bytes": st_bytes,
            "onnx_fp16_bytes": len(onnx_fp16),
            "onnx_fp32_bytes": len(onnx_fp32),
        },
        "metrics": metrics or {},
    }
    preproc_json = {
        "image_processor_type": "BlazeFaceLetterboxProcessor",
        "input_height": cfg.input_height,
        "input_width": cfg.input_width,
        "color_format": "RGB",
        "pad_value": cfg.pad_value,
        "rescale_factor": 1.0 / 255.0,
        "score_threshold": cfg.decode.score_threshold,
        "nms_iou_threshold": cfg.decode.nms_iou_threshold,
        "nms_free_supported": o2o_capable,
    }
    (bundle / "config.json").write_text(
        json.dumps(arch_json, indent=2, sort_keys=True), encoding="utf-8"
    )
    (bundle / "preprocessor_config.json").write_text(
        json.dumps(preproc_json, indent=2, sort_keys=True), encoding="utf-8"
    )
    (bundle / "README.md").write_text(
        _render_model_card(repo_id=repo_id, arch_json=arch_json), encoding="utf-8"
    )
    if export_dual_head:
        export_huggingface_bundle(
            model, bundle / "o2m", config=cfg, repo_id=repo_id, metrics=metrics,
            head_source="o2m", export_dual_head=False,
        )
    return bundle


def record_bundle_metrics(bundle: Path, metrics: dict[str, Any], repo_id: str) -> None:
    """Attach measurements without regenerating the graph that produced them.

    Args:
        bundle: Dual-head artifact directory evaluated by the release protocol.
        metrics: Completed measurements, including the exact FP16 graph digest.
        repo_id: Repository name displayed on the model card.
    """
    for root in (bundle, bundle / "o2m"):
        config = root / "config.json"
        architecture = json.loads(config.read_text(encoding="utf-8"))
        architecture["metrics"] = metrics
        config.write_text(json.dumps(architecture, indent=2, sort_keys=True), encoding="utf-8")
        (root / "README.md").write_text(
            _render_model_card(repo_id=repo_id, arch_json=architecture), encoding="utf-8"
        )


def _render_model_card(*, repo_id: str, arch_json: dict[str, Any]) -> str:
    art = arch_json["artifacts"]
    metrics = arch_json.get("metrics") or {}
    easy = metrics.get("wider_easy_ap", "pending")
    med = metrics.get("wider_medium_ap", "pending")
    hard = metrics.get("wider_hard_ap", "pending")
    pose_mae = metrics.get("pose_mae_deg", "pending")
    is_omni = arch_json.get("profile") == HeadProfile.OMNI.value
    ch = 192 if is_omni else 96
    fields_desc = (
        "`[face_logit(0), ltrb(1..4), landmarks_xy(5..14), landmarks_log_scale(15..19), "
        "landmarks_vis_logit(20..24), rot_6d(25..30), blur_logit(31)]`"
        if is_omni
        else "`[face_logit(0), ltrb(1..4), landmarks_xy(5..14), landmark_logit(15)]`"
    )
    p3_end = 127 if is_omni else 63
    p4_rng = "128..159" if is_omni else "64..79"
    p5_rng = "160..191" if is_omni else "80..95"
    return f"""---
library_name: safetensors
tags:
  - face-detection
  - facial-landmarks
  - head-pose-estimation
  - uncertainty-estimation
  - edge-ai
  - webgpu
  - onnx
  - megart
datasets:
  - CUHK-CSE/wider_face
license: other
license_name: apache-2.0-code-non-commercial-dataset-weights
license_link: LICENSE
---

# {repo_id}

Tier: **{arch_json['tier']}**, {arch_json['deploy_params']:,} deploy parameters.
Classifier/regressor widths: `{arch_json['head_cls_channels']}/{arch_json['head_reg_channels']}`
(zero denotes a shared stem). Packed output: `[1, {ch}, H/16, W/16]`.

## Artifact Footprint & Benchmarks

- **FP16 `model.safetensors`**: `{art["safetensors_fp16_bytes"]:,}` bytes
- **FP16 `onnx/detector-fp16.onnx`**: `{art["onnx_fp16_bytes"]:,}` bytes
- **FP32 `onnx/detector.onnx`**: `{art["onnx_fp32_bytes"]:,}` bytes
- **NMS-Free (`BF_DECODE_FLAG_NMS_FREE`) Capable**: `{arch_json.get("o2o_capable", False)}`
- **WIDER FACE Validation (`Easy / Medium / Hard`)**: `{easy} / {med} / {hard}`
- **3D Head Pose Geodesic / Euler MAE (`deg`)**: `{pose_mae}`

## Output Tensor Packing (`[1, {ch}, H/16, W/16]`)

- Channels `0..{p3_end}`: `P3` (`stride 8`) packed via shared split `2x2` selector (`P3(c, y, x) = Y(4*c + 2*(y&1) + (x&1), y>>1, x>>1)`).
- Channels `{p4_rng}`: `P4` (`stride 16`) direct.
- Channels `{p5_rng}`: `P5` (`stride 32`) `2x` nearest upsampled.
- Per-cell fields: {fields_desc}.

## License & Provenance

- **Engine, compiler integration, C11 64B/128B ABI, and WebGPU code**: `Apache-2.0`.
- **Pretrained weights**: Trained on research face perception benchmarks (WIDER FACE 5-pt, 300W-LP, WFLW deduplicated against WIDER val; AFLW2000-3D held out strictly for evaluation) and inherit upstream non-commercial research terms.
"""


def push_bundle_to_hub(
    bundle_dir: str | Path,
    repo_id: str,
    *,
    private: bool = False,
    token: str | None = None,
) -> str:
    """Upload a directory exported by `export_huggingface_bundle` to Hugging Face Hub.

    Args:
        bundle_dir: Directory produced by `export_huggingface_bundle`.
        repo_id: Target Hugging Face Hub model repository ID (e.g. `neos2008/blazeface-omni`).
        private: Whether to create the repository as private.
        token: Optional Hugging Face write token (falls back to cached login token).

    Returns:
        URL of the uploaded Hugging Face Hub commit/repository.
    """
    hf_hub = importlib.import_module("huggingface_hub")
    api = hf_hub.HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    commit_info = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(bundle_dir),
        commit_message="Upload BlazeFace Omni-32 safetensors, FP16/FP32 ONNX, and Model Card",
    )
    return str(getattr(commit_info, "commit_url", f"https://huggingface.co/{repo_id}"))
