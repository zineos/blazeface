"""Reparameterization-aware compiler entrypoints, ONNX export, and safetensors I/O."""

from __future__ import annotations

import importlib
from dataclasses import replace
from typing import Any

import numpy as np
from blazeface.compile.megart_backend import compile_with_megart, is_megart_available
from blazeface.compile.serialization import (
    count_weight_bytes,
    export_onnx_bytes,
    load_safetensors_weights,
    prepare_deploy_module,
    save_safetensors_weights,
)
from blazeface.config import DetectorConfig
from blazeface.errors import ConfigurationError
from blazeface.runtime import BackendRunner, Executable
from blazeface.types import (
    CompileTarget,
    PackedHeadSpec,
    PrecisionMode,
    parse_strict_bool_flag,
)

__all__: tuple[str, ...] = (
    "compile_detector",
    "export_onnx_bytes",
    "is_megart_available",
    "load_safetensors_weights",
    "save_safetensors_weights",
)


def _build_pytorch_runner(deploy_model: Any, precision: PrecisionMode) -> tuple[BackendRunner, int]:
    torch = importlib.import_module("torch")
    run_mod = deploy_model
    use_fp16 = precision == PrecisionMode.FP16 and torch.cuda.is_available()
    if use_fp16:
        run_mod = deploy_model.half()

    def _run(x_nchw: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            xt = torch.from_numpy(np.ascontiguousarray(x_nchw, dtype=np.float32))
            if use_fp16:
                xt = xt.half()
            out = run_mod(xt)
            return np.ascontiguousarray(out.detach().cpu().numpy())

    return _run, 0


def compile_detector(
    model: Any,
    config: DetectorConfig | None = None,
    *,
    head_source: str = "o2o",
    target: CompileTarget | None = None,
) -> Executable:
    """Compile a detector module into an immutable `Executable` for `config.target`.

    Args:
        model: PyTorch detector module (train-mode or already folded deploy-mode).
        head_source: Prediction branch to retain during folding.
        config: Optional `DetectorConfig`; defaults to model's config or `DetectorConfig()`.
        target: Optional backend override for this compilation only.

    Returns:
        Immutable `Executable` artifact bound to the requested target backend.

    Raises:
        ConfigurationError: If `config.target` is unsupported.
    """
    model_cfg = getattr(model, "config", None)
    cfg = (
        config
        if config is not None
        else (model_cfg if isinstance(model_cfg, DetectorConfig) else DetectorConfig())
    )
    if target is not None:
        cfg = replace(cfg, target=target)
    deploy = prepare_deploy_module(model, head_source)
    o2o_capable = parse_strict_bool_flag(
        getattr(deploy, "o2o_capable", False)
    )
    spec = PackedHeadSpec.from_input_hw(
        cfg.input_height, cfg.input_width, profile=cfg.profile
    )
    w_bytes = count_weight_bytes(deploy, cfg.precision)

    if cfg.target == CompileTarget.ONNX_CPU:
        onnx_bytes = export_onnx_bytes(deploy, cfg, precision=PrecisionMode.FP32)
        return Executable(
            config=cfg,
            head_spec=spec,
            weight_bytes=count_weight_bytes(deploy, PrecisionMode.FP32),
            onnx_payload=onnx_bytes,
            metadata={
                "backend": "onnxruntime_cpu_fp32",
                "profile": cfg.profile.value,
                "o2o_capable": o2o_capable,
                "onnx_bytes": len(onnx_bytes),
            },
        )

    if cfg.target == CompileTarget.PYTORCH:
        onnx_bytes = export_onnx_bytes(deploy, cfg, precision=PrecisionMode.FP32)
        return Executable(
            config=cfg,
            head_spec=spec,
            weight_bytes=count_weight_bytes(deploy, PrecisionMode.FP32),
            onnx_payload=onnx_bytes,
            runner_factory=lambda: _build_pytorch_runner(deploy, cfg.precision),
            metadata={
                "backend": "pytorch_eager",
                "profile": cfg.profile.value,
                "o2o_capable": o2o_capable,
            },
        )

    if cfg.target in (
        CompileTarget.MEGART_ANE,
        CompileTarget.MEGART_CUDA_SM89,
        CompileTarget.MEGART_CUDA_SM120,
    ):
        return compile_with_megart(deploy, cfg, o2o_capable=o2o_capable)

    raise ConfigurationError(f"Unsupported CompileTarget: {cfg.target}")
