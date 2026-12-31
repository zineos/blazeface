"""Leaf ONNX graph serialization, deploy folding wrapper, and safetensors I/O."""

from __future__ import annotations

import copy
import importlib
import io
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from blazeface.config import ARCHITECTURE_FIELDS, DecodeConfig, DetectorConfig, QualityCalibration
from blazeface.errors import VerificationError
from blazeface.types import PackedHeadSpec, PrecisionMode, parse_strict_bool_flag

__all__: tuple[str, ...] = (
    "count_weight_bytes",
    "export_onnx_bytes",
    "load_safetensors_weights",
    "prepare_deploy_module",
    "save_safetensors_weights",
)


def prepare_deploy_module(model: Any, head_source: str = "o2o") -> Any:
    """Fold training branches into an isolated CPU FP32 eval module without mutating `model`.

    Args:
        model: PyTorch detector module (optionally exposing `export_deploy_model()`).
        head_source: Prediction branch to retain during folding.

    Returns:
        Independent CPU FP32 eval-mode deploy module with `requires_grad=False`.
    """
    torch = importlib.import_module("torch")
    if head_source not in ("o2o", "o2m"):
        raise ValueError(f"Unknown head_source: {head_source!r}")
    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "export_deploy_model"):
        # Keep existing third-party no-argument folding hooks compatible.
        deploy = (model.export_deploy_model() if head_source == "o2o"
                  else model.export_deploy_model(head_source=head_source))
        if hasattr(model, "train") and bool(getattr(model, "training", False)) != was_training:
            model.train(was_training)
    else:
        if head_source != "o2o":
            raise ValueError("Cannot select O2M on an already folded model")
        deploy = copy.deepcopy(model)
    deploy = deploy.eval().to(device="cpu", dtype=torch.float32)
    for param in deploy.parameters():
        param.requires_grad_(False)
    return deploy


def count_weight_bytes(deploy_model: Any, precision: PrecisionMode) -> int:
    """Compute theoretical serialized weight byte footprint for `deploy_model`.

    Args:
        deploy_model: Folded PyTorch deploy module.
        precision: Target storage precision (`FP32`, `FP16`, or `W8A16`).

    Returns:
        Total parameter storage size in bytes.
    """
    elem_bytes = (
        1 if precision == PrecisionMode.W8A16 else (2 if precision == PrecisionMode.FP16 else 4)
    )
    total_elems = sum(int(p.numel()) for p in deploy_model.parameters())
    return total_elems * elem_bytes


def _compact_onnx_names(graph: Any, *, omit_conv_defaults: bool = False) -> None:
    """Compact internal names and optional Conv attributes without changing tensor data."""
    external = {value.name for value in (*graph.input, *graph.output)}
    names: dict[str, str] = {}

    def rename(key: str) -> str:
        if not key or key in external:
            return key
        if key not in names:
            names[key] = f"v{len(names)}"
        return names[key]

    for value in (*graph.initializer, *graph.value_info):
        value.name = rename(value.name)
    for index, node in enumerate(graph.node):
        node.name = f"n{index}"
        if omit_conv_defaults and node.op_type == "Conv" and not node.domain:
            # ONNX defaults both spatial attributes to one along each axis.
            for attr in reversed(node.attribute):
                if attr.name in ("dilations", "strides") and tuple(attr.ints) == (1, 1):
                    node.attribute.remove(attr)
        for ports in (node.input, node.output):
            for slot, key in enumerate(ports):
                ports[slot] = rename(key)


def export_onnx_bytes(
    model: Any,
    config: DetectorConfig,
    *,
    precision: PrecisionMode | None = None,
    opset_version: int = 17,
    head_source: str = "o2o",
) -> bytes:
    """Fold training branches in FP32 and export a single-output `[1, 6F, H/16, W/16]` ONNX graph.

    Args:
        model: PyTorch detector module (optionally exposing `export_deploy_model()`).
        head_source: Prediction branch to retain during folding.
        config: Target `DetectorConfig` (`Core` 96ch or `Omni` 192ch).
        precision: Optional precision override (`FP32` or `FP16`).
        opset_version: ONNX opset version (default `17` for WebGPU / ORT compatibility).

    Returns:
        Serialized ONNX `.onnx` binary payload.

    Raises:
        VerificationError: If exported output shape or finiteness violates `PackedHeadSpec`.
    """
    torch = importlib.import_module("torch")
    onnx = importlib.import_module("onnx")

    prec = precision if precision is not None else config.precision
    deploy = prepare_deploy_module(model, head_source)
    actual = getattr(deploy, "config", None)
    if isinstance(actual, DetectorConfig) and any(
        getattr(actual, key) != getattr(config, key) for key in (*ARCHITECTURE_FIELDS, "profile")
    ):
        raise VerificationError("ONNX metadata does not match the detector architecture")
    spec = PackedHeadSpec.from_input_hw(
        config.input_height, config.input_width, profile=config.profile
    )
    sample = torch.zeros(1, 3, config.input_height, config.input_width, dtype=torch.float32)

    with torch.inference_mode():
        ref_out = deploy(sample)
    expected_shape = (1, spec.total_channels, spec.grid_height, spec.grid_width)
    if tuple(int(d) for d in ref_out.shape) != expected_shape:
        raise VerificationError(
            f"Deploy model output shape {tuple(ref_out.shape)} != expected {expected_shape}"
        )
    if not bool(torch.isfinite(ref_out).all().item()):
        raise VerificationError("Deploy model emitted non-finite reference output during export")

    export_mod = deploy
    if prec == PrecisionMode.FP16:
        fp16_core = copy.deepcopy(deploy).half()

        class _Fp32BoundaryFp16Core(torch.nn.Module):
            def __init__(self, inner: Any) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, x: Any) -> Any:
                return self.inner(x.half()).float()

        export_mod = _Fp32BoundaryFp16Core(fp16_core).eval()

    with io.BytesIO() as graph_bytes:
        torch.onnx.export(
            export_mod,
            (sample,),
            graph_bytes,
            opset_version=opset_version,
            input_names=["images"],
            output_names=["packed_predictions"],
            do_constant_folding=True,
            dynamo=False,
        )
        proto = onnx.load_model_from_string(graph_bytes.getvalue())
        deep_head = config.head_cls_depth > 1 or config.head_reg_depth > 1
        if deep_head:
            _compact_onnx_names(proto.graph, omit_conv_defaults=bool(config.perception_channels))
        o2o_flag = (
            "1"
            if parse_strict_bool_flag(
                getattr(deploy, "o2o_capable", False)
            )
            else "0"
        )
        del proto.metadata_props[:]
        props = {
            "profile": config.profile.value,
            "o2o_capable": o2o_flag,
            "precision": prec.value,
            "weight_bytes": str(count_weight_bytes(deploy, prec)),
            "pad_value": str(config.pad_value),
        }
        for name in ARCHITECTURE_FIELDS:
            props[name] = str(getattr(config, name))
        if deep_head:
            # Keep the branch-specific quality descriptor in its own metadata
            # field. Default decode settings need no additional graph bytes.
            options = replace(config.decode, quality_calibration=None)
            if options != DecodeConfig():
                fields = asdict(options)
                del fields["quality_calibration"]
                props["decode_options"] = json.dumps(fields, separators=(",", ":"), allow_nan=False)
        quality = config.decode.quality_calibration
        if quality is not None and o2o_flag == "0":
            props["quality_calibration"] = json.dumps(asdict(quality), allow_nan=False)
        for m_key, m_val in props.items():
            prop = proto.metadata_props.add()
            prop.key = m_key
            prop.value = m_val
        onnx.checker.check_model(proto)
        return proto.SerializeToString()


def save_safetensors_weights(
    model: Any,
    output_path: str | Path,
    *,
    precision: PrecisionMode = PrecisionMode.FP16,
    metadata: dict[str, str] | None = None,
    fold_deploy: bool = True,
    head_source: str = "o2o",
) -> Path:
    """Save model weights in deterministic `safetensors` format without Python pickle.

    Args:
        model: PyTorch module to serialize.
        output_path: Destination `.safetensors` file path.
        precision: Storage precision (`FP16` or `FP32`).
        metadata: Optional string metadata dictionary embedded in the header.
        head_source: Prediction branch to retain during folding.
        fold_deploy: Fold reparameterized branches into deploy form before saving.

    Returns:
        Resolved `Path` to the written `.safetensors` file.
    """
    torch = importlib.import_module("torch")
    st_torch = importlib.import_module("safetensors.torch")

    if not fold_deploy and head_source != "o2o":
        raise ValueError("Selecting a companion head requires deploy folding")
    target_mod = prepare_deploy_module(model, head_source) if fold_deploy else model
    dtype = torch.float16 if precision == PrecisionMode.FP16 else torch.float32
    tensors: dict[str, Any] = {}
    for key, val in target_mod.state_dict().items():
        tensor = val.detach().cpu()
        if tensor.is_floating_point():
            tensor = tensor.to(dtype=dtype)
        tensors[key] = tensor.contiguous()

    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    hdr_meta = {"format": "pt", "precision": precision.value, "schema_version": "2"}
    if metadata:
        hdr_meta.update(metadata)
    config = getattr(target_mod, "config", None)
    if isinstance(config, DetectorConfig):
        for name in ARCHITECTURE_FIELDS:
            hdr_meta[name] = str(getattr(config, name))
        if config.decode.quality_calibration is not None:
            hdr_meta.setdefault("quality_calibration", json.dumps(asdict(config.decode.quality_calibration)))
    profile = getattr(config, "profile", None)
    if profile is not None:
        hdr_meta["profile"] = profile.value
    capable = parse_strict_bool_flag(getattr(target_mod, "o2o_capable", False))
    # Only a folded O2M model consumes the train-fitted quality descriptor.
    if capable and not hasattr(target_mod, "head3_o2m"):
        hdr_meta.pop("quality_calibration", None)
    hdr_meta["o2o_capable"] = "1" if capable else "0"
    st_torch.save_file(tensors, str(dst), metadata=hdr_meta)
    return dst


def load_safetensors_weights(
    model: Any,
    weights_path: str | Path,
    *,
    strict: bool = True,
) -> Any:
    """Load `safetensors` weights into `model` in FP32 precision.

    Args:
        model: Target PyTorch `nn.Module`.
        weights_path: Path to `.safetensors` checkpoint.
        strict: Require exact parameter and buffer key match.

    Returns:
        `model` with loaded weights.
    """
    torch = importlib.import_module("torch")

    with importlib.import_module("safetensors").safe_open(
        str(weights_path), framework="pt", device="cpu"
    ) as stream:
        metadata = stream.metadata() or {}
        cfg = getattr(model, "config", None)
        if isinstance(cfg, DetectorConfig):
            for name in ARCHITECTURE_FIELDS:
                if name in metadata and metadata[name] != str(getattr(cfg, name)):
                    raise VerificationError(f"Safetensors architecture mismatch for {name}")
        raw = {name: stream.get_tensor(name) for name in stream.keys()}
    casted = {
        k: (v.to(dtype=torch.float32) if v.is_floating_point() else v) for k, v in raw.items()
    }
    quality = metadata.get("quality_calibration")
    if isinstance(cfg, DetectorConfig) and "o2o_capable" in metadata:
        capable = parse_strict_bool_flag(metadata["o2o_capable"])
        if capable and not hasattr(model, "head3_o2m"):
            quality = None
        calibrated = QualityCalibration.from_metadata(json.loads(quality)) if quality else None
        model.config = replace(model.config, decode=replace(
            model.config.decode, quality_calibration=calibrated
        ))
    model.load_state_dict(casted, strict=strict)
    if "o2o_capable" in metadata:
        model.o2o_capable = parse_strict_bool_flag(metadata["o2o_capable"])
    return model
