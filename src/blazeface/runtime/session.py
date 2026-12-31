"""Immutable `Executable` artifact and stateful `Session` execution context."""

from __future__ import annotations

import importlib
import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from blazeface.abi import (
    apply_letterbox_rgb,
    decode_and_nms_numpy_reference,
    decode_perceptions_numpy_reference,
)
from blazeface.config import ARCHITECTURE_FIELDS, DecodeConfig, DetectorConfig, QualityCalibration
from blazeface.errors import ConfigurationError, VerificationError
from blazeface.runtime.workspace import ExecutionWorkspace
from blazeface.types import (
    CompileTarget,
    DecodeStats,
    Detection,
    HeadProfile,
    LetterboxTransform,
    MemoryLedger,
    PackedHeadSpec,
    Perception,
    PrecisionMode,
    parse_strict_bool_flag,
)

__all__: tuple[str, ...] = (
    "BackendRunner",
    "Executable",
    "Session",
)

BackendRunner = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True, slots=True)
class Executable:
    """Immutable compiled detector artifact safe to share across sessions.

    Attributes:
        config: Validated `DetectorConfig` describing geometry, profile, and target.
        head_spec: Single-tensor multiscale packing contract (`96` or `192` channels).
        weight_bytes: Serialized model weight payload size in bytes.
        onnx_payload: Optional serialized ONNX model graph bytes.
        runner_factory: Optional callable constructing `(runner, extra_native_bytes, close_fn)`.
        metadata: Immutable JSON-serializable provenance and capability dictionary.
    """

    config: DetectorConfig
    head_spec: PackedHeadSpec
    weight_bytes: int
    onnx_payload: bytes | None = None
    runner_factory: Callable[..., Any] | None = None
    metadata: dict[str, Any] | None = None

    @property
    def o2o_capable(self) -> bool:
        """Return whether this executable was compiled from a One-to-One NMS-free head.

        Returns:
            `True` only when `metadata.get("o2o_capable")` is strictly `True`, `1`, or `"1"/"true"`.
        """
        return parse_strict_bool_flag((self.metadata or {}).get("o2o_capable", False))

    def save(self, directory: str | Path) -> Path:
        """Persist the compiled executable bundle (`manifest.json` + `detector.onnx`).

        Args:
            directory: Destination bundle directory path.

        Returns:
            Resolved bundle directory `Path`.

        Raises:
            VerificationError: If no serializable ONNX payload is attached.
        """
        if self.onnx_payload is None:
            raise VerificationError("Executable does not carry a serializable ONNX payload")
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "detector.onnx").write_bytes(self.onnx_payload)
        manifest = {
            "schema_version": self.head_spec.schema_version,
            "config": {
                "input_height": self.config.input_height,
                "input_width": self.config.input_width,
                **{key: getattr(self.config, key) for key in ARCHITECTURE_FIELDS},
                "pad_value": self.config.pad_value,
                "profile": self.config.profile.value,
                "target": self.config.target.value,
                "precision": self.config.precision.value,
                "decode": asdict(self.config.decode),
            },
            "head_spec": asdict(self.head_spec),
            "weight_bytes": self.weight_bytes,
            "metadata": self.metadata or {},
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        return out_dir

    @classmethod
    def load(cls, directory: str | Path) -> Executable:
        """Load a serialized `Executable` bundle from disk using ONNX Runtime CPU.

        Args:
            directory: Bundle directory written by `Executable.save`.

        Returns:
            Loaded `Executable` with `target=CompileTarget.ONNX_CPU` and preserved provenance.

        Raises:
            VerificationError: If manifest or ONNX payload files are missing.
        """
        in_dir = Path(directory)
        manifest_path = in_dir / "manifest.json"
        onnx_path = in_dir / "detector.onnx"
        if not manifest_path.is_file() or not onnx_path.is_file():
            raise VerificationError(f"Incomplete executable bundle at {in_dir}")
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        cfg_raw = raw["config"]
        decode = cfg_raw["decode"]
        if decode.get("quality_calibration") is not None:
            decode["quality_calibration"] = QualityCalibration.from_metadata(decode["quality_calibration"])
        dec_cfg = DecodeConfig(**decode)
        spec = PackedHeadSpec(**raw["head_spec"])
        profile_val = cfg_raw.get("profile", spec.profile.value)
        det_cfg = DetectorConfig(
            input_height=int(cfg_raw["input_height"]),
            input_width=int(cfg_raw["input_width"]),
            **{key: cfg_raw[key] for key in ARCHITECTURE_FIELDS if key in cfg_raw},
            pad_value=int(cfg_raw["pad_value"]),
            profile=HeadProfile(profile_val),
            target=CompileTarget.ONNX_CPU,
            precision=PrecisionMode(cfg_raw["precision"]),
            decode=dec_cfg,
        )
        payload = onnx_path.read_bytes()
        meta = dict(raw.get("metadata", {}))
        meta["serialized_from_target"] = str(cfg_raw["target"])
        meta["backend"] = "onnxruntime_cpu_loaded"
        return cls(
            config=det_cfg,
            head_spec=spec,
            weight_bytes=int(raw["weight_bytes"]),
            onnx_payload=payload,
            runner_factory=lambda: _build_ort_runner(payload, det_cfg.precision),
            metadata=meta,
        )

    def _branch_decode(self, cfg: DecodeConfig) -> DecodeConfig:
        if self.o2o_capable or cfg.nms_free:
            if cfg.quality_calibration is not None or cfg.box_vote:
                return replace(cfg, quality_calibration=None, box_vote=False)
        elif cfg.quality_calibration is None and self.config.decode.quality_calibration is not None:
            return replace(cfg, quality_calibration=self.config.decode.quality_calibration)
        return cfg

    def create_session(
        self,
        *,
        decode_config: DecodeConfig | None = None,
        workspace: ExecutionWorkspace | None = None,
    ) -> Session:
        """Create a stateful `Session` with pre-allocated native scratch buffers.

        Args:
            decode_config: Optional override for post-processing thresholds.
            workspace: Optional caller-owned `ExecutionWorkspace`.

        Returns:
            Initialized `Session`.

        Raises:
            ConfigurationError: If NMS-free mode is requested on a non-O2O artifact, or if
                neither `runner_factory` nor `onnx_payload` is available.
        """
        active_decode = self._branch_decode(decode_config or self.config.decode)
        if active_decode.nms_free and not self.o2o_capable:
            raise ConfigurationError(
                "NMS-free decoding requires an Executable explicitly marked o2o_capable=True"
            )
        ws = (
            workspace
            if workspace is not None
            else ExecutionWorkspace(
                max_candidates=max(self.head_spec.num_candidates, active_decode.top_k_pre_nms),
                max_detections=active_decode.max_detections,
            )
        )
        close_fn: Callable[[], None] | None = None
        if self.runner_factory is not None:
            built = self.runner_factory()
            if len(built) == 3:
                runner, extra_native, close_fn = built
            else:
                runner, extra_native = built
        elif self.onnx_payload is not None:
            runner, extra_native = _build_ort_runner(self.onnx_payload, self.config.precision)
        else:
            raise ConfigurationError("Executable has no bound runner_factory or onnx_payload")
        return Session(
            executable=self,
            runner=runner,
            workspace=ws,
            decode_config=active_decode,
            backend_native_bytes=extra_native,
            close_hook=close_fn,
        )


def _build_ort_runner(onnx_bytes: bytes, precision: PrecisionMode) -> tuple[BackendRunner, int]:
    ort = importlib.import_module("onnxruntime")
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1 if os.environ.get("OMP_NUM_THREADS") == "1" else 4
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    ort_sess = ort.InferenceSession(
        onnx_bytes, sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    in_meta = ort_sess.get_inputs()[0]
    in_name = in_meta.name
    expect_fp16 = "float16" in in_meta.type or (
        precision == PrecisionMode.FP16 and "float16" in in_meta.type
    )

    def _run(x_nchw: np.ndarray) -> np.ndarray:
        feed = (
            x_nchw.astype(np.float16, copy=False)
            if expect_fp16
            else x_nchw.astype(np.float32, copy=False)
        )
        outputs = ort_sess.run(None, {in_name: feed})
        return np.ascontiguousarray(outputs[0])

    return _run, len(onnx_bytes)


class Session:
    """Stateful execution context owning pre-allocated workspace and memory ledger.

    Attributes:
        executable: Parent immutable `Executable`.
        workspace: Pre-allocated native `ExecutionWorkspace`.
        decode_config: Default `DecodeConfig` for this session.
        last_stats: Telemetry from the most recent decode or detect call.
    """

    def __init__(
        self,
        executable: Executable,
        runner: BackendRunner,
        workspace: ExecutionWorkspace,
        decode_config: DecodeConfig,
        *,
        backend_native_bytes: int = 0,
        close_hook: Callable[[], None] | None = None,
    ) -> None:
        """Bind a compiled runner and pre-allocated workspace into a `Session`.

        Args:
            executable: Parent `Executable`.
            runner: Callable mapping `[1, 3, H, W]` input to `[1, 96|192, gh, gw]`.
            workspace: Pre-allocated `ExecutionWorkspace`.
            decode_config: Active `DecodeConfig`.
            backend_native_bytes: Additional native workspace/IOSurface bytes owned by backend.
            close_hook: Optional cleanup callback releasing native backend handles.
        """
        self.executable = executable
        self._runner = runner
        self.workspace = workspace
        self.decode_config = decode_config
        self._backend_native_bytes = backend_native_bytes
        self._close_hook = close_hook
        self.last_stats = DecodeStats(0, 0, 0, 0)

    @classmethod
    def from_onnx(
        cls,
        path: str | Path | bytes,
        *,
        decode_config: DecodeConfig | None = None,
        workspace: ExecutionWorkspace | None = None,
    ) -> Session:
        """Open an exported fixed-size detector without folding or re-exporting it.

        Args:
            path: ONNX file or its serialized bytes.
            decode_config: Optional caller thresholds and capacity overrides.
            workspace: Optional preallocated decode workspace.

        Returns:
            CPU runtime session bound to the original artifact and its branch metadata.

        Raises:
            VerificationError: If graph geometry, branch or weight precision is inconsistent.
        """
        onnx = importlib.import_module("onnx")
        payload = path if isinstance(path, bytes) else Path(path).read_bytes()
        proto = onnx.load_model_from_string(payload)
        graph = proto.graph
        meta = {p.key: p.value for p in proto.metadata_props}
        if len(meta) != len(proto.metadata_props) or len(graph.input) != 1 or len(graph.output) != 1:
            raise VerificationError("Expected one detector input, output and unique metadata keys")
        dims = [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim]
        if len(dims) != 4 or dims[:2] != [1, 3] or meta.get("o2o_capable") not in ("0", "1"):
            raise VerificationError("Missing detector branch or unsupported input shape")
        profile = HeadProfile(meta["profile"])
        spec = PackedHeadSpec.from_input_hw(*dims[2:], profile=profile)
        out = [d.dim_value for d in graph.output[0].type.tensor_type.shape.dim]
        if out != [1, spec.total_channels, spec.grid_height, spec.grid_width]:
            raise VerificationError("ONNX output does not match the packed detector profile")
        weights = [w for w in graph.initializer if w.data_type in (
            onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16
        )]
        fp16 = bool(weights) and all(w.data_type == onnx.TensorProto.FLOAT16 for w in weights)
        precision = PrecisionMode.FP16 if fp16 else PrecisionMode.FP32
        if meta.get("precision", precision.value) != precision.value:
            raise VerificationError("ONNX weight precision disagrees with metadata")
        options = json.loads(meta.get("decode_options", "{}"))
        if not isinstance(options, dict) or "quality_calibration" in options:
            raise VerificationError("Invalid ONNX decode options")
        try:
            decode = DecodeConfig(**options)
        except (TypeError, ValueError) as error:
            raise VerificationError("Invalid ONNX decode options") from error
        if "quality_calibration" in meta:
            quality = QualityCalibration.from_metadata(json.loads(meta["quality_calibration"]))
            if meta["o2o_capable"] != "0":
                raise VerificationError("Only O2M graphs may carry active calibration")
            decode = replace(decode, quality_calibration=quality)
        architecture = {k: int(meta[k]) for k in (*ARCHITECTURE_FIELDS, "pad_value") if k in meta}
        cfg = DetectorConfig(input_height=dims[2], input_width=dims[3], profile=profile,
                             precision=precision, decode=decode, **architecture)
        exe = Executable(config=cfg, head_spec=spec, weight_bytes=int(meta.get("weight_bytes", len(payload))),
                         onnx_payload=payload, metadata={**meta, "backend": "onnxruntime_cpu_loaded"})
        return exe.create_session(decode_config=decode_config, workspace=workspace)

    def _resolve_decode_config(self, override: DecodeConfig | None) -> DecodeConfig:
        cfg = override if override is not None else self.decode_config
        if cfg.nms_free and not self.executable.o2o_capable:
            raise ConfigurationError(
                "NMS-free decoding requires an Executable explicitly marked o2o_capable=True"
            )
        if cfg.quality_calibration is None and self.decode_config.quality_calibration is not None:
            cfg = replace(cfg, quality_calibration=self.decode_config.quality_calibration)
        return self.executable._branch_decode(cfg)

    def run_raw(self, input_nchw: np.ndarray) -> np.ndarray:
        """Execute the compiled forward graph and return `[1, 96|192, H/16, W/16]` predictions.

        Args:
            input_nchw: Normalized `[1, 3, H, W]` array matching `executable.config`.

        Returns:
            Packed multiscale output tensor of shape `[1, 96|192, H/16, W/16]`.

        Raises:
            ConfigurationError: If `input_nchw` shape violates `executable.config`.
            VerificationError: If the backend emits non-finite (`NaN`/`Inf`) predictions.
        """
        expected = (1, 3, self.executable.config.input_height, self.executable.config.input_width)
        if input_nchw.shape != expected:
            raise ConfigurationError(f"Expected input shape {expected}, got {input_nchw.shape}")
        out = self._runner(input_nchw)
        expected_out = (
            1,
            self.executable.head_spec.total_channels,
            self.executable.head_spec.grid_height,
            self.executable.head_spec.grid_width,
        )
        if out.shape != expected_out:
            raise VerificationError(
                f"Backend emitted unexpected packed shape {out.shape} != {expected_out}"
            )
        if not bool(np.any(np.isfinite(out))):
            raise VerificationError("Backend emitted all-non-finite packed prediction tensor")
        return out

    def decode_packed(
        self,
        packed_nchw: np.ndarray,
        transform: LetterboxTransform,
        *,
        decode_config: DecodeConfig | None = None,
    ) -> list[Detection]:
        """Decode packed `[1, 96|192, gh, gw]` predictions into 64B-equivalent `Detection`s.

        Args:
            packed_nchw: Packed output tensor from `run_raw`.
            transform: Affine letterbox transform back to source coordinates.
            decode_config: Optional per-call `DecodeConfig` override.

        Returns:
            Deterministic score-sorted list of `Detection` records.
        """
        cfg = self._resolve_decode_config(decode_config)
        lib = self.workspace.native_library
        view = self.workspace.view
        if (
            lib is not None
            and view is not None
            and cfg.max_detections <= self.workspace.max_detections
        ):
            dets, stats = lib.decode_and_nms(
                packed_nchw,
                self.executable.head_spec,
                transform,
                cfg,
                view,
                self.workspace.output_buffer,
            )
        else:
            dets, stats = decode_and_nms_numpy_reference(
                packed_nchw, self.executable.head_spec, transform, cfg
            )
        self.last_stats = stats
        return dets

    def decode_perceptions_packed(
        self,
        packed_nchw: np.ndarray,
        transform: LetterboxTransform,
        *,
        decode_config: DecodeConfig | None = None,
    ) -> list[Perception]:
        """Decode packed `[1, 96|192, gh, gw]` predictions into 128B `Perception` records.

        Args:
            packed_nchw: Packed output tensor from `run_raw`.
            transform: Affine letterbox transform back to source coordinates.
            decode_config: Optional per-call `DecodeConfig` override.

        Returns:
            Deterministic score-sorted list of `Perception` records.
        """
        cfg = self._resolve_decode_config(decode_config)
        lib = self.workspace.native_library
        view = self.workspace.view
        if (
            lib is not None
            and view is not None
            and cfg.max_detections <= self.workspace.max_detections
        ):
            percs, stats = lib.decode_perceptions(
                packed_nchw,
                self.executable.head_spec,
                transform,
                cfg,
                view,
                self.workspace.perception_buffer,
            )
        else:
            percs, stats = decode_perceptions_numpy_reference(
                packed_nchw, self.executable.head_spec, transform, cfg
            )
        self.last_stats = stats
        return percs

    def detect_rgb(
        self,
        image_hwc_uint8: np.ndarray,
        *,
        decode_config: DecodeConfig | None = None,
    ) -> list[Detection]:
        """Run end-to-end letterbox preprocessing, forward graph, and native 64B decoding.

        Args:
            image_hwc_uint8: RGB `uint8` image of arbitrary aspect ratio `[H, W, 3]`.
            decode_config: Optional per-call `DecodeConfig` override.

        Returns:
            List of `Detection` boxes and five-point landmarks in original image coordinates.
        """
        x_nchw, tf = apply_letterbox_rgb(
            image_hwc_uint8,
            self.executable.config.input_height,
            self.executable.config.input_width,
            pad_value=self.executable.config.pad_value,
        )
        packed = self.run_raw(x_nchw)
        return self.decode_packed(packed, tf, decode_config=decode_config)

    def perceive_rgb(
        self,
        image_hwc_uint8: np.ndarray,
        *,
        decode_config: DecodeConfig | None = None,
    ) -> list[Perception]:
        """Run end-to-end letterbox preprocessing, forward graph, and 128B omni-perception decode.

        Args:
            image_hwc_uint8: RGB `uint8` image of arbitrary aspect ratio `[H, W, 3]`.
            decode_config: Optional per-call `DecodeConfig` override.

        Returns:
            List of `Perception` records (box, 5pt, Laplace scale, visibility, 3D pose, blur).
        """
        x_nchw, tf = apply_letterbox_rgb(
            image_hwc_uint8,
            self.executable.config.input_height,
            self.executable.config.input_width,
            pad_value=self.executable.config.pad_value,
        )
        packed = self.run_raw(x_nchw)
        return self.decode_perceptions_packed(packed, tf, decode_config=decode_config)

    def memory_ledger(self) -> MemoryLedger:
        """Report four-column memory usage (`Live Storage | Allocated | Reserved | Native`).

        Returns:
            `MemoryLedger` snapshot in bytes.
        """
        alloc = 0
        reserved = 0
        if "torch" in importlib.sys.modules:
            torch_mod = importlib.sys.modules["torch"]
            if torch_mod.cuda.is_available():
                alloc = int(torch_mod.cuda.memory_allocated())
                reserved = int(torch_mod.cuda.memory_reserved())
            elif hasattr(torch_mod, "mps") and torch_mod.backends.mps.is_available():
                alloc = int(torch_mod.mps.current_allocated_memory())
                reserved = int(torch_mod.mps.driver_allocated_memory())
        return MemoryLedger(
            live_storage_bytes=self.executable.weight_bytes,
            allocated_bytes=alloc,
            reserved_bytes=reserved,
            native_workspace_bytes=self.workspace.native_bytes + self._backend_native_bytes,
        )

    def close(self) -> None:
        """Release any bound native accelerator resources (such as ANE `IOSurface` arenas)."""
        if self._close_hook is not None:
            self._close_hook()
            self._close_hook = None
