"""Frozen configuration contracts with fail-closed boundary validation."""

from __future__ import annotations

import math
from dataclasses import dataclass

from blazeface.errors import ConfigurationError
from blazeface.types import (
    DECODE_FLAG_BOX_VOTE,
    DECODE_FLAG_NMS_FREE,
    CompileTarget,
    HeadProfile,
    PrecisionMode,
)

__all__: tuple[str, ...] = (
    "ARCHITECTURE_FIELDS",
    "DecodeConfig",
    "DetectorConfig",
    "QualityCalibration",
)

ARCHITECTURE_FIELDS = (
    "stem_channels", "c3_channels", "c4_channels", "c5_channels", "neck_channels",
    "head_cls_channels", "head_reg_channels", "stage4_depth", "stage5_depth", "head_cls_depth",
    "stage3_depth", "head_reg_depth", "perception_channels",
)


def _require_strict_int(name: str, value: object, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{name} must be a strict int, got {type(value).__name__}")
    if value < minimum:
        raise ConfigurationError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_finite_float(name: str, value: object, *, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be a finite float, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval) or fval < low or fval > high:
        raise ConfigurationError(f"{name} must lie in [{low}, {high}], got {value}")
    return fval


@dataclass(frozen=True, slots=True)
class QualityCalibration:
    """Immutable, C-compatible score transform and neighborhood controls.

    Attributes:
        coefficients: Bias, logit, log size, capped size, uncertainty and agreement.
        vote_iou_threshold: Inclusive overlap threshold for the raw cluster.
        flags: Bits 0, 1 and 2 enable scoring, box and keypoint voting respectively.
    """

    coefficients: tuple[float, ...] = (0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    vote_iou_threshold: float = 0.60
    flags: int = 7

    def __post_init__(self) -> None:
        if not isinstance(self.coefficients, (tuple, list)) or len(self.coefficients) != 6:
            raise ConfigurationError("Expected six quality coefficients")
        values = tuple(_require_finite_float("coefficient", v, low=-3.4e38, high=3.4e38)
                       for v in self.coefficients)
        if _require_strict_int("flags", self.flags, minimum=0) > 7:
            raise ConfigurationError("Unknown quality flag bits")
        if self.flags & 1 and (values[1] < 1.4013e-45 or values[3] < 0 or values[4] > 0
                               or values[5] < 0):
            raise ConfigurationError("Invalid monotonic quality coefficients")
        threshold = _require_finite_float(
            "vote_iou_threshold", self.vote_iou_threshold, low=1e-6, high=1.0
        )
        object.__setattr__(self, "coefficients", values)
        object.__setattr__(self, "vote_iou_threshold", threshold)

    @classmethod
    def from_metadata(cls, raw: object) -> QualityCalibration:
        """Validate complete checkpoint or graph metadata.

        Args:
            raw: Decoded calibration object.

        Returns:
            Frozen calibration with validated fields.

        Raises:
            ConfigurationError: If any field is missing or unknown.
        """
        if not isinstance(raw, dict) or set(raw) != {"coefficients", "vote_iou_threshold", "flags"}:
            raise ConfigurationError("Incomplete or unknown quality metadata")
        return cls(**raw)


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    """Immutable post-processing configuration for decoding, greedy NMS, or NMS-Free Top-K.

    Attributes:
        score_threshold: Minimum quality-aware face probability in `(0.0, 1.0)`.
        nms_iou_threshold: Greedy IoU suppression threshold in `(0.0, 1.0]`.
        top_k_pre_nms: Maximum highest-scoring candidates considered before suppression.
        max_detections: Maximum detections returned per image (`>= 1024` for WIDER eval).
        clip_to_source: Whether to clamp decoded boxes to `[0, src_w] x [0, src_h]`.
        box_vote: Enable raw-probability box voting without score calibration.
        quality_calibration: Optional calibrated scoring and voting contract.
        nms_free: Enable `O(N + C log K)` One-to-One NMS-free decoding (`BF_DECODE_FLAG_NMS_FREE`).
    """

    score_threshold: float = 0.25
    nms_iou_threshold: float = 0.45
    top_k_pre_nms: int = 4096
    max_detections: int = 2048
    clip_to_source: bool = True
    nms_free: bool = False
    box_vote: bool = False
    quality_calibration: QualityCalibration | None = None

    def __post_init__(self) -> None:
        """Validate decode thresholds, flags, and capacity bounds.

        Raises:
            ConfigurationError: If any threshold or capacity violates invariants.
        """
        score = _require_finite_float("score_threshold", self.score_threshold, low=1e-6, high=0.999999)
        iou = _require_finite_float("nms_iou_threshold", self.nms_iou_threshold, low=0.01, high=1.0)
        object.__setattr__(self, "score_threshold", score)
        object.__setattr__(self, "nms_iou_threshold", iou)
        _require_strict_int("top_k_pre_nms", self.top_k_pre_nms, minimum=1)
        _require_strict_int("max_detections", self.max_detections, minimum=1)
        if not isinstance(self.clip_to_source, bool):
            raise ConfigurationError("clip_to_source must be a bool")
        if not isinstance(self.box_vote, bool):
            raise ConfigurationError("box_vote must be a bool")
        if self.quality_calibration is not None and not isinstance(
            self.quality_calibration, QualityCalibration
        ):
            raise ConfigurationError("quality_calibration must be a QualityCalibration")
        if not isinstance(self.nms_free, bool):
            raise ConfigurationError("nms_free must be a bool")

    @property
    def abi_flags(self) -> int:
        """Return C11 `bf_decode_config_t::flags` bitfield representation.

        Returns:
            NMS-free takes precedence over voting.
        """
        if self.nms_free:
            return DECODE_FLAG_NMS_FREE
        return DECODE_FLAG_BOX_VOTE if self.box_vote else 0


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    """Immutable architecture, profile, preprocessing, and compilation contract.

    Attributes:
        input_height: 32-aligned network input height in pixels (default `640`).
        input_width: 32-aligned network input width in pixels (default `640`).
        stem_channels: Output channels of the `/4` reparameterized stem (`16`).
        c3_channels: Feature channels of the high-compute `/8` stage (`32`).
        c4_channels: Feature channels of the `/16` stage (`48`).
        c5_channels: Feature channels of the `/32` stage (`64`).
        neck_channels: Unified channel width of the projected Bi-PAFPN (`32`).
        pad_value: Constant RGB fill value `[0..255]` used during letterbox padding (`114`).
        profile: Output channel profile (`HeadProfile.OMNI` 32ch or `HeadProfile.CORE` 16ch).
        target: Execution target for `compile_detector`.
        precision: Numerical weight precision for compiled artifacts.
        decode: Default `DecodeConfig` bound to sessions created from this config.
        head_cls_channels: Classifier width, or zero for a shared head.
        head_reg_channels: Regression width, or zero for a shared head.
        stage4_depth: Number of stride-16 blocks including the downsampling block.
        stage5_depth: Number of stride-32 blocks including the downsampling block.
        head_cls_depth: Classifier stem block count, one for legacy and shared heads.
        stage3_depth: Number of stride-8 blocks including the downsampling block.
        head_reg_depth: Regressor stem block count, one for legacy and shared heads.
        perception_channels: Omni fields predicted by a separate tower, zero or twelve.
    """

    input_height: int = 640
    input_width: int = 640
    stem_channels: int = 16
    c3_channels: int = 32
    c4_channels: int = 48
    c5_channels: int = 64
    neck_channels: int = 32
    pad_value: int = 114
    profile: HeadProfile = HeadProfile.OMNI
    target: CompileTarget = CompileTarget.ONNX_CPU
    precision: PrecisionMode = PrecisionMode.FP16
    decode: DecodeConfig = DecodeConfig()
    head_cls_channels: int = 0
    head_reg_channels: int = 0
    stage4_depth: int = 2
    stage5_depth: int = 2
    head_cls_depth: int = 1
    stage3_depth: int = 4
    head_reg_depth: int = 1
    perception_channels: int = 0

    @classmethod
    def nano(cls, **overrides: object) -> DetectorConfig:
        """Build the legacy shared-head configuration.

        Args:
            **overrides: Replacement detector fields.

        Returns:
            Validated Nano configuration.
        """
        return cls(**overrides)

    @classmethod
    def apex(cls, **overrides: object) -> DetectorConfig:
        """Build the expanded detector with two-block prediction towers.

        Args:
            **overrides: Replacement detector fields.

        Returns:
            Validated Apex configuration.
        """
        architecture = dict(stem_channels=24, stage3_depth=5, neck_channels=48, head_cls_channels=32,
                            head_reg_depth=2)
        return cls.apex_seed(**{**architecture, **overrides})

    @classmethod
    def apex_perception(cls, **overrides: object) -> DetectorConfig:
        """Build an Apex detector with per-scale projections and shared spatial filters.

        Args:
            **overrides: Replacement detector fields.

        Returns:
            Validated Apex perception configuration.
        """
        return cls.apex(**{"perception_channels": 12, **overrides})

    @classmethod
    def apex_seed(cls, **overrides: object) -> DetectorConfig:
        """Build the earlier decoupled detector for loading training seeds.

        Args:
            **overrides: Replacement detector fields.

        Returns:
            Validated seed configuration with the original parameter layout.
        """
        architecture = dict(c3_channels=40, c4_channels=64, c5_channels=80, neck_channels=40,
                            head_cls_channels=24, head_reg_channels=32, stage4_depth=3,
                            stage5_depth=3, head_cls_depth=2)
        return cls(**{**architecture, **overrides})

    def __post_init__(self) -> None:
        """Validate 32-pixel spatial alignment, profile, and positive channel widths.

        Raises:
            ConfigurationError: If spatial dimensions, profile, or channel widths are invalid.
        """
        h = _require_strict_int("input_height", self.input_height, minimum=64)
        w = _require_strict_int("input_width", self.input_width, minimum=64)
        if h % 32 != 0 or w % 32 != 0:
            raise ConfigurationError(
                f"input_height ({h}) and input_width ({w}) must be divisible by 32"
            )
        for field_name in (
            "stem_channels",
            "c3_channels",
            "c4_channels",
            "c5_channels",
            "neck_channels",
        ):
            ch = _require_strict_int(field_name, getattr(self, field_name), minimum=8)
            if ch % 8 != 0:
                raise ConfigurationError(f"{field_name} ({ch}) must be a multiple of 8")
        for name in ("head_cls_channels", "head_reg_channels"):
            if _require_strict_int(name, getattr(self, name), minimum=0) % 8:
                raise ConfigurationError(f"{name} must be a multiple of 8")
        if bool(self.head_cls_channels) != bool(self.head_reg_channels):
            raise ConfigurationError("Both head widths must be zero or both positive")
        if _require_strict_int("stage3_depth", self.stage3_depth) not in (4, 5):
            raise ConfigurationError("stage3_depth must be 4 or 5")
        for name in ("stage4_depth", "stage5_depth"):
            if _require_strict_int(name, getattr(self, name)) not in (2, 3):
                raise ConfigurationError(f"{name} must be 2 or 3")
        for name in ("head_cls_depth", "head_reg_depth"):
            depth = _require_strict_int(name, getattr(self, name))
            if depth not in (1, 2):
                raise ConfigurationError(f"{name} must be 1 or 2")
            if not self.head_cls_channels and depth != 1:
                raise ConfigurationError(f"Shared heads require {name}=1")
        pad = _require_strict_int("pad_value", self.pad_value, minimum=0)
        if pad > 255:
            raise ConfigurationError(f"pad_value must lie in [0, 255], got {pad}")
        if not isinstance(self.profile, HeadProfile):
            raise ConfigurationError(f"profile must be HeadProfile, got {self.profile!r}")
        if _require_strict_int("perception_channels", self.perception_channels, minimum=0) not in (0, 12):
            raise ConfigurationError("perception_channels must be 0 or 12")
        if self.perception_channels and (self.profile != HeadProfile.OMNI or not self.head_cls_channels):
            raise ConfigurationError("Dedicated perception requires decoupled Omni heads")
        if not isinstance(self.target, CompileTarget):
            raise ConfigurationError(f"target must be CompileTarget, got {self.target!r}")
        if not isinstance(self.precision, PrecisionMode):
            raise ConfigurationError(f"precision must be PrecisionMode, got {self.precision!r}")
        if not isinstance(self.decode, DecodeConfig):
            raise ConfigurationError("decode must be a DecodeConfig instance")
