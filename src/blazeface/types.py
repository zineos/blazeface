"""Layer-zero value objects, head profiles, perception records, and memory ledger contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from blazeface.errors import ConfigurationError

__all__: tuple[str, ...] = (
    "ABI_SCHEMA_VERSION",
    "DECODE_FLAG_BOX_VOTE",
    "DECODE_FLAG_NMS_FREE",
    "FIELDS_PER_CELL",
    "NUM_LANDMARKS",
    "OMNI_FIELDS_PER_CELL",
    "OMNI_PACKED_CHANNELS",
    "PACKED_CHANNELS",
    "VALID_BLUR",
    "VALID_COORDS_MASK",
    "VALID_LANDMARK_SCORE",
    "VALID_ROTATION",
    "VALID_SCALES_MASK",
    "VALID_VISIBILITY_MASK",
    "CompileTarget",
    "DecodeStats",
    "Detection",
    "HeadProfile",
    "LetterboxTransform",
    "MemoryLedger",
    "PackedHeadSpec",
    "Perception",
    "PrecisionMode",
    "RotationConvention",
    "parse_strict_bool_flag",
)

ABI_SCHEMA_VERSION: int = 2
PACKED_CHANNELS: int = 96
FIELDS_PER_CELL: int = 16
OMNI_PACKED_CHANNELS: int = 192
OMNI_FIELDS_PER_CELL: int = 32
NUM_LANDMARKS: int = 5

DECODE_FLAG_NMS_FREE: int = 1
DECODE_FLAG_BOX_VOTE: int = 2
VALID_COORDS_MASK: int = 0x0000001F
VALID_SCALES_MASK: int = 0x000003E0
VALID_VISIBILITY_MASK: int = 0x00007C00
VALID_ROTATION: int = 1 << 15
VALID_BLUR: int = 1 << 16
VALID_LANDMARK_SCORE: int = 1 << 17


def parse_strict_bool_flag(value: object) -> bool:
    """Parse boolean capability flags strictly so `'false'` and `'0'` are never truthy.

    Args:
        value: Raw capability flag (`bool`, `int`, `str`, or `None`).

    Returns:
        `True` strictly for `True`, integer `1`, or case-insensitive `"1"` / `"true"`.
    """
    if isinstance(value, bool):
        return value
    if type(value) is int:
        return value == 1
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true")
    return False


class HeadProfile(str, Enum):
    """Supported per-cell channel profiles for packed single-tensor outputs.

    Attributes:
        CORE: Legacy 16-field detection + 5-point landmark profile (`96` packed channels).
        OMNI: Full 32-field omni-perception profile (`192` packed channels).
    """

    CORE = "core"
    OMNI = "omni"

    @property
    def fields_per_cell(self) -> int:
        """Return logical prediction fields per multiscale anchor cell.

        Returns:
            `16` for `CORE`, `32` for `OMNI`.
        """
        return OMNI_FIELDS_PER_CELL if self == HeadProfile.OMNI else FIELDS_PER_CELL

    @property
    def packed_channels(self) -> int:
        """Return packed stride-16 single-tensor channel count (`6 * fields_per_cell`).

        Returns:
            `96` for `CORE`, `192` for `OMNI`.
        """
        return OMNI_PACKED_CHANNELS if self == HeadProfile.OMNI else PACKED_CHANNELS


class RotationConvention(str, Enum):
    """Frozen 3D head orientation coordinate and parameterization convention.

    Attributes:
        APPARENT_RAY_ALIGNED: Right-handed `x-right, y-down, z-forward` apparent rotation
            `R_app = Q(d)^T R_cam` with intrinsic composition `R = R_z(roll) R_y(yaw) R_x(pitch)`.
    """

    APPARENT_RAY_ALIGNED = "apparent_ray_aligned"


class CompileTarget(str, Enum):
    """Supported execution backend targets for compiled detector artifacts.

    Attributes:
        ONNX_CPU: Portable ONNX Runtime CPU execution provider.
        PYTORCH: Eager PyTorch execution for verification.
        MEGART_ANE: Apple Silicon 16-Core Neural Engine MIL artifact via MegaRT.
        MEGART_CUDA_SM89: NVIDIA Ada (`sm_89`) persistent megakernel via MegaRT.
        MEGART_CUDA_SM120: NVIDIA Blackwell (`sm_120`) persistent megakernel via MegaRT.
    """

    ONNX_CPU = "onnx_cpu"
    PYTORCH = "pytorch"
    MEGART_ANE = "megart_ane"
    MEGART_CUDA_SM89 = "megart_cuda_sm89"
    MEGART_CUDA_SM120 = "megart_cuda_sm120"


class PrecisionMode(str, Enum):
    """Supported numerical precision modes for serialized detector weights.

    Attributes:
        FP32: Single-precision IEEE-754 floating point.
        FP16: Half-precision IEEE-754 floating point.
        W8A16: Symmetric 8-bit integer weights with FP16 activations on ANE.
    """

    FP32 = "fp32"
    FP16 = "fp16"
    W8A16 = "w8a16"


@dataclass(frozen=True, slots=True)
class LetterboxTransform:
    """Affine letterbox transform mapping network coordinates to source pixels.

    Attributes:
        src_width: Original source image width in pixels.
        src_height: Original source image height in pixels.
        dst_width: Padded network input width in pixels (multiple of 32).
        dst_height: Padded network input height in pixels (multiple of 32).
        scale: Isotropic resize factor applied before symmetric border padding.
        pad_left: Left border padding in destination pixels.
        pad_top: Top border padding in destination pixels.
    """

    src_width: int
    src_height: int
    dst_width: int
    dst_height: int
    scale: float
    pad_left: float
    pad_top: float


@dataclass(frozen=True, slots=True)
class PackedHeadSpec:
    """Single-tensor multiscale spatial packing descriptor (`[1, 6F, H/16, W/16]`).

    Attributes:
        grid_height: Packed stride-16 feature map height (`dst_height // 16`).
        grid_width: Packed stride-16 feature map width (`dst_width // 16`).
        schema_version: Binary ABI schema version (`2`).
        total_channels: Total packed channels (`96` for Core, `192` for Omni).
        p3_channel_offset: Channel start for 2x2 folded P3 predictions (`0`).
        p4_channel_offset: Channel start for direct P4 predictions (`4 * fields_per_cell`).
        p5_channel_offset: Channel start for 2x upsampled P5 predictions (`5 * fields_per_cell`).
        fields_per_cell: Channels per logical anchor location (`16` or `32`).
    """

    grid_height: int
    grid_width: int
    schema_version: int = ABI_SCHEMA_VERSION
    total_channels: int = PACKED_CHANNELS
    p3_channel_offset: int = 0
    p4_channel_offset: int = 64
    p5_channel_offset: int = 80
    fields_per_cell: int = FIELDS_PER_CELL

    def __post_init__(self) -> None:
        """Validate schema version, profile whitelist, and multiscale channel offsets.

        Raises:
            ConfigurationError: If any field or offset violates the multi-profile ABI contract.
        """
        if self.schema_version != ABI_SCHEMA_VERSION:
            raise ConfigurationError(
                f"Unsupported schema_version {self.schema_version} != {ABI_SCHEMA_VERSION}"
            )
        if self.fields_per_cell not in (FIELDS_PER_CELL, OMNI_FIELDS_PER_CELL):
            raise ConfigurationError(
                f"Unsupported fields_per_cell {self.fields_per_cell}; expected 16 or 32"
            )
        f = self.fields_per_cell
        if (
            self.total_channels != 6 * f
            or self.p3_channel_offset != 0
            or self.p4_channel_offset != 4 * f
            or self.p5_channel_offset != 5 * f
        ):
            raise ConfigurationError(
                f"Invalid packed offsets ({self.total_channels}, {self.p3_channel_offset}, "
                f"{self.p4_channel_offset}, {self.p5_channel_offset}) for F={f}"
            )
        if (
            self.grid_height <= 0
            or self.grid_width <= 0
            or self.grid_height % 2 != 0
            or self.grid_width % 2 != 0
        ):
            raise ConfigurationError(
                f"Packed grid ({self.grid_height}, {self.grid_width}) must be positive and even"
            )

    @classmethod
    def from_input_hw(
        cls,
        input_height: int,
        input_width: int,
        *,
        profile: HeadProfile = HeadProfile.CORE,
    ) -> PackedHeadSpec:
        """Construct a packing specification from 32-aligned network input dimensions.

        Args:
            input_height: Network input height divisible by 32.
            input_width: Network input width divisible by 32.
            profile: Per-cell field profile (`HeadProfile.CORE` or `HeadProfile.OMNI`).

        Returns:
            Validated `PackedHeadSpec` instance.

        Raises:
            ConfigurationError: If dimensions are not positive multiples of 32.
        """
        if type(input_height) is not int or type(input_width) is not int:
            raise ConfigurationError("input_height and input_width must be integers")
        if input_height <= 0 or input_width <= 0 or input_height % 32 != 0 or input_width % 32 != 0:
            raise ConfigurationError(
                f"Input dimensions ({input_height}, {input_width}) must be positive multiples of 32"
            )
        if not isinstance(profile, HeadProfile):
            raise ConfigurationError(f"Expected HeadProfile, got {profile!r}")
        f = profile.fields_per_cell
        return cls(
            grid_height=input_height // 16,
            grid_width=input_width // 16,
            schema_version=ABI_SCHEMA_VERSION,
            total_channels=6 * f,
            p3_channel_offset=0,
            p4_channel_offset=4 * f,
            p5_channel_offset=5 * f,
            fields_per_cell=f,
        )

    @property
    def profile(self) -> HeadProfile:
        """Return the semantic `HeadProfile` corresponding to `fields_per_cell`.

        Returns:
            `HeadProfile.OMNI` if `fields_per_cell == 32`, else `HeadProfile.CORE`.
        """
        return HeadProfile.OMNI if self.fields_per_cell == OMNI_FIELDS_PER_CELL else HeadProfile.CORE

    @property
    def num_candidates(self) -> int:
        """Return total multiscale anchor-free grid locations across P3, P4, and P5.

        Returns:
            Sum of `(2*gh)*(2*gw) + gh*gw + (gh//2)*(gw//2)` grid cells.
        """
        p3 = (self.grid_height * 2) * (self.grid_width * 2)
        p4 = self.grid_height * self.grid_width
        p5 = (self.grid_height // 2) * (self.grid_width // 2)
        return p3 + p4 + p5


@dataclass(frozen=True, slots=True)
class Detection:
    """Decoded 64-byte face bounding box, quality score, and five facial landmarks.

    Attributes:
        x1: Left bounding-box coordinate in source image pixels.
        y1: Top bounding-box coordinate in source image pixels.
        x2: Right bounding-box coordinate in source image pixels.
        y2: Bottom bounding-box coordinate in source image pixels.
        score: Quality-aware face confidence in `[0.0, 1.0]`.
        landmark_score: Legacy Core landmark reliability score (`0.0` in Omni profile).
        landmarks: Tuple of five `(x, y)` facial keypoint coordinates in source pixels.
    """

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    landmark_score: float
    landmarks: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class Perception:
    """Decoded 128-byte omni-perception record mirroring C11 `bf_perception_t`.

    Attributes:
        detection: Core 64-byte bounding box, score, and five `(x, y)` landmarks.
        scale_px: Five 2D Laplace uncertainty scales `b_px` in source-image pixels.
        visibility: Five per-landmark unoccluded visibility probabilities in `[0.0, 1.0]`.
        rotation_xyzw: Canonical (`w >= 0`) unit quaternion `(x, y, z, w)` of `R_app`.
        blur_probability: Face-level blur degradation probability in `[0.0, 1.0]`.
        valid_mask: Bitmask indicating valid coordinates, scales, visibility, pose, and blur.
    """

    detection: Detection
    scale_px: tuple[float, float, float, float, float]
    visibility: tuple[float, float, float, float, float]
    rotation_xyzw: tuple[float, float, float, float]
    blur_probability: float
    valid_mask: int

    def landmark_coverage_probability(self, tolerance_px: float = 2.0) -> tuple[float, ...]:
        """Compute calibrated 2D Laplace box coverage `P(||e_k||_inf <= tau) = (1 - exp(-tau/b))^2`.

        Args:
            tolerance_px: Positive pixel error radius `tau` in source-image pixels.

        Returns:
            Five calibrated coverage probabilities in `[0.0, 1.0]`.
        """
        tau = max(0.0, float(tolerance_px))
        probs: list[float] = []
        for idx, b_px in enumerate(self.scale_px):
            if (self.valid_mask & (1 << (5 + idx))) == 0 or b_px <= 1e-8:
                probs.append(0.0)
            else:
                one_d = 1.0 - math.exp(-min(60.0, tau / float(b_px)))
                probs.append(one_d * one_d)
        return tuple(probs)

    def euler_pyr_degrees(self) -> tuple[float, float, float]:
        """Convert `rotation_xyzw` under `R = R_z(roll) R_y(yaw) R_x(pitch)` to degrees.

        Returns:
            Tuple `(pitch_deg, yaw_deg, roll_deg)` in degrees.
        """
        qx, qy, qz, qw = self.rotation_xyzw
        r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
        r10 = 2.0 * (qx * qy + qw * qz)
        r20 = 2.0 * (qx * qz - qw * qy)
        r21 = 2.0 * (qy * qz + qw * qx)
        r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
        sy = math.hypot(r00, r10)
        if sy > 1e-6:
            pitch = math.atan2(r21, r22)
            yaw = math.atan2(-r20, sy)
            roll = math.atan2(r10, r00)
        else:
            r01 = 2.0 * (qx * qy - qw * qz)
            r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
            pitch = math.atan2(r01, r11) if r20 < 0.0 else math.atan2(-r01, r11)
            yaw = math.atan2(-r20, sy)
            roll = 0.0
        rad2deg = 180.0 / math.pi
        return (pitch * rad2deg, yaw * rad2deg, roll * rad2deg)


@dataclass(frozen=True, slots=True)
class DecodeStats:
    """Per-frame post-processing telemetry and overflow counters.

    Attributes:
        candidate_count: Surviving candidates stored in workspace before NMS.
        kept_count: Final detections emitted after NMS / Top-K and output capacity bound.
        workspace_overflow: Candidates exceeding workspace capacity (replaced via min-heap).
        output_overflow: Surviving boxes exceeding `max_detections`.
    """

    candidate_count: int
    kept_count: int
    workspace_overflow: int
    output_overflow: int


@dataclass(frozen=True, slots=True)
class MemoryLedger:
    """Four-column memory accounting snapshot in bytes.

    Attributes:
        live_storage_bytes: Unique live model/tensor storage bytes.
        allocated_bytes: Active framework allocator bytes (`0` when Torch-free).
        reserved_bytes: Framework caching-allocator reserved bytes (`0` when Torch-free).
        native_workspace_bytes: Pre-allocated C/C++ or ANE IOSurface workspace bytes.
    """

    live_storage_bytes: int
    allocated_bytes: int
    reserved_bytes: int
    native_workspace_bytes: int
