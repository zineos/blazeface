"""Ctypes bindings to `include/blazeface/abi/schema.h` and exact NumPy reference codecs."""

from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

import numpy as np
from blazeface.config import DecodeConfig
from blazeface.errors import AbiError, ConfigurationError
from blazeface.types import (
    ABI_SCHEMA_VERSION,
    FIELDS_PER_CELL,
    OMNI_FIELDS_PER_CELL,
    OMNI_PACKED_CHANNELS,
    PACKED_CHANNELS,
    VALID_BLUR,
    VALID_COORDS_MASK,
    VALID_LANDMARK_SCORE,
    VALID_ROTATION,
    DecodeStats,
    Detection,
    LetterboxTransform,
    PackedHeadSpec,
    Perception,
)

__all__: tuple[str, ...] = (
    "BfDecodeConfigStruct",
    "BfDecodeStatsStruct",
    "BfDetectionStruct",
    "BfLetterboxTransformStruct",
    "BfMemoryLedgerStruct",
    "BfPackedHeadSpecStruct",
    "BfPerceptionStruct",
    "BfQualityCalibrationStruct",
    "BfWorkspaceViewStruct",
    "NativeDecodeLibrary",
    "apply_letterbox_rgb",
    "calibration_samples",
    "compute_letterbox_transform",
    "decode_and_nms_numpy_reference",
    "decode_perceptions_numpy_reference",
    "decode_rot6d_to_quaternion",
    "load_native_decode_library",
    "pack_multiscale_heads_numpy",
    "unpack_multiscale_heads_numpy",
)


class BfLetterboxTransformStruct(ctypes.Structure):
    """C11 `bf_letterbox_transform_t` 32-byte layout.

    Attributes:
        src_width: Source image width in pixels.
        src_height: Source image height in pixels.
        dst_width: Destination padded width in pixels.
        dst_height: Destination padded height in pixels.
        scale: Isotropic resize factor.
        pad_left: Left border padding in pixels.
        pad_top: Top border padding in pixels.
        reserved: Zero-initialized padding word.
    """

    _fields_ = [
        ("src_width", ctypes.c_uint32),
        ("src_height", ctypes.c_uint32),
        ("dst_width", ctypes.c_uint32),
        ("dst_height", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("pad_left", ctypes.c_float),
        ("pad_top", ctypes.c_float),
        ("reserved", ctypes.c_uint32),
    ]


class BfPackedHeadSpecStruct(ctypes.Structure):
    """C11 `bf_packed_head_spec_t` 32-byte layout.

    Attributes:
        schema_version: Binary ABI schema version (`2`).
        grid_height: Packed stride-16 grid height.
        grid_width: Packed stride-16 grid width.
        total_channels: Packed tensor channel count (`96` or `192`).
        p3_channel_offset: Start channel of `2x2` folded P3 head (`0`).
        p4_channel_offset: Start channel of P4 head (`64` or `128`).
        p5_channel_offset: Start channel of `2x` upsampled P5 head (`80` or `160`).
        fields_per_cell: Channels per logical grid location (`16` or `32`).
    """

    _fields_ = [
        ("schema_version", ctypes.c_uint32),
        ("grid_height", ctypes.c_uint32),
        ("grid_width", ctypes.c_uint32),
        ("total_channels", ctypes.c_uint32),
        ("p3_channel_offset", ctypes.c_uint32),
        ("p4_channel_offset", ctypes.c_uint32),
        ("p5_channel_offset", ctypes.c_uint32),
        ("fields_per_cell", ctypes.c_uint32),
    ]


class _BfDecodeFlagsUnion(ctypes.Union):
    _fields_ = [
        ("reserved", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class BfDecodeConfigStruct(ctypes.Structure):
    """C11 `bf_decode_config_t` 24-byte layout with anonymous `reserved`/`flags` union.

    Attributes:
        score_threshold: Minimum face quality confidence.
        nms_iou_threshold: Greedy IoU suppression threshold.
        top_k_pre_nms: Pre-NMS candidate cap.
        max_detections: Post-NMS output capacity.
        clip_to_source: Non-zero to clamp boxes to source bounds.
        flags: Bitmask flags (`BF_DECODE_FLAG_NMS_FREE`) aliased with `reserved` at offset 20.
    """

    _anonymous_ = ("_flags_union",)
    _fields_ = [
        ("score_threshold", ctypes.c_float),
        ("nms_iou_threshold", ctypes.c_float),
        ("top_k_pre_nms", ctypes.c_uint32),
        ("max_detections", ctypes.c_uint32),
        ("clip_to_source", ctypes.c_uint32),
        ("_flags_union", _BfDecodeFlagsUnion),
    ]


class BfQualityCalibrationStruct(ctypes.Structure):
    """C11 32-byte quality calibration and voting descriptor.

    Attributes:
        coefficients: Six constrained ranking coefficients.
        vote_iou_threshold: Minimum IoU for a cluster member.
        flags: Calibration, box vote and RLE keypoint vote bits.
    """

    _fields_ = [
        ("coefficients", ctypes.c_float * 6),
        ("vote_iou_threshold", ctypes.c_float),
        ("flags", ctypes.c_uint32),
    ]


class BfDetectionStruct(ctypes.Structure):
    """C11 `bf_detection_t` 64-byte cache-line-aligned layout.

    Attributes:
        x1: Left box coordinate in source pixels.
        y1: Top box coordinate in source pixels.
        x2: Right box coordinate in source pixels.
        y2: Bottom box coordinate in source pixels.
        score: Quality-aware face confidence.
        landmark_score: Legacy Core landmark reliability confidence.
        landmarks: Flat 10-float array of five `(x, y)` keypoints.
    """

    _fields_ = [
        ("x1", ctypes.c_float),
        ("y1", ctypes.c_float),
        ("x2", ctypes.c_float),
        ("y2", ctypes.c_float),
        ("score", ctypes.c_float),
        ("landmark_score", ctypes.c_float),
        ("landmarks", ctypes.c_float * 10),
    ]


class BfPerceptionStruct(ctypes.Structure):
    """C11 `bf_perception_t` 128-byte extended omni-perception record.

    Attributes:
        core: Embedded 64-byte `BfDetectionStruct` at offset 0.
        scale_px: Five 2D Laplace uncertainty scales in source pixels at offset 64.
        visibility: Five per-landmark visibility probabilities at offset 84.
        rotation_xyzw: Canonical unit quaternion `(x, y, z, w)` at offset 104.
        blur_probability: Face-level blur probability at offset 120.
        valid_mask: Bitmask of valid perception attributes at offset 124.
    """

    _fields_ = [
        ("core", BfDetectionStruct),
        ("scale_px", ctypes.c_float * 5),
        ("visibility", ctypes.c_float * 5),
        ("rotation_xyzw", ctypes.c_float * 4),
        ("blur_probability", ctypes.c_float),
        ("valid_mask", ctypes.c_uint32),
    ]


class BfDecodeStatsStruct(ctypes.Structure):
    """C11 `bf_decode_stats_t` 16-byte layout.

    Attributes:
        candidate_count: Candidates stored in workspace.
        kept_count: Detections kept after NMS or Top-K.
        workspace_overflow: Candidates exceeding workspace capacity.
        output_overflow: Detections exceeding output capacity.
    """

    _fields_ = [
        ("candidate_count", ctypes.c_uint32),
        ("kept_count", ctypes.c_uint32),
        ("workspace_overflow", ctypes.c_uint32),
        ("output_overflow", ctypes.c_uint32),
    ]


class BfMemoryLedgerStruct(ctypes.Structure):
    """C11 `bf_memory_ledger_t` 32-byte layout.

    Attributes:
        live_storage_bytes: Unique model storage bytes.
        allocated_bytes: Active framework allocated bytes.
        reserved_bytes: Framework reserved allocator bytes.
        native_workspace_bytes: Native C/C++ or IOSurface workspace bytes.
    """

    _fields_ = [
        ("live_storage_bytes", ctypes.c_uint64),
        ("allocated_bytes", ctypes.c_uint64),
        ("reserved_bytes", ctypes.c_uint64),
        ("native_workspace_bytes", ctypes.c_uint64),
    ]


class BfWorkspaceViewStruct(ctypes.Structure):
    """C11 `bf_workspace_view_t` pre-allocated pointer view.

    Attributes:
        boxes_x1: Pointer to SoA left coordinates.
        boxes_y1: Pointer to SoA top coordinates.
        boxes_x2: Pointer to SoA right coordinates.
        boxes_y2: Pointer to SoA bottom coordinates.
        scores: Pointer to SoA confidence scores.
        landmark_scores: Pointer to SoA landmark reliability scores.
        landmarks: Pointer to SoA keypoint buffer.
        order: Pointer to sorting index permutation buffer.
        candidate_ids: Pointer to deterministic candidate ordinal buffer.
        suppressed: Pointer to suppression byte flags.
        capacity: Candidate slot capacity.
        reserved: Zero-initialized padding word.
    """

    _fields_ = [
        ("boxes_x1", ctypes.c_void_p),
        ("boxes_y1", ctypes.c_void_p),
        ("boxes_x2", ctypes.c_void_p),
        ("boxes_y2", ctypes.c_void_p),
        ("scores", ctypes.c_void_p),
        ("landmark_scores", ctypes.c_void_p),
        ("landmarks", ctypes.c_void_p),
        ("order", ctypes.c_void_p),
        ("candidate_ids", ctypes.c_void_p),
        ("suppressed", ctypes.c_void_p),
        ("capacity", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


def _verify_ctypes_abi() -> None:
    expected = (
        (BfLetterboxTransformStruct, 32),
        (BfPackedHeadSpecStruct, 32),
        (BfDecodeConfigStruct, 24),
        (BfQualityCalibrationStruct, 32),
        (BfDetectionStruct, 64),
        (BfPerceptionStruct, 128),
        (BfDecodeStatsStruct, 16),
        (BfMemoryLedgerStruct, 32),
    )
    for struct_cls, size_bytes in expected:
        actual = ctypes.sizeof(struct_cls)
        if actual != size_bytes:
            raise AbiError(f"{struct_cls.__name__} size {actual} != expected {size_bytes}")


_verify_ctypes_abi()


def compute_letterbox_transform(
    src_height: int,
    src_width: int,
    dst_height: int,
    dst_width: int,
) -> LetterboxTransform:
    """Compute isotropic resize scale and symmetric integer padding into a 32-aligned frame.

    Args:
        src_height: Source image height in pixels (`> 0`).
        src_width: Source image width in pixels (`> 0`).
        dst_height: Target network height divisible by 32.
        dst_width: Target network width divisible by 32.

    Returns:
        Exact `LetterboxTransform` used for forward padding and inverse box projection.

    Raises:
        ConfigurationError: If source or destination dimensions are invalid.
    """
    if src_height <= 0 or src_width <= 0:
        raise ConfigurationError(f"Invalid source image shape ({src_height}, {src_width})")
    if dst_height <= 0 or dst_width <= 0 or dst_height % 32 != 0 or dst_width % 32 != 0:
        raise ConfigurationError(
            f"Destination shape ({dst_height}, {dst_width}) must be positive multiples of 32"
        )
    scale = min(float(dst_height) / float(src_height), float(dst_width) / float(src_width))
    resized_w = max(1, min(dst_width, int(round(src_width * scale))))
    resized_h = max(1, min(dst_height, int(round(src_height * scale))))
    pad_left = float((dst_width - resized_w) // 2)
    pad_top = float((dst_height - resized_h) // 2)
    return LetterboxTransform(
        src_width=src_width,
        src_height=src_height,
        dst_width=dst_width,
        dst_height=dst_height,
        scale=scale,
        pad_left=pad_left,
        pad_top=pad_top,
    )


def apply_letterbox_rgb(
    image_hwc_uint8: np.ndarray,
    dst_height: int,
    dst_width: int,
    *,
    pad_value: int = 114,
) -> tuple[np.ndarray, LetterboxTransform]:
    """Resize and symmetrically pad an RGB `uint8` image into normalized `[1, 3, H, W]` FP32.

    Args:
        image_hwc_uint8: Source RGB image of shape `[H, W, 3]` (`uint8`).
        dst_height: Network input height divisible by 32.
        dst_width: Network input width divisible by 32.
        pad_value: Constant border fill value in `[0, 255]`.

    Returns:
        Tuple `(nchw_fp32_in_0_1, LetterboxTransform)`.

    Raises:
        ConfigurationError: If `image_hwc_uint8` does not have shape `[H, W, 3]`.
    """
    if image_hwc_uint8.ndim != 3 or image_hwc_uint8.shape[2] != 3:
        raise ConfigurationError(f"Expected HWC RGB image, got shape {image_hwc_uint8.shape}")
    from PIL import Image

    src_h, src_w, _ = image_hwc_uint8.shape
    tf = compute_letterbox_transform(src_h, src_w, dst_height, dst_width)
    resized_w = max(1, min(dst_width, int(round(src_w * tf.scale))))
    resized_h = max(1, min(dst_height, int(round(src_h * tf.scale))))
    pil_img = Image.fromarray(np.asarray(image_hwc_uint8, dtype=np.uint8), mode="RGB")
    if (resized_h, resized_w) != (src_h, src_w):
        pil_img = pil_img.resize((resized_w, resized_h), resample=Image.Resampling.BILINEAR)
    canvas = np.full((dst_height, dst_width, 3), pad_value, dtype=np.uint8)
    top = int(tf.pad_top)
    left = int(tf.pad_left)
    canvas[top : top + resized_h, left : left + resized_w] = np.asarray(pil_img, dtype=np.uint8)
    nchw = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32) * (1.0 / 255.0)
    return nchw[np.newaxis, ...], tf


def pack_multiscale_heads_numpy(
    p3: np.ndarray,
    p4: np.ndarray,
    p5: np.ndarray,
) -> np.ndarray:
    """Pack `(P3, P4, P5)` NCHW predictions onto the `[B, 6F, H/16, W/16]` stride-16 grid.

    Args:
        p3: Stride-8 tensor of shape `[B, F, 2*gh, 2*gw]` (`F in {16, 32}`).
        p4: Stride-16 tensor of shape `[B, F, gh, gw]`.
        p5: Stride-32 tensor of shape `[B, F, gh//2, gw//2]`.

    Returns:
        Packed single-output tensor of shape `[B, 6F, gh, gw]`.

    Raises:
        ConfigurationError: If multiscale tensor shapes or field counts are inconsistent.
    """
    if p4.ndim != 4 or p4.shape[1] not in (FIELDS_PER_CELL, OMNI_FIELDS_PER_CELL):
        raise ConfigurationError(f"Invalid P4 shape {p4.shape}; expected F in (16, 32)")
    bsz, fields, gh, gw = p4.shape
    if gh % 2 != 0 or gw % 2 != 0:
        raise ConfigurationError(f"P4 spatial dims ({gh}, {gw}) must be even")
    if p3.shape != (bsz, fields, gh * 2, gw * 2):
        raise ConfigurationError(f"P3 shape {p3.shape} incompatible with P4 {p4.shape}")
    if p5.shape != (bsz, fields, gh // 2, gw // 2):
        raise ConfigurationError(f"P5 shape {p5.shape} incompatible with P4 {p4.shape}")

    p3_folded = p3.reshape(bsz, fields, gh, 2, gw, 2).transpose(0, 1, 3, 5, 2, 4)
    p3_folded = p3_folded.reshape(bsz, fields * 4, gh, gw)
    p5_up = np.repeat(np.repeat(p5, 2, axis=2), 2, axis=3)
    return np.ascontiguousarray(np.concatenate((p3_folded, p4, p5_up), axis=1))


def unpack_multiscale_heads_numpy(
    packed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Invert `[B, 6F, gh, gw]` (`96` or `192` ch) hybrid packing back into `(P3, P4, P5)`.

    Args:
        packed: Single-tensor output of shape `[B, 96, gh, gw]` or `[B, 192, gh, gw]`.

    Returns:
        Tuple `(p3, p4, p5)` matching the unpacked prediction heads bit-for-bit.

    Raises:
        ConfigurationError: If `packed` does not have 96 or 192 channels and even spatial size.
    """
    if packed.ndim != 4 or packed.shape[1] not in (PACKED_CHANNELS, OMNI_PACKED_CHANNELS):
        raise ConfigurationError(f"Expected [B, 96|192, gh, gw], got {packed.shape}")
    bsz, total_ch, gh, gw = packed.shape
    if gh % 2 != 0 or gw % 2 != 0:
        raise ConfigurationError(f"Packed grid ({gh}, {gw}) must have even dimensions")
    fields = total_ch // 6
    p3_end = 4 * fields
    p4_end = 5 * fields
    p3_raw = packed[:, :p3_end, :, :].reshape(bsz, fields, 2, 2, gh, gw)
    p3 = np.ascontiguousarray(
        p3_raw.transpose(0, 1, 4, 2, 5, 3).reshape(bsz, fields, gh * 2, gw * 2)
    )
    p4 = np.ascontiguousarray(packed[:, p3_end:p4_end, :, :])
    p5 = np.ascontiguousarray(packed[:, p4_end:total_ch, 0::2, 0::2])
    return p3, p4, p5


def _sigmoid_scalar(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 80.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -80.0))
    return z / (1.0 + z)


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else float(np.float32(v))


def _finite_f32_or_nan(v: float) -> float:
    if not math.isfinite(v) or abs(v) > 3.4028234663852886e38:
        return math.nan
    return float(np.float32(v))


def decode_rot6d_to_quaternion(
    rot6d: tuple[float, float, float, float, float, float] | np.ndarray,
) -> tuple[tuple[float, float, float, float], bool]:
    """Orthogonalize 6D columns in FP64 with deterministic fallback matching C++17 and JS.

    Args:
        rot6d: Six floats `(a_x, a_y, a_z, b_x, b_y, b_z)` representing columns `(a, b)`.

    Returns:
        Tuple `((qx, qy, qz, qw), is_valid)` where invalid inputs fall back to `(0, 0, 0, 1)`.
    """
    ident = (0.0, 0.0, 0.0, 1.0)
    vals = [float(v) for v in rot6d]
    if len(vals) != 6 or not all(math.isfinite(v) for v in vals):
        return ident, False

    ax, ay, az, bx, by, bz = vals
    na = math.sqrt(ax * ax + ay * ay + az * az)
    nb = math.sqrt(bx * bx + by * by + bz * bz)
    if not (na >= 1e-6 and nb >= 1e-6):
        return ident, False

    ux, uy, uz = ax / na, ay / na, az / na
    hx, hy, hz = bx / nb, by / nb, bz / nb
    dot_uh = ux * hx + uy * hy + uz * hz
    tx, ty, tz = hx - dot_uh * ux, hy - dot_uh * uy, hz - dot_uh * uz
    nt = math.sqrt(tx * tx + ty * ty + tz * tz)
    if not (nt >= 1e-4):
        return ident, False

    cx = uy * tz - uz * ty
    cy = uz * tx - ux * tz
    cz = ux * ty - uy * tx
    nc = math.sqrt(cx * cx + cy * cy + cz * cz)
    if not (nc >= 1e-12):
        return ident, False
    wx, wy, wz = cx / nc, cy / nc, cz / nc

    vx = wy * uz - wz * uy
    vy = wz * ux - wx * uz
    vz = wx * uy - wy * ux

    r00, r01, r02 = ux, vx, wx
    r10, r11, r12 = uy, vy, wy
    r20, r21, r22 = uz, vz, wz

    tr = r00 + r11 + r22
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        qw = 0.25 * s
        qx = (r21 - r12) / s
        qy = (r02 - r20) / s
        qz = (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = 2.0 * math.sqrt(max(1e-24, 1.0 + r00 - r11 - r22))
        qx = 0.25 * s
        qy = (r01 + r10) / s
        qz = (r02 + r20) / s
        qw = (r21 - r12) / s
    elif r11 > r22:
        s = 2.0 * math.sqrt(max(1e-24, 1.0 + r11 - r00 - r22))
        qx = (r01 + r10) / s
        qy = 0.25 * s
        qz = (r12 + r21) / s
        qw = (r02 - r20) / s
    else:
        s = 2.0 * math.sqrt(max(1e-24, 1.0 + r22 - r00 - r11))
        qx = (r02 + r20) / s
        qy = (r12 + r21) / s
        qz = 0.25 * s
        qw = (r10 - r01) / s

    qn = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not (qn >= 1e-12):
        return ident, False
    qx, qy, qz, qw = qx / qn, qy / qn, qz / qn, qw / qn

    if qw < -1e-12:
        qx, qy, qz, qw = -qx, -qy, -qz, -qw
    elif abs(qw) <= 1e-12:
        qw = 0.0
        if abs(qx) > 1e-12:
            if qx < 0.0:
                qx, qy, qz = -qx, -qy, -qz
        elif abs(qy) > 1e-12:
            if qy < 0.0:
                qx, qy, qz = -qx, -qy, -qz
        elif qz < 0.0:
            qx, qy, qz = -qx, -qy, -qz

    return (_clean_zero(qx), _clean_zero(qy), _clean_zero(qz), _clean_zero(qw)), True


def _validate_spec_and_packed_numpy(packed_nchw: np.ndarray, spec: PackedHeadSpec) -> np.ndarray:
    if spec.schema_version != ABI_SCHEMA_VERSION:
        raise AbiError(f"ABI schema mismatch: {spec.schema_version} != {ABI_SCHEMA_VERSION}")
    if spec.fields_per_cell not in (FIELDS_PER_CELL, OMNI_FIELDS_PER_CELL):
        raise AbiError(f"Unsupported fields_per_cell {spec.fields_per_cell}")
    f = spec.fields_per_cell
    if (
        spec.total_channels != 6 * f
        or spec.p3_channel_offset != 0
        or spec.p4_channel_offset != 4 * f
        or spec.p5_channel_offset != 5 * f
    ):
        raise AbiError("PackedHeadSpec channel offsets violate multi-profile contract")

    arr = np.asarray(packed_nchw, dtype=np.float32)
    if arr.ndim == 4:
        if arr.shape[0] != 1:
            raise AbiError(f"Single-image decoder expects batch=1, got {arr.shape}")
        arr = arr[0]
    expected = (spec.total_channels, spec.grid_height, spec.grid_width)
    if arr.shape != expected:
        raise AbiError(f"Packed tensor shape {arr.shape} != expected {expected}")
    return arr


def _select_numpy(
    packed: np.ndarray,
    spec: PackedHeadSpec,
    transform: LetterboxTransform,
    config: DecodeConfig,
    *,
    fitting: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, DecodeStats]:
    """Decode immutable raw proposals once, then suppress, vote and rank survivors."""
    arr = _validate_spec_and_packed_numpy(packed, spec)
    if not math.isfinite(transform.scale) or transform.scale <= 0:
        raise AbiError("Invalid letterbox scale")
    inv_scale = np.float32(1) / np.float32(transform.scale)
    padding = np.array([transform.pad_left, transform.pad_top], np.float32)
    threshold = np.float32(config.score_threshold)
    cutoff = np.float32(math.log(float(threshold / (np.float32(1) - threshold))))
    vectors, centers, strides = [], [], []
    for head, stride in zip(unpack_multiscale_heads_numpy(arr[None]), (8, 16, 32)):
        y, x = np.nonzero(head[0, 0] >= cutoff)
        vectors.append(head[0, :, y, x])
        centers.append((np.stack((x, y), axis=1).astype(np.float32) + 0.5) * stride)
        strides.append(np.full(x.size, stride, np.float32))
    cells = np.concatenate(vectors)
    stride = np.concatenate(strides)
    center = np.concatenate(centers)
    logit = cells[:, 0]
    exp = np.exp(-np.abs(logit.astype(np.float64))).astype(np.float32)
    scores = np.where(logit >= 0, 1 / (1 + exp), exp / (1 + exp))
    with np.errstate(invalid="ignore", over="ignore"):
        corners = np.concatenate((center - cells[:, 1:3] * stride[:, None],
                                  center + cells[:, 3:5] * stride[:, None]), axis=1)
        boxes = (corners - np.tile(padding, 2)) * inv_scale
        points = cells[:, 5:15].reshape(-1, 5, 2) * stride[:, None, None]
        points = (center[:, None] + points - padding) * inv_scale
    valid = (np.isfinite(logit) & (scores >= threshold) & np.isfinite(boxes).all(axis=1)
             & np.isfinite(points).all(axis=(1, 2)))
    if config.clip_to_source:
        bounds = np.array([transform.src_width, transform.src_height] * 2, np.float32)
        np.clip(boxes, 0, bounds, out=boxes)
    valid &= (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    ids = np.flatnonzero(valid)
    total = len(ids)
    ids = ids[np.argsort(-scores[ids], kind="stable")[:config.top_k_pre_nms]]
    boxes, points, cells = boxes[ids], points[ids], cells[ids]
    scores, stride = scores[ids], stride[ids]
    quality = config.quality_calibration
    flags = quality.flags if quality is not None else 0
    calibrate = bool(flags & 1 and not fitting and not config.nms_free)
    vote_boxes = fitting or config.box_vote or bool(flags & 2)
    omni = spec.fields_per_cell == OMNI_FIELDS_PER_CELL
    vote_points = bool(flags & 4 and omni and not fitting)
    vote_iou = np.float32(quality.vote_iou_threshold if quality is not None else 0.60)
    nms_iou = np.float32(config.nms_iou_threshold)
    count = len(ids)
    support = np.zeros(count, np.float64)
    voted_boxes, voted_points = boxes.copy(), points.copy()
    scales = np.zeros((count, 5), np.float64)
    if omni:
        raw = cells[:, 15:20].astype(np.float64)
        scales = (stride * inv_scale)[:, None] * np.exp(np.clip(raw, -4, 4))
        scales[~np.isfinite(raw)] = np.inf
    if config.nms_free:
        keep = np.arange(count)
    else:
        left, top, right, bottom = np.ascontiguousarray(boxes.T)
        area = (right - left) * (bottom - top)
        suppressed = np.zeros(count, bool)
        neighbors = np.flatnonzero(scores >= np.float32(0.15))
        for i in range(count):
            if suppressed[i]:
                continue
            w = np.minimum(right[i], right) - np.maximum(left[i], left)
            h = np.minimum(bottom[i], bottom) - np.maximum(top[i], top)
            inter = np.maximum(w, 0) * np.maximum(h, 0)
            denom = area[i] + area - inter
            iou = np.divide(inter, denom, out=np.zeros_like(inter), where=denom > 0)
            suppressed[i + 1:] |= iou[i + 1:] > nms_iou
            if calibrate or fitting:
                iou[i] = 0
                support[i] = np.sum(scores[neighbors] * iou[neighbors].astype(np.float64)**4)
            if vote_boxes or vote_points:
                iou[i] = 1
                members = np.flatnonzero(iou >= vote_iou)
                if len(members) == 1:
                    continue
                weights = scores[members].astype(np.float64)
                if vote_boxes:
                    voted_boxes[i] = weights @ boxes[members] / weights.sum()
                if vote_points:
                    weights = weights[:, None] / np.maximum(scales[members]**2, 1)
                    sums = weights.sum(axis=0)[:, None]
                    coords = (points[members] * weights[:, :, None]).sum(axis=0)
                    np.divide(coords, sums, out=voted_points[i], where=sums > 0)
        keep = np.flatnonzero(~suppressed)
    features = np.empty((len(keep), 6), np.float64)
    if fitting or calibrate:
        norm = 640.0 * float(np.float32(transform.scale)) / max(transform.dst_height, transform.dst_width)
        original = boxes[keep].astype(np.float64)
        size = norm * np.sqrt(np.prod(original[:, 2:] - original[:, :2], axis=1))
        safe = np.maximum(size, 2.0)
        features[:, 0] = 1
        features[:, 1] = cells[keep, 0]
        features[:, 2] = np.log(safe / 28.0)
        features[:, 3] = np.minimum(size / 28.0, 1.0)**2
        features[:, 4] = np.minimum(scales[keep].mean(axis=1) * norm / safe, 2.0)
        features[:, 5] = np.log1p(support[keep])
    if calibrate:
        z = features @ np.asarray(quality.coefficients, dtype=np.float32)
        scores[keep] = 0.01 + 0.989 / (1 + np.exp(-np.clip(z, -80, 80)))
        order = np.lexsort((ids[keep], -scores[keep]))
        keep, features = keep[order], features[order]
    overflow = max(0, len(keep) - config.max_detections)
    keep = keep[:config.max_detections]
    stats = DecodeStats(total, len(keep), 0, overflow)
    return (features[:len(keep)], voted_boxes[keep], voted_points[keep], scores[keep],
            cells[keep], stride[keep], stats)


def calibration_samples(
    packed_nchw: np.ndarray,
    spec: PackedHeadSpec,
    transform: LetterboxTransform,
    config: DecodeConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the six inference features and corresponding voted boxes for O2M fitting.

    Args:
        packed_nchw: Single-image packed network predictions.
        spec: Packed head geometry.
        transform: Source image letterbox mapping.
        config: Raw proposal thresholds, voting IoU and output capacity.

    Returns:
        A float64 matrix of six features including intercept and source-space xyxy boxes.
        Rows preserve raw greedy NMS order.

    Raises:
        ConfigurationError: If NMS-free predictions are requested.
    """
    if config.nms_free:
        raise ConfigurationError("Calibration requires greedy O2M NMS")
    features, boxes, *_ = _select_numpy(packed_nchw, spec, transform, config, fitting=True)
    return features, boxes


def decode_perceptions_numpy_reference(
    packed_nchw: np.ndarray,
    spec: PackedHeadSpec,
    transform: LetterboxTransform,
    config: DecodeConfig,
) -> tuple[list[Perception], DecodeStats]:
    """Pure-NumPy reference omni-perception decoder matching `bf_decode_perceptions_f32`.

    Args:
        packed_nchw: Packed output array of shape `[1, 96|192, gh, gw]` or `[96|192, gh, gw]`.
        spec: Multiscale packing specification (`Core` 16ch or `Omni` 32ch).
        transform: Affine letterbox transform back to source image coordinates.
        config: Threshold, NMS, or `nms_free` settings.

    Returns:
        Tuple `(perceptions, DecodeStats)`.

    Raises:
        AbiError: If `packed_nchw` or `spec` violates ABI invariants.
    """
    _, boxes, points, scores, cells, strides, stats = _select_numpy(
        packed_nchw, spec, transform, config
    )
    is_core = spec.fields_per_cell == FIELDS_PER_CELL
    inv_scale = float(np.float32(1) / np.float32(transform.scale))
    perceptions: list[Perception] = []
    for box, kps, score, cell_vec, stride in zip(boxes, points, scores, cells, strides):
        lm = float(cell_vec[15])
        lm_valid = is_core and math.isfinite(lm)
        det = Detection(
            *map(float, box),
            score=float(score),
            landmark_score=_sigmoid_scalar(lm) if lm_valid else 0.0,
            landmarks=tuple((float(x), float(y)) for x, y in kps),
        )
        if is_core:
            vmask = VALID_COORDS_MASK | (VALID_LANDMARK_SCORE if lm_valid else 0)
            perceptions.append(
                Perception(
                    detection=det,
                    scale_px=(0.0, 0.0, 0.0, 0.0, 0.0),
                    visibility=(0.0, 0.0, 0.0, 0.0, 0.0),
                    rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                    blur_probability=0.0,
                    valid_mask=vmask,
                )
            )
            continue

        px_factor = float(stride) * inv_scale
        vmask = VALID_COORDS_MASK
        scales: list[float] = []
        vis_list: list[float] = []
        for k in range(5):
            raw_s = float(cell_vec[15 + k])
            if math.isfinite(raw_s):
                clamped = min(max(raw_s, -4.0), 4.0)
                sc_val = _finite_f32_or_nan(px_factor * float(np.float32(math.exp(clamped))))
                if math.isfinite(sc_val):
                    scales.append(sc_val)
                    vmask |= 1 << (5 + k)
                else:
                    scales.append(0.0)
            else:
                scales.append(0.0)

            raw_v = float(cell_vec[20 + k])
            if math.isfinite(raw_v):
                vis_list.append(_sigmoid_scalar(raw_v))
                vmask |= 1 << (10 + k)
            else:
                vis_list.append(0.0)

        quat, rot_ok = decode_rot6d_to_quaternion(cell_vec[25:31])
        if rot_ok:
            vmask |= VALID_ROTATION

        raw_blur = float(cell_vec[31])
        blur_prob = 0.0
        if math.isfinite(raw_blur):
            blur_prob = _sigmoid_scalar(raw_blur)
            vmask |= VALID_BLUR

        perceptions.append(
            Perception(
                detection=det,
                scale_px=(scales[0], scales[1], scales[2], scales[3], scales[4]),
                visibility=(vis_list[0], vis_list[1], vis_list[2], vis_list[3], vis_list[4]),
                rotation_xyzw=quat,
                blur_probability=blur_prob,
                valid_mask=vmask,
            )
        )

    return perceptions, stats


def decode_and_nms_numpy_reference(
    packed_nchw: np.ndarray,
    spec: PackedHeadSpec,
    transform: LetterboxTransform,
    config: DecodeConfig,
) -> tuple[list[Detection], DecodeStats]:
    """Pure-NumPy 64-byte `Detection` reference decoder matching `bf_decode_and_nms_f32`.

    Args:
        packed_nchw: Packed output array of shape `[1, 96|192, gh, gw]` or `[96|192, gh, gw]`.
        spec: Multiscale packing specification.
        transform: Affine letterbox transform back to source image coordinates.
        config: Threshold, NMS, or `nms_free` settings.

    Returns:
        Tuple `(detections, DecodeStats)`.
    """
    perceptions, stats = decode_perceptions_numpy_reference(
        packed_nchw, spec, transform, config
    )
    return [p.detection for p in perceptions], stats


class NativeDecodeLibrary:
    """Thin ctypes wrapper around compiled `libblazeface_decode` shared library.

    Attributes:
        path: Resolved filesystem path to the loaded shared library.
    """

    def __init__(self, library_path: Path) -> None:
        """Load `libblazeface_decode` and bind legacy + extended function signatures.

        Args:
            library_path: Path to `libblazeface_decode.dylib` or `.so`.
        """
        self.path = library_path
        lib = ctypes.CDLL(str(library_path))
        lib.bf_workspace_required_bytes.argtypes = [ctypes.c_uint32]
        lib.bf_workspace_required_bytes.restype = ctypes.c_size_t
        lib.bf_workspace_bind.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.POINTER(BfWorkspaceViewStruct),
        ]
        lib.bf_workspace_bind.restype = ctypes.c_int

        legacy_args = [
            ctypes.c_void_p,
            ctypes.POINTER(BfPackedHeadSpecStruct),
            ctypes.POINTER(BfLetterboxTransformStruct),
            ctypes.POINTER(BfDecodeConfigStruct),
            ctypes.POINTER(BfWorkspaceViewStruct),
            ctypes.POINTER(BfDetectionStruct),
            ctypes.POINTER(BfDecodeStatsStruct),
        ]
        lib.bf_decode_and_nms_f32.argtypes = legacy_args
        lib.bf_decode_and_nms_f32.restype = ctypes.c_int
        lib.bf_decode_and_nms_f16.argtypes = legacy_args
        lib.bf_decode_and_nms_f16.restype = ctypes.c_int

        ext_args = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(BfPackedHeadSpecStruct),
            ctypes.POINTER(BfLetterboxTransformStruct),
            ctypes.POINTER(BfDecodeConfigStruct),
            ctypes.POINTER(BfWorkspaceViewStruct),
            ctypes.POINTER(BfPerceptionStruct),
            ctypes.c_size_t,
            ctypes.POINTER(BfDecodeStatsStruct),
        ]
        lib.bf_decode_perceptions_f32.argtypes = ext_args
        lib.bf_decode_perceptions_f32.restype = ctypes.c_int
        lib.bf_decode_perceptions_f16.argtypes = ext_args
        lib.bf_decode_perceptions_f16.restype = ctypes.c_int
        for name, args, offset in (("and_nms", legacy_args, 4), ("perceptions", ext_args, 5)):
            for suffix in ("f16", "f32"):
                fn = getattr(lib, f"bf_decode_{name}_calibrated_{suffix}", None)
                if fn is not None:
                    fn.argtypes = args[:offset] + [ctypes.POINTER(BfQualityCalibrationStruct)] + args[offset:]
                    fn.restype = ctypes.c_int
        self._lib = lib

    def _decoder(self, name: str, arr: np.ndarray, config: DecodeConfig) -> tuple[object, tuple]:
        suffix = "f16" if arr.dtype == np.float16 else "f32"
        quality = config.quality_calibration
        if quality is None or config.nms_free:
            return getattr(self._lib, f"bf_decode_{name}_{suffix}"), ()
        fn = getattr(self._lib, f"bf_decode_{name}_calibrated_{suffix}", None)
        if fn is None:
            raise AbiError("Rebuild the native library to enable quality calibration")
        descriptor = BfQualityCalibrationStruct(
            (ctypes.c_float * 6)(*quality.coefficients),
            quality.vote_iou_threshold,
            quality.flags,
        )
        return fn, (ctypes.byref(descriptor),)

    def workspace_required_bytes(self, max_candidates: int) -> int:
        """Query exact byte size needed for `max_candidates` SoA scratch storage.

        Args:
            max_candidates: Positive candidate slot capacity.

        Returns:
            Required scratch buffer size in bytes.
        """
        return int(self._lib.bf_workspace_required_bytes(ctypes.c_uint32(max_candidates)))

    def bind_workspace(
        self,
        buffer: ctypes.Array[ctypes.c_uint8],
        max_candidates: int,
    ) -> BfWorkspaceViewStruct:
        """Carve a pre-allocated byte array into an aligned `BfWorkspaceViewStruct`.

        Args:
            buffer: Pre-allocated `c_uint8` array owned by `ExecutionWorkspace`.
            max_candidates: Candidate slot capacity.

        Returns:
            Populated `BfWorkspaceViewStruct`.

        Raises:
            AbiError: If `bf_workspace_bind` returns a non-zero status code.
        """
        view = BfWorkspaceViewStruct()
        status = int(
            self._lib.bf_workspace_bind(
                ctypes.addressof(buffer),
                len(buffer),
                ctypes.c_uint32(max_candidates),
                ctypes.byref(view),
            )
        )
        if status != 0:
            raise AbiError(f"bf_workspace_bind failed with status={status}")
        return view

    def _prepare_c_inputs(
        self,
        packed_nchw: np.ndarray,
        spec: PackedHeadSpec,
        transform: LetterboxTransform,
        config: DecodeConfig,
    ) -> tuple[
        np.ndarray,
        BfPackedHeadSpecStruct,
        BfLetterboxTransformStruct,
        BfDecodeConfigStruct,
    ]:
        if packed_nchw.dtype not in (np.float32, np.float16):
            arr = np.ascontiguousarray(packed_nchw, dtype=np.float32)
        else:
            arr = np.ascontiguousarray(packed_nchw)
        if arr.ndim == 4:
            if arr.shape[0] != 1:
                raise AbiError(f"Expected batch=1, got {arr.shape}")
            arr = arr[0]
        expected = (spec.total_channels, spec.grid_height, spec.grid_width)
        if arr.shape != expected:
            raise AbiError(f"Unexpected packed shape {arr.shape} != {expected}")

        c_spec = BfPackedHeadSpecStruct(
            schema_version=spec.schema_version,
            grid_height=spec.grid_height,
            grid_width=spec.grid_width,
            total_channels=spec.total_channels,
            p3_channel_offset=spec.p3_channel_offset,
            p4_channel_offset=spec.p4_channel_offset,
            p5_channel_offset=spec.p5_channel_offset,
            fields_per_cell=spec.fields_per_cell,
        )
        c_tf = BfLetterboxTransformStruct(
            src_width=transform.src_width,
            src_height=transform.src_height,
            dst_width=transform.dst_width,
            dst_height=transform.dst_height,
            scale=transform.scale,
            pad_left=transform.pad_left,
            pad_top=transform.pad_top,
            reserved=0,
        )
        c_cfg = BfDecodeConfigStruct()
        c_cfg.score_threshold = config.score_threshold
        c_cfg.nms_iou_threshold = config.nms_iou_threshold
        c_cfg.top_k_pre_nms = config.top_k_pre_nms
        c_cfg.max_detections = config.max_detections
        c_cfg.clip_to_source = 1 if config.clip_to_source else 0
        c_cfg.flags = config.abi_flags
        return arr, c_spec, c_tf, c_cfg

    def decode_and_nms(
        self,
        packed_nchw: np.ndarray,
        spec: PackedHeadSpec,
        transform: LetterboxTransform,
        config: DecodeConfig,
        workspace_view: BfWorkspaceViewStruct,
        out_buffer: ctypes.Array[BfDetectionStruct],
    ) -> tuple[list[Detection], DecodeStats]:
        """Execute zero-malloc C++17 64-byte detection decoding over FP32 or FP16 predictions.

        Args:
            packed_nchw: Contiguous FP32 or FP16 array of shape `[1, 96|192, gh, gw]`.
            spec: Packed multiscale grid descriptor.
            transform: Affine letterbox transform back to source coordinates.
            config: Threshold, NMS, or `nms_free` settings.
            workspace_view: Pre-bound `BfWorkspaceViewStruct`.
            out_buffer: Pre-allocated output array of length `>= config.max_detections`.

        Returns:
            Tuple `(detections, DecodeStats)`.

        Raises:
            AbiError: If buffer capacity/shape is invalid or native decoder fails.
        """
        if len(out_buffer) < config.max_detections:
            raise AbiError(
                f"out_buffer capacity ({len(out_buffer)}) < max_detections ({config.max_detections})"
            )
        arr, c_spec, c_tf, c_cfg = self._prepare_c_inputs(packed_nchw, spec, transform, config)
        c_stats = BfDecodeStatsStruct()
        fn, quality_args = self._decoder("and_nms", arr, config)
        status = int(
            fn(
                arr.ctypes.data_as(ctypes.c_void_p),
                ctypes.byref(c_spec),
                ctypes.byref(c_tf),
                ctypes.byref(c_cfg),
                *quality_args,
                ctypes.byref(workspace_view),
                out_buffer,
                ctypes.byref(c_stats),
            )
        )
        if status != 0:
            raise AbiError(f"Native bf_decode_and_nms failed with status={status}")

        kept = int(c_stats.kept_count)
        dets: list[Detection] = []
        for idx in range(kept):
            rec = out_buffer[idx]
            lm = tuple(
                (float(rec.landmarks[2 * k]), float(rec.landmarks[2 * k + 1])) for k in range(5)
            )
            dets.append(
                Detection(
                    x1=float(rec.x1),
                    y1=float(rec.y1),
                    x2=float(rec.x2),
                    y2=float(rec.y2),
                    score=float(rec.score),
                    landmark_score=float(rec.landmark_score),
                    landmarks=lm,
                )
            )
        return dets, DecodeStats(
            candidate_count=int(c_stats.candidate_count),
            kept_count=kept,
            workspace_overflow=int(c_stats.workspace_overflow),
            output_overflow=int(c_stats.output_overflow),
        )

    def decode_perceptions(
        self,
        packed_nchw: np.ndarray,
        spec: PackedHeadSpec,
        transform: LetterboxTransform,
        config: DecodeConfig,
        workspace_view: BfWorkspaceViewStruct,
        out_buffer: ctypes.Array[BfPerceptionStruct],
    ) -> tuple[list[Perception], DecodeStats]:
        """Execute zero-malloc C++17 128-byte omni-perception decoding over FP32/FP16 outputs.

        Args:
            packed_nchw: Contiguous FP32 or FP16 array of shape `[1, 96|192, gh, gw]`.
            spec: Packed multiscale grid descriptor.
            transform: Affine letterbox transform back to source coordinates.
            config: Threshold, NMS, or `nms_free` settings.
            workspace_view: Pre-bound `BfWorkspaceViewStruct`.
            out_buffer: Pre-allocated 64B-aligned array of length `>= config.max_detections`.

        Returns:
            Tuple `(perceptions, DecodeStats)`.

        Raises:
            AbiError: If buffer capacity/shape is invalid or native decoder fails.
        """
        if len(out_buffer) < config.max_detections:
            raise AbiError(
                f"out_buffer capacity ({len(out_buffer)}) < max_detections ({config.max_detections})"
            )
        arr, c_spec, c_tf, c_cfg = self._prepare_c_inputs(packed_nchw, spec, transform, config)
        c_stats = BfDecodeStatsStruct()
        fn, quality_args = self._decoder("perceptions", arr, config)
        status = int(
            fn(
                arr.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_size_t(arr.nbytes),
                ctypes.byref(c_spec),
                ctypes.byref(c_tf),
                ctypes.byref(c_cfg),
                *quality_args,
                ctypes.byref(workspace_view),
                out_buffer,
                ctypes.c_size_t(ctypes.sizeof(out_buffer)),
                ctypes.byref(c_stats),
            )
        )
        if status != 0:
            raise AbiError(f"Native bf_decode_perceptions failed with status={status}")

        kept = int(c_stats.kept_count)
        perceptions: list[Perception] = []
        for idx in range(kept):
            rec = out_buffer[idx]
            core = rec.core
            lm = tuple(
                (float(core.landmarks[2 * k]), float(core.landmarks[2 * k + 1])) for k in range(5)
            )
            det = Detection(
                x1=float(core.x1),
                y1=float(core.y1),
                x2=float(core.x2),
                y2=float(core.y2),
                score=float(core.score),
                landmark_score=float(core.landmark_score),
                landmarks=lm,
            )
            perceptions.append(
                Perception(
                    detection=det,
                    scale_px=(
                        float(rec.scale_px[0]),
                        float(rec.scale_px[1]),
                        float(rec.scale_px[2]),
                        float(rec.scale_px[3]),
                        float(rec.scale_px[4]),
                    ),
                    visibility=(
                        float(rec.visibility[0]),
                        float(rec.visibility[1]),
                        float(rec.visibility[2]),
                        float(rec.visibility[3]),
                        float(rec.visibility[4]),
                    ),
                    rotation_xyzw=(
                        float(rec.rotation_xyzw[0]),
                        float(rec.rotation_xyzw[1]),
                        float(rec.rotation_xyzw[2]),
                        float(rec.rotation_xyzw[3]),
                    ),
                    blur_probability=float(rec.blur_probability),
                    valid_mask=int(rec.valid_mask),
                )
            )
        return perceptions, DecodeStats(
            candidate_count=int(c_stats.candidate_count),
            kept_count=kept,
            workspace_overflow=int(c_stats.workspace_overflow),
            output_overflow=int(c_stats.output_overflow),
        )


_CACHED_LIB: NativeDecodeLibrary | None = None


def load_native_decode_library(explicit_path: Path | None = None) -> NativeDecodeLibrary | None:
    """Locate and load `libblazeface_decode` if built in the local checkout or package.

    Args:
        explicit_path: Optional explicit shared-library file path.

    Returns:
        Loaded `NativeDecodeLibrary`, or `None` if no native shared object is present.
    """
    global _CACHED_LIB
    if explicit_path is not None:
        return NativeDecodeLibrary(explicit_path)
    if _CACHED_LIB is not None:
        return _CACHED_LIB

    ext = ".dylib" if sys.platform == "darwin" else (".dll" if sys.platform == "win32" else ".so")
    pkg_dir = Path(__file__).resolve().parents[1]
    repo_root = Path(__file__).resolve().parents[3]
    candidates = (
        pkg_dir / f"libblazeface_decode{ext}",
        repo_root / "build" / f"libblazeface_decode{ext}",
        repo_root / "build" / "Release" / f"libblazeface_decode{ext}",
    )
    for cand in candidates:
        if cand.is_file():
            _CACHED_LIB = NativeDecodeLibrary(cand)
            return _CACHED_LIB
    return None
