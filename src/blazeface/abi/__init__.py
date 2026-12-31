"""C11 binary ABI structures, ctypes bindings, and exact NumPy reference codecs."""

from __future__ import annotations

from blazeface.abi.bindings import (
    BfDecodeConfigStruct,
    BfDecodeStatsStruct,
    BfDetectionStruct,
    BfLetterboxTransformStruct,
    BfMemoryLedgerStruct,
    BfPackedHeadSpecStruct,
    BfPerceptionStruct,
    BfQualityCalibrationStruct,
    BfWorkspaceViewStruct,
    NativeDecodeLibrary,
    apply_letterbox_rgb,
    calibration_samples,
    compute_letterbox_transform,
    decode_and_nms_numpy_reference,
    decode_perceptions_numpy_reference,
    decode_rot6d_to_quaternion,
    load_native_decode_library,
    pack_multiscale_heads_numpy,
    unpack_multiscale_heads_numpy,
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
