"""Omni-32 datasets, training, native teacher distillation and score calibration."""

from __future__ import annotations

from workloads.training.calibration import fit_train_quality_calibration
from workloads.training.dataset import (
    OmniBatch,
    Pose300wLpDataset,
    WflwBlurDataset,
    WiderFaceLandmarkDataset,
    WiderSample,
    compute_image_dhash64,
    deduplicate_against_wider_val,
    euler_ypr_deg_to_rot6d,
    omni_collate,
    parse_retinaface_label_txt,
    widerface_collate,
)
from workloads.training.distillation import (
    SCRFD_PYRAMID_CHANNELS,
    ScaleBalancedDistillationLoss,
    ScrfdPyramidTeacher,
)
from workloads.training.losses import (
    OMNI_TARGET_COLUMNS,
    LossBreakdown,
    TinyAwareDetectionLoss,
    gram_schmidt_rot6d_fp32,
)
from workloads.training.trainer import (
    ModelEma,
    TrainConfig,
    build_param_groups,
    select_training_device,
    train_detector,
)

__all__: tuple[str, ...] = (
    "OMNI_TARGET_COLUMNS",
    "SCRFD_PYRAMID_CHANNELS",
    "LossBreakdown",
    "ModelEma",
    "OmniBatch",
    "Pose300wLpDataset",
    "ScaleBalancedDistillationLoss",
    "ScrfdPyramidTeacher",
    "TinyAwareDetectionLoss",
    "TrainConfig",
    "WflwBlurDataset",
    "WiderFaceLandmarkDataset",
    "WiderSample",
    "build_param_groups",
    "compute_image_dhash64",
    "deduplicate_against_wider_val",
    "euler_ypr_deg_to_rot6d",
    "fit_train_quality_calibration",
    "gram_schmidt_rot6d_fp32",
    "omni_collate",
    "parse_retinaface_label_txt",
    "select_training_device",
    "train_detector",
    "widerface_collate",
)
