"""Hardware-aware reparameterized Omni-32 and Core-16 face perception models."""

from __future__ import annotations

from workloads.detection.model import (
    DeployBlazeDetector,
    PerceptionHead,
    ProjectedBiPafpn,
    RepBlazeDetector,
    RepConvBlock,
    TrainForwardOutput,
    build_detector,
    scale_feature_gradient,
)

__all__: tuple[str, ...] = (
    "DeployBlazeDetector",
    "PerceptionHead",
    "ProjectedBiPafpn",
    "RepBlazeDetector",
    "RepConvBlock",
    "TrainForwardOutput",
    "build_detector",
    "scale_feature_gradient",
)
