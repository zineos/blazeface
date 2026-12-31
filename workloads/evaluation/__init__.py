"""Official WIDER FACE AP and held-out AFLW2000-3D pose & uncertainty evaluation suites."""

from __future__ import annotations

from workloads.evaluation.pose_eval import (
    PoseEvalReport,
    evaluate_session_on_aflw2000,
    geodesic_angle_degrees,
    quaternion_xyzw_to_rotmat,
)
from workloads.evaluation.widerface import (
    WiderEvalReport,
    compute_widerface_ap,
    evaluate_deploy_on_widerface_dynamic,
    evaluate_session_on_widerface,
)

__all__: tuple[str, ...] = (
    "PoseEvalReport",
    "WiderEvalReport",
    "compute_widerface_ap",
    "evaluate_session_on_aflw2000",
    "evaluate_deploy_on_widerface_dynamic",
    "evaluate_session_on_widerface",
    "geodesic_angle_degrees",
    "quaternion_xyzw_to_rotmat",
)
