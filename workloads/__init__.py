"""Concrete Omni-32 detection models, two-stage trainers, and benchmark evaluators."""

from __future__ import annotations

from workloads import detection, evaluation, training

__all__: tuple[str, ...] = (
    "detection",
    "evaluation",
    "training",
)
