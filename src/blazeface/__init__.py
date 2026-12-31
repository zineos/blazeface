"""Hardware-aware ultra-lightweight face detection compiler and zero-alloc runtime."""

from __future__ import annotations

from blazeface.compile import compile_detector
from blazeface.config import DecodeConfig, DetectorConfig
from blazeface.runtime import Executable, Session
from blazeface.types import CompileTarget, Detection, MemoryLedger

__all__: tuple[str, ...] = (
    "CompileTarget",
    "DecodeConfig",
    "Detection",
    "DetectorConfig",
    "Executable",
    "MemoryLedger",
    "Session",
    "compile_detector",
)
