"""Compiler and serialization entrypoints for single-tensor detector artifacts."""

from __future__ import annotations

from blazeface.compile.exporter import (
    compile_detector,
    export_onnx_bytes,
    is_megart_available,
    load_safetensors_weights,
    save_safetensors_weights,
)

__all__: tuple[str, ...] = (
    "compile_detector",
    "export_onnx_bytes",
    "is_megart_available",
    "load_safetensors_weights",
    "save_safetensors_weights",
)
