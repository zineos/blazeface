"""Zero-implicit-allocation 64B-aligned native SoA scratch and output workspace."""

from __future__ import annotations

import ctypes

from blazeface.abi import (
    BfDetectionStruct,
    BfPerceptionStruct,
    BfWorkspaceViewStruct,
    NativeDecodeLibrary,
    load_native_decode_library,
)
from blazeface.errors import ConfigurationError

__all__: tuple[str, ...] = ("ExecutionWorkspace",)

_CACHE_LINE_BYTES: int = 64


class ExecutionWorkspace:
    """Reusable pre-allocated 64-byte-aligned native scratch buffer and output record arrays.

    Attributes:
        max_candidates: Pre-allocated SoA candidate slot capacity.
        max_detections: Pre-allocated output record capacity.
        native_bytes: Total pre-allocated native C/C++ buffer bytes.
    """

    def __init__(
        self,
        max_candidates: int = 8400,
        max_detections: int = 2048,
        *,
        native_lib: NativeDecodeLibrary | None = None,
    ) -> None:
        """Allocate once-per-session 64-byte-aligned SoA buffers and 64B/128B output slots.

        Args:
            max_candidates: Maximum surviving candidates before NMS (`>= 1`).
            max_detections: Maximum emitted detections per frame (`>= 1`).
            native_lib: Optional explicit `NativeDecodeLibrary` handle.

        Raises:
            ConfigurationError: If capacities are not positive integers.
        """
        if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 1:
            raise ConfigurationError("max_candidates must be a positive int")
        if isinstance(max_detections, bool) or not isinstance(max_detections, int) or max_detections < 1:
            raise ConfigurationError("max_detections must be a positive int")

        self.max_candidates = max_candidates
        self.max_detections = max_detections
        self._lib = native_lib if native_lib is not None else load_native_decode_library()

        det_array_type = BfDetectionStruct * max_detections
        perc_array_type = BfPerceptionStruct * max_detections
        det_bytes = ctypes.sizeof(det_array_type)
        perc_bytes = ctypes.sizeof(perc_array_type)

        self._det_arena = (ctypes.c_uint8 * (det_bytes + _CACHE_LINE_BYTES))()
        det_base = ctypes.addressof(self._det_arena)
        det_aligned = (det_base + (_CACHE_LINE_BYTES - 1)) & ~(_CACHE_LINE_BYTES - 1)
        self._out_records = det_array_type.from_buffer(self._det_arena, det_aligned - det_base)

        self._perc_arena = (ctypes.c_uint8 * (perc_bytes + _CACHE_LINE_BYTES))()
        perc_base = ctypes.addressof(self._perc_arena)
        perc_aligned = (perc_base + (_CACHE_LINE_BYTES - 1)) & ~(_CACHE_LINE_BYTES - 1)
        self._out_perceptions = perc_array_type.from_buffer(
            self._perc_arena, perc_aligned - perc_base
        )
        out_total = ctypes.sizeof(self._det_arena) + ctypes.sizeof(self._perc_arena)

        if self._lib is not None:
            scratch_bytes = self._lib.workspace_required_bytes(max_candidates)
            self._scratch = (ctypes.c_uint8 * scratch_bytes)()
            self._view: BfWorkspaceViewStruct | None = self._lib.bind_workspace(
                self._scratch, max_candidates
            )
            self.native_bytes = scratch_bytes + out_total
        else:
            self._scratch = (ctypes.c_uint8 * 0)()
            self._view = None
            self.native_bytes = out_total

    @property
    def native_library(self) -> NativeDecodeLibrary | None:
        """Return the bound `NativeDecodeLibrary` handle when available.

        Returns:
            Loaded `NativeDecodeLibrary` or `None` when running pure-NumPy fallback.
        """
        return self._lib

    @property
    def view(self) -> BfWorkspaceViewStruct | None:
        """Return the pre-bound C11 `BfWorkspaceViewStruct` pointer table.

        Returns:
            `BfWorkspaceViewStruct` or `None` in fallback mode.
        """
        return self._view

    @property
    def output_buffer(self) -> ctypes.Array[BfDetectionStruct]:
        """Return the 64-byte-aligned output `BfDetectionStruct` array.

        Returns:
            Ctypes array of 64-byte `BfDetectionStruct` records.
        """
        return self._out_records

    @property
    def perception_buffer(self) -> ctypes.Array[BfPerceptionStruct]:
        """Return the 64-byte-aligned output `BfPerceptionStruct` array (2 cache lines/record).

        Returns:
            Ctypes array of 128-byte `BfPerceptionStruct` records.
        """
        return self._out_perceptions
