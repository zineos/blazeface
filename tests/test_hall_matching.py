"""Regression tests for the sparse matcher's shared library entry point."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path

__all__ = ("HallMatchingTest",)


class HallMatchingTest(unittest.TestCase):
    """Exercise the C entry point independently of the training loader cache.

    Attributes:
        source: Translation unit shared by the host and CUDA builds.
    """

    source = Path(__file__).resolve().parents[1] / "csrc/hall_matching.cu"

    def test_match_sparse_with_hidden_visibility(self) -> None:
        """Resolve and call MatchSparse when symbols are hidden by default."""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "matching.so"
            subprocess.run(
                ["c++", "-x", "c++", "-std=c++17", "-O3", "-fPIC", "-shared",
                 "-fvisibility=hidden", str(self.source), "-o", str(output)],
                check=True,
            )
            solve = ctypes.CDLL(str(output)).MatchSparse
            solve.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
            solve.restype = ctypes.c_int

            # Rows 0 and 1 compete for anchor 0. Expanding to the second
            # column lets row 0 move to anchor 1. Row 2 has no valid edge.
            count, anchors, width = 3, 2, 2
            limits = (1, 2, 2)
            ends = (ctypes.c_int * 1)(count)
            ids = (ctypes.c_int * (count * width))(0, 1, 0, 1, -1, -1)
            costs = (ctypes.c_double * (count * width))(1, 2, 0, 5, 0, 0)
            owner = (ctypes.c_int * anchors)(-1, -1)
            match = (ctypes.c_int * count)()
            # The original ABI promises five int32s per row, including for a
            # subview beginning four bytes past an eight-byte boundary.
            storage = (ctypes.c_int * (count * 5 + 2))()
            offset = 1 if ctypes.addressof(storage) % 8 == 0 else 0
            rows = ctypes.byref(storage, offset * ctypes.sizeof(ctypes.c_int))
            guard = offset + count * 5
            storage[guard] = 123456
            distance = (ctypes.c_double * count)()
            status = solve(
                ends, ids, costs, owner, match, rows, distance,
                len(ends), anchors, width, *limits, None,
            )
            self.assertEqual(status, 0)
            self.assertEqual(storage[guard], 123456)
            self.assertEqual(list(match), [1, 2, -1])
            self.assertEqual(list(owner), [1, 0])
