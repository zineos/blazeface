"""Fixed-shape sparse matching on the active training stream."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import torch

__all__: tuple[str, ...] = ("match_sparse",)


@lru_cache(maxsize=None)
def _load_solver(architecture: str) -> ctypes.CDLL:
    source = Path(__file__).resolve().parents[2] / "csrc/hall_matching.cu"
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "matching.so"
        compiler = (
            ["nvcc", "-arch=" + architecture, "-Xcompiler=-fPIC,-fvisibility=hidden"]
            if architecture else ["c++", "-x", "c++", "-fPIC", "-fvisibility=hidden"]
        )
        subprocess.run([*compiler, "-std=c++17", "-O3", "-shared", str(source), "-o", str(output)],
                       check=True)
        library = ctypes.CDLL(str(output))
    library.MatchSparse.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
    library.MatchSparse.restype = ctypes.c_int
    return library


def match_sparse(
    ids: torch.Tensor,
    costs: torch.Tensor,
    batch_ids: torch.Tensor,
    batch: int,
    anchors: int,
    limits: tuple[int, int, int],
) -> torch.Tensor:
    """Find an optimal edge per face, expanding only deficient components.

    Args:
        ids: Internal row-major candidate IDs, with -1 for invalid edges.
        costs: Edge costs including the deterministic FP64 anchor penalty.
        batch_ids: Image ID per face, in collated image order.
        batch: Number of images including empty images.
        anchors: Number of cells per image.
        limits: Cumulative base, 3x3 and 5x5 candidate widths before 7x7.

    Returns:
        Flat edge IDs or -1 for unmatched faces. CPU execution is for parity tests.

    Raises:
        ValueError: If the internal candidate layout is inconsistent.
        RuntimeError: If the kernel launch fails.
    """
    device = ids.device
    count, width = ids.shape
    if (costs.shape != ids.shape or batch_ids.shape != (count,) or costs.device != device
            or batch_ids.device != device or device.type not in ("cuda", "cpu")
            or not 0 < limits[0] <= limits[1] <= limits[2] <= width
            or max(count * width, batch * anchors) >= 2**31 or min(batch, anchors) <= 0):
        raise ValueError("Invalid sparse candidate layout")
    counts = torch.zeros(batch, dtype=torch.int32, device=device)
    counts.scatter_add_(0, batch_ids, torch.ones_like(batch_ids, dtype=torch.int32))
    ends = counts.cumsum(0, dtype=torch.int32)
    owner = torch.full((batch, anchors), -1, dtype=torch.int32, device=device)
    match = torch.empty(count, dtype=torch.int32, device=device)
    # One aligned atomic label and two int32 row fields per face. The solver
    # reuses each settled row's dual slot for its path cost during the search.
    workspace = torch.empty(2 * count, dtype=torch.int64, device=device)
    row_duals = torch.empty(count, dtype=torch.float64, device=device)
    safe_ids = ids.masked_fill((ids < 0) | (ids >= anchors), -1)
    buffers = (
        ends, safe_ids.int().contiguous(), costs.double().contiguous(),
        owner, match, workspace, row_duals,
    )
    pointers = [buffer.data_ptr() for buffer in buffers]
    if device.type == "cuda":
        with torch.cuda.device(device):
            major, minor = torch.cuda.get_device_capability(device)
            library = _load_solver(f"sm_{major}{minor}")
            stream = torch.cuda.current_stream(device).cuda_stream
            status = library.MatchSparse(*pointers, batch, anchors, width, *limits, stream)
    else:
        status = _load_solver("").MatchSparse(*pointers, batch, anchors, width, *limits, None)
    if status:
        raise RuntimeError(f"Sparse matching launch failed: {status}")
    return match.long()
