"""Deterministic WIDER train partitions for detector polishing and calibration."""

from __future__ import annotations

import hashlib
import io
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from workloads.training.dataset import WiderSample

__all__: tuple[str, ...] = ("calibration_holdout",)


def calibration_holdout(samples: list[WiderSample]) -> frozenset[Path]:
    """Reserve an image-disjoint, event- and input-face-size-stratified subset.

    Args:
        samples: Validated WIDER training scenes with unscaled xyxy boxes.

    Returns:
        Paths to reserve exclusively for the terminal scorer. Small integration
        datasets without room for 2,560 scenes use a one-fifth holdout.

    Raises:
        ValueError: If an independent calibration split cannot be formed.
    """
    count = len(samples)
    if count < 512:
        raise ValueError("Calibration partition needs at least 512 training scenes")
    target = 2560 if count > 2560 else count // 5
    # Filename/inode guards run before this pass. Keep byte-identical copies
    # together in training, including copies with distinct names or events.
    scenes = []
    for sample in samples:
        path = sample.image_path
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            scale = 640.0 / max(image.size)
        boxes = sample.boxes_xyxy
        sizes = ((boxes[:, 2:] - boxes[:, :2]).prod(axis=1) ** 0.5) * scale
        # Preserve mixed-size crowd scenes as their own strata.
        bins = (bool((sizes < 20).any()), bool(((sizes >= 20) & (sizes < 48)).any()),
                bool((sizes >= 48).any()))
        scenes.append((hashlib.sha256(data).digest(), (path.parent.name, bins), path))

    copies = Counter(digest for digest, _, _ in scenes)
    groups = defaultdict(list)
    for digest, key, path in scenes:
        if copies[digest] == 1:
            groups[key].append((digest, path))
    available = sum(len(group) for group in groups.values())
    if available < target:
        raise ValueError("Too few unique WIDER images for disjoint calibration")
    # Hamilton apportionment gives exactly the requested count even when
    # hundreds of sparse event/size strata have fractional quotas.
    quotas = {key: len(group) * target // available for key, group in groups.items()}
    priority = sorted(groups, key=lambda key: (-(len(groups[key]) * target % available), key))
    for key in priority[:target - sum(quotas.values())]:
        quotas[key] += 1
    held_out = frozenset(path for key, group in groups.items()
                         for _, path in sorted(group)[:quotas[key]])
    if len(held_out) != target:
        raise ValueError("Calibration partition contains duplicate image paths")
    return held_out
