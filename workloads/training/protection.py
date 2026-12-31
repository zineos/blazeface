"""Protect deployed detector channels while polishing precision and learning pose."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as functional
from blazeface.config import DetectorConfig
from workloads.detection import RepBlazeDetector, TrainForwardOutput

__all__: tuple[str, ...] = (
    "activate_residuals_",
    "break_clone_symmetry_",
    "configure_apex_layers_",
    "expand_epoch_224_",
    "expand_seed_",
    "set_polish_batch_norm_",
    "consistency_loss",
    "epoch_224_checkpoint",
    "freeze_batch_norm_",
    "frozen_projection_slice",
    "mask_projection_gradients_",
    "protect_projection_rows_",
    "upgrade_perception_state",
    "widen_classifier_state",
)


def epoch_224_checkpoint(paths: tuple[Path, ...]) -> Path:
    """Select the scheduled EMA even if an older validation winner was retained.

    Args:
        paths: Ordered candidate Stage A checkpoints, best first.

    Returns:
        First complete Apex Stage A handoff at the required epoch.

    Raises:
        ValueError: If none of the checkpoints has the required provenance.
    """
    for path in paths:
        if not path.is_file():
            continue
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (payload.get("stage") == "a" and payload.get("epoch") == 224
                and payload.get("config", {}).get("tier") == "apex"
                and payload.get("profile") == "omni" and payload.get("ema")):
            return path
    raise ValueError("Stage A2 requires the Stage A epoch 224 EMA")


@torch.no_grad()
def widen_classifier_state(
    state: dict[str, torch.Tensor], model: RepBlazeDetector
) -> dict[str, torch.Tensor]:
    """Widen the six Stage A classifier stems while preserving their logits.

    Args:
        state: Unfolded Stage A EMA tensors, including BatchNorm buffers.
        model: Destination detector before loading the handoff.

    Returns:
        The original state if compatible, or a new mapping with expanded
        classifier tensors. Neither the input tensors nor the model are mutated.

    Raises:
        ValueError: If anything besides a uniform 16-to-24 widening differs.
    """
    return _widen_projections(state, model.state_dict(), model.config.head_cls_channels)


def _widen_projections(
    state: dict[str, torch.Tensor], expected: dict[str, torch.Tensor], width: int
) -> dict[str, torch.Tensor]:
    if state.keys() != expected.keys() or any(not isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("Stage A handoff requires the exact detector state keys and tensors")
    if all(state[name].shape == target.shape for name, target in expected.items()):
        return state
    heads = {f"head{level}{suffix}" for level in (3, 4, 5) for suffix in ("", "_o2m")}
    if width != 24 or not all(
        f"{head}.cls_pred.weight" in expected for head in heads
    ):
        raise ValueError("Classifier widening requires a dual-head 24-channel detector")

    upgraded = state.copy()
    for name, target in expected.items():
        source = state[name]
        head, _, field = name.partition(".")
        if head in heads and field == "cls_pred.weight":
            if source.shape != (1, 16, 1, 1) or target.shape != (1, 24, 1, 1):
                raise ValueError(f"Invalid Stage A classifier projection: {name}")
            # Unequal shares sum to the old readout while giving the cloned
            # filters different backward multipliers on the very first step.
            first = source[:, :8]
            upgraded[name] = torch.cat((first * 0.625, source[:, 8:], first * 0.375), dim=1)
        elif head in heads and field.startswith("cls_stem.") and target.ndim:
            # Both convolution kernels and all per-channel BN vectors share
            # the first axis. Scalar num_batches_tracked passes through below.
            if target.shape[0] != 24 or source.shape != (16, *target.shape[1:]):
                raise ValueError(f"Invalid Stage A classifier stem: {name}")
            upgraded[name] = torch.cat((source, source[:8]), dim=0)
        elif source.shape != target.shape:
            raise ValueError(f"Incompatible Stage A tensor: {name}")
    return upgraded


@torch.no_grad()
def upgrade_perception_state(
    state: dict[str, torch.Tensor], model: RepBlazeDetector
) -> dict[str, torch.Tensor]:
    """Transfer a detector EMA while retaining freshly initialized perception towers.

    Args:
        state: Unfolded checkpoint weights and buffers.
        model: Destination detector with the requested training-only modules.

    Returns:
        The input mapping for a matching topology, or independent upgraded tensors.

    Raises:
        ValueError: If the state matches neither the destination nor its exact
            predecessor, including the predecessor's buffer dtypes.
    """
    if not isinstance(state, dict):
        raise ValueError("Expected a detector state dictionary")
    target = model.state_dict()
    if state.keys() == target.keys() and all(
        isinstance(value, torch.Tensor) and value.shape == target[name].shape
        for name, value in state.items()
    ):
        return state
    if model.config.perception_channels != 12:
        raise ValueError("Checkpoint does not match the detector state")

    with torch.device("meta"):
        schema = RepBlazeDetector(
            replace(model.config, perception_channels=0),
            with_aux_p2=model.aux_p2_head is not None,
            with_dual_o2m=model.head3_o2m is not None,
            teacher_channels=model.kd_adapters[0].out_features if model.kd_adapters else 0,
        ).state_dict()
    if state.keys() != schema.keys():
        raise ValueError("Expected the exact Stage A2 detector state keys")
    for name, expected in schema.items():
        value = state[name]
        if not isinstance(value, torch.Tensor) or value.shape != expected.shape or value.dtype != expected.dtype:
            raise ValueError(f"Incompatible Stage A2 tensor: {name}")

    upgraded = {name: value.detach().clone() for name, value in target.items()}
    for name, value in state.items():
        if name == "selector.weight":
            # The grouped selector already encodes the same channel-local permutation.
            continue
        # The classification logit is separate. Regression rows 0–18 span fields 1–19.
        upgraded[name].copy_(value[:19] if ".reg_pred." in name else value)
    return upgraded


def freeze_batch_norm_(model: nn.Module) -> None:
    """Stop all running-stat updates after each recursive training-mode change.

    Args:
        model: Detector with trainable affine parameters where permitted.
    """
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def _new_blocks(model: RepBlazeDetector, *, cold: bool = False) -> tuple[nn.Module, ...]:
    """List only blocks missing from the specified source topology."""
    heads = (model.head3, model.head4, model.head5,
             model.head3_o2m, model.head4_o2m, model.head5_o2m)
    inserted = (*model.stage3[4:], *(h.reg_stem[1] for h in heads if h is not None))
    if not cold:
        return inserted
    return (*inserted, *model.stage4[2:], *model.stage5[2:],
            *(h.cls_stem[1] for h in heads if h is not None))


def _widen_tensor(value: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """Duplicate producers and split their consumers, including square kernels."""
    if value.ndim in (2, 4) and shape[1] != value.shape[1]:
        extra = shape[1] - value.shape[1]
        copies = value[:, :extra]
        # Store the 3/8 share as a residual so both shares reconstruct the
        # original FP32 value exactly when folded before any gradient step.
        first = copies * 0.625
        value = torch.cat((first, value[:, extra:], copies - first), dim=1)
    if value.ndim and shape[0] != value.shape[0]:
        value = torch.cat((value, value[:shape[0] - value.shape[0]]), dim=0)
    if value.shape != shape:
        raise ValueError("Unsupported seed channel transformation")
    return value


@torch.no_grad()
def expand_seed_(
    model: RepBlazeDetector, source: dict[str, torch.Tensor], *, cold: bool = False
) -> None:
    """Expand an earlier detector EMA while preserving its FP32 function.

    Args:
        model: Unfolded destination with five C3 blocks and both dual towers.
        source: Original EMA state, including auxiliary and normalization tensors.
        cold: Whether the source is the narrower epoch-224 Stage A network.

    Raises:
        ValueError: If either topology or any source tensor is incompatible.
    """
    cfg = model.config
    if (cfg.stem_channels, cfg.c3_channels, cfg.stage3_depth, cfg.stage4_depth, cfg.stage5_depth,
            cfg.head_cls_depth, cfg.head_reg_depth, cfg.head_cls_channels, cfg.head_reg_channels,
            cfg.c4_channels, cfg.c5_channels, cfg.neck_channels) != (24, 40, 5, 3, 3, 2, 2, 32, 32, 64, 80, 48):
        raise ValueError("Expected the expanded Apex detector")
    # The 565k model already has all residual blocks. Preserve its complete
    # learned state, including near-collinear (but not equal) older channels.
    same_depth = not cold and "stage3.4.conv3.weight" in source
    seed = DetectorConfig.apex(neck_channels=40, profile=cfg.profile) if same_depth else DetectorConfig.apex_seed(
        stage4_depth=2 if cold else 3, stage5_depth=2 if cold else 3,
        head_cls_depth=1 if cold else 2, head_cls_channels=16 if cold else 24,
        profile=cfg.profile,
    )
    # Schema-only construction leaves the training random stream untouched.
    with torch.device("meta"):
        schema = RepBlazeDetector(
            seed, with_aux_p2=model.aux_p2_head is not None,
            teacher_channels=model.kd_adapters[0].out_features if model.kd_adapters else 0,
        ).state_dict()
    if source.keys() != schema.keys():
        raise ValueError("Unexpected keys in the detector seed")
    for name, expected in schema.items():
        value = source[name]
        if not isinstance(value, torch.Tensor) or value.shape != expected.shape or value.dtype != expected.dtype:
            raise ValueError(f"Incompatible seed tensor: {name}")

    blocks = () if same_depth else _new_blocks(model, cold=cold)
    if any(h is None for h in (model.head3_o2m, model.head4_o2m, model.head5_o2m)) or (
        not same_depth and len(blocks) != (15 if cold else 7)
    ):
        raise ValueError("Seed expansion requires both branches on every scale")
    prefixes = tuple(key + "." for key, layer in model.named_modules() if layer in blocks)
    targets = model.state_dict()
    expanded = {}
    for key, target in targets.items():
        if key.startswith(prefixes):
            continue
        name = key if same_depth else key.replace(".reg_stem.0.", ".reg_stem.")
        if cold:
            name = name.replace(".cls_stem.0.", ".cls_stem.")
        expanded[key] = _widen_tensor(source[name], target.shape)
    for key, value in expanded.items():
        targets[key].copy_(value)

    generator = torch.Generator(device="cpu").manual_seed(224)
    for block in blocks:
        for conv, bn in ((block.conv1, block.bn1), (block.conv3, block.bn3)):
            kernel = torch.empty(conv.weight.shape, device="cpu", dtype=torch.float32)
            nn.init.orthogonal_(kernel, generator=generator)
            conv.weight.copy_(kernel)
            bn.reset_running_stats()
            bn.weight.zero_()
            bn.bias.zero_()
        # Every insertion follows a ReLU, so the final ReLU is also an identity.
        shortcut = block.id_bn
        shortcut.reset_running_stats()
        shortcut.weight.fill_((1.0 + shortcut.eps) ** 0.5)
        shortcut.bias.zero_()
        shortcut.eval().requires_grad_(False)


def expand_epoch_224_(model: RepBlazeDetector, source: dict[str, torch.Tensor]) -> None:
    """Expand the 376,264-parameter Stage A EMA into the current detector.

    Args:
        model: Expanded dual-head detector.
        source: Unfolded epoch-224 EMA state.
    """
    expand_seed_(model, source, cold=True)


@torch.no_grad()
def activate_residuals_(model: RepBlazeDetector, *, cold: bool = False) -> None:
    """Open precisely the new branches after saving the exact reference.

    Args:
        model: Expanded student prior to its first optimizer step.
        cold: Include C4, C5 and classifier insertions for the Stage A seed.
    """
    for block in _new_blocks(model, cold=cold):
        block.bn1.weight.fill_(0.01)
        block.bn3.weight.fill_(0.01)


def _balanced_shares(combined: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Make an exact FP32 partition with a centered half-RMS perturbation."""
    # Work one row per input channel on CPU, independently of model layout.
    c = combined.detach().to(device="cpu", dtype=torch.float32).transpose(0, 1).contiguous()
    if combined.shape[0] == 1:
        first = 1.25 * c
    else:
        rows = c.flatten(1)
        half = rows.double() * 0.5
        noise = torch.randn(half.shape, generator=generator, dtype=torch.float64)
        # With cancellation, not every float is representable as a prescribed
        # pair of FP32 summands. Fix those entries at (c,0) or (0,c), then
        # redistribute the mean and energy over the remaining free coordinates.
        fixed = torch.zeros_like(rows, dtype=torch.bool)
        delta = torch.zeros_like(half)
        # Each unsuccessful pass fixes at least one coordinate in every
        # unfinished row. Finished rows remain unchanged on later passes.
        for _ in range(rows.shape[1] + 1):
            free = ~fixed
            count = free.sum(1, keepdim=True).clamp_min(1)
            center = -delta.sum(1, keepdim=True) / count
            direction = (noise - (noise * free).sum(1, keepdim=True) / count) * free
            energy = (half.square() * free).sum(1, keepdim=True) - count * center.square()
            scale = (energy.clamp_min(0) / direction.square().sum(1, keepdim=True).clamp_min(1e-30)).sqrt()
            proposal = torch.where(free, direction * scale + center, delta)
            left = (half + proposal).float()
            bad = left + (rows - left) != rows
            if not bad.any():
                break
            fixed |= bad
            delta[bad] = torch.copysign(half[bad].abs(), proposal[bad])
        else:
            raise ValueError("Could not reconstruct the original FP32 consumer split")
        first = left.view_as(c)
    second = c - first
    if not torch.isfinite(first).all() or not torch.equal(first + second, c):
        raise ValueError("Non-finite or inexact widened consumer")
    return first.transpose(0, 1), second.transpose(0, 1)


@torch.no_grad()
def break_clone_symmetry_(model: RepBlazeDetector, *, source_width: int) -> None:
    """Split outgoing weights only on axes duplicated by the current expansion.

    Args:
        model: Expanded network immediately after its identity snapshot.
        source_width: Incoming classifier width (16, 24 or 32). The 32-wide
            predecessor already learned its stem and classifier coordinates.

    Raises:
        ValueError: If the source width or expansion layout is incompatible.
    """
    if source_width not in (16, 24, 32) or model.config.neck_channels != 48:
        raise ValueError("Expected an Apex expansion from a supported predecessor")
    generator = torch.Generator(device="cpu").manual_seed(476)

    def split(layer: nn.Conv2d | nn.Linear, width: int) -> None:
        weight = layer.weight
        copies = weight.shape[1] - width
        if not 0 < copies <= width or weight.dtype != torch.float32:
            raise ValueError("Expected widened FP32 input channels")
        combined = weight[:, :copies] + weight[:, width:]
        left, right = _balanced_shares(combined, generator)
        weight[:, :copies].copy_(left)
        weight[:, width:].copy_(right)

    def split_block(block: nn.Module, width: int) -> None:
        split(block.conv3, width)
        split(block.conv1, width)

    neck = model.neck
    for projection in (neck.project5, neck.project4):
        split(projection, 40)
    for block in (neck.refine4, neck.refine3, neck.down3, neck.refine_out4, neck.down4, neck.refine_out5):
        split_block(block, 40)
    if model.kd_adapters is not None:
        for adapter in model.kd_adapters:
            split(adapter, 40)
    heads = (model.head3, model.head4, model.head5, model.head3_o2m, model.head4_o2m, model.head5_o2m)
    for head in heads:
        split_block(head.cls_stem[0], 40)
        split_block(head.reg_stem[0], 40)
    if source_width == 32:
        return
    for block in (model.stem[1], model.stem[2], model.stage3[0]):
        split_block(block, 16)
    if model.aux_p2_head is not None:
        split_block(model.aux_p2_head.stem, 16)
        split(model.aux_p2_head.pred, 16)
    for head in heads:
        if source_width == 24:
            # At width 16 the entire second block is new and already orthogonal.
            split_block(head.cls_stem[1], source_width)
        split(head.cls_pred, source_width)


def set_polish_batch_norm_(model: RepBlazeDetector, epoch: int) -> None:
    """Set statistics and affine trainability for a zero-based A2 epoch.

    Args:
        model: Student after the recursive training-mode change.
        epoch: Absolute epoch within the A2 schedule across all chunks.
    """
    blocks = _new_blocks(model, cold=True)
    fixed = {block.id_bn for block in blocks}
    if model.aux_p2_head is not None:
        fixed.update(model.aux_p2_head.modules())
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            live = layer not in fixed and epoch < 42
            layer.train(live).requires_grad_(live)


def configure_apex_layers_(model: RepBlazeDetector, stage: str) -> dict[int, float]:
    """Register the union of parameters trainable across the entire stage.

    Args:
        model: Unfolded detector with separate classification and regression.
        stage: Detector adaptation (a2) or protected perception training (b).

    Returns:
        Parameter identity to peak LR multiplier. BN phase changes keep group
        membership fixed so AdamW moments survive restarts and freezes.

    Raises:
        ValueError: If the stage or detector is incompatible.
    """
    if stage not in ("a2", "b") or not model.config.head_cls_channels:
        raise ValueError("Detector protection requires a decoupled A2 or B model")
    model.requires_grad_(False)
    freeze_batch_norm_(model)
    rates: dict[int, float] = {}

    def enable(module: nn.Module, multiplier: float) -> None:
        for parameter in module.parameters():
            parameter.requires_grad_(True)
            rates[id(parameter)] = multiplier

    if stage == "b" and model.perc_head is not None:
        enable(model.perc_head, 1.0)
        if model.perc_head_o2m is not None:
            enable(model.perc_head_o2m, 1.0)
        return rates

    polish = stage == "a2"
    inherited = 0.5
    if polish:
        if model.kd_adapters is not None:
            enable(model.kd_adapters, 1.0)
        enable(model.stem, 0.35)
        enable(model.stage3, inherited)
        enable(model.neck, 1.0)
        for layer in (model.stage4, model.stage5):
            enable(layer, 0.375)
    else:
        enable(model.neck, 0.1)
        enable(model.stage5, 0.1)
    for head in (model.head3, model.head4, model.head5,
                 model.head3_o2m, model.head4_o2m, model.head5_o2m):
        if head is None:
            continue
        if polish:
            enable(head.cls_stem, 1.0)
            enable(head.cls_pred, 1.0)
            head.log_box_scale.requires_grad_(True)
            rates[id(head.log_box_scale)] = inherited
        enable(head.reg_stem, inherited if polish else 1.0)
        enable(head.reg_pred, inherited if polish else 1.0)
    if polish:
        for block in _new_blocks(model):
            enable(block, 1.0)
    fixed = {block.id_bn for block in _new_blocks(model, cold=True)} if polish else set(model.modules())
    for layer in fixed:
        if isinstance(layer, nn.BatchNorm2d):
            layer.requires_grad_(False)
            for param in layer.parameters():
                rates.pop(id(param), None)
    return rates


def frozen_projection_slice(stage: str) -> slice:
    """Find the regression rows held fixed, excluding the separate logit.

    Args:
        stage: Precision polish (a2) or protected perception training (b).

    Returns:
        Slice of projection rows corresponding to fields 20–31 or 1–19.
    """
    return slice(19, None) if stage == "a2" else slice(None, 19)


def _projections(model: nn.Module) -> list[nn.Parameter]:
    return [param for key, param in model.named_parameters() if param.requires_grad and ".reg_pred." in key]


@torch.no_grad()
def mask_projection_gradients_(model: nn.Module, stage: str) -> None:
    """Exclude fixed rows before clipping the global gradient norm.

    Args:
        model: Detector after backward.
        stage: Precision polish (a2) or protected perception training (b).
    """
    fixed = frozen_projection_slice(stage)
    for param in _projections(model):
        if param.grad is not None:
            param.grad[fixed].zero_()


def protect_projection_rows_(
    optimizer: torch.optim.Optimizer, model: nn.Module, stage: str
) -> None:
    """Restore frozen parameter rows exactly, including decoupled weight decay.

    Args:
        optimizer: AdamW instance responsible for both weights and biases.
        model: Detector whose compact projection spans two groups of fields.
        stage: Precision polish (a2) or protected perception training (b).
    """
    # A zero gradient alone would still apply weight decay. Use reusable views
    # and snapshots so a resumed model can load its weights after registration.
    fixed = frozen_projection_slice(stage)
    rows = [param.detach()[fixed] for param in _projections(model)]
    if not rows:
        return
    saved = [torch.empty_like(row) for row in rows]

    def snapshot(opt: torch.optim.Optimizer, args: tuple, kwargs: dict) -> None:
        torch._foreach_copy_(saved, rows)

    def restore(opt: torch.optim.Optimizer, args: tuple, kwargs: dict) -> None:
        torch._foreach_copy_(rows, saved)

    optimizer.register_step_pre_hook(snapshot)
    optimizer.register_step_post_hook(restore)


def consistency_loss(
    student: TrainForwardOutput,
    anchor: TrainForwardOutput,
    selection: torch.Tensor,
    valid: torch.Tensor,
    tiny_halo: torch.Tensor,
    stage: str,
) -> torch.Tensor:
    """Anchor both student branches to the frozen incoming EMA on WIDER only.

    Args:
        student: Full mixed-batch student predictions.
        anchor: Frozen reference predictions for the WIDER subset.
        selection: Batch indices of WIDER images in reference order.
        valid: Non-ignored WIDER cells in flattened pyramid order.
        tiny_halo: Four nearest candidate cells per tiny face and level.
        stage: Precision polish (a2) uses tiny logits, b uses detector fields.

    Returns:
        FP32 smooth L1 error averaged over eligible cells and both branches.
    """
    mask = valid & tiny_halo if stage == "a2" else valid
    fields = 1 if stage == "a2" else 20
    total = torch.zeros((), dtype=torch.float32, device=mask.device)
    mass = torch.zeros_like(total)
    for live, ref in ((student.heads_o2m, anchor.heads_o2m),
                      (student.heads_o2o, anchor.heads_o2o)):
        if live is None or ref is None:
            continue
        offset = 0
        for prediction, frozen in zip(live, ref):
            height, width = prediction.shape[-2:]
            count = height * width
            weights = mask[:, offset:offset + count].reshape(-1, height, width).float()
            offset += count
            target = frozen[:, :fields].detach().float()
            current = prediction[:, :fields].index_select(0, selection).float()
            delta = functional.smooth_l1_loss(current, target, reduction="none")
            error = delta[:, 0]
            if stage == "b":
                # Keep gradients on both background and high-scoring faces.
                weights = weights * (1.0 + 9.0 * target[:, 0].sigmoid())
                error = error + delta[:, 1:].mean(dim=1)
            total = total + (error * weights).sum()
            mass = mass + weights.sum()
    return total / mass.clamp_min(1.0)
