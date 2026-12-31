"""Omni-32 training, precision polish and detector-protected perception training."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
import torch.nn as nn
from blazeface.compile import compile_detector
from blazeface.config import DetectorConfig, QualityCalibration
from blazeface.integrations import export_huggingface_bundle
from blazeface.types import CompileTarget, HeadProfile, PrecisionMode
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler, WeightedRandomSampler
from workloads.detection import RepBlazeDetector, TrainForwardOutput
from workloads.evaluation import evaluate_session_on_aflw2000, evaluate_session_on_widerface
from workloads.training import calibration
from workloads.training.averaging import ModelEma
from workloads.training.dataset import (
    Pose300wLpDataset,
    WflwBlurDataset,
    WiderFaceLandmarkDataset,
    omni_collate,
)
from workloads.training.distillation import (
    SCRFD_PYRAMID_CHANNELS,
    ScaleBalancedDistillationLoss,
    ScrfdPyramidTeacher,
)
from workloads.training.losses import DetectionAssignments, TinyAwareDetectionLoss
from workloads.training.partition import calibration_holdout
from workloads.training.protection import (
    activate_residuals_,
    break_clone_symmetry_,
    configure_apex_layers_,
    consistency_loss,
    epoch_224_checkpoint,
    expand_epoch_224_,
    expand_seed_,
    freeze_batch_norm_,
    mask_projection_gradients_,
    protect_projection_rows_,
    set_polish_batch_norm_,
    upgrade_perception_state,
)

__all__: tuple[str, ...] = (
    "ModelEma",
    "TrainConfig",
    "build_param_groups",
    "select_training_device",
    "train_detector",
)

LOGGER = logging.getLogger("blazeface.trainer")
_CURRICULUM = "apex_620k_e2"


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Hyperparameters, dataset and teacher paths for the Omni-32 curriculum.

    Attributes:
        dataset_root: Root directory containing `train/label.txt` and `val/images`.
        ground_truth_dir: Directory containing `wider_{face,easy,medium,hard}_val.mat`.
        output_dir: Directory for checkpoints, `metrics.jsonl`, and exported Hub bundle.
        stage: Detection (`a`), precision polish (`a2`) or perception (`b`).
        profile: Output channel profile (`"omni"` 32ch or `"core"` 16ch).
        scrfd_onnx_path: Optional path to `scrfd_10g_bnkps.onnx` teacher for sparse KD.
        pose_300w_lp_json: Optional path to `train_300W_LP.json` for Stage B 3D head pose.
        pose_300w_lp_dir: Optional directory containing `300W_LP` training JPEGs.
        wflw_list_txt: Optional path to WFLW 98-pt + blur annotation text file.
        wflw_images_dir: Optional directory containing `WFLW_images/` (deduplicated vs WIDER val).
        aflw2000_json: Optional strictly held-out `val_AFLW2000.json` for evaluation ONLY.
        aflw2000_dir: Optional directory of held-out `AFLW2000` JPEGs for evaluation ONLY.
        input_size: Square 32-aligned training resolution (`640`).
        epochs: Total stage horizon, defaulting to 54 during Apex precision polish.
        batch_size: Per-step mini-batch size (`64` on cloud GPU, `8..32` locally).
        num_workers: DataLoader worker processes (`4`).
        lr: Peak learning rate after warmup.
        weight_decay: Decoupled weight decay on convolution/linear weights (`5e-4`).
        warmup_epochs: Linear LR and geometric quality warmup epochs (`5`).
        close_mosaic_epochs: Final epochs with Mosaic disabled (`30`).
        mosaic_prob: Initial `2x2` Mosaic probability (`0.25`).
        o2o_neck_grad_scale: Gradient scale from `head_o2o` into neck (`0.0` = detached).
        eval_interval: Epoch interval for validation (`10`).
        eval_subset_images: Validation subset cap during intermediate epochs (`400`, `0` = full).
        max_steps: Optional global step cap for micro-loop verification (`0` = disabled).
        stop_at_epoch: Optional chunk stop epoch `< epochs` preserving full LR horizon.
        max_wider_samples: Optional training subset cap for fast local micro-loop checks.
        device: Explicit device string (`"auto"`, `"mps"`, `"cuda"`, or `"cpu"`).
        resume_from: Optional checkpoint path to resume weights/EMA/optimizer.
        reset_optimizer: Reset optimizer and step schedule on a stage transition.
        tier: Shared Nano or decoupled Apex architecture.
        disable_kd_anneal: Preserve full teacher strength when distillation is active.
    """

    dataset_root: str
    ground_truth_dir: str
    output_dir: str
    stage: str = "a"
    profile: str = "omni"
    scrfd_onnx_path: str = ""
    pose_300w_lp_json: str = ""
    pose_300w_lp_dir: str = ""
    wflw_list_txt: str = ""
    wflw_images_dir: str = ""
    aflw2000_json: str = ""
    aflw2000_dir: str = ""
    input_size: int = 640
    epochs: int | None = None
    batch_size: int = 32
    num_workers: int = 4
    lr: float | None = None
    weight_decay: float = 5e-4
    warmup_epochs: int = 5
    close_mosaic_epochs: int = 30
    mosaic_prob: float = 0.25
    o2o_neck_grad_scale: float = 0.0
    eval_interval: int = 10
    eval_subset_images: int = 400
    max_steps: int = 0
    stop_at_epoch: int = 0
    max_wider_samples: int = 0
    device: str = "auto"
    resume_from: str = ""
    reset_optimizer: bool = False
    tier: str = "nano"
    disable_kd_anneal: bool = False

    def __post_init__(self) -> None:
        if self.tier not in ("nano", "apex"):
            raise ValueError("tier must be nano or apex")
        stage = self.stage.lower()
        if stage not in ("a", "a2", "b"):
            raise ValueError("stage must be a, a2 or b")
        object.__setattr__(self, "stage", stage)
        if stage == "a2" and self.tier != "apex":
            raise ValueError("Precision polish requires Apex")
        if stage in ("a2", "b"):
            if self.tier == "apex" and self.profile.lower() != "omni":
                raise ValueError("Protected Apex training requires Omni-32")
            object.__setattr__(self, "disable_kd_anneal", True)
        if stage == "a2":
            object.__setattr__(self, "mosaic_prob", 0.0)
            object.__setattr__(self, "warmup_epochs", 3)
        if self.epochs is None:
            default_epochs = {"a": 224 if self.tier == "apex" else 200, "a2": 54,
                              "b": 60 if self.tier == "apex" else 200}
            object.__setattr__(self, "epochs", default_epochs[stage])
        if self.lr is None:
            stage_b_lr = 2e-3 if self.tier == "apex" else 1e-3
            object.__setattr__(self, "lr", {"a": 2.5e-3, "a2": 4.5e-4, "b": stage_b_lr}[stage])


def select_training_device(requested: str = "auto") -> torch.device:
    """Resolve the optimal available PyTorch training accelerator.

    Args:
        requested: `"auto"`, `"cuda"`, `"mps"`, or `"cpu"`.

    Returns:
        Selected `torch.device`.
    """
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, object]]:
    """Partition ALL trainable parameters (`Conv2d`, `Linear`, `BN`, biases) without omission.

    Args:
        model: Trainable PyTorch module.
        weight_decay: Weight decay applied to 2D/4D projection weights (`0.0` on norms/biases).

    Returns:
        Two-element parameter group list covering 100% of `requires_grad` parameters.
    """
    norm_param_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
            for p in module.parameters(recurse=False):
                norm_param_ids.add(id(p))

    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if id(p) in norm_param_ids or name.endswith(".bias") or p.ndim < 2:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def _aligned_tensor(tensor: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
    """Match the parameter's exact layout without copying aligned tensors."""
    if (tensor.stride() == param.stride() and tensor.dtype == param.dtype
            and tensor.device == param.device):
        return tensor
    target_cl = (
        param.ndim == 4
        and param.is_contiguous(memory_format=torch.channels_last)
        and not param.is_contiguous()
    )
    tensor = tensor.to(param)
    tensor = tensor.contiguous(memory_format=torch.channels_last) if target_cl else tensor.contiguous()
    # Singleton dimensions (e.g. 1x1 kernels) can pass both contiguity checks.
    if tensor.stride() != param.stride():
        return torch.empty_strided(
            param.shape, param.stride(), dtype=param.dtype, device=param.device
        ).copy_(tensor)
    return tensor


@torch.no_grad()
def _align_optimizer_layouts_(optimizer: torch.optim.Optimizer) -> None:
    """Align gradients and Adam moments for fused updates after resume."""
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.grad is not None:
                param.grad = _aligned_tensor(param.grad, param)
            state = optimizer.state.get(param)
            if not state:
                continue
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                tensor = state.get(key)
                if isinstance(tensor, torch.Tensor) and tensor.shape == param.shape:
                    state[key] = _aligned_tensor(tensor, param)


def _build_optimizer(
    model: RepBlazeDetector, cfg: TrainConfig, device: torch.device
) -> torch.optim.AdamW:
    """Keep Stage A and Nano checkpoint order and isolate Apex motion by field."""
    protected = cfg.tier == "apex" and cfg.stage in ("a2", "b")
    rates = configure_apex_layers_(model, cfg.stage) if protected else {}
    groups = build_param_groups(model, cfg.weight_decay)
    pred_params: list[nn.Parameter] = []
    backbone_lr_scale = 0.2 if cfg.stage == "b" else 1.0
    if cfg.stage == "b" and not protected and model.config.profile == HeadProfile.OMNI:
        for head in (model.head3, model.head4, model.head5,
                     model.head3_o2m, model.head4_o2m, model.head5_o2m):
            if head is not None:
                pred_params.extend(p for p in head.pred.parameters() if p.requires_grad)
    pred_ids = {id(p) for p in pred_params}
    split_groups = []
    for group in groups:
        buckets: dict[float, list[nn.Parameter]] = {}
        for param in group["params"]:
            scale = rates.get(id(param), 1.0 if id(param) in pred_ids else backbone_lr_scale)
            buckets.setdefault(scale, []).append(param)
        for scale, params in buckets.items():
            split_groups.append(dict(group, params=params, lr=cfg.lr * scale, lr_scale=scale))

    try:
        optimizer = torch.optim.AdamW(
            split_groups, lr=cfg.lr, fused=True if device.type == "cuda" else None
        )
    except (TypeError, RuntimeError):
        optimizer = torch.optim.AdamW(split_groups, lr=cfg.lr)

    optimizer.register_step_pre_hook(lambda opt, args, kwargs: _align_optimizer_layouts_(opt))
    if protected:
        protect_projection_rows_(optimizer, model, cfg.stage)
    if pred_params:
        core_rows = 20
        # Hooks run only when GradScaler invokes step. Fused AdamW receives
        # found_inf on device and can skip internally, without a host read.
        previous: list[torch.Tensor] = []

        def snapshot(opt: torch.optim.Optimizer, args: tuple, kwargs: dict) -> None:
            previous[:] = [param.detach()[:core_rows].clone() for param in pred_params]

        @torch.no_grad()
        def blend(opt: torch.optim.Optimizer, args: tuple, kwargs: dict) -> None:
            found_inf = getattr(opt, "found_inf", None)
            weight = 1.0 - backbone_lr_scale
            if found_inf is not None:
                weight = found_inf.eq(0).float() * weight
            for param, old in zip(pred_params, previous):
                param[:core_rows].lerp_(old, weight)
            previous.clear()

        optimizer.register_step_pre_hook(snapshot)
        optimizer.register_step_post_hook(blend)
    return optimizer


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _atomic_torch_save(payload: dict[str, object], target_path: Path) -> None:
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(target_path)


def _dataloader_worker_init(_worker_id: int) -> None:
    """Prevent forked OpenMP thread over-subscription across DataLoader worker processes."""
    torch.set_num_threads(1)


def _build_training_loader(
    cfg: TrainConfig,
    device: torch.device,
) -> tuple[
    WiderFaceLandmarkDataset,
    DataLoader[object],
    dict[str, int],
    list[Path],
]:
    data_root = Path(cfg.dataset_root)
    is_stage_b = cfg.stage.lower() == "b"
    max_w = cfg.max_wider_samples if cfg.max_wider_samples > 0 else None

    protected = cfg.tier == "apex" and cfg.stage in ("a2", "b")
    if protected:
        calibration.validate_train_paths(
            data_root / "train" / "images", data_root / "train" / "label.txt"
        )
    wider_ds = WiderFaceLandmarkDataset(
        data_root / "train" / "label.txt",
        images_dir=data_root / "train" / "images",
        input_size=cfg.input_size,
        augment=True,
        native_augmentation=cfg.stage == "a2",
        mosaic_prob=cfg.mosaic_prob if not is_stage_b else min(0.15, cfg.mosaic_prob),
        stage_b_perception_aug=is_stage_b,
        return_metadata=True,
        uint8_output=True,
        max_samples=max_w,
    )
    if cfg.stage == "a2":
        wider_ds.set_zoom_out_enabled(False)
    if protected and len(wider_ds) >= 512:
        held_out = calibration_holdout(wider_ds.samples)
        wider_ds.calibration_paths = held_out
        wider_ds.samples = [s for s in wider_ds.samples if s.image_path not in held_out]
    source_counts: dict[str, int] = {"wider_train": len(wider_ds)}
    if protected and isinstance(wider_ds.calibration_paths, frozenset):
        source_counts["wider_calibration"] = len(wider_ds.calibration_paths)
    datasets_list: list[torch.utils.data.Dataset[object]] = [wider_ds]
    pose_weights: list[float] = []
    train_image_paths: list[Path] = [s.image_path for s in wider_ds.samples]

    if is_stage_b:
        if cfg.pose_300w_lp_json and cfg.pose_300w_lp_dir:
            p_json = Path(cfg.pose_300w_lp_json)
            p_dir = Path(cfg.pose_300w_lp_dir)
            if p_json.is_file() and p_dir.is_dir():
                pose_ds = Pose300wLpDataset(
                    p_json,
                    p_dir,
                    input_size=cfg.input_size,
                    augment=True,
                    uint8_output=True,
                    max_samples=max_w,
                )
                if len(pose_ds) > 0:
                    datasets_list.append(pose_ds)
                    pose_weights = pose_ds.sample_weights() if cfg.tier == "apex" else [1.0] * len(pose_ds)
                    source_counts["pose_300w_lp"] = len(pose_ds)
                    train_image_paths.extend(rec[0] for rec in pose_ds.records)

        if cfg.wflw_list_txt and cfg.wflw_images_dir:
            w_txt = Path(cfg.wflw_list_txt)
            w_dir = Path(cfg.wflw_images_dir)
            if w_txt.is_file() and w_dir.is_dir():
                wflw_ds = WflwBlurDataset(
                    w_txt,
                    w_dir,
                    wider_val_images_dir=data_root / "val" / "images",
                    input_size=cfg.input_size,
                    augment=True,
                    uint8_output=True,
                    max_samples=max_w,
                )
                source_counts["wflw_removed_val_duplicates"] = wflw_ds.removed_duplicates
                if len(wflw_ds) > 0:
                    datasets_list.append(wflw_ds)
                    source_counts["wflw_blur"] = len(wflw_ds)
                    train_image_paths.extend(rec[0] for rec in wflw_ds.records)

    if is_stage_b and cfg.tier == "apex" and cfg.max_steps == 0:
        if not source_counts["wider_train"] or not source_counts.get("pose_300w_lp"):
            raise ValueError("Full Apex Stage B requires WIDER train and 300W-LP pose samples")
        if (cfg.wflw_list_txt or cfg.wflw_images_dir) and not source_counts.get("wflw_blur"):
            raise ValueError("Configured WFLW must supply deduplicated training samples")
    use_pin = device.type == "cuda"
    eff_batch = min(cfg.batch_size, max(1, sum(len(d) for d in datasets_list)))
    w_init = _dataloader_worker_init if cfg.num_workers > 0 else None
    prefetch = 4 if cfg.num_workers > 0 else None
    if len(datasets_list) == 1:
        sampler = None
        if cfg.stage == "a2":
            sampler = RandomSampler(wider_ds, generator=torch.Generator())
        if cfg.stage.lower() == "a" and cfg.max_wider_samples == 0:
            sampler = WeightedRandomSampler(wider_ds.sample_weights(), len(wider_ds), replacement=True)
        loader: DataLoader[object] = DataLoader(
            wider_ds,
            batch_size=eff_batch,
            sampler=sampler,
            shuffle=sampler is None,
            num_workers=cfg.num_workers,
            collate_fn=omni_collate,
            pin_memory=use_pin,
            persistent_workers=(cfg.num_workers > 0),
            worker_init_fn=w_init,
            prefetch_factor=prefetch,
            drop_last=(len(wider_ds) >= eff_batch),
        )
    else:
        concat_ds: ConcatDataset[object] = ConcatDataset(datasets_list)
        # The sampler normalizes over present sources. Reserve WFLW's share
        # for WIDER when only the two mandatory Apex sources are available.
        n_wider, n_wflw = len(wider_ds), source_counts.get("wflw_blur", 0)
        if is_stage_b and cfg.tier == "apex":
            wider_mass = 0.175 if n_wflw else 0.35
            sample_weights = [wider_mass / n_wider] * n_wider if n_wider else []
            pose_mass, wflw_mass = 0.65, 0.175
            draws_per_image = 1.80
        else:
            sample_weights = [1.0] * n_wider
            pose_mass, wflw_mass = (25 / 55) * n_wider, (20 / 55) * n_wider
            draws_per_image = 1.35
        if pose_weights:
            factor = pose_mass / sum(pose_weights)
            sample_weights.extend(w * factor for w in pose_weights)
        if n_wflw:
            sample_weights.extend([wflw_mass / n_wflw] * n_wflw)
        num_draws = max(eff_batch, int(round(draws_per_image * n_wider)))
        sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.double),
            num_samples=num_draws,
            replacement=True,
        )
        loader = DataLoader(
            concat_ds,
            batch_size=eff_batch,
            sampler=sampler,
            num_workers=cfg.num_workers,
            collate_fn=omni_collate,
            pin_memory=use_pin,
            persistent_workers=(cfg.num_workers > 0),
            worker_init_fn=w_init,
            prefetch_factor=prefetch,
            drop_last=True,
        )
    return wider_ds, loader, source_counts, train_image_paths


def _verify_heldout_aflw2000_disjoint(
    cfg: TrainConfig,
    train_image_paths: list[Path] | None = None,
) -> None:
    """Enforce bidirectional path containment and byte-digest disjointness vs `AFLW2000-3D`."""
    if cfg.aflw2000_json:
        aflw_json_p = Path(cfg.aflw2000_json).resolve()
        for tr_meta in (cfg.pose_300w_lp_json, cfg.wflw_list_txt):
            if tr_meta and Path(tr_meta).resolve() == aflw_json_p:
                raise ValueError("SECURITY GATE: AFLW2000-3D JSON must never be used for training")

    if not cfg.aflw2000_dir:
        return
    aflw_p = Path(cfg.aflw2000_dir).resolve()
    for tr_path in (cfg.dataset_root, cfg.pose_300w_lp_dir, cfg.wflw_images_dir):
        if not tr_path:
            continue
        tr_p = Path(tr_path).resolve()
        if aflw_p == tr_p or aflw_p.is_relative_to(tr_p) or tr_p.is_relative_to(aflw_p):
            raise ValueError(
                f"SECURITY GATE: AFLW2000-3D ({aflw_p}) overlaps training directory ({tr_p})"
            )

    if train_image_paths and aflw_p.is_dir():
        aflw_by_size: dict[int, set[str]] = {}
        for img_p in aflw_p.rglob("*"):
            if not img_p.is_file() or img_p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            sz = img_p.stat().st_size
            aflw_by_size.setdefault(sz, set()).add(hashlib.sha256(img_p.read_bytes()).hexdigest())
        if aflw_by_size:
            for tr_img in train_image_paths:
                try:
                    st_sz = tr_img.stat().st_size
                except OSError:
                    continue
                bucket = aflw_by_size.get(st_sz)
                if bucket is not None:
                    tr_sha = hashlib.sha256(tr_img.read_bytes()).hexdigest()
                    if tr_sha in bucket:
                        raise ValueError(
                            f"SECURITY GATE: Held-out AFLW2000-3D image leaked into training: {tr_img}"
                        )


def _update_wider_augmentation(
    dataset: WiderFaceLandmarkDataset, cfg: TrainConfig, epoch: int
) -> None:
    """Apply the full stage schedule before workers start fetching this epoch."""
    if cfg.stage == "a2":
        dataset.set_mosaic_prob(0.0)
        dataset.set_zoom_out_enabled(False)
        dataset.set_native_epoch(epoch)
        return
    remaining = cfg.epochs - epoch
    if remaining <= cfg.close_mosaic_epochs:
        dataset.set_mosaic_prob(0.0)
        if remaining <= 15:
            dataset.set_zoom_out_enabled(False)


def _polish_schedule(epoch: int, step: int, steps: int, peak: float) -> tuple[float, float]:
    """Warm the widened channels and decay continuously through native settling."""
    if epoch < 3:
        rate = peak * (0.1 + 0.9 * (epoch * steps + step) / (3 * steps - 1))
    elif epoch < 27:
        rate = peak
    else:
        # Endpoints scale with the configured peak. At 4.5e-4 the successive
        # three cosine tails end at 1.2e-4, 6e-5 and 1.5e-5.
        if epoch < 36:
            start, length, high, low = 27, 9, 1.0, 4 / 15
        elif epoch < 42:
            start, length, high, low = 36, 6, 4 / 15, 2 / 15
        else:
            start, length, high, low = 42, 12, 2 / 15, 1 / 30
        fraction = min(1.0, ((epoch - start) * steps + step) / (length * steps - 1))
        rate = peak * (low + (high - low) * 0.5 * (1.0 + math.cos(math.pi * fraction)))
    return rate, 0.5 * rate


def _photometric(
    images: torch.Tensor, stage: str, epoch: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Jitter device batches with an independent per-epoch A2 random stream."""
    if stage == "a2" and epoch >= 36:
        return images
    probability, contrast, shift = (0.20, 0.05, 0.025) if stage == "a2" else (0.50, 0.25, 0.10)
    shape = (images.shape[0], 1, 1, 1)
    apply = torch.rand(shape, device=images.device, generator=generator) < probability
    alpha = 1.0 - contrast + 2 * contrast * torch.rand(shape, device=images.device, generator=generator)
    beta = -shift + 2 * shift * torch.rand(shape, device=images.device, generator=generator)
    images = torch.where(apply, torch.clamp(images * alpha + beta, 0.0, 1.0), images)
    if stage == "b":
        gamma_gate, exponent, luma_gate, amount = torch.rand(
            (4, *shape), device=images.device, generator=generator
        ).unbind()
        gamma = 0.75 + 0.55 * exponent
        images = torch.where(gamma_gate < 0.40, images.clamp(1e-4, 1.0).pow(gamma), images)
        blend = (0.5 * amount).masked_fill(luma_gate >= 0.20, 0.0)
        images = torch.lerp(images, images.mean(dim=1, keepdim=True), blend)
    return images


def _student_forward(
    model: RepBlazeDetector, cfg: TrainConfig, device: torch.device, steps_per_epoch: int
) -> Callable[[torch.Tensor], TrainForwardOutput]:
    """Compile only the bound training call, keeping the original module for EMA and export."""
    eager = model.forward_train_full
    if device.type != "cuda" or cfg.max_steps != 0 or steps_per_epoch < 50:
        return eager
    try:
        compiled = torch.compile(eager, dynamic=False)
    except Exception:
        LOGGER.warning("Student compilation unavailable, using eager forward", exc_info=True)
        return eager

    # A lazy failure after a graph break can already have updated BatchNorm.
    # Reuse small device-side snapshots grouped by dtype for fused copies.
    groups: dict[torch.dtype, list[torch.Tensor]] = {}
    for buffer in model.buffers():
        groups.setdefault(buffer.dtype, []).append(buffer)
    snapshots = [(group, [torch.empty_like(t) for t in group]) for group in groups.values()]

    def forward(images: torch.Tensor) -> TrainForwardOutput:
        nonlocal compiled
        if compiled is not None:
            for current, saved in snapshots:
                torch._foreach_copy_(saved, current)
            try:
                return compiled(images)
            except Exception:
                compiled = None
                for current, saved in snapshots:
                    torch._foreach_copy_(current, saved)
                snapshots.clear()
                LOGGER.warning("Student graph failed, switching to eager forward", exc_info=True)
        return eager(images)

    return forward


def _is_polish_seed(ckpt: dict, cfg: TrainConfig) -> bool:
    """Accept completed train-calibrated predecessors as expansion seeds only."""
    config = ckpt.get("config", {})
    epoch, offset = ckpt.get("epoch"), ckpt.get("assign_epoch_offset")
    params, marker = ckpt.get("deploy_params"), ckpt.get("curriculum")
    names = ckpt.get("calibration_images")
    original = epoch == 72 and "curriculum" not in ckpt and offset == 224
    square = epoch == 108 and marker == "square_crop" and offset in (224, 296)
    expanded = (
        params == 565_472 and marker == "apex_565k_d3b" and epoch == 72
        and ckpt.get("stage_a2_epochs", 72) == 72 and offset in (224, 296, 332, 404)
        and all(type(ckpt.get(k)) is int and ckpt[k] > 0 for k in ("global_step", "ema_updates"))
        and bool(ckpt.get("model")) and isinstance(names, list) and len(names) == 2560
        and all(isinstance(n, str) and n for n in names) and len(set(names)) == 2560
    )
    return (
        cfg.stage == "a2" and cfg.tier == "apex" and cfg.epochs == 54
        and ckpt.get("stage") == "a2" and ckpt.get("profile") == "omni"
        and config.get("tier") == "apex" and config.get("epochs") == epoch
        and not config.get("max_steps") and not config.get("max_wider_samples")
        and type(epoch) is int and (expanded or (params == 493_600 and (original or square)))
        and bool(ckpt.get("ema")) and bool(ckpt.get("anchor_ema")) and "ema_updates" in ckpt
        and ckpt.get("quality_calibration_source") == "wider_train"
        and QualityCalibration.from_metadata(ckpt.get("quality_calibration")).flags == 7
    )


@dataclass(frozen=True, slots=True)
class _Progress:
    """Absolute schedule position and immutable reference at a chunk boundary."""

    anchor: RepBlazeDetector | None = None
    epoch: int = 0
    assign_epoch_offset: int = 0
    global_step: int = 0
    best_subset_hard_ap: float = -1.0
    best_full_hard_ap: float = -1.0
    best_subset_score: float = -1.0
    best_full_score: float = -1.0


def _restore_checkpoint(
    ckpt: dict | None, cfg: TrainConfig, model: RepBlazeDetector, ema: ModelEma,
    optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler, steps_per_epoch: int,
) -> _Progress:
    """Restore validated state, separating EMA warm starts from exact resumes."""
    if ckpt is None:
        return _Progress()
    protected = cfg.tier == "apex" and cfg.stage in ("a2", "b")
    transition = (ckpt["stage"] != cfg.stage if protected else cfg.stage == "b" and cfg.reset_optimizer)
    warm_seed = _is_polish_seed(ckpt, cfg)
    if cfg.stage == "a2" and (transition or warm_seed):
        if warm_seed:
            expand_seed_(model, ckpt["ema"])
        else:
            expand_epoch_224_(model, ckpt["ema"])
        # Snapshot the exact widened function before opening only new branches.
        anchor = copy.deepcopy(model).eval().requires_grad_(False)
        source_width = (32 if ckpt["deploy_params"] == 565_472 else 24) if warm_seed else 16
        break_clone_symmetry_(model, source_width=source_width)
        if source_width != 32:
            activate_residuals_(model, cold=not warm_seed)
        ema.ema.load_state_dict(model.state_dict(), strict=True)
        ema.updates = 0
        offset = int(ckpt.get("assign_epoch_offset", 0)) + int(ckpt["epoch"]) if warm_seed else 224
        return _Progress(anchor=anchor, assign_epoch_offset=offset)

    def restore(module: RepBlazeDetector, key: str) -> None:
        state = ckpt[key]
        if protected and cfg.stage == "b":
            # Never pair fresh towers with a resumed optimizer or EMA clock.
            if not transition and key != "anchor_ema" and "perc_head.pred.weight" not in state:
                raise ValueError(f"Stage B resume requires trained perception weights in {key}")
            state = upgrade_perception_state(state, module)
        module.load_state_dict(state, strict=protected)

    restore(model, "ema" if transition else "model")
    restore(ema.ema, "ema")
    ema.updates = int(ckpt.get("ema_updates", max(1, int(ckpt.get("epoch", 1)) * steps_per_epoch)))
    if transition:
        ema.updates = 0
    anchor = None
    if protected:
        anchor = copy.deepcopy(ema.ema).eval().requires_grad_(False)
        if not transition:
            restore(anchor, "anchor_ema")
    offset = int(ckpt.get("assign_epoch_offset", 0))
    if transition:
        return _Progress(anchor=anchor, assign_epoch_offset=offset + int(ckpt["epoch"]))
    if cfg.reset_optimizer:
        return _Progress(anchor=anchor)

    if "optimizer" in ckpt:
        saved = ckpt["optimizer"]
        for old, new in zip(saved["param_groups"], optimizer.param_groups, strict=True):
            for key in ("fused", "foreach", "capturable", "lr_scale"):
                old[key] = new.get(key)
        optimizer.load_state_dict(saved)
        _align_optimizer_layouts_(optimizer)
    if scaler.is_enabled() and ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])
    subset = float(ckpt.get("best_subset_hard_ap", -1.0))
    full = float(ckpt.get("best_full_hard_ap", -1.0))
    return _Progress(
        anchor=anchor, epoch=int(ckpt.get("epoch", 0)), assign_epoch_offset=offset,
        global_step=int(ckpt.get("global_step", 0)), best_subset_hard_ap=subset, best_full_hard_ap=full,
        best_subset_score=float(ckpt.get("best_subset_score", subset)),
        best_full_score=float(ckpt.get("best_full_score", full)),
    )


def train_detector(cfg: TrainConfig) -> dict[str, object]:
    """Execute a curriculum stage and export its calibrated EMA where applicable.

    Args:
        cfg: Validated `TrainConfig`.

    Returns:
        Summary dictionary of losses, per-channel gradient coverage, WIDER AP, and pose MAE.
    """
    _verify_heldout_aflw2000_disjoint(cfg)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_log = out_dir / "metrics.jsonl"

    device = select_training_device(cfg.device)
    head_profile = HeadProfile(cfg.profile.lower())
    factory = DetectorConfig.nano
    if cfg.tier == "apex":
        factory = {"a": DetectorConfig.apex_seed, "a2": DetectorConfig.apex,
                   "b": DetectorConfig.apex_perception}[cfg.stage]
    det_cfg = factory(
        input_height=cfg.input_size,
        input_width=cfg.input_size,
        profile=head_profile,
        target=CompileTarget.ONNX_CPU,
        precision=PrecisionMode.FP16,
    )

    if cfg.tier == "apex" and cfg.stage == "a":
        det_cfg = replace(det_cfg, stage4_depth=2, stage5_depth=2, head_cls_depth=1,
                          head_cls_channels=16)
    protected = cfg.tier == "apex" and cfg.stage in ("a2", "b")
    resume = cfg.resume_from
    if protected and not resume:
        prior = "a" if cfg.stage == "a2" else "a2"
        resume = str(out_dir.parent / f"stage_{prior}" / f"best_stage_{prior}_ema.pt")
        if prior == "a":
            backups = ("stage_a2_d3b_ep72_backup", "stage_a2_rsc_ep108_backup", "stage_a2_opty_ep72_backup")
            for folder in backups:
                candidate = out_dir.parent / folder / "best_stage_a2_ema.pt"
                if not candidate.is_file():
                    continue
                state = torch.load(candidate, map_location="cpu", weights_only=True)
                if _is_polish_seed(state, cfg):
                    resume = str(candidate)
                    break
            else:
                resume = str(epoch_224_checkpoint((Path(resume), out_dir.parent / "stage_a/latest_checkpoint.pt")))
    ckpt = torch.load(resume, map_location="cpu", weights_only=True) if resume else None
    if ckpt is not None and ckpt.get("config", {}).get("tier", "nano") != cfg.tier:
        raise ValueError("Checkpoint architecture does not match the requested tier")
    quality: QualityCalibration | None = None
    warm_seed = protected and _is_polish_seed(ckpt, cfg)
    if protected:
        prior = "a" if cfg.stage == "a2" else "a2"
        incoming = ckpt["stage"]
        if not cfg.max_steps and not cfg.max_wider_samples and (
            ckpt["config"].get("max_steps", 0) or ckpt["config"].get("max_wider_samples", 0)
        ):
            raise ValueError("A capped smoke checkpoint cannot seed or resume full protected training")
        if incoming not in (prior, cfg.stage):
            raise ValueError(f"Stage {cfg.stage} requires Stage {prior} EMA or same-stage checkpoint")
        if incoming == "a" and ckpt["epoch"] != 224:
            raise ValueError("Stage A2 requires the Stage A epoch 224 EMA")
        if incoming == cfg.stage and not warm_seed and (
            cfg.reset_optimizer or "anchor_ema" not in ckpt or "optimizer" not in ckpt
        ):
            raise ValueError("Same-stage resume requires the original frozen anchor and optimizer")
        if (incoming == cfg.stage == "a2" and ckpt["config"].get("epochs") != cfg.epochs
                and not warm_seed):
            raise ValueError("A2 horizon changed. Use a terminal 108/72 seed or Stage A epoch 224")
        if incoming == cfg.stage and not warm_seed:
            if cfg.epochs in (54, 60) and ckpt.get("stage_a2_epochs") != 54:
                raise ValueError("Incompatible training curriculum: missing 54-epoch A2 provenance")
            if ckpt.get("curriculum") != _CURRICULUM or ckpt["config"].get("epochs") != cfg.epochs:
                raise ValueError("Incompatible training curriculum or resume horizon")
            if not 0 < ckpt.get("epoch", 0) < cfg.epochs:
                raise ValueError("Resume needs an unfinished training chunk")
            for key in ("lr", "batch_size", "input_size", "weight_decay", "o2o_neck_grad_scale",
                        "max_steps", "max_wider_samples"):
                if ckpt["config"].get(key) != getattr(cfg, key):
                    raise ValueError(f"Resume changed training configuration: {key}")
        if cfg.stage == "b":
            quality = QualityCalibration.from_metadata(ckpt.get("quality_calibration"))
            if ckpt.get("quality_calibration_source") != "wider_train" or quality.flags != 7:
                raise ValueError("Stage B requires train-fitted quality scoring and voting")
            if incoming == "a2":
                if ckpt["epoch"] != ckpt["config"]["epochs"]:
                    raise ValueError("Stage B requires completed precision polish")
                if cfg.max_steps == 0 and cfg.epochs == 60 and (
                    ckpt["epoch"] != 54 or ckpt.get("stage_a2_epochs") != 54
                    or ckpt.get("curriculum") != _CURRICULUM
                ):
                    raise ValueError("Full Apex Stage B requires the 54-epoch A2 handoff")
            det_cfg = replace(det_cfg, decode=replace(det_cfg.decode, quality_calibration=quality))

        if incoming != "a" and not warm_seed:
            accepted = (620_280,) if cfg.stage == "a2" else (624_290,)
            if cfg.stage == "b" and incoming == "a2":
                accepted = (620_280, 624_290)
            if ckpt.get("deploy_params") not in accepted:
                raise ValueError(f"Expected Apex deploy_params in {accepted} for {incoming} -> {cfg.stage}")

    wider_ds, loader, source_counts, train_image_paths = _build_training_loader(cfg, device)
    calibration_paths = wider_ds.calibration_paths if "wider_calibration" in source_counts else None
    calibration_names = sorted(
        p.relative_to(Path(cfg.dataset_root) / "train/images").as_posix()
        for p in calibration_paths or ()
    )
    if protected and ckpt["stage"] != "a" and ckpt.get("calibration_images", []) != calibration_names:
        raise ValueError("Resume requires the original WIDER calibration split")
    if warm_seed and len(calibration_names) != 2560:
        raise ValueError("The incoming Apex EMA requires its full 2,560-image calibration reservation")
    if cfg.stage == "a2" and ckpt["stage"] == "a2" and (
        ckpt.get("assign_epoch_offset") not in (224, 296, 332, 368, 404, 476) or "ema_updates" not in ckpt
    ):
        raise ValueError("A2 resume requires the original calibration split, offset and EMA counter")
    _verify_heldout_aflw2000_disjoint(cfg, [*train_image_paths, *(calibration_paths or ())])
    teacher: ScrfdPyramidTeacher | None = None
    kd_criterion: ScaleBalancedDistillationLoss | None = None
    apex_b = cfg.tier == "apex" and cfg.stage == "b"
    has_adapters = ckpt is not None and any(k.startswith("kd_adapters.") for k in ckpt.get("ema", {}))
    teacher_ch = SCRFD_PYRAMID_CHANNELS if cfg.scrfd_onnx_path or has_adapters else 0
    if cfg.scrfd_onnx_path and not apex_b:
        if not Path(cfg.scrfd_onnx_path).is_file():
            raise FileNotFoundError(cfg.scrfd_onnx_path)
        teacher = ScrfdPyramidTeacher(cfg.scrfd_onnx_path).to(device).eval()
        kd_criterion = ScaleBalancedDistillationLoss().to(device)

    model = RepBlazeDetector(
        config=det_cfg,
        with_aux_p2=True,
        with_dual_o2m=True,
        teacher_channels=teacher_ch,
        o2o_neck_grad_scale=cfg.o2o_neck_grad_scale,
    ).to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    optimizer = _build_optimizer(model, cfg, device)
    ema = ModelEma(model, stage=cfg.stage)
    if device.type == "cuda":
        ema.ema.to(memory_format=torch.channels_last)
    criterion = TinyAwareDetectionLoss(
        warmup_assign_epochs=5, attenuate_o2m_negatives=cfg.stage == "a2"
    ).to(device)

    steps_per_epoch = max(1, len(loader))
    target_end_epoch = (
        cfg.stop_at_epoch if 0 < cfg.stop_at_epoch < cfg.epochs else cfg.epochs
    )
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16)
    )

    progress = _restore_checkpoint(ckpt, cfg, model, ema, optimizer, scaler, steps_per_epoch)
    # Both protected stages retain the anchor for provenance. A frozen
    # detector needs no per-step consistency pass or resident GPU copy.
    active_anchor = progress.anchor if cfg.stage == "b" and not apex_b else None
    if active_anchor is None and progress.anchor is not None:
        progress.anchor.cpu()
    start_epoch = progress.epoch
    assign_epoch_offset = progress.assign_epoch_offset
    global_step = progress.global_step
    best_subset_hard_ap, best_full_hard_ap = progress.best_subset_hard_ap, progress.best_full_hard_ap
    best_subset_score, best_full_score = progress.best_subset_score, progress.best_full_score
    if ckpt is not None:
        LOGGER.info(
            "Resumed Stage %s from %s (start_epoch=%d ema_updates=%d reset_opt=%s)",
            cfg.stage.upper(), resume, start_epoch, ema.updates,
            warm_seed or cfg.reset_optimizer
            or (protected and ckpt["stage"] != cfg.stage),
        )

    LOGGER.info(
        "Starting BlazeFace Stage=%s Profile=%s device=%s amp=%s(%s) sources=%s steps/epoch=%d target=%d/%d kd=%s",
        cfg.stage.upper(),
        head_profile.value,
        device,
        use_amp,
        amp_dtype,
        source_counts,
        steps_per_epoch,
        target_end_epoch,
        cfg.epochs,
        teacher is not None,
    )

    student_forward = None
    fields_count = head_profile.fields_per_cell
    accum_dtype = torch.float32 if device.type == "mps" else torch.float64
    head_groups = ((model.head3, model.head4, model.head5),
                   (model.head3_o2m, model.head4_o2m, model.head5_o2m))
    head_gradients = torch.zeros((2, 3, fields_count), device=device, dtype=accum_dtype)
    first_window_tensors: list[torch.Tensor] = []
    last_window_tensors: deque[torch.Tensor] = deque(maxlen=5)
    latest_metrics: dict[str, object] = {}
    t_run_start = time.perf_counter()
    step_in_this_call = 0
    is_final_full = False

    for epoch in range(start_epoch, target_end_epoch):
        _update_wider_augmentation(wider_ds, cfg, epoch)

        model.train()
        photo_rng = None
        if cfg.stage == "a2":
            set_polish_batch_norm_(model, epoch)
            ema.refresh_phase(model)
            if isinstance(getattr(loader, "sampler", None), RandomSampler):
                loader.sampler.generator.manual_seed(224 + epoch)
            photo_rng = torch.Generator(device=device).manual_seed(1224 + epoch)
        elif cfg.stage == "b":
            freeze_batch_norm_(model)
        if student_forward is None or (cfg.stage == "a2" and epoch == 42):
            student_forward = _student_forward(model, cfg, device, steps_per_epoch)
        epoch_t0 = time.perf_counter()
        head_gradients.zero_()
        accum_vec = torch.zeros((9,), device=device, dtype=accum_dtype)
        unmatched_epoch = 0
        epoch_steps = 0
        imgs_processed = 0

        for step_idx, batch_obj in enumerate(loader):
            if cfg.max_steps > 0 and step_in_this_call >= cfg.max_steps:
                break

            images = batch_obj.images
            targets = batch_obj.targets
            bg_flags = batch_obj.bg_valid_flags
            ign_boxes = batch_obj.ignore_boxes

            o2m_logit_ratio = None
            if cfg.stage == "a2":
                cur_lr, inherited_lr = _polish_schedule(epoch, step_idx, steps_per_epoch, cfg.lr)
                o2m_logit_ratio = 0.65
            elif cfg.max_steps > 0:
                w_steps = max(1, min(10, cfg.max_steps // 4))
                if step_in_this_call < w_steps:
                    cur_lr = cfg.lr * float(step_in_this_call + 1) / float(w_steps)
                else:
                    prog = float(step_in_this_call - w_steps) / float(max(1, cfg.max_steps - w_steps))
                    cur_lr = cfg.lr * 0.1 + 0.5 * (cfg.lr * 0.9) * (1.0 + math.cos(math.pi * min(1.0, prog)))
            else:
                cur_epoch_f = float(epoch) + float(step_idx + 1) / float(steps_per_epoch)
                warmup_ep_f = float(max(0, min(cfg.warmup_epochs, cfg.epochs)))
                if warmup_ep_f > 0.0 and cur_epoch_f < warmup_ep_f:
                    cur_lr = cfg.lr * (cur_epoch_f / warmup_ep_f)
                else:
                    denom_ep = max(1e-6, float(cfg.epochs) - warmup_ep_f)
                    decay_fraction = min(1.0, max(0.0, (cur_epoch_f - warmup_ep_f) / denom_ep))
                    cur_lr = cfg.lr * 0.01 + 0.5 * (cfg.lr - cfg.lr * 0.01) * (
                        1.0 + math.cos(math.pi * decay_fraction)
                    )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr * pg["lr_scale"]

            if images.dtype == torch.uint8:
                images_dev = images.to(
                    device, dtype=torch.float32, non_blocking=(device.type == "cuda")
                ).mul_(1.0 / 255.0)
                images_dev = _photometric(images_dev, cfg.stage, epoch, photo_rng)
            else:
                images_dev = images.to(device, non_blocking=(device.type == "cuda"))
            if device.type == "cuda":
                images_dev = images_dev.contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    fwd = student_forward(images_dev)
            else:
                fwd = student_forward(images_dev)

            # Strictly outside autocast: FP32 teacher feature KD and FP32 multi-task losses!
            kd_loss_val = None
            if (teacher is not None or active_anchor is not None) and any(bg_flags):
                valid_images = [index for index, flag in enumerate(bg_flags) if flag]
                selection = torch.tensor(valid_images, dtype=torch.long).to(device, non_blocking=True)

                def select_valid(pyramid: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
                    if len(valid_images) == len(bg_flags):
                        return pyramid
                    return tuple(level.index_select(0, selection) for level in pyramid)

                def distill(assignments: DetectionAssignments) -> torch.Tensor:
                    # Invoked once by the supervised criterion, after both matchers.
                    active = assignments.select(selection)
                    teacher_input = select_valid((images_dev,))[0]
                    loss = images_dev.new_zeros(())
                    if teacher is not None and kd_criterion is not None:
                        t_feats, t_scores, t_boxes = teacher.forward_with_predictions(
                            teacher_input, align_half_cell=True, native_predictions=True
                        )
                        loss = kd_criterion(
                            select_valid(fwd.neck_features), t_feats, model.kd_adapters,
                            select_valid(fwd.heads_o2o),
                            [targets[index] for index in valid_images],
                            ignore_boxes=[ign_boxes[index] for index in valid_images],
                            teacher_scores=t_scores,
                            teacher_boxes=t_boxes,
                            student_heads_aux=select_valid(fwd.heads_o2m) if fwd.heads_o2m else None,
                            kd_logit_scale=0.25 + 0.75 * min(1.0, (cfg.epochs - epoch - 1) / 20.0),
                            disable_kd_anneal=cfg.disable_kd_anneal,
                            o2m_logit_ratio=o2m_logit_ratio,
                            assignments=active,
                        )
                    if active_anchor is not None:
                        with torch.no_grad(), torch.autocast(
                            device_type=device.type, dtype=amp_dtype, enabled=use_amp
                        ):
                            reference = active_anchor.forward_train_full(teacher_input)
                        loss = loss + 2.5 * consistency_loss(
                            fwd, reference, selection, active.valid, active.tiny_halo, cfg.stage
                        )
                    return loss

                kd_loss_val = distill

            breakdown = criterion(
                fwd.heads_o2o,
                None if protected else fwd.aux_p2,
                targets,
                heads_o2m=fwd.heads_o2m,
                kd_loss=kd_loss_val,
                bg_valid_flags=bg_flags,
                ignore_boxes=ign_boxes,
                epoch=epoch + assign_epoch_offset,
            )

            scaler.scale(breakdown.total).backward()
            scaler.unscale_(optimizer)
            if protected:
                mask_projection_gradients_(model, cfg.stage)
            for branch, heads in enumerate(head_groups):
                for level, head in enumerate(heads):
                    if head is None:
                        continue
                    layers = (head.cls_pred, head.reg_pred) if head.decoupled else (head.pred,)
                    offset = 0
                    for layer in layers:
                        end = offset + layer.out_channels
                        grad = layer.weight.grad
                        if grad is not None:
                            head_gradients[branch, level, offset:end].add_(
                                grad.detach().float().abs().sum(dim=(1, 2, 3))
                            )
                        offset = end
            if model.perc_head is not None:
                # Apportion each shared projection's L1 once across the three scales.
                for branch, perc in enumerate((model.perc_head, model.perc_head_o2m)):
                    if perc is not None and perc.pred.weight.grad is not None:
                        norms = perc.pred.weight.grad.detach().float().abs().sum(dim=(1, 2, 3))
                        head_gradients[branch, :, 20:32].add_(norms.to(accum_dtype) / 3.0)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()

            ema.update(model)
            global_step += 1
            step_in_this_call += 1
            epoch_steps += 1
            imgs_processed += int(images.shape[0])
            unmatched_epoch += breakdown.o2o_unmatched_gts

            step_scalars = torch.stack(
                (
                    breakdown.total.detach(),
                    breakdown.qfl,
                    breakdown.box_ciou,
                    breakdown.box_nwd,
                    breakdown.landmarks,
                    breakdown.visibility,
                    breakdown.pose,
                    breakdown.blur,
                    breakdown.kd,
                )
            ).to(dtype=accum_dtype)
            accum_vec.add_(step_scalars)
            tot_det = step_scalars[0]
            if len(first_window_tensors) < 5:
                first_window_tensors.append(tot_det)
            last_window_tensors.append(tot_det)

            if device.type != "cuda" and (step_in_this_call == 1 or global_step % 50 == 0):
                _sync_device(device)
                dt = max(1e-6, time.perf_counter() - epoch_t0)
                ips = float(imgs_processed) / dt
                means = (accum_vec / float(epoch_steps)).cpu().tolist()
                if not scaler.is_enabled() and not math.isfinite(float(means[0])):
                    raise RuntimeError(
                        f"Non-finite training loss detected at epoch={epoch + 1} global_step={global_step}"
                    )
                LOGGER.info(
                    "[Stage %s] Epoch %d/%d | Step %d/%d | loss=%.4f (qfl=%.3f ciou=%.3f kps=%.3f vis=%.3f pose=%.3f blur=%.3f kd=%.3f) | lr=%.5f | %.1f img/s",
                    cfg.stage.upper(),
                    epoch + 1,
                    cfg.epochs,
                    step_idx + 1,
                    steps_per_epoch,
                    float(means[0]),
                    float(means[1]),
                    float(means[2]),
                    float(means[4]),
                    float(means[5]),
                    float(means[6]),
                    float(means[7]),
                    float(means[8]),
                    cur_lr,
                    ips,
                )

        if epoch_steps == 0:
            if cfg.max_steps > 0 and step_in_this_call >= cfg.max_steps:
                break
            raise RuntimeError(
                f"Epoch {epoch + 1} completed 0 valid optimization steps (empty loader or all non-finite losses)"
            )

        _sync_device(device)
        epoch_dt = max(1e-6, time.perf_counter() - epoch_t0)
        epoch_ips = float(imgs_processed) / epoch_dt
        denom = float(max(1, epoch_steps))
        epoch_means = (accum_vec / denom).cpu().tolist()
        if not scaler.is_enabled() and not math.isfinite(float(epoch_means[0])):
            raise RuntimeError(
                f"Non-finite training loss detected at epoch={epoch + 1} global_step={global_step}"
            )
        scale_l1 = head_gradients.cpu()
        head_l1 = scale_l1.sum(dim=1)
        first5_mean = (
            float(torch.stack(first_window_tensors).mean().item())
            if first_window_tensors
            else 0.0
        )
        last5_mean = (
            float(torch.stack(list(last_window_tensors)).mean().item())
            if last_window_tensors
            else 0.0
        )

        record: dict[str, object] = {
            "stage": cfg.stage.lower(),
            "profile": head_profile.value,
            "epoch": epoch + 1,
            "global_step": global_step,
            "steps_in_call": step_in_this_call,
            "loss": round(float(epoch_means[0]), 5),
            "qfl": round(float(epoch_means[1]), 5),
            "ciou": round(float(epoch_means[2]), 5),
            "nwd": round(float(epoch_means[3]), 5),
            "landmarks": round(float(epoch_means[4]), 5),
            "visibility": round(float(epoch_means[5]), 5),
            "pose": round(float(epoch_means[6]), 5),
            "blur": round(float(epoch_means[7]), 5),
            "kd": round(float(epoch_means[8]), 5),
            "o2o_unmatched_gts": int(unmatched_epoch),
            "tier": cfg.tier,
            "nonzero_grad_channels": int(head_l1[0].count_nonzero()),
            "per_scale_nonzero_grad_channels": scale_l1[0].count_nonzero(dim=1).tolist(),
            "channel_grad_l1": [round(v, 6) for v in head_l1[0].tolist()],
            "o2m_nonzero_grad_channels": int(head_l1[1].count_nonzero()),
            "o2m_per_scale_nonzero_grad_channels": scale_l1[1].count_nonzero(dim=1).tolist(),
            "o2m_channel_grad_l1": [round(v, 6) for v in head_l1[1].tolist()],
            "total_head_channels": fields_count,
            "first5_mean_loss": round(first5_mean, 5),
            "last5_mean_loss": round(last5_mean, 5),
            "images_per_sec": round(epoch_ips, 2),
            "epoch_seconds": round(epoch_dt, 2),
        }
        if cfg.stage == "a2":
            record.update(curriculum=_CURRICULUM, square_crop_probability=0.55 if epoch < 36 else 0.,
                          live_batch_norm=epoch < 42, feature_kd_max_weight=2.0,
                          stem_lr=0.35 * cur_lr, pyramid_lr=cur_lr,
                          base_lr=cur_lr, inherited_lr=inherited_lr, o2m_logit_ratio_target=o2m_logit_ratio,
                          calibration_images=len(calibration_names), ema_updates=ema.updates)

        is_final_full = (epoch + 1 == cfg.epochs) and cfg.max_steps == 0
        is_call_end = (epoch + 1 == target_end_epoch) or (
            cfg.max_steps > 0 and step_in_this_call >= cfg.max_steps
        )
        should_eval = (cfg.eval_interval > 0 and (epoch + 1) % cfg.eval_interval == 0) or is_call_end
        val_dir = Path(cfg.dataset_root) / "val" / "images"
        gt_dir = Path(cfg.ground_truth_dir)

        save_best_a = False
        # Apex uses fixed horizons throughout. Validation is reserved for
        # acceptance of the exported artifact and never selects a polish epoch.
        if cfg.tier != "apex" and should_eval and val_dir.is_dir() and gt_dir.is_dir() and cfg.eval_interval >= 0:
            exe = compile_detector(ema.ema, det_cfg)
            sess = exe.create_session()
            try:
                subset = (
                    None
                    if is_final_full or cfg.eval_subset_images <= 0
                    else cfg.eval_subset_images
                )
                eval_rep = evaluate_session_on_widerface(
                    sess,
                    val_dir,
                    gt_dir,
                    nms_free=False,
                    max_images=subset,
                )
                record["wider_easy_ap"] = round(eval_rep.easy_ap, 4)
                record["wider_medium_ap"] = round(eval_rep.medium_ap, 4)
                record["wider_hard_ap"] = round(eval_rep.hard_ap, 4)
                record["eval_images"] = eval_rep.images_evaluated
                record["eval_mean_ms"] = round(eval_rep.mean_latency_ms, 3)

                score = eval_rep.hard_ap
                full_validation = eval_rep.images_evaluated == 3226
                if exe.o2o_capable:
                    o2o_rep = evaluate_session_on_widerface(
                        sess,
                        val_dir,
                        gt_dir,
                        nms_free=True,
                        max_images=subset,
                    )
                    if full_validation:
                        o2m_session = compile_detector(ema.ema, det_cfg, head_source="o2m").create_session()
                        try:
                            o2m_rep = evaluate_session_on_widerface(
                                o2m_session, val_dir, gt_dir, nms_free=False, max_images=None
                            )
                        finally:
                            o2m_session.close()
                        record["wider_o2m_nms"] = asdict(o2m_rep)
                        if o2m_rep.images_evaluated != 3226:
                            raise RuntimeError("Incomplete O2M validation")
                        if cfg.stage.lower() == "a":
                            score = 0.5 * (o2m_rep.easy_ap + o2m_rep.hard_ap)
                        record["wider_o2o_nms"] = asdict(eval_rep)
                        record["wider_o2o_nms_free"] = asdict(o2o_rep)
                    record["wider_hard_ap_nms_free"] = round(o2o_rep.hard_ap, 4)

                if (
                    head_profile == HeadProfile.OMNI
                    and cfg.aflw2000_json
                    and cfg.aflw2000_dir
                    and Path(cfg.aflw2000_json).is_file()
                    and Path(cfg.aflw2000_dir).is_dir()
                ):
                    pose_subset = None if is_final_full else min(100, max(20, cfg.eval_subset_images))
                    pose_rep = evaluate_session_on_aflw2000(
                        sess,
                        cfg.aflw2000_json,
                        cfg.aflw2000_dir,
                        max_images=pose_subset,
                    )
                    record["pose_geodesic_mae_deg"] = round(pose_rep.geodesic_mae_deg, 3)
                    record["pose_mae_deg"] = round(pose_rep.euler_mae_deg, 3)
                    record["pose_recall"] = round(pose_rep.recall_rate, 4)
            finally:
                sess.close()
            LOGGER.info(
                "Eval @ Stage %s Epoch %d (%d imgs): Easy=%.4f | Medium=%.4f | Hard=%.4f (NMS-Free=%s PoseMAE=%s)",
                cfg.stage.upper(),
                epoch + 1,
                eval_rep.images_evaluated,
                eval_rep.easy_ap,
                eval_rep.medium_ap,
                eval_rep.hard_ap,
                record.get("wider_hard_ap_nms_free", "n/a"),
                record.get("pose_mae_deg", "n/a"),
            )

            # Strictly decouple subset AP tracking from full 3,226-image AP tracking!
            record["selection_score"] = score
            should_save_best = False
            if full_validation:
                best_full_hard_ap = max(best_full_hard_ap, eval_rep.hard_ap)
                should_save_best = score >= best_full_score
                best_full_score = max(best_full_score, score)
            else:
                best_subset_hard_ap = max(best_subset_hard_ap, eval_rep.hard_ap)
                should_save_best = best_full_score < 0.0 and score >= best_subset_score
                best_subset_score = max(best_subset_score, score)
            save_best_a = cfg.stage.lower() == "a" and should_save_best

            if should_save_best:
                export_huggingface_bundle(
                    ema.ema,
                    out_dir / "hub_bundle",
                    config=det_cfg,
                    metrics=record,
                )

        if cfg.stage == "a2" and is_final_full:
            train = Path(cfg.dataset_root) / "train"
            quality = calibration.fit_train_quality_calibration(
                ema.ema, train / "images", train / "label.txt", device=device,
                calibration_paths=calibration_paths,
            )
            det_cfg = replace(det_cfg, decode=replace(det_cfg.decode, quality_calibration=quality))
            model.config = ema.ema.config = det_cfg
        if protected and is_final_full:
            record["quality_calibration_source"] = "wider_train"

        ckpt_payload: dict[str, object] = {
            "stage": cfg.stage.lower(),
            "profile": head_profile.value,
            "epoch": epoch + 1,
            "global_step": global_step,
            "ema_updates": ema.updates,
            "best_subset_hard_ap": best_subset_hard_ap,
            "best_full_hard_ap": best_full_hard_ap,
            "best_subset_score": best_subset_score,
            "best_full_score": best_full_score,
            "model": model.state_dict(),
            "ema": ema.ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "assign_epoch_offset": assign_epoch_offset,
            "config": asdict(cfg),
        }
        if progress.anchor is not None:
            ckpt_payload["anchor_ema"] = progress.anchor.state_dict()
        if protected:
            ckpt_payload["curriculum"] = _CURRICULUM
            ckpt_payload["stage_a2_epochs"] = cfg.epochs if cfg.stage == "a2" else ckpt.get("stage_a2_epochs", 0)
            ckpt_payload["deploy_params"] = 624_290 if det_cfg.perception_channels == 12 else 620_280
            ckpt_payload["calibration_images"] = calibration_names
        if quality is not None:
            ckpt_payload["quality_calibration"] = asdict(quality)
            ckpt_payload["quality_calibration_source"] = "wider_train"
        if protected and is_final_full:
            _atomic_torch_save(ckpt_payload, out_dir / f"best_stage_{cfg.stage}_ema.pt")
        best_a_path = out_dir / "best_stage_a_ema.pt"
        if save_best_a or (
            cfg.stage == "a" and epoch + 1 == cfg.epochs
            and (not best_a_path.exists() or (cfg.tier == "apex" and is_final_full))
        ):
            _atomic_torch_save(ckpt_payload, best_a_path)
        _atomic_torch_save(ckpt_payload, out_dir / "latest_checkpoint.pt")
        with metrics_log.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        latest_metrics = record

        if cfg.max_steps > 0 and step_in_this_call >= cfg.max_steps:
            break

    if (protected and is_final_full) or (
        cfg.tier == "nano" and not (out_dir / "hub_bundle" / "model.safetensors").is_file()
    ):
        export_huggingface_bundle(
            ema.ema,
            out_dir / "hub_bundle",
            config=det_cfg,
            metrics=latest_metrics,
        )

    latest_metrics["total_wall_seconds"] = round(time.perf_counter() - t_run_start, 2)
    return latest_metrics


def main() -> int:
    """CLI entrypoint for training and polishing `RepBlazeDetector`.

    Returns:
        Zero process exit status upon successful completion.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    default_data = Path.home() / ".cache" / "widerface_retinaface"
    default_gt = Path(__file__).resolve().parents[2] / "benchmarks" / "ground_truth"
    default_out = Path(__file__).resolve().parents[2] / "artifacts" / "train_omni"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=str, default=str(default_data))
    parser.add_argument("--ground-truth-dir", type=str, default=str(default_gt))
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--stage", type=str, choices=("a", "a2", "b"), default="a")
    parser.add_argument("--tier", choices=("nano", "apex"), default=None)
    parser.add_argument("--profile", type=str, choices=("omni", "core"), default="omni")
    parser.add_argument("--scrfd-onnx-path", type=str, default="")
    parser.add_argument("--pose-300w-lp-json", type=str, default="")
    parser.add_argument("--pose-300w-lp-dir", type=str, default="")
    parser.add_argument("--wflw-list-txt", type=str, default="")
    parser.add_argument("--wflw-images-dir", type=str, default="")
    parser.add_argument("--aflw2000-json", type=str, default="")
    parser.add_argument("--aflw2000-dir", type=str, default="")
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--close-mosaic-epochs", type=int, default=30)
    parser.add_argument("--o2o-neck-grad-scale", type=float, default=0.0)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--eval-subset-images", type=int, default=400)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--stop-at-epoch", type=int, default=0)
    parser.add_argument("--max-wider-samples", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume-from", type=str, default="")
    parser.add_argument("--reset-optimizer", action="store_true")
    parser.add_argument("--disable-kd-anneal", action="store_true")
    args = parser.parse_args()

    if args.tier is None:
        args.tier = "apex" if args.stage == "a2" else "nano"
    if args.tier == "apex":
        if args.stage == "a2" and not args.scrfd_onnx_path:
            args.scrfd_onnx_path = str(Path.home() / ".cache/omni32_data/scrfd/scrfd_10g_bnkps.onnx")
        default_out = default_out.with_name("train_omni_apex") / f"stage_{args.stage}"
    cfg = TrainConfig(
        dataset_root=args.dataset_root,
        ground_truth_dir=args.ground_truth_dir,
        output_dir=args.output_dir or str(default_out),
        stage=args.stage,
        tier=args.tier,
        profile=args.profile,
        scrfd_onnx_path=args.scrfd_onnx_path,
        pose_300w_lp_json=args.pose_300w_lp_json,
        pose_300w_lp_dir=args.pose_300w_lp_dir,
        wflw_list_txt=args.wflw_list_txt,
        wflw_images_dir=args.wflw_images_dir,
        aflw2000_json=args.aflw2000_json,
        aflw2000_dir=args.aflw2000_dir,
        input_size=args.input_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        warmup_epochs=args.warmup_epochs,
        close_mosaic_epochs=args.close_mosaic_epochs,
        o2o_neck_grad_scale=args.o2o_neck_grad_scale,
        eval_interval=args.eval_interval,
        eval_subset_images=args.eval_subset_images,
        max_steps=args.max_steps,
        stop_at_epoch=args.stop_at_epoch,
        max_wider_samples=args.max_wider_samples,
        device=args.device,
        resume_from=args.resume_from,
        reset_optimizer=args.reset_optimizer,
        disable_kd_anneal=args.disable_kd_anneal,
    )
    summary = train_detector(cfg)
    LOGGER.info("Training finished: %s", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
