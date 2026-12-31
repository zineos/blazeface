"""Shared local and VM checkpoint selection for Apex detector expansion."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

CURRICULUM = "apex_620k_e2"
STAGE_A2_EPOCHS = 54
SEED_D3B_EPOCH = 72
STAGE_A2_PARAMS = 620_280
DEPLOY_PARAMS = 624_290
FP16_LIMIT = 1_260_000
SEED_NAME = "apex_warm_seed.pt"
SEED_BACKUP = "stage_a2_d3b_ep72_backup"
RSC_BACKUP = "stage_a2_rsc_ep108_backup"
OPT_Y_BACKUP = "stage_a2_opty_ep72_backup"


def load(path: Path) -> dict:
    """Read a checkpoint on the host without creating accelerator state."""
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def train_calibrated(ckpt: dict) -> bool:
    """Require a fitted O2M descriptor with both voting flags enabled."""
    from blazeface.config import QualityCalibration

    try:
        quality = QualityCalibration.from_metadata(ckpt.get("quality_calibration"))
    except (TypeError, ValueError):
        return False
    return quality.flags == 7 and ckpt.get("quality_calibration_source") == "wider_train"


def apex_artifact(metadata: dict) -> bool:
    """Verify the exact fixed-size topology on both sides of the bundle transfer."""
    from blazeface.config import ARCHITECTURE_FIELDS, DetectorConfig

    expected = DetectorConfig.apex_perception()
    return (metadata.get("tier") == "apex" and metadata.get("profile") == "omni"
            and metadata.get("deploy_params") == DEPLOY_PARAMS
            and all(metadata.get(key) == getattr(expected, key)
                    for key in (*ARCHITECTURE_FIELDS, "input_width", "input_height")))


def _full_apex(ckpt: dict, stage: str, params: int) -> bool:
    names = ckpt.get("calibration_images")
    config = ckpt.get("config", {})
    return (ckpt.get("stage") == stage and ckpt.get("profile") == "omni"
            and isinstance(config, dict) and config.get("tier") == "apex"
            and config.get("max_steps", 0) == 0 and config.get("max_wider_samples", 0) == 0
            and ckpt.get("deploy_params") == params and bool(ckpt.get("model"))
            and bool(ckpt.get("ema")) and bool(ckpt.get("anchor_ema"))
            and isinstance(names, list) and len(names) == 2560
            and all(isinstance(name, str) and name for name in names)
            and len(set(names)) == len(names))


def is_d3b_seed(ckpt: dict) -> bool:
    """Allow only the original terminal D3b EMA, before its later continuation."""
    return (_full_apex(ckpt, "a2", 565_472) and ckpt.get("curriculum") == "apex_565k_d3b"
            and type(ckpt.get("epoch")) is int and ckpt["epoch"] == SEED_D3B_EPOCH
            and ckpt["config"].get("epochs") == SEED_D3B_EPOCH
            and ckpt.get("stage_a2_epochs", SEED_D3B_EPOCH) == SEED_D3B_EPOCH
            and ckpt.get("assign_epoch_offset") in (224, 296, 332, 404)
            and type(ckpt.get("ema_updates")) is int and ckpt["ema_updates"] > 0
            and type(ckpt.get("global_step")) is int and ckpt["global_step"] > 0
            and train_calibrated(ckpt))


def is_seed(ckpt: dict) -> bool:
    """Recognize completed, train-calibrated predecessors for neck expansion."""
    if is_d3b_seed(ckpt):
        return True
    if not _full_apex(ckpt, "a2", 493_600) or "ema_updates" not in ckpt:
        return False
    epoch, offset = ckpt.get("epoch"), ckpt.get("assign_epoch_offset")
    if type(epoch) is not int or ckpt["config"].get("epochs") != epoch:
        return False
    square = epoch == 108 and ckpt.get("curriculum") == "square_crop" and offset in (224, 296)
    original = epoch == 72 and "curriculum" not in ckpt and offset == 224
    return (square or original) and train_calibrated(ckpt)


def current(ckpt: dict, stage: str, horizon: int) -> bool:
    """Check provenance, assigned horizon and terminal calibration before resuming."""
    epoch = ckpt.get("epoch")
    if (stage, horizon) not in (("a2", STAGE_A2_EPOCHS), ("b", 60)):
        return False
    expected_params = STAGE_A2_PARAMS if stage == "a2" else DEPLOY_PARAMS
    return (_full_apex(ckpt, stage, expected_params) and ckpt.get("curriculum") == CURRICULUM
            and ckpt["config"].get("epochs") == horizon
            and ckpt.get("stage_a2_epochs") == STAGE_A2_EPOCHS
            and type(epoch) is int and 0 < epoch <= horizon
            and (epoch == horizon or "optimizer" in ckpt)
            and (stage != "a2" or (ckpt.get("assign_epoch_offset") in (224, 296, 332, 368, 404, 476)
                                   and "ema_updates" in ckpt))
            and (stage == "a2" and epoch < horizon or train_calibrated(ckpt)))


def seed_priority(ckpt: dict) -> int:
    """Rank complete checkpoints by generation rather than their incomparable epochs."""
    if is_d3b_seed(ckpt):
        return 3
    if not is_seed(ckpt):
        return 0
    return 2 if ckpt["epoch"] == 108 else 1


def select_seed(options: tuple[Path, ...]) -> Path | None:
    """Prefer a completed 72-epoch detector, then the two smaller predecessors."""
    chosen, rank = None, 0
    for path in options:
        if not path.is_file() or path.is_symlink():
            continue
        priority = seed_priority(load(path))
        if priority > rank:
            chosen, rank = path, priority
            if rank == 3:
                break
    return chosen


def local_seed(root: Path) -> Path | None:
    """Prefer the immutable backup within each generation."""
    folders = SEED_BACKUP, RSC_BACKUP, OPT_Y_BACKUP, "stage_a2"
    return select_seed(tuple(root / folder / name for folder in folders
                             for name in ("best_stage_a2_ema.pt", "latest_checkpoint.pt")))


def preserve_seed(root: Path, seed: Path) -> Path:
    """Store a verified local or VM seed under its actual predecessor's backup."""
    state = load(seed)
    if not is_seed(state):
        raise RuntimeError(f"Invalid warm seed at {seed}")
    folder = SEED_BACKUP if is_d3b_seed(state) else (RSC_BACKUP if state["epoch"] == 108 else OPT_Y_BACKUP)
    dst = root / folder / "best_stage_a2_ema.pt"
    if dst.exists():
        raise RuntimeError(f"Refusing to overwrite an existing backup at {dst}")
    _copy_seed(seed, dst)
    history = seed.with_name("metrics.jsonl")
    if seed.parent == root / "stage_a2" and history.is_file() and not dst.with_name("metrics.jsonl").exists():
        _copy_seed(history, dst.with_name("metrics.jsonl"))
    return dst


def _copy_seed(src: Path, dst: Path) -> None:
    if src != dst:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as temp:
            with src.open("rb") as stream:
                shutil.copyfileobj(stream, temp)
        Path(temp.name).replace(dst)


def prepare_local(root: Path, stage: str, horizon: int) -> None:
    """Keep pre-curriculum files and metrics separate before the first new sync."""
    folder = root / f"stage_{stage}"
    if folder.is_symlink():
        raise RuntimeError(f"Unexpected symlink at {folder}")
    if stage == "a2":
        seed = local_seed(root)
        if seed and seed.parent == folder:
            preserve_seed(root, seed)
    _archive(root, folder, stage, horizon, remote=False)


def archive_remote(content: Path, stage: str, horizon: int) -> None:
    """Protect the best VM seed before archiving stale runs and metrics."""
    folder = content / f"out_apex_{stage}"
    if folder.is_symlink():
        raise RuntimeError(f"Unexpected symlink at {folder}")
    if stage == "a2":
        dst = content / SEED_NAME
        seed = select_seed((dst, folder / "best_stage_a2_ema.pt", folder / "latest_checkpoint.pt",
                            content / "best_apex_stage_a2_ema.pt", content / "resume_apex_stage_a2.pt"))
        if seed:
            _copy_seed(seed, dst)
    _archive(content, folder, stage, horizon, remote=True)


def _archive(root: Path, folder: Path, stage: str, horizon: int, *, remote: bool) -> None:
    managed = {folder / "latest_checkpoint.pt", folder / f"best_stage_{stage}_ema.pt"}
    if remote:
        managed.update((root / f"resume_apex_stage_{stage}.pt", root / f"best_apex_stage_{stage}_ema.pt"))
    stale = set()
    live = False
    for path in managed:
        if path.is_symlink():
            raise RuntimeError(f"Unexpected symlink at {path}")
        if not path.is_file():
            continue
        ckpt = load(path)
        if (not isinstance(ckpt, dict) or ckpt.get("stage") != stage
                or not isinstance(ckpt.get("config"), dict) or ckpt["config"].get("tier") != "apex"):
            raise RuntimeError(f"Unexpected checkpoint provenance at {path}")
        if current(ckpt, stage, horizon) and (not path.name.startswith("best_") or ckpt["epoch"] == horizon):
            live |= path.parent == folder
        else:
            stale.add(path)
    if not live:
        # Every predecessor starts E2 at local epoch zero. Archive its history too.
        extra = [folder / "hub_bundle", folder / "metrics.jsonl"]
        stale.update(p for p in extra if p.exists() and not p.is_symlink())
    if stale:
        archive = Path(tempfile.mkdtemp(prefix=f".incompatible_apex_{stage}_", dir=root))
        for path in stale:
            destination = archive / (path.name if path.suffix != ".pt" else path.relative_to(root))
            destination.parent.mkdir(exist_ok=True)
            path.rename(destination)
        print(f"Archived incompatible {stage} state in {archive}", flush=True)
    if remote and folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()
