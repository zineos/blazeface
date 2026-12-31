"""Resilient cloud trainer (`Stage A -> Apex A2 -> Stage B`) & full evaluator for BlazeFace Omni-32.

Features:
1. Isolated Colab session config (`/tmp/blazeface_omni32_colab.json`) and dedicated session
   `blazeface-omni32-cloud`, cascading `L4 -> G4 -> A100 -> A100+HM -> H100` (strictly NO `T4`,
   zero local Mac compute/fan load, NEVER calls `colab stop --all`).
2. Strict dataset isolation:
   - Training root (`/dev/shm/omni_train` when >= 20 GiB free, else `/content/omni_train`):
     WIDER-5pt + SCRFD-10GF teacher + canonical unflipped `300W-LP` (and deduplicated `WFLW` if present).
   - Held-out evaluation root (`/content/heldout_aflw2000`): `AFLW2000-3D` strictly isolated for
     zero-leakage 3D head pose & RLE calibration evaluation ONLY.
3. Resilient chunked execution:
   - Stage A (140 Nano or 224 Apex epochs, 14-epoch chunks): WIDER-5pt + SCRFD-10GF KD + dual heads.
   - Apex A2 (three 18-epoch chunks): widen the D3b epoch-72 EMA or expand an older EMA.
   - Stage B (60 epochs, 10-epoch chunks): resume the preceding EMA + multi-source masked
     Omni-32 supervision (WIDER-5pt + 300W-LP 3D pose + online occlusion & optical blur).
   Syncs checkpoints and `metrics.jsonl` back to the local Mac during and after each chunk.
4. Final full 3,226-image WIDER FACE AP (`NMS` & `NMS-Free`), full held-out `AFLW2000-3D` pose MAE,
   live GPU `FP16` + `MegaRT CUDA` benchmark and tier-specific bundle checks. Apex requires a live
   SM89 execution and publishes both graphs to the browser only after acceptance.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import traceback

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from artifacts.colab_l4 import checkpoints

COLAB = str(Path.home() / ".local/bin/colab")
COLAB_CFG = "/tmp/blazeface_omni32_colab.json"
SESSION = "blazeface-omni32-cloud"
GPU_CANDIDATES: tuple[tuple[str, bool], ...] = (
    ("L4", False),
    ("G4", False),
    ("A100", False),
    ("A100", True),
    ("H100", False),
)

STAGE_A_EPOCHS = 140
APEX_STAGE_A_EPOCHS = 224
APEX_AP_MINIMUMS = {"easy_ap": 0.9057, "medium_ap": 0.8723, "hard_ap": 0.7018}
STAGE_A_CHUNK = 14
STAGE_A2_EPOCHS = checkpoints.STAGE_A2_EPOCHS
STAGE_A2_CHUNK = 18
STAGE_B_EPOCHS = 60
STAGE_B_CHUNK = 10

REPO_ROOT = Path(__file__).resolve().parents[2]
MEGAKERNEL_ROOT = REPO_ROOT.parent / "megakernel"
OUT_ROOT = REPO_ROOT / "artifacts" / "train_omni_final"
STAGE_DIR = REPO_ROOT / "artifacts" / "colab_l4"
SRC_TAR = STAGE_DIR / "blazeface_omni32_src.tar.gz"
MEGART_TAR = STAGE_DIR / "megakernel_src.tar.gz"
TIER = "nano"
PREFIX = ""


def _run_tier(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Scope all mutable paths and session identifiers to this CLI invocation."""
    global TIER, PREFIX, COLAB_CFG, SESSION, OUT_ROOT, STAGE_DIR, SRC_TAR, MEGART_TAR
    global STAGE_A_EPOCHS
    previous_epochs = STAGE_A_EPOCHS
    previous = TIER, PREFIX, COLAB_CFG, SESSION, OUT_ROOT, STAGE_DIR, SRC_TAR, MEGART_TAR
    try:
        if args.tier == "apex":
            TIER, PREFIX = "apex", "apex_"
            STAGE_A_EPOCHS = APEX_STAGE_A_EPOCHS
            COLAB_CFG = "/tmp/blazeface_omni32_apex_colab.json"
            SESSION = "blazeface-omni32-apex-cloud"
            OUT_ROOT = REPO_ROOT / "artifacts" / "train_omni_apex"
            SRC_TAR = STAGE_DIR / "blazeface_omni32_apex_src.tar.gz"
            MEGART_TAR = STAGE_DIR / "megakernel_apex_src.tar.gz"
            STAGE_DIR = STAGE_DIR / "apex"
            STAGE_DIR.mkdir(parents=True, exist_ok=True)
        return _run(args, parser)
    finally:
        STAGE_A_EPOCHS = previous_epochs
        TIER, PREFIX, COLAB_CFG, SESSION, OUT_ROOT, STAGE_DIR, SRC_TAR, MEGART_TAR = previous

REMOTE_BOOTSTRAP = r"""
import os, shutil, subprocess, sys, tarfile, zipfile
from pathlib import Path

def sh(cmd: str) -> None:
    print(f"[remote] $ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)

sh("rm -rf /content/blazeface && mkdir -p /content/blazeface && tar -xzf /content/blazeface_omni32_src.tar.gz -C /content/blazeface")
sh("cmake -S /content/blazeface -B /content/blazeface/build -DCMAKE_BUILD_TYPE=Release && cmake --build /content/blazeface/build -j && ctest --test-dir /content/blazeface/build --output-on-failure")
sh("python3 -m pip install -q onnx onnxruntime safetensors huggingface_hub scipy pillow xdsl nanobind && python3 -m pip install -q --no-deps -e /content/blazeface")

if Path("/content/megakernel_src.tar.gz").is_file() and not Path("/content/megakernel/src/megart/runtime/lib/libmegart.so").is_file():
    sh("rm -rf /content/megakernel && mkdir -p /content/megakernel && tar -xzf /content/megakernel_src.tar.gz -C /content/megakernel")
    sh("python3 /content/megakernel/scripts/build_native.py --in-place")
    if not Path("/content/megakernel/src/megart/runtime/lib/libmegart.so").is_file():
        raise RuntimeError("MegaRT native runtime libmegart.so missing after build_native.py --in-place")

shm_free = shutil.disk_usage("/dev/shm").free if Path("/dev/shm").is_dir() else 0
train_base = Path("/dev/shm/omni_train") if shm_free >= 20 * (1024 ** 3) else Path("/content/omni_train")
heldout_base = Path("/content/heldout_aflw2000")
train_base.mkdir(parents=True, exist_ok=True)
heldout_base.mkdir(parents=True, exist_ok=True)
Path("/content/omni_paths.json").write_text(
    f'{{"train_base": "{train_base}", "heldout_base": "{heldout_base}"}}',
    encoding="utf-8",
)

wider_dir = train_base / "widerface"
if not (wider_dir / "train" / "images").is_dir():
    sh(f"mkdir -p {wider_dir}/train {wider_dir}/val")
    sh(f"curl -fSL -o {wider_dir}/train/label.txt https://huggingface.co/datasets/yuuMQ/Retinaface_WiderFaceDataset/resolve/main/widerface/train/label.txt")
    sh(f"curl -fSL -o {wider_dir}/val/wider_val.txt https://huggingface.co/datasets/yuuMQ/Retinaface_WiderFaceDataset/resolve/main/widerface/val/wider_val.txt")
    sh("curl -fSL -o /content/WIDER_train.zip https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_train.zip")
    sh("curl -fSL -o /content/WIDER_val.zip https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_val.zip")
    sh(f"unzip -qo /content/WIDER_train.zip -d {wider_dir} && mv {wider_dir}/WIDER_train/images {wider_dir}/train/images && rmdir {wider_dir}/WIDER_train && rm -f /content/WIDER_train.zip")
    sh(f"unzip -qo /content/WIDER_val.zip -d {wider_dir} && mv {wider_dir}/WIDER_val/images {wider_dir}/val/images && rmdir {wider_dir}/WIDER_val && rm -f /content/WIDER_val.zip")

from huggingface_hub import hf_hub_download
scrfd_p = hf_hub_download("cromsc/scrfd-10g", "scrfd_10g_bnkps.onnx", local_dir=str(train_base / "scrfd"))
pose_tr_json = hf_hub_download("HoyerChou/DirectMHP", "train_300W_LP.json", local_dir=str(train_base / "pose_meta"))

lp_dir = train_base / "300w_lp_images"
if not lp_dir.is_dir() or not any(lp_dir.rglob("*.jpg")):
    lp_zip = hf_hub_download("HoyerChou/DirectMHP", "300W_LP.zip", local_dir="/content/zips")
    lp_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(lp_zip, "r") as zf:
        for member in zf.infolist():
            if member.filename.endswith(".jpg") and not member.filename.endswith("_flip.jpg"):
                zf.extract(member, lp_dir)
    Path(lp_zip).unlink(missing_ok=True)

wflw_dir = train_base / "wflw_train"
if not (wflw_dir / "labels.csv").is_file() or not (wflw_dir / "imgs").is_dir():
    wflw_tar = hf_hub_download("duongnguy/WFLW_augmented", "train_data.tar.gz", repo_type="dataset", local_dir="/content/zips")
    (wflw_dir / "imgs").mkdir(parents=True, exist_ok=True)
    with tarfile.open(wflw_tar, "r:gz") as tf:
        for member in tf.getmembers():
            if member.name.endswith("labels.csv"):
                src_f = tf.extractfile(member)
                if src_f is not None:
                    (wflw_dir / "labels.csv").write_bytes(src_f.read())
            elif member.isfile() and member.name.endswith("_0.png"):
                src_f = tf.extractfile(member)
                if src_f is not None:
                    (wflw_dir / "imgs" / Path(member.name).name).write_bytes(src_f.read())
    Path(wflw_tar).unlink(missing_ok=True)

# Strictly isolated held-out AFLW2000-3D (physically separate from train_base!)
aflw_json = hf_hub_download("HoyerChou/DirectMHP", "val_AFLW2000.json", local_dir=str(heldout_base))
aflw_img_dir = heldout_base / "images"
if not aflw_img_dir.is_dir() or not any(aflw_img_dir.rglob("*.jpg")):
    aflw_zip = hf_hub_download("HoyerChou/DirectMHP", "AFLW2000.zip", local_dir="/content/zips")
    aflw_img_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(aflw_zip, "r") as zf:
        zf.extractall(aflw_img_dir)
    Path(aflw_zip).unlink(missing_ok=True)

import torch
print(
    "[remote] Omni-32 Ready! GPU:",
    torch.cuda.get_device_name(0),
    "cap:",
    torch.cuda.get_device_capability(0),
    "bf16:",
    torch.cuda.is_bf16_supported(),
    "cpus:",
    os.cpu_count(),
    "train_base:",
    str(train_base),
    flush=True,
)
"""


class RemoteScriptError(RuntimeError):
    """A detached process exited unsuccessfully on a reachable VM."""


class TransportError(RuntimeError):
    """The CLI lost connectivity to the service or session."""


def env_clean() -> dict[str, str]:
    env = os.environ.copy()
    for k in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy"):
        env.pop(k, None)
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    return env


def run_colab(
    args: list[str],
    *,
    check: bool = False,
    quiet: bool = False,
    timeout: float = 240.0,
) -> tuple[int, str]:
    cmd = [COLAB, "--config", COLAB_CFG, *args]
    if not quiet:
        print("$", " ".join(cmd), flush=True)
    retryable = args and args[0] in ("download", "upload", "sessions")
    backoff = (2.0, 4.0, 8.0, 12.0) if retryable else ()
    for attempt in range(len(backoff) + 1):
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                env=env_clean(),
                check=False,
                timeout=timeout,
            )
            rc = res.returncode
            out = (res.stdout or "") + (res.stderr or "")
        except subprocess.TimeoutExpired as exc:
            rc = -124
            out = f"TIMEOUT after {timeout}s: {exc}"
        if out.strip() and not quiet:
            print(out.rstrip(), flush=True)
        if rc == 0:
            return rc, out
        message = out.lower()
        transient = rc == -124 or any(term in message for term in (
            "ssleoferror", "sslerror", "unexpected_eof_while_reading", "max retries exceeded",
            "httpsconnectionpool", "remotedisconnected", "connection reset", "timed out",
            "connection refused", "broken pipe", "502 bad gateway", "503 service unavailable",
            "504 gateway",
        ))
        if not transient or attempt == len(backoff):
            break
        time.sleep(backoff[attempt])
    if check:
        if transient or any(term in message for term in (
            "session not found", "tunnel closed", "disconnected", "session has terminated",
        )):
            raise TransportError(out)
        raise RuntimeError(f"Command failed ({rc}): {' '.join(cmd)}\n{out}")
    return rc, out


def _tar_filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
    name = ti.name
    if (
        "__pycache__" in name
        or ".egg-info" in name
        or "web/model" in name
        or name.endswith((".pyc", ".pyo", ".dylib", ".so", ".a", ".o"))
    ):
        return None
    return ti


def build_source_tarballs() -> None:
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    include_items = (
        "CMakeLists.txt",
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "include",
        "csrc",
        "src",
        "workloads",
        "benchmarks",
        "tests",
        "artifacts/colab_l4/orchestrate_l4.py",
        "artifacts/colab_l4/checkpoints.py",
        "docs",
    )
    with tarfile.open(SRC_TAR, "w:gz") as tf:
        for rel in include_items:
            p = REPO_ROOT / rel
            if p.exists():
                tf.add(p, arcname=rel, filter=_tar_filter)
    print(f"[local] Packed {SRC_TAR} ({SRC_TAR.stat().st_size / 1024:.1f} KB)", flush=True)

    if MEGAKERNEL_ROOT.is_dir():
        mk_items = (
            "CMakeLists.txt",
            "pyproject.toml",
            "README.md",
            "LICENSE",
            "NOTICE",
            "cmake",
            "include",
            "csrc",
            "src",
            "tests/cpp",
            "scripts/build_native.py",
            "third_party/cutlass/include",
        )
        with tarfile.open(MEGART_TAR, "w:gz") as tf:
            for rel in mk_items:
                p = MEGAKERNEL_ROOT / rel
                if p.exists():
                    tf.add(p, arcname=rel, filter=_tar_filter)
        print(f"[local] Packed {MEGART_TAR} ({MEGART_TAR.stat().st_size / 1024:.1f} KB)", flush=True)


def _sync_best(stage: str, *, required: bool = False) -> None:
    import torch

    dst = OUT_ROOT / f"stage_{stage}" / f"best_stage_{stage}_ema.pt"
    tmp = dst.with_suffix(".pt.snap")
    tmp.unlink(missing_ok=True)
    rc, _ = run_colab(
        ["download", "-s", SESSION, f"/content/out_{PREFIX}{stage}/{dst.name}", str(tmp)],
        check=required, quiet=True, timeout=240.0,
    )
    if rc == 0 and tmp.is_file():
        ckpt = torch.load(tmp, map_location="cpu")
        if (ckpt.get("stage") != stage or ckpt.get("profile") != "omni" or not ckpt.get("ema")
                or ckpt.get("config", {}).get("tier", "nano") != TIER):
            raise RuntimeError("Invalid Stage A best checkpoint")
        if stage == "a2" and not _valid_a2_handoff(ckpt):
            raise RuntimeError("Incomplete A2 handoff checkpoint")
        tmp.replace(dst)
    elif required:
        raise RuntimeError("Missing Stage A handoff checkpoint")


def _upload_checkpoints() -> None:
    stages = ("stage_a", "stage_b")
    if TIER == "apex":
        checkpoints.prepare_local(OUT_ROOT, "a2", STAGE_A2_EPOCHS)
        checkpoints.prepare_local(OUT_ROOT, "b", STAGE_B_EPOCHS)
        progress = local_stage_epoch("stage_a2")
        live = (OUT_ROOT / "stage_a2/latest_checkpoint.pt").is_file()
        seed = None if live or progress == STAGE_A2_EPOCHS else checkpoints.local_seed(OUT_ROOT)
        stages = ("stage_a2", "stage_b") if progress or seed else ("stage_a", "stage_a2", "stage_b")
        if seed:
            run_colab(["upload", "-s", SESSION, str(seed), f"/content/{checkpoints.SEED_NAME}"],
                      check=True, timeout=240.0)
    for stage_name in stages:
        latest = OUT_ROOT / stage_name / "latest_checkpoint.pt"
        if latest.is_file():
            if local_stage_epoch(stage_name) == 0:
                continue
            run_colab(["upload", "-s", SESSION, str(latest), f"/content/resume_{PREFIX}{stage_name}.pt"],
                      check=True, timeout=240.0)
    for stage_name in stages[:-1]:
        best = OUT_ROOT / stage_name / f"best_{stage_name}_ema.pt"
        if best.is_file():
            epoch = local_stage_epoch(stage_name)
            if stage_name == "stage_a2":
                # A final latest can arrive before its matching best on an interrupted sync.
                if epoch < STAGE_A2_EPOCHS or _a2_handoff((best,)) is None:
                    continue
            elif not 0 < _checkpoint_epoch(best, stage_name) <= epoch:
                raise RuntimeError(f"Inconsistent {stage_name} handoff checkpoint")
            run_colab(["upload", "-s", SESSION, str(best), f"/content/best_{PREFIX}{stage_name}_ema.pt"],
                      check=True, timeout=240.0)


def _try_incremental_sync(stage: str) -> None:
    """Atomically snapshot remote `latest_checkpoint.pt` and `metrics.jsonl` mid-chunk."""
    local_stage_dir = OUT_ROOT / f"stage_{stage}"
    local_stage_dir.mkdir(parents=True, exist_ok=True)
    snap_p = local_stage_dir / "latest_checkpoint.pt.snap"
    snap_p.unlink(missing_ok=True)
    rc_c, _ = run_colab(
        ["download", "-s", SESSION, f"/content/out_{PREFIX}{stage}/latest_checkpoint.pt", str(snap_p)],
        quiet=True,
        timeout=240.0,
    )
    if rc_c == 0 and snap_p.is_file():
        try:
            progress = _checkpoint_epoch(snap_p, f"stage_{stage}")
            if progress > 0 and progress >= local_stage_epoch(f"stage_{stage}"):
                snap_p.replace(local_stage_dir / "latest_checkpoint.pt")
        except Exception:
            snap_p.unlink(missing_ok=True)
    else:
        snap_p.unlink(missing_ok=True)

    if stage == "a" and TIER == "nano":
        _sync_best(stage)
    rem_m = local_stage_dir / "metrics.jsonl.snap"
    rem_m.unlink(missing_ok=True)
    rc_m, _ = run_colab(
        ["download", "-s", SESSION, f"/content/out_{PREFIX}{stage}/metrics.jsonl", str(rem_m)],
        quiet=True,
        timeout=35.0,
    )
    if rc_m == 0 and rem_m.is_file():
        _merge_remote_metrics(local_stage_dir / "metrics.jsonl", rem_m)


def _write_keepalive() -> Path:
    path = STAGE_DIR / "_kernel_keepalive.py"
    path.write_text("import time; time.sleep(0.1); print('ka', int(time.time()))\n", encoding="utf-8")
    return path


def _ping_kernel(path: Path, timeout: float = 25.0) -> None:
    run_colab(
        ["exec", "-s", SESSION, "-f", str(path), "--timeout", "12"],
        quiet=True,
        timeout=timeout,
    )


def run_detached_remote_script(
    local_script: Path,
    tag: str,
    *,
    poll_seconds: int = 25,
    sync_stage: str | None = None,
) -> bool:
    """Upload `local_script`, launch detached once, keep kernel alive, and poll via HTTPS."""
    remote_py = f"/content/_{tag}.py"
    run_colab(["upload", "-s", SESSION, str(local_script), remote_py], check=True, timeout=240.0)

    launch_code = f"""
import json, os, signal, subprocess, time
from pathlib import Path

pid_p = Path("/content/_{tag}.pid")
rc_p = Path("/content/_{tag}.rc")
hb_p = Path("/content/_{tag}.hb")
log_p = Path("/content/_{tag}.log")
if pid_p.is_file():
    try:
        os.killpg(int(pid_p.read_text().strip()), signal.SIGKILL)
    except Exception:
        pass
rc_p.unlink(missing_ok=True)
hb_p.write_text(str(int(time.time())), encoding="utf-8")
log_fp = log_p.open("w", encoding="utf-8")
bash_cmd = (
    "python3 -u {remote_py} & "
    "CPID=$!; "
    "(while kill -0 $CPID 2>/dev/null; do date +%s > /content/_{tag}.hb; sleep 15; done) & "
    "wait $CPID; "
    "EC=$?; "
    "date +%s > /content/_{tag}.hb; "
    "echo $EC > /content/_{tag}.rc"
)
proc = subprocess.Popen(
    ["/bin/bash", "-lc", bash_cmd],
    stdout=log_fp,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
pid_p.write_text(str(proc.pid), encoding="utf-8")
print("LAUNCH_JSON:" + json.dumps({{"pid": proc.pid}}), flush=True)
"""
    launch_file = STAGE_DIR / f"_launch_{tag}.py"
    launch_file.write_text(launch_code, encoding="utf-8")
    launched = False
    for retry in range(5):
        rc_l, out_l = run_colab(
            ["exec", "-s", SESSION, "-f", str(launch_file), "--timeout", "45"],
            quiet=True,
            timeout=65.0,
        )
        if rc_l == 0 and "LAUNCH_JSON:" in out_l:
            print(f"[local] Launched detached {tag} on VM: {out_l.strip()}", flush=True)
            launched = True
            break
        print(f"[local] Launch retry #{retry + 1}/5 for {tag} (rc={rc_l})", flush=True)
        time.sleep(3)
    if not launched:
        if rc_l == -124 or any(s in out_l.lower() for s in ("timeout", "tunnel", "disconnected", "session not found")):
            return False
        raise RemoteScriptError(f"Could not launch {tag}: {out_l[-2000:]}")

    offset = 0
    local_log_tmp = STAGE_DIR / f"_remote_{tag}.log.tmp"
    local_rc_tmp = STAGE_DIR / f"_remote_{tag}.rc.tmp"
    local_hb_tmp = STAGE_DIR / f"_remote_{tag}.hb.tmp"
    ka_file = _write_keepalive()
    stale_hb_checks = 0
    last_hb_val = ""
    poll_iter = 0

    while True:
        time.sleep(poll_seconds)
        poll_iter += 1
        if poll_iter % 3 == 0:
            # Refresh Colab Jupyter kernel activity timestamp every ~75s (<20m idle reaper).
            _ping_kernel(ka_file)
        local_log_tmp.unlink(missing_ok=True)
        rc_dl, _ = run_colab(
            ["download", "-s", SESSION, f"/content/_{tag}.log", str(local_log_tmp)],
            quiet=True,
            timeout=45.0,
        )
        if rc_dl == 0 and local_log_tmp.is_file():
            raw = local_log_tmp.read_bytes()
            if len(raw) > offset:
                chunk = raw[offset:].decode("utf-8", "replace")
                print(chunk, end="" if chunk.endswith("\n") else "\n", flush=True)
                offset = len(raw)

        local_rc_tmp.unlink(missing_ok=True)
        rc_stat, _ = run_colab(
            ["download", "-s", SESSION, f"/content/_{tag}.rc", str(local_rc_tmp)],
            quiet=True,
            timeout=35.0,
        )
        if rc_stat == 0 and local_rc_tmp.is_file():
            rc_txt = local_rc_tmp.read_text(encoding="utf-8", errors="replace").strip()
            if rc_txt:
                local_log_tmp.unlink(missing_ok=True)
                rc_dl2, _ = run_colab(
                    ["download", "-s", SESSION, f"/content/_{tag}.log", str(local_log_tmp)],
                    quiet=True,
                    timeout=45.0,
                )
                if rc_dl2 == 0 and local_log_tmp.is_file():
                    raw2 = local_log_tmp.read_bytes()
                    if len(raw2) > offset:
                        chunk2 = raw2[offset:].decode("utf-8", "replace")
                        print(chunk2, end="" if chunk2.endswith("\n") else "\n", flush=True)
                if rc_txt != "0":
                    tail = "Remote log unavailable"
                    if rc_dl2 == 0 and local_log_tmp.is_file():
                        tail = "\n".join(raw2.decode("utf-8", "replace").splitlines()[-80:])
                    print(f"[local] {tag} failed (exit {rc_txt}), last 80 lines:\n{tail}", flush=True)
                    raise RemoteScriptError(f"Remote {tag} exited with status {rc_txt}")
                print(f"[local] Remote {tag} completed with exit_rc=0", flush=True)
                return True

        if sync_stage in ("a", "a2", "b") and poll_iter % 4 == 0:
            _try_incremental_sync(sync_stage)
        local_hb_tmp.unlink(missing_ok=True)
        rc_hb, _ = run_colab(
            ["download", "-s", SESSION, f"/content/_{tag}.hb", str(local_hb_tmp)],
            quiet=True,
            timeout=35.0,
        )
        if rc_hb == 0 and local_hb_tmp.is_file():
            hb_val = local_hb_tmp.read_text(encoding="utf-8", errors="replace").strip()
            if hb_val and hb_val != last_hb_val:
                last_hb_val = hb_val
                stale_hb_checks = 0
            else:
                stale_hb_checks += 1
        else:
            stale_hb_checks += 1

        if stale_hb_checks >= 10:
            print(f"[local] Remote {tag} heartbeat stalled ({stale_hb_checks} checks); treating VM as lost", flush=True)
            return False


def local_stage_epoch(stage_name: str) -> int:
    path = OUT_ROOT / stage_name / "latest_checkpoint.pt"
    if TIER == "apex" and stage_name in ("stage_a2", "stage_b"):
        stage = stage_name.removeprefix("stage_")
        if path.is_file():
            state = checkpoints.load(path)
            if (state.get("stage") != stage or state.get("config", {}).get("tier") != "apex"
                    or state.get("stage_a2_epochs") == STAGE_A2_EPOCHS):
                return _checkpoint_epoch(path, stage_name)
        if stage == "a2":
            best = path.with_name("best_stage_a2_ema.pt")
            if best.is_file() and _valid_a2_handoff(checkpoints.load(best)):
                return STAGE_A2_EPOCHS
        return 0
    if TIER == "apex" and not path.is_file() and stage_name == "stage_a":
        best = path.with_name("best_stage_a_ema.pt")
        if best.is_file() and checkpoints.load(best).get("epoch") == APEX_STAGE_A_EPOCHS:
            return _checkpoint_epoch(best, stage_name)
    return _checkpoint_epoch(path, stage_name)


def _valid_a2_handoff(ckpt: dict) -> bool:
    return (ckpt.get("epoch") == STAGE_A2_EPOCHS
            and checkpoints.current(ckpt, "a2", STAGE_A2_EPOCHS))


def _a2_handoff(options: tuple[Path, ...]) -> Path | None:
    """Check the terminal A2 horizon even when only a latest file survived."""
    import torch

    for path in options:
        if path.is_file() and _valid_a2_handoff(torch.load(path, map_location="cpu", weights_only=True)):
            return path
    return None


def _checkpoint_epoch(ckpt_p: Path, stage_name: str) -> int:
    if not ckpt_p.is_file():
        return 0
    import torch

    expected_stage = {"stage_a": "a", "stage_a2": "a2", "stage_b": "b"}[stage_name]
    ckpt = torch.load(ckpt_p, map_location="cpu")
    if ckpt.get("config", {}).get("tier", "nano") != TIER:
        raise RuntimeError(f"Unexpected checkpoint tier at {ckpt_p}")
    actual_stage = str(ckpt.get("stage", "")).lower()
    actual_profile = str(ckpt.get("profile", "")).lower()
    if actual_stage != expected_stage or actual_profile != "omni" or not ckpt.get("ema") or not ckpt.get("model"):
        raise RuntimeError(
            f"Checkpoint provenance mismatch at {ckpt_p}: stage={actual_stage!r} "
            f"(expected {expected_stage!r}), profile={actual_profile!r} (expected 'omni')"
        )
    epoch = int(ckpt.get("epoch", 0))
    if TIER == "apex" and expected_stage in ("a2", "b"):
        horizon = STAGE_A2_EPOCHS if expected_stage == "a2" else STAGE_B_EPOCHS
        if expected_stage == "a2" and checkpoints.is_seed(ckpt):
            return 0
        if not checkpoints.current(ckpt, expected_stage, horizon):
            raise RuntimeError(f"Invalid protected training checkpoint at {ckpt_p}")
    return epoch


def _apex_accuracy_met(summary: dict) -> bool:
    from workloads.evaluation.acceptance import apex_accuracy_met

    return apex_accuracy_met(summary)


def _apex_protocol_met(acc: dict) -> bool:
    from blazeface.config import QualityCalibration

    protocol = acc.get("fixed_640_protocol", {})
    if (protocol.get("artifact") != "o2m/onnx/detector-fp16.onnx"
            or protocol.get("input_size") != 640 or protocol.get("passes") != 1
            or protocol.get("tta") is not False or acc.get("quality_calibration_source") != "wider_train"
            or acc.get("curriculum") != checkpoints.CURRICULUM
            or acc.get("stage_a_epochs") != APEX_STAGE_A_EPOCHS
            or acc.get("stage_a2_epochs") != STAGE_A2_EPOCHS or acc.get("stage_b_epochs") != STAGE_B_EPOCHS):
        return False
    try:
        quality = QualityCalibration.from_metadata(protocol.get("quality_calibration"))
    except (TypeError, ValueError):
        return False
    fixed = acc["wider_fixed_640"]["o2m_nms"]
    return (quality.flags == 7 and fixed.get("nms_free") is False
            and fixed.get("output_overflow_total") == 0)


def has_verified_final_acceptance() -> bool:
    acc_p = OUT_ROOT / "final_omni32_acceptance.json"
    if not acc_p.is_file():
        return False
    acc = json.loads(acc_p.read_text(encoding="utf-8"))
    if acc.get("tier", "nano") != TIER:
        return False
    if TIER == "apex" and (not _apex_accuracy_met(acc) or not _apex_protocol_met(acc)):
        return False
    fp16_limit = checkpoints.FP16_LIMIT if TIER == "apex" else 500_000
    for resolution in ("wider_fixed_640", "wider_dynamic"):
        for mode in ("o2m_nms", "o2o_nms", "o2o_nms_free"):
            report = acc.get(resolution, {}).get(mode, {})
            if report.get("images_evaluated") != 3226 or report.get("workspace_overflow_total") != 0:
                return False
    for mode in ("o2m_nms", "o2o_nms", "o2o_nms_free"):
        report = acc.get("aflw2000_3d", {}).get(mode, {})
        if report.get("total_images") != 1988 or report.get("angle_eligible_images") != 1965:
            return False
        if set(report.get("yaw_bucket_euler_mae_deg", {})) != {"0_30", "30_60", "60_99"}:
            return False
    for source in ("o2o", "o2m"):
        folder = OUT_ROOT / "hub_bundle"
        if source == "o2m":
            folder /= "o2m"
        config = folder / "config.json"
        if not config.is_file():
            return False
        meta = json.loads(config.read_text(encoding="utf-8"))
        if meta.get("tier", "nano") != TIER:
            return False
        if TIER == "apex" and meta.get("quality_calibration") != acc["fixed_640_protocol"]["quality_calibration"]:
            return False
        if TIER == "apex" and not checkpoints.apex_artifact(meta):
            return False
        if TIER == "nano" and meta.get("deploy_params") != 234_080:
            return False
        if meta.get("o2o_capable") is not (source == "o2o"):
            return False
        for key, name, limit in (
            ("onnx_fp32_bytes", "onnx/detector.onnx", 2 * fp16_limit),
            ("onnx_fp16_bytes", "onnx/detector-fp16.onnx", fp16_limit),
            ("safetensors_fp16_bytes", "model.safetensors", fp16_limit),
        ):
            path = folder / name
            if not path.is_file() or not 0 < path.stat().st_size < limit:
                return False
            if TIER == "apex" and source == "o2m" and key == "onnx_fp16_bytes":
                if hashlib.sha256(path.read_bytes()).hexdigest() != acc["fixed_640_protocol"].get("sha256"):
                    return False
            if path.stat().st_size != acc.get("artifact_sizes", {}).get(source, {}).get(key):
                return False
    benchmark = acc.get("megart_cuda", {})
    cap = benchmark.get("gpu_capability")
    if (benchmark.get("compiled") is not True or benchmark.get("num_stages") != 1
            or benchmark.get("spill_hbm_bytes") != 0 or not isinstance(cap, list)
            or len(cap) != 2 or not all(type(v) is int and v >= 0 for v in cap)):
        return False
    if cap != [8, 9]:
        if TIER == "apex":
            return False
        return (
            benchmark.get("available") is False
            and benchmark.get("execution_skipped_reason")
            == f"MegaRT CONV2D persistent kernel targets sm_89; allocated GPU is sm_{cap[0]}{cap[1]}"
        )
    if TIER == "apex":
        relative = benchmark.get("relative_l2_vs_pytorch_fp16")
        if type(relative) not in (int, float) or not 0 <= relative <= 0.05:
            return False
    latency = benchmark.get("megart_cuda_ms")
    return (
        benchmark.get("available") is True
        and type(latency) in (float, int) and math.isfinite(latency) and latency > 0
    )


def _recover_warm_seed() -> None:
    """Recover a higher-priority VM seed before uploading a local fallback."""
    if TIER != "apex" or local_stage_epoch("stage_a2"):
        return
    local = checkpoints.local_seed(OUT_ROOT)
    priority = checkpoints.seed_priority(checkpoints.load(local)) if local else 0
    if priority == 3:
        return
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = OUT_ROOT / "apex_warm_seed.pt.download"
    try:
        for name in ("out_apex_a2/best_stage_a2_ema.pt", "out_apex_a2/latest_checkpoint.pt",
                     checkpoints.SEED_NAME, "best_apex_stage_a2_ema.pt", "resume_apex_stage_a2.pt"):
            tmp.unlink(missing_ok=True)
            rc, _ = run_colab(["download", "-s", SESSION, f"/content/{name}", str(tmp)],
                              quiet=True, timeout=120.0)
            if rc or not tmp.is_file():
                continue
            state = checkpoints.load(tmp)
            rank = checkpoints.seed_priority(state)
            if rank > priority:
                checkpoints.preserve_seed(OUT_ROOT, tmp)
                priority = rank
                if priority == 3:
                    return
    finally:
        tmp.unlink(missing_ok=True)


def provision_and_bootstrap(attempt: int, l4_priority_every: int = 1, *, l4_only: bool = False) -> bool:
    """Reuse the named session or try a new allocation and bootstrap it.

    Args:
        attempt: One-based attempt since the last successful bootstrap.
        l4_priority_every: Full sweep interval. Values at most one always sweep.
        l4_only: Restrict new allocations to standard-memory L4 on every attempt.

    Returns:
        Whether the session is ready for training.
    """
    rc_s, out_s = run_colab(["sessions"], quiet=(attempt > 1))
    has_session = rc_s == 0 and SESSION in out_s
    if not has_session:
        allocated = False
        statuses: list[str] = []
        candidates = GPU_CANDIDATES
        if l4_only:
            candidates = (("L4", False),)
        elif l4_priority_every > 1 and attempt % l4_priority_every:
            candidates = GPU_CANDIDATES[:1]
        for gpu_tier, high_mem in candidates:
            args = ["new", "--gpu", gpu_tier, "-s", SESSION]
            label = f"{gpu_tier}{'+HM' if high_mem else ''}"
            if high_mem:
                args.append("--high-mem")
            rc, out = run_colab(args, quiet=True)
            if rc == 0:
                ts = datetime.now().strftime("%H:%M:%S")
                print(f"[local] {ts} Allocated Colab {label} on attempt #{attempt}!\n{out.strip()}", flush=True)
                allocated = True
                break
            code = "503" if "503" in out else ("412" if "precondition" in out.lower() else "err")
            statuses.append(f"{label}:{code}")
        if not allocated:
            ts = datetime.now().strftime("%H:%M:%S")
            print(
                f"[local] {ts} Attempt #{attempt} pools busy ({', '.join(statuses)})",
                flush=True,
            )
            return False

    if has_session:
        probe_rc_p = STAGE_DIR / "_probe_boot.rc"
        probe_paths_p = STAGE_DIR / "_probe_omni_paths.json"
        probe_rc_p.unlink(missing_ok=True)
        probe_paths_p.unlink(missing_ok=True)
        r1, _ = run_colab(
            ["download", "-s", SESSION, "/content/_boot_omni.rc", str(probe_rc_p)],
            quiet=True,
            timeout=35.0,
        )
        r2, _ = run_colab(
            ["download", "-s", SESSION, "/content/omni_paths.json", str(probe_paths_p)],
            quiet=True,
            timeout=35.0,
        )
        if r1 == 0 and probe_rc_p.is_file() and probe_rc_p.read_text().strip() not in ("", "0"):
            raise RemoteScriptError(f"Prior bootstrap exited with status {probe_rc_p.read_text().strip()}")
        if r1 == 0 and r2 == 0 and probe_rc_p.is_file() and probe_rc_p.read_text().strip() == "0":
            run_colab(
                ["upload", "-s", SESSION, str(SRC_TAR), f"/content/{SRC_TAR.name}"],
                check=True,
                timeout=240.0,
            )
            _recover_warm_seed()
            _upload_checkpoints()
            print("[local] Verified live bootstrapped session; jumping straight to training!", flush=True)
            return True

    try:
        run_colab(
            ["upload", "-s", SESSION, str(SRC_TAR), f"/content/{SRC_TAR.name}"],
            check=True,
        )
        if MEGART_TAR.is_file():
            run_colab(
                ["upload", "-s", SESSION, str(MEGART_TAR), f"/content/{MEGART_TAR.name}"],
                check=True,
            )

        _upload_checkpoints()

        boot_script = STAGE_DIR / "_remote_boot_omni.py"
        bootstrap = REMOTE_BOOTSTRAP.replace("blazeface_omni32_src.tar.gz", SRC_TAR.name)
        boot_script.write_text(bootstrap.replace("megakernel_src.tar.gz", MEGART_TAR.name), encoding="utf-8")
        if not run_detached_remote_script(boot_script, "boot_omni", poll_seconds=12):
            print("[local] Bootstrap failed on allocated VM; stopping session immediately...", flush=True)
            run_colab(["stop", "-s", SESSION])
            return False
        return True
    except TransportError as exc:
        print(f"[local] Upload/bootstrap exception ({exc}); stopping session immediately...", flush=True)
        run_colab(["stop", "-s", SESSION])
        return False


def _merge_remote_metrics(local_jsonl: Path, remote_jsonl: Path) -> None:
    if not remote_jsonl.is_file():
        return
    existing = local_jsonl.read_text(encoding="utf-8").splitlines() if local_jsonl.is_file() else []
    seen = {(json.loads(ln).get("stage", ""), json.loads(ln)["epoch"]) for ln in existing if ln.strip()}
    local_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with local_jsonl.open("a", encoding="utf-8") as fp:
        for ln in remote_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            key = (obj.get("stage", ""), obj["epoch"])
            if key not in seen:
                fp.write(ln + "\n")
                seen.add(key)
    remote_jsonl.unlink(missing_ok=True)


def _discard_stale_apex_a2(content: Path) -> None:
    """Archive obsolete Apex polish state before comparing remote resume epochs."""
    _archive_incompatible_stage(content, "a2", STAGE_A2_EPOCHS)


def _archive_incompatible_stage(content: Path, stage: str, epochs: int) -> None:
    """Archive earlier curricula while retaining valid warm seeds."""
    checkpoints.archive_remote(content, stage, epochs)


def run_stage_chunk_on_vm(
    stage: str,
    cur_epoch: int,
    target_epoch: int,
    total_epochs: int,
) -> bool:
    is_final_b = stage == "b" and target_epoch >= total_epochs
    eval_subset = 0 if target_epoch >= total_epochs or (TIER == "apex" and stage == "a" and target_epoch % 28 == 0) else 400
    lr_val = {"a": "0.003", "a2": "0.00045", "b": "0.002" if TIER == "apex" else "0.001"}[stage]
    close_m = (28 if TIER == "apex" else 25) if stage == "a" else 20

    if stage == "a2":
        close_m = 0
    chunk_code = f"""
import json, os, subprocess, sys, time
from pathlib import Path
subprocess.run("tar -xzf /content/{SRC_TAR.name} -C /content/blazeface", shell=True, check=True)
# A reused VM can still have the pre-calibration native library.
subprocess.run(["cmake", "--build", "/content/blazeface/build", "-j"], check=True)
sys.path.insert(0, "/content/blazeface/src")
sys.path.insert(0, "/content/blazeface")
if Path("/content/megakernel/src").is_dir():
    sys.path.insert(0, "/content/megakernel/src")

if "{TIER}" == "apex" and "{stage}" in ("a2", "b"):
    from artifacts.colab_l4.orchestrate_l4 import _discard_stale_apex_a2
    _discard_stale_apex_a2(Path("/content"))
    if "{stage}" == "b":
        from artifacts.colab_l4.orchestrate_l4 import _archive_incompatible_stage
        _archive_incompatible_stage(Path("/content"), "b", {STAGE_B_EPOCHS})

paths = json.loads(Path("/content/omni_paths.json").read_text(encoding="utf-8"))
train_base = Path(paths["train_base"])
heldout_base = Path(paths["heldout_base"])
out_dir = Path("/content/out_{PREFIX}{stage}")

best_a = Path("/content/out_{PREFIX}a/best_stage_a_ema.pt")
uploaded_a = Path("/content/best_{PREFIX}stage_a_ema.pt")
best_a2 = Path("/content/out_{PREFIX}a2/best_stage_a2_ema.pt")
uploaded_a2 = Path("/content/best_{PREFIX}stage_a2_ema.pt")
resume_args = []
resume_epoch = 0
local_resume = out_dir / "latest_checkpoint.pt"
uploaded_resume = Path("/content/resume_{PREFIX}stage_{stage}.pt")
if local_resume.is_file() or uploaded_resume.is_file():
    import torch
    candidates = [p for p in (local_resume, uploaded_resume) if p.is_file()]
    newest = max(candidates, key=lambda p: int(torch.load(p, map_location="cpu", weights_only=True)["epoch"]))
    resume_epoch = int(torch.load(newest, map_location="cpu", weights_only=True)["epoch"])
    resume_args = ["--resume-from", str(newest)]
elif "{stage}" in ("a2", "b"):
    if "{stage}" == "b" and "{TIER}" == "apex":
        # Final A2 latest and best contain the same train-fitted EMA. This also
        # handles a VM interruption between the two checkpoint downloads.
        options = (best_a2, uploaded_a2, Path("/content/out_{PREFIX}a2/latest_checkpoint.pt"),
                   Path("/content/resume_{PREFIX}stage_a2.pt"))
    else:
        options = (best_a, uploaded_a)
        if "{TIER}" == "nano":
            options += (Path("/content/out_{PREFIX}a/latest_checkpoint.pt"),
                        Path("/content/resume_{PREFIX}stage_a.pt"))
    if "{stage}" == "a2":
        from workloads.training.protection import epoch_224_checkpoint
        from artifacts.colab_l4 import checkpoints
        prior = checkpoints.select_seed((Path("/content") / checkpoints.SEED_NAME,))
        if prior is None:
            prior = epoch_224_checkpoint(options + (Path("/content/out_{PREFIX}a/latest_checkpoint.pt"),
                                                    Path("/content/resume_{PREFIX}stage_a.pt")))
    elif "{TIER}" == "apex":
        from artifacts.colab_l4.orchestrate_l4 import _a2_handoff
        prior = _a2_handoff(options)
    else:
        prior = next((p for p in options if p.is_file()), None)
    if prior is None:
        raise RuntimeError("Missing preceding EMA for stage {stage}")
    resume_args = ["--resume-from", str(prior), "--reset-optimizer"]

if "{TIER}" == "apex" and "{stage}" in ("a2", "b") and resume_epoch < {cur_epoch}:
    raise RuntimeError("VM checkpoint is behind the last synchronized epoch")

extra_stage_args = []
if "{TIER}" != "apex" or "{stage}" != "b":
    extra_stage_args += ["--scrfd-onnx-path", str(train_base / "scrfd" / "scrfd_10g_bnkps.onnx")]
if "{stage}" == "b":
    extra_stage_args += [
        "--pose-300w-lp-json", str(train_base / "pose_meta" / "train_300W_LP.json"),
        "--pose-300w-lp-dir", str(train_base / "300w_lp_images"),
        "--wflw-list-txt", str(train_base / "wflw_train" / "labels.csv"),
        "--wflw-images-dir", str(train_base / "wflw_train" / "imgs"),
        "--aflw2000-json", str(heldout_base / "val_AFLW2000.json"),
        "--aflw2000-dir", str(heldout_base / "images"),
    ]

cmd = [
    sys.executable, "-m", "workloads.training.trainer",
    "--stage", "{stage}",
    "--tier", "{TIER}",
    "--profile", "omni",
    "--dataset-root", str(train_base / "widerface"),
    "--ground-truth-dir", "/content/blazeface/benchmarks/ground_truth",
    "--output-dir", str(out_dir),
    "--input-size", "640",
    "--epochs", "{total_epochs}",
    "--stop-at-epoch", "{target_epoch}",
    "--batch-size", "64",
    "--num-workers", str(min(10, max(8, (os.cpu_count() or 8) - 2)) if (os.cpu_count() or 4) >= 12 else 6),
    "--lr", "{lr_val}",
    "--warmup-epochs", "{5 if stage == 'a' else 3}",
    "--close-mosaic-epochs", "{close_m}",
    "--eval-interval", "{28 if stage == 'a' else 20}",
    "--eval-subset-images", "{eval_subset}",
    "--device", "cuda",
    *extra_stage_args,
    *resume_args,
]
print("[remote] Running:", " ".join(cmd), flush=True)
if resume_epoch < {target_epoch}:
    subprocess.run(cmd, cwd="/content/blazeface", check=True)
else:
    # The VM can be ahead after an interrupted checkpoint download.
    import shutil
    out_dir.mkdir(parents=True, exist_ok=True)
    if newest != local_resume:
        shutil.copyfile(newest, local_resume)
    (out_dir / "metrics.jsonl").touch()

if {str(is_final_b)}:
    import torch
    from dataclasses import asdict, replace
    from blazeface.compile import compile_detector
    from blazeface.config import DetectorConfig, QualityCalibration
    from blazeface.integrations import export_huggingface_bundle
    from blazeface.integrations.hub import record_bundle_metrics
    from blazeface.types import CompileTarget, HeadProfile
    from workloads.detection import RepBlazeDetector
    from workloads.evaluation.acceptance import evaluate_folded_branches
    from workloads.training import SCRFD_PYRAMID_CHANNELS

    ckpt = torch.load(out_dir / "latest_checkpoint.pt", map_location="cpu")
    if (ckpt["stage"] != "b" or int(ckpt["epoch"]) != {total_epochs}
            or ckpt.get("config", {{}}).get("tier", "nano") != "{TIER}"):
        raise RuntimeError("Final acceptance requires the completed Stage B checkpoint")
    cfg = DetectorConfig.{"apex_perception" if TIER == "apex" else "nano"}(
        input_height=640,
        input_width=640,
        profile=HeadProfile.OMNI,
        target=CompileTarget.ONNX_CPU,
    )
    if "{TIER}" == "apex":
        from artifacts.colab_l4 import checkpoints
        if not checkpoints.current(ckpt, "b", {STAGE_B_EPOCHS}):
            raise RuntimeError("Final Stage B checkpoint has incompatible curriculum or deployment shape")
        quality = QualityCalibration.from_metadata(ckpt.get("quality_calibration"))
        if quality.flags != 7 or ckpt.get("quality_calibration_source") != "wider_train":
            raise RuntimeError("Missing WIDER train calibration")
        cfg = replace(cfg, decode=replace(cfg.decode, quality_calibration=quality))
        if torch.cuda.get_device_capability(0) != (8, 9):
            raise RuntimeError("Apex acceptance requires live SM89 execution")
    m = RepBlazeDetector(
        cfg,
        with_aux_p2=True,
        with_dual_o2m=True,
        teacher_channels=SCRFD_PYRAMID_CHANNELS if any(k.startswith("kd_adapters.") for k in ckpt["ema"]) else 0,
    )
    m.load_state_dict(ckpt["ema"], strict=True)
    m.eval()
    source = "o2m" if "{TIER}" == "apex" else "o2o"
    deploy = m.export_deploy_model(head_source=source).cuda().half().eval()

    generator = torch.Generator(device="cuda").manual_seed(224)
    x_gpu = torch.rand(1, 3, 640, 640, device="cuda", dtype=torch.float16, generator=generator)
    for _ in range(30):
        with torch.inference_mode():
            ref_out = deploy(x_gpu)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(300):
        with torch.inference_mode():
            _ = deploy(x_gpu)
    torch.cuda.synchronize()
    gpu_fp16_ms = (time.perf_counter() - t0) * 1000.0 / 300.0

    cap = tuple(int(v) for v in torch.cuda.get_device_capability(0))
    sample_cpu = x_gpu.float().cpu().numpy()
    deploy_cpu = m.export_deploy_model(head_source=source).cpu().eval()
    mk_exe = compile_detector(deploy_cpu, replace(cfg, target=CompileTarget.MEGART_CUDA_SM89))
    plan = mk_exe.metadata
    num_stages = plan["num_stages"]
    spill_bytes = plan["spill_hbm_bytes"]
    if num_stages != 1 or spill_bytes != 0:
        raise RuntimeError(
            f"MegaRT CUDA_SM89 single-stage zero-spill invariant violated: stages={{num_stages}}, spill={{spill_bytes}}"
        )
    megart_cuda_report = {{
        "compiled": True,
        "target": CompileTarget.MEGART_CUDA_SM89.value,
        "timing_scope": "run_raw including host transfers and validation",
        "gpu_capability": list(cap),
        "num_stages": num_stages,
        "num_tasks": plan["num_tasks"],
        "l2_arena_bytes": plan["l2_arena_bytes"],
        "spill_hbm_bytes": spill_bytes,
    }}
    if cap == (8, 9):
        mk_sess = mk_exe.create_session()
        try:
            for _ in range(20):
                mk_out = mk_sess.run_raw(sample_cpu)
            torch.cuda.synchronize()
            t_mk = time.perf_counter()
            for _ in range(200):
                mk_out = mk_sess.run_raw(sample_cpu)
            torch.cuda.synchronize()
            mk_ms = (time.perf_counter() - t_mk) * 1000.0 / 200.0
            megart_cuda_report["memory_ledger"] = asdict(mk_sess.memory_ledger())
        finally:
            mk_sess.close()
        mk_t = torch.as_tensor(mk_out).float()
        if not bool(torch.isfinite(mk_t).all().item()):
            raise RuntimeError("MegaRT CUDA_SM89 kernel emitted non-finite output")
        reference = ref_out.float().cpu()
        if mk_t.shape != reference.shape or not torch.isfinite(reference).all():
            raise RuntimeError("Invalid FP16 reference or MegaRT output shape")
        difference = mk_t - reference
        max_diff = float(difference.abs().max())
        relative_l2 = float(difference.norm() / reference.norm().clamp_min(1e-6))
        if "{TIER}" == "apex" and not 0 <= relative_l2 <= 0.05:
            raise RuntimeError(f"MegaRT output disagrees with FP16 reference: relative L2={{relative_l2}}")
        megart_cuda_report.update({{
            "available": True,
            "megart_cuda_ms": round(mk_ms, 3),
            "megart_cuda_fps": round(1000.0 / mk_ms, 1),
            "max_abs_diff_vs_pytorch_fp16": round(max_diff, 5),
            "relative_l2_vs_pytorch_fp16": relative_l2,
        }})
    else:
        megart_cuda_report.update({{
            "available": False,
            "execution_skipped_reason": (
                f"MegaRT CONV2D persistent kernel targets sm_89; allocated GPU is sm_{{cap[0]}}{{cap[1]}}"
            ),
        }})
    print("[remote] MegaRT CUDA Omni-32 benchmark:", json.dumps(megart_cuda_report), flush=True)

    bundle = export_huggingface_bundle(m, out_dir / "hub_bundle", config=cfg)
    reports = evaluate_folded_branches(
        m, cfg, train_base / "widerface" / "val" / "images",
        Path("/content/blazeface/benchmarks/ground_truth"),
        heldout_base / "val_AFLW2000.json", heldout_base / "images",
        device=torch.device("cuda"), bundle_dir=bundle,
    )
    wider_nms = reports["wider_fixed_640"][source + "_nms"]
    wider_o2o = reports["wider_fixed_640"]["o2o_nms_free"]
    pose_nms = reports["aflw2000_3d"][source + "_nms"]
    pose_o2o = reports["aflw2000_3d"]["o2o_nms_free"]
    ledger = reports["memory_ledger"]
    fixed_o2m = reports["wider_fixed_640"]["o2m_nms"]
    apex_minimums = {APEX_AP_MINIMUMS!r}
    easy_met = fixed_o2m["easy_ap"] > 0.90
    if "{TIER}" == "apex":
        easy_met = fixed_o2m["easy_ap"] >= apex_minimums["easy_ap"]
    final_summary = {{
        **reports,
        "tier": "{TIER}",
        "single_pass_easy_target_met": easy_met,
        "profile": "omni",
        "curriculum": ckpt.get("curriculum"),
        "stage_a_epochs": {STAGE_A_EPOCHS},
        "stage_a2_epochs": {STAGE_A2_EPOCHS if TIER == 'apex' else 0},
        "quality_calibration_source": ckpt.get("quality_calibration_source"),
        "stage_b_epochs": int(ckpt["epoch"]),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "wider_easy_ap": round(wider_nms["easy_ap"], 4),
        "wider_medium_ap": round(wider_nms["medium_ap"], 4),
        "wider_hard_ap": round(wider_nms["hard_ap"], 4),
        "wider_nms_free_easy_ap": round(wider_o2o["easy_ap"], 4),
        "wider_nms_free_medium_ap": round(wider_o2o["medium_ap"], 4),
        "wider_nms_free_hard_ap": round(wider_o2o["hard_ap"], 4),
        "wider_eval_images": wider_nms["images_evaluated"],
        "pose_mae_deg": round(pose_nms["euler_mae_deg"], 3),
        "pose_geodesic_mae_deg": round(pose_nms["geodesic_mae_deg"], 3),
        "pose_pitch_mae_deg": round(pose_nms["pitch_mae_deg"], 3),
        "pose_yaw_mae_deg": round(pose_nms["yaw_mae_deg"], 3),
        "pose_roll_mae_deg": round(pose_nms["roll_mae_deg"], 3),
        "pose_nms_free_euler_mae_deg": round(pose_o2o["euler_mae_deg"], 3),
        "pose_recall": round(pose_nms["recall_rate"], 4),
        "rle_mean_scale_px": round(pose_nms["mean_scale_px"], 3),
        "rle_empirical_cov_4px": round(pose_nms["empirical_cov_4px"], 4),
        "rle_predicted_cov_4px": round(pose_nms["predicted_cov_4px"], 4),
        "pose_eval_images": pose_nms["images_evaluated"],
        "gpu_fp16_forward_ms": round(gpu_fp16_ms, 3),
        "gpu_fp16_fps": round(1000.0 / gpu_fp16_ms, 1),
        "megart_cuda": megart_cuda_report,
        "ort_cpu_plus_native_64b_decode_ms": round(wider_nms["mean_latency_ms"], 3),
        "memory_ledger": {{
            "live_storage_bytes": ledger["live_storage_bytes"],
            "allocated_bytes": int(torch.cuda.memory_allocated()),
            "reserved_bytes": int(torch.cuda.memory_reserved()),
            "native_workspace_bytes": ledger["native_workspace_bytes"],
        }},
    }}
    record_bundle_metrics(bundle, final_summary, "zineos/blazeface-omni")
    fp32_sz = (bundle / "onnx" / "detector.onnx").stat().st_size
    if fp32_sz >= {2 * checkpoints.FP16_LIMIT if TIER == 'apex' else 1_000_000}:
        raise RuntimeError(f"Exported FP32 ONNX exceeds tier budget: {{fp32_sz}} B")
    final_summary["onnx_fp32_bytes"] = fp32_sz
    sizes = {{}}
    for source, root in (("o2o", bundle), ("o2m", bundle / "o2m")):
        meta = json.loads((root / "config.json").read_text())
        if meta["o2o_capable"] is not (source == "o2o"):
            raise RuntimeError("Folded branch capability mismatch")
        if "{TIER}" == "apex" and (
            not checkpoints.apex_artifact(meta)
            or (root / "onnx/detector-fp16.onnx").stat().st_size >= checkpoints.FP16_LIMIT
            or (root / "model.safetensors").stat().st_size >= checkpoints.FP16_LIMIT
            or (root / "onnx/detector.onnx").stat().st_size >= 2 * checkpoints.FP16_LIMIT
        ):
            raise RuntimeError("Incompatible Apex graph or artifact size")
        sizes[source] = meta["artifacts"]
    final_summary["artifact_sizes"] = sizes
    (out_dir / "final_omni32_acceptance.json").write_text(
        json.dumps(final_summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    subprocess.run(
        "tar -czf /content/final_omni32_{PREFIX}bundle.tar.gz -C /content/out_{PREFIX}b hub_bundle final_omni32_acceptance.json metrics.jsonl latest_checkpoint.pt",
        shell=True,
        check=True,
    )
    print("[remote] FINAL OMNI-32 SUMMARY:", json.dumps(final_summary), flush=True)
"""
    chunk_script = STAGE_DIR / f"_remote_chunk_{PREFIX}{stage}.py"
    chunk_script.write_text(chunk_code, encoding="utf-8")
    try:
        return_ok = run_detached_remote_script(
            chunk_script, f"chunk_{PREFIX}{stage}", poll_seconds=25, sync_stage=stage
        )
    except TransportError:
        return False
    if not return_ok:
        return False

    local_stage_dir = OUT_ROOT / f"stage_{stage}"
    local_stage_dir.mkdir(parents=True, exist_ok=True)
    try:
        snapshot = local_stage_dir / "latest_checkpoint.pt.download"
        snapshot.unlink(missing_ok=True)
        run_colab(
            [
                "download",
                "-s",
                SESSION,
                f"/content/out_{PREFIX}{stage}/latest_checkpoint.pt",
                str(snapshot),
            ],
            check=True,
        )
        synced_ep = _checkpoint_epoch(snapshot, f"stage_{stage}")
        if synced_ep < max(target_epoch, local_stage_epoch(f"stage_{stage}")):
            raise RuntimeError(f"Invalid or stale downloaded checkpoint at epoch {synced_ep}")
        if stage == "a" or (stage == "a2" and target_epoch >= total_epochs):
            _sync_best(stage, required=target_epoch >= total_epochs)
        snapshot.replace(local_stage_dir / "latest_checkpoint.pt")
        rem_metrics = local_stage_dir / "metrics.jsonl.remote"
        run_colab(
            ["download", "-s", SESSION, f"/content/out_{PREFIX}{stage}/metrics.jsonl", str(rem_metrics)],
            check=True,
        )
        _merge_remote_metrics(local_stage_dir / "metrics.jsonl", rem_metrics)
        if is_final_b:
            bundle_tar = STAGE_DIR / f"final_omni32_{PREFIX}bundle.tar.gz"
            run_colab(
                ["download", "-s", SESSION, f"/content/{bundle_tar.name}", str(bundle_tar)],
                check=True,
            )
            with tarfile.open(bundle_tar, "r:gz") as tf:
                tf.extractall(OUT_ROOT, filter="data")
            if not has_verified_final_acceptance():
                if TIER == "apex":
                    summary = json.loads((OUT_ROOT / "final_omni32_acceptance.json").read_text())
                    if not _apex_accuracy_met(summary):
                        fixed = summary.get("wider_fixed_640", {}).get("o2m_nms", {})
                        actual = {metric: fixed.get(metric) for metric in APEX_AP_MINIMUMS}
                        mae = summary.get("aflw2000_3d", {}).get("o2m_nms", {}).get("euler_mae_deg")
                        raise RuntimeError(f"Apex fixed-640 O2M AP {actual}, floors {APEX_AP_MINIMUMS}, "
                                           f"Euler MAE {mae} (required < 7.5)")
                raise RuntimeError("Final acceptance bundle failed post-download verification")
            bundle = OUT_ROOT / "hub_bundle"
            web_model = REPO_ROOT / "web" / "model"
            web_model.mkdir(parents=True, exist_ok=True)
            web_config = web_model / "config.json"
            preserve_apex = (
                TIER != "apex"
                and web_config.is_file()
                and json.loads(web_config.read_text(encoding="utf-8")).get("tier") == "apex"
            )
            if not preserve_apex:
                if TIER == "apex":
                    shutil.copy2(bundle / "o2m/onnx/detector.onnx", web_model / "detector-o2m.onnx")
                shutil.copy2(bundle / "onnx/detector.onnx", web_model / "detector.onnx")
                shutil.copy2(bundle / "config.json", web_model / "config.json")
    except TransportError as exc:
        raise TransportError("Artifact sync failed after successful script exit") from exc
    return True


def teardown_own_session() -> None:
    stopped = False
    last_out = ""
    for _ in range(3):
        run_colab(["stop", "-s", SESSION])
        rc, out = run_colab(["sessions"])
        last_out = out
        if rc == 0 and SESSION not in out:
            stopped = True
            break
        time.sleep(2)
    run_colab(["usage"])
    if not stopped:
        raise RuntimeError(
            f"CRITICAL: Failed to confirm teardown of Colab session {SESSION}:\n{last_out}"
        )


def hold_warm_session(minutes: float, reason: str) -> None:
    """Keep the named session warm until release or expiry, then verify teardown.

    Args:
        minutes: Maximum lease duration in minutes.
        reason: Completion or failure context for the operator.
    """
    release = STAGE_DIR / "_release_hold"
    try:
        if release.is_file() or minutes <= 0 or not math.isfinite(minutes * 60):
            return
        deadline = time.monotonic() + minutes * 60
        rc, sessions = run_colab(["sessions"], quiet=True, timeout=min(90.0, minutes * 60))
        if rc or SESSION not in sessions or release.is_file():
            return
        print(
            f"[local] HOLDING WARM SESSION {SESSION} for up to {minutes:g} min ({reason}) "
            f"— touch {release} or run with --tier {TIER} --release-hold to stop immediately",
            flush=True,
        )
        keepalive = _write_keepalive()
        next_ping = time.monotonic()
        while not release.is_file():
            now = time.monotonic()
            if now >= deadline:
                break
            if now >= next_ping:
                _ping_kernel(keepalive, min(25.0, deadline - now))
                next_ping = now + 75.0
                continue
            time.sleep(min(1.0, deadline - now, next_ping - now))
    finally:
        teardown_own_session()


def main(argv: list[str] | None = None) -> int:
    """Run training or release a lease.

    Args:
        argv: CLI arguments. Omit for legacy full sweeps without parsing sys.argv.

    Returns:
        Zero after successful teardown.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=("nano", "apex"), default="nano")
    parser.add_argument("--retry-seconds", type=float, default=12.0,
                        help="Seconds between allocation attempts (default 12).")
    parser.add_argument("--l4-only", action="store_true", help="Allocate only standard-memory L4 GPUs.")
    parser.add_argument("--l4-priority-every", type=int, default=1 if argv is None else 3,
                        help="Sweep all tiers every N attempts, otherwise try only L4 (default 3).")
    parser.add_argument("--hold-minutes", type=float, default=0.0,
                        help="Keep the session warm after success or a training error (default 0).")
    parser.add_argument("--release-hold", action="store_true",
                        help="Signal release and stop the named session immediately.")
    args = parser.parse_args(argv if argv is not None else [])
    return _run_tier(args, parser)


def _run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    release = STAGE_DIR / "_release_hold"
    if args.release_hold:
        release.touch()
        teardown_own_session()
        return 0
    if not math.isfinite(args.retry_seconds) or args.retry_seconds < 0:
        parser.error("--retry-seconds must be finite and nonnegative")
    if not math.isfinite(args.hold_minutes * 60):
        parser.error("--hold-minutes must yield a finite duration")
    if args.hold_minutes > 0:
        release.unlink(missing_ok=True)
    hold_reason = None
    if TIER == "apex":
        # Reject stale B checkpoints before the first progress read, even on a reused VM.
        checkpoints.prepare_local(OUT_ROOT, "b", STAGE_B_EPOCHS)
    build_source_tarballs()
    active_vm = False
    attempt = 0

    try:
        while True:
            ep_a = local_stage_epoch("stage_a")
            ep_a2 = local_stage_epoch("stage_a2") if TIER == "apex" else 0
            ep_b = local_stage_epoch("stage_b")
            a_ready = ep_a >= STAGE_A_EPOCHS or (TIER == "apex" and (
                ep_a2 > 0 or checkpoints.local_seed(OUT_ROOT) is not None))
            if (
                a_ready
                and (TIER != "apex" or ep_a2 == STAGE_A2_EPOCHS)
                and ep_b >= STAGE_B_EPOCHS
                and has_verified_final_acceptance()
            ):
                print(
                    f"[local] Completed Stage A ({ep_a}/{STAGE_A_EPOCHS}) & Stage B ({ep_b}/{STAGE_B_EPOCHS}) with verified 3,226-image acceptance!",
                    flush=True,
                )
                if args.hold_minutes > 0:
                    print("[local] FINAL ARTIFACTS SYNCED READY", flush=True)
                    hold_reason = "post-completion warm lease"
                break

            if not active_vm:
                attempt += 1
                try:
                    ready = provision_and_bootstrap(attempt, args.l4_priority_every, l4_only=args.l4_only or TIER == "apex")
                except TransportError:
                    run_colab(["stop", "-s", SESSION])
                    ready = False
                if not ready:
                    time.sleep(args.retry_seconds)
                    continue
                active_vm = True
                attempt = 0
                # Upload preparation can recover a VM-only seed or archive old state.
                continue

            if not a_ready:
                next_ep = min(STAGE_A_EPOCHS, ((ep_a // STAGE_A_CHUNK) + 1) * STAGE_A_CHUNK)
                if next_ep <= ep_a:
                    next_ep = min(STAGE_A_EPOCHS, ep_a + STAGE_A_CHUNK)
                print(f"[local] Advancing Stage A Epoch {ep_a} -> {next_ep}...", flush=True)
                stage, epoch, total = "a", ep_a, STAGE_A_EPOCHS
            elif TIER == "apex" and ep_a2 < STAGE_A2_EPOCHS:
                next_ep = min(STAGE_A2_EPOCHS, (ep_a2 // STAGE_A2_CHUNK + 1) * STAGE_A2_CHUNK)
                print(f"[local] Advancing Stage A2 Epoch {ep_a2} -> {next_ep}...", flush=True)
                stage, epoch, total = "a2", ep_a2, STAGE_A2_EPOCHS
            else:
                next_ep = min(STAGE_B_EPOCHS, ((ep_b // STAGE_B_CHUNK) + 1) * STAGE_B_CHUNK)
                if next_ep <= ep_b:
                    next_ep = min(STAGE_B_EPOCHS, ep_b + STAGE_B_CHUNK)
                print(f"[local] Advancing Stage B Epoch {ep_b} -> {next_ep}...", flush=True)
                stage, epoch, total = "b", ep_b, STAGE_B_EPOCHS
            try:
                ok = run_stage_chunk_on_vm(stage, epoch, next_ep, total)
            except TransportError as exc:
                print(f"[local] {exc}", flush=True)
                ok = False

            if not ok:
                print(
                    "[local] Cloud VM interrupted; stopping own session and resuming from synced checkpoint...",
                    flush=True,
                )
                run_colab(["stop", "-s", SESSION])
                active_vm = False
                time.sleep(15)
    except RemoteScriptError as exc:
        if active_vm and args.hold_minutes > 0 and not release.is_file():
            traceback.print_exc()
            hold_reason = f"error lease: {exc}"
        else:
            print(f"[local] {exc}. Stopping GPU without retry.", flush=True)
        raise
    finally:
        if hold_reason is None:
            teardown_own_session()
        else:
            hold_warm_session(args.hold_minutes, hold_reason)

    print("[local] BlazeFace training, acceptance and teardown complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
