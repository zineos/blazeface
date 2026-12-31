"""Hermetic A2 initialization, upload and Stage B handoff checks."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

import torch

from artifacts.colab_l4 import checkpoints, orchestrate_l4 as remote
from blazeface.config import QualityCalibration


def _checkpoint(epoch: int, horizon: int, *, predecessor: bool = False) -> dict:
    payload = {
        "stage": "a2", "profile": "omni", "epoch": epoch, "deploy_params": 493_600 if predecessor else 620_280,
        "config": {"tier": "apex", "epochs": horizon},
        "optimizer": {}, "ema_updates": epoch,
        "model": {"w": 1}, "ema": {"w": 2}, "anchor_ema": {"w": 3},
    }
    payload.update(calibration_images=[f"{i}.jpg" for i in range(2560)], assign_epoch_offset=224)
    if not predecessor:
        payload.update(curriculum="apex_620k_e2", assign_epoch_offset=476,
                       global_step=epoch * 161, stage_a2_epochs=54)
    elif horizon == 108:
        payload.update(curriculum="square_crop", assign_epoch_offset=296)
    if epoch == horizon:
        payload.update(quality_calibration=asdict(QualityCalibration()),
                       quality_calibration_source="wider_train")
    return payload


def _d3b_seed() -> dict:
    state = dict(_checkpoint(72, 72), curriculum="apex_565k_d3b",
                 assign_epoch_offset=404, deploy_params=565_472)
    state.pop("stage_a2_epochs")
    return state


class ExpansionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.multiple(remote, TIER="apex", PREFIX="apex_",
                                              OUT_ROOT=self.root, STAGE_DIR=self.root))
        self.enterContext(mock.patch("builtins.print"))
        stage = self.root / "stage_a2"
        stage.mkdir()
        self.latest = stage / "latest_checkpoint.pt"
        self.best = stage / "best_stage_a2_ema.pt"
        self.resume = self.root / "resume_apex_stage_a2.pt"
        self.out = self.root / "out_apex_a2"
        self.out.mkdir()

    def test_previous_run_is_archived_as_seed_with_separate_metrics(self) -> None:
        latest = self.out / self.latest.name
        metrics = self.out / "metrics.jsonl"
        metrics.write_text("phase1")
        stale = (self.out / self.best.name, self.root / "best_apex_stage_a2_ema.pt")
        unrelated = self.root / "previous_stage_a2_copy.pt"
        checkpoint = _checkpoint(72, 72, predecessor=True)
        for path in (latest, self.resume, unrelated, *stale):
            torch.save(checkpoint, path)
        remote._archive_incompatible_stage(self.root, "a2", 54)
        self.assertFalse(metrics.exists())
        self.assertEqual(checkpoints.load(unrelated), checkpoint)
        self.assertEqual(checkpoints.load(self.root / checkpoints.SEED_NAME), checkpoint)
        archive, = self.root.glob(".incompatible_apex_a2_*")
        self.assertEqual((archive / "metrics.jsonl").read_text(), "phase1")
        for path in (*stale, latest, self.resume):
            self.assertFalse(path.exists())
            self.assertEqual(torch.load(archive / path.relative_to(self.root), weights_only=True), checkpoint)

    def test_phase1_rejects_bad_provenance_and_incomplete_horizons(self) -> None:
        complete = _checkpoint(72, 72, predecessor=True)
        invalid = (
            dict(complete, epoch=71), _checkpoint(73, 73, predecessor=True), dict(complete, deploy_params=376_264),
            dict(complete, assign_epoch_offset=0), dict(complete, calibration_images=["one"] * 2560),
            dict(complete, curriculum="square_crop"),
            {k: v for k, v in complete.items() if k != "anchor_ema"},
            dict(complete, quality_calibration_source="wider_val"),
            dict(complete, quality_calibration=asdict(QualityCalibration(flags=3))),
        )
        for index, payload in enumerate(invalid):
            with self.subTest(case=index):
                torch.save(payload, self.resume)
                with self.assertRaises(RuntimeError):
                    remote._checkpoint_epoch(self.resume, "stage_a2")
                remote._discard_stale_apex_a2(self.root)
                self.assertFalse(self.resume.exists())

    def test_upload_never_publishes_a_stale_best_even_if_latest_arrived_first(self) -> None:
        torch.save(_checkpoint(72, 72, predecessor=True), self.best)
        torch.save(_checkpoint(72, 72, predecessor=True), self.latest)
        self.assertEqual(remote.local_stage_epoch("stage_a2"), 0)
        with mock.patch.object(remote, "run_colab") as upload:
            remote._upload_checkpoints()
            self.assertEqual(upload.call_args.args[0][-1], "/content/apex_warm_seed.pt")
            self.assertEqual(upload.call_count, 1)
        for epoch in (18, 36, 54):
            torch.save(_checkpoint(epoch, 54), self.latest)
            self.assertEqual(remote.local_stage_epoch("stage_a2"), epoch)
            with mock.patch.object(remote, "run_colab") as upload:
                remote._upload_checkpoints()
                self.assertEqual([call.args[0][-2:] for call in upload.call_args_list],
                                 [[str(self.latest), "/content/resume_apex_stage_a2.pt"]])
        torch.save(_checkpoint(54, 54), self.best)
        with mock.patch.object(remote, "run_colab") as upload:
            remote._upload_checkpoints()
            self.assertEqual([call.args[0][-2] for call in upload.call_args_list],
                             [str(self.latest), str(self.best)])

    def test_best_sync_requires_terminal_epoch_and_horizon(self) -> None:
        for epoch, horizon in ((36, 54), (54, 108), (72, 72), (108, 108), (54, 54)):
            def download(args, **kwargs):
                torch.save(_checkpoint(epoch, horizon), args[-1])
                return 0, ""

            with mock.patch.object(remote, "run_colab", side_effect=download):
                if (epoch, horizon) == (54, 54):
                    remote._sync_best("a2", required=True)
                    self.assertEqual(torch.load(self.best, weights_only=True), _checkpoint(54, 54))
                else:
                    with self.assertRaisesRegex(RuntimeError, "Incomplete A2"):
                        remote._sync_best("a2", required=True)
                    self.assertFalse(self.best.exists())

    def _command(self, stage: str, start: int, stop: int, total: int) -> list[str]:
        with mock.patch.object(remote, "run_detached_remote_script", return_value=False):
            remote.run_stage_chunk_on_vm(stage, start, stop, total)
        script = (self.root / f"_remote_chunk_apex_{stage}.py").read_text()
        prefix = script.split('print("[remote] Running:"')[0].replace("/content", str(self.root))
        paths = {"train_base": "train", "heldout_base": "heldout"}
        (self.root / "omni_paths.json").write_text(json.dumps(paths))
        env = {}
        with mock.patch.object(sys, "path", list(sys.path)), mock.patch("subprocess.run"):
            exec(compile(prefix, "remote.py", "exec"), env)
        return env["cmd"]

    def test_vm_supports_fresh_chunks_and_b_only_selects_completed_handoff(self) -> None:
        self.assertEqual((remote.STAGE_A2_EPOCHS, remote.STAGE_A2_CHUNK), (54, 18))
        latest = self.out / self.latest.name
        torch.save(_checkpoint(108, 108, predecessor=True), latest)
        for start, stop, source in ((0, 18, self.root / checkpoints.SEED_NAME),
                                    (18, 36, self.resume), (36, 54, self.resume)):
            if start:
                torch.save(_checkpoint(start, 54), self.resume)
            cmd = self._command("a2", start, stop, 54)
            self.assertEqual(cmd[cmd.index("--resume-from") + 1], str(source))
            self.assertEqual(cmd[cmd.index("--stop-at-epoch") + 1], str(stop))
            self.assertEqual(cmd[cmd.index("--epochs") + 1], "54")
            self.assertEqual("--reset-optimizer" in cmd, start == 0)
            self.assertEqual(cmd[cmd.index("--lr") + 1], "0.00045")
            with self.assertRaisesRegex(RuntimeError, "Missing preceding EMA"):
                self._command("b", 0, 10, 60)
        torch.save(_checkpoint(54, 54), self.resume)
        cmd = self._command("b", 0, 10, 60)
        self.assertEqual(cmd[cmd.index("--resume-from") + 1], str(self.resume))
        self.assertEqual(cmd[cmd.index("--lr") + 1], "0.002")
        self.assertNotIn("--scrfd-onnx-path", cmd)
        self.assertIn("--reset-optimizer", cmd)

    def test_d3b_72_of_72_expands_once_and_archives_its_history(self) -> None:
        seed = _d3b_seed()
        torch.save(_checkpoint(108, 108, predecessor=True), self.root / checkpoints.SEED_NAME)
        torch.save(seed, self.out / self.best.name)
        torch.save(seed, self.out / self.latest.name)
        metrics = self.out / "metrics.jsonl"
        metrics.write_text("original history")
        cmd = self._command("a2", 0, 18, 54)
        self.assertEqual(cmd[cmd.index("--resume-from") + 1], str(self.root / checkpoints.SEED_NAME))
        self.assertEqual(cmd[cmd.index("--stop-at-epoch") + 1], "18")
        self.assertEqual(cmd[cmd.index("--epochs") + 1], "54")
        self.assertIn("--reset-optimizer", cmd)
        self.assertEqual(checkpoints.load(self.root / checkpoints.SEED_NAME), seed)
        self.assertFalse(metrics.exists())
        archived, = self.root.glob(".incompatible_apex_a2_*/metrics.jsonl")
        self.assertEqual(archived.read_text(), "original history")
        self.assertFalse(remote._valid_a2_handoff(seed))
        with self.assertRaisesRegex(RuntimeError, "Missing preceding EMA"):
            self._command("b", 0, 10, 60)

    def test_newest_54_horizon_resume_wins_over_old_72_and_previous_snapshots(self) -> None:
        torch.save(_d3b_seed(), self.root / checkpoints.SEED_NAME)
        torch.save(_checkpoint(18, 54), self.resume)
        torch.save(_checkpoint(36, 54), self.out / self.latest.name)
        cmd = self._command("a2", 36, 54, 54)
        self.assertEqual(cmd[cmd.index("--resume-from") + 1], str(self.out / self.latest.name))
        self.assertNotIn("--reset-optimizer", cmd)


    def test_resume_must_not_restart_at_zero_after_losing_phase_boundary(self) -> None:
        torch.save(_checkpoint(108, 108, predecessor=True), self.root / checkpoints.SEED_NAME)
        with self.assertRaisesRegex(RuntimeError, "behind"):
            self._command("a2", 18, 36, 54)
