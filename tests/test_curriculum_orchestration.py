"""Exercise local seed discovery and VM recovery without touching a live session."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch

from artifacts.colab_l4 import checkpoints, orchestrate_l4 as remote
from blazeface.config import QualityCalibration


def _seed(value: int, *, original: bool = False) -> dict:
    result = {
        "stage": "a2", "profile": "omni", "epoch": 72, "deploy_params": 493_600,
        "config": {"tier": "apex", "epochs": 72}, "assign_epoch_offset": 224,
        "ema_updates": 11592,
        "model": {"w": 1}, "ema": {"w": value}, "anchor_ema": {"w": 0},
        "calibration_images": [f"{i}.jpg" for i in range(2560)],
        "quality_calibration": asdict(QualityCalibration()), "quality_calibration_source": "wider_train",
    }
    if not original:
        result.update(epoch=108, curriculum="square_crop", assign_epoch_offset=296,
                      config={"tier": "apex", "epochs": 108}, ema_updates=17388)
    return result


def _d3b_seed() -> dict:
    return dict(_seed(10, original=True), deploy_params=565_472,
                curriculum="apex_565k_d3b", assign_epoch_offset=404, global_step=11592)


class CurriculumOrchestrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root / "artifacts/train_omni_apex"
        self.backup = self.out / checkpoints.RSC_BACKUP / "best_stage_a2_ema.pt"
        self.stage = self.out / "stage_a2"
        self.stage.mkdir(parents=True)
        self.enterContext(mock.patch.multiple(remote, REPO_ROOT=self.root, OUT_ROOT=self.out,
                                              STAGE_DIR=self.root / "runner", TIER="apex", PREFIX="apex_"))
        self.enterContext(mock.patch("builtins.print"))

    def test_backup_wins_and_old_history_stays_out_of_the_new_run(self) -> None:
        self.backup.parent.mkdir()
        torch.save(_seed(42), self.backup)
        torch.save(_seed(23), self.stage / "latest_checkpoint.pt")
        (self.stage / "metrics.jsonl").write_text("prior curriculum")
        with mock.patch.object(remote, "run_colab") as cli:
            remote._upload_checkpoints()
        self.assertEqual(cli.call_args.args[0][-2:], [str(self.backup), "/content/apex_warm_seed.pt"])
        self.assertEqual(checkpoints.load(self.backup)["ema"]["w"], 42)
        self.assertFalse((self.stage / "metrics.jsonl").exists())
        archived, = self.out.glob(".incompatible_apex_a2_*/metrics.jsonl")
        self.assertEqual(archived.read_text(), "prior curriculum")
        self.assertEqual(remote.local_stage_epoch("stage_a2"), 0)

    def test_warm_vm_only_seed_skips_stage_a_and_starts_at_zero(self) -> None:
        def download(args, **kwargs):
            if args[-2] == "/content/out_apex_a2/latest_checkpoint.pt":
                torch.save(_seed(42), args[-1])
                return 0, ""
            return 1, ""

        with mock.patch.object(remote, "run_colab", side_effect=download):
            remote._recover_warm_seed()
        self.assertEqual(checkpoints.load(self.backup)["ema"]["w"], 42)
        with mock.patch.object(remote, "build_source_tarballs"), \
                mock.patch.object(remote, "provision_and_bootstrap", return_value=True), \
                mock.patch.object(remote, "teardown_own_session"), \
                mock.patch.object(remote, "run_stage_chunk_on_vm", side_effect=StopIteration) as start:
            with self.assertRaises(StopIteration):
                remote.main(["--tier", "apex"])
        start.assert_called_once_with("a2", 0, 18, 54)

    def test_seed_priority_and_backup_separation(self) -> None:
        old = self.out / checkpoints.OPT_Y_BACKUP / self.backup.name
        old.parent.mkdir()
        torch.save(_seed(1, original=True), old)
        self.assertEqual(checkpoints.local_seed(self.out), old)
        torch.save(_seed(2), self.stage / "latest_checkpoint.pt")
        self.assertEqual(checkpoints.local_seed(self.out), self.stage / "latest_checkpoint.pt")
        checkpoints.prepare_local(self.out, "a2", 54)
        self.assertEqual(checkpoints.local_seed(self.out), self.backup)
        self.assertEqual(checkpoints.load(self.backup)["ema"]["w"], 2)
        self.assertEqual(checkpoints.load(old)["ema"]["w"], 1)
        self.assertEqual(remote.local_stage_epoch("stage_a2"), 0)

    def test_newer_remote_seed_beats_local_original_without_overwriting_it(self) -> None:
        old = self.out / checkpoints.OPT_Y_BACKUP / self.backup.name
        old.parent.mkdir()
        torch.save(_seed(1, original=True), old)

        def download(args, **kwargs):
            if args[-2] == "/content/out_apex_a2/best_stage_a2_ema.pt":
                torch.save(_seed(2), args[-1])
                return 0, ""
            return 1, ""

        with mock.patch.object(remote, "run_colab", side_effect=download) as cli:
            remote._recover_warm_seed()
            remote._recover_warm_seed()
        self.assertEqual(cli.call_count, 10)
        self.assertEqual(checkpoints.load(old)["ema"]["w"], 1)
        self.assertEqual(checkpoints.load(self.backup)["ema"]["w"], 2)

    def test_seed_and_current_run_are_disjoint(self) -> None:
        original = _seed(1, original=True)
        square = _seed(2)
        current = dict(original, epoch=18, curriculum=checkpoints.CURRICULUM, deploy_params=620_280,
                       optimizer={}, stage_a2_epochs=54, config={"tier": "apex", "epochs": 54})
        for seed in (original, square, dict(square, assign_epoch_offset=224), _d3b_seed()):
            self.assertTrue(checkpoints.is_seed(seed))
            self.assertFalse(checkpoints.current(seed, "a2", 54))
        self.assertFalse(checkpoints.is_seed(current))
        for offset in (224, 296, 332, 368, 404, 476):
            self.assertTrue(checkpoints.current(dict(current, assign_epoch_offset=offset), "a2", 54))
        for state in (dict(square, curriculum=None), dict(square, epoch=72),
                      dict(square, assign_epoch_offset=476), dict(original, curriculum="square_crop"),
                      dict(current, deploy_params=493_600), dict(current, assign_epoch_offset=54)):
            self.assertFalse(checkpoints.is_seed(state))
            self.assertFalse(checkpoints.current(state, "a2", 54))

    def test_old_a2_or_b60_cannot_resume_by_epoch_alone(self) -> None:
        for stage, horizon in (("a2", 54), ("b", 60)):
            path = self.out / f"stage_{stage}/latest_checkpoint.pt"
            path.parent.mkdir(exist_ok=True)
            state = dict(_seed(42), stage=stage, epoch=horizon, config={"tier": "apex", "epochs": horizon},
                         curriculum="unknown")
            torch.save(state, path)
            self.assertEqual(remote.local_stage_epoch(f"stage_{stage}"), 0)
            with self.assertRaisesRegex(RuntimeError, "Invalid protected"):
                remote._checkpoint_epoch(path, f"stage_{stage}")
            params = 620_280 if stage == "a2" else checkpoints.DEPLOY_PARAMS
            torch.save(dict(state, curriculum="apex_620k_e2", deploy_params=params, assign_epoch_offset=476,
                            stage_a2_epochs=54), path)
            self.assertEqual(remote.local_stage_epoch(f"stage_{stage}"), horizon)

    def test_current_a2_survives_stale_b_local_and_vm_cleanup(self) -> None:
        handoff = dict(_seed(5), epoch=54, stage_a2_epochs=54, assign_epoch_offset=476,
                       curriculum=checkpoints.CURRICULUM, deploy_params=620_280,
                       config={"tier": "apex", "epochs": 54})
        path = self.stage / "best_stage_a2_ema.pt"
        torch.save(handoff, path)
        before = path.read_bytes()
        self.assertTrue(checkpoints.current(handoff, "a2", 54))
        self.assertTrue(remote._valid_a2_handoff(handoff))
        self.assertEqual(remote.local_stage_epoch("stage_a2"), 54)
        stale = dict(handoff, stage="b", epoch=60, config={"tier": "apex", "epochs": 60})
        self.assertFalse(checkpoints.current(stale, "b", 60))
        self.assertFalse(checkpoints.current(dict(stale, deploy_params=624_105), "b", 60))
        self.assertTrue(checkpoints.current(dict(stale, deploy_params=624_290), "b", 60))
        for root, folder, archive in ((self.out, "stage_b", checkpoints.prepare_local),
                                      (self.root, "out_apex_b", checkpoints.archive_remote)):
            latest = root / folder / "latest_checkpoint.pt"
            latest.parent.mkdir()
            torch.save(stale, latest)
            latest.with_name("metrics.jsonl").write_text("old B")
            archive(root, "b", 60)
            self.assertFalse(latest.exists())
            backup, = root.glob(".incompatible_apex_b_*")
            self.assertEqual(checkpoints.load(backup / folder / latest.name), stale)
            self.assertEqual((backup / "metrics.jsonl").read_text(), "old B")
        self.assertEqual(remote.local_stage_epoch("stage_b"), 0)
        # The runner reads local progress before VM upload preparation. A stale
        # checkpoint at the current horizon must not block that first read.
        torch.save(stale, self.out / "stage_b/latest_checkpoint.pt")
        with mock.patch.object(remote, "build_source_tarballs"), \
                mock.patch.object(remote, "provision_and_bootstrap", return_value=True), \
                mock.patch.object(remote, "teardown_own_session"), \
                mock.patch.object(remote, "run_stage_chunk_on_vm", side_effect=StopIteration) as start:
            with self.assertRaises(StopIteration):
                remote.main(["--tier", "apex"])
        start.assert_called_once_with("b", 0, 10, 60)
        self.assertEqual(path.read_bytes(), before)

    def test_completed_best_only_is_a_valid_predecessor(self) -> None:
        a = self.out / "stage_a/best_stage_a_ema.pt"
        a.parent.mkdir()
        torch.save(dict(_seed(4), stage="a", epoch=224), a)
        self.assertEqual(remote.local_stage_epoch("stage_a"), 224)
        with mock.patch.object(remote, "run_colab") as upload:
            remote._upload_checkpoints()
        self.assertEqual(upload.call_args.args[0][-1], "/content/best_apex_stage_a_ema.pt")
        b = self.stage / "best_stage_a2_ema.pt"
        torch.save(dict(_seed(5), epoch=54, curriculum="apex_620k_e2", deploy_params=620_280,
                        stage_a2_epochs=54, config={"tier": "apex", "epochs": 54}), b)
        self.assertEqual(remote.local_stage_epoch("stage_a2"), 54)
        with mock.patch.object(remote, "run_colab") as upload:
            remote._upload_checkpoints()
        self.assertEqual(upload.call_count, 1)
        self.assertEqual(upload.call_args.args[0][-1], "/content/best_apex_stage_a2_ema.pt")

    def test_smoke_runs_cannot_be_seeds_resumes_or_handoffs(self) -> None:
        for key in ("max_steps", "max_wider_samples"):
            seed = _seed(42)
            seed["config"][key] = 1
            self.assertFalse(checkpoints.is_seed(seed))
            for stage, horizon in (("a2", 54), ("b", 60)):
                for epoch in (1, horizon):
                    state = dict(seed, stage=stage, epoch=epoch, curriculum="apex_620k_e2",
                                 deploy_params=620_280 if stage == "a2" else checkpoints.DEPLOY_PARAMS,
                                 optimizer={}, stage_a2_epochs=54,
                                 config=dict(seed["config"], epochs=horizon))
                    self.assertFalse(checkpoints.current(state, stage, horizon))

    def test_immutable_72_ema_precedes_smaller_seeds_and_supersedes_earlier_b(self) -> None:
        primary = self.out / checkpoints.SEED_BACKUP / self.backup.name
        old = self.out / checkpoints.OPT_Y_BACKUP / self.backup.name
        for path, state in ((old, _seed(1, original=True)), (self.backup, _seed(2)), (primary, _d3b_seed())):
            path.parent.mkdir()
            torch.save(state, path)
        primary.with_name("metrics.jsonl").write_text('{"stage":"a2","epoch":72}\n')
        before = primary.read_bytes()
        torch.save(_seed(1), self.stage / "latest_checkpoint.pt")
        prior = self.out / "stage_b" / "latest_checkpoint.pt"
        prior.parent.mkdir()
        stale_b = dict(_d3b_seed(), stage="b", epoch=60, config={"tier": "apex", "epochs": 60})
        torch.save(stale_b, prior)
        self.assertEqual(checkpoints.local_seed(self.out), primary)
        self.assertEqual(remote.local_stage_epoch("stage_a2"), 0)
        self.assertEqual(remote.local_stage_epoch("stage_b"), 0)
        with mock.patch.object(remote, "run_colab") as upload:
            remote._upload_checkpoints()
        self.assertEqual(upload.call_count, 1)
        self.assertEqual(upload.call_args.args[0][-2:], [str(primary), "/content/apex_warm_seed.pt"])
        self.assertFalse((self.stage / "metrics.jsonl").exists())
        self.assertEqual(primary.with_name("metrics.jsonl").read_text(), '{"stage":"a2","epoch":72}\n')
        self.assertFalse(prior.exists())
        self.assertFalse(checkpoints.current(stale_b, "b", 60))
        self.assertEqual(primary.read_bytes(), before)
        self.assertEqual(checkpoints.load(old)["ema"]["w"], 1)
        self.assertEqual(checkpoints.load(self.backup)["ema"]["w"], 2)
        with mock.patch.object(remote, "build_source_tarballs"), \
                mock.patch.object(remote, "provision_and_bootstrap", return_value=True), \
                mock.patch.object(remote, "teardown_own_session"), \
                mock.patch.object(remote, "run_stage_chunk_on_vm", side_effect=StopIteration) as start:
            with self.assertRaises(StopIteration):
                remote.main(["--tier", "apex"])
        start.assert_called_once_with("a2", 0, 18, 54)

    def test_remote_d3b_backup_beats_complete_square_crop(self) -> None:
        self.backup.parent.mkdir()
        torch.save(_seed(2), self.backup)
        first = self.backup.read_bytes()

        def download(args, **kwargs):
            if args[-2] == "/content/out_apex_a2/latest_checkpoint.pt":
                torch.save(_d3b_seed(), args[-1])
                return 0, ""
            return 1, ""

        with mock.patch.object(remote, "run_colab", side_effect=download) as cli:
            remote._recover_warm_seed()
            remote._recover_warm_seed()
        self.assertEqual(cli.call_count, 2)
        self.assertEqual(self.backup.read_bytes(), first)
        self.assertEqual(remote.local_stage_epoch("stage_a2"), 0)
        self.assertEqual(checkpoints.local_seed(self.out).parent.name, checkpoints.SEED_BACKUP)

    def test_d3b_seed_requires_complete_horizon_and_provenance(self) -> None:
        valid = _d3b_seed()
        self.assertTrue(checkpoints.is_d3b_seed(valid))
        self.assertFalse(checkpoints.current(valid, "a2", 54))
        for epoch in (72, 108):
            stale = dict(valid, config={"tier": "apex", "epochs": 108},
                         stage_a2_epochs=108, epoch=epoch)
            self.assertFalse(checkpoints.is_seed(stale))
        for key, value in (("epoch", 71), ("global_step", 0), ("ema_updates", 0),
                           ("curriculum", "apex_620k_e2"), ("stage_a2_epochs", 108),
                           ("quality_calibration_source", "unknown"), ("deploy_params", 493_600),
                           ("assign_epoch_offset", 8), ("calibration_images", ["dup.jpg"] * 2560)):
            self.assertFalse(checkpoints.is_d3b_seed(dict(valid, **{key: value})))
