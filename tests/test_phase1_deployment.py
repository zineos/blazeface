"""Folded artifact, evaluation coverage and remote failure regression tests."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import onnx
from PIL import Image
from safetensors import safe_open
import torch

from artifacts.colab_l4 import orchestrate_l4 as remote
from blazeface.compile import compile_detector, load_safetensors_weights
from blazeface.config import DetectorConfig
from blazeface.errors import ConfigurationError, VerificationError
from blazeface.integrations import export_huggingface_bundle
from blazeface.types import DecodeStats, HeadProfile, VALID_ROTATION
from workloads.detection import RepBlazeDetector
from workloads.evaluation import pose_eval, widerface


class DeploymentTests(unittest.TestCase):
    def test_channels_last_and_dual_head_roundtrip(self):
        cfg = DetectorConfig(input_height=96, input_width=128, profile=HeadProfile.OMNI)
        model = RepBlazeDetector(cfg, with_dual_o2m=True).eval()
        with torch.no_grad():
            for param in model.parameters():
                if param.requires_grad:
                    param.add_(torch.randn_like(param) * 1e-4)
            model.head3_o2m.pred.bias.add_(1.0)
        x = torch.randn(1, 3, 96, 128)
        refs = {source: model.export_deploy_model(source)(x) for source in ("o2o", "o2m")}
        self.assertFalse(torch.equal(refs["o2o"], refs["o2m"]))
        model.to(memory_format=torch.channels_last)
        with tempfile.TemporaryDirectory() as tmp:
            bundle = export_huggingface_bundle(model, tmp)
            for source, folder in (("o2o", bundle), ("o2m", bundle / "o2m")):
                capable = source == "o2o"
                deploy = model.export_deploy_model(source)
                self.assertEqual(deploy.o2o_capable, capable)
                self.assertEqual(sum(p.numel() for p in deploy.parameters()), 234080)
                for p in deploy.parameters():
                    self.assertTrue(p.is_contiguous())
                torch.testing.assert_close(deploy(x), refs[source], rtol=0, atol=0)
                self.assertEqual(json.loads((folder / "config.json").read_text())["o2o_capable"], capable)
                for name, limit in (("detector.onnx", 1_000_000), ("detector-fp16.onnx", 500_000)):
                    path = folder / "onnx" / name
                    self.assertLess(path.stat().st_size, limit)
                    metadata = {p.key: p.value for p in onnx.load(path).metadata_props}
                    self.assertEqual(metadata["o2o_capable"], str(int(capable)))
                weights = folder / "model.safetensors"
                self.assertLess(weights.stat().st_size, 500_000)
                with safe_open(weights, framework="pt") as reader:
                    self.assertEqual(reader.metadata()["profile"], "omni")
                    self.assertEqual(reader.metadata()["o2o_capable"], str(int(capable)))
                other = model.export_deploy_model("o2m" if capable else "o2o")
                load_safetensors_weights(other, weights)
                self.assertEqual(other.o2o_capable, capable)
                for saved, expected in zip(other.parameters(), deploy.parameters()):
                    self.assertTrue(torch.equal(saved, expected.half().float()))
            self.assertFalse(compile_detector(model, cfg, head_source="o2m").o2o_capable)
            with mock.patch("blazeface.integrations.hub.MAX_FP16_ARTIFACT_BYTES", 1):
                with self.assertRaises(VerificationError):
                    export_huggingface_bundle(model, Path(tmp) / "limited", head_source="o2m")
        with self.assertRaises(ValueError):
            model.export_deploy_model("both")
        with self.assertRaises(ValueError):
            RepBlazeDetector(cfg, with_dual_o2m=False).export_deploy_model("o2m")

    def test_dynamic_resolution_padding_transform_and_workspace_reuse(self):
        model = RepBlazeDetector(DetectorConfig(profile=HeadProfile.OMNI)).export_deploy_model()
        inputs = []
        model.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
        library = mock.Mock()
        library.decode_and_nms.return_value = ([], DecodeStats(0, 0, 0, 0))
        workspace = mock.Mock(native_library=library)
        def visit(detect, *args):
            for h, w in ((37, 69), (203, 101)):
                detect(np.zeros((h, w, 3), np.uint8))
        with mock.patch.object(widerface, "_evaluate_images", side_effect=visit), \
             mock.patch.object(widerface, "ExecutionWorkspace", return_value=workspace) as alloc:
            widerface.evaluate_deploy_on_widerface_dynamic(model, "", "", max_long_side=100)
        alloc.assert_called_once()
        self.assertEqual([tuple(x.shape[-2:]) for x in inputs], [(64, 96), (128, 64)])
        self.assertTrue(torch.all(inputs[0][..., 37:, :] == 114 / 255))
        self.assertTrue(torch.all(inputs[0][..., :37, :69] == 0))
        for call, scale in zip(library.decode_and_nms.call_args_list, (1, 100 / 203)):
            packed, spec, transform, cfg, view, out = call.args
            self.assertEqual(transform.scale, scale)
            self.assertEqual((transform.pad_left, transform.pad_top), (0, 0))
            self.assertEqual(packed.shape[-2:], (spec.grid_height, spec.grid_width))
            self.assertEqual(cfg.top_k_pre_nms, spec.num_candidates)
            self.assertLessEqual(spec.num_candidates, alloc.call_args.args[0])
            self.assertIs(view, workspace.view)
        model.o2o_capable = False
        with self.assertRaises(ConfigurationError):
            widerface.evaluate_deploy_on_widerface_dynamic(model, "", "", nms_free=True)

    def test_pose_denominators_buckets_and_no_matches(self):
        matched = SimpleNamespace(
            detection=SimpleNamespace(x1=0, y1=0, x2=10, y2=10),
            valid_mask=VALID_ROTATION, rotation_xyzw=(0, 0, 0, 1), scale_px=[],
            landmark_coverage_probability=lambda tolerance_px: [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "heldout.json"
            records = {}
            for i, yaw in enumerate((15, -30, 60, 90, 45)):
                name = f"{i}.jpg"
                Image.new("RGB", (12, 12)).save(root / name)
                records[name] = {"pose": [yaw, 0, 0], "bbox": [0, 0, 10, 10]}
            manifest.write_text(json.dumps(records))
            session = mock.Mock()
            session.perceive_rgb.side_effect = [[matched]] * 4 + [[]]
            report = pose_eval.evaluate_session_on_aflw2000(session, manifest, root)
            self.assertEqual((report.total_images, report.angle_eligible_images), (5, 4))
            self.assertEqual((report.matched_images, report.matched_eligible_images), (4, 3))
            self.assertAlmostEqual(report.recall_rate, 0.8)
            self.assertAlmostEqual(report.euler_mae_deg, 105 / 9)
            for key, value in (("0_30", 5), ("30_60", 10), ("60_99", 20)):
                self.assertAlmostEqual(report.yaw_bucket_euler_mae_deg[key], value)
            session.perceive_rgb.side_effect = [[]] * 5
            empty = pose_eval.evaluate_session_on_aflw2000(session, manifest, root)
            self.assertEqual((empty.total_images, empty.angle_eligible_images), (5, 4))
            self.assertEqual(empty.matched_eligible_images, 0)
            self.assertEqual(set(empty.yaw_bucket_euler_mae_deg), {"0_30", "30_60", "60_99"})


class OrchestrationTests(unittest.TestCase):
    def test_allocation_sweeps_and_retry_interval(self):
        full = [("L4", False), ("G4", False), ("A100", False), ("A100", True), ("H100", False)]
        for argv, expected, delay in (
            (None, [full], 12.0),
            ([], [full[:1], full[:1], full, full[:1]], 12.0),
            (["--l4-priority-every", "2", "--retry-seconds", "0.5"], [full[:1], full], 0.5),
            (["--l4-priority-every", "0"], [full], 12.0),
        ):
            attempts = []

            def busy(args, **kwargs):
                if args[0] == "sessions":
                    attempts.append([])
                    return 0, ""
                self.assertEqual(args[0], "new")
                attempts[-1].append((args[2], "--high-mem" in args))
                return 1, "503"

            with self.subTest(argv=argv), mock.patch.object(remote, "build_source_tarballs"), \
                 mock.patch.object(remote, "local_stage_epoch", return_value=0), \
                 mock.patch.object(remote, "run_colab", side_effect=busy), \
                 mock.patch.object(remote, "teardown_own_session"), \
                 mock.patch.object(remote.time, "sleep", side_effect=[None] * (len(expected) - 1) + [InterruptedError]) as sleep:
                with self.assertRaises(InterruptedError):
                    remote.main(argv)
                self.assertEqual(attempts, expected)
                self.assertEqual(sleep.call_args_list, [mock.call(delay)] * len(expected))

    def test_hold_pings_until_release_or_expiry(self):
        for release_at, end in ((76, 76), (None, 120)):
            now = 0.0
            pings = []

            def advance(seconds):
                nonlocal now
                now += seconds
                if release_at and now >= release_at:
                    (Path(tmp) / "_release_hold").touch()

            def command(args, **kwargs):
                if args == ["sessions"]:
                    return 0, remote.SESSION
                script = Path(tmp) / "_kernel_keepalive.py"
                self.assertTrue(script.is_file())
                self.assertEqual(args, ["exec", "-s", remote.SESSION, "-f", str(script), "--timeout", "12"])
                pings.append(now)
                return 0, "ka"

            with self.subTest(release_at=release_at), tempfile.TemporaryDirectory() as tmp, \
                 mock.patch.object(remote, "STAGE_DIR", Path(tmp)), \
                 mock.patch.object(remote.time, "monotonic", side_effect=lambda: now), \
                 mock.patch.object(remote.time, "sleep", side_effect=advance), \
                 mock.patch.object(remote, "run_colab", side_effect=command), \
                 mock.patch.object(remote, "teardown_own_session") as teardown:
                remote.hold_warm_session(2, "test")
                self.assertEqual(pings, [0, 75])
                self.assertEqual(now, end)
                teardown.assert_called_once_with()

    def test_hold_skips_missing_session_and_cleans_up_on_ping_failure(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(remote, "STAGE_DIR", Path(tmp)), \
             mock.patch.object(remote, "run_colab", return_value=(0, "other-session")) as command, \
             mock.patch.object(remote, "teardown_own_session") as teardown:
            remote.hold_warm_session(1, "missing")
            self.assertEqual(command.call_count, 1)
            teardown.assert_called_once_with()
            teardown.reset_mock()
            command.side_effect = [(0, remote.SESSION), OSError("ping failed")]
            with self.assertRaisesRegex(OSError, "ping failed"):
                remote.hold_warm_session(1, "interrupted")
            teardown.assert_called_once_with()

    def test_release_skips_training_and_next_lease_clears_sentinel(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(remote, "STAGE_DIR", Path(tmp)), \
             mock.patch.object(remote, "build_source_tarballs") as build, \
             mock.patch.object(remote, "teardown_own_session") as teardown, \
             mock.patch.object(remote, "local_stage_epoch", side_effect=[140, 60]), \
             mock.patch.object(remote, "has_verified_final_acceptance", return_value=True), \
             mock.patch.object(remote, "hold_warm_session") as hold, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(remote.main(["--release-hold"]), 0)
            release = Path(tmp) / "_release_hold"
            self.assertTrue(release.is_file())
            build.assert_not_called()
            teardown.assert_called_once_with()
            self.assertEqual(remote.main(["--hold-minutes", "2.5"]), 0)
            self.assertFalse(release.exists())
            self.assertIn("[local] FINAL ARTIFACTS SYNCED READY", output.getvalue())
            hold.assert_called_once_with(2.5, "post-completion warm lease")

    def test_active_error_holds_then_reraises_without_reprovision(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(remote, "STAGE_DIR", Path(tmp)), \
             mock.patch.object(remote, "build_source_tarballs"), \
             mock.patch.object(remote, "local_stage_epoch", return_value=0), \
             mock.patch.object(remote, "provision_and_bootstrap", return_value=True) as provision, \
             mock.patch.object(remote, "run_stage_chunk_on_vm", side_effect=remote.RemoteScriptError("exit")), \
             mock.patch.object(remote, "hold_warm_session") as hold, \
             mock.patch.object(remote, "teardown_own_session") as teardown, \
             contextlib.redirect_stderr(io.StringIO()) as errors:
            with self.assertRaisesRegex(remote.RemoteScriptError, "exit"):
                remote.main(["--hold-minutes", "1"])
            self.assertIn("RemoteScriptError: exit", errors.getvalue())
            hold.assert_called_once_with(1.0, "error lease: exit")
            provision.assert_called_once()
            teardown.assert_not_called()

    def test_nonzero_exit_prints_tail_and_stops_without_reprovision(self):
        def command(args, **kwargs):
            if args[0] == "exec":
                return 0, "LAUNCH_JSON:{}"
            if args[0] == "download":
                content = "17" if args[-2].endswith(".rc") else "\n".join(map(str, range(101)))
                Path(args[-1]).write_text(content)
            return 0, ""
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(remote, "STAGE_DIR", Path(tmp)), \
             mock.patch.object(remote, "run_colab", side_effect=command), \
             mock.patch.object(remote.time, "sleep"), contextlib.redirect_stdout(output):
            with self.assertRaisesRegex(remote.RemoteScriptError, "17"):
                remote.run_detached_remote_script(Path(tmp) / "train.py", "chunk_a")
            self.assertIn("last 80 lines:\n21\n22\n", output.getvalue())
            with mock.patch.object(remote, "build_source_tarballs"), \
                 mock.patch.object(remote, "local_stage_epoch", return_value=0), \
                 mock.patch.object(remote, "provision_and_bootstrap", return_value=True) as provision, \
                 mock.patch.object(remote, "run_stage_chunk_on_vm", side_effect=remote.RemoteScriptError("exit")), \
                 mock.patch.object(remote, "teardown_own_session") as teardown:
                with self.assertRaises(remote.RemoteScriptError):
                    remote.main()
                provision.assert_called_once()
                teardown.assert_called_once()

    def test_failed_download_preserves_last_good_checkpoint(self):
        def interrupt(args, **kwargs):
            Path(args[-1]).write_bytes(b"partial")
            raise remote.TransportError("connection reset")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(remote, "STAGE_DIR", Path(tmp)), \
             mock.patch.object(remote, "OUT_ROOT", Path(tmp)), \
             mock.patch.object(remote, "run_detached_remote_script", return_value=True), \
             mock.patch.object(remote, "run_colab", side_effect=interrupt):
            latest = Path(tmp) / "stage_a/latest_checkpoint.pt"
            latest.parent.mkdir()
            latest.write_bytes(b"previous")
            with self.assertRaisesRegex(RuntimeError, "Artifact sync failed"):
                remote.run_stage_chunk_on_vm("a", 119, 126, 140)
            self.assertEqual(latest.read_bytes(), b"previous")

    def test_generated_remote_scripts_compile(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(remote, "STAGE_DIR", Path(tmp)), \
             mock.patch.object(remote, "run_detached_remote_script", return_value=False):
            for stage in "ab":
                remote.run_stage_chunk_on_vm(stage, 0, 1, 1)
                script = Path(tmp) / f"_remote_chunk_{stage}.py"
                compile(script.read_text(), str(script), "exec")
