"""Hermetic 6-category destructive verification suite for BlazeFace Omni-32 & Core-16."""

from __future__ import annotations

import ast
import ctypes
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

import blazeface
from blazeface.abi import (
    BfDetectionStruct,
    BfPerceptionStruct,
    BfWorkspaceViewStruct,
    apply_letterbox_rgb,
    compute_letterbox_transform,
    decode_and_nms_numpy_reference,
    decode_perceptions_numpy_reference,
    decode_rot6d_to_quaternion,
    load_native_decode_library,
    pack_multiscale_heads_numpy,
    unpack_multiscale_heads_numpy,
)
from blazeface.compile import (
    export_onnx_bytes,
    is_megart_available,
    load_safetensors_weights,
    save_safetensors_weights,
)
from blazeface.compile.megart_backend import is_megart_ane_available
from blazeface.config import DecodeConfig, DetectorConfig
from blazeface.errors import AbiError, ConfigurationError
from blazeface.integrations import MAX_DEPLOY_ARTIFACT_BYTES, export_huggingface_bundle
from blazeface.types import (
    CompileTarget,
    HeadProfile,
    PackedHeadSpec,
    Perception,
    PrecisionMode,
    VALID_BLUR,
    VALID_COORDS_MASK,
    VALID_ROTATION,
    VALID_SCALES_MASK,
    VALID_VISIBILITY_MASK,
)
from workloads.detection import RepBlazeDetector
from workloads.evaluation import compute_widerface_ap, evaluate_session_on_aflw2000
from workloads.training import (
    OMNI_TARGET_COLUMNS,
    ScaleBalancedDistillationLoss,
    TinyAwareDetectionLoss,
    TrainConfig,
    build_param_groups,
    deduplicate_against_wider_val,
    euler_ypr_deg_to_rot6d,
)
from workloads.training.dataset import _apply_synthetic_occlusion_and_blur
from workloads.training.trainer import _verify_heldout_aflw2000_disjoint

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestBlazeFaceDestructiveGates(unittest.TestCase):
    """Destructive test gates covering 64B/128B ABI, Shared-Split Omni-32, Hall O2O, and 0-SCC."""

    def test_gate1_c11_and_cpp17_64b_and_128b_abi_byte_parity(self) -> None:
        """Verify C11 and C++17 `sizeof`/`offsetof` & binary layout match Python ctypes."""
        clt_c = Path("/Library/Developer/CommandLineTools/usr/bin/clang")
        clt_cxx = Path("/Library/Developer/CommandLineTools/usr/bin/clang++")
        sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")
        cc_cmd = [str(clt_c), "-isysroot", str(sdk)] if clt_c.is_file() and sdk.is_dir() else ["cc"]
        cxx_cmd = (
            [str(clt_cxx), "-isysroot", str(sdk)] if clt_cxx.is_file() and sdk.is_dir() else ["c++"]
        )

        probe_src = """
        #include "blazeface/abi/schema.h"
        #include <stddef.h>
        #include <stdio.h>
        int main(void) {
          bf_decode_config_t cfg;
          cfg.reserved = 0U;
          cfg.flags = BF_DECODE_FLAG_NMS_FREE;
          printf("%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%u\\n",
                 sizeof(bf_letterbox_transform_t),
                 sizeof(bf_packed_head_spec_t),
                 sizeof(bf_decode_config_t),
                 sizeof(bf_detection_t),
                 sizeof(bf_perception_t),
                 sizeof(bf_decode_stats_t),
                 sizeof(bf_memory_ledger_t),
                 offsetof(bf_perception_t, scale_px),
                 offsetof(bf_perception_t, visibility),
                 offsetof(bf_perception_t, rotation_xyzw),
                 offsetof(bf_perception_t, blur_probability),
                 offsetof(bf_perception_t, valid_mask),
                 (unsigned)cfg.reserved);
          return 0;
        }
        """
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            c_file = tmp_p / "probe.c"
            cc_file = tmp_p / "probe.cc"
            c_bin = tmp_p / "probe_c"
            cc_bin = tmp_p / "probe_cc"
            c_file.write_text(probe_src, encoding="utf-8")
            cc_file.write_text(probe_src, encoding="utf-8")

            subprocess.run(
                [
                    *cc_cmd,
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{REPO_ROOT / 'include'}",
                    str(c_file),
                    "-o",
                    str(c_bin),
                ],
                check=True,
            )
            subprocess.run(
                [
                    *cxx_cmd,
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{REPO_ROOT / 'include'}",
                    str(cc_file),
                    "-o",
                    str(cc_bin),
                ],
                check=True,
            )
            expected = "32,32,24,64,128,16,32,64,84,104,120,124,1"
            self.assertEqual(subprocess.check_output([str(c_bin)], text=True).strip(), expected)
            self.assertEqual(subprocess.check_output([str(cc_bin)], text=True).strip(), expected)

        self.assertEqual(ctypes.sizeof(BfDetectionStruct), 64)
        self.assertEqual(ctypes.sizeof(BfPerceptionStruct), 128)

    def test_gate2_shared_split_omni32_and_core16_folding_and_zero_leak_export(self) -> None:
        """Verify Shared Split Selector (`234,080` params), zero train mutation, and branch isolation."""
        torch.manual_seed(2026)
        for prof, expected_params, expected_ch in (
            (HeadProfile.OMNI, 234080, 192),
            (HeadProfile.CORE, 232496, 96),
        ):
            cfg = DetectorConfig(input_height=320, input_width=256, profile=prof)
            model = RepBlazeDetector(
                config=cfg,
                with_aux_p2=True,
                with_dual_o2m=True,
                teacher_channels=56,
            )
            # Verify optimizer param groups cover 100% of trainable params (including Linear KD adapters).
            groups = build_param_groups(model, 5e-4)
            grouped_count = sum(len(g["params"]) for g in groups)  # type: ignore[arg-type]
            trainable_count = sum(1 for p in model.parameters() if p.requires_grad)
            self.assertEqual(grouped_count, trainable_count)

            model.train()
            for _ in range(2):
                _ = model(torch.randn(2, 3, 320, 256))

            # Must NOT mutate model.training from True -> False during export_deploy_model()!
            deploy_before_perturb = model.export_deploy_model()
            self.assertTrue(model.training, "export_deploy_model() mutated model.training!")
            self.assertEqual(sum(p.numel() for p in deploy_before_perturb.parameters()), expected_params)

            # Perturb ALL training-only branches (O2M heads, AuxP2, KD adapters) and prove 0.0 deploy drift!
            with torch.no_grad():
                for branch in (
                    model.head3_o2m,
                    model.head4_o2m,
                    model.head5_o2m,
                    model.aux_p2_head,
                    model.kd_adapters,
                ):
                    assert branch is not None
                    for p in branch.parameters():
                        p.add_(torch.randn_like(p) * 50.0)
            deploy = model.export_deploy_model()

            model.eval()
            x = torch.randn(1, 3, 320, 256)
            with torch.inference_mode():
                fwd = model.forward_train_full(x)
                packed_train = model(x)
                packed_deploy = deploy(x)
                packed_before = deploy_before_perturb(x)

            self.assertEqual(tuple(packed_deploy.shape), (1, expected_ch, 20, 16))
            self.assertEqual(float((packed_deploy - packed_before).abs().max().item()), 0.0)
            self.assertLess(float((packed_train - packed_deploy).abs().max().item()), 1e-5)

            u3, u4, u5 = unpack_multiscale_heads_numpy(packed_train.numpy())
            h3, h4, h5 = fwd.heads_o2o
            np.testing.assert_allclose(u3, h3.numpy(), rtol=0.0, atol=0.0)
            np.testing.assert_allclose(u4, h4.numpy(), rtol=0.0, atol=0.0)
            np.testing.assert_allclose(u5, h5.numpy(), rtol=0.0, atol=0.0)
            repacked = pack_multiscale_heads_numpy(u3, u4, u5)
            np.testing.assert_allclose(repacked, packed_train.numpy(), rtol=0.0, atol=0.0)

    def test_gate3_decoder_safety_min_heap_overflow_gram_schmidt_and_nms_free(self) -> None:
        """Verify null/bounds safety, min-score workspace replacement, degenerate rot6d, and NMS-Free."""
        lib = load_native_decode_library()
        self.assertIsNotNone(lib, "Expected compiled libblazeface_decode shared library")
        assert lib is not None

        spec = PackedHeadSpec.from_input_hw(640, 640, profile=HeadProfile.OMNI)
        tf = compute_letterbox_transform(898, 1600, 640, 640)

        # 1. Workspace capacity=1 min-score replacement test (0.731059 scanned before 0.993307!).
        p3 = np.full((1, 32, 80, 80), -12.0, dtype=np.float32)
        p4 = np.full((1, 32, 40, 40), -12.0, dtype=np.float32)
        p5 = np.full((1, 32, 20, 20), -12.0, dtype=np.float32)
        p3[0, 0, 25, 20] = 1.0  # sigmoid(1.0) = 0.7310586
        p3[0, 1:5, 25, 20] = 1.0
        p3[0, 5:15, 25, 20] = 0.0
        p3[0, 25, 25, 20] = 1.0
        p3[0, 29, 25, 20] = 1.0

        p3[0, 0, 35, 50] = 5.0  # sigmoid(5.0) = 0.9933071
        p3[0, 1:5, 35, 50] = 1.2
        p3[0, 5:15, 35, 50] = 0.1
        # Inject degenerate collinear rot6d on second candidate to test deterministic identity fallback!
        p3[0, 25:28, 35, 50] = [2.0, 0.0, 0.0]
        p3[0, 28:31, 35, 50] = [5.0, 0.0, 0.0]
        p3[0, 31, 35, 50] = 2.0

        # Inject a 3rd candidate with NaN keypoint — must be cleanly rejected!
        p3[0, 0, 40, 40] = 8.0
        p3[0, 1:5, 40, 40] = 1.0
        p3[0, 5, 40, 40] = np.nan

        packed_two = pack_multiscale_heads_numpy(p3, p4, p5)
        ws_cap1 = blazeface.runtime.ExecutionWorkspace(
            max_candidates=1, max_detections=4, native_lib=lib
        )
        assert ws_cap1.view is not None
        dec_cfg = DecodeConfig(score_threshold=0.30, max_detections=4)
        percs_c1, stats_c1 = lib.decode_perceptions(
            packed_two, spec, tf, dec_cfg, ws_cap1.view, ws_cap1.perception_buffer
        )
        self.assertEqual(len(percs_c1), 1)
        self.assertEqual(stats_c1.workspace_overflow, 1)
        self.assertAlmostEqual(percs_c1[0].detection.score, 1.0 / (1.0 + np.exp(-5.0)), places=5)
        # Collinear rot6d must fall back to identity (0,0,0,1) and clear VALID_ROTATION!
        self.assertEqual(percs_c1[0].rotation_xyzw, (0.0, 0.0, 0.0, 1.0))
        self.assertEqual(percs_c1[0].valid_mask & VALID_ROTATION, 0)
        self.assertNotEqual(percs_c1[0].valid_mask & VALID_BLUR, 0)

        # Verify unchecked workspace pointer rejection & short output buffer rejection.
        bad_view = BfWorkspaceViewStruct()
        bad_view.capacity = 8
        with self.assertRaises(AbiError):
            _ = lib.decode_perceptions(
                packed_two, spec, tf, dec_cfg, bad_view, ws_cap1.perception_buffer
            )
        with self.assertRaises(AbiError):
            _ = lib.decode_perceptions(
                packed_two,
                spec,
                tf,
                DecodeConfig(max_detections=10),
                ws_cap1.view,
                ws_cap1.perception_buffer,
            )

        # 2. Inject 182 crowded faces with valid 3D rotations and verify C++17 vs NumPy in NMS & NMS-Free!
        p3_crowd = np.full((1, 32, 80, 80), -10.0, dtype=np.float32)
        injected = 0
        for gy in range(19, 61, 3):
            for gx in range(4, 77, 6):
                p3_crowd[0, 0, gy, gx] = 3.2 + 0.001 * injected
                p3_crowd[0, 1:5, gy, gx] = 0.8
                p3_crowd[0, 5:15, gy, gx] = 0.2
                p3_crowd[0, 15:20, gy, gx] = -0.7
                p3_crowd[0, 20:25, gy, gx] = 1.5 - (0.4 * (injected % 5))
                ang = 0.02 * injected
                p3_crowd[0, 25:28, gy, gx] = [np.cos(ang), np.sin(ang), 0.1]
                p3_crowd[0, 28:31, gy, gx] = [-np.sin(ang), np.cos(ang), 0.2]
                p3_crowd[0, 31, gy, gx] = -1.2
                injected += 1
        self.assertEqual(injected, 182)
        packed_crowd = pack_multiscale_heads_numpy(p3_crowd, p4, p5)

        ws_full = blazeface.runtime.ExecutionWorkspace(
            max_candidates=8400, max_detections=512, native_lib=lib
        )
        assert ws_full.view is not None
        for nms_free_flag in (False, True):
            cfg_mode = DecodeConfig(
                score_threshold=0.30,
                nms_iou_threshold=0.45,
                max_detections=512,
                nms_free=nms_free_flag,
            )
            p_cpp, s_cpp = lib.decode_perceptions(
                packed_crowd, spec, tf, cfg_mode, ws_full.view, ws_full.perception_buffer
            )
            p_py, s_py = decode_perceptions_numpy_reference(packed_crowd, spec, tf, cfg_mode)
            self.assertEqual(len(p_cpp), 182)
            self.assertEqual(s_cpp.kept_count, s_py.kept_count)
            for rc, rp in zip(p_cpp[:15], p_py[:15]):
                self.assertEqual(
                    rc.valid_mask,
                    VALID_COORDS_MASK
                    | VALID_SCALES_MASK
                    | VALID_VISIBILITY_MASK
                    | VALID_ROTATION
                    | VALID_BLUR,
                )
                self.assertAlmostEqual(rc.detection.score, rp.detection.score, places=5)
                for q_a, q_b in zip(rc.rotation_xyzw, rp.rotation_xyzw):
                    self.assertAlmostEqual(q_a, q_b, places=5)
                for sc_a, sc_b in zip(rc.scale_px, rp.scale_px):
                    self.assertAlmostEqual(sc_a, sc_b, places=4)

        # Two synthetic scenes exercise the real .mat reader without held-out data.
        import scipy.io

        def cells(*items):
            result = np.empty((len(items), 1), dtype=object)
            for i, item in enumerate(items):
                result[i, 0] = item
            return result

        with tempfile.TemporaryDirectory() as directory:
            gt_dir = Path(directory)
            box = np.array([[1., 2., 20., 30.]])
            scipy.io.savemat(gt_dir / "wider_face_val.mat", {
                "event_list": cells("event"), "file_list": cells(cells("one", "two")),
                "face_bbx_list": cells(cells(box, box)),
            })
            keep = np.array([[1]], dtype=np.int32)
            for subset in ("easy", "medium", "hard"):
                scipy.io.savemat(gt_dir / f"wider_{subset}_val.mat", {"gt_list": cells(cells(keep, keep))})
            perfect = {"event": {"one": np.column_stack((box, [0.99]))}}
            for evaluated_only, expected in ((True, 1.0), (False, 0.5)):
                scores = compute_widerface_ap(perfect, gt_dir, max_events=1, evaluated_only=evaluated_only)
                np.testing.assert_allclose(scores, [expected] * 3)

    def test_gate4_uncapped_crowd_hall_o2o_and_omni32_all_channel_gradients(self) -> None:
        """Verify >120 crowded GTs (0 truncation, 0 Hall O2O misses) and all 32 channel gradients."""
        torch.manual_seed(42)
        cfg = DetectorConfig(input_height=320, input_width=320, profile=HeadProfile.OMNI)
        model = RepBlazeDetector(config=cfg, with_aux_p2=True, with_dual_o2m=True)
        loss_fn = TinyAwareDetectionLoss(warmup_assign_epochs=1)
        x = torch.randn(2, 3, 320, 320)

        # Image 0: 130 faces (> old 80-GT cap!), including colliding faces and <4px outside-center face!
        rows: list[list[float]] = []
        for idx in range(130):
            gx = float((idx % 13) * 24 + 2)
            gy = float((idx // 13) * 24 + 2)
            w = 2.5 if idx == 0 else 10.0
            row = [0.0] * OMNI_TARGET_COLUMNS
            row[0:4] = [gx, gy, gx + w, gy + w]
            for k in range(5):
                row[4 + 2 * k] = gx + 0.2 * (k + 1) * w
                row[5 + 2 * k] = gy + 0.2 * (k + 1) * w
                row[14 + k] = 1.0
                row[19 + k] = float(k % 2)
                row[24 + k] = 1.0
            ang = 0.05 * idx
            row[29:35] = [math.cos(ang), math.sin(ang), 0.0, -math.sin(ang), math.cos(ang), 0.0]
            row[35] = 1.0
            row[36] = float(idx % 2)
            row[37] = 1.0
            rows.append(row)

        crowd_gt = torch.tensor(rows, dtype=torch.float32)
        empty_gt = torch.zeros((0, OMNI_TARGET_COLUMNS), dtype=torch.float32)

        fwd = model.forward_train_full(x)
        out = loss_fn(
            fwd.heads_o2o,
            fwd.aux_p2,
            [crowd_gt, empty_gt],
            heads_o2m=fwd.heads_o2m,
            bg_valid_flags=[True, False],
            epoch=2,
        )
        self.assertEqual(out.o2o_unmatched_gts, 0)
        self.assertTrue(bool(torch.isfinite(out.total).item()))
        out.total.backward()

        assert model.head3.pred.weight.grad is not None
        ch_grad_o2o = model.head3.pred.weight.grad.abs().sum(dim=(1, 2, 3))
        self.assertEqual(int(ch_grad_o2o.shape[0]), 32)
        self.assertTrue(bool(torch.all(torch.isfinite(ch_grad_o2o)).item()))
        self.assertTrue(
            bool(torch.all(ch_grad_o2o > 0.0).item()),
            f"Zero gradient channels found: {ch_grad_o2o.tolist()}",
        )

    def test_gate5_sub_1mb_omni32_artifacts_zero_memory_growth_and_live_ane(self) -> None:
        """Verify `< 1,000,000 B` FP32 ONNX on Omni-32, 1000-step zero leak, and live 16C ANE."""
        cfg = DetectorConfig(
            input_height=640,
            input_width=640,
            profile=HeadProfile.OMNI,
            precision=PrecisionMode.FP16,
        )
        model = RepBlazeDetector(config=cfg, with_aux_p2=True, with_dual_o2m=True)
        # Populate distinct zero-mean perturbations so constant-folding cannot deduplicate tensors.
        torch.manual_seed(2026)
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(torch.randn_like(p) * 1.0e-4)

        exe = blazeface.compile_detector(model, cfg)
        self.assertTrue(exe.o2o_capable)
        assert exe.onnx_payload is not None
        self.assertLess(len(exe.onnx_payload), MAX_DEPLOY_ARTIFACT_BYTES)

        sess = exe.create_session()
        # Verify 64-byte cache-line base alignment of 128B perception records!
        self.assertEqual(ctypes.addressof(sess.workspace.perception_buffer) % 64, 0)
        ledger_before = sess.memory_ledger()
        x_raw, tf = apply_letterbox_rgb(
            np.zeros((360, 640, 3), dtype=np.uint8), 640, 640
        )
        out_raw = sess.run_raw(x_raw)
        self.assertEqual(out_raw.shape, (1, 192, 40, 40))
        for step in range(1000):
            _ = sess.decode_perceptions_packed(
                out_raw,
                tf,
                decode_config=DecodeConfig(nms_free=(step % 2 == 1)),
            )
        ledger_after = sess.memory_ledger()
        self.assertEqual(ledger_before.native_workspace_bytes, ledger_after.native_workspace_bytes)
        self.assertEqual(ledger_before.live_storage_bytes, ledger_after.live_storage_bytes)

        # Verify non-O2O executable rejects nms_free=True fail-closed!
        legacy_model = RepBlazeDetector(config=cfg, with_dual_o2m=False)
        legacy_exe = blazeface.compile_detector(legacy_model, cfg)
        self.assertFalse(legacy_exe.o2o_capable)
        with self.assertRaises(ConfigurationError):
            _ = legacy_exe.create_session(decode_config=DecodeConfig(nms_free=True))

        with tempfile.TemporaryDirectory() as tmp:
            bundle = export_huggingface_bundle(model, tmp, config=cfg)
            st_size = (bundle / "model.safetensors").stat().st_size
            fp16_size = (bundle / "onnx" / "detector-fp16.onnx").stat().st_size
            fp32_size = (bundle / "onnx" / "detector.onnx").stat().st_size
            self.assertLess(st_size, 500_000)
            self.assertLess(fp16_size, 500_000)
            self.assertLess(fp32_size, MAX_DEPLOY_ARTIFACT_BYTES)

            deploy = model.export_deploy_model()
            load_safetensors_weights(deploy, bundle / "model.safetensors")
            _ = save_safetensors_weights(deploy, Path(tmp) / "roundtrip.safetensors")
            _ = export_onnx_bytes(deploy, cfg, precision=PrecisionMode.FP32)

        ane_cfg = DetectorConfig(
            input_height=320,
            input_width=320,
            profile=HeadProfile.OMNI,
            target=CompileTarget.MEGART_ANE,
            precision=PrecisionMode.W8A16,
        )
        if is_megart_ane_available():
            ane_exe = blazeface.compile_detector(model, ane_cfg)
            self.assertLess(int(ane_exe.weight_bytes), 255_000)
            ane_sess = ane_exe.create_session()
            x320, _ = apply_letterbox_rgb(np.zeros((240, 320, 3), dtype=np.uint8), 320, 320)
            ane_out = ane_sess.run_raw(x320)
            self.assertEqual(ane_out.shape, (1, 192, 20, 20))
            self.assertTrue(bool(np.all(np.isfinite(ane_out))))
            ane_sess.close()
        elif is_megart_available():
            with self.assertRaisesRegex(
                ConfigurationError, "MegaRT Apple ANE runtime is disabled or unavailable on this host"
            ):
                blazeface.compile_detector(model, ane_cfg)

        _ = decode_rot6d_to_quaternion((1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
        _ = decode_and_nms_numpy_reference(out_raw, exe.head_spec, tf, DecodeConfig())

    def test_gate6_torch_free_import_static_auditor_and_dynamic_zero_scc(self) -> None:
        """Verify torch-free import, `check_ai_infra_standards.py` 0 violations, and dynamic 0-SCC."""
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        code = (
            "import sys, blazeface; "
            "assert len(blazeface.__all__) <= 8, len(blazeface.__all__); "
            "cfg = blazeface.DetectorConfig(); "
            "assert 'torch' not in sys.modules, 'torch leaked at import!'; "
            "print(cfg.profile.value, cfg.input_height)"
        )
        out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip()
        self.assertEqual(out, "omni 640")

        # Verify static + literal importlib.import_module dependency graph has 0 Tarjan SCCs!
        pkg_root = REPO_ROOT / "src" / "blazeface"
        mod_files: dict[str, Path] = {}
        for py in pkg_root.rglob("*.py"):
            rel = py.relative_to(REPO_ROOT / "src").with_suffix("")
            parts = list(rel.parts)
            mod_name = ".".join(parts[:-1]) if parts[-1] == "__init__" else ".".join(parts)
            mod_files[mod_name] = py

        adj: dict[str, set[str]] = {m: set() for m in mod_files}
        for mod_name, py in mod_files.items():
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                targets: list[str] = []
                if isinstance(node, ast.Import):
                    targets.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    targets.append(node.module)
                    for alias in node.names:
                        targets.append(f"{node.module}.{alias.name}")
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "import_module"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    targets.append(node.args[0].value)
                for tgt in targets:
                    if tgt in mod_files and tgt != mod_name:
                        adj[mod_name].add(tgt)

        # Reachability cycle check across all internal modules (both static & dynamic).
        for start in adj:
            seen: set[str] = set()
            stack = list(adj[start])
            while stack:
                cur = stack.pop()
                if cur == start:
                    self.fail(f"Internal static+dynamic dependency cycle detected involving {start}")
                if cur not in seen:
                    seen.add(cur)
                    stack.extend(adj.get(cur, ()))

        auditor = (
            Path.home()
            / ".gemini/config/skills/industrial-ai-infra-standards/scripts/check_ai_infra_standards.py"
        )
        if auditor.is_file():
            res = subprocess.check_output(
                [
                    sys.executable,
                    str(auditor),
                    "--package-dir",
                    str(pkg_root),
                    "--repo-root",
                    str(REPO_ROOT),
                    "--layer-map",
                    '{"abi":1,"runtime":2,"compile":3,"integrations":4}',
                    "--max-top-exports",
                    "8",
                ],
                text=True,
            )
            parsed = json.loads(res)
            self.assertEqual(parsed["status"], "PASS", msg=res)
            self.assertEqual(parsed["violations_count"], 0, msg=res)

    def test_gate7_codex_round1_regressions(self) -> None:
        """Verify all 10 deterministic regression cases from Codex Round 1 destructive review."""
        from PIL import Image

        # 1. [P0] 1,750-face multi-threaded O2M duplicate-destination determinism & exact argmax.
        loss_fn = TinyAwareDetectionLoss(warmup_assign_epochs=1, tal_topk=10)
        g_num = 1750
        n_anc = 8400
        gen = torch.Generator().manual_seed(20261227)
        gt_b = torch.zeros((g_num,), dtype=torch.long)
        # Force heavy collisions onto a narrow subset of 220 anchors (deduplicated per GT row)!
        cand_idx = torch.randint(0, 220, (g_num, 28), generator=gen, dtype=torch.long)
        dup_row = cand_idx[:, :, None] == cand_idx[:, None, :]
        cand_val = ~torch.triu(dup_row, diagonal=1).any(dim=1)
        ious = torch.rand((g_num, 28), generator=gen, dtype=torch.float32) * 0.9 + 0.05
        nwds = torch.rand((g_num, 28), generator=gen, dtype=torch.float32) * 0.9 + 0.05
        cls_p = torch.rand((1, n_anc), generator=gen, dtype=torch.float32) * 0.9 + 0.05

        prev_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            ref_pos, ref_gt, ref_qt = loss_fn._assign_o2m_sparse(
                1, n_anc, gt_b, cand_idx, cand_val, ious, nwds, cls_p, epoch=6
            )
            torch.set_num_threads(min(prev_threads, 8))
            for _ in range(8):
                mt_pos, mt_gt, mt_qt = loss_fn._assign_o2m_sparse(
                    1, n_anc, gt_b, cand_idx, cand_val, ious, nwds, cls_p, epoch=6
                )
                self.assertTrue(torch.equal(ref_pos, mt_pos))
                self.assertTrue(torch.equal(ref_gt, mt_gt))
                self.assertTrue(torch.equal(ref_qt, mt_qt))
        finally:
            torch.set_num_threads(prev_threads)

        # Verify every assigned anchor matches the exact argmax-(align, -gt) GT and its quality!
        geom_q = 0.76 * ious + 0.24 * nwds
        p_cand = cls_p[gt_b.unsqueeze(1), cand_idx]
        align_mat = torch.where(
            cand_val, p_cand.pow(0.5) * geom_q.pow(3.0), torch.zeros_like(geom_q)
        )
        top_v, top_p = torch.topk(align_mat, k=10, dim=1, largest=True)
        expected_qt_mat = ious.clamp(0.0, 1.0)
        oracle_best: dict[int, tuple[float, int, float]] = {}
        for g_i in range(g_num):
            for k_i in range(10):
                al_v = float(top_v[g_i, k_i].item())
                if al_v <= 0.0:
                    continue
                sl = int(top_p[g_i, k_i].item())
                aid = int(cand_idx[g_i, sl].item())
                qv = float(expected_qt_mat[g_i, sl].item())
                prev = oracle_best.get(aid)
                if prev is None or (al_v, -g_i) > (prev[0], -prev[1]):
                    oracle_best[aid] = (al_v, g_i, qv)
        self.assertEqual(int(ref_pos[0].sum().item()), len(oracle_best))
        for a_id, (_, exp_g, exp_q) in oracle_best.items():
            self.assertTrue(bool(ref_pos[0, a_id].item()))
            self.assertEqual(int(ref_gt[0, a_id].item()), exp_g)
            self.assertAlmostEqual(float(ref_qt[0, a_id].item()), exp_q, places=6)

        # 2. Post-scale FLT_MAX overflow rejection in C++17 and Python decoders (even clip=True).
        lib = load_native_decode_library()
        assert lib is not None
        spec = PackedHeadSpec.from_input_hw(640, 640, profile=HeadProfile.OMNI)
        tf = compute_letterbox_transform(640, 640, 640, 640)
        p3 = np.full((1, 32, 80, 80), -12.0, dtype=np.float32)
        p4 = np.full((1, 32, 40, 40), -12.0, dtype=np.float32)
        p5 = np.full((1, 32, 20, 20), -12.0, dtype=np.float32)
        flt_max = np.finfo(np.float32).max
        p3[0, 0, 10, 10] = 6.0
        p3[0, 1:5, 10, 10] = 1.0
        p3[0, 5, 10, 10] = flt_max  # flt_max * 8.0 -> +Inf after scale!
        p3[0, 0, 20, 20] = 6.0
        p3[0, 1:5, 20, 20] = [1.0, 1.0, flt_max, 1.0]  # box x2 -> +Inf before clip!
        packed_ovf = pack_multiscale_heads_numpy(p3, p4, p5)
        ws = blazeface.runtime.ExecutionWorkspace(max_candidates=256, max_detections=16, native_lib=lib)
        assert ws.view is not None
        c_ovf, _ = lib.decode_perceptions(
            packed_ovf,
            spec,
            tf,
            DecodeConfig(clip_to_source=True, max_detections=16),
            ws.view,
            ws.perception_buffer,
        )
        py_ovf, _ = decode_perceptions_numpy_reference(
            packed_ovf, spec, tf, DecodeConfig(clip_to_source=True, max_detections=16)
        )
        self.assertEqual(len(c_ovf), 0)
        self.assertEqual(len(py_ovf), 0)

        # 3 & 4. Session single-NaN rot_6d graceful fallback + strict o2o_capable string parsing.
        p3_nan = np.full((1, 32, 80, 80), -12.0, dtype=np.float32)
        p3_nan[0, 0, 30, 30] = 5.0
        p3_nan[0, 1:5, 30, 30] = 2.0
        p3_nan[0, 25, 30, 30] = np.nan
        packed_nan_rot = pack_multiscale_heads_numpy(p3_nan, p4, p5)

        det_cfg = DetectorConfig(
            input_height=640,
            input_width=640,
            profile=HeadProfile.OMNI,
            precision=PrecisionMode.FP16,
        )
        exe_false_str = blazeface.Executable(
            config=det_cfg,
            head_spec=spec,
            weight_bytes=936320,
            runner_factory=lambda: (lambda _x: packed_nan_rot, 0),
            metadata={"o2o_capable": "false"},
        )
        self.assertFalse(exe_false_str.o2o_capable)
        with self.assertRaises(ConfigurationError):
            _ = exe_false_str.create_session(decode_config=DecodeConfig(nms_free=True))

        sess_nan = exe_false_str.create_session(decode_config=DecodeConfig(score_threshold=0.3))
        percs_nan = sess_nan.perceive_rgb(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(len(percs_nan), 1)
        self.assertEqual(percs_nan[0].rotation_xyzw, (0.0, 0.0, 0.0, 1.0))
        self.assertEqual(percs_nan[0].valid_mask & VALID_ROTATION, 0)

        # 5. Gimbal-lock Euler round-trip at yaw = +90 deg and yaw = -90 deg (pitch = +30 deg).
        for yaw_deg in (90.0, -90.0):
            p_rad = math.radians(30.0)
            y_rad = math.radians(yaw_deg)
            rx = np.array(
                [[1.0, 0.0, 0.0], [0.0, math.cos(p_rad), -math.sin(p_rad)], [0.0, math.sin(p_rad), math.cos(p_rad)]]
            )
            ry = np.array(
                [[math.cos(y_rad), 0.0, math.sin(y_rad)], [0.0, 1.0, 0.0], [-math.sin(y_rad), 0.0, math.cos(y_rad)]]
            )
            rot = ry @ rx  # R_z(0) @ R_y(+-90) @ R_x(30)
            r6 = (
                float(rot[0, 0]),
                float(rot[1, 0]),
                float(rot[2, 0]),
                float(rot[0, 1]),
                float(rot[1, 1]),
                float(rot[2, 1]),
            )
            quat, ok_q = decode_rot6d_to_quaternion(r6)
            self.assertTrue(ok_q)
            perc_gl = Perception(
                detection=percs_nan[0].detection,
                scale_px=(1.0, 1.0, 1.0, 1.0, 1.0),
                visibility=(1.0, 1.0, 1.0, 1.0, 1.0),
                rotation_xyzw=quat,
                blur_probability=0.0,
                valid_mask=VALID_ROTATION,
            )
            p_out, y_out, r_out = perc_gl.euler_pyr_degrees()
            self.assertAlmostEqual(p_out, 30.0, places=3)
            self.assertAlmostEqual(y_out, yaw_deg, places=3)
            self.assertAlmostEqual(r_out, 0.0, places=3)

        # 6. ONNX_CPU FP32 live storage weight bytes accounting + strict o2o_capable in exporter/ONNX.
        m_omni = RepBlazeDetector(config=det_cfg, with_dual_o2m=True)
        exe_ort = blazeface.compile_detector(m_omni, det_cfg)
        self.assertEqual(exe_ort.weight_bytes, 936_320)

        class _StringFalseDeployWrapper(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self.inner = inner.export_deploy_model()  # type: ignore[operator]
                self.o2o_capable = "false"

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.inner(x)

        str_false_mod = _StringFalseDeployWrapper(m_omni)
        exe_str_false = blazeface.compile_detector(str_false_mod, det_cfg)
        self.assertFalse(exe_str_false.o2o_capable)
        assert exe_str_false.onnx_payload is not None
        self.assertIn(b"\x0a\x0bo2o_capable\x12\x010", exe_str_false.onnx_payload)
        with self.assertRaises(ConfigurationError):
            _ = exe_str_false.create_session(decode_config=DecodeConfig(nms_free=True))

        # 7. P2 AuxP2 & ScaleBalancedDistillationLoss ignore_boxes zero-gradient protection.
        aux_p2 = torch.zeros((1, 16, 80, 80), dtype=torch.float32, requires_grad=True)
        with torch.no_grad():
            aux_p2[0, 0, 10:15, 10:15] = 6.0  # center pixels (42..58, 42..58)
        ign_p2 = [torch.tensor([[36.0, 36.0, 64.0, 64.0]], dtype=torch.float32)]
        h_zero = (
            torch.full((1, 32, 40, 40), -20.0),
            torch.full((1, 32, 20, 20), -20.0),
            torch.full((1, 32, 10, 10), -20.0),
        )
        lb = loss_fn(
            h_zero,
            aux_p2,
            [torch.zeros((0, OMNI_TARGET_COLUMNS))],
            ignore_boxes=ign_p2,
        )
        lb.total.backward()
        assert aux_p2.grad is not None
        self.assertEqual(float(aux_p2.grad[0, 0, 10:15, 10:15].abs().max().item()), 0.0)

        kd_loss_fn = ScaleBalancedDistillationLoss(hard_neg_threshold=0.20)
        s_neck = (
            torch.randn(1, 32, 40, 40, requires_grad=True),
            torch.randn(1, 32, 20, 20, requires_grad=True),
            torch.randn(1, 32, 10, 10, requires_grad=True),
        )
        t_neck = (
            torch.randn(1, 56, 40, 40),
            torch.randn(1, 56, 20, 20),
            torch.randn(1, 56, 10, 10),
        )
        adps = torch.nn.ModuleList([torch.nn.Linear(32, 56, bias=False) for _ in range(3)])
        h_fp = [
            torch.full((1, 32, 40, 40), -10.0),
            torch.full((1, 32, 20, 20), -10.0),
            torch.full((1, 32, 10, 10), -10.0),
        ]
        h_fp[0][0, 0, 5, 5] = 6.0  # cell [40..48, 40..48] has prob > 0.99
        kd_val = kd_loss_fn(
            s_neck,
            t_neck,
            adps,
            (h_fp[0], h_fp[1], h_fp[2]),
            [torch.zeros((0, OMNI_TARGET_COLUMNS))],
            bg_valid_flags=[True],
            ignore_boxes=[torch.tensor([[38.0, 38.0, 50.0, 50.0]])],
        )
        self.assertEqual(float(kd_val.item()), 0.0)

        # 8. Overlapping-face synthetic occlusion & non-fabrication of vis=1 on unverified faces.
        canvas = np.full((200, 200, 3), 128, dtype=np.uint8)
        boxes_ov = np.array([[20.0, 20.0, 120.0, 120.0], [22.0, 22.0, 122.0, 122.0]], dtype=np.float32)
        kps_ov = np.array(
            [
                [[45.0, 55.0], [85.0, 55.0], [65.0, 75.0], [50.0, 95.0], [80.0, 95.0]],
                [[46.0, 55.0], [86.0, 55.0], [66.0, 75.0], [51.0, 95.0], [81.0, 95.0]],
            ],
            dtype=np.float32,
        )
        kv_ov = np.ones((2, 5), dtype=np.float32)
        vt_ov = np.ones((2, 5), dtype=np.float32)
        vv_ov = np.zeros((2, 5), dtype=np.float32)
        bt_ov = np.zeros((2,), dtype=np.float32)
        bv_ov = np.zeros((2,), dtype=np.float32)
        _, vt_after, vv_after, _, bv_after = _apply_synthetic_occlusion_and_blur(
            canvas,
            boxes_ov,
            kps_ov,
            kv_ov,
            vt_ov,
            vv_ov,
            bt_ov,
            bv_ov,
            occlude_prob=1.0,
            blur_prob=0.0,
        )
        # Every supervised visibility label on unverified faces must strictly be vis_target == 0.0!
        supervised_pts = vv_after > 0.5
        self.assertTrue(bool(np.any(supervised_pts)))
        self.assertTrue(bool(np.all(vt_after[supervised_pts] == 0.0)))
        self.assertTrue(bool(np.all(bv_after == 0.0)))

        # 9 & 10. 21-pt AFLW2000 GT oracle (including |yaw|=95 deg) + fail-closed dedup & leak gates.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            with self.assertRaises(ValueError):
                _ = deduplicate_against_wider_val([], tmp_p / "nonexistent")

            aflw_d = tmp_p / "aflw"
            tr_d = tmp_p / "train"
            aflw_d.mkdir()
            tr_d.mkdir()
            img_arr = np.full((128, 128, 3), 90, dtype=np.uint8)
            img1 = aflw_d / "sample_a.jpg"
            Image.fromarray(img_arr).save(img1)

            # Nested path overlap check
            bad_cfg_nest = TrainConfig(
                dataset_root=str(tmp_p),
                ground_truth_dir=str(tmp_p),
                output_dir=str(tmp_p / "out"),
                aflw2000_dir=str(aflw_d),
            )
            with self.assertRaises(ValueError):
                _verify_heldout_aflw2000_disjoint(bad_cfg_nest)

            # Byte-identical copy leak check under separate directory & filename
            leaked_copy = tr_d / "renamed_leak.jpg"
            leaked_copy.write_bytes(img1.read_bytes())
            bad_cfg_sha = TrainConfig(
                dataset_root=str(tr_d),
                ground_truth_dir=str(tmp_p),
                output_dir=str(tmp_p / "out"),
                aflw2000_dir=str(aflw_d),
            )
            with self.assertRaises(ValueError):
                _verify_heldout_aflw2000_disjoint(bad_cfg_sha, [leaked_copy])

            # 21-pt AFLW2000 oracle check (45 deg normal + 95 deg >90 + 135 deg >99 geodesic-only!)
            img2 = aflw_d / "sample_b.jpg"
            Image.fromarray(np.full((128, 128, 3), 180, dtype=np.uint8)).save(img2)
            img3 = aflw_d / "sample_c.jpg"
            Image.fromarray(np.full((128, 128, 3), 240, dtype=np.uint8)).save(img3)

            lm21 = np.zeros((2, 21), dtype=np.float64)
            gt5_pts = [(40.0, 45.0), (84.0, 45.0), (62.0, 66.0), (46.0, 88.0), (78.0, 88.0)]
            for idx21, (gx, gy) in zip((7, 10, 14, 17, 19), gt5_pts):
                lm21[0, idx21] = gx
                lm21[1, idx21] = gy
            meta_21 = {
                "sample_a.jpg": {
                    "bbox": [20.0, 20.0, 108.0, 108.0],
                    "pose": [45.0, -15.0, 10.0],
                    "landmarks": lm21.tolist(),
                },
                "sample_b.jpg": {
                    "bbox": [20.0, 20.0, 108.0, 108.0],
                    "pose": [95.0, 12.0, -8.0],
                    "landmarks": lm21.tolist(),
                },
                "sample_c.jpg": {
                    "bbox": [20.0, 20.0, 108.0, 108.0],
                    "pose": [135.0, -20.0, 15.0],
                    "landmarks": lm21.tolist(),
                },
            }
            json_21 = tmp_p / "val_aflw.json"
            json_21.write_text(json.dumps(meta_21), encoding="utf-8")

            def _oracle_runner(x_in: np.ndarray) -> np.ndarray:
                mean_v = float(x_in.mean())
                if mean_v < 0.5:
                    yaw_val, pitch_val, roll_val = (45.0, -15.0, 10.0)
                elif mean_v < 0.8:
                    yaw_val, pitch_val, roll_val = (95.0, 12.0, -8.0)
                else:
                    yaw_val, pitch_val, roll_val = (135.0, -20.0, 15.0)
                p3_o = np.full((1, 32, 80, 80), -15.0, dtype=np.float32)
                p4_o = np.full((1, 32, 40, 40), -15.0, dtype=np.float32)
                p5_o = np.full((1, 32, 20, 20), -15.0, dtype=np.float32)
                cx_net, cy_net = 15.5 * 16.0, 15.5 * 16.0
                p4_o[0, 0, 15, 15] = 8.0
                p4_o[0, 1, 15, 15] = (cx_net - 20.0 * 5.0) / 16.0
                p4_o[0, 2, 15, 15] = (cy_net - 20.0 * 5.0) / 16.0
                p4_o[0, 3, 15, 15] = (108.0 * 5.0 - cx_net) / 16.0
                p4_o[0, 4, 15, 15] = (108.0 * 5.0 - cy_net) / 16.0
                for k_i, (gx, gy) in enumerate(gt5_pts):
                    p4_o[0, 5 + 2 * k_i, 15, 15] = (gx * 5.0 - cx_net) / 16.0
                    p4_o[0, 6 + 2 * k_i, 15, 15] = (gy * 5.0 - cy_net) / 16.0
                p4_o[0, 15:20, 15, 15] = -2.0
                p4_o[0, 25:31, 15, 15] = euler_ypr_deg_to_rot6d(yaw_val, pitch_val, roll_val)
                return pack_multiscale_heads_numpy(p3_o, p4_o, p5_o)

            oracle_exe = blazeface.Executable(
                config=det_cfg,
                head_spec=spec,
                weight_bytes=936320,
                runner_factory=lambda: (_oracle_runner, 0),
                metadata={"o2o_capable": True},
            )
            oracle_sess = oracle_exe.create_session()
            rep_21 = evaluate_session_on_aflw2000(oracle_sess, json_21, aflw_d)
            self.assertEqual(rep_21.images_evaluated, 3)
            self.assertAlmostEqual(rep_21.recall_rate, 1.0, places=5)
            self.assertLess(rep_21.geodesic_mae_deg, 1.0e-3)
            self.assertLess(rep_21.euler_mae_deg, 1.0e-3)
            self.assertAlmostEqual(rep_21.empirical_cov_4px, 1.0, places=5)
            self.assertGreater(rep_21.predicted_cov_4px, 0.90)


if __name__ == "__main__":
    unittest.main()
