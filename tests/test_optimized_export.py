"""Folded graph, serialization and planner checks for the expanded detector."""

from __future__ import annotations

import importlib
import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

import numpy as np
import onnx
import torch
from blazeface import CompileTarget, DecodeConfig, DetectorConfig, Executable, Session, compile_detector
from blazeface.compile import megart_backend, serialization
from blazeface.config import ARCHITECTURE_FIELDS, QualityCalibration
from blazeface.errors import ConfigurationError, VerificationError
from blazeface.integrations import hub
from blazeface.types import HeadProfile, PrecisionMode
from safetensors.torch import save_file
from workloads.detection import RepBlazeDetector

__all__ = ("OptimizedExportTest",)


def _legacy_config() -> DetectorConfig:
    return DetectorConfig.apex_seed(stage4_depth=2, stage5_depth=2, head_cls_depth=1, head_cls_channels=16)


class OptimizedExportTest(unittest.TestCase):
    """Check deployment contracts using deterministic synthetic weights and images.

    Attributes:
        root: Private directory for each test's serialized artifacts.
    """

    def setUp(self) -> None:
        """Isolate initialization and temporary bundles between tests."""
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(34)

    def test_depth_validation_and_legacy_layout(self) -> None:
        """Reject unsupported block counts and preserve the original Stage A names."""
        for key, value in (("head_cls_depth", 0), ("head_cls_depth", 3), ("stage4_depth", True),
                           ("stage3_depth", 3), ("stage3_depth", 6), ("stage3_depth", 4.0),
                           ("head_reg_depth", 0), ("head_reg_depth", 3), ("head_reg_depth", True),
                           ("stage5_depth", 2.0), ("stage4_depth", 1), ("stage5_depth", 4)):
            with self.subTest(key=key, value=value), self.assertRaises(ConfigurationError):
                DetectorConfig.apex(**{key: value})
        with self.assertRaises(ConfigurationError):
            DetectorConfig.nano(head_cls_depth=2)
        with self.assertRaises(ConfigurationError):
            DetectorConfig.nano(head_reg_depth=2)
        cfg = _legacy_config()
        old = RepBlazeDetector(cfg).eval()
        state = old.state_dict()
        self.assertIn("head3_o2m.cls_stem.conv3.weight", state)
        self.assertNotIn("stage4.2.conv3.weight", state)
        RepBlazeDetector(cfg).load_state_dict(state, strict=True)
        folded = old.export_deploy_model("o2m")
        self.assertEqual(sum(p.numel() for p in folded.parameters()), 376_264)
        self.assertEqual(tuple(folded.head4[1].weight.shape), (32, 48, 1, 1))
        with self.assertRaisesRegex(VerificationError, "620,280"):
            hub.export_huggingface_bundle(old, self.root)

    def test_perception_requires_decoupled_omni_heads(self) -> None:
        self.assertEqual(DetectorConfig.apex().perception_channels, 0)
        self.assertEqual(DetectorConfig.apex_perception().perception_channels, 12)
        self.assertEqual(DetectorConfig.apex_perception(perception_channels=0), DetectorConfig.apex())
        for value in (True, False, -1, 4, 11, 13, 12.0):
            with self.subTest(value=value), self.assertRaises(ConfigurationError):
                DetectorConfig.apex(perception_channels=value)
        with self.assertRaises(ConfigurationError):
            DetectorConfig.nano(perception_channels=12)
        with self.assertRaises(ConfigurationError):
            DetectorConfig.apex_perception(profile=HeadProfile.CORE)

    @torch.no_grad()
    def test_all_prediction_depth_pairs(self) -> None:
        """Both tower depths can be varied independently without changing packed layout."""
        sample = torch.rand(1, 3, 64, 64)
        for cls_depth in (1, 2):
            for reg_depth in (1, 2):
                cfg = DetectorConfig.apex(input_width=64, input_height=64,
                                          head_cls_depth=cls_depth, head_reg_depth=reg_depth)
                model = RepBlazeDetector(cfg).eval()
                self.assertEqual(len(model.stage3), 5)
                deployed = model.export_deploy_model("o2o")
                torch.testing.assert_close(deployed(sample), model(sample), atol=1e-5, rtol=1e-6)
                if cls_depth == reg_depth == 2:
                    self.assertEqual(sum(p.numel() for p in deployed.parameters()), 620_280)
                    self.assertEqual(len(deployed.head3.reg_stem), 2)
                    for tower in (deployed.head3, deployed.head4, deployed.head5):
                        for conv, relu in tower.reg_stem:
                            self.assertEqual((conv.groups, conv.kernel_size), (1, (3, 3)))
                            self.assertIsInstance(relu, torch.nn.ReLU)
                self.assertFalse(any(isinstance(m, torch.nn.BatchNorm2d) for m in deployed.modules()))

    def test_seed_artifacts_default_to_original_shallow_regressor(self) -> None:
        """Preserve the previous classifier and regressor layouts in old metadata."""
        cfg = DetectorConfig.apex_seed(input_width=64, input_height=64)
        model = RepBlazeDetector(cfg).eval()
        self.assertIn("head3.reg_stem.conv3.weight", model.state_dict())
        folded = model.export_deploy_model("o2m")
        self.assertEqual(sum(p.numel() for p in folded.parameters()), 493_600)
        proto = onnx.load_from_string(serialization.export_onnx_bytes(folded, cfg))
        props = {p.key: p.value for p in proto.metadata_props
                 if p.key not in ("stage3_depth", "head_reg_depth")}
        onnx.helper.set_model_props(proto, props)
        with closing(Session.from_onnx(proto.SerializeToString())) as session:
            self.assertEqual(session.executable.config, cfg)
        weights = self.root / "seed.safetensors"
        save_file(folded.state_dict(), str(weights), metadata=props)
        restored = RepBlazeDetector(cfg).eval().export_deploy_model("o2m")
        serialization.load_safetensors_weights(restored, weights)
        torch.testing.assert_close(restored.state_dict(), folded.state_dict(), rtol=0, atol=0)

    def test_legacy_artifacts_without_depth_metadata(self) -> None:
        """Default old ONNX, manifest and safetensors files to their original topology."""
        cfg = _legacy_config()
        model = RepBlazeDetector(cfg).eval().export_deploy_model("o2m")
        proto = onnx.load_from_string(serialization.export_onnx_bytes(model, cfg))
        props = {p.key: p.value for p in proto.metadata_props
                 if not p.key.endswith("_depth") and p.key != "perception_channels"}
        onnx.helper.set_model_props(proto, props)
        with closing(Session.from_onnx(proto.SerializeToString())) as session:
            self.assertEqual(session.executable.config, cfg)
            directory = session.executable.save(self.root)
        path = directory / "manifest.json"
        manifest = json.loads(path.read_text())
        for name in ("stage3_depth", "stage4_depth", "stage5_depth", "head_cls_depth", "head_reg_depth",
                     "perception_channels"):
            del manifest["config"][name]
        path.write_text(json.dumps(manifest))
        self.assertEqual(Executable.load(directory).config, cfg)
        weights = directory / "model.safetensors"
        save_file(model.state_dict(), str(weights), metadata=props)
        restored = RepBlazeDetector(cfg).eval().export_deploy_model("o2m")
        serialization.load_safetensors_weights(restored, weights)
        torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)

    def test_compact_fp16_round_trip(self) -> None:
        """Preserve ports and bitwise output when shortening internal ONNX names."""
        quality = QualityCalibration((0.15, 2.1, -0.25, 1.2, -2.7, 0.7))
        cfg = DetectorConfig.apex(decode=DecodeConfig(
            quality_calibration=quality, score_threshold=.02, nms_iou_threshold=.40,
            top_k_pre_nms=8400, max_detections=8400, clip_to_source=False, box_vote=True,
        ))
        model = RepBlazeDetector(cfg).eval()
        with mock.patch.object(serialization, "_compact_onnx_names"):
            original = serialization.export_onnx_bytes(model, cfg, head_source="o2m")
        compact = serialization.export_onnx_bytes(model, cfg, head_source="o2m")
        self.assertLess(len(compact), min(len(original), 1_260_000))
        proto = onnx.load_from_string(compact)
        self.assertEqual([v.name for v in proto.graph.input], ["images"])
        self.assertEqual([v.name for v in proto.graph.output], ["packed_predictions"])
        self.assertFalse({"Slice", "Split"} & {n.op_type for n in proto.graph.node})
        meta = {prop.key: prop.value for prop in proto.metadata_props}
        for name in ARCHITECTURE_FIELDS:
            self.assertEqual(int(meta[name]), getattr(cfg, name))
        sample = np.random.default_rng(5).random((1, 3, 640, 640), dtype=np.float32)
        with closing(Session.from_onnx(original)) as before, closing(Session.from_onnx(compact)) as after:
            np.testing.assert_array_equal(before.run_raw(sample), after.run_raw(sample))
            self.assertEqual(after.executable.config, cfg)
            self.assertEqual(Executable.load(after.executable.save(self.root)).config, cfg)

    def test_exact_artifact_limits_and_architecture(self) -> None:
        """Check strict byte cutoffs and reject incompatible architecture metadata."""
        cfg = DetectorConfig.apex()
        model = RepBlazeDetector(cfg).eval()
        for precision, limit in ((PrecisionMode.FP16, 1_260_000), (PrecisionMode.FP32, 2_520_000)):
            sizes = {PrecisionMode.FP16: 100, PrecisionMode.FP32: 100, precision: limit}
            with mock.patch.object(hub, "export_onnx_bytes",
                                   side_effect=lambda *_, precision: bytes(sizes[precision])), \
                    self.assertRaisesRegex(VerificationError, "bytes"):
                hub.export_huggingface_bundle(model, self.root, export_dual_head=False)
        with self.assertRaisesRegex(VerificationError, "architecture"):
            serialization.export_onnx_bytes(model, DetectorConfig.apex(stage4_depth=2))
        weights = serialization.save_safetensors_weights(model, self.root / "model.safetensors")
        target = RepBlazeDetector(DetectorConfig.apex(stage4_depth=2)).export_deploy_model()
        with self.assertRaisesRegex(VerificationError, "stage4_depth"):
            serialization.load_safetensors_weights(target, weights)

    @torch.no_grad()
    def test_selector_layout_and_exact_packing(self) -> None:
        """Only the perception model compresses the frozen space-to-depth kernel."""
        fields = torch.randn(2, 16, 8, 10)
        packed = torch.nn.functional.pixel_unshuffle(fields, 2)
        for cfg, groups, count in ((DetectorConfig.nano(), 1, 234_080),
                                   (DetectorConfig.apex(), 1, 620_280),
                                   (DetectorConfig.apex_perception(), 16, 624_290)):
            model = RepBlazeDetector(cfg).eval()
            deploy = model.export_deploy_model()
            self.assertEqual(sum(p.numel() for p in deploy.parameters()), count)
            for selector in (model.selector, deploy.selector):
                self.assertEqual(selector.groups, groups)
                self.assertEqual(selector.weight.shape, (64, 16 // groups, 2, 2))
                self.assertFalse(selector.weight.requires_grad)
                self.assertIsNone(selector.bias)
                self.assertTrue(torch.equal(selector(fields).view(torch.int32), packed.view(torch.int32)))

    @torch.no_grad()
    def test_densify_grouped_convs_preserves_outputs_and_source(self) -> None:
        """Expand grouped convolution weights without changing the compact deploy model."""
        deploy = RepBlazeDetector(DetectorConfig.apex_perception()).eval().export_deploy_model("o2m")
        dense = megart_backend._densify_grouped_convs(deploy, torch)
        sample = torch.linspace(-1.0, 1.0, 3 * 64 * 64).reshape(1, 3, 64, 64)
        expected = deploy(sample)
        actual = dense(sample)
        max_abs_diff = float((actual - expected).abs().max())

        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(max_abs_diff, 0.0)
        self.assertEqual(deploy.selector.groups, 16)
        self.assertEqual(tuple(deploy.selector.weight.shape), (64, 1, 2, 2))
        self.assertEqual(dense.selector.groups, 1)
        self.assertEqual(tuple(dense.selector.weight.shape), (64, 16, 2, 2))
        self.assertEqual(sum(param.numel() for param in deploy.parameters()), 624_290)
        self.assertEqual(deploy.training, dense.training)
        self.assertFalse(dense.selector.weight.requires_grad)

        grouped = torch.nn.Conv2d(
            4, 6, kernel_size=(3, 2), stride=(2, 1), padding=(2, 0),
            dilation=(2, 1), groups=2, bias=True, dtype=torch.float64,
        )
        grouped_model = torch.nn.Sequential(grouped).train()
        dense_grouped = megart_backend._densify_grouped_convs(grouped_model, torch)
        probe = torch.linspace(-1.0, 1.0, 4 * 12 * 7, dtype=torch.float64).reshape(1, 4, 12, 7)
        torch.testing.assert_close(
            grouped_model(probe), dense_grouped(probe), rtol=0.0, atol=1e-13
        )
        self.assertEqual(dense_grouped[0].groups, 1)
        self.assertEqual(dense_grouped[0].stride, grouped.stride)
        self.assertEqual(dense_grouped[0].padding, grouped.padding)
        self.assertEqual(dense_grouped[0].dilation, grouped.dilation)
        self.assertEqual(dense_grouped[0].weight.dtype, grouped.weight.dtype)
        self.assertEqual(dense_grouped[0].weight.device, grouped.weight.device)
        self.assertTrue(dense_grouped.training)
        self.assertFalse(dense_grouped[0].weight.requires_grad)
        self.assertFalse(dense_grouped[0].bias.requires_grad)

    def test_densify_grouped_convs_rejects_nonzero_padding_mode(self) -> None:
        """Reject grouped padding semantics that cannot be represented by zero padding."""
        model = torch.nn.Sequential(
            torch.nn.Conv2d(4, 8, 3, padding=1, groups=4, padding_mode="reflect")
        )
        with self.assertRaisesRegex(VerificationError, "padding_mode"):
            megart_backend._densify_grouped_convs(model, torch)

    def test_perception_dual_bundle_and_sm89_plan(self) -> None:
        """Budget distinct trained biases and the calibrated O2M metadata."""
        quality = QualityCalibration((-0.06458, 2.05588, 0.6, 0.0, -0.24521, 0.86249))
        cfg = DetectorConfig.apex_perception(decode=DecodeConfig(quality_calibration=quality))
        model = RepBlazeDetector(cfg).eval()
        # Identical zero biases are deduplicated by ONNX on an untrained model.
        with torch.no_grad():
            for param in model.parameters():
                if param.ndim == 1:
                    param.add_(0.01 * torch.randn_like(param))
        hub.export_huggingface_bundle(model, self.root)
        for branch, root in (("o2o", self.root), ("o2m", self.root / "o2m")):
            deploy = model.export_deploy_model(branch)
            count = sum(p.numel() for p in deploy.parameters())
            self.assertEqual(count, 624_290)
            self.assertLess(count, 630_000)
            meta = json.loads((root / "config.json").read_text())
            self.assertEqual((meta["deploy_params"], meta["perception_channels"]), (count, 12))
            for head in (deploy.head3, deploy.head4, deploy.head5):
                self.assertEqual((head.reg_pred.out_channels, head.reg_rle.out_channels), (15, 4))
                self.assertIsNone(head.reg_high)
            weights = root / "model.safetensors"
            self.assertLess(weights.stat().st_size, 1_260_000)
            restored = RepBlazeDetector(cfg).eval().export_deploy_model(branch)
            serialization.load_safetensors_weights(restored, weights)
            torch.testing.assert_close(restored.state_dict(), deploy.half().float().state_dict(), atol=0, rtol=0)
            for filename, limit in (("detector-fp16.onnx", 1_260_000), ("detector.onnx", 2_520_000)):
                payload = (root / "onnx" / filename).read_bytes()
                self.assertLess(len(payload), limit)
                proto = onnx.load_from_string(payload)
                if filename == "detector-fp16.onnx":
                    kernels = [n.input[1] for n in proto.graph.node if n.op_type == "Conv"]
                    for dims, copies, uses in (((14, 96, 1, 1), 3, 1), ((10, 14, 3, 3), 1, 3),
                                                ((14, 10, 5, 5), 1, 3), ((64, 1, 2, 2), 1, 2)):
                        tensors = [w for w in proto.graph.initializer if tuple(w.dims) == dims]
                        self.assertEqual(len(tensors), copies, dims)
                        for tensor in tensors:
                            self.assertEqual(tensor.data_type, onnx.TensorProto.FLOAT16)
                            self.assertEqual(kernels.count(tensor.name), uses, dims)
                self.assertFalse({"Slice", "Split"} & {node.op_type for node in proto.graph.node})
                props = {p.key: p.value for p in proto.metadata_props}
                self.assertEqual(props["perception_channels"], "12")
            with closing(Session.from_onnx((root / "onnx/detector-fp16.onnx").read_bytes())) as session:
                self.assertEqual(session.executable.config.perception_channels, 12)
                self.assertEqual(session.executable.config.decode.quality_calibration,
                                 quality if branch == "o2m" else None)
                if branch == "o2m":
                    with mock.patch.object(serialization, "_compact_onnx_names"):
                        original = serialization.export_onnx_bytes(model, cfg, head_source=branch)
                    sample = np.random.default_rng(6).random((1, 3, 640, 640), dtype=np.float32)
                    with closing(Session.from_onnx(original)) as before:
                        np.testing.assert_array_equal(before.run_raw(sample), session.run_raw(sample))
            if branch == "o2m":
                pipeline = importlib.import_module("megart.compiler.pipeline")
                compile_graph = pipeline.compile_imported_graph
                imported_graphs = []

                def capture_graph(frontend, *, config):
                    imported_graphs.append(frontend)
                    return compile_graph(frontend, config=config)

                with mock.patch.object(pipeline, "compile_imported_graph", side_effect=capture_graph):
                    plan = compile_detector(
                        model, target=CompileTarget.MEGART_CUDA_SM89, head_source=branch
                    )
                self.assertEqual(len(imported_graphs), 1)
                frontend = imported_graphs[0]
                conv_ops = [op for op in frontend.graph_module.walk() if op.name == "graph.conv2d"]
                self.assertTrue(conv_ops)
                for op in conv_ops:
                    groups = 1 if op.groups is None else op.groups.value.data
                    self.assertEqual(groups, 1)
                selector_shapes = [
                    tuple(frontend.weight_store[op.weight_key.data].shape)
                    for op in conv_ops
                    if op.in_channels.value.data == 16 and op.out_channels.value.data == 64
                ]
                self.assertIn((64, 16, 2, 2), selector_shapes)
                self.assertNotIn((64, 1, 2, 2), selector_shapes)
                self.assertLess(len(plan.onnx_payload), 1_260_000)
                compact_onnx = onnx.load_from_string(plan.onnx_payload)
                compact_selector_names = {
                    weight.name for weight in compact_onnx.graph.initializer
                    if tuple(weight.dims) == (64, 1, 2, 2)
                }
                self.assertTrue(compact_selector_names)
                selector_groups = {
                    node.input[1]: next(
                        (attribute.i for attribute in node.attribute if attribute.name == "group"), 1
                    )
                    for node in compact_onnx.graph.node
                    if node.op_type == "Conv" and len(node.input) > 1
                }
                self.assertTrue(all(selector_groups[name] == 16 for name in compact_selector_names))
            else:
                plan = compile_detector(
                    model, target=CompileTarget.MEGART_CUDA_SM89, head_source=branch
                )
            self.assertEqual(plan.metadata["num_stages"], 1)
            self.assertEqual(plan.metadata["spill_hbm_bytes"], 0)
            self.assertEqual(plan.metadata["num_tasks"], 7_744)
            self.assertEqual(model.config.target, CompileTarget.ONNX_CPU)

    def test_calibrated_seed_is_branch_specific(self) -> None:
        """Guard against stale metadata when changing the active training EMA."""
        quality = QualityCalibration((-0.06458, 2.05588, 0.6, 0.0, -0.24521, 0.86249))
        cfg = DetectorConfig.apex(decode=DecodeConfig(quality_calibration=quality))
        model = RepBlazeDetector(cfg).eval()
        stale = DetectorConfig.apex(decode=DecodeConfig(quality_calibration=QualityCalibration()))
        with self.assertRaisesRegex(VerificationError, "calibration"):
            hub.export_huggingface_bundle(model, self.root, config=stale)
        for source in ("o2o", "o2m"):
            path = serialization.save_safetensors_weights(
                model, self.root / f"{source}.safetensors", head_source=source
            )
            target = RepBlazeDetector(stale).eval().export_deploy_model(source)
            serialization.load_safetensors_weights(target, path)
            self.assertEqual(target.config.decode.quality_calibration, quality if source == "o2m" else None)

    def test_real_o2m_plan(self) -> None:
        """Exercise the production O2M SM89 lowering and placement on the host."""
        cfg = DetectorConfig.apex(target=CompileTarget.MEGART_CUDA_SM89)
        compiled = compile_detector(RepBlazeDetector(cfg).eval(), head_source="o2m")
        self.assertFalse(compiled.o2o_capable)
        self.assertEqual(compiled.metadata["num_stages"], 1)
        self.assertEqual(compiled.metadata["spill_hbm_bytes"], 0)
        self.assertGreater(compiled.metadata["num_tasks"], 0)
