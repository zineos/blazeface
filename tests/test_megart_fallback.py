"""SM89 plan parity and failure boundaries for the optional Torch-MLIR frontend."""

from __future__ import annotations

import importlib
import importlib.util
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from blazeface import CompileTarget, DetectorConfig
from blazeface.compile import megart_backend
from blazeface.errors import VerificationError
from workloads.detection import RepBlazeDetector


class MegaRtFallbackTest(unittest.TestCase):
    """Exercise the real CPU planner without loading a GPU executable."""

    @classmethod
    def setUpClass(cls):
        megart_backend._locate_megart()
        cls.importer = importlib.import_module("megart.frontend.torch_mlir.importer")
        cls.pipeline = importlib.import_module("megart.compiler.pipeline")

    def _compile_without_wheel(self, deploy, cfg):
        """Capture the real plan before the public executable hides its native arrays."""
        compile_graph = self.pipeline.compile_imported_graph
        plans = []

        def record_plan(frontend, *, config):
            executable = compile_graph(frontend, config=config)
            plans.append((executable.abi_plan, config))
            return executable

        with (
            mock.patch.object(
                self.importer, "import_cnn_via_torch_mlir",
                side_effect=RuntimeError("torch-mlir is unavailable; use offline fixtures"),
            ) as live,
            mock.patch.object(self.pipeline, "compile_imported_graph", record_plan),
        ):
            result = megart_backend.compile_with_megart(deploy, cfg)
        live.assert_called_once_with(deploy, mock.ANY)
        self.assertEqual(len(plans), 1)
        plan, config = plans[0]
        self.assertEqual(plan.num_stages, 1)
        self.assertEqual(plan.spill_hbm_bytes, 0)
        self.assertGreater(plan.num_tasks, 0)
        self.assertEqual(result.metadata["num_tasks"], plan.num_tasks)
        return result, plan, config

    def _run_on_cpu(self, executable, x, output):
        """Keep real tensor storage and copies, substituting only the CUDA device and session."""
        empty = torch.empty

        def allocate(shape, *, device, dtype):
            self.assertEqual(device, "cuda")
            return empty(shape, dtype=dtype, device="cpu")

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)),
            mock.patch.object(torch, "empty", side_effect=allocate),
            mock.patch.object(self.pipeline, "prepare_cuda_executable") as prepare,
        ):
            session = prepare.return_value.create_session.return_value
            session.memory_ledger.return_value.native_workspace_bytes = 0
            session.run.return_value = output
            runner, _, close = executable.runner_factory()
        self.addCleanup(close)
        result = runner(x)
        session.run.assert_called_once()
        return session.run.call_args.args[0], result

    def test_cuda_runner_matches_compiled_input_binding(self):
        cfg = DetectorConfig.nano(target=CompileTarget.MEGART_CUDA_SM89)
        deploy = RepBlazeDetector(cfg).eval().export_deploy_model()
        executable, plan, _ = self._compile_without_wheel(deploy, cfg)
        binding = plan.external_bindings[0]
        self.assertEqual((binding.name, binding.role, binding.dtype_code), ("x", "input", 0))
        self.assertEqual((plan.dtype_semantics_version, plan.activation_dtype), (1, "float16"))
        self.assertEqual(binding.shape, (1, 3, 640, 640))
        x = np.linspace(-1, 1, np.prod(binding.shape), dtype=np.float32).reshape(binding.shape)
        output = torch.arange(40, dtype=torch.float16).expand(1, 192, 40, 40)
        sample, result = self._run_on_cpu(executable, x, output)
        self.assertEqual(sample.dtype, torch.float16)
        self.assertEqual(sample.shape, binding.shape)
        self.assertTrue(sample.is_contiguous())
        self.assertGreaterEqual(sample.nbytes, binding.byte_size)
        self.assertTrue(torch.equal(sample, torch.from_numpy(x).half()))
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(result.shape, (1, 192, 40, 40))
        self.assertTrue(result.flags.c_contiguous)
        np.testing.assert_array_equal(result, output.numpy())

    def test_cuda_runner_padded_binding_dtypes(self):
        cfg = DetectorConfig.nano(
            target=CompileTarget.MEGART_CUDA_SM89, input_height=64, input_width=64
        )
        x = np.full((1, 3, 64, 64), 0.375, dtype=np.float32)
        for version, code, activation, dtype in (
            (1, 0, "bfloat16", torch.bfloat16),
            (1, 1, "float16", torch.float32),
            (2, 0, "bfloat16", torch.float16),
            (2, 1, "bfloat16", torch.float32),
            (2, 2, "float16", torch.bfloat16),
        ):
            binding = SimpleNamespace(
                role="input", shape=x.shape, dtype_code=code, byte_size=x.size * dtype.itemsize + 1
            )
            plan = SimpleNamespace(
                num_stages=1, spill_hbm_bytes=0, activation_dtype=activation,
                dtype_semantics_version=version,
                external_bindings=(SimpleNamespace(role="output"), binding),
            )
            with (
                self.subTest(version=version, code=code),
                mock.patch.object(megart_backend, "_import_cnn"),
                mock.patch.object(megart_backend, "export_onnx_bytes", return_value=b""),
                mock.patch.object(
                    self.pipeline, "compile_imported_graph",
                    return_value=SimpleNamespace(abi_plan=plan),
                ),
            ):
                executable = megart_backend.compile_with_megart(torch.nn.Identity(), cfg)
                sample, result = self._run_on_cpu(executable, x, torch.ones(1, dtype=dtype))
                self.assertEqual(sample.dtype, dtype)
                self.assertEqual(sample.shape, (x.size + 1,))
                self.assertTrue(sample.is_contiguous())
                expected = torch.from_numpy(x).to(dtype).flatten()
                self.assertTrue(torch.equal(sample[:x.size], expected))
                self.assertEqual(sample[-1], 0)
                self.assertEqual(result.dtype, np.float32)

    def test_missing_wheel_matches_live_plan(self):
        for tier in (DetectorConfig.nano, DetectorConfig.apex):
            with self.subTest(tier=tier.__name__):
                cfg = tier(target=CompileTarget.MEGART_CUDA_SM89)
                deploy = RepBlazeDetector(cfg).eval().export_deploy_model()
                _, actual, config = self._compile_without_wheel(deploy, cfg)

                # Call the live importer directly so a second fallback cannot pass as the oracle.
                if importlib.util.find_spec("torch_mlir") is None:
                    self.skipTest("Live plan comparison requires the optional torch-mlir wheel")
                sample = torch.zeros(1, 3, cfg.input_height, cfg.input_width)
                with mock.patch.object(self.importer, "_mlir_cache_path", return_value=None):
                    reference = self.importer.import_cnn_via_torch_mlir(deploy, sample)
                expected = self.pipeline.compile_imported_graph(reference, config=config).abi_plan
                self.assertEqual(expected.num_stages, 1)
                self.assertEqual(expected.spill_hbm_bytes, 0)
                self.assertEqual(actual.num_tasks, expected.num_tasks)
                self.assertEqual(actual.l2_arena_bytes, expected.l2_arena_bytes)
                for field in ("task_descs", "buffer_views", "weight_arena"):
                    left, right = getattr(actual, field), getattr(expected, field)
                    self.assertEqual(left.shape, right.shape, field)
                    self.assertEqual(left.dtype, right.dtype, field)
                    np.testing.assert_array_equal(
                        left.view(np.uint8), right.view(np.uint8), err_msg=field
                    )

    def test_rejects_unsupported_fx_graphs(self):
        with mock.patch.object(
            self.importer, "import_cnn_via_torch_mlir",
            side_effect=ModuleNotFoundError(name="torch_mlir"),
        ):
            for module, sample, reason in (
                (torch.nn.Sigmoid(), torch.ones(1, 3, 4, 4), "aten.sigmoid"),
                (torch.nn.ReLU(), torch.ones(1, 3, 4, 4, dtype=torch.int32), "dtype"),
                (torch.nn.ReLU(), torch.ones(1, 3, 4), "static CNN shape"),
            ):
                with self.subTest(reason=reason), self.assertRaisesRegex(VerificationError, reason):
                    megart_backend._import_cnn(module.eval(), sample)

    def test_unrelated_importer_errors_propagate(self):
        for error in (RuntimeError("lowering failed"), ModuleNotFoundError(name="other")):
            with (
                self.subTest(error=error),
                mock.patch.object(self.importer, "import_cnn_via_torch_mlir", side_effect=error),
            ):
                with self.assertRaises(type(error)) as caught:
                    megart_backend._import_cnn(torch.nn.ReLU().eval(), torch.ones(1, 3, 4, 4))
                self.assertIs(caught.exception, error)
