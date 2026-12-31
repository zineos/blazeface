"""Student compilation gates and checkpoint-safe eager fallback."""

from __future__ import annotations

import copy
import unittest
from unittest import mock

import torch

from workloads.detection import RepBlazeDetector
from workloads.training.trainer import ModelEma, TrainConfig, _student_forward

__all__: tuple[str, ...] = ("StudentCompileTest",)


class StudentCompileTest(unittest.TestCase):
    """Exercise CUDA policy with mocked compilation and real CPU model state."""

    def test_only_long_uncapped_cuda_epochs_compile(self) -> None:
        """Keep CPU, MPS, short epochs and micro-loops eager."""
        model = RepBlazeDetector()
        with mock.patch.object(torch, "compile") as compile_call:
            for device, cap, steps in (("cpu", 0, 100), ("mps", 0, 100),
                                       ("cuda", 1, 100), ("cuda", 0, 49)):
                cfg = TrainConfig("", "", "", max_steps=cap)
                forward = _student_forward(model, cfg, torch.device(device), steps)
                self.assertEqual(forward, model.forward_train_full)
            compile_call.assert_not_called()

    def test_bound_forward_leaves_module_and_ema_intact(self) -> None:
        """Compile once at 50 steps and keep parameter names and export unchanged."""
        model = RepBlazeDetector()
        ema = ModelEma(model)
        keys = tuple(model.state_dict())
        compiled = mock.Mock(wraps=model.forward_train_full)
        with mock.patch.object(torch, "compile", return_value=compiled) as compile_call:
            forward = _student_forward(model, TrainConfig("", "", ""), torch.device("cuda"), 50)
            compile_call.assert_called_once_with(model.forward_train_full, dynamic=False)
            for _ in range(2):
                out = forward(torch.rand(2, 3, 64, 64))
                self.assertTrue(out.heads_o2o[0].requires_grad)
                ema.update(model)
            self.assertEqual(compiled.call_count, 2)
        self.assertNotIn("forward_train_full", vars(model))
        self.assertEqual(tuple(model.state_dict()), keys)
        self.assertEqual(tuple(ema.ema.state_dict()), keys)
        self.assertEqual(tuple(model.eval().export_deploy_model().state_dict()),
                         tuple(ema.ema.export_deploy_model().state_dict()))

    def test_compile_setup_failure_returns_eager(self) -> None:
        """A missing backend requires no compiled invocation."""
        model = RepBlazeDetector()
        with mock.patch.object(torch, "compile", side_effect=RuntimeError("backend unavailable")), \
                self.assertLogs("blazeface.trainer", level="WARNING"):
            forward = _student_forward(model, TrainConfig("", "", ""), torch.device("cuda"), 60)
        self.assertEqual(forward, model.forward_train_full)

    def test_lazy_failure_rolls_back_batch_norm_and_disables_retry(self) -> None:
        """A graph failing after BatchNorm still advances statistics exactly once per step."""
        model = RepBlazeDetector()
        reference = copy.deepcopy(model)

        def fail_after_forward(images: torch.Tensor) -> None:
            model.forward_train_full(images)
            raise RuntimeError("lazy compilation failed")

        compiled = mock.Mock(side_effect=fail_after_forward)
        with mock.patch.object(torch, "compile", return_value=compiled), \
                self.assertLogs("blazeface.trainer", level="WARNING"):
            forward = _student_forward(model, TrainConfig("", "", ""), torch.device("cuda"), 50)
            for _ in range(2):
                images = torch.rand(2, 3, 64, 64)
                actual = forward(images)
                expected = reference.forward_train_full(images)
                torch.testing.assert_close(actual.heads_o2o, expected.heads_o2o, rtol=0, atol=0)
        compiled.assert_called_once()
        torch.testing.assert_close(dict(model.named_buffers()), dict(reference.named_buffers()),
                                   rtol=0, atol=0)
