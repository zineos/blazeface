"""Deterministic Net2Wider handoff tests for both Apex prediction branches."""

from __future__ import annotations

import unittest

import torch
from blazeface.config import DetectorConfig
from workloads.detection import RepBlazeDetector
from workloads.training.protection import widen_classifier_state

__all__ = ("ClassifierWideningTest",)


def _detector(width: int) -> RepBlazeDetector:
    cfg = DetectorConfig(c3_channels=40, c4_channels=64, c5_channels=80, neck_channels=40,
                         head_cls_channels=width, head_reg_channels=32)
    return RepBlazeDetector(cfg, teacher_channels=56).eval()


class ClassifierWideningTest(unittest.TestCase):
    """Verify the classifier expansion against the original unfolded and folded models."""

    def setUp(self) -> None:
        torch_rng = torch.random.fork_rng(devices=[])
        self.enterContext(torch_rng)
        torch.manual_seed(224)
        self.legacy = _detector(16)
        self.wide = _detector(24)
        with torch.no_grad():
            for name, module in self.legacy.named_modules():
                if ".cls_stem." in name and isinstance(module, torch.nn.BatchNorm2d):
                    module.running_mean.uniform_(-0.1, 0.1)
                    module.running_var.uniform_(0.75, 1.25)
                    module.weight.uniform_(0.75, 1.25)
                    module.bias.uniform_(0.01, 0.1)
                    module.num_batches_tracked.fill_(45024)
        self.state = self.legacy.state_dict()

    def test_both_branches_match_without_mutating_handoff(self) -> None:
        before = {k: v.clone() for k, v in self.state.items()}
        uniforms = {k: v.clone() for k, v in self.wide.state_dict().items()}
        widened = widen_classifier_state(self.state, self.wide)
        repeated = widen_classifier_state(self.state, self.wide)
        for name, value in self.wide.state_dict().items():
            self.assertTrue(torch.equal(value, uniforms[name]), name)
            self.assertTrue(torch.equal(before[name], self.state[name]), name)
            self.assertTrue(torch.equal(widened[name], repeated[name]), name)
            if ".cls_stem." in name and value.ndim:
                self.assertTrue(torch.equal(widened[name][:16], before[name]), name)
                self.assertTrue(torch.equal(widened[name][16:], before[name][:8]), name)
            elif name.endswith(".cls_pred.weight"):
                self.assertTrue(torch.equal(widened[name][:, :8], before[name][:, :8] * 0.625))
                self.assertTrue(torch.equal(widened[name][:, 8:16], before[name][:, 8:]))
                self.assertTrue(torch.equal(widened[name][:, 16:], before[name][:, :8] * 0.375))
            else:
                self.assertTrue(torch.equal(widened[name], before[name]), name)
        self.wide.load_state_dict(widened, strict=True)
        self.assertIs(widen_classifier_state(widened, self.wide), widened)
        with torch.no_grad():
            x = torch.rand(2, 3, 128, 160)
            old, new = (m.forward_train_full(x) for m in (self.legacy, self.wide))
            for branch in ("o2m", "o2o"):
                for source, target in zip(getattr(old, "heads_" + branch),
                                          getattr(new, "heads_" + branch), strict=True):
                    torch.testing.assert_close(target, source, rtol=0, atol=1e-5)
                reference, actual = (m.export_deploy_model(branch)(x)
                                     for m in (self.legacy, self.wide))
                torch.testing.assert_close(actual, reference, rtol=0, atol=1e-5)

    def test_asymmetric_backward_on_all_six_stems(self) -> None:
        self.wide.load_state_dict(widen_classifier_state(self.state, self.wide), strict=True)
        for level in (3, 4, 5):
            for suffix in ("", "_o2m"):
                head = getattr(self.wide, f"head{level}{suffix}")
                features = torch.randn(2, 40, 12, 12)
                logits = head(features)[:, 0]
                (logits * torch.randn_like(logits)).sum().backward()
                for param in (head.cls_stem.conv3.weight, head.cls_stem.conv1.weight):
                    grad = param.grad.flatten(1)
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertTrue((grad.norm(dim=1) > 0).all())
                    torch.testing.assert_close(grad[16:], 0.6 * grad[:8], rtol=1e-4, atol=1e-6)
                self.assertTrue((head.cls_pred.weight.grad.flatten() != 0).all())

    def test_reject_mixed_width_missing_or_corrupt_state(self) -> None:
        for name in ("head3.cls_stem.conv3.weight", "head4_o2m.cls_pred.weight",
                     "head5.cls_stem.bn3.running_var", "head5.cls_stem.bn1.num_batches_tracked",
                     "head4.reg_pred.bias", "stage4.0.conv3.weight"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                widen_classifier_state({**self.state, name: torch.zeros(1)}, self.wide)
        key = "head5_o2m.cls_stem.conv1.weight"
        with self.assertRaises(ValueError):
            widen_classifier_state({**self.state, key: self.wide.state_dict()[key]}, self.wide)
        with self.assertRaises(ValueError):
            widen_classifier_state({**self.state, "spurious": torch.tensor(0)}, self.wide)
        with self.assertRaises(ValueError):
            widen_classifier_state({k: t for k, t in self.state.items() if k != key}, self.wide)
