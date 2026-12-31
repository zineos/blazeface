"""Regression tests for duplicate channels, folded equality and AdamW updates."""

from __future__ import annotations

import copy
import unittest

import torch
from blazeface.config import DetectorConfig
from workloads.detection import RepBlazeDetector
from workloads.training import protection, trainer


def _model(width: int) -> RepBlazeDetector:
    options = dict(input_height=96, input_width=96)
    if width == 24:
        config = DetectorConfig.apex_seed(**options)
    elif width == 32:
        config = DetectorConfig.apex(**options, neck_channels=40)
    else:
        config = DetectorConfig.apex(**options)
    return RepBlazeDetector(config, teacher_channels=56).eval()


class CloneSymmetryTest(unittest.TestCase):
    """Check the complete production tower and both deploy branches on CPU."""

    def setUp(self) -> None:
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(224)

    @torch.no_grad()
    def test_exact_partition_all_consumers_and_private_rng(self) -> None:
        for width in (24, 32):
            seed, model = _model(width), _model(48)
            protection.expand_seed_(model, seed.state_dict())
            other = copy.deepcopy(model)
            before = copy.deepcopy(model.state_dict())
            rng = torch.get_rng_state()
            for net in (model, other):
                protection.break_clone_symmetry_(net, source_width=width)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            torch.testing.assert_close(model.state_dict(), other.state_dict(), atol=0, rtol=0)
            changed = set()
            for key, weight in model.state_dict().items():
                if torch.equal(weight, before[key]):
                    continue
                changed.add(key)
                c = before[key][:, :8] + before[key][:, -8:]
                first, last = weight[:, :8], weight[:, -8:]
                self.assertTrue(torch.equal(first + last, c), key)
                if weight.shape[0] == 1:
                    torch.testing.assert_close(first, c * 1.25, atol=0, rtol=0)
                    torch.testing.assert_close(last, -0.25 * c, atol=1e-7, rtol=1e-6)
                    continue
                y = c.transpose(0, 1).flatten(1).double()
                delta = first.transpose(0, 1).flatten(1).double() - y * .5
                rms = y.square().mean(1).sqrt()
                self.assertLess(float((delta.mean(1).abs() / rms).max()), 1e-6, key)
                torch.testing.assert_close(delta.square().mean(1).sqrt(), rms * .5, atol=1e-8, rtol=1e-6)
            self.assertEqual(len(changed), 68 if width == 24 else 41)
            for i in range(3):
                self.assertIn(f"kd_adapters.{i}.weight", changed)
            if width == 32:
                self.assertFalse(any(k.startswith("stem.") or ".cls_pred." in k for k in changed))
                self.assertEqual(set(k for k in changed if k.startswith("head")),
                                 {f"head{i}{suffix}.{branch}_stem.0.conv{size}.weight"
                                  for i in (3, 4, 5) for suffix in ("", "_o2m")
                                  for branch in ("reg", "cls") for size in (1, 3)})

    @torch.no_grad()
    def test_fold_requires_both_operands_and_tracks_learned_bias(self) -> None:
        old, model = _model(32), _model(48)
        protection.expand_seed_(model, old.state_dict())
        protection.break_clone_symmetry_(model, source_width=32)
        for head in ("o2m", "o2o"):
            folded = model.export_deploy_model(head)
            for tower in (folded.head3, folded.head4, folded.head5):
                for stem in (tower.cls_stem, tower.reg_stem):
                    self.assertEqual(stem[0][0].weight[:, 40:].count_nonzero(), 0)
            for name in ("project4", "project5"):
                self.assertEqual(getattr(folded, name).weight[:, 40:].count_nonzero(), 0)
            self.assertEqual(folded.refine4[0].weight[:, 40:].count_nonzero(), 0)
        for bias in (model.neck.project5.bias, model.neck.lateral4.bn.bias):
            original = bias.clone()
            bias[40] += 0.1
            folded = model.export_deploy_model("o2m")
            self.assertGreater(folded.refine4[0].weight[:, 40:].abs().sum(), 0)
            self.assertGreater(folded.refine3[0].weight[:, 40:].abs().sum(), 0)
            bias.copy_(original)

    def test_unfolded_projection_preserves_both_input_gradients(self) -> None:
        """Sum/difference evaluation must also work when the inputs diverge."""
        model = _model(48)
        for layer in (model.neck.project4, model.neck.down3.conv3):
            for equal in (True, False):
                x = torch.randn(2, 48, 9, 11)
                if equal:
                    x[:, -8:] = x[:, :8]
                x.requires_grad_()
                expected = torch.nn.functional.conv2d(
                    x, layer.weight, layer.bias, layer.stride, layer.padding
                )
                actual = layer(x)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=3e-6)
                probe = torch.randn_like(expected)
                args = (x, layer.weight)
                a = torch.autograd.grad(actual, args, probe)
                b = torch.autograd.grad(expected, args, probe)
                torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-5)

    def test_one_adamw_step_separates_twin_producers(self) -> None:
        old, model = _model(24), _model(48)
        protection.expand_seed_(model, old.state_dict())
        control = copy.deepcopy(model)
        protection.break_clone_symmetry_(model, source_width=24)
        images = torch.rand(3, 3, 96, 96)
        with torch.no_grad():
            previous, expanded = old.forward_train_full(images), model.forward_train_full(images)
            for branch in ("o2m", "o2o"):
                for a, b in zip(getattr(previous, "heads_" + branch),
                                getattr(expanded, "heads_" + branch), strict=True):
                    torch.testing.assert_close(a, b, rtol=0, atol=1e-5)
                torch.testing.assert_close(model.export_deploy_model(branch)(images),
                                           old.export_deploy_model(branch)(images), rtol=0, atol=1e-5)
        # A shared, fixed upstream derivative excites every output scale.
        probes = [torch.randn_like(x[:, :5]) for x in expanded.heads_o2m + expanded.heads_o2o]
        for net in (model, control):
            config = trainer.TrainConfig("", "", "", stage="a2", tier="apex")
            optimizer = trainer._build_optimizer(net, config, torch.device("cpu"))
            self.assertIsInstance(optimizer, torch.optim.AdamW)
            net.train()
            protection.set_polish_batch_norm_(net, 0)
            producers = [b.conv3 for b in net.stem]
            producers += [net.neck.lateral3.conv, net.neck.lateral4.conv, net.neck.lateral5.conv,
                          net.neck.refine3.conv3, net.neck.refine_out4.conv3, net.neck.refine_out5.conv3]
            heads = [getattr(net, f"head{level}{suffix}") for level in (3, 4, 5)
                     for suffix in ("", "_o2m")]
            producers += [h.cls_stem[1].conv3 for h in heads]
            original = [b.weight.detach().clone() for b in producers]
            out = net.forward_train_full(images)
            loss = sum((pred[:, :5] * probe).mean() for pred, probe in
                       zip(out.heads_o2m + out.heads_o2o, probes, strict=True))
            loss.backward()
            optimizer.step()
            for i, (layer, value) in enumerate(zip(producers, original, strict=True)):
                update = layer.weight.detach() - value
                lhs, rhs = update[:8].flatten(1), update[-8:].flatten(1)
                self.assertTrue((lhs.norm(dim=1) > 0).all() and (rhs.norm(dim=1) > 0).all())
                cosine = torch.cosine_similarity(lhs, rhs)
                if net is control:
                    self.assertGreater(float(cosine.min()), 0.95, i)
                else:
                    self.assertLess(float(cosine.max()), 0.0 if i >= 9 else 0.5, i)
