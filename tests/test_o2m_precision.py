"""Selective negative QFL and cross-image ranking, including gradient oracles."""

from __future__ import annotations

import unittest
from unittest import mock

import torch
import torch.nn.functional as F
from workloads.training import losses, ranking
from workloads.training.distillation import ScaleBalancedDistillationLoss
from workloads.training.losses import DetectionAssignments, HeadAssignments, TinyAwareDetectionLoss


def _maps(batch, channels, value=0.0):
    return tuple(torch.full((batch, channels, side, side), value) for side in (8, 4, 2))


def _pack(pyramid):
    return torch.cat([h[:, 0].flatten(1) for h in pyramid], dim=1)


def _put_box(head, image, row, col, box):
    x, y = 8 * col + 4, 8 * row + 4
    left, top, right, bottom = box
    head[image, 1:5, row, col] = torch.tensor([x - left, y - top, right - x, bottom - y]) / 8


def _scene():
    heads = _maps(6, 32)
    labels, ignored = [], []
    for image, size in enumerate((20, 19, 24, 24, 24, 24)):
        left, right = 32 - size / 2, 32 + size / 2
        box = [left, left, right, right]
        target = torch.zeros((2 if image == 3 else 1, 38))
        target[0, :4] = torch.tensor(box)
        representative = [left, left, left + 0.4 * size, right] if image == 2 else box
        _put_box(heads[0], image, 3, 3, representative)
        for col, frac in enumerate((1.0, 0.50, 0.49)):
            _put_box(heads[0], image, 0, col, [left, left, left + frac * size, right])
        if image == 3:
            target[1, :4] = torch.tensor([4., 4., 10., 10.])
            _put_box(heads[0], image, 1, 1, target[1, :4])
        ignored.append(torch.tensor([[0., 0., 8., 8.]]) if image == 4 else torch.empty(0, 4))
        labels.append(target[:0] if image == 5 else target)
    return heads, labels, ignored


def _polish_scene():
    heads = _maps(2, 32)
    # Place unused predictions off-image so only the boxes below enter TAL.
    for head in heads:
        head[:, 1:5] = torch.tensor([8., 8., -7., -7.])[:, None, None]
    labels = [torch.zeros(1, 38), torch.zeros(2, 38)]
    labels[0][0, :4] = torch.tensor([12., 12., 32., 32.])
    labels[1][:, :4] = torch.tensor([[10., 10., 22., 22.], [32., 32., 57., 52.]])
    labels[1][:, 14:19] = 1  # Exercise the landmark gradients too.
    _put_box(heads[0], 0, 2, 2, labels[0][0, :4])
    # A 12px face has two equally good low-IoU matches and two worse ones.
    for cell, width in ((9, 4), (10, 4), (17, 3), (18, 2)):
        _put_box(heads[0], 1, *divmod(cell, 8), [10., 10., 10. + width, 22.])
    # Exact 0.50, 0.45, 0.42 and 0.10 boundaries on a 25px-wide face.
    for cell, width in ((36, 20), (37, 12.5), (38, 11.25), (44, 11), (45, 10.5),
                        (46, 7.5), (52, 2.5), (53, 2)):
        _put_box(heads[0], 1, *divmod(cell, 8), [32., 32., 32. + width, 52.])
    return heads, labels


def _supervise(heads, labels, polish=True, **kwargs):
    captured = []

    def capture(state):
        captured.append(state)
        return heads[0].new_zeros(())

    criterion = TinyAwareDetectionLoss(attenuate_o2m_negatives=polish)
    report = criterion(heads, None, labels, kd_loss=capture, epoch=224, **kwargs)
    return report, captured[0]


def _qfl_gradient(heads, target, positive):
    logits = _pack(heads).detach().requires_grad_()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    qfl = ((logits.sigmoid() - target).square() * bce).sum() / positive.sum()
    return torch.autograd.grad(qfl, logits)[0]


class SelectiveNegativeTest(unittest.TestCase):
    """Exercise the real matcher with known redundant, ambiguous and ignored cells."""

    def test_only_represented_medium_negatives_change_and_captured_energy_is_exact(self):
        raw, labels, ignored = _scene()

        def measure(enabled, with_kd):
            primary = tuple(h.clone().requires_grad_() for h in raw)
            auxiliary = tuple(h.clone().requires_grad_() for h in raw)
            captured = []

            def capture(state):
                captured.append(state)
                return raw[0].new_zeros(())

            criterion = TinyAwareDetectionLoss(attenuate_o2m_negatives=enabled)
            self.assertEqual(criterion.tal_topk, 10)
            report = criterion(primary, None, labels, heads_o2m=auxiliary,
                               kd_loss=capture if with_kd else None, ignore_boxes=ignored, epoch=224)
            gradients = torch.autograd.grad(report.total, primary + auxiliary)
            one, many = _pack(gradients[:3]), _pack(gradients[3:])
            if with_kd:
                state, = captured
                for branch, observed in ((state.o2m, many), (state.o2o, one)):
                    torch.testing.assert_close(branch.qfl_energy, (2 * observed).square().sum(1))
                self.assertTrue(state.tiny_halo[3, 0])
                self.assertFalse(state.valid[4, 0])
                self.assertTrue(state.o2m.positive[0, 27])
                self.assertFalse(state.o2m.positive[:, :3].any())
                if enabled:
                    selected = state.select(torch.tensor([5, 0]))
                    for full, subset in zip(state.o2m.overlap, selected.o2m.overlap, strict=True):
                        torch.testing.assert_close(subset, full[[5, 0]])
            return one, many, captured[0].o2m if with_kd else None

        base_one, base_many, match = measure(False, True)
        expected = base_many.clone()
        expected[0, :2] *= 0.25  # At both boundaries, 20px and IoU 0.50.
        expected[4, 1] *= 0.25  # Only the first cell overlaps the ignore region.
        self.assertTrue((base_many[0, :3] > 0).all())
        self.assertEqual(float(base_many[4, 0]), 0)
        # The small residual boxes at other assigned cells are now sharpened.
        secondary = match.positive & (match.iou < 0.45)
        secondary[2, 27] = False  # Sole low-IoU primary in this scene.
        squared = _qfl_gradient(raw, match.iou.square(), match.positive)
        expected[secondary] = 0.5 * squared[secondary]  # Dual-head average.
        for with_kd in (False, True):
            one, many, _ = measure(True, with_kd)
            torch.testing.assert_close(one, base_one, atol=0, rtol=0)
            torch.testing.assert_close(many, expected, atol=0, rtol=0)

    def test_only_low_iou_secondaries_sharpen_with_exact_qfl_energy(self):
        heads, labels = _polish_scene()
        heads = tuple(h.requires_grad_() for h in heads)
        base, original = _supervise(heads, labels, polish=False)
        report, state = _supervise(heads, labels)
        match = state.o2m
        self.assertIsNone(original.o2m.primary)
        torch.testing.assert_close(match.iou, original.o2m.iou, rtol=0, atol=0)
        expected = torch.zeros_like(match.positive)
        expected[0, 18] = expected[1, 9] = expected[1, 36] = True
        torch.testing.assert_close(match.primary, expected)
        self.assertEqual(match.iou[1, 9], match.iou[1, 10])
        self.assertTrue(match.positive[1, [10, 17, 18, 37, 38, 44, 45, 46, 52, 53]].all())
        torch.testing.assert_close(match.iou[1, [37, 38, 45]], torch.tensor([0.50, 0.45, 0.42]),
                                   rtol=0, atol=0)
        raw = torch.autograd.grad(base.total, heads)
        actual = torch.autograd.grad(report.total, heads)
        for before, after in zip(raw, actual, strict=True):
            torch.testing.assert_close(before[:, 1:], after[:, 1:], rtol=0, atol=0)
        for observed, sharpen in ((raw, False), (actual, True)):
            target = original.o2m.iou.clone()
            if sharpen:
                cells = [10, 17, 18, 44, 45, 46, 52, 53]
                target[1, cells] = target[1, cells].square()
            gradient = _qfl_gradient(heads, target, match.positive)
            torch.testing.assert_close(_pack(observed), gradient, atol=0, rtol=0)
        torch.testing.assert_close(match.qfl_energy, _pack(actual).square().sum(1))

    def test_best_gt_controls_attenuation_even_across_chunk_boundaries(self):
        offsets = torch.tensor([[[0., 0., 24., 24.]]])
        gt = torch.tensor([[0., 0., 22., 22.]]).expand(65, -1).clone()
        represented = torch.ones(65, dtype=torch.bool)
        represented[-1] = False
        for side, allowed in ((24, False), (22, False), (21, True)):
            gt[-1, 2:] = side
            maximum, _, reduced = losses._overlap_summary(
                offsets, torch.zeros(1, 2), torch.ones(1), gt,
                torch.zeros(65, dtype=torch.long), represented,
            )
            self.assertGreater(float(maximum[0, 0]), 0.50)
            self.assertEqual(bool(reduced[0, 0]), allowed)

    def test_one_overlap_sweep_for_o2m_qfl_features_and_prediction_kd(self):
        heads, labels, ignored = _scene()
        heads = tuple(h.requires_grad_() for h in heads)
        features = _maps(len(labels), 2, 1.0)
        adapters = torch.nn.ModuleList(torch.nn.Identity() for _ in features)
        scores = _maps(len(labels), 1, 0.01)
        captured = []

        def distill(state):
            captured.append(state)
            return ScaleBalancedDistillationLoss()(
                features, features, adapters, heads, labels, ignore_boxes=ignored,
                teacher_scores=scores, assignments=state, o2m_logit_ratio=0.65,
            )

        criterion = TinyAwareDetectionLoss(attenuate_o2m_negatives=True)
        with mock.patch.object(losses, "_overlap_summary", wraps=losses._overlap_summary) as sweep, \
                mock.patch.object(ranking, "_student_overlap", side_effect=AssertionError), \
                mock.patch.object(torch.Tensor, "item", side_effect=AssertionError), \
                mock.patch.object(torch.Tensor, "cpu", side_effect=AssertionError):
            report = criterion(heads, None, labels, ignore_boxes=ignored, kd_loss=distill, epoch=224)
            grad = torch.autograd.grad(report.total, heads)
        self.assertEqual(sweep.call_count, 1)
        self.assertTrue(torch.isfinite(_pack(grad)).all())
        self.assertIsNotNone(captured[0].o2m.overlap)


class TargetedDistillationTest(unittest.TestCase):
    """Check the foreground, background and box terms against independent oracles."""

    @staticmethod
    def _weak_scene(primary=-1.5, secondary=-1., teacher=0.8):
        raw, labels = _polish_scene()
        heads = tuple(head[:1].clone() for head in raw)
        _put_box(heads[0], 0, 2, 3, [12., 12., 26., 32.])
        heads[0][0, 0, 2, 2:4] = torch.tensor([primary, secondary])
        heads[0][0, 0, 0, 1] = -1.
        heads = tuple(head.requires_grad_() for head in heads)
        scores, boxes = _maps(1, 1, 0.01), _maps(1, 4)
        scores[0][0, 0, 0, :2] = torch.tensor([0.10, 0.17])
        scores[0][0, 0, 2, 2] = teacher
        gt = labels[0][:, :4]
        boxes[0][0, :, 2, 2] = gt[0]
        report, state = _supervise(heads, labels[:1])
        return heads, scores, boxes, gt, report, state

    def test_weak_primary_and_extended_sniper_share_the_exact_rank_gradient(self):
        heads, scores, boxes, gt, report, state = self._weak_scene()
        qfl = _pack(torch.autograd.grad(report.total, heads))
        self.assertEqual(torch.where(state.o2m.positive)[1].tolist(), [18, 19])
        safe = torch.zeros_like(state.valid)
        safe[0, :2] = True
        # Both negatives rank against both positives. Only p=0.5 clears the
        # teacher-relative sniper floor. The 20 px GT halves only the pair weight.
        logits = _pack(heads).detach().requires_grad_()
        bg, fg = logits[0, :2], logits[0, 18:20]
        teacher = torch.tensor([0.10, 0.17])
        bce = F.binary_cross_entropy_with_logits(bg, teacher, reduction="none")
        dense = ((bg.sigmoid() - teacher).square() * bce).sum() / 2
        pairs = 0.4 * F.softplus(bg[None, :] - fg[:, None] + 1.).mean()
        weak = 0.35 * F.binary_cross_entropy_with_logits(fg[0], torch.tensor(0.8).sqrt())
        expected = dense + bce[0] + pairs + weak
        oracle, = torch.autograd.grad(expected, logits)
        branches = []
        branch = ranking._branch

        def capture(*args, **kwargs):
            terms = branch(*args, **kwargs)
            branches.append(terms)
            return terms

        with mock.patch.object(ranking, "_branch", side_effect=capture), \
                mock.patch.object(torch.Tensor, "item", side_effect=AssertionError), \
                mock.patch.object(torch.Tensor, "cpu", side_effect=AssertionError):
            loss = ranking.native_prediction_loss(
                heads, None, scores, boxes, state, safe, state.valid, gt, torch.tensor([0]),
                o2m_logit_ratio=0.65,
            )
            actual = _pack(torch.autograd.grad(loss * state.kd_weight, heads))
        (unscaled, energy, _), = branches
        torch.testing.assert_close(unscaled, expected)
        torch.testing.assert_close(energy, oracle.square().sum())
        torch.testing.assert_close(actual, oracle * (0.65 * qfl.norm() / oracle.norm()))
        torch.testing.assert_close(actual.norm(), 0.65 * qfl.norm())

    def test_weak_primary_requires_a_weak_gt_and_reliable_teacher(self):
        for kwargs in ({"secondary": 0.}, {"primary": -4.}, {"teacher": 0.499}):
            heads, scores, boxes, gt, _, state = self._weak_scene(**kwargs)
            loss = ranking.native_prediction_loss(
                heads, None, scores, boxes, state, torch.zeros_like(state.valid), state.valid,
                gt, torch.tensor([0]), o2m_logit_ratio=0.65,
            )
            self.assertFalse(_pack(torch.autograd.grad(loss, heads)).any(), kwargs)

    def test_weak_primary_fixed_threshold_and_gradient_through_distillation(self):
        # One isolated GT per image. Only cells 27 and 28 can be assigned.
        # Width, height, teacher confidence, primary score, primary IoU, weight.
        cases = [
            (20, 20, .50, .40, 1., .35),    # Retain the earlier lower bounds.
            (28, 28, .55, .50, 1., 0.),     # A peak exactly at 0.50 is excluded.
            (28, 28, .55, .40, 1., .35),    # Teacher confidence does not increase weight.
            (28, 27.99, .80, .55, 1., 0.),
            (28, 28, .5499, .55, 1., 0.),
            (28, 28, .80, .60, 1., 0.),     # Exclusive score ceiling.
            (28, 28, .55, .55, .50, 0.),    # Already above sqrt(teacher * IoU).
            (28, 28, .80, .40, 1., 0.),     # Secondary is already strong.
            (14, 56, .80, .59, 1., 0.),     # No wider score band for larger faces.
            (28, 28, .80, .029, 1., 0.),
            (28, 28, .80, .40, 1., 0.),     # Ignore region.
            (28, 28, .80, .40, 1., 0.),     # Tiny halo.
            (28, 28, .80, .40, 1., 0.),     # Secondary only.
            (28, 28, .5499, .40, 1., .35),  # Lower-confidence baseline.
            (28, 28, .80, .40, .499, 0.),
        ]
        width, height, teacher, prob, iou, weight = torch.tensor(cases).T
        n = len(cases)
        gt = torch.stack((width * 0, height * 0, width, height), 1)
        heads, scores, boxes = _maps(n, 32), _maps(n, 1), _maps(n, 4)
        heads[0][:, 0, 3, 3] = torch.logit(prob)
        heads[0][7, 0, 3, 4] = torch.logit(torch.tensor(.60))
        scores[0][:, 0, 3, 3] = teacher
        boxes[0][:, :, 3, 3] = gt
        one = tuple(h.clone().requires_grad_() for h in heads)
        many = tuple(h.requires_grad_() for h in heads)
        positive = torch.zeros(n, 84, dtype=torch.bool)
        positive[:, 27] = True
        primary = positive.clone()
        primary[12, 27] = False
        positive[7, 28] = True
        valid = positive.clone()
        valid[10, 27] = False
        halo = torch.zeros_like(valid)
        halo[11, 27] = True
        match = HeadAssignments(positive, torch.zeros_like(valid, dtype=torch.long),
                                positive * iou[:, None], torch.ones(n), primary=primary)
        state = DetectionAssignments(match, match, valid, halo, .2)
        features = _maps(n, 2, 1.)
        adapters = torch.nn.ModuleList(torch.nn.Identity() for _ in features)
        branch = ranking._branch
        terms = []

        def capture(*args, **kwargs):
            terms.append(branch(*args, **kwargs))
            return terms[-1]

        with mock.patch.object(ranking, "_branch", side_effect=capture), \
                mock.patch.object(torch.Tensor, "item", side_effect=AssertionError), \
                mock.patch.object(torch.Tensor, "cpu", side_effect=AssertionError):
            loss = ScaleBalancedDistillationLoss()(
                features, features, adapters, one, list(gt.split(1)), teacher_scores=scores,
                teacher_boxes=boxes, assignments=state, student_heads_aux=many,
                o2m_logit_ratio=.65,
            )
            grads = torch.autograd.grad(loss * state.kd_weight, one + many)
        logits = _pack(many).detach().requires_grad_()
        bce = F.binary_cross_entropy_with_logits(logits[:, 27], (teacher * iou).sqrt(), reduction="none")
        expected = (bce * weight).sum() / weight.count_nonzero()
        oracle, = torch.autograd.grad(expected, logits)
        torch.testing.assert_close(terms[1][0], expected)
        torch.testing.assert_close(terms[1][1], oracle.square().sum())
        self.assertFalse(_pack(grads[:3]).any())
        gain = .65 * match.qfl_energy.sum().sqrt() / (2 * oracle.norm())
        torch.testing.assert_close(_pack(grads[3:]), gain * oracle)

    def test_rescue_is_box_only_detached_and_exclusive_to_o2m_adaptation(self):
        gt = torch.tensor([[16., 16., 40., 40.]])
        heads, scores, boxes = _maps(1, 32), _maps(1, 1), _maps(1, 4)
        _put_box(heads[0], 0, 3, 3, [22., 22., 34., 34.])
        scores[0][0, 0, 3, 3] = 0.8
        boxes[0][0, :, 3, 3] = gt[0]
        for tensor in heads + scores + boxes:
            tensor.requires_grad_()
        positive = torch.zeros(1, 84, dtype=torch.bool)
        positive[0, 27] = True
        empty = torch.zeros_like(positive)
        for iou, ratio, scale in ((0.249, 0.65, 0.), (0.25, 0.65, 0.25), (0.499, 0.65, 0.25),
                                  (0.50, 0.65, 0.50), (0.25, None, 0.)):
            match = HeadAssignments(positive, empty.long(), positive.float() * iou, torch.ones(1))
            state = DetectionAssignments(match, None, ~empty, empty, 0.2)
            loss = ranking.native_prediction_loss(
                heads, None, scores, boxes, state, empty, state.valid, gt, torch.tensor([0]),
                o2m_logit_ratio=ratio,
            )
            # Concentric squares have zero aspect-ratio and center penalties.
            torch.testing.assert_close(loss, torch.tensor(scale * 0.8 * (1. - 144 / (576 + 1e-5))))
            grads = torch.autograd.grad(loss, heads + scores + boxes, allow_unused=True)
            self.assertTrue(all(grad is None for grad in grads[3:]))
            expected = torch.zeros_like(heads[0], dtype=torch.bool)
            expected[0, 1:5, 3, 3] = scale > 0
            torch.testing.assert_close(grads[0] != 0, expected)
            self.assertFalse(grads[1].any() | grads[2].any())


class CrossImageRankingTest(unittest.TestCase):
    """Validate the combined gradient before any QFL norm scaling."""

    @staticmethod
    def _rank(heads, labels, state, ratio, auxiliary=None):
        scores, boxes = _maps(2, 1, 0.01), _maps(2, 4)
        scores[0][0, 0, 2, 2] = 0.7
        boxes[0][0, :, 2, 2] = labels[0][0, :4]
        if auxiliary is not None:
            scores[0][1, 0, 3, 3] = 0.25  # Forward neighbor veto for cell 18.
        # No dense negatives. Image 0 has the only teacher-confirmed winner.
        loss = ranking.native_prediction_loss(
            heads, auxiliary, scores, boxes, state,
            torch.zeros_like(state.valid), torch.ones_like(state.valid),
            torch.cat(labels)[:, :4], torch.tensor([0] + [1] * len(labels[1])),
            o2m_logit_ratio=ratio,
        )
        return torch.autograd.grad(loss * state.kd_weight, heads + (auxiliary or ()))

    def test_cross_image_secondary_bleed_respects_shared_unrepresented_halos(self):
        for duplicate in (False, True):
            heads, labels = _polish_scene()
            # Off-stencil, unassigned near-tiny prediction with IoU 0.25.
            _put_box(heads[0], 1, 0, 0, [10., 10., 13., 22.])
            if duplicate:
                # The last GT loses every shared cell to the first one.
                labels[1] = labels[1][[0, 1, 0]]
            heads = tuple(h.requires_grad_() for h in heads)
            _, state = _supervise(heads, labels)
            self.assertFalse(state.o2m.positive[1, 0])
            self.assertTrue(state.tiny_halo[1, [9, 10, 17, 18]].all())
            self.assertEqual(int(state.o2m.unrepresented_halo.sum()), 12 if duplicate else 0)
            selected = state.select(torch.tensor([1, 0])).o2m
            torch.testing.assert_close(selected.primary, state.o2m.primary.flip(0))
            torch.testing.assert_close(selected.unrepresented_halo, state.o2m.unrepresented_halo.flip(0))
            legacy = _pack(self._rank(heads, labels, state, None))
            torch.testing.assert_close(legacy, torch.zeros_like(legacy))
            grad = _pack(self._rank(heads, labels, state, 0.65))
            competitors = [0, 46, 52] if duplicate else [0, 10, 17, 18, 46, 52]
            expected = torch.zeros_like(grad)
            expected[0, 18] = -len(competitors)
            expected[1, competitors] = 1
            reference = state.o2m.qfl_energy.sum().sqrt()
            torch.testing.assert_close(grad, expected * (0.65 * reference / expected.norm()))

    def test_secondary_mining_excludes_o2o_ignore_and_teacher_veto(self):
        many, labels = _polish_scene()
        _put_box(many[0], 0, 2, 3, [12., 12., 18., 32.])  # Local secondary.
        one = tuple(h.clone() for h in many)
        _put_box(one[0], 1, 1, 2, labels[1][0, :4])
        for head in one + many:
            head.requires_grad_()
        ignored = [torch.empty(0, 4), torch.tensor([[8., 16., 16., 24.]])]
        _, state = _supervise(one, labels, heads_o2m=many, ignore_boxes=ignored)
        self.assertIsNone(state.o2o.primary)
        self.assertTrue(state.o2o.positive[1, 10])
        self.assertFalse(state.valid[1, 17])
        grad = self._rank(one, labels, state, 0.65, many)
        self.assertFalse(_pack(grad[:3]).any())
        observed = _pack(grad[3:])
        self.assertLess(observed[0, 18], 0)
        expected = torch.zeros_like(state.valid)
        expected[0, 19] = expected[1, 46] = expected[1, 52] = True
        torch.testing.assert_close(observed > 0, expected)

    def test_exact_other_image_top16_and_analytical_accumulation(self):
        logits = (torch.arange(3 * 24).reshape(3, 24).float() / 12).requires_grad_()
        candidates = torch.ones_like(logits, dtype=torch.bool)
        candidates[:, 0] = False
        candidates[2, -1] = False
        images = torch.tensor([0, 1, 2, 2])
        anchors = torch.zeros_like(images)
        weights = torch.tensor([0., 0.6, 0.7, 0.8])
        cross = torch.tensor([0., 0., 0.7, 0.8])
        gradient = torch.zeros_like(logits)
        observed = ranking._paired_loss(logits, candidates, images, anchors, weights, gradient, cross)
        expected = logits.new_zeros(())
        for own, margin, mass in ((True, 1.0, weights), (False, 1.5, cross)):
            parts = []
            for i, image in enumerate(images):
                if mass[i] > 0:
                    include = (torch.arange(3) == image) == own
                    values = logits[candidates & include[:, None]].topk(16).values
                    parts.append(F.softplus(values - logits[image, 0] + margin) * mass[i])
            expected = expected + torch.cat(parts).mean()
        torch.testing.assert_close(observed, expected)
        torch.testing.assert_close(gradient, torch.autograd.grad(expected, logits)[0])

    def test_only_confirmed_o2m_winners_rank_against_a_tiny_only_image(self):
        for side, veto in ((20, False), (19, False), (20, True)):
            primary, auxiliary = _maps(2, 32), _maps(2, 32)
            for branch in (primary, auxiliary):
                branch[0][1, 0, 7, 7] = -5.0
                for head in branch:
                    head.requires_grad_()
            scores = _maps(2, 1, float(torch.tensor(-5.0).sigmoid()))
            boxes = _maps(2, 4)
            gt = torch.tensor([[16., 16., 16. + side, 16. + side], [0., 0., 6., 6.]])
            scores[0][0, 0, 3, 3] = 0.7
            boxes[0][0, :, 3, 3] = gt[0]
            if veto:
                scores[0][1, 0, 7, 7] = 0.18
            positive = torch.zeros(2, 84, dtype=torch.bool)
            positive[0, 27] = True
            match = HeadAssignments(positive, positive.long() * 0, positive.float(), torch.ones(2))
            valid, safe = torch.ones_like(positive), torch.zeros_like(positive)
            safe[1, 63] = True
            state = DetectionAssignments(match, match, valid, torch.zeros_like(positive), 0.2)
            loss = ranking.native_prediction_loss(
                primary, auxiliary, scores, boxes, state, safe, valid, gt,
                torch.tensor([0, 1]), o2m_logit_ratio=0.65,
            )
            grad = torch.autograd.grad(loss * state.kd_weight, primary + auxiliary)
            one, many = _pack(grad[:3]), _pack(grad[3:])
            torch.testing.assert_close(one, torch.zeros_like(one))
            reference = torch.zeros_like(many)
            if side >= 20 and not veto:
                reference[0, 27], reference[1, 63] = -0.325, 0.325
            torch.testing.assert_close(many, reference)

    def test_cross_image_localization_competitors_obey_tiny_assignment_and_teacher_vetoes(self):
        for case in ("eligible", "near_tiny", "assigned", "halo", "teacher"):
            heads, scores, boxes = _maps(2, 32), _maps(2, 1, 0.01), _maps(2, 4)
            size = 16 if case == "near_tiny" else 18
            gt = torch.tensor([[16., 16., 40., 40.], [0., 0., size, size]])
            scores[0][0, 0, 3, 3] = 0.7
            boxes[0][0, :, 3, 3] = gt[0]
            # Half a box-width offset gives IoU 1/3. Only the ranking loss
            # sees this cell, as the dense background mask is empty.
            _put_box(heads[0], 1, 5, 5, [size / 2, 0, 1.5 * size, size])
            if case == "teacher":
                scores[0][1, 0, 6, 6] = 0.25
            heads = tuple(h.requires_grad_() for h in heads)
            positive = torch.zeros(2, 84, dtype=torch.bool)
            positive[0, 27] = True
            positive[1, 45] = case == "assigned"
            match = HeadAssignments(positive, positive.long() * 0, positive.float(), torch.ones(2))
            valid, halo = torch.ones_like(positive), torch.zeros_like(positive)
            halo[1, 45] = case == "halo"
            state = DetectionAssignments(match, None, valid, halo, 0.2)
            loss = ranking.native_prediction_loss(
                heads, None, scores, boxes, state, torch.zeros_like(valid), valid, gt,
                torch.tensor([0, 1]), o2m_logit_ratio=0.65,
            )
            observed = _pack(torch.autograd.grad(loss * state.kd_weight, heads))
            expected = torch.zeros_like(observed)
            if case == "eligible":
                expected[0, 27], expected[1, 45] = -0.65, 0.65
            torch.testing.assert_close(observed, expected)


if __name__ == "__main__":
    unittest.main()
