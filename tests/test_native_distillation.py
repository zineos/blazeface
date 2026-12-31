"""Native SCRFD association, detector assignment safety, and logit-gradient calibration."""

from __future__ import annotations

import unittest
from unittest import mock

import torch
import torch.nn.functional as functional
from workloads.training import ranking
from workloads.training.distillation import ScaleBalancedDistillationLoss, ScrfdPyramidTeacher
from workloads.training.losses import DetectionAssignments, HeadAssignments, TinyAwareDetectionLoss
from workloads.training.ranking import _background, _scale_gate


def _pyramid(batch, channels, value=0.0, *, requires_grad=False):
    return tuple(torch.full((batch, channels, side, side), value, requires_grad=requires_grad)
                 for side in (8, 4, 2))


def _kd(heads, labels, scores, boxes, assignments, auxiliary=None, **kwargs):
    features = _pyramid(len(labels), 4, 1.0)
    adapters = torch.nn.ModuleList(torch.nn.Identity() for _ in features)
    return ScaleBalancedDistillationLoss()(
        features, features, adapters, heads, labels, teacher_scores=scores, teacher_boxes=boxes,
        student_heads_aux=auxiliary, assignments=assignments, **kwargs,
    )


def _packed(values):
    return torch.cat([level[:, 0].flatten(1) for level in values], 1)


class NativeDistillationTest(unittest.TestCase):
    """Check training semantics without an external teacher or accelerator."""

    def test_peak_is_native_while_features_shift(self):
        teacher = ScrfdPyramidTeacher.__new__(ScrfdPyramidTeacher)
        torch.nn.Module.__init__(teacher)
        teacher.out_channels = 56
        teacher._target_names = ("f3", "f4", "f5")
        teacher._scores = ("p3", "p4", "p5")
        teacher._boxes = ("b3", "b4", "b5")
        teacher._align_grid_cache = {}
        outputs = {}
        for level, side in enumerate((8, 4, 2), 3):
            feature = torch.zeros(1, 56, side, side)
            feature[:, :, 0, 0] = 4.0
            logits = torch.full((1, 2, side, side), -10.0)
            logits[:, 1, 0, 0] = 10.0
            offsets = torch.ones(1, 8, side, side)
            offsets[:, 4:] *= 2
            outputs.update({f"f{level}": feature, f"p{level}": logits, f"b{level}": offsets})
        with mock.patch.object(teacher, "_run_graph", return_value=outputs):
            features, scores, boxes = teacher.forward_with_predictions(
                torch.zeros(1, 3, 64, 64), native_predictions=True
            )
        for stride, feature, score, box in zip((8, 16, 32), features, scores, boxes):
            torch.testing.assert_close(feature[0, :, 0, 0], torch.ones(56))
            self.assertGreater(score[0, 0, 0, 0], 0.999)
            self.assertLess(score[0, 0, 0, 1], 0.001)
            torch.testing.assert_close(box[0, :, 0, 0], torch.tensor([-2., -2., 2., 2.]) * stride)

    def test_real_assignments_halo_ignore_gradient_norm_and_annealing(self):
        primary = _pyramid(2, 32, 0.7, requires_grad=True)
        auxiliary = _pyramid(2, 32, 0.4, requires_grad=True)
        labels = [torch.zeros(1, 38), torch.zeros(1, 38)]
        labels[0][0, :4] = torch.tensor([0., 0., 4., 4.])
        labels[1][0, :4] = torch.tensor([14., 14., 38., 38.])
        ignored = [torch.tensor([[56., 56., 64., 64.]]), torch.empty(0, 4)]
        criterion = TinyAwareDetectionLoss()
        captured = []

        def capture(state):
            captured.append(state)
            return primary[0].new_zeros(())

        supervised = criterion(primary, None, labels, heads_o2m=auxiliary, kd_loss=capture,
                               ignore_boxes=ignored, epoch=224)
        state, = captured
        self.assertEqual(state.tiny_halo.sum().item(), 12)
        self.assertFalse(state.tiny_halo[1].any())
        self.assertTrue(state.o2m.positive.any())
        self.assertTrue(state.o2o.positive.any())
        self.assertFalse(state.o2m.iou.requires_grad)
        self.assertTrue((state.o2o.gt_index[state.o2o.positive] == 0).all())
        scores, boxes = _pyramid(2, 1, 0.01), _pyramid(2, 4)
        base = _kd(primary, labels, scores, boxes, state, auxiliary, kd_logit_scale=0.25)
        full = _kd(primary, labels, scores, boxes, state, auxiliary,
                   kd_logit_scale=0.25, disable_kd_anneal=True)
        inputs = primary + auxiliary
        grad = torch.autograd.grad(full * criterion.kd_weight, inputs)
        weak = torch.autograd.grad(base * criterion.kd_weight, inputs)
        reference = torch.autograd.grad(supervised.total, inputs)
        protected = state.o2m.positive | state.o2o.positive | state.tiny_halo | ~state.valid
        for head in (grad[:3], grad[3:]):
            logits = _packed(head)
            self.assertFalse(logits[protected].any())
            self.assertGreater(logits[~protected].sum(), 0)
        torch.testing.assert_close(_packed(weak) * 4, _packed(grad))
        ratio = _packed(grad).norm() / _packed(reference).norm()
        self.assertAlmostEqual(ratio.item(), 0.20, places=5)

    def test_sniper_thresholds_and_global_dense_normalization(self):
        logits = torch.zeros(1, 5, requires_grad=True)
        score = torch.tensor([[0.079, 0.080, 0.01, 0.01, 0.01]])
        maximum = torch.tensor([[0.099, 0.099, 0.10, 0.30, 0.0]])
        allowed = torch.tensor([[True, True, True, True, False]])
        loss, derivative = _background(logits, score, allowed, maximum, torch.tensor(7.))
        bce = functional.binary_cross_entropy_with_logits(logits, score, reduction="none")
        expected = ((logits.sigmoid() - score).square() * bce * allowed).sum() / 7 + bce[0, 0]
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(derivative, torch.autograd.grad(expected, logits)[0])

    def test_feature_mass_is_capped_before_batch_normalization_only_in_a2(self):
        # Orthogonal unit features give derivative -1 on the teacher axis.
        # Summing all cells and levels isolates the exact normalized face mass.
        sides = (4., 8., 12., 16., 20., 32., 48.)
        n = len(sides)
        labels = [torch.tensor([[32 - s/2, 32 - s/2, 32 + s/2, 32 + s/2]]) for s in sides]
        student, teacher = _pyramid(n, 2), _pyramid(n, 2)
        for live, frozen in zip(student, teacher, strict=True):
            live[:, 0] = 1.
            frozen[:, 1] = 1.
            live.requires_grad_()
        adapters = torch.nn.ModuleList(torch.nn.Identity() for _ in student)
        empty = torch.zeros(n, 84, dtype=torch.bool)
        match = HeadAssignments(empty, empty.long(), empty.float(), torch.zeros(n))
        state = DetectionAssignments(match, None, ~empty, empty, .2)
        heads, scores = _pyramid(n, 32, -10.), _pyramid(n, 1, 0.)
        baseline = [4., 4., 8/3, 2., 1.6, 1., 1.]
        adapted = [2., 2., 2., 2., 1.6, 1., 1.]
        for ratio, weights in ((None, baseline), (0., adapted), (.65, adapted)):
            with self.subTest(ratio=ratio):
                loss = ScaleBalancedDistillationLoss()(
                    student, teacher, adapters, heads, labels, teacher_scores=scores,
                    assignments=state, o2m_logit_ratio=ratio,
                )
                gradients = torch.autograd.grad(loss, student)
                mass = -sum(g[:, 1].sum((1, 2)) for g in gradients)
                torch.testing.assert_close(mass, torch.tensor(weights) / sum(weights))
                torch.testing.assert_close(mass.sum(), torch.tensor(1.))

    def test_separate_logit_norms_track_each_heads_actual_qfl_gradient(self):
        primary = _pyramid(2, 32, 0.7, requires_grad=True)
        auxiliary = _pyramid(2, 32, 0.25, requires_grad=True)
        labels = [torch.zeros(1, 38), torch.empty(0, 38)]
        labels[0][0, :4] = torch.tensor([16., 16., 40., 40.])
        captures = []

        def capture(state):
            captures.append(state)
            return primary[0].new_zeros(())

        criterion = TinyAwareDetectionLoss(kd_weight=0.37)
        supervised = criterion(primary, None, labels, heads_o2m=auxiliary, kd_loss=capture, epoch=224)
        inputs = primary + auxiliary
        reference = torch.autograd.grad(supervised.total, inputs)
        scores, boxes = _pyramid(2, 1, 0.01), _pyramid(2, 4)
        for ratio in (0.35, 0.65):
            with mock.patch.object(ranking, "_max_iou", wraps=ranking._max_iou) as overlaps:
                loss = _kd(primary, labels, scores, boxes, captures[0], auxiliary,
                           o2m_logit_ratio=ratio, kd_logit_scale=0.25, disable_kd_anneal=True)
            self.assertEqual(overlaps.call_count, 2)
            grad = torch.autograd.grad(loss * criterion.kd_weight, inputs)
            for start, expected in ((0, 0.20), (3, ratio)):
                branch = slice(start, start + 3)
                measured = _packed(grad[branch]).norm() / _packed(reference[branch]).norm()
                self.assertAlmostEqual(float(measured), expected, places=5)

    def test_o2m_feature_negatives_use_teacher_neighborhood_geometry_and_protections(self):
        primary, auxiliary = _pyramid(1, 32, -6.0), _pyramid(1, 32, -6.0)
        primary[0][0, 0, 3, 0] = 4.0  # Confident only on the non-deployed branch.
        auxiliary[0][0, 0, 0] = -1.2  # Between 0.20 and the old 0.25 floor.
        auxiliary[0][0, 0, 7, 7] = 4.0
        auxiliary[0][0, 0, 5, 1] = 4.0
        # This cell lies outside the face; its decoded student box covers it exactly.
        auxiliary[0][0, 1:5, 5, 1] = torch.tensor([-12., 20., 36., 4.]) / 8
        labels = [torch.tensor([[24., 24., 48., 48.]])]
        scores = _pyramid(1, 1, 0.01)
        scores[0][0, 0, 0, 0] = 0.179  # Newly admitted feature negative.
        scores[0][0, 0, 1, 2] = 0.18  # Veto via the lower-right native neighbor.
        scores[0][0, 0, 7, 7] = 0.18
        positive = torch.zeros(1, 84, dtype=torch.bool)

        def match(index):
            active = positive.clone()
            active[0, index] = True
            return HeadAssignments(active, positive.long(), positive.float(), torch.ones(1))

        valid, halo = ~positive, positive.clone()
        valid[0, 7] = False
        halo[0, 6] = True
        state = DetectionAssignments(match(5), match(4), valid, halo, 0.2)
        student, teacher = _pyramid(1, 2), _pyramid(1, 2)
        for live, frozen in zip(student, teacher, strict=True):
            live[:, 0] = 1.0
            frozen[:, 1] = 1.0
            live.requires_grad_()
        adapters = torch.nn.ModuleList(torch.nn.Identity() for _ in student)
        loss = ScaleBalancedDistillationLoss()(
            student, teacher, adapters, primary, labels, teacher_scores=scores,
            student_heads_aux=auxiliary, assignments=state, o2m_logit_ratio=0.65,
            ignore_boxes=[torch.tensor([[24., 0., 32., 8.]])],
        )
        grad = torch.autograd.grad(loss, student)[0][0, 1]
        # Only the first cell qualifies. Orthogonal unit features give derivative -1.
        torch.testing.assert_close(grad[0], torch.tensor([-0.5, 0., 0., 0., 0., 0., 0., 0.]))
        for row, col in ((3, 0), (5, 1), (7, 7)):
            self.assertEqual(float(grad[row, col]), 0)

    def test_background_veto_uses_forward_native_neighbors_at_every_border(self):
        heads = _pyramid(1, 32, 0.5, requires_grad=True)
        gt = torch.empty(0, 4)
        empty = torch.zeros(1, 84, dtype=torch.bool)
        match = HeadAssignments(empty, empty.long(), empty.float(), torch.ones(1))
        state = DetectionAssignments(match, None, ~empty, empty, 0.2)
        scores = _pyramid(1, 1, 0.01)
        scores[0][0, 0, 1, 1] = 0.18
        scores[0][0, 0, 7, 7] = 0.6
        loss = ranking.native_prediction_loss(
            heads, None, scores, None, state, ~empty, ~empty, gt, torch.empty(0, dtype=torch.long),
            o2m_logit_ratio=0.65,
        )
        grad = torch.autograd.grad(loss * state.kd_weight, heads)
        expected = torch.ones(8, 8, dtype=torch.bool)
        expected[:2, :2] = False
        expected[-2:, -2:] = False
        torch.testing.assert_close(grad[0][0, 0] > 0, expected)
        self.assertAlmostEqual(float(_packed(grad).norm()), 0.65, places=5)

    def test_all_vetoed_batch_has_zero_gradient_without_host_scalar_reads(self):
        heads = _pyramid(1, 32, 0.5, requires_grad=True)
        labels, scores = [torch.empty(0, 4)], _pyramid(1, 1, 0.18)
        empty = torch.zeros(1, 84, dtype=torch.bool)
        match = HeadAssignments(empty, empty.long(), empty.float(), torch.ones(1))
        state = DetectionAssignments(match, None, ~empty, empty, 0.2)
        with mock.patch.object(torch.Tensor, "item", side_effect=AssertionError), \
                mock.patch.object(torch.Tensor, "cpu", side_effect=AssertionError):
            loss = _kd(heads, labels, scores, None, state, o2m_logit_ratio=0.65)
            grad = torch.autograd.grad(loss, heads)
        self.assertEqual(float(loss.detach()), 0.0)
        for tensor in grad:
            torch.testing.assert_close(tensor, torch.zeros_like(tensor))
        for ratio in (-0.1, True, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "ratio"):
                _kd(heads, labels, scores, None, state, o2m_logit_ratio=ratio)

    def test_select_annotated_image_remaps_gt_rows_and_rejects_missing_assignments(self):
        heads = _pyramid(2, 32, 1.0)
        heads[0][1, 1:5, 3, 3] = 1.5
        labels = [torch.zeros(3, 38), torch.zeros(2, 38)]
        labels[0][:, :4] = torch.tensor([[4., 4., 20., 20.]])
        labels[1][:, :4] = torch.tensor([[50., 50., 60., 60.], [16., 16., 40., 40.]])
        capture = []

        def receive(assignments):
            capture.append(assignments.select(torch.tensor([1])))
            return heads[0].new_zeros(())

        TinyAwareDetectionLoss()(heads, None, labels, kd_loss=receive,
                                 bg_valid_flags=[False, True], epoch=224)
        state, = capture
        self.assertEqual(state.o2m.gt_index[0, 27], 1)
        scores, boxes = _pyramid(1, 1, 0.01), _pyramid(1, 4)
        scores[1][0, 0, 1, 1] = 0.8
        boxes[1][0, :, 1, 1] = torch.tensor([18., 16., 42., 40.])
        scene = tuple(head[1:].requires_grad_() for head in heads)
        with self.assertRaisesRegex(ValueError, "assignments"):
            _kd(scene, labels[1:], scores, boxes, None)
        _kd(scene, labels[1:], scores, boxes, state).backward()
        self.assertLess(scene[0].grad[0, 0, 3, 3], 0)
        self.assertGreater(scene[0].grad[0, 1:5, 3, 3].abs().sum(), 0)

    @staticmethod
    def _case():
        heads = _pyramid(2, 32, -6.0)
        scores, boxes = _pyramid(2, 1, 0.01), _pyramid(2, 4)
        labels = [torch.tensor([[16., 16., 40., 40.]]), torch.empty(0, 4)]
        positive = torch.zeros(2, 84, dtype=torch.bool)
        for level, (stride, cell, start) in enumerate(((8, 3, 0), (16, 1, 64), (32, 0, 80))):
            centers = (cell + 0.5) * stride
            offset = [(centers - 16) / stride] * 2 + [(40 - centers) / stride] * 2
            heads[level][0, 0, cell, cell] = 0.8
            heads[level][0, 1:5, cell, cell] = torch.tensor(offset)
            positive[0, start + cell * (64 // stride + 1)] = True
        # Confirm every match from a different cell and a single native teacher level.
        scores[1][0, 0, 2, 2] = 0.45
        boxes[1][0, :, 2, 2] = torch.tensor([18., 16., 42., 40.])
        # Two high-scoring near-face boxes have IoU 14 / 34 with the GT.
        for x in (2, 4):
            center = (x + 0.5) * 8
            heads[0][0, 0, 3, x] = 2.0
            heads[0][0, 1:5, 3, x] = torch.tensor([center - 26, 12, 50 - center, 12]) / 8
        scores[0][0, 0, 3, 4] = 0.25
        match = HeadAssignments(positive, positive.long() * 0, positive.float(), torch.ones(2))
        state = DetectionAssignments(match, None, torch.ones_like(positive), torch.zeros_like(positive), 0.2)
        return tuple(h.requires_grad_() for h in heads), labels, scores, boxes, state

    def test_gt_confirmed_ranking_all_levels_bleed_and_cross_image_isolation(self):
        heads, labels, scores, boxes, state = self._case()
        for tensor in scores + boxes:
            tensor.requires_grad_()
        loss = _kd(heads, labels, scores, boxes, state)
        loss.backward()
        for level, cell in enumerate((3, 1, 0)):
            grad = heads[level].grad[0, :, cell, cell]
            self.assertLess(grad[0], 0)
            self.assertGreater(grad[1:5].abs().sum(), 0)
            self.assertIsNone(scores[level].grad)
            self.assertIsNone(boxes[level].grad)
        self.assertGreater(heads[0].grad[0, 0, 3, 2], 0)
        self.assertEqual(heads[0].grad[0, 0, 3, 4], 0)
        # No confirmed GT on image 1, so its only gradient is dense background.
        for head in heads:
            torch.testing.assert_close(head.grad[1, 0], head.grad[1, 0, 0, 0].expand_as(head.grad[1, 0]))
        measured = _packed([h.grad for h in heads]).norm() * state.kd_weight
        self.assertAlmostEqual(float(measured / state.o2m.qfl_energy.sum().sqrt()), 0.20, places=5)

    def test_neighbor_peak_vetoes_near_face_ranking_without_rescaling_box_kd(self):
        heads, labels, scores, boxes, state = self._case()
        scores[0][0, 0, 4, 3] = 0.25
        scores[0][0, 0, 3, 4] = 0.01
        gradients = []
        for ratio in (0.35, 0.65):
            loss = _kd(heads, labels, scores, boxes, state, o2m_logit_ratio=ratio)
            grad = torch.autograd.grad(loss, heads)
            self.assertEqual(float(grad[0][0, 0, 3, 2]), 0)
            self.assertGreater(float(grad[0][0, 0, 3, 4]), 0)
            self.assertLess(float(grad[0][0, 0, 3, 3]), 0)
            self.assertGreater(float(grad[0][0, 1:5, 3, 3].abs().sum()), 0)
            gradients.append(grad)
        for first, second in zip(*gradients, strict=True):
            torch.testing.assert_close(first[:, 1:5], second[:, 1:5])

    def test_foreground_rejects_weak_teacher_bad_geometry_and_tiny_gt(self):
        side = torch.tensor([8., 16., 20., 24., 48.])
        squares = torch.stack((side * 0, side * 0, side, side), 1)
        torch.testing.assert_close(_scale_gate(squares), torch.tensor([0., 0., 0.5, 1., 1.]))
        for condition in ("tiny", "teacher_score", "teacher_iou", "student_iou"):
            heads, labels, scores, boxes, state = self._case()
            if condition == "tiny":
                labels[0][0, 2:] = 28
                boxes[1][0, :, 2, 2] = labels[0][0]
            elif condition == "teacher_score":
                scores[1][0, 0, 2, 2] = 0.449
            elif condition == "teacher_iou":
                boxes[1][0, :, 2, 2] += 20
            else:
                state.o2m.iou.mul_(0.499)
            _kd(heads, labels, scores, boxes, state).backward()
            for level, cell in enumerate((3, 1, 0)):
                grad = heads[level].grad[0, :5, cell, cell]
                self.assertFalse(grad.any(), condition)


if __name__ == "__main__":
    unittest.main()
