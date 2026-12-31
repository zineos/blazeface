"""Dense FP32 reference reductions for sparse training loss and gradient parity."""

from __future__ import annotations

import math
import unittest
from unittest import mock

import torch
import torch.nn.functional as F
from workloads.training import losses, ranking
from workloads.training.dataset import euler_ypr_deg_to_rot6d

__all__ = ("SparseTrainingLossTest",)


def _euler_pairs(rotation):
    """Independent angular oracle for the dense, non-singular fixtures."""
    yaw = torch.atan2(rotation[:, 0, 2], rotation[:, 0, :2].norm(dim=1))
    pitch = torch.atan2(rotation[:, 1, 2], rotation[:, 2, 2])
    roll = torch.atan2(-rotation[:, 0, 1], rotation[:, 0, 0])
    angles = torch.stack((yaw, pitch, roll), 1)
    return torch.stack((angles.sin(), angles.cos()), -1)


def _dense_head(criterion, dense, centers, strides, gt, batch, anchors, quality):
    # Fixed winners isolate the original dense prediction layout from matching.
    logits = dense[:, :, 0].clamp(-30, 30)
    labels = torch.zeros_like(logits)
    labels[batch, anchors] = quality
    focal = (labels - logits.sigmoid()).square()
    qfl = (focal * F.binary_cross_entropy_with_logits(logits, labels, reduction="none")).sum() / len(gt)
    selected = dense[batch, anchors]
    xy = centers[anchors]
    steps = strides[anchors]
    boxes, width, height = losses._decode_boxes_elements(xy, steps, selected[:, 1:5])
    ciou, _, nwd = losses._elementwise_ciou_iou_nwd(boxes, gt[:, :4])
    hinge = (F.relu(0.10 - width) + F.relu(0.10 - height)).mean()
    box = (((1 - ciou) * quality).sum() / quality.sum() + 0.25 * hinge) * criterion.ciou_weight
    tiny = (1 - nwd).mean() * criterion.nwd_weight
    keypoints = (gt[:, 4:14].reshape(-1, 5, 2) - xy[:, None]).flatten(1) / steps[:, None]
    wing = losses._wing_loss(selected[:, 5:15], keypoints, torch.ones_like(keypoints))
    if dense.shape[-1] == 16:
        valid = F.binary_cross_entropy_with_logits(selected[:, 15], torch.ones_like(quality))
        zero = dense.new_zeros(())
        return qfl, box, tiny, (wing + 0.25 * valid) * criterion.wing_weight, zero, zero, zero
    log_scale = selected[:, 15:20].clamp(-4, 4)
    error = (selected[:, 5:15] - keypoints).abs().reshape(-1, 5, 2).sum(-1)
    rle = (error * (-log_scale).exp() + 2 * log_scale + 6).mean()
    landmarks = wing * criterion.wing_weight + rle * criterion.rle_weight
    vis = F.binary_cross_entropy_with_logits(selected[:, 20:25], gt[:, 19:24]) * criterion.vis_weight
    pred_rotation = losses.gram_schmidt_rot6d_fp32(selected[:, 25:31])
    gt_rotation = losses.gram_schmidt_rot6d_fp32(gt[:, 29:35])
    chordal = 0.25 * (gt_rotation - pred_rotation).square().sum((-2, -1))
    arc = (2 * chordal + 1e-6).sqrt() - 1e-3
    matrix = F.smooth_l1_loss(pred_rotation, gt_rotation, beta=0.05)
    a, b = selected[:, 25:28], selected[:, 28:31]
    norms = (a.norm(dim=1) - 1).square() + (b.norm(dim=1) - 1).square()
    reg = norms + F.cosine_similarity(a, b).square()
    pairs = F.smooth_l1_loss(_euler_pairs(pred_rotation), _euler_pairs(gt_rotation),
                             beta=0.05, reduction="none").sum(2)
    angles = pairs[:, 0] + 1.5 * pairs[:, 1] + pairs[:, 2]
    pose = ((arc + chordal * 0.5 + 0.1 * reg + 0.45 * angles).mean() + matrix * 0.5) * criterion.pose_weight
    blur = F.binary_cross_entropy_with_logits(selected[:, 31], gt[:, 36]) * criterion.blur_weight
    return qfl, box, tiny, landmarks, vis, pose, blur


class SparseTrainingLossTest(unittest.TestCase):
    """Check each student gradient against its dense counterpart.

    Attributes:
        device: CUDA when available for accelerator parity, otherwise CPU.
        tolerance: Absolute tolerance for FP32 computations.
    """

    tolerance = 1e-6

    def setUp(self) -> None:
        """Run the dense and sparse paths on the same device."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.enterContext(self.device)

    def _check(self, actual, expected, inputs):
        torch.testing.assert_close(actual, expected, rtol=0, atol=self.tolerance)
        gradients = torch.autograd.grad(sum(actual), inputs)
        reference = torch.autograd.grad(sum(expected), inputs)
        torch.testing.assert_close(gradients, reference, rtol=0, atol=self.tolerance)
        return gradients

    def test_positive_boxes_sparse_dual_empty_and_threshold(self) -> None:
        """Compare GT-associated sparse CIoU and gradients with a concentric-square oracle."""
        for branches, empty in ((1, False), (2, False), (2, True)):
            students = [tuple(torch.zeros(3, 32, side, side) for side in (8, 4, 2))
                        for _ in range(branches)]
            scores = tuple(torch.zeros_like(h[:, :1]) for h in students[0])
            boxes = tuple(torch.zeros_like(h[:, 1:5]) for h in students[0])
            positive = torch.zeros(3, 84, dtype=torch.bool)
            valid = torch.zeros_like(positive)
            gt = []
            for image, (stride, start, size, score) in enumerate(
                ((8, 0, 20., 0.45), (16, 64, 24., 0.449), (32, 80, 32., 0.61))
            ):
                if empty:
                    continue
                positive[image, start] = True
                valid[image, [0, start]] = True
                lower = (stride - size) / 2
                upper = (stride + size) / 2
                gt.append([lower, lower, upper, upper])
                # The confirming teacher cell is always on P3, independently of the winner.
                scores[0][image, 0, 0, 0] = score
                boxes[0][image, :, 0, 0] = torch.tensor([lower - 2] * 2 + [upper + 2] * 2)
                for branch, heads in enumerate(students):
                    heads[image][image, 1:5, 0, 0] = (size + branch + 1) / (2 * stride)
            inputs = tuple(h.requires_grad_() for heads in students for h in heads)
            for teacher in scores + boxes:
                teacher.requires_grad_()
            matched = losses.HeadAssignments(
                positive, positive.long() * 0, positive.float() * 0.75, torch.ones(3)
            )
            state = losses.DetectionAssignments(
                matched, matched if branches == 2 else None, valid, torch.zeros_like(valid), 0.2
            )
            with mock.patch.object(ranking, "_gather_positive_fields",
                                   wraps=losses._gather_positive_fields) as gather:
                actual = ranking.native_prediction_loss(
                    students[0], students[1] if branches == 2 else None,
                    scores, boxes, state, torch.zeros_like(valid), valid,
                    torch.tensor(gt, dtype=torch.float32).reshape(-1, 4), torch.arange(len(gt)),
                )
            self.assertEqual(gather.call_count, 0 if empty else branches)
            for call in gather.call_args_list:
                self.assertLessEqual(len(call.args[2]), 3 * losses._CANDIDATES_PER_GT)
            teacher_grads = torch.autograd.grad(
                actual, scores + boxes, retain_graph=True, allow_unused=True
            )
            self.assertEqual(teacher_grads, (None,) * 6)
            expected = sum(head.sum() * 0 for head in inputs)
            if not empty:
                # For strictly nested concentric squares, CIoU and its first derivatives
                # coincide with the area ratio. The 0.449 anchor is below threshold.
                for heads in students:
                    for image, stride, teacher_side, weight in ((0, 8, 24, 0.45 * 0.5), (2, 32, 36, 0.61)):
                        left, top, right, bottom = heads[image][image, 1:5, 0, 0] * stride
                        area = (left + right) * (top + bottom)
                        expected = expected + 0.5 * weight * (1 - area / (teacher_side ** 2 + 1e-5)) / (2 * branches)
            gradients = self._check((actual,), (expected,), inputs)
            for i, grad in enumerate(gradients):
                self.assertEqual(bool(grad.any()), not empty and i % 3 != 1)

    def test_pyramid_dense_loss_and_all_channel_gradients(self) -> None:
        """Exercise each level, batch offsets, AMP heads and masked padding."""
        criterion = losses.TinyAwareDetectionLoss()
        specs = ((8, 12, 8), (4, 6, 16), (2, 3, 32))
        centers, strides, _ = criterion._get_grid(self.device, specs)
        batch = torch.tensor([0, 0, 0, 1, 1, 1])
        anchors = torch.tensor([0, 96, 120, 95, 119, 125])
        quality = torch.tensor([0.4, 0.9, 0.45, 0.8, 0.3, 0.51])
        assigned = torch.zeros(2, len(centers), dtype=torch.long)
        assigned[batch, anchors] = torch.arange(len(batch))
        labels = torch.zeros_like(assigned, dtype=torch.float32)
        labels[batch, anchors] = quality
        winners = batch * len(centers) + anchors
        gt = torch.ones(len(batch), 38)
        gt[:, :4] = centers[anchors].repeat(1, 2) + torch.tensor([-4., -5., 7., 8.])
        gt[:, 4:14] = centers[anchors].repeat(1, 5)
        gt[:, 29:35] = torch.tensor([1., 0., 0., 0., 1., 0.])
        rng = torch.Generator(device=self.device).manual_seed(532)
        for fields, dtype in ((32, torch.float32), (32, torch.bfloat16), (16, torch.float32)):
            heads = tuple(torch.randn(2, fields, h, w, generator=rng).to(
                dtype=dtype, memory_format=torch.channels_last).requires_grad_() for h, w, _ in specs)
            # Keep this fixed-winner oracle independent of random top-48 overlaps.
            # Tiny interior proposals miss all six corner targets on every device.
            with torch.no_grad():
                heads[0][:, 0, 2:6] = 8
                heads[0][:, 1:5, 2:6] = 0.125
            dense = torch.cat([h.float().permute(0, 2, 3, 1).reshape(2, -1, fields) for h in heads], 1)

            def assign(*args, destinations, **kwargs):
                self.assertFalse(args[9].requires_grad)
                torch.testing.assert_close(args[9], dense[:, :, 1:5])
                torch.testing.assert_close(args[8], dense[:, :, 0].clamp(-30, 30).sigmoid())
                destinations.append(F.pad(winners, (0, 1), value=-1))
                return labels > 0, assigned, labels, 1

            with mock.patch.object(criterion, "_assign_o2o_hall_adaptive", side_effect=assign):
                actual = criterion._compute_single_head_loss(
                    heads, gt, batch, torch.ones_like(labels, dtype=torch.bool),
                    torch.ones(2, dtype=torch.bool), epoch=12, mode="o2o",
                )
            expected = _dense_head(criterion, dense, centers, strides, gt, batch, anchors, quality)
            gradients = self._check(actual[:-1], expected, heads)
            self.assertTrue((sum(g.abs().sum((0, 2, 3)) for g in gradients) > 0).all())

    def test_pose_poles_and_euler_gate(self) -> None:
        """Check the Euler contribution and backward at both exact and near poles."""
        def columns(yaw, pitch, roll):
            raw = torch.as_tensor(euler_ypr_deg_to_rot6d(yaw, pitch, roll), device=self.device)
            return raw.masked_fill(raw.abs() < 1e-7, 0)

        for yaw in (0, 85, 88, 90, -90):
            with self.subTest(yaw=yaw):
                pred = columns(yaw, 0, 0)[None].requires_grad_()
                target = columns(yaw, 20, -15)[None]
                rp, rg = map(losses.gram_schmidt_rot6d_fp32, (pred, target))
                pose = losses._pose_loss_elements(pred, target, rp, rg)
                chordal = (rp - rg).square().sum() / 4
                base = (2 * chordal + 1e-6).sqrt() - 1e-3 + chordal / 2
                base = base + F.smooth_l1_loss(rp, rg, beta=0.05) / 2
                angles = torch.deg2rad(torch.tensor([20., -15.]))
                pairs = torch.stack((angles.sin(), angles.cos()), 1)
                neutral = torch.tensor([[0., 1.]]).expand_as(pairs)
                pitch, roll = F.smooth_l1_loss(pairs, neutral, beta=0.05, reduction="none").sum(1)
                pr = 1.5 * pitch + roll
                expected = base + (0.45 * pr if abs(yaw) <= 85 else 0)
                torch.testing.assert_close(pose[0], expected, rtol=0, atol=1e-6)
                gradient, = torch.autograd.grad(pose.sum(), pred)
                self.assertTrue(gradient.isfinite().all())
                self.assertTrue(gradient.any())

    def test_pose_half_precision_backward_at_zero_and_poles(self) -> None:
        """Check FP32 supervision before gradients cross back into FP16 predictions."""
        pred = torch.tensor([[0, 0, 0, 0, 0, 0], [0, 0, -1, 0, 1, 0], [0, 0, 1, 0, 1, 0]],
                            dtype=torch.float16, requires_grad=True)
        target = torch.tensor([[1., 0., 0., 0., 1., 0.]]).expand_as(pred)
        rp, rg = map(losses.gram_schmidt_rot6d_fp32, (pred, target))
        torch.testing.assert_close(rp[0], torch.eye(3))
        pose = losses._pose_loss_elements(pred, target, rp, rg)
        self.assertEqual(pose.dtype, torch.float32)
        gradient, = torch.autograd.grad(pose.sum(), pred)
        self.assertTrue(gradient.isfinite().all())

    def test_pose_regularization_corrects_scale_and_skew(self) -> None:
        """Use raw columns with the correct orientation but wrong lengths and dot product."""
        pred = torch.tensor([[2., 0., 0., 1., 3., 0.]], requires_grad=True)
        target = torch.tensor([[1., 0., 0., 0., 1., 0.]])
        rp, rg = map(losses.gram_schmidt_rot6d_fp32, (pred, target))
        torch.testing.assert_close(rp, rg)
        pose = losses._pose_loss_elements(pred, target, rp, rg)
        self.assertAlmostEqual(float(pose.detach()), 0.1 * (1 + (math.sqrt(10) - 1) ** 2 + 0.1), places=6)
        gradient, = torch.autograd.grad(pose.sum(), pred)
        updated = (pred - gradient).view(2, 3)
        self.assertTrue(((updated.norm(dim=1) - 1).abs() < (pred.view(2, 3).norm(dim=1) - 1).abs()).all())
        self.assertLess(updated[0].dot(updated[1]).abs(), 2.0)

    def test_pose_leader_quality_cutoff_and_low_iou_fallback(self) -> None:
        """Static padding must affect neither the threshold nor either per-face denominator."""
        probs = torch.tensor([0.8, 0.4, 1., 0.6, 0.3, 1.])
        quality = torch.tensor([0.45, 0.9, 0.449, 0.2, 0.4, 1.])
        selected = torch.tensor([1., 1., 1., 1., 1., 0.])
        ids = torch.tensor([0, 0, 0, 1, 1, 1])
        raw = torch.tensor([0.8**6 * 0.45**2, 0.4**6 * 0.9**2, 1e-6,
                            0.6**6 * 0.2**2, 0.3**6 * 0.4**2, 0.])
        expected = F.normalize(raw.view(2, 3), p=1, dim=1).flatten()
        devices = ["cpu", "meta"]
        if torch.cuda.is_available():
            devices.append("cuda")
        if torch.backends.mps.is_available():
            devices.append("mps")
        for device in devices:
            with self.subTest(device=device):
                inputs = [x.to(device) for x in (probs, quality, selected, ids)]
                weights = losses._pose_cell_weights(*inputs, 2)
                self.assertEqual(weights.device.type, device)
                if device != "meta":
                    torch.testing.assert_close(weights.cpu(), expected.cpu(), rtol=1e-5, atol=1e-9)

    def test_pose_focus_normalizes_each_face_and_ignores_static_padding(self) -> None:
        """Use exact z-axis rotations to check warmup, detached weighting and masking."""
        criterion = losses.TinyAwareDetectionLoss(warmup_assign_epochs=3)
        self.assertEqual(criterion.pose_weight, 2.0)
        gt = torch.zeros(3, 38)
        gt[:, :4] = torch.tensor([1., 1., 12., 12.])
        gt[:, 29:35] = torch.tensor([1., 0., 0., 0., 1., 0.])
        gt[:2, 35] = 1
        positive = torch.zeros(1, 21, dtype=torch.bool)
        positive[0, :5] = True
        assigned = torch.zeros_like(positive, dtype=torch.long)
        assigned[0, :5] = torch.tensor([0, 0, 0, 1, 2])
        quality = torch.zeros(1, 21)
        quality[0, :5] = torch.tensor([0.8, 0.2, 0, 0.1, 1.0])

        def assign(*args, destinations, **kwargs):
            destinations.append(torch.tensor([0, 1, 2, 3, 4, -1, -1]))
            return positive, assigned, quality

        heads = tuple(torch.zeros(1, 32, n, n) for n in (4, 2, 1))
        cells = heads[0][0].flatten(1)
        cells[0, :5] = torch.logit(torch.tensor([0.75, 0.5, 0.5, 0.25, 0.5]))
        errors = []
        for i, deg in enumerate((1, 30, 90, 10, 60)):
            c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            cells[25:31, i] = torch.tensor([c, s, 0., -s, c, 0.])
            # Two diagonal and two off-diagonal residues, with five zeros.
            huber = sum(x * x / 0.1 if x < 0.05 else x - 0.025 for x in (1 - c, s))
            errors.append(math.sqrt(2 * (1 - c) + 1e-6) - 1e-3 + (1 - c) / 2 + huber / 9 + 0.45 * huber)
        heads[0].requires_grad_()
        leader = 0.75**6 * 0.8**2
        face = (leader * errors[0] + 1e-6 * (errors[1] + errors[2])) / (leader + 2e-6)
        for epoch, valid, expected in (
            (2, (1, 1), sum(errors[:4]) / 4),
            (3, (1, 1), (face + errors[3]) / 2),
            (3, (0.5, 0), face),
            (3, (0, 0), 0.0),
        ):
            gt[:2, 35] = torch.tensor(valid)
            with mock.patch.object(criterion, "_assign_o2m_sparse", side_effect=assign):
                pose = criterion._compute_single_head_loss(
                    heads, gt, torch.zeros(3, dtype=torch.long), positive,
                    torch.ones(1, dtype=torch.bool), epoch=epoch, mode="o2m",
                )[5]
            self.assertAlmostEqual(float(pose.detach()), 2 * expected, places=6)
            gradient, = torch.autograd.grad(pose, heads[0])
            self.assertTrue(gradient.isfinite().all())
            self.assertFalse(gradient[:, 0].any())
            self.assertFalse(gradient[0, 25:31, 1, 0].any())
            self.assertEqual(bool(gradient[0, 25:31, 0, 0].any()), bool(valid[0]))

    def test_p2_dense_parity_with_coincident_boxes(self) -> None:
        """Accumulate duplicate regression samples before reducing gradient precision."""
        criterion = losses.TinyAwareDetectionLoss()
        rng = torch.Generator(device=self.device).manual_seed(434)
        gt = torch.tensor([[0., 0., 4., 4.], [0., 0., 6., 5.], [0., 0., 4., 6.], [8., 12., 12., 16.]])
        batch = torch.tensor([0, 0, 0, 1])
        cells = torch.tensor([0, 0, 0, 23])
        labels = torch.zeros(2, 35)
        labels[0, [0, 1, 7, 8]] = 1
        labels[1, [23, 24, 30, 31]] = 1
        centers = torch.stack((cells % 7, cells // 7), dim=1).float() * 4 + 2
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            p2 = torch.rand(2, 16, 5, 7, generator=rng).to(dtype).requires_grad_()
            dense = p2.float().permute(0, 2, 3, 1).reshape(2, -1, 16)
            logits = dense[:, :, 0]
            bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
            qfl = ((labels - logits.sigmoid()).square() * bce).sum() / labels.sum()
            boxes = losses._decode_boxes_elements(centers, torch.tensor(4.), dense[batch, cells, 1:5])[0]
            nwd = losses._elementwise_ciou_iou_nwd(boxes, gt)[2]
            expected = (qfl + (1 - nwd).mean()) * criterion.aux_weight
            actual = criterion._compute_fast_aux_p2_loss(
                p2, gt, batch, torch.ones_like(labels), torch.ones(2, dtype=torch.bool))
            gradient, = self._check((actual,), (expected,), (p2,))
            self.assertFalse(gradient[:, 5:].any())
