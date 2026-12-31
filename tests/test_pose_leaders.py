"""Regression coverage for profile poses outside the detector's sparse stencil."""

from __future__ import annotations

import unittest

import numpy as np
import torch
from workloads.evaluation.pose_eval import _gt_ypr_deg_to_rotmat, geodesic_angle_degrees
from workloads.training import losses
from workloads.training.dataset import euler_ypr_deg_to_rot6d
from workloads.training.rotation import (
    gram_schmidt_rot6d_fp32,
    pose_loss_elements,
    rotate_pose_sample_in_plane,
    select_pose_candidates,
)

__all__ = ("PoseLeaderTest",)


class PoseLeaderTest(unittest.TestCase):
    """Compare leader and matcher gradients on otherwise identical profile faces."""

    def test_small_grid_threshold_and_device_mask(self) -> None:
        """Admit IoU 0.30, reject 0.29, and preserve static shapes on device."""
        gt = torch.zeros(2, losses.OMNI_TARGET_COLUMNS)
        gt[:, :4] = torch.tensor([0., 0., 100., 100.])
        gt[0, 35] = 1
        inputs = (torch.tensor([[0.9, 0.8, 0.7]]),
                  torch.tensor([[[0., 0., 29., 100.], [0., 0., 30., 100.], [0., 0., 100., 100.]]]) / 2,
                  torch.zeros(3, 2), torch.full((3,), 2.), gt, torch.zeros(2, dtype=torch.long))
        leaders, valid = losses._pose_leaders(*inputs)
        self.assertEqual(leaders[0].item(), 1)
        self.assertEqual(valid.tolist(), [True, False])
        # Meta tensors cannot be read back to the host or dynamically compacted.
        device = torch.device("meta")
        rows = losses._pose_rows(gt.to(device), device)
        self.assertEqual(rows.shape, (2,))
        for output in losses._pose_leaders(*(v.to(device) for v in inputs)):
            self.assertEqual(output.shape, rows.shape)

    def test_mixed_faces_route_p4_pose_through_both_branches(self) -> None:
        """An unmatched neighbor keeps its full local weight in the same image."""
        gt = torch.zeros(3, losses.OMNI_TARGET_COLUMNS)
        gt[:, :4] = torch.tensor([[24., 56., 184., 216.], [168., 56., 328., 216.],
                                  [312., 56., 472., 216.]])
        gt[:, 29:35] = torch.from_numpy(euler_ypr_deg_to_rot6d(55, 10, 0))
        gt[:, 35] = torch.tensor([1., 0., 1.])
        heads = tuple(torch.zeros(1, 32, h, 2 * h) for h in (32, 16, 8))
        for head in heads:
            head[:, 0] = -10
            head[:, (25, 29)] = 1
        _, p4, p5 = heads
        # P4 is five cells right of the first face. Its box has IoU 1/3,
        # while the last face has only a small local box with IoU 0.16.
        p4[0, 0, 8, 11] = 8
        p4[0, 1:5, 8, 11] = 5
        p5[0, 0, 4, [3, 12]] = 3
        p5[0, 1:5, 4, 3] = torch.tensor([88., 88., 72., 72.]) / 32
        p5[0, 1:5, 4, 12] = torch.tensor([40., 40., 24., 24.]) / 32
        companion = tuple(h.clone().requires_grad_() for h in heads)
        for head in heads:
            head.requires_grad_()
        criterion = losses.TinyAwareDetectionLoss(tal_topk=1)
        criterion(heads, None, [gt], heads_o2m=companion, epoch=30).total.backward()
        for _, mid, coarse in (heads, companion):
            full = coarse.grad[0, 25:31, 4, 12]
            p4 = mid.grad[0, 25:31, 8, 11]
            p5 = coarse.grad[0, 25:31, 4, 3]
            self.assertTrue(p4.any())
            self.assertTrue(p5.any())
            raw = torch.tensor([
                (1 / 3) ** 2 * torch.sigmoid(torch.tensor(8.)).sqrt(),
                torch.sigmoid(torch.tensor(3.)).sqrt(),
            ])
            weights = raw / raw.sum()
            torch.testing.assert_close(p4, (0.25 + 0.15 * weights[0]) * full)
            torch.testing.assert_close(p5, (0.60 + 0.15 * weights[1]) * full)
            torch.testing.assert_close(p4 + p5, full)

    def test_secondary_nms_survivor_receives_multi_pose_supervision(self) -> None:
        """Keep exact O2M mass split and gradients on a lower-score NMS survivor."""
        gt = torch.zeros(1, losses.OMNI_TARGET_COLUMNS)
        gt[0, :4] = torch.tensor([100., 100., 200., 200.])
        target = euler_ypr_deg_to_rot6d(20, -10, 5)
        gt[0, 29:35] = torch.from_numpy(target)
        gt[0, 35] = 1

        q_gt, q_pair = 0.78, 0.35
        inter = 50.0 / (1.0 - q_pair / q_gt)
        wide_w = inter / q_gt - 100.0 + inter
        wide_x1, wide_x2 = 200.0 - inter, 200.0 - inter + wide_w
        candidate_boxes = torch.tensor([
            [100., 100., 150., 200.],
            [wide_x1, 100., wide_x2, 200.],
            [10., 10., 20., 20.],
            [250., 250., 260., 260.],
        ])
        centers = 0.5 * (candidate_boxes[:, :2] + candidate_boxes[:, 2:])
        offsets = torch.cat((centers - candidate_boxes[:, :2], candidate_boxes[:, 2:] - centers), 1)[None]
        probs = torch.tensor([[0.95, 0.08, 0.001, 0.0005]])
        strides = torch.ones(4)
        batch = torch.zeros(1, dtype=torch.long)
        local = torch.ones(1)
        cells, cand_w, valid, leader = select_pose_candidates(
            probs, offsets, centers, strides, gt, batch, local,
        )
        self.assertTrue(valid.item())
        self.assertEqual(leader.item(), 0)
        self.assertEqual(cells.tolist(), [[0, 1, 2, 3]])
        self.assertAlmostEqual(float(cand_w.sum()), 0.70, places=6)
        raw = torch.tensor([0.50**2 * 0.95**0.5, q_gt**2 * 0.08**0.5])
        multi = raw / raw.sum()
        expected = torch.tensor([0.25, 0.30, 0.0, 0.0]) + 0.15 * torch.cat((multi, torch.zeros(2)))
        torch.testing.assert_close(cand_w[0], expected, rtol=0, atol=1e-6)
        iou = losses._overlap(candidate_boxes[:2][None], gt[:, :4])[0]
        self.assertAlmostEqual(float(iou[0]), 0.50, places=6)
        self.assertAlmostEqual(float(iou[1]), 0.78, places=5)
        self.assertAlmostEqual(float(losses._overlap(
            candidate_boxes[:1][None], candidate_boxes[1:2]
        )[0, 0]), 0.35, places=5)

        heads = (
            torch.zeros(1, 32, 1, 2, requires_grad=True),
            torch.zeros(1, 32, 1, 1, requires_grad=True),
            torch.zeros(1, 32, 1, 1, requires_grad=True),
        )
        pose_preds = (euler_ypr_deg_to_rot6d(45, 0, 12), euler_ypr_deg_to_rot6d(-5, 15, -10))
        with torch.no_grad():
            heads[0][0, 25:31, 0, 0] = torch.from_numpy(pose_preds[0])
            heads[0][0, 25:31, 0, 1] = torch.from_numpy(pose_preds[1])
        local_pred = losses._gather_positive_fields(heads, (0, 2, 3), batch, torch.tensor([0]),
                                                    start=25, stop=31)
        cand_batch = batch[:, None].expand_as(cells).reshape(-1)
        cand_pred = losses._gather_positive_fields(heads, (0, 2, 3), cand_batch, cells.reshape(-1),
                                                   start=25, stop=31)
        pred = torch.cat((local_pred, cand_pred))
        target_rows = torch.from_numpy(target)[None].expand(pred.shape[0], -1)
        weights = torch.cat((torch.tensor([0.30]), cand_w.flatten()))
        objective = (pose_loss_elements(
            pred, target_rows, gram_schmidt_rot6d_fp32(pred), gram_schmidt_rot6d_fp32(target_rows),
        ) * weights).sum() / weights.sum()
        objective.backward()
        self.assertTrue(heads[0].grad[0, 25:31, 0, 0].any())
        self.assertTrue(heads[0].grad[0, 25:31, 0, 1].any())
        for head in heads:
            if head.grad is not None:
                self.assertFalse(head.grad[:, :25].any())
                self.assertFalse(head.grad[:, 31:].any())

        meta_outputs = select_pose_candidates(
            probs.to("meta"), offsets.to("meta"), centers.to("meta"), strides.to("meta"),
            gt.to("meta"), batch.to("meta"), local.to("meta"),
        )
        self.assertEqual(meta_outputs[0].shape, (1, 4))
        self.assertEqual(meta_outputs[1].shape, (1, 4))
        self.assertEqual(meta_outputs[2].shape, (1,))
        self.assertEqual(meta_outputs[3].shape, (1,))

    def test_in_plane_rotation_matches_so3_oracle(self) -> None:
        """Match exact camera-frame Rz(theta) composition and rotate five-point geometry."""
        rgb = np.zeros((160, 180, 3), dtype=np.uint8)
        box = np.asarray([35., 30., 145., 140.], dtype=np.float32)
        kps = np.asarray([[64., 68.], [116., 69.], [90., 92.], [70., 119.], [111., 120.]],
                         dtype=np.float32)
        lm = np.stack((np.linspace(55, 125, 68), np.linspace(50, 130, 68))).astype(np.float32)
        for yaw, pitch, roll, theta in ((65., -15., 12., 28.5), (-48., 24., -19., -33.0)):
            with self.subTest(angles=(yaw, pitch, roll, theta)):
                raw = euler_ypr_deg_to_rot6d(yaw, pitch, roll)
                _, rotated_box, rotated_kps, _, rotated_raw = rotate_pose_sample_in_plane(
                    rgb, box, kps, lm, raw, theta,
                )
                t = np.deg2rad(theta)
                a = np.asarray([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
                center = 0.5 * (box[:2] + box[2:])
                expected_kps = (kps - center) @ a.T + center
                np.testing.assert_allclose(rotated_kps, expected_kps, atol=1e-5)
                self.assertGreater(float(rotated_box[2] - rotated_box[0]), 4.0)

                expected = _gt_ypr_deg_to_rotmat(yaw, pitch, roll)
                rz = np.asarray([[np.cos(t), -np.sin(t), 0.],
                                 [np.sin(t), np.cos(t), 0.], [0., 0., 1.]])
                expected = rz @ expected
                actual = gram_schmidt_rot6d_fp32(torch.from_numpy(rotated_raw).reshape(1, 6))[0]
                error = geodesic_angle_degrees(expected, actual.detach().numpy())
                self.assertLess(error, 1e-4)

    def test_off_stencil_profile_leader(self) -> None:
        """Keep detection assignments fixed while supervising the shifted P5 leader."""
        for mode in ("o2m", "o2o"):
            with self.subTest(mode=mode):
                self._check_profile(mode)

    def _check_profile(self, mode: str) -> None:
        criterion = losses.TinyAwareDetectionLoss(tal_topk=1)
        specs = ((80, 80, 8), (40, 40, 16), (20, 20, 32))
        centers, strides, bases = criterion._get_grid(torch.device("cpu"), specs)
        gt = torch.ones(4, losses.OMNI_TARGET_COLUMNS)
        gt[:, :4] = torch.tensor([56., 208., 344., 432.])
        gt[:, 4:14] = torch.tensor([200., 320.]).repeat(5)
        gt[:, 29:35] = torch.from_numpy(euler_ypr_deg_to_rot6d(65, 10, 0))
        gt[2, 35] = 0
        heads = tuple(torch.zeros(len(gt), 32, h, w) for h, w, _ in specs)
        for head in heads:
            head[:, 0] = -10
            head[:, (25, 29)] = 1
        p5 = heads[2]
        row, local, peak = 10, 6, 9
        # The half-stride grid puts these cells at (208,336) and (304,336).
        # Identical offsets decode centers (200,320) and (296,320), three strides apart.
        for col, score in ((local, 3.), (peak, 8.)):
            p5[:, 0, row, col] = score
            p5[:, 1:5, row, col] = torch.tensor([152., 128., 136., 96.]) / 32
        leader = bases[2] + row * 20 + peak
        ids, valid = criterion._build_sparse_candidates(gt[:, :4], specs, bases, centers)
        self.assertEqual(ids.shape, (len(gt), 28))
        self.assertFalse((ids[valid] == leader).any())
        box, _, _ = losses._decode_boxes_elements(
            centers[[leader]], strides[[leader]], p5[:1, 1:5, row, peak]
        )
        torch.testing.assert_close(box[0], torch.tensor([152., 208., 440., 432.]))
        self.assertEqual(losses._overlap(box[None], gt[:1, :4]).item(), 0.5)

        # Image 1 has 48 higher-scoring misses. Its shifted box ranks 49th.
        heads[0][1, 0, 0, :48] = 9
        # Image 3's rank-48 box is nested in the GT with IoU 1/3.
        heads[0][3, 0, 0, :47] = 9
        p5[3, 1:5, row, peak] = torch.tensor([2., 4., 1., 3.])
        for head in heads:
            head.requires_grad_()
        batch = torch.arange(len(gt))
        background = torch.ones(len(gt), len(centers), dtype=torch.bool)
        captures = []

        def compute(targets):
            return criterion._compute_single_head_loss(
                heads, targets, batch, background, background[:, 0],
                epoch=30, mode=mode, captures=captures,
            )

        actual = compute(gt)
        with torch.no_grad():
            gt_disabled = gt.clone()
            gt_disabled[:, 35] = 0
            baseline = compute(gt_disabled)
        self.assertEqual(baseline[5].item(), 0)
        for index in (0, 1, 2, 3, 4, 6, 7):
            torch.testing.assert_close(actual[index], baseline[index], rtol=0, atol=0)
        for field in ("positive", "gt_index", "iou", "qfl_energy"):
            self.assertTrue(torch.equal(getattr(captures[0], field), getattr(captures[1], field)))
        winners = captures[0].positive
        self.assertFalse(winners[:, leader].any())
        self.assertTrue(winners[:, bases[2] + row * 20 + local].all())

        actual[5].backward()
        for head in heads:
            self.assertTrue(head.grad.isfinite().all())
            self.assertFalse(head.grad[:, :25].any())
            self.assertFalse(head.grad[:, 31:].any())
            self.assertFalse(head.grad[2].any())
        rot = p5.grad[:, 25:31, row]
        self.assertTrue(rot[0, :, peak].any())
        self.assertTrue(rot[0, :, local].any())
        torch.testing.assert_close(rot[0, :, peak] + rot[0, :, local], rot[1, :, local])
        torch.testing.assert_close(rot[3, :, peak], 0.70 * rot[1, :, local])
        torch.testing.assert_close(rot[3, :, local], 0.30 * rot[1, :, local])
