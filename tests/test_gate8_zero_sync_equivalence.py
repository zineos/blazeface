"""Gate 8: Exact numerical equivalence tests for zero-sync training, O2O fast-path, and separable KD."""

from __future__ import annotations

import copy
import math
import unittest
from unittest import mock

from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn

from blazeface.config import DetectorConfig
from blazeface.types import HeadProfile
from workloads.detection import RepBlazeDetector
from workloads.training.distillation import ScaleBalancedDistillationLoss
from workloads.training.distillation import _apply_nearest_fallback_
from workloads.training.distillation import _safe_l2_normalize_fp32
from workloads.training.losses import OMNI_TARGET_COLUMNS, TinyAwareDetectionLoss
from workloads.training.trainer import ModelEma


def _reference_dense_kd_forward(
    kd_mod: ScaleBalancedDistillationLoss,
    student_neck: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    teacher_neck: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    adapters: nn.ModuleList,
    student_heads: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    targets: list[torch.Tensor],
    bg_valid_flags: list[bool] | None,
    ignore_boxes: list[torch.Tensor] | None,
) -> torch.Tensor:
    """Reference dense `[G, N_s, 2]` KD forward prior to separable L2-resident refactoring."""
    device = student_neck[0].device
    bsz = student_neck[0].shape[0]
    strides = (8, 16, 32)
    zero = torch.zeros((), device=device, dtype=torch.float32)

    s_flat = [f.permute(0, 2, 3, 1).reshape(bsz, -1, f.shape[1]) for f in student_neck]
    t_flat = [
        f.to(dtype=torch.float32).permute(0, 2, 3, 1).reshape(bsz, -1, f.shape[1])
        for f in teacher_neck
    ]
    p_flat = [
        torch.sigmoid(h[:, 0].detach().to(dtype=torch.float32)).reshape(bsz, -1)
        for h in student_heads
    ]
    cell_bounds: list[torch.Tensor] = []
    for f, st in zip(student_neck, strides):
        hh, ww = int(f.shape[2]), int(f.shape[3])
        ys = torch.arange(hh, device=device, dtype=torch.float32) * float(st)
        xs = torch.arange(ww, device=device, dtype=torch.float32) * float(st)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        x0 = gx.reshape(-1)
        y0 = gy.reshape(-1)
        cell_bounds.append(torch.stack((x0, y0, x0 + float(st), y0 + float(st)), dim=-1))

    ell_per_scale: list[torch.Tensor] = []
    for s_idx in range(3):
        z_hat = _safe_l2_normalize_fp32(adapters[s_idx](s_flat[s_idx].to(dtype=torch.float32)))
        t_hat = _safe_l2_normalize_fp32(t_flat[s_idx])
        ell_per_scale.append(1.0 - (z_hat * t_hat).sum(dim=-1))

    box_chunks = []
    b_id_chunks = []
    for b, tgt in enumerate(targets):
        if tgt.numel() > 0 and tgt.shape[0] > 0:
            box_chunks.append(tgt[:, 0:4].to(device=device, dtype=torch.float32))
            b_id_chunks.append(torch.full((int(tgt.shape[0]),), b, device=device, dtype=torch.long))

    fg_counts = [
        torch.zeros((bsz, int(cb.shape[0])), device=device, dtype=torch.float32)
        for cb in cell_bounds
    ]
    if box_chunks:
        boxes_all = torch.cat(box_chunks, dim=0)
        b_ids_all = torch.cat(b_id_chunks, dim=0)
        g_total = int(boxes_all.shape[0])
        bw = torch.clamp(boxes_all[:, 2] - boxes_all[:, 0], min=1.0)
        bh = torch.clamp(boxes_all[:, 3] - boxes_all[:, 1], min=1.0)
        scale_sz = torch.sqrt(bw * bh)
        w_g = torch.clamp(32.0 / scale_sz, min=1.0, max=4.0)
        cx = 0.5 * (boxes_all[:, 0] + boxes_all[:, 2])
        cy = 0.5 * (boxes_all[:, 1] + boxes_all[:, 3])
        exp_boxes = torch.stack(
            (cx - 0.625 * bw, cy - 0.625 * bh, cx + 0.625 * bw, cy + 0.625 * bh), dim=-1
        )
        r_p3 = (scale_sz < 64.0).to(torch.float32)
        r_p4 = ((scale_sz >= 24.0) & (scale_sz < 160.0)).to(torch.float32)
        r_p5 = (scale_sz >= 64.0).to(torch.float32)
        r_raw = torch.stack((r_p3, r_p4, r_p5), dim=-1)
        r_raw = torch.where(
            r_raw.sum(dim=-1, keepdim=True) > 0.0,
            r_raw,
            torch.tensor([1.0, 0.0, 0.0], device=device).expand_as(r_raw),
        )
        r_gs = r_raw / torch.clamp(r_raw.sum(dim=-1, keepdim=True), min=1e-6)
        face_losses = torch.zeros((g_total,), device=device, dtype=torch.float32)
        for s_idx, (cb, st) in enumerate(zip(cell_bounds, strides)):
            n_s = int(cb.shape[0])
            cell_area = float(st * st)
            ccx = 0.5 * (cb[:, 0] + cb[:, 2])
            ccy = 0.5 * (cb[:, 1] + cb[:, 3])
            ell_s = ell_per_scale[s_idx]
            lt = torch.maximum(exp_boxes[:, None, :2], cb[None, :, :2])
            rb = torch.minimum(exp_boxes[:, None, 2:], cb[None, :, 2:])
            wh = torch.clamp(rb - lt, min=0.0)
            a_gi = (wh[:, :, 0] * wh[:, :, 1]) / cell_area
            d2 = (cx[:, None] - ccx[None, :]).square() + (cy[:, None] - ccy[None, :]).square()
            nearest = torch.argmin(d2, dim=1, keepdim=True)
            fb = torch.zeros_like(a_gi).scatter_(1, nearest, 1.0)
            a_gi = torch.where(a_gi.sum(dim=1, keepdim=True) <= 1e-6, fb, a_gi)
            a_gi = a_gi * (r_gs[:, s_idx : s_idx + 1] > 0.0).to(torch.float32)
            fg_counts[s_idx].scatter_add_(
                0, b_ids_all.unsqueeze(1).expand(-1, n_s), (a_gi > 1e-6).to(torch.float32)
            )
            ell_g = ell_s[b_ids_all]
            asum = a_gi.sum(dim=1)
            num_g = (a_gi * ell_g).sum(dim=1)
            has_s = (asum > 1e-6).to(torch.float32)
            face_losses = (
                face_losses + r_gs[:, s_idx] * (num_g / torch.clamp(asum, min=1e-6)) * has_s
            )
        loss_fg = (w_g * face_losses).sum() / torch.clamp(w_g.sum(), min=1e-6)
    else:
        loss_fg = zero

    bg_ok_vec = (
        torch.ones((bsz,), device=device, dtype=torch.bool)
        if bg_valid_flags is None
        else torch.tensor([bool(v) for v in bg_valid_flags], device=device, dtype=torch.bool)
    )
    ign_chunks = []
    ign_bids = []
    if ignore_boxes is not None:
        for b, ign in enumerate(ignore_boxes):
            if ign.numel() > 0:
                ib = ign.to(device=device, dtype=torch.float32).reshape(-1, 4)
                ign_chunks.append(ib)
                ign_bids.append(torch.full((int(ib.shape[0]),), b, device=device, dtype=torch.long))
    ign_all = torch.cat(ign_chunks, dim=0) if ign_chunks else None
    ign_b_all = torch.cat(ign_bids, dim=0) if ign_bids else None

    hn_sum = torch.zeros((), device=device, dtype=torch.float32)
    hn_cnt = torch.zeros((), device=device, dtype=torch.float32)
    per_img_fg = (
        fg_counts[0].gt(0).sum(dim=1)
        + fg_counts[1].gt(0).sum(dim=1)
        + fg_counts[2].gt(0).sum(dim=1)
    )
    per_img_lvl_cap = torch.clamp(
        (kd_mod.hard_neg_ratio * torch.clamp(per_img_fg, min=1)) // 3, min=4, max=96
    )
    for s_idx, cb in enumerate(cell_bounds):
        n_s = int(cb.shape[0])
        probs_s = p_flat[s_idx]
        fg_mask_s = fg_counts[s_idx] > 0.0
        if ign_all is not None and ign_b_all is not None:
            ilt = torch.maximum(ign_all[:, None, :2], cb[None, :, :2])
            irb = torch.minimum(ign_all[:, None, 2:], cb[None, :, 2:])
            iwh = torch.clamp(irb - ilt, min=0.0)
            ov = ((iwh[:, :, 0] * iwh[:, :, 1]) > 0.0).to(torch.float32)
            ign_cnt = torch.zeros((bsz, n_s), device=device, dtype=torch.float32)
            ign_cnt.scatter_add_(0, ign_b_all.unsqueeze(1).expand(-1, n_s), ov)
            in_ign_s = ign_cnt > 0.0
        else:
            in_ign_s = torch.zeros((bsz, n_s), device=device, dtype=torch.bool)
        cand_hn = (
            bg_ok_vec.unsqueeze(1)
            & (probs_s > kd_mod.hard_neg_threshold)
            & (~fg_mask_s)
            & (~in_ign_s)
        )
        k_eff = min(96, n_s)
        masked_p = torch.where(cand_hn, probs_s, torch.full_like(probs_s, -1.0))
        top_p, top_idx = torch.topk(masked_p, k=k_eff, dim=1, largest=True)
        rank_grid = torch.arange(k_eff, device=device).unsqueeze(0)
        keep_f = ((top_p > 0.0) & (rank_grid < per_img_lvl_cap.unsqueeze(1))).to(torch.float32)
        ell_top = torch.gather(ell_per_scale[s_idx], 1, top_idx)
        hn_sum = hn_sum + (ell_top * keep_f).sum()
        hn_cnt = hn_cnt + keep_f.sum()

    loss_hn = torch.where(
        hn_cnt > 0.0, kd_mod.hard_neg_weight * (hn_sum / torch.clamp(hn_cnt, min=1.0)), zero
    )
    return loss_fg + loss_hn


class Gate8ZeroSyncEquivalenceTest(unittest.TestCase):
    """Bit- and gradient-equivalence gates for zero-sync training & separable KD."""

    def test_kd_fallback_uses_first_row_major_fp32_distance_tie(self) -> None:
        # The small difference in dy**2 disappears when added to dx**2 = 1296.
        targets = [torch.tensor([[-36.0, 4.000001, -28.0, 12.000001]])]
        student = tuple(torch.zeros(1, 2, h, h) for h in (4, 2, 1))
        for feature in student:
            feature[:, 0] = 1.0
            feature.requires_grad_()
        teacher = tuple(feature.detach().clone() for feature in student)
        teacher[0][0, :, 0, 0] = torch.tensor([0.0, 1.0])
        heads = tuple(torch.zeros(1, 1, h, h) for h in (4, 2, 1))
        adapters = nn.ModuleList(nn.Identity() for _ in range(3))
        kd = ScaleBalancedDistillationLoss()
        args = (student, teacher, adapters, heads, targets, [False], None)
        expected = _reference_dense_kd_forward(kd, *args)
        actual = kd(*args)
        self.assertEqual(expected.item(), 1.0)
        self.assertTrue(torch.equal(actual, expected))
        actual_grads = torch.autograd.grad(actual, student)
        expected_grads = torch.autograd.grad(expected, student)
        for grad, ref in zip(actual_grads, expected_grads):
            self.assertTrue(torch.equal(grad, ref))

    def test_kd_fallback_replaces_only_negligible_rows(self) -> None:
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        if torch.backends.mps.is_available():
            devices.append("mps")
        for device in devices:
            with self.subTest(device=device):
                ccx = torch.arange(4.0, 44.0, 8.0, device=device)
                ccy = torch.arange(4.0, 28.0, 8.0, device=device)
                cx = torch.tensor([-32.0, 8.0, 48.0, 24.0], device=device)
                cy = torch.tensor([8.000001, 12.0, 24.0, 0.0], device=device)
                area = torch.zeros(4, 15, device=device)
                area[:, 1] = torch.tensor([0.0, 1.01e-6, 1e-6, 0.5], device=device)
                expected = area.clone()
                expected[0, 0] = 1.0
                expected[2, 1] = 0.0
                expected[2, -1] = 1.0
                _apply_nearest_fallback_(area, area.sum(1), cx, cy, ccx, ccy, 8)
                self.assertTrue(torch.equal(area, expected))

    def test_fp32_ties_spanning_multiple_rows_and_columns(self) -> None:
        axis = torch.arange(4.0, 644.0, 8.0)
        cx = torch.tensor([-1e7, 401.0, 1e10, 1e20, -32.0])
        cy = torch.tensor([385.0, -1e8, 1e8, 1e20, 8.000001])
        area = torch.zeros(len(cx), len(axis) ** 2)
        _apply_nearest_fallback_(area, area.sum(1), cx, cy, axis, axis, 8)
        distances = (cx[:, None, None] - axis).square() + (cy[:, None, None] - axis[:, None]).square()
        self.assertTrue(torch.equal(area.argmax(1), distances.flatten(1).argmin(1)))

    def test_kd_in_bounds_chunk_bypasses_nearest_search(self) -> None:
        kd = ScaleBalancedDistillationLoss()
        features = tuple(torch.ones(1, 1, h, h) for h in (80, 40, 20))
        adapters = nn.ModuleList(nn.Identity() for _ in range(3))
        boxes = torch.tensor([[0.0, 0.0, 0.0, 0.0], [640.0, 640.0, 640.0, 640.0]])
        with mock.patch("workloads.training.distillation._apply_nearest_fallback_") as search:
            loss = kd(features, features, adapters, features, [boxes.repeat(128, 1)])
        search.assert_not_called()
        self.assertEqual(loss.item(), 0.0)

    def test_separable_kd_matches_dense_reference_loss_and_grads(self) -> None:
        torch.manual_seed(2026)
        bsz = 6
        s_neck1 = tuple(
            torch.randn(bsz, 32, h, h, requires_grad=True) for h in (40, 20, 10)
        )
        s_neck2 = tuple(t.detach().clone().requires_grad_(True) for t in s_neck1)
        t_neck = tuple(torch.randn(bsz, 56, h, h) for h in (40, 20, 10))
        s_heads = tuple(torch.randn(bsz, 32, h, h) for h in (40, 20, 10))

        ad1 = nn.ModuleList([nn.Linear(32, 56, bias=False) for _ in range(3)])
        ad2 = copy.deepcopy(ad1)
        kd = ScaleBalancedDistillationLoss()

        # Include tiny faces, huge faces, out-of-bounds faces (nearest fallback), and empty image.
        targets = [
            torch.tensor([[12.0, 14.0, 22.0, 25.0], [100.0, 80.0, 240.0, 230.0]]),
            torch.zeros((0, 4), dtype=torch.float32),
            torch.tensor([[-50.0, -50.0, -10.0, -10.0], [30.0, 30.0, 85.0, 90.0]]),
            torch.rand(18, 4) * 160.0 + torch.tensor([0.0, 0.0, 24.0, 24.0]),
            torch.tensor([[5.0, 5.0, 310.0, 310.0]]),
            torch.rand(9, 4) * 200.0 + torch.tensor([0.0, 0.0, 12.0, 12.0]),
        ]
        bg_flags = [True, True, False, True, True, False]
        ign_boxes = [
            torch.tensor([[0.0, 0.0, 32.0, 32.0]]),
            torch.zeros((0, 4)),
            torch.tensor([[10.0, 20.0, 90.0, 100.0], [120.0, 120.0, 180.0, 190.0]]),
            torch.zeros((0, 4)),
            torch.tensor([[50.0, 50.0, 75.0, 80.0]]),
            torch.zeros((0, 4)),
        ]

        projected_shapes = []
        for adapter in ad1:
            adapter.register_forward_pre_hook(
                lambda module, args: projected_shapes.append(tuple(args[0].shape))
            )
        loss_new = kd(s_neck1, t_neck, ad1, s_heads, targets, bg_flags, ign_boxes)
        self.assertEqual(len(projected_shapes), 3)
        for (rows, channels), h in zip(projected_shapes, (40, 20, 10)):
            self.assertEqual(channels, 32)
            self.assertTrue(0 < rows < bsz * h * h)
        loss_ref = _reference_dense_kd_forward(
            kd, s_neck2, t_neck, ad2, s_heads, targets, bg_flags, ign_boxes
        )
        self.assertAlmostEqual(float(loss_new.item()), float(loss_ref.item()), places=5)

        loss_new.backward()
        loss_ref.backward()
        for g1, g2 in zip(s_neck1, s_neck2):
            assert g1.grad is not None and g2.grad is not None
            self.assertLess(float((g1.grad - g2.grad).abs().max().item()), 1e-5)
        for p1, p2 in zip(ad1.parameters(), ad2.parameters()):
            assert p1.grad is not None and p2.grad is not None
            self.assertLess(float((p1.grad - p2.grad).abs().max().item()), 1e-5)

    def test_o2o_fast_path_matches_full_conflict_solver_bit_for_bit(self) -> None:
        torch.manual_seed(42)
        crit = TinyAwareDetectionLoss()
        bsz = 8
        heads = (
            torch.randn(bsz, 32, 40, 40),
            torch.randn(bsz, 32, 20, 20),
            torch.randn(bsz, 32, 10, 10),
        )
        level_specs = ((40, 40, 8), (20, 20, 16), (10, 10, 32))
        centers, stride_vec, level_offsets = crit._get_grid(torch.device("cpu"), level_specs)
        num_anchors = int(centers.shape[0])

        # Mix: empty image, single face, well-separated faces (fast path), and colliding crowd faces.
        per_img_boxes = [
            torch.zeros((0, 4)),
            torch.tensor([[64.0, 64.0, 96.0, 96.0]]),
            torch.tensor([[20.0, 20.0, 44.0, 44.0], [200.0, 200.0, 240.0, 240.0]]),
            torch.tensor(
                [
                    [100.0, 100.0, 112.0, 112.0],
                    [101.0, 101.0, 113.0, 113.0],
                    [102.0, 100.0, 114.0, 112.0],
                    [100.0, 102.0, 112.0, 114.0],
                    [101.5, 101.5, 113.5, 113.5],
                ]
            ),
            torch.tensor([[16.0, 16.0, 32.0, 32.0], [160.0, 80.0, 210.0, 130.0]]),
            torch.tensor(
                [[50.0 + 0.5 * k, 50.0 + 0.5 * k, 60.0 + 0.5 * k, 60.0 + 0.5 * k] for k in range(7)]
            ),
            torch.tensor([[250.0, 40.0, 290.0, 90.0]]),
            torch.zeros((0, 4)),
        ]
        gt_chunks = []
        bid_chunks = []
        for b, bx in enumerate(per_img_boxes):
            if bx.shape[0] > 0:
                t = torch.zeros((bx.shape[0], OMNI_TARGET_COLUMNS), dtype=torch.float32)
                t[:, 0:4] = bx
                t[:, 29] = 1.0
                t[:, 33] = 1.0
                gt_chunks.append(t)
                bid_chunks.append(torch.full((bx.shape[0],), b, dtype=torch.long))
        gt_all = torch.cat(gt_chunks, dim=0)
        gt_bids = torch.cat(bid_chunks, dim=0)

        flat_preds = torch.cat(
            [h.permute(0, 2, 3, 1).reshape(bsz, -1, 32) for h in heads], dim=1
        )
        cls_probs = torch.sigmoid(flat_preds[:, :, 0])
        ltrb = flat_preds[:, :, 1:5]
        cand_idx, cand_valid = crit._build_sparse_candidates(
            gt_all[:, 0:4], level_specs, level_offsets, centers
        )
        ious = torch.rand((gt_all.shape[0], cand_idx.shape[1]), dtype=torch.float32) * 0.8 + 0.05
        nwds = torch.rand((gt_all.shape[0], cand_idx.shape[1]), dtype=torch.float32) * 0.8 + 0.05

        pos_fast, gt_fast, qt_fast, unm_fast = crit._assign_o2o_hall_adaptive(
            bsz,
            num_anchors,
            gt_all,
            gt_bids,
            cand_idx,
            cand_valid,
            ious,
            nwds,
            cls_probs,
            ltrb,
            centers,
            stride_vec,
            level_specs,
            level_offsets,
            epoch=15,
        )

        # Independent full-image Hungarian solve. These fixtures have enough
        # distinct candidates to match every GT without expanding the graph.
        geom_q = 0.70 * ious + 0.30 * nwds
        gt_centers = (gt_all[:, :2] + gt_all[:, 2:4]) * 0.5
        d2 = (centers[cand_idx] - gt_centers[:, None]).square().sum(dim=-1)
        size = (gt_all[:, 2:4] - gt_all[:, :2]).prod(1).sqrt()[:, None]
        penalty = torch.zeros_like(d2)
        for stride, low, high in ((8, 0, 64), (16, 32, 160), (32, 96, math.inf)):
            delta = size.log() - size.clamp(low, high).log()
            penalty += (stride_vec[cand_idx] == stride) * (0.15 * delta.square()).clamp_max(0.6)
        costs = (
            -0.5 * cls_probs[gt_bids[:, None], cand_idx].log()
            - 3.0 * geom_q.log()
            + 0.05 * d2 / stride_vec[cand_idx].square()
            + penalty
        ).double() + 1e-9 * cand_idx.double()
        quality = ious.clamp(0.0, 1.0)
        pos_ref = torch.zeros_like(pos_fast)
        gt_ref = torch.zeros_like(gt_fast)
        qt_ref = torch.zeros_like(qt_fast)
        for b in range(bsz):
            rows = torch.where(gt_bids == b)[0]
            if not rows.numel():
                continue
            matrix = torch.full((len(rows), num_anchors), torch.inf, dtype=torch.float64)
            r, c = torch.where(cand_valid[rows])
            matrix[r, cand_idx[rows[r], c]] = costs[rows[r], c]
            matched_rows, anchors = linear_sum_assignment(matrix.numpy())
            for local_row, anchor in zip(matched_rows, anchors):
                g = rows[local_row]
                slot = torch.where(cand_valid[g] & (cand_idx[g] == anchor))[0].item()
                pos_ref[b, anchor] = True
                gt_ref[b, anchor] = g
                qt_ref[b, anchor] = quality[g, slot]
        self.assertTrue(torch.equal(pos_fast, pos_ref))
        self.assertTrue(torch.equal(gt_fast, gt_ref))
        self.assertTrue(torch.equal(qt_fast, qt_ref))
        self.assertEqual(unm_fast, 0)

    def test_o2o_isolated_near_tie_survives_distant_collision(self) -> None:
        crit = TinyAwareDetectionLoss()
        specs = ((40, 40, 8), (20, 20, 16), (10, 10, 32))
        centers, strides, offsets = crit._get_grid(torch.device("cpu"), specs)
        count = len(centers)
        gt = torch.zeros(3, OMNI_TARGET_COLUMNS)
        gt[0, :4] = torch.tensor([8.0, 8.0, 16.0, 16.0])
        gt[1:, :4] = torch.tensor([240.0, 240.0, 248.0, 248.0])
        indices, valid = crit._build_sparse_candidates(gt[:, :4], specs, offsets, centers)
        probs = torch.full((1, count), 0.01)
        # Anchor 2000 wins by ~1e-6 before the 1959e-9 anchor penalty.
        probs[0, 41] = 0.5
        probs[0, 2000] = 0.5 * math.exp(2.0 * (0.05 * 32 / 32**2 + 1e-6))

        def solve(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
            scores = torch.full(indices[:n].shape, 0.75)
            return crit._assign_o2o_hall_adaptive(
                1, count, gt[:n], torch.zeros(n, dtype=torch.long), indices[:n], valid[:n],
                scores, scores, probs, torch.zeros(1, count, 4), centers, strides, specs,
                offsets, epoch=15,
            )

        alone = solve(1)
        crowded = solve(3)
        self.assertEqual(alone[3], 0)
        self.assertEqual(crowded[3], 0)
        self.assertEqual(torch.where(alone[0][0])[0].tolist(), [41])
        isolated = crowded[0] & (crowded[1] == 0)
        self.assertTrue(torch.equal(isolated, alone[0]))
        self.assertTrue(torch.equal(crowded[2][isolated], alone[2][alone[0]]))

    def test_ema_refreshes_reassigned_parameters_and_buffers(self) -> None:
        model = nn.BatchNorm1d(2)
        ema = ModelEma(model)
        ema.update(model)
        # Replace one tensor at a time, leaving the first parameter until last.
        for module in (model, ema.ema):
            for name in ("bias", "running_mean", "num_batches_tracked", "weight"):
                with self.subTest(shadow=module is ema.ema, name=name):
                    value = 7 if module is model else -3
                    replacement = torch.full_like(module.state_dict()[name], value)
                    module.load_state_dict({name: replacement}, strict=False, assign=True)
                    expected = ema.ema.state_dict()[name].clone()
                    src = model.state_dict()[name]
                    if expected.is_floating_point():
                        decay = ema.decay * (1.0 - math.exp(-(ema.updates + 1) / 600.0))
                        expected.mul_(decay).add_(src, alpha=1.0 - decay)
                    else:
                        expected.copy_(src)
                    ema.update(model)
                    self.assertTrue(torch.equal(ema.ema.state_dict()[name], expected))

    def test_foreach_model_ema_matches_scalar_loop_bit_for_bit(self) -> None:
        torch.manual_seed(77)
        cfg = DetectorConfig(input_height=320, input_width=320, profile=HeadProfile.OMNI)
        m = RepBlazeDetector(cfg, with_aux_p2=True, with_dual_o2m=True)
        ema_fast = ModelEma(m)
        ema_ref = copy.deepcopy(ema_fast.ema)
        updates = 0

        for _ in range(6):
            x = torch.randn(2, 3, 320, 320)
            m.train()
            _ = m.forward_train_full(x)
            with torch.no_grad():
                for p in m.parameters():
                    p.add_(0.05 * torch.randn_like(p))
            ema_fast.update(m)

            updates += 1
            d = ema_fast.decay * (1.0 - math.exp(-float(updates) / 600.0))
            msd = m.state_dict()
            with torch.no_grad():
                for k, v in ema_ref.state_dict().items():
                    if v.dtype.is_floating_point:
                        v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
                    else:
                        v.copy_(msd[k].detach())

        for k, v_fast in ema_fast.ema.state_dict().items():
            v_ref = ema_ref.state_dict()[k]
            self.assertTrue(torch.equal(v_fast, v_ref), f"EMA mismatch on key {k}")

    def test_zero_sync_loss_handles_empty_positives_and_zero_pose_finite_grads(self) -> None:
        crit = TinyAwareDetectionLoss()
        h3 = torch.zeros((2, 32, 20, 20), requires_grad=True)
        h4 = torch.zeros((2, 32, 10, 10), requires_grad=True)
        h5 = torch.zeros((2, 32, 5, 5), requires_grad=True)
        o3 = torch.zeros((2, 32, 20, 20), requires_grad=True)
        o4 = torch.zeros((2, 32, 10, 10), requires_grad=True)
        o5 = torch.zeros((2, 32, 5, 5), requires_grad=True)
        p2 = torch.zeros((2, 16, 40, 40), requires_grad=True)

        # Case 1: Empty targets + ignore boxes.
        targets_empty = [torch.zeros((0, 38)), torch.zeros((0, 38))]
        ign = [torch.tensor([[0.0, 0.0, 40.0, 40.0]]), torch.zeros((0, 4))]
        bd_empty = crit(
            (h3, h4, h5), p2, targets_empty, heads_o2m=(o3, o4, o5), ignore_boxes=ign
        )
        self.assertTrue(bool(torch.isfinite(bd_empty.total).item()))
        bd_empty.total.backward()
        for t in (h3, h4, h5, o3, o4, o5, p2):
            assert t.grad is not None
            self.assertTrue(bool(torch.isfinite(t.grad).all().item()))
            t.grad = None

        # Case 2: Valid face with pose_valid=0 and all-zero rot6d predictions/targets.
        t_face = torch.zeros((1, 38), dtype=torch.float32)
        t_face[0, 0:4] = torch.tensor([24.0, 24.0, 64.0, 64.0])
        bd_zero_pose = crit(
            (h3, h4, h5),
            p2,
            [t_face, torch.zeros((0, 38))],
            heads_o2m=(o3, o4, o5),
            ignore_boxes=ign,
        )
        self.assertTrue(bool(torch.isfinite(bd_zero_pose.total).item()))
        self.assertEqual(float(bd_zero_pose.pose.item()), 0.0)
        bd_zero_pose.total.backward()
        for t in (h3, h4, h5, o3, o4, o5, p2):
            assert t.grad is not None
            self.assertTrue(bool(torch.isfinite(t.grad).all().item()))


if __name__ == "__main__":
    unittest.main()
