"""Train reservation, pair objective and pooled WIDER proxy checks."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import nullcontext
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from blazeface.config import DetectorConfig
from PIL import Image
from workloads.detection import RepBlazeDetector
from workloads.evaluation.widerface import _image_eval, _voc_ap
from workloads.training import calibration


class RankCalibrationTest(unittest.TestCase):
    """Check the constrained scoring objective independently of validation labels."""

    def test_inclusive_iou_reassigned_duplicates_and_misses(self) -> None:
        gt = np.array([[0, 0, 9, 9], [20, 20, 40, 40], [100, 100, 148, 148], [50, 50, 78, 78]], float)
        # Continuous IoU is below .5 for row 0, inclusive WIDER IoU is above it.
        boxes = np.array([[3.2, 0, 12.2, 9], gt[0], gt[1], gt[2], [80, 80, 85, 85], gt[3]])
        labels, weights = calibration._targets(boxes, gt, 1.0)
        np.testing.assert_array_equal(labels, [1, 0, 1, 1, 0, 1])
        np.testing.assert_allclose(weights, [2 / 3, 1, 1, 1, 1, 1])
        scores = np.array([.15, .801, .801, .8004, .8008, .75], dtype=np.float32)
        counts, totals = calibration._proxy_counts(scores, calibration._match_boxes(boxes, gt, 1))
        self.assertEqual(counts.shape, (6, 2, 1000))
        # The second raw proposal claims the first TP after calibrated reordering.
        order = np.argsort(-scores)
        pred = np.column_stack([boxes[order], scores[order]]).astype(float)
        pred[:, 2:4] -= pred[:, :2]
        truth = gt.copy()
        truth[:, 2:] -= truth[:, :2]
        masks = ([1, 1, 1, 1], [1, 0, 0, 0], [0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 1, 0], [0, 1, 1, 1])
        for index, mask in enumerate(masks):
            recall, considered = _image_eval(pred, truth, np.array(mask))
            proposals = np.cumsum(considered == 1)
            for threshold in (0, 198, 199, 200, 850, 999):
                n = np.count_nonzero(pred[:, 4] >= 1 - (threshold + 1) / 1000)
                expected = [proposals[n - 1], recall[n - 1]] if n else [0, 0]
                np.testing.assert_array_equal(counts[index, :, :threshold + 1].sum(axis=1), expected)
        np.testing.assert_array_equal(totals, [4, 1, 3, 2, 1, 3])
        empty = calibration._match_boxes(np.empty((0, 4)), gt, 1)
        misses, missing_totals = calibration._proxy_counts(np.empty(0), empty)
        np.testing.assert_allclose(
            calibration._proxy_ap(counts + misses, totals + missing_totals),
            0.5 * calibration._proxy_ap(counts, totals),
        )
        joined = calibration._join_matches([empty, calibration._match_boxes(boxes, gt, 1)])
        np.testing.assert_array_equal(joined.owner, [4, 4, 5, 6, -1, 7])

    def test_pair_strata_hard_pool_and_determinism(self) -> None:
        rows = np.zeros((13, 8))
        rows[:, 0] = rows[:, 7] = 1
        rows[:3, 2] = [1, 2, 3]
        rows[:3, 6] = 1
        rows[3:, 1] = np.arange(10)
        owners = np.array([0, 1, 2] + [-1] * 9 + [0])  # Highest logit is a duplicate.
        matches = calibration._Matches(owners, np.array([19, 20, 48]), np.array([19, 20, 48]))
        pairs = calibration._rank_pairs([rows], [matches], 3)
        np.testing.assert_array_equal(pairs, calibration._rank_pairs([rows], [matches], 3))
        np.testing.assert_array_equal(np.unique(pairs[:, 2], return_counts=True)[1], [8000, 14000, 18000])
        np.testing.assert_array_equal(np.unique(-pairs[:, 1]), np.arange(4, 10))
        np.testing.assert_array_equal(pairs[:, 0], 0)

    def test_pair_gradient_and_bce_normalization(self) -> None:
        rng = np.random.default_rng(413)
        rows = rng.normal(size=(8, 8))
        rows[:, 6] = [1, 1, 1, 0, 0, 0, 0, 0]
        rows[:, 7] = [2 / 3] + [1] * 7
        pairs = rows[:3, :6] - rows[-3:, :6]
        beta = rng.normal(size=6)
        loss, grad = calibration._rank_objective(beta, [rows], 3, pairs, .25)

        def oracle(b: np.ndarray) -> float:
            sign = 1 - 2 * rows[:, 6]
            bce = np.dot(rows[:, 7], np.logaddexp(0, sign * (rows[:, :6] @ b)))
            return bce / 3 + .25 * np.logaddexp(0, -(pairs @ b)).mean()

        self.assertAlmostEqual(loss, oracle(beta))
        numeric = [(oracle(beta + step) - oracle(beta - step)) / 2e-6 for step in np.eye(6) * 1e-6]
        np.testing.assert_allclose(grad, numeric, atol=1e-8)

    def test_reweighted_bce_only_scales_non_tiny_unique_positives(self) -> None:
        rng = np.random.default_rng(30)
        geometry = calibration._Matches(np.array([0, 1, 2, 2, 1, -1]), np.array([19.99, 20., 60.]), np.array([19., 20., 60.]))
        labels, weights = calibration._training_targets(geometry)
        features = rng.normal(size=(len(labels), 6))
        rows = np.column_stack((features, labels, weights))
        pairs = features[:3] - features[3:]
        beta = rng.normal(size=6)
        loss, grad = calibration._rank_objective(beta, [rows], 3, pairs, .5, 2., features[1:3])

        def oracle(b: np.ndarray) -> float:
            signed = (features @ b) * np.array([-1, -1, -1, 1, 1, 1])
            bce = np.dot([weights[0], 2, 2, 1, 1, 1], np.logaddexp(0, signed))
            return bce / 3 + .5 * np.logaddexp(0, -(pairs @ b)).mean()

        self.assertAlmostEqual(loss, oracle(beta))
        numeric = [(oracle(beta + step) - oracle(beta - step)) / 2e-6 for step in np.eye(6) * 1e-6]
        np.testing.assert_allclose(grad, numeric, atol=1e-8)

    def test_source_height_retention_uses_strict_unscaled_boundary(self) -> None:
        gt = np.array([[0, 0, 30, 9.99], [50, 0, 70, 10.], [90, 0, 100, 10.01]])
        geom = calibration._match_boxes(gt, gt, 0.1)
        counts, totals = calibration._proxy_counts(np.ones(3), geom)
        self.assertEqual(totals[5], 1)
        self.assertEqual(totals[1], 3)
        np.testing.assert_array_equal(counts[5].sum(1), [1, 1])

    def test_desaturation_recovers_precision_without_extra_solves(self) -> None:
        # All three finite logits are above log(988), but float32 rounds the
        # largest one into the 0.999 bucket. The first two collide at 0.998.
        features = np.zeros((3, 6))
        features[:, 0] = 1.
        features[:, 1] = [10., 8., 64.]
        beta = np.array([0., 1., .4, .2, -.7, .2])
        coefficients = calibration._affine_coefficients(beta)
        scores = calibration._held_out_scores(features, coefficients)
        self.assertEqual(scores.dtype, np.float32)
        np.testing.assert_array_equal(
            np.searchsorted(-calibration._THRESHOLDS, -scores[0].astype(float)), [1, 1, 0],
        )
        geometry = calibration._Matches(np.array([0, -1]), np.array([48.]), np.array([48.]))
        for i, expected_ap in enumerate((.5, 1., 1.)):
            counts, totals = calibration._proxy_counts(scores[i, :2], geometry)
            self.assertEqual(counts[4, 1, :2].sum(), int(i == 0))
            self.assertGreater(scores[i, 0], scores[i, 1])
            self.assertEqual(calibration._proxy_ap(counts, totals)[4], expected_ap)
        rows = np.column_stack((features[:2], [1., 0.], [1., 1.]))
        solutions = [SimpleNamespace(success=True, x=beta + [b, 0, 0, 0, 0, 0]) for b in (0., .1, .2)]
        with mock.patch.object(calibration, "_SOLVER_GRID", (calibration._BASELINE,)), \
                mock.patch.object(calibration, "_PAIR_COUNT", 40), \
                mock.patch.object(calibration, "minimize", side_effect=solutions) as solve:
            result = calibration._cross_fit([[rows]] * 3, [[geometry]] * 3, vote_iou=.65)
        self.assertEqual(solve.call_count, 3)
        self.assertEqual(result.utility, 1.)
        expected = np.array([.1, 1., .4, .2, -.7, .2]) * .55
        expected[0] -= 2.5
        np.testing.assert_allclose(result.quality.coefficients, expected)

    def test_vectorized_proxy_matches_evaluator_precision_envelope(self) -> None:
        rng = np.random.default_rng(71)
        counts = rng.integers(0, 3, size=(6, 2, 1000))
        counts[:, 0] += counts[:, 1]
        counts[1] = 0
        totals = counts[:, 1].sum(axis=1) + 3
        actual = calibration._proxy_ap(counts, totals)
        for index, (proposals, hits) in enumerate(counts.cumsum(axis=2)):
            expected = _voc_ap(hits / totals[index], hits / np.maximum(proposals, 1))
            self.assertAlmostEqual(actual[index], expected)

    def test_pooled_and_fold_retention_ties_and_size_objective(self) -> None:
        baseline = calibration._BASELINE
        self.assertEqual(baseline, (0., 0., 0., 1., 0., 1.))
        self.assertEqual(calibration._RETENTION, [2, 5])
        tuned = calibration._Candidate(.6, .45, 2., 4.)
        ref = np.array([.8, .6, .94, .91, .90, .84])
        train = np.array([[.75, .80], [.80, .83], [.85, .9]])
        candidate = ref.copy()
        drops = np.array([.016, .026])
        candidate[[2, 5]] -= drops
        candidate[:2] -= .1
        candidate[3] += .02
        aps = {baseline: ref, tuned: candidate}
        retention = {baseline: train, tuned: train - drops}
        self.assertEqual(calibration._select_candidate(aps, retention), tuned)
        for col, metric in enumerate((2, 5)):
            failing = candidate.copy()
            failing[metric] -= .00001
            self.assertEqual(calibration._select_candidate({**aps, tuned: failing}, retention), baseline)
            for fold in range(3):
                one = retention[tuned].copy()
                one[fold, col] -= .00001
                self.assertEqual(calibration._select_candidate(aps, {**retention, tuned: one}), baseline)
        tie = calibration._Candidate(.6, 0., 2., 4.)
        self.assertEqual(calibration._select_candidate(
            {**aps, tie: candidate}, {**retention, tie: train}), tie)
        candidate[4] -= .016
        self.assertEqual(calibration._select_candidate(aps, retention), baseline)

    def test_incomplete_or_nonfinite_fold_evidence_is_rejected(self) -> None:
        tuned = calibration._Candidate(.6, .45, 2., 4.)
        aps = {calibration._BASELINE: np.full(6, .8), tuned: np.full(6, .9)}
        reference = {calibration._BASELINE: np.full((3, 2), .8)}
        for extra in ({}, {tuned: np.full((2, 2), .8)}, {tuned: np.full((3, 2), np.nan)}):
            with self.assertRaises(ValueError):
                calibration._select_candidate(aps, {**reference, **extra})

    def test_scale_floor_binds_against_an_opposing_logistic_gradient(self) -> None:
        # The negative has both scale features. Both lower bounds must bind.
        rows = np.array([[1., 0., 0., 0., 0., 0., 1., 1.],
                         [1., 0., 1., 1., 0., 0., 0., 1.]])
        geometry = calibration._Matches(np.array([0, -1]), np.array([28.]), np.array([28.]))
        tuned = calibration._Candidate(.8, .75, 0., 1.)
        with mock.patch.object(calibration, "_SOLVER_GRID", (calibration._BASELINE, tuned)), \
                mock.patch.object(calibration, "_PAIR_COUNT", 40), \
                mock.patch.object(calibration, "_select_candidate", return_value=tuned):
            result = calibration._cross_fit([[rows]] * 3, [[geometry]] * 3)
        np.testing.assert_allclose(result.quality.coefficients[2:4], [.8, .75], atol=1e-9)

    def test_vote_selection_uses_pooled_objective_and_lower_iou_on_ties(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "train"
        root.mkdir()
        paths = frozenset(root / f"{i}.jpg" for i in range(3))
        for path in paths:
            Image.new("RGB", (64, 64)).save(path)
        labels = root / "label.txt"
        labels.write_text("".join(f"# {p.name}\n0 0 50 50\n" for p in paths))
        model = SimpleNamespace(config=DetectorConfig.apex())
        self.enterContext(mock.patch.object(calibration, "_denylist", return_value=set()))
        self.enterContext(mock.patch.object(calibration, "_SOLVER_GRID", (calibration._BASELINE,)))
        self.enterContext(mock.patch.object(calibration, "_PAIR_COUNT", 4))
        solution = SimpleNamespace(success=True, x=np.array([0., 1., 0., 0., 0., 0.]))
        self.enterContext(mock.patch.object(calibration, "minimize", return_value=solution))
        features = np.array([[1., 2., 0, 0, 0, 0], [1., -2., 0, 0, 0, 0]])
        boxes = np.array([[0, 0, 50, 50], [54, 54, 60, 60]])

        def samples(raw, spec, tf, decode):
            vote = decode.quality_calibration.vote_iou_threshold
            return features, boxes if preferred is None or vote == preferred else boxes[::-1]

        for preferred in (.55, .65, None):
            predict = mock.Mock(side_effect=[object() for _ in paths])
            with self.subTest(preferred=preferred), \
                    mock.patch.object(calibration, "_predictor", return_value=nullcontext(predict)), \
                    mock.patch.object(calibration, "calibration_samples", side_effect=samples):
                result = calibration.fit_train_quality_calibration(
                    model, root, labels, device="cpu", calibration_paths=paths,
                )
                self.assertEqual(result.vote_iou_threshold, preferred or .55)
                self.assertEqual(predict.call_count, 3)
                self.assertEqual(result.coefficients, tuple(solution.x))

    def test_exact_reservation_serialized_graph_and_grouped_cross_fit(self) -> None:
        self.enterContext(mock.patch.object(calibration, "_denylist", return_value={"synthetic_holdout"}))
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "train"
        images = root / "images"
        images.mkdir(parents=True)
        paths = [images / f"{i}.jpg" for i in range(7)]
        labels = root / "label.txt"
        labels.write_text("".join(f"# {p.name}\n0 0 1 1\n0 0 8 8\n20 20 3 3\n" for p in paths))
        # The unreserved file deliberately cannot be decoded.
        paths[0].touch()
        for path in paths[1:]:
            Image.new("RGB", (128, 128)).save(path)
        reserved = frozenset(paths[1:])
        with mock.patch.object(calibration, "export_onnx_bytes") as export, \
                self.assertRaisesRegex(ValueError, "reservation"):
            calibration.fit_train_quality_calibration(
                None, images, labels, device="cpu", calibration_paths=reserved | {images / "unknown.jpg"},
            )
        export.assert_not_called()
        # Exercise real FP16 ONNX inference, then inject deterministic proposals
        # so the solver sees both classes regardless of random model initialization.
        model = RepBlazeDetector(DetectorConfig.apex()).eval()
        boxes = np.array([[0, 0, 8, 8], [45, 45, 50, 50], [0, 0, 8, 8], [20, 20, 23, 23]])
        samples = [(np.array([[1, 1, i, 1, .1, .2], [1, 1.3 if i % 3 != 2 else -1, i, 1, .2, .2],
                              [1, .5, i, 1, .1, .3], [1, .4, i, .3, .3, .4]]), boxes)
                   for i in range(6)]
        winner = calibration._Candidate(.6, .45, 2., 2., -2.5, .55)

        def update(_objective, initial, **kwargs):
            # Make every warm start traceable to its own training partition.
            beta = initial.copy()
            beta[0] = np.concatenate(kwargs["args"][0])[:, 2].sum()
            return SimpleNamespace(success=True, x=beta)

        both_votes = [sample for sample in samples for _ in range(2)]
        run = calibration.Session.run_raw
        with mock.patch.object(calibration.Session, "run_raw", autospec=True, side_effect=run) as predict, \
                mock.patch.object(calibration, "calibration_samples", side_effect=both_votes) as decode, \
                mock.patch.object(calibration, "minimize", side_effect=update) as fit, \
                mock.patch.object(calibration, "_rank_pairs", wraps=calibration._rank_pairs) as sample, \
                mock.patch.object(calibration, "_select_candidate", return_value=winner) as choose:
            result = calibration.fit_train_quality_calibration(
                model, images, labels, device="cpu", calibration_paths=reserved,
            )
        self.assertEqual(predict.call_count, 6)
        self.assertEqual(decode.call_count, 12)
        grid = set(product((0., .4, .6, .8, 1.), (0., .45, .75, 1.), (0., .5, 1., 2.), (1., 2., 4.)))
        self.assertEqual(len(grid), 240)
        for first, second in zip(decode.call_args_list[::2], decode.call_args_list[1::2], strict=True):
            self.assertIs(first.args[0], second.args[0])
            self.assertEqual(first.args[3].quality_calibration.vote_iou_threshold, .55)
            self.assertEqual(second.args[3].quality_calibration.vote_iou_threshold, .65)
        self.assertEqual(fit.call_count, 6 * len(grid))
        self.assertEqual(sample.call_count, 6)
        seen = [set() for _ in range(6)]
        pair_ids = [set() for _ in range(6)]
        for index, call in enumerate(fit.call_args_list):
            fold = index // len(grid)
            partition, npos, pairs, rank, weight, non_tiny = call.kwargs["args"]
            expected = {i for i in range(6) if i % 3 != fold % 3}
            self.assertEqual(set(np.concatenate(partition)[:, 2]), expected)
            self.assertEqual(set(non_tiny[:, 2]), expected)
            np.testing.assert_array_equal(non_tiny[:, 1], np.ones(4))
            self.assertEqual(npos, 8)
            self.assertEqual(pairs.shape, (40_000, 6))
            pair_ids[fold].add(id(pairs))
            b2, b3 = (x[0] for x in call.kwargs["bounds"][2:4])
            self.assertEqual(call.kwargs["bounds"], (
                (None, None), (1e-5, None), (b2, None), (b3, None), (None, 0), (0, None),
            ))
            self.assertGreaterEqual(call.args[1][2], b2)
            self.assertGreaterEqual(call.args[1][3], b3)
            if index % len(grid) == 0:
                np.testing.assert_array_equal(call.args[1], [0, 1, 0, 0, 0, 0])
            elif index % len(grid) >= 3:
                self.assertEqual(call.args[1][0], 4 * sum(expected))
            seen[fold].add((b2, b3, rank, weight))
        self.assertEqual(seen, [grid] * 6)
        self.assertEqual([len(s) for s in pair_ids], [1] * 6)
        self.assertEqual(choose.call_count, 2)
        variants = {(*solver, *scale) for solver in grid for scale in ((0., 1.), (-2.5, .55), (-3., .45))}
        for call in choose.call_args_list:
            aps, retention = call.args
            self.assertEqual(set(aps), variants)
            self.assertEqual(set(retention), variants)
            # The unscaled fit saturates one >=20 hit, its duplicate and one
            # background. The tiny hit is ignored and no source height exceeds 10.
            np.testing.assert_allclose(retention[calibration._BASELINE], [[1 / 3, 0.]] * 3)
        self.assertEqual(result.flags, 7)
        self.assertAlmostEqual(result.coefficients[0], 40. * winner.tau + winner.shift)
        self.assertAlmostEqual(result.coefficients[2], winner.b2_min * winner.tau)
        self.assertAlmostEqual(result.coefficients[3], winner.b3_min * winner.tau)
        self.assertEqual(result.vote_iou_threshold, .55)
