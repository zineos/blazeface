"""Sparse assignment parity, adaptive expansion and crowded-image regressions."""

from __future__ import annotations

import time
import unittest
from contextlib import nullcontext

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from workloads.training.matching import match_sparse

__all__ = ("MatchingOptimalityTest",)


class MatchingOptimalityTest(unittest.TestCase):
    """Compare independent dense objectives and check physical edge identities."""

    def _solve(
        self,
        ids: np.ndarray,
        costs: np.ndarray,
        counts: np.ndarray,
        anchors: int,
        limits: tuple[int, int, int],
        *,
        timed: bool = False,
    ) -> np.ndarray:
        images = np.repeat(np.arange(len(counts)), counts)
        inputs = tuple(torch.from_numpy(array) for array in (ids, costs, images))
        cpu_result = None
        for device in (("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)):
            stream = torch.cuda.stream(torch.cuda.Stream()) if device == "cuda" else nullcontext()
            with stream:
                candidates, prices, batches = (tensor.to(device) for tensor in inputs)
                if timed:
                    # Exclude shared library compilation and device initialization.
                    match_sparse(candidates[:1], prices[:1], batches[:1], 1, anchors, limits).cpu()
                start = time.perf_counter()
                result = match_sparse(candidates, prices, batches, len(counts), anchors, limits).cpu()
            if timed:
                # A loose regression guard against multi-second queue explosions.
                self.assertLess(time.perf_counter() - start, 3.0, device)
            if device == "cpu":
                cpu_result = result
            else:
                torch.testing.assert_close(result, cpu_result)
        return cpu_result.numpy()

    def test_batched_scipy_parity(self) -> None:
        """Check 8,192 rectangular graphs with ties, duplicate edges and empty images."""
        rng = np.random.default_rng(4537)
        batch, anchors, width = 8192, 7, 11
        counts = rng.integers(0, 13, size=batch)
        nrows = int(counts.sum())
        ids = rng.integers(-3, anchors + 1, size=(nrows, width))
        ids[rng.random(ids.shape) < 0.55] = -1
        costs = rng.integers(-32, 33, size=ids.shape) / 8.0
        valid = (ids >= 0) & (ids < anchors)
        # A missing edge costs more than the entire range of any real assignment.
        missing = 1024.0
        dense = np.full((nrows, anchors), missing)
        np.minimum.at(dense, (np.nonzero(valid)[0], ids[valid]), costs[valid])
        expected = np.zeros((batch, 2))
        for image, matrix in enumerate(np.split(dense, counts.cumsum()[:-1])):
            objective = matrix[linear_sum_assignment(matrix)]
            real = objective[objective != missing]
            expected[image] = len(real), real.sum()

        selected = self._solve(ids, costs, counts, anchors, (width,) * 3)
        rows = np.flatnonzero(selected != -1)
        edges = selected[rows]
        np.testing.assert_array_equal(edges // width, rows)
        self.assertTrue(valid.flat[edges].all())
        images = np.repeat(np.arange(batch), counts)[rows]
        self.assertEqual(len(np.unique(images * anchors + ids.flat[edges])), len(edges))
        np.testing.assert_array_equal(np.bincount(images, minlength=batch), expected[:, 0])
        np.testing.assert_array_equal(
            np.bincount(images, weights=costs.flat[edges], minlength=batch), expected[:, 1]
        )

    def test_slack_preserves_small_cost_differences(self) -> None:
        """A better row must displace a prior match even below the ULP of a large penalty."""
        ids = np.array([[0], [0], [0]])
        costs = np.array([[1.0], [1.0 - 2.0**-40], [1.0 - 2.0**-39]])
        selected = self._solve(ids, costs, np.array([3]), 1, (1, 1, 1))
        np.testing.assert_array_equal(selected, [-1, -1, 2])
        tied = self._solve(ids, np.ones_like(costs), np.array([3]), 1, (1, 1, 1))
        np.testing.assert_array_equal(tied, [0, -1, -1])

    def test_expand_only_deficient_components(self) -> None:
        """Expand the matched neighbor too, then freeze its newly complete component."""
        ids = np.array([[0, 3, 4, 5], [1, 1, 2, 3], [1, 1, 1, 1], [-1, -1, -1, -1]])
        costs = np.array([[9., 0., 0., 0.], [1., 7., 8., 0.], [2., 8., 9., 10.], [0.] * 4])
        selected = self._solve(ids, costs, np.array([0, 4, 0]), 6, (1, 2, 3))
        np.testing.assert_array_equal(selected, [0, 6, 8, -1])

    def test_crowded_image(self) -> None:
        """Solve 600 faces competing for the same 27 preferred cells at width 147."""
        rng = np.random.default_rng(8491)
        count, shared, width = 600, 27, 147
        anchors = shared + count
        rows = np.arange(count)[:, None]
        ids = np.empty((count, width), dtype=np.int64)
        ids[:, :shared] = np.arange(shared)
        ids[:, shared:] = shared + (rows + np.arange(width - shared)) % count
        costs = rng.random(ids.shape)
        costs[:, shared:] += 1.0
        dense = np.full((count, anchors), np.inf)
        dense[rows, ids] = costs
        optimum = dense[linear_sum_assignment(dense)].sum()

        selected = self._solve(ids, costs, np.array([count]), anchors, (width,) * 3, timed=True)
        np.testing.assert_array_equal(selected // width, rows[:, 0])
        self.assertEqual(len(np.unique(ids.flat[selected])), count)
        self.assertAlmostEqual(costs.flat[selected].sum(), optimum, delta=1e-9)
