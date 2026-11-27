"""Tests for full-covariance posterior statistics and exact merge scoring."""

from __future__ import annotations

import unittest

import numpy as np
from lab3.chinese.hmm.gmm import DiagonalGMM
from lab3.chinese.hmm.graph import build_transcript_graph
from lab3.chinese.hmm.em import TrainingSequence
from lab3.chinese.hmm.statistics import accumulate_tying_statistics

try:
    from lab3.chinese.hmm.statistics import StateMomentShard
    from lab3.chinese.hmm.state_tying import (
        best_merge_chunked,
        best_merge_exhaustive,
        build_emission_state_map,
        grow_leaves_to_budget,
        initialize_tied_gmm,
        merge_leaves_to_budget,
        reestimate_tied_gmm,
        tie_position,
    )
except ImportError:
    StateMomentShard = None
    best_merge_chunked = best_merge_exhaustive = None
    grow_leaves_to_budget = merge_leaves_to_budget = None
    build_emission_state_map = initialize_tied_gmm = tie_position = None
    reestimate_tied_gmm = None


class PosteriorMomentTests(unittest.TestCase):
    def test_float64_full_second_moments_are_accumulated_by_lexical_state_position(self) -> None:
        self.assertIsNotNone(StateMomentShard)
        features = np.asarray([[1.0, 2.0], [3.0, -1.0], [2.0, 4.0]], dtype=np.float32)
        posterior = np.asarray([
            [0.25, 0.50, 0.25],
            [0.10, 0.20, 0.70],
            [0.50, 0.25, 0.25],
        ], dtype=np.float64)
        emission_ids = np.asarray([0, 5, 2], dtype=np.int64)
        stats = StateMomentShard(num_lexical_classes=2, dimension=2, position=0)

        stats.update(features, posterior, emission_ids)

        expected_features = features.astype(np.float64)
        np.testing.assert_allclose(stats.occupancy, [posterior[:, 0].sum(), posterior[:, 1].sum()])
        np.testing.assert_allclose(stats.first_moment[0], posterior[:, 0] @ expected_features)
        np.testing.assert_allclose(
            stats.second_moment[0],
            expected_features.T @ (expected_features * posterior[:, 0, None]),
        )
        self.assertEqual(stats.second_moment.dtype, np.float64)
        np.testing.assert_allclose(stats.second_moment[0], stats.second_moment[0].T)

    def test_m0_posterior_pass_produces_five_position_shards(self) -> None:
        features = np.asarray([
            [-1.0, 0.0], [-0.6, 0.2], [-0.2, 0.3],
            [0.2, 0.4], [0.6, 0.1], [1.0, -0.1],
        ])
        graph = build_transcript_graph(
            ["啊"], {"啊": 0}, num_lexical_classes=1, data_level="character"
        )
        model = DiagonalGMM(
            np.ones((25, 1)), np.zeros((25, 1, 2)), np.ones((25, 1, 2))
        )
        shards = accumulate_tying_statistics(
            model, [TrainingSequence(features, graph)], num_lexical_classes=1
        )
        self.assertEqual(len(shards), 5)
        self.assertTrue(all(shard.occupancy[0] > 0 for shard in shards))
        self.assertTrue(all(shard.second_moment.shape == (1, 2, 2) for shard in shards))


class ExactChunkedMergeTests(unittest.TestCase):
    def test_chunked_minimum_matches_exhaustive_scores_and_tie_break(self) -> None:
        self.assertTrue(callable(best_merge_exhaustive))
        self.assertTrue(callable(best_merge_chunked))
        occupancy = np.asarray([12.0, 10.0, 9.0, 11.0], dtype=np.float64)
        means = np.asarray([[-1.0, 0.5], [0.8, -0.2], [2.0, 1.0], [-0.1, 1.2]])
        covariances = np.asarray([
            [[0.8, 0.1], [0.1, 1.2]],
            [[1.1, -0.1], [-0.1, 0.7]],
            [[0.6, 0.0], [0.0, 0.9]],
            [[1.4, 0.2], [0.2, 1.0]],
        ])
        first = occupancy[:, None] * means
        second = occupancy[:, None, None] * (
            covariances + means[:, :, None] * means[:, None, :]
        )
        stats = (occupancy, first, second)
        active_ids = np.asarray([0, 1, 2, 3], dtype=np.int64)

        exhaustive = best_merge_exhaustive(stats, active_ids, covariance_floor=1e-3)
        for chunk_size in (1, 2, 3):
            actual = best_merge_chunked(
                stats, active_ids, chunk_size=chunk_size, covariance_floor=1e-3
            )
            self.assertEqual(actual.pair, exhaustive.pair)
            self.assertAlmostEqual(actual.cost, exhaustive.cost, places=10)

    def test_equal_merge_costs_choose_lexicographically_smallest_pair(self) -> None:
        self.assertTrue(callable(best_merge_exhaustive))
        occupancy = np.ones(4, dtype=np.float64)
        first = np.zeros((4, 1), dtype=np.float64)
        second = np.ones((4, 1, 1), dtype=np.float64)
        result = best_merge_exhaustive(
            (occupancy, first, second), np.asarray([0, 1, 2, 3]), covariance_floor=1e-3
        )
        self.assertEqual(result.pair, (0, 1))

    def test_question_tree_grows_deterministically_and_retains_every_state(self) -> None:
        self.assertTrue(callable(grow_leaves_to_budget))
        occupancy = np.asarray([8.0, 9.0, 10.0, 11.0])
        means = np.asarray([[0.0, 0.0], [0.5, 0.0], [5.0, 0.2], [6.0, 0.1]])
        covariance = np.broadcast_to(np.eye(2), (4, 2, 2)).copy()
        first = occupancy[:, None] * means
        second = occupancy[:, None, None] * (
            covariance + means[:, :, None] * means[:, None, :]
        )
        stats = (occupancy, first, second)

        one = grow_leaves_to_budget(
            stats, np.arange(4), target_leaves=3, seed=42, covariance_floor=1e-3
        )
        two = grow_leaves_to_budget(
            stats, np.arange(4), target_leaves=3, seed=42, covariance_floor=1e-3
        )
        self.assertEqual(one.leaves, two.leaves)
        self.assertEqual(len(one.leaves), 3)
        self.assertEqual(sorted(state for leaf in one.leaves for state in leaf), [0, 1, 2, 3])
        self.assertEqual(len(one.questions), 2)

    def test_lazy_block_merge_reaches_target_and_preserves_partition(self) -> None:
        self.assertTrue(callable(merge_leaves_to_budget))
        occupancy = np.asarray([12.0, 10.0, 9.0, 11.0], dtype=np.float64)
        means = np.asarray([[-1.0, 0.5], [0.8, -0.2], [2.0, 1.0], [-0.1, 1.2]])
        covariances = np.asarray([
            [[0.8, 0.1], [0.1, 1.2]],
            [[1.1, -0.1], [-0.1, 0.7]],
            [[0.6, 0.0], [0.0, 0.9]],
            [[1.4, 0.2], [0.2, 1.0]],
        ])
        first = occupancy[:, None] * means
        second = occupancy[:, None, None] * (
            covariances + means[:, :, None] * means[:, None, :]
        )
        stats = (occupancy, first, second)
        result = merge_leaves_to_budget(
            stats, [(0,), (1,), (2,), (3,)], target_leaves=2,
            block_size=2, covariance_floor=1e-3,
        )
        expected = self._exhaustive_merge_sequence(stats, [(0,), (1,), (2,), (3,)], 2)
        self.assertEqual(len(result.leaves), 2)
        self.assertEqual(sorted(state for leaf in result.leaves for state in leaf), [0, 1, 2, 3])
        self.assertEqual(len(result.merges), 2)
        self.assertLess(result.max_heap_entries, 100)
        self.assertEqual(
            [(merge.left, merge.right, merge.cost) for merge in result.merges], expected
        )

    def test_five_position_maps_keep_garbage_separate_and_pool_tied_gaussians(self) -> None:
        self.assertTrue(callable(tie_position))
        self.assertTrue(callable(build_emission_state_map))
        self.assertTrue(callable(initialize_tied_gmm))
        position_results = []
        shards = []
        class_means = np.asarray([[0.0, 0.0], [0.5, 0.1], [5.0, 0.2]])
        occupancy = np.asarray([10.0, 12.0, 14.0])
        for position in range(5):
            means = class_means + position * 0.1
            covariance = np.broadcast_to(np.eye(2), (3, 2, 2)).copy()
            first = occupancy[:, None] * means
            second = occupancy[:, None, None] * (
                covariance + means[:, :, None] * means[:, None, :]
            )
            stats = (occupancy.copy(), first, second)
            position_results.append(tie_position(
                stats, position=position, target_leaves=2, pre_merge_leaves=3,
                seed=42, covariance_floor=1e-3, merge_block_size=2,
            ))
            shards.append(stats)

        state_map = build_emission_state_map(
            position_results, num_lexical_classes=3, num_positions=5, num_garbage_states=20
        )
        self.assertEqual(state_map.shape, (35,))
        self.assertEqual(set(state_map[15:].tolist()), set(range(10, 30)))
        self.assertEqual(set(state_map[:15].tolist()), set(range(10)))

        m0 = DiagonalGMM(
            weights=np.full((35, 2), 0.5),
            means=np.arange(35 * 2 * 2, dtype=np.float64).reshape(35, 2, 2),
            variances=np.ones((35, 2, 2), dtype=np.float64),
        )
        tied = initialize_tied_gmm(
            position_results, shards, m0_model=m0,
            num_lexical_classes=3, num_positions=5, num_garbage_states=20,
        )
        self.assertEqual(tied.num_states, 30)
        np.testing.assert_array_equal(tied.weights[10:], m0.weights[15:])
        np.testing.assert_array_equal(tied.means[10:], m0.means[15:])
        np.testing.assert_array_equal(tied.variances[10:], m0.variances[15:])
        self.assertTrue(np.all(tied.variances[:10, 0] >= 0.001))
        tied_graph = build_transcript_graph(
            ["啊"], {"啊": 0}, num_lexical_classes=3,
            state_map=state_map, data_level="character",
        )
        reestimated = reestimate_tied_gmm(
            tied, [TrainingSequence(np.asarray([[0.0, 0.1], [0.2, 0.3], [0.4, 0.5],
                                                [0.6, 0.4], [0.8, 0.2], [1.0, 0.0]]), tied_graph)],
            max_iterations=1,
        )
        self.assertEqual(reestimated.model.num_states, tied.num_states)
        self.assertTrue(np.isfinite(reestimated.log_likelihoods).all())

    @staticmethod
    def _exhaustive_merge_sequence(stats, leaves, target):
        occupancy, first, second = (np.asarray(value, dtype=np.float64) for value in stats)
        occupancy = occupancy.copy()
        first = first.copy()
        second = second.copy()
        memberships = list(leaves)
        active = list(range(len(leaves)))
        decisions = []
        while len(active) > target:
            candidate = best_merge_exhaustive(
                (occupancy, first, second), np.asarray(active), covariance_floor=1e-3
            )
            left_id, right_id = candidate.pair
            decisions.append((memberships[left_id], memberships[right_id], candidate.cost))
            new_id = len(memberships)
            occupancy = np.append(occupancy, occupancy[left_id] + occupancy[right_id])
            first = np.concatenate((first, (first[left_id] + first[right_id])[None, :]), axis=0)
            second = np.concatenate((second, (second[left_id] + second[right_id])[None, :, :]), axis=0)
            memberships.append(tuple(sorted(memberships[left_id] + memberships[right_id])))
            active = [item for item in active if item not in {left_id, right_id}]
            active.append(new_id)
        return decisions


if __name__ == "__main__":
    unittest.main()
