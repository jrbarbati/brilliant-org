import math
import unittest
from typing import List

from mockito import when, any, unstub, verify
from parameterized import parameterized

import k_means
from k_means import Data, Datapoint, Centroid, _inertia, _total_inertia, _cluster_for_centroids, _reassign_centroids, _optimize, _cluster, EmptyClusterException


class KMeansTest(unittest.TestCase):
    def tearDown(self):
        unstub()

    def test__find_minimums(self):
        test_data = [
            Datapoint([1, 2, 3, 4, 5, 6, 7]),
            Datapoint([7, 6, 5, 4, 3, 2, 1]),
            Datapoint([4, 5, 6, 7, 1, 2, 3]),
            Datapoint([3, 4, 5, 6, 7, 1, 2]),
        ]

        minimums = Data._find_minimums(test_data)

        self.assertEqual(minimums, [1, 2, 3, 4, 1, 1, 1])

    def test__subtract_mins(self):
        when(Data)._find_minimums(any(List)).thenReturn([1, 2, 3, 4, 1, 1, 1])

        result = Data._subtract_mins([
            Datapoint([1, 2, 3, 4, 5, 6, 7]),
            Datapoint([7, 6, 5, 4, 3, 2, 1]),
            Datapoint([4, 5, 6, 7, 1, 2, 3]),
            Datapoint([3, 4, 5, 6, 7, 1, 2]),
        ])

        self.assertEqual(result, [
            Datapoint([0, 0, 0, 0, 4, 5, 6]),
            Datapoint([6, 4, 2, 0, 2, 1, 0]),
            Datapoint([3, 3, 3, 3, 0, 1, 2]),
            Datapoint([2, 2, 2, 2, 6, 0, 1]),
        ])

    def test__find_maximums(self):
        test_data = [
            Datapoint([0, 0, 0, 0, 4, 5, 6]),
            Datapoint([6, 4, 2, 0, 2, 1, 0]),
            Datapoint([3, 3, 3, 3, 0, 1, 2]),
            Datapoint([2, 2, 2, 2, 6, 0, 1]),
        ]

        maximums = Data._find_maximums(test_data)

        self.assertEqual(maximums, [6, 4, 3, 3, 6, 5, 6])

    def test__divide_maxes(self):
        when(Data)._find_maximums(any(List)).thenReturn([6, 4, 3, 3, 6, 5, 6])

        result = Data._divide_maxes([
            Datapoint([0, 0, 0, 0, 4, 5, 6]),
            Datapoint([6, 4, 2, 0, 2, 1, 0]),
            Datapoint([3, 3, 3, 3, 0, 1, 2]),
            Datapoint([2, 2, 2, 2, 6, 0, 1]),
        ])

        self.assertEqual(result, [
            Datapoint([0,   0,    0,    0,   2/3, 1,   1  ]),
            Datapoint([1,   1,    2/3,  0,   1/3, 0.2, 0  ]),
            Datapoint([0.5, 0.75, 1,    1,   0,   0.2, 1/3]),
            Datapoint([1/3, 0.5,  2/3,  2/3, 1,   0,   1/6]),
        ])

    @parameterized.expand([
        (Datapoint([0, 1]), Centroid([0, 0]), 1),
        (Datapoint([1, 1]), Centroid([0, 0]), 2 ** 0.5),
        (Datapoint([5]), Centroid([2]), 3),  # 1D
        (Datapoint([-3]), Centroid([4]), 7),  # 1D, negative
        (Datapoint([3, 4]), Centroid([0, 0]), 5),  # 2D, 3-4-5
        (Datapoint([1, 2, 2]), Centroid([0, 0, 0]), 3),  # 3D
        (Datapoint([-1, -2, -2]), Centroid([1, 2, 2]), 6),  # 3D, negative
        (Datapoint([1, 1, 1, 1]), Centroid([0, 0, 0, 0]), 2),  # 4D
        (Datapoint([2, 3, 6, 0, 0]), Centroid([0, 0, 0, 0, 0]), 7),  # 5D
        (Datapoint([1, 1, 1, 1, 1, 1, 1, 1, 1]), Centroid([0] * 9), 3),  # 9D
    ])
    def test__distance(self, point, centroid, expected):
        d = point.distance_to(centroid)

        self.assertEqual(d, expected)

    def test__inertia(self):
        when(Datapoint).distance_to(any(Centroid)).thenReturn(3**0.5, 12**0.5, 27**0.5, 48**0.5)

        inertia = _inertia(
            [Datapoint([1, 1, 1]), Datapoint([2, 2, 2]), Datapoint([3, 3, 3]), Datapoint([4, 4, 4])],
            Centroid([0, 0, 0])
        )

        self.assertEqual(inertia, sum([3**0.5, 12**0.5, 27**0.5, 48**0.5]))

    def test__total_inertia(self):
        when(k_means)._inertia(any(List), any(Centroid)).thenReturn(sum([3**0.5, 12**0.5, 27**0.5, 48**0.5]))
        total_inertia = _total_inertia(
            {
                0: [Datapoint([1, 1, 1]), Datapoint([2, 2, 2]), Datapoint([3, 3, 3]), Datapoint([4, 4, 4])],
                1: [Datapoint([1, 1, 1]), Datapoint([2, 2, 2]), Datapoint([3, 3, 3]), Datapoint([4, 4, 4])],
                2: [Datapoint([1, 1, 1]), Datapoint([2, 2, 2]), Datapoint([3, 3, 3]), Datapoint([4, 4, 4])]
            }
            ,
            [Centroid([0, 0, 0]), Centroid([0, 0, 0]), Centroid([0, 0, 0])]
        )
        self.assertAlmostEqual(total_inertia, sum([3**0.5, 12**0.5, 27**0.5, 48**0.5] * 3), delta=0.0000001)

    @parameterized.expand([
        ("single_centroid_gets_everything",
         [Datapoint([0, 0]), Datapoint([5, 5]), Datapoint([-3, 2])],
         [Centroid([1, 1])],
         {0: [Datapoint([0, 0]), Datapoint([5, 5]), Datapoint([-3, 2])]}),
        ("two_separated_blobs_1d",
         [Datapoint([1]), Datapoint([2]), Datapoint([3]), Datapoint([10]), Datapoint([11]), Datapoint([12])],
         [Centroid([2]), Centroid([11])],
         {0: [Datapoint([1]), Datapoint([2]), Datapoint([3])], 1: [Datapoint([10]), Datapoint([11]), Datapoint([12])]}),
        ("two_separated_blobs_2d",
         [Datapoint([0, 0]), Datapoint([0, 1]), Datapoint([10, 10]), Datapoint([10, 11])],
         [Centroid([0, 0]), Centroid([10, 10])],
         {0: [Datapoint([0, 0]), Datapoint([0, 1])], 1: [Datapoint([10, 10]), Datapoint([10, 11])]}),
        ("three_clusters_3d",
         [Datapoint([0, 0, 0]), Datapoint([1, 0, 0]), Datapoint([10, 10, 10]), Datapoint([10, 11, 10]),
          Datapoint([-10, -10, -10]), Datapoint([-9, -10, -10])],
         [Centroid([0, 0, 0]), Centroid([10, 10, 10]), Centroid([-10, -10, -10])],
         {0: [Datapoint([0, 0, 0]), Datapoint([1, 0, 0])],
          1: [Datapoint([10, 10, 10]), Datapoint([10, 11, 10])],
          2: [Datapoint([-10, -10, -10]), Datapoint([-9, -10, -10])]}),
        ("interleaved_input_order_preserved",
         [Datapoint([10]), Datapoint([0]), Datapoint([11]), Datapoint([1]), Datapoint([12]), Datapoint([2])],
         [Centroid([1]), Centroid([11])],
         {0: [Datapoint([0]), Datapoint([1]), Datapoint([2])], 1: [Datapoint([10]), Datapoint([11]), Datapoint([12])]}),
        ("point_on_centroid",
         [Datapoint([4, 4]), Datapoint([9, 9])],
         [Centroid([4, 4]), Centroid([9, 9])],
         {0: [Datapoint([4, 4])], 1: [Datapoint([9, 9])]}),
        ("negative_coordinates",
         [Datapoint([-5, -5]), Datapoint([-4, -6]), Datapoint([5, 5]), Datapoint([6, 4])],
         [Centroid([-5, -5]), Centroid([5, 5])],
         {0: [Datapoint([-5, -5]), Datapoint([-4, -6])], 1: [Datapoint([5, 5]), Datapoint([6, 4])]}),
        ("tie_goes_to_lowest_index",
         [Datapoint([5])],
         [Centroid([0]), Centroid([10])],
         {0: [Datapoint([5])], 1: []}),
        ("tie_in_2d_goes_to_lowest_index",
         [Datapoint([1, 0])],
         [Centroid([0, 0]), Centroid([2, 0]), Centroid([1, 5])],
         {0: [Datapoint([1, 0])], 1: [], 2: []}),
        ("far_centroid_gets_nothing_but_key_kept",
         [Datapoint([0, 0]), Datapoint([1, 1]), Datapoint([2, 2])],
         [Centroid([1, 1]), Centroid([100, 100])],
         {0: [Datapoint([0, 0]), Datapoint([1, 1]), Datapoint([2, 2])], 1: []}),
        ("duplicate_points_all_kept",
         [Datapoint([1, 1]), Datapoint([1, 1]), Datapoint([9, 9]), Datapoint([9, 9]), Datapoint([9, 9])],
         [Centroid([0, 0]), Centroid([10, 10])],
         {0: [Datapoint([1, 1]), Datapoint([1, 1])], 1: [Datapoint([9, 9]), Datapoint([9, 9]), Datapoint([9, 9])]}),
        ("nearest_is_euclidean_not_axis_aligned",
         # (3,3): Euclidean c0 = sqrt(18) ~ 4.24 < c1 = 5 -> c0
         # Manhattan would pick c1 (5 < 6), so this guards against the wrong metric
         [Datapoint([3, 3])],
         [Centroid([0, 0]), Centroid([3, -2])],
         {0: [Datapoint([3, 3])]}),
    ])
    def test__cluster_for_centroids(self, _name, data, centroids, expected):
        clusters = _cluster_for_centroids(data, centroids)

        self.assertEqual(set(clusters.keys()), set(range(len(centroids))))

        for index in range(len(centroids)):
            self.assertEqual(clusters[index], expected.get(index, []))

    def test__cluster_for_centroids_partitions_all_points(self):
        data = [Datapoint([0, 0]), Datapoint([1, 2]), Datapoint([8, 8]), Datapoint([9, 7]),
                Datapoint([4, 4]), Datapoint([-6, 3]), Datapoint([7, -7])]
        centroids = [Centroid([0, 0]), Centroid([8, 8]), Centroid([-6, 3]), Centroid([7, -7])]

        clusters = _cluster_for_centroids(data, centroids)

        assigned = [point for points in clusters.values() for point in points]
        self.assertEqual(sorted(p.values for p in assigned), sorted(p.values for p in data))

    # New centroid k = coordinate-wise mean of the points assigned to cluster k.
    @parameterized.expand([
        ("single_cluster_single_point", {0: [Datapoint([3, 4])]}, [Centroid([3, 4])]),
        ("single_cluster_1d", {0: [Datapoint([1]), Datapoint([2]), Datapoint([6])]}, [Centroid([3])]),
        ("single_cluster_2d", {0: [Datapoint([0, 0]), Datapoint([2, 4])]}, [Centroid([1, 2])]),
        ("identical_points", {0: [Datapoint([5, 5]), Datapoint([5, 5]), Datapoint([5, 5])]}, [Centroid([5, 5])]),
        ("negative_values_cancel", {0: [Datapoint([-2, -4]), Datapoint([2, 4])]}, [Centroid([0, 0])]),
        ("non_integer_mean", {0: [Datapoint([0, 0]), Datapoint([0, 1]), Datapoint([1, 1])]}, [Centroid([1 / 3, 2 / 3])]),
        ("3d_line", {0: [Datapoint([1, 1, 1]), Datapoint([2, 2, 2]), Datapoint([3, 3, 3]), Datapoint([4, 4, 4])]},
         [Centroid([2.5, 2.5, 2.5])]),
        ("two_clusters_separated", {
            0: [Datapoint([0, 0]), Datapoint([0, 2]), Datapoint([2, 0]), Datapoint([2, 2])],
            1: [Datapoint([10, 10]), Datapoint([10, 12]), Datapoint([12, 10]), Datapoint([12, 12])],
        }, [Centroid([1, 1]), Centroid([11, 11])]),
        ("three_clusters_uneven_sizes", {
            0: [Datapoint([1, 1, 1]), Datapoint([2, 2, 2]), Datapoint([3, 3, 3]), Datapoint([4, 4, 4])],
            1: [Datapoint([10, 0, -10])],
            2: [Datapoint([0, 6, 0]), Datapoint([0, 0, 6])],
        }, [Centroid([2.5, 2.5, 2.5]), Centroid([10, 0, -10]), Centroid([0, 3, 3])]),
        ("outlier_pulls_mean", {0: [Datapoint([0]), Datapoint([0]), Datapoint([0]), Datapoint([12])]}, [Centroid([3])]),
    ])
    def test__reassign_centroids(self, _name, clusters, expected):
        new_centroids = _reassign_centroids(clusters)

        self.assertEqual(len(new_centroids), len(expected))

        for actual_centroid, expected_centroid in zip(new_centroids, expected):
            self.assertEqual(len(actual_centroid), len(expected_centroid))

            for actual, exp in zip(actual_centroid, expected_centroid):
                self.assertAlmostEqual(actual, exp, places=9)

    def test__reassign_centroids_does_not_mutate_clusters(self):
        clusters = {0: [Datapoint([0, 0]), Datapoint([2, 4])], 1: [Datapoint([10, 10])]}

        _reassign_centroids(clusters)

        self.assertEqual(clusters, {0: [Datapoint([0, 0]), Datapoint([2, 4])], 1: [Datapoint([10, 10])]})


class OptimizeTest(unittest.TestCase):
    """
    _optimize runs Lloyd's algorithm for a fixed k until the centroids stop moving.

    These tests check what any converged k-means result must satisfy, not how _optimize gets there:
      * the clusters partition the data, one cluster per centroid
      * every centroid is the mean of the points in its cluster
      * every point sits in the cluster of its nearest centroid
      * the converged inertia is no worse than the inertia of the starting centroids

    The starting centroids are stubbed so each run is deterministic.
    Every dataset already has min 0 and max 1 on each axis, so normalization inside _optimize leaves it unchanged.
    """

    TWO_BLOBS_1D = [[0.0], [0.1], [0.2], [0.8], [0.9], [1.0]]

    THREE_BLOBS_2D = [
        [0.0, 0.0], [0.1, 0.0], [0.0, 0.1],  # bottom-left
        [1.0, 0.0], [0.9, 0.0], [1.0, 0.1],  # bottom-right
        [0.5, 1.0], [0.4, 0.9], [0.6, 0.9],  # top-middle
    ]

    def tearDown(self):
        unstub()

    # ---- helpers: plain k-means math, independent of k_means.py ----

    @staticmethod
    def _run(rows, initial_centroids):
        when(k_means)._random_centroids(any(), any()).thenReturn([Centroid(list(c)) for c in initial_centroids])
        return _optimize(Data([Datapoint(list(r)) for r in rows]), len(initial_centroids))

    @staticmethod
    def _mean(points):
        return [sum(axis) / len(points) for axis in zip(*points)]

    @staticmethod
    def _nearest(point, centroids):
        distances = [math.dist(point, c) for c in centroids]
        return distances.index(min(distances))

    @classmethod
    def _inertia_for(cls, rows, centroids):
        return sum(math.dist(r, centroids[cls._nearest(r, centroids)]) for r in rows)

    def _assert_points_equal(self, actual, expected):
        self.assertEqual(len(actual), len(expected))

        for a, e in zip(actual, expected):
            self.assertEqual(len(a), len(e))

            for a_val, e_val in zip(a, e):
                self.assertAlmostEqual(a_val, e_val, places=9)

    def _assert_is_converged_k_means(self, rows, clusters, centroids, k):
        self.assertEqual(len(centroids), k)
        self.assertEqual(set(clusters.keys()), set(range(k)))

        # partition: every point appears exactly once across all clusters
        assigned = [list(p) for points in clusters.values() for p in points]
        self.assertEqual(sorted(assigned), sorted(rows))

        for key, points in clusters.items():
            centroid = list(centroids[key])

            # fixed point: each centroid is the mean of its own cluster
            self._assert_points_equal([centroid], [self._mean([list(p) for p in points])])

            # every point is closest to the centroid of the cluster it was put in
            for p in points:
                self.assertAlmostEqual(
                    math.dist(list(p), centroid),
                    min(math.dist(list(p), list(c)) for c in centroids),
                    places=9,
                )

    # ---- known answers ----

    @parameterized.expand([
        ("1d_starts_on_answer", TWO_BLOBS_1D, [[0.1], [0.9]],
         {0: [[0.0], [0.1], [0.2]], 1: [[0.8], [0.9], [1.0]]}, [[0.1], [0.9]]),
        # second start begins too far left and grabs 0.2; one iteration must hand it back
        ("1d_must_move_points_between_clusters", TWO_BLOBS_1D, [[0.05], [0.3]],
         {0: [[0.0], [0.1], [0.2]], 1: [[0.8], [0.9], [1.0]]}, [[0.1], [0.9]]),
        ("1d_starts_at_extremes", TWO_BLOBS_1D, [[0.0], [1.0]],
         {0: [[0.0], [0.1], [0.2]], 1: [[0.8], [0.9], [1.0]]}, [[0.1], [0.9]]),
        ("2d_three_blobs", THREE_BLOBS_2D, [[0.2, 0.2], [0.8, 0.2], [0.5, 0.6]],
         {0: THREE_BLOBS_2D[0:3], 1: THREE_BLOBS_2D[3:6], 2: THREE_BLOBS_2D[6:9]},
         [[1 / 30, 1 / 30], [29 / 30, 1 / 30], [0.5, 2.8 / 3]]),
    ])
    def test__optimize_finds_known_centroids(self, _name, rows, initial, expected_clusters, expected_centroids):
        clusters, centroids = self._run(rows, initial)

        self._assert_points_equal([list(c) for c in centroids], expected_centroids)

        for key, expected_points in expected_clusters.items():
            self.assertEqual(sorted(list(p) for p in clusters[key]), sorted(expected_points))

    def test__optimize_k_of_1_gives_mean_of_all_points(self):
        clusters, centroids = self._run(self.THREE_BLOBS_2D, [[0.9, 0.9]])

        self.assertEqual(len(clusters[0]), len(self.THREE_BLOBS_2D))
        self._assert_points_equal([list(centroids[0])], [self._mean(self.THREE_BLOBS_2D)])

    def test__optimize_k_equal_to_n_puts_each_point_in_its_own_cluster(self):
        rows = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]

        clusters, centroids = self._run(rows, [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9]])

        self.assertTrue(all(len(points) == 1 for points in clusters.values()))
        self.assertEqual(sorted(list(c) for c in centroids), sorted(rows))
        self.assertAlmostEqual(self._inertia_for(rows, [list(c) for c in centroids]), 0, places=9)

    # ---- properties that hold for any starting centroids ----

    @parameterized.expand([
        ("1d_k2", TWO_BLOBS_1D, [[0.0], [0.15]]),
        ("1d_k3_more_centroids_than_blobs", TWO_BLOBS_1D, [[0.0], [0.15], [1.0]]),
        ("2d_k2_left_right", THREE_BLOBS_2D, [[0.0, 0.5], [1.0, 0.5]]),
        ("2d_k2_top_bottom", THREE_BLOBS_2D, [[0.5, 0.0], [0.5, 1.0]]),
        ("2d_k3_bunched_start", THREE_BLOBS_2D, [[0.4, 0.4], [0.5, 0.5], [0.6, 0.6]]),
        ("2d_k4", THREE_BLOBS_2D, [[0.0, 0.0], [1.0, 0.0], [0.4, 1.0], [0.6, 1.0]]),
    ])
    def test__optimize_result_is_converged_k_means(self, _name, rows, initial):
        clusters, centroids = self._run(rows, initial)

        self._assert_is_converged_k_means(rows, clusters, centroids, len(initial))

    @parameterized.expand([
        ("1d_k2", TWO_BLOBS_1D, [[0.0], [0.15]]),
        ("2d_k2_top_bottom", THREE_BLOBS_2D, [[0.5, 0.0], [0.5, 1.0]]),
        ("2d_k3_bunched_start", THREE_BLOBS_2D, [[0.4, 0.4], [0.5, 0.5], [0.6, 0.6]]),
    ])
    def test__optimize_never_ends_worse_than_it_started(self, _name, rows, initial):
        starting_inertia = self._inertia_for(rows, initial)

        _clusters, centroids = self._run(rows, initial)

        self.assertLessEqual(self._inertia_for(rows, [list(c) for c in centroids]), starting_inertia + 1e-9)

    # ---- empty clusters ----

    def test__optimize_raises_when_a_cluster_ends_up_empty(self):
        # every point is nearer 0.0 or 1.0 than 0.5, so the middle centroid gets no points
        with self.assertRaises(EmptyClusterException):
            self._run(self.TWO_BLOBS_1D, [[0.0], [0.5], [1.0]])

    def test__optimize_raises_when_more_centroids_than_points(self):
        # 3 points can fill at most 3 clusters, so a 4th must be empty
        with self.assertRaises(EmptyClusterException):
            self._run([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.9, 0.9]])


class ClusterEmptyClusterTest(unittest.TestCase):
    """
    _cluster walks k = 1, 2, 3, ... and stops at the elbow.
    When _optimize hits an empty cluster for some k, _cluster retries that k with new random centroids.
    If every attempt for that k hits an empty cluster, k is treated as too large and _cluster returns the clusters for k - 1.

    _optimize and _total_inertia are stubbed so each k's outcome is chosen by the test.
    Inertia drops of 50% are far above the 7% elbow threshold, so the elbow never stops the walk on its own here.
    """

    ATTEMPTS_PER_K = 10

    K1 = ({0: ["k1"]}, ["k1 centroids"])
    K2 = ({0: ["k2"], 1: ["k2"]}, ["k2 centroids"])
    K3 = ({0: ["k3"], 1: ["k3"], 2: ["k3"]}, ["k3 centroids"])
    K4 = ({0: ["k4"], 1: ["k4"], 2: ["k4"], 3: ["k4"]}, ["k4 centroids"])

    def setUp(self):
        self.data = Data([Datapoint([0.0, 0.0]), Datapoint([1.0, 1.0])])

        for (clusters, _centroids), inertia in [(self.K1, 100), (self.K2, 50), (self.K3, 25), (self.K4, 12.5)]:
            when(k_means)._total_inertia(clusters, any()).thenReturn(inertia)

        when(k_means)._optimize(any(), 1).thenReturn(self.K1)

    def tearDown(self):
        unstub()

    def _fail_then_succeed(self, k, failures, result):
        stub = when(k_means)._optimize(any(), k)

        for _ in range(failures):
            stub = stub.thenRaise(EmptyClusterException())

        stub.thenReturn(result)

    def _always_fail(self, k):
        when(k_means)._optimize(any(), k).thenRaise(EmptyClusterException())

    def test__cluster_retries_k_after_an_empty_cluster(self):
        self._fail_then_succeed(2, 1, self.K2)
        self._always_fail(3)

        clusters = _cluster(self.data)

        self.assertEqual(clusters, self.K2[0])
        verify(k_means, times=2)._optimize(any(), 2)

    def test__cluster_succeeds_on_last_allowed_attempt(self):
        self._fail_then_succeed(2, self.ATTEMPTS_PER_K - 1, self.K2)
        self._always_fail(3)

        clusters = _cluster(self.data)

        self.assertEqual(clusters, self.K2[0])
        verify(k_means, times=self.ATTEMPTS_PER_K)._optimize(any(), 2)

    def test__cluster_falls_back_to_k_minus_1_when_every_attempt_is_empty(self):
        self._fail_then_succeed(2, 0, self.K2)
        self._fail_then_succeed(3, 0, self.K3)
        self._always_fail(4)

        clusters = _cluster(self.data)

        self.assertEqual(clusters, self.K3[0])

    def test__cluster_stops_retrying_after_attempt_limit(self):
        self._fail_then_succeed(2, 0, self.K2)
        self._always_fail(3)

        _cluster(self.data)

        verify(k_means, times=self.ATTEMPTS_PER_K)._optimize(any(), 3)

    def test__cluster_does_not_try_larger_k_after_falling_back(self):
        self._fail_then_succeed(2, 0, self.K2)
        self._always_fail(3)
        when(k_means)._optimize(any(), 4).thenReturn(self.K4)

        _cluster(self.data)

        verify(k_means, times=0)._optimize(any(), 4)

    def test__cluster_falls_back_to_k_of_1_when_k_of_2_always_empty(self):
        self._always_fail(2)

        clusters = _cluster(self.data)

        self.assertEqual(clusters, self.K1[0])

    def test__cluster_falls_back_when_previous_k_has_zero_inertia(self):
        # k = number of distinct points gives inertia 0, and the next k must then be empty.
        # The fallback has to come from the empty-cluster check, not the elbow math, because 0 / 0 is undefined.
        perfect_k2 = ({0: ["perfect k2"], 1: ["perfect k2"]}, ["perfect k2 centroids"])
        when(k_means)._total_inertia(perfect_k2[0], any()).thenReturn(0)
        self._fail_then_succeed(2, 0, perfect_k2)
        self._always_fail(3)

        clusters = _cluster(self.data)

        self.assertEqual(clusters, perfect_k2[0])

