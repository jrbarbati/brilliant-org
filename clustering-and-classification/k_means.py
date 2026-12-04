import random
from typing import List, Dict, Tuple, Iterator


class EmptyClusterException(Exception):
    pass


class Point:
    def __init__(self, values: List[float | int]) -> None:
        self.values = values

    def distance_to(self, other: Point) -> int:
        return sum([(p - c) ** 2 for p, c in zip(self, other)]) ** 0.5

    def __getitem__(self, idx: int) -> float | int:
        return self.values[idx]

    def __setitem__(self, idx: int, value: float | int) -> None:
        self.values[idx] = value

    def __iter__(self) -> Iterator[float | int]:
        return iter(self.values)

    def __len__(self) -> int:
        return len(self.values)

    def __eq__(self, value: object) -> bool:
        return self.values == value

    def __repr__(self) -> str:
        return str(self.values)

    def __str__(self) -> str:
        return str(self.values)


class Centroid(Point):
    def __init__(self, values: List[float | int]) -> None:
        super().__init__(values)
        self.cluster_id = -1


class Datapoint(Point):
    def __init__(self, values: List[float | int]) -> None:
        super().__init__(values)
        self.originals = list(values)
        self.cluster_id = -1

    def __repr__(self) -> str:
        return str(self.originals)

    def __str__(self) -> str:
        return str(self.originals)


class Data:
    def __init__(self, datapoints: List[Datapoint]) -> None:
        self.datapoints = datapoints
        self.normalized = False

    def normalize(self) -> List[Datapoint]:
        if self.normalized:
            return self.datapoints

        self.normalized = True
        self._normalize(self.datapoints)
        return self.datapoints

    @staticmethod
    def _find(data: List[Datapoint], op) -> List[Datapoint]:
        result = []

        for datum in data:
            for i, value in enumerate(datum):
                if len(result) < i + 1:
                    result.append(value)

                result[i] = op(value, result[i])

        return result

    @staticmethod
    def _perform(data: List[Datapoint], modifier, op) -> List[Datapoint]:
        modified = modifier(data)

        for datum in data:
            for i, value in enumerate(datum):
                if len(modified) < i + 1:
                    raise Exception("Invalid data.")

                datum[i] = op(value, modified[i])

        return data

    @staticmethod
    def _find_minimums(data: List[Datapoint]) -> List[Datapoint]:
        return Data._find(data, min)

    @staticmethod
    def _find_maximums(data: List[Datapoint]) -> List[Datapoint]:
        return Data._find(data, max)

    @staticmethod
    def _subtract_mins(data: List[Datapoint]) -> List[Datapoint]:
        return Data._perform(data, Data._find_minimums, lambda a, b: a - b)

    @staticmethod
    def _divide_maxes(data: List[Datapoint]) -> List[Datapoint]:
        return Data._perform(data, Data._find_maximums, lambda a, b: a / b)

    @staticmethod
    def _normalize(data: List[Datapoint]) -> None:
        """
        Normalizes the data by applying min-max scaling
        Subtract all data in one axis by the smallest in that axis then divide by the largest in that axis (post-subtraction)
        """
        Data._divide_maxes(Data._subtract_mins(data))


def _inertia(single_cluster: List[Datapoint], centroid: Centroid) -> float | int:
    """
    Calculates the precision of a particular k-means iteration
    inertia = sum of squared distance between center and each datapoint in cluster
    lower inertia = more precision
    """
    return sum([datapoint.distance_to(centroid) for datapoint in single_cluster])


def _total_inertia(clustered_data: Dict[int, List[Datapoint]], centroids: List[Centroid]) -> float | int:
    """
    Calculates the total inertia of a particular k-means iteration
    lower total inertia = better overall clustering
    """
    return sum([_inertia(clustered_data[c_key], centroids[c_key]) for c_key in clustered_data])


def _cluster_for_centroids(normalized_data: List[Datapoint], centroids: List[Centroid]) -> List[Datapoint]:
    """
    New centroids sent in - need to re-cluster the normalized data
    :param normalized_data:
    :param centroids:
    :return: new clusters based on the new centroids
    """
    for datapoint in normalized_data:
        min_index = -1
        min_ = float('inf')

        for i, centroid in enumerate(centroids):
            d = datapoint.distance_to(centroid)

            if d < min_:
                min_index = i
                min_ = d

        datapoint.cluster_id = min_index

    return normalized_data


def _reassign_centroids(clusters: Dict[int, List[Datapoint]]) -> List[Centroid]:
    centroids = []

    for c_key, c in clusters.items():
        if len(c) <= 0:
            raise EmptyClusterException

        centroid = Centroid([0.0] * len(c[0]))

        for datapoint in c:
            for i in range(len(datapoint)):
                centroid[i] += datapoint[i]

        centroid.values = [val / len(c) for val in centroid]
        centroids.append(centroid)

    return centroids


def _optimize(data: Data, k: int) -> Tuple[List[Datapoint], List[Centroid]]:
    """
    Finds the minimum of a function of the data
    k-means: function is the total inertia
    This optimizes the centroids each for each k-means iteration

    :return: Tuple where first element is the clusters based on the final centroids found and the second element is the
    final centroids
    """
    centroids = _random_centroids(data.normalize(), k)
    clusters = _cluster_for_centroids(data.normalize(), centroids)

    while True:
        old_centroids = centroids
        centroids = _reassign_centroids(clusters)

        if old_centroids == centroids:
            # Centroids converged done with optimization
            break

        clusters = _cluster_for_centroids(data.normalize(), centroids)

    return clusters, centroids


def _random_centroids(normalized_data: List[Datapoint], k: int) -> List[Centroid]:
    """Selects k numbers of centroids from which to start the k-means algorithm."""
    return [
        Centroid([random.random() for _ in range(len(normalized_data[0]))])
        for _ in range(k)
    ]


def _cluster(data: Data, ) -> List[Datapoint]:
    """
    Decides which k is best for the data

    Decision - elbow of the graph made by the inertia of 0 <= k <= n
    Graph looks like an exponential decaying function where the y-axis is the inertia and the x-axis is k
    Generally, more clusters = lower inertia.
    The decay slows as k increases

    :return: k
    """
    k = 2
    data.normalize()

    clustered_data, centroids = _optimize(data, 1)
    total_inertia = _total_inertia(clustered_data, centroids)

    while True:
        retries = 10
        old_inertia = total_inertia
        old_clusters, old_centroids = clustered_data, centroids

        while retries > 0:
            try:
                clustered_data, centroids = _optimize(data, k)
                total_inertia = _total_inertia(clustered_data, centroids)
                break
            except EmptyClusterException:
                retries -= 1

        if retries == 0:
            return old_clusters

        if (old_inertia - total_inertia) / old_inertia < 0.07:
            break

        k += 1

    return old_clusters


def cluster(data: List) -> List[Datapoint]:
    return _cluster(Data([Datapoint(datapoint) for datapoint in data]))
