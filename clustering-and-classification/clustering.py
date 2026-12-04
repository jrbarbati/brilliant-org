from pprint import pprint
from typing import Dict, List

import sklearn

import k_means


def verify(clusters: Dict[int, List[k_means.Datapoint]], data: List, targets: List) -> None:
    for datum, target in zip(data, targets):



def cluster_wine():
    wine_data_set = sklearn.datasets.load_wine()

    clusters = k_means.cluster(wine_data_set.data.tolist())
    targets = wine_data_set.target.tolist()

    pprint(clusters)
    print(len(clusters))
    print(targets)


def main():
    cluster_wine()


if __name__ == "__main__":
    main()
