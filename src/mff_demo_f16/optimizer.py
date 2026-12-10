from collections.abc import Iterable
from enum import IntEnum
from logging import getLogger
from math import ceil
from typing import Any, Protocol, Self, override

from attrs import define, field, frozen
from numpy import array, cov, float64, int32, vstack
from numpy import random as rand
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from staliro import optimizers
from staliro.signals import Interval

type Rng = rand.Generator

_logger = getLogger(__name__)


class Task(Protocol):
    def __lt__(self, other: object, /) -> bool: ...


@frozen()
class Sample[T](optimizers.Sample):
    class Type(IntEnum):
        UNIFORM = 1
        NORMAL = 2

    task: T
    type: Type


type ObjFunc[T] = optimizers.ObjFunc[float, Sample[T]]


@define()
class Centroid:
    means: NDArray[float64]
    variances: NDArray[float64]

    def __attrs_post_init__(self) -> None:
        assert self.means.ndim == 1
        assert self.variances.ndim == 2
        assert self.variances.shape[0] == self.means.shape[0]
        assert self.variances.shape[1] == self.means.shape[0]

    @classmethod
    def from_cluster(cls, cluster: NDArray[float64]) -> Self:
        assert cluster.ndim == 2
        return cls(
            means=cluster.mean(axis=0),
            variances=cov(cluster, rowvar=False)
        )


@define()
class Iteration[T]:
    samples: list[Sample[T]] = field(converter=list)
    costs: list[float] = field(converter=list)
    clusters: list[Centroid] = field(converter=list)


@define()
class Result[T]:
    iterations: list[Iteration[T]] = field()


def cluster(rng: Rng, samples: Iterable[Sample[Any]]) -> list[Centroid]:
    samples = list(samples)

    if len(samples) == 0:
        return []

    x = array([s.values for s in samples])
    scores = []

    for n_clusters in range(2, 11):
        seed = rng.integers(0, 2**32 - 1).item()
        clusterer = KMeans(n_clusters=n_clusters, random_state=seed)
        labels: NDArray[int32] = clusterer.fit_predict(x)
        silhouette_avg: float = silhouette_score(x, labels)
        scores.append((n_clusters, labels, silhouette_avg))

    n_clusters, labels, _ = max(scores, key=lambda s: s[2])
    clusters = [x[labels == n] for n in range(n_clusters)]

    return [Centroid.from_cluster(c) for c in clusters]



def uniform(rng: rand.Generator, intervals: Iterable[Interval], *, n: int) -> NDArray[float64]:
    bounds = array([[i.start, i.end] for i in intervals])
    return rng.uniform(low=bounds[:, 0], high=bounds[:, 1], size=(n, bounds.shape[0]))


def normal(rng: rand.Generator, clusters: Iterable[Centroid], *, n: int) -> NDArray[float64]:
    if n == 0:
        return array([])

    clusters = list(clusters)
    choices: list[Centroid] = [clusters[idx] for idx in rng.choice(len(clusters), n, replace=True)]

    return vstack([
        rng.normal(cluster.means, cluster.variances, size=n) for cluster in choices
    ])


class Optimizer[T: Task](optimizers.Optimizer[float, Result[T], Sample[T]]):
    def __init__(self, tasks: Iterable[T], *, n_initial: int = 100, budget: int = 100):
        self.tasks = set(tasks)
        self.n_initial = n_initial
        self.budgets = len(self.tasks)

    @override
    def optimize(self, func: ObjFunc[T], params: optimizers.Optimizer.Params) -> Result[T]:
        rng = rand.default_rng(params.seed)
        ordered_tasks = enumerate(sorted(self.tasks))
        _, task = next(ordered_tasks)  # Lowest fidelity task
        values = uniform(rng, params.input_bounds, n=self.n_initial)
        samples = [Sample(row, task, Sample.Type.UNIFORM) for row in values]
        costs = func.eval_samples(samples)
        falsifications = (s for s, c in zip(samples, costs, strict=True) if c < 0)
        iters = [Iteration(samples, costs, cluster(rng, falsifications))]

        for i, task in ordered_tasks:
            prev = iters[-1]
            n_samples = i
            n_normal = ceil(n_samples / 2) if len(prev.clusters) > 0 else 0
            n_uniform = n_samples - n_normal

            samples_normal = [
                Sample(s, task, Sample.Type.NORMAL) for s in normal(rng, prev.clusters, n=n_normal)
            ]
            samples_uniform = [
                Sample(s, task, Sample.Type.UNIFORM)
                for s in uniform(rng, params.input_bounds, n=n_uniform)
            ]
            samples = [*samples_normal, *samples_uniform]
            costs = func.eval_samples(samples)
            falsifications = (s for s, c in zip(samples, costs, strict=True) if c < 0)

            iters.append(Iteration(samples, costs, cluster(rng, falsifications)))

        return Result(iters)
