from collections.abc import Iterable
from enum import IntEnum
from logging import getLogger
from math import ceil, floor
from typing import Any, Literal, Protocol, Self, cast, override
from uuid import UUID, uuid4

from attrs import define, field, frozen
from numpy import array, cov, eye, float64, vstack
from numpy import random as rand
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from staliro import optimizers
from staliro.signals import Interval
from sympy import Eq, Expr, Symbol, solveset
from sympy.sets import FiniteSet

type Rng = rand.Generator
type Allocation = Literal["uniform", "linear", "geometric"]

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
    uuid: UUID = field(factory=uuid4, init=False)

    @classmethod
    def uniform(cls, values: optimizers.SampleLike, task: T) -> Self:
        """Construct a sample with the given values and tasks with type set to uniform."""

        return cls(values, task, Sample.Type.UNIFORM)

    @classmethod
    def normal(cls, values: optimizers.SampleLike, task: T) -> Self:
        """Construct a sample with the given values and task with type set to normal."""

        return cls(values, task, Sample.Type.NORMAL)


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

        single_point = cluster.shape[0] == 1
        means = cluster[0] if single_point else cluster.mean(axis=0)
        variances = eye(cluster.shape[1]) if single_point else cov(cluster, rowvar=False)

        return cls(means, variances)


@define()
class Iteration[T]:
    samples: list[Sample[T]] = field(converter=list)
    costs: list[float] = field(converter=list)
    clusters: list[Centroid] = field(converter=list)


@define()
class Result[T]:
    iterations: list[Iteration[T]] = field()


def cluster(rng: Rng, samples: Iterable[Sample[Any]], *, max_clusters: int = 10) -> list[Centroid]:
    samples = list(samples)
    max_clusters = min(len(samples) - 1, max_clusters)  # Ensure that number of clusters < number of samples

    if len(samples) == 0:
        return []

    x = array([s.values for s in samples])
    scores = []

    for n_clusters in range(2, max_clusters + 1):
        seed = rng.integers(0, 2**32 - 1).item()
        clusterer = KMeans(n_clusters=n_clusters, random_state=seed)
        labels = clusterer.fit_predict(x)
        silhouette_avg = float(silhouette_score(x, labels))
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

    # TODO: maybe bias the selection
    # Option 1: Give more weight to clusters with more negative means
    # Option 2: Weight by cluster density (exploration/exploitation)
    choices: list[Centroid] = [clusters[idx] for idx in rng.choice(len(clusters), n, replace=True)]
    samples = [rng.multivariate_normal(cluster.means, cluster.variances) for cluster in choices]

    return vstack(samples)


def _allocate_uniform(budget: int, groups: int) -> list[int]:
    if budget % groups != 0:
        _logger.warning("Budget %d is not uniformly divisible amongst tasks %d", budget, groups)

    return [budget // groups] * groups


def _allocate_linear(budget: int, groups: int) -> list[int]:
    x = sum(range(1, groups + 1))

    if budget % x != 0:
        _logger.warning("Budget %d is not linearly divisible amongst tasks %d", budget, groups)

    y = budget / x
    return [floor((groups - i) * y) for i in range(groups)]


def _solve_ratio(budget: int, groups: int) -> float:
    r = Symbol("r")
    m = groups + 1
    eq = Eq((r - r ** m) / (1 - r), budget)  # pyrefly: ignore[unsupported-operation]
    solution_set = cast(FiniteSet, solveset(eq, r))
    solutions = cast(list[Expr], list(solution_set))

    for solution in solutions:
        try:
            value = float(solution)
        except TypeError:
            value = complex(solution)

        if isinstance(value, float) and value > 0:
            return value

    raise RuntimeError("Could not find positive solution")


def _allocate_geometric(budget: int, groups: int) -> list[int]:
    ratio = _solve_ratio(budget, groups)
    return [floor(ratio**(groups - i)) for i in range(groups)]


def allocate_budget(budget: int, groups: int, method: Allocation) -> list[int]:
    match method:
        case "uniform":
            return _allocate_uniform(budget, groups)
        case "linear":
            return _allocate_linear(budget, groups)
        case "geometric":
            return _allocate_geometric(budget, groups)
        case _:
            raise ValueError(f"Unknown allocation method {method}")


class Optimizer[T: Task](optimizers.Optimizer[float, Result[T], Sample[T]]):
    def __init__(
        self,
        tasks: Iterable[T],
        *,
        n_initial: int = 100,
        budget: int = 100,
        budget_allocation: Allocation = "uniform",
        sample_ratio: float = 0.5,
        max_clusters: int = 10,
    ):
        self.tasks = set(tasks)
        self.n_initial = n_initial
        self.sample_ratio = sample_ratio
        self.max_clusters = max_clusters

        # 1 fewer tasks since the lowest-fidelity task is used for initial sampling
        self.budgets = allocate_budget(budget, len(self.tasks) - 1, budget_allocation)

        _logger.info("Initialized optimizer with %d tasks", len(self.tasks))
        _logger.info(
            "Task sample budgets: [%d, %s]", n_initial, ", ".join(str(b) for b in self.budgets)
        )

    @override
    def optimize(self, func: ObjFunc[T], params: optimizers.Optimizer.Params) -> Result[T]:
        rng = rand.default_rng(params.seed)
        ordered_tasks = sorted(self.tasks)
        task = ordered_tasks.pop(0)  # Lowest fidelity task
        values = uniform(rng, params.input_bounds, n=self.n_initial)
        samples = [Sample.uniform(row, task) for row in values]
        costs = func.eval_samples(samples)
        falsifications = (s for s, c in zip(samples, costs, strict=True) if c < 0)
        centroids = cluster(rng, falsifications, max_clusters=self.max_clusters)
        iters = [Iteration(samples, costs, centroids)]

        for task_budget, task in zip(self.budgets, ordered_tasks, strict=True):
            prev = iters[-1]
            normal_budget = ceil(task_budget * self.sample_ratio) if len(prev.clusters) > 0 else 0
            samples_normal = [
                Sample.normal(s, task) for s in normal(rng, prev.clusters, n=normal_budget)
            ]

            uniform_budget = task_budget - normal_budget
            samples_uniform = [
                Sample.uniform(s, task) for s in uniform(rng, params.input_bounds, n=uniform_budget)
            ]

            samples = [*samples_uniform, *samples_normal]
            costs = func.eval_samples(samples)
            falsifications = (s for s, c in zip(samples, costs, strict=True) if c < 0)
            centroids = cluster(rng, falsifications, max_clusters=self.max_clusters)

            iters.append(Iteration(samples, costs, centroids))

        return Result(iters)
