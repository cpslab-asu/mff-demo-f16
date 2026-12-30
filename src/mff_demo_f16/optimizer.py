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

_logger = getLogger("mff.f16.optimizer")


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


def cluster(rng: Rng, samples: list[Sample[Any]], *, max_clusters: int = 10) -> list[Centroid]:
    # Ensure that number of clusters < number of samples
    max_clusters = min(len(samples) - 1, max_clusters)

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
    eq = Eq((r - r**m) / (1 - r), budget)  # pyrefly: ignore[unsupported-operation]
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
    return [floor(ratio ** (groups - i)) for i in range(groups)]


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


type _Samples[T] = Iterable[Sample[T]]
type _Costs = Iterable[float]
type _Clusters = Iterable[Centroid]


@define()
class Iteration[T]:
    task: T
    samples: NDArray[float64] = field()
    costs: NDArray[float64] = field()
    clusters: list[Centroid] = field(converter=list)

    def __attrs_post_init__(self) -> None:
        assert self.samples.ndim == 2
        assert self.costs.ndim == 1
        assert self.costs.shape[0] == self.samples.shape[0]

    @property
    def falsification_rate(self) -> float:
        return (self.costs[self.costs < 0].size) / self.costs.size

    @classmethod
    def from_data(cls, samples: _Samples[T], costs: _Costs, clusters: _Clusters) -> Self:
        samples = list(samples)
        task = samples[0].task

        for sample in samples[1:]:
            if sample.task != task:
                raise ValueError(f"Sample evaluated with Task {sample.task}, expected Task {task}")

        return cls(
            task=task,
            samples=array([sample.values for sample in samples], dtype=float64),
            costs=array(costs, dtype=float64),
            clusters=list(clusters),
        )


@define()
class Result[T]:
    iterations: list[Iteration[T]] = field()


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

    @override
    def optimize(self, func: ObjFunc[T], params: optimizers.Optimizer.Params) -> Result[T]:
        _logger.info("Beginning optimization with %d tasks", len(self.tasks))
        _logger.info(
            "Task budgets: [%d,%s]", self.n_initial, ",".join(str(b) for b in self.budgets)
        )

        # Seed RNG for repeatability
        rng = rand.default_rng(params.seed)
        # Order tasks by fidelity. The expectation is that if T1 is < T2 then T1 is lower fidelity
        ordered_tasks = sorted(self.tasks)
        # Extract the lowest fidelity task fr
        task = ordered_tasks.pop(0)  # Lowest fidelity task
        # Perform initial space-filling sampling
        values = uniform(rng, params.input_bounds, n=self.n_initial)
        # Tag samples with task for evaluation
        samples = [Sample.uniform(row, task) for row in values]
        # Evaluate samples into robustness values
        costs = func.eval_samples(samples)
        # Extract falsifications from set of evaluations
        falsifications = [s for s, c in zip(samples, costs, strict=True) if c < 0]
        # Determine falsification regions using K-Means clustering
        centroids = cluster(rng, falsifications, max_clusters=self.max_clusters)
        # Create initial iteration
        iters = [Iteration.from_data(samples, costs, centroids)]

        for task_budget, task in zip(self.budgets, ordered_tasks, strict=True):
            # Extract previous iteration
            prev = iters[-1]

            # Allocate exploitation budget. If no falsifications were found, then the previous
            # iteration will contain no clusters.
            normal_budget = ceil(task_budget * self.sample_ratio) if len(prev.clusters) > 0 else 0
            # Generate exploitation samples by sampling clusters using multivariate Gaussian
            samples_normal = [
                Sample.normal(s, task) for s in normal(rng, prev.clusters, n=normal_budget)
            ]

            # Allocate exploration budget. If no falsifications were found in the previous
            # iteration, then all the budget for this iteration is allocated to exploration.
            uniform_budget = task_budget - normal_budget
            # Generate exploration samples through space-filling sampling
            samples_uniform = [
                Sample.uniform(s, task) for s in uniform(rng, params.input_bounds, n=uniform_budget)
            ]

            # Combine samples
            samples = [*samples_uniform, *samples_normal]
            # Evaluate samples into robustness values
            costs = func.eval_samples(samples)
            # Extract falsifications from evaluated samples
            falsifications = [s for s, c in zip(samples, costs, strict=True) if c < 0]
            # Compute new falsification regions using K-Means clustering
            centroids = cluster(rng, falsifications, max_clusters=self.max_clusters)

            # Insert iteration into result data
            iters.append(Iteration.from_data(samples, costs, centroids))

        return Result(iters)
