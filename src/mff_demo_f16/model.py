from collections.abc import Iterable
from typing import Protocol

from staliro import Result, models

from .optimizer import Sample

type State = dict[str, float]
type Trace = models.Trace[State]


class Task(Protocol):
    def simulate(self, system: dict[str, float], simulator: dict[str, float], /) -> Trace: ...


class Model[T: Task](models.Model[State, None, Sample[T]]):
    def __init__(self, system_vars: Iterable[str]):
        self.system_vars = set(system_vars)

    def simulate(self, inputs: models.Inputs[Sample[T]]) -> Result[Trace, None]:
        system = {name: value for name, value in inputs.static.items() if name in self.system_vars}
        simulator = {name: value for name, value in inputs.static.items() if name not in system}
        trace = inputs.sample.task.simulate(system, simulator)

        return Result(trace, None)
