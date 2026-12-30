import collections.abc
import inspect
import itertools
import logging
import typing

import attrs
import f16.autopilots as ap
import f16.simulation as sim
import numpy as np
import pandas as pd
import staliro as st
import typing_extensions

from . import model, optimizer

TIME_STEPS: typing.Final[frozenset[float]] = frozenset({1 / 30, 1 / 40, 1 / 50, 1 / 60})

_logger = logging.getLogger("mff.f16.simulation")


class SystemDict(typing_extensions.TypedDict, closed=True):
    vt: float
    alt: float
    phi: float
    theta: float
    psi: float


_SYSTEM_KEYS: typing.Final[set[str]] = set(inspect.get_annotations(SystemDict).keys())


def _is_system_dict(d: dict[str, float]) -> typing.TypeGuard[SystemDict]:
    return all(k in _SYSTEM_KEYS and isinstance(d[k], float) for k in d)


@attrs.define()
class Configuration(model.Task, optimizer.Task):
    """A simulation configuration.

    Args:
        time_step: The size of the time step to use for integration. Smaller is higher detail.
        dynamics: The dynamics model to use.
        integrator: The integration method to use

    Attributes:
        TMAX: Maximum simulation time
    """

    TMAX: typing.ClassVar[float] = 3.51

    sys: sim.ExtendedSimulator = attrs.field()

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Configuration):
            return NotImplemented

        if self.sys.step_size != other.sys.step_size:
            return self.sys.step_size > other.sys.step_size

        if self.sys.dynamics != other.sys.dynamics:
            return self.sys.dynamics < other.sys.dynamics

        return self.sys.integrator < other.sys.integrator

    def __hash__(self) -> int:
        return hash((self.sys.step_size, self.sys.dynamics, self.sys.integrator))

    def simulate(self, sys: dict[str, float], _sim: dict[str, float]) -> st.Trace[dict[str, float]]:
        """Run a F16 GCAS simulation with this configuration.

        Args:
            alt: The initial altitude of the aircraft
            vt: The initial velocity of aircraft

        Returns:
            A Pandas dataframe containing the aircraft state at each given integration step
        """

        if not _is_system_dict(sys):
            raise ValueError(f"Invalid system parameters {sys}")

        df = run(self, sys)

        return st.Trace({
            row["time"]: {"alt": row["position_altitude"]} for _, row in df.iterrows()
        })

    @classmethod
    def from_options(
        cls,
        integrator: sim.Integrator = sim.Integrator.RK45,
        dynamics: sim.DynamicsModel = sim.DynamicsModel.MORELLI,
        step_size: float = sim.DEFAULT_STEP,
    ) -> typing.Self:
        return cls(sim.ExtendedSimulator(integrator, dynamics, step_size=step_size))


def run(cfg: Configuration, system: SystemDict) -> pd.DataFrame:
    """Run a F16 GCAS simulation with this configuration.

    Args:
        alt: The initial altitude of the aircraft
        vt: The initial velocity of aircraft

    Returns:
        A Pandas DataFrame containing the aircraft state at each given integration step
    """

    # Initial Attitude
    # alt = 2330
    # vt = 540

    res = cfg.sys.simulate(
        ap=ap.GCAS(init_mode="roll"),
        x0={
            "air_speed": system["vt"],
            "angle_attack": np.deg2rad(2.1215),  # Trim Angle of Attack (rad)
            "angle_sideslip": 0.0,
            "angle_roll": system["phi"],
            "angle_pitch": system["theta"],
            "angle_yaw": system["psi"],
            "rate_roll": 0.0,
            "rate_pitch": 0.0,
            "rate_yaw": 0.0,
            "position_north": 0.0,
            "position_east": 0.0,
            "position_altitude": system["alt"],
            "power": 9,  # engine power level (0-10)
        },
        t_max=cfg.TMAX,
    )

    return res.as_dataframe()


def configurations() -> collections.abc.Iterable[Configuration]:
    """Set of all simulation configurations."""

    for tstep, backend in itertools.product(TIME_STEPS, sim.DynamicsModel):
        yield Configuration(sim.ExtendedSimulator(sim.Integrator.RK45, backend, step_size=tstep))
