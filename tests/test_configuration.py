import random

from f16.simulation import DynamicsModel

from mff_demo_f16.simulation import Configuration


def test_comparison() -> None:
    stevens = Configuration.from_options(dynamics=DynamicsModel.STEVENS, step_size=1/30)
    morelli = Configuration.from_options(dynamics=DynamicsModel.MORELLI, step_size=1/30)
    stevens2 = Configuration.from_options(dynamics=DynamicsModel.STEVENS, step_size=1/40)

    # Ensure comparisons
    assert stevens < morelli
    assert morelli > stevens
    assert stevens < stevens2
    assert morelli < stevens2

    # Ensure stable ordering
    # If ordering is unstable, then minimum value is dependent on argument position
    assert min(stevens, morelli) == min(morelli, stevens)
    assert min(stevens, stevens2) == min(stevens2, stevens)
    assert min(morelli, stevens2) == min(stevens2, morelli)


def test_ordering() -> None:
    expected = [
        Configuration.from_options(dynamics=DynamicsModel.STEVENS, step_size=1/30),
        Configuration.from_options(dynamics=DynamicsModel.MORELLI, step_size=1/30),
        Configuration.from_options(dynamics=DynamicsModel.STEVENS, step_size=1/40),
    ]

    actual = list(expected)
    random.shuffle(actual)

    assert sorted(actual) == expected
