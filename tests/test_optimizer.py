import pytest

from mff_demo_f16 import optimizer


def test_uniform_allocation() -> None:
    budgets = optimizer.allocate_budget(budget=100, groups=5, method="uniform")
    assert budgets == [20, 20, 20, 20, 20]


def test_linear_allocation() -> None:
    budgets = optimizer.allocate_budget(budget=100, groups=4, method="linear")
    assert budgets == [40, 30, 20, 10]


def test_quadratic_allocation() -> None:
    budgets = optimizer.allocate_budget(budget=84, groups=3, method="geometric")
    assert budgets == [64, 16, 4]


def test_bad_allocation() -> None:
    with pytest.raises(ValueError):
        optimizer.allocate_budget(budget=100, groups=5, method="wrong")  # pyrefly: ignore[bad-argument-type]
