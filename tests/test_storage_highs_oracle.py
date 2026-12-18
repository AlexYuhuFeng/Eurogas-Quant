"""HiGHS storage dispatch against an independent MILP oracle and the grid DP.

Review 2026-12-03, finding 1 and test 1: with efficiencies below one and a negative price the
HiGHS LP injected and withdrew in the same period and reported the gas burnt in the losses as
income (+150 where the grid DP said 0). The first three tests are the oracle cases of the
research branch (``research/highs-storage-oracle``, commit 009a0d0), ported from SciPy to
``highspy`` (``tests/support/storage_oracle.py``); the rest add zero and negative prices, a
full and an empty store, ratchets and a seeded sweep. All fixtures are invented values.
"""

from __future__ import annotations

import random
from dataclasses import replace

import pytest

pytest.importorskip("highspy")

from eurogas_quant.optimization import storage as storage_module  # noqa: E402
from eurogas_quant.optimization.storage import (  # noqa: E402
    StorageFacility,
    StoragePeriod,
    StorageRatchetSegment,
    cycling_price_threshold,
    optimize_storage_dispatch,
)
from tests.support.storage_oracle import solve_storage_oracle  # noqa: E402

FACILITY = StorageFacility(0, 0, 800, 3, 3, terminal_inventory_mwh=6)
PERIODS = [StoragePeriod("day1", 20), StoragePeriod("day2", 30)]

#: Money agreement between the product and the oracle (GBP): both are exact HiGHS solves.
OBJECTIVE_TOL = 1e-6
#: A period counts as moving in a direction above this volume (MWh).
MOVE_TOL = 1e-7


def _periods(prices: list[float]) -> list[StoragePeriod]:
    return [StoragePeriod(f"p{i:02d}", float(price)) for i, price in enumerate(prices)]


def _assert_one_direction(result) -> None:
    for step in result.decisions:
        assert not (step.injection_mwh > MOVE_TOL and step.withdrawal_mwh > MOVE_TOL), step


def _assert_matches_oracle(facility: StorageFacility, periods: list[StoragePeriod]):
    result = optimize_storage_dispatch(facility, periods, solver="highs")
    oracle = solve_storage_oracle(facility, periods)
    assert result.status == oracle.status
    if oracle.status == "optimal":
        assert result.objective_value_gbp == pytest.approx(oracle.objective_gbp, abs=OBJECTIVE_TOL)
        _assert_one_direction(result)
        assert len(result.shadow_prices_gbp_mwh) == len(periods)
    return result, oracle


# --- Oracle cases from research/highs-storage-oracle (009a0d0) ------------------------------


def test_continuous_inventory_recovers_feasible_irregular_dispatch() -> None:
    # Issue #63: the default grid DP step cannot hold 3 MWh moves on an 800 MWh range.
    assert optimize_storage_dispatch(FACILITY, PERIODS, solver="dp").status == "infeasible"
    finer_grid = optimize_storage_dispatch(FACILITY, PERIODS, solver="dp", inventory_step_mwh=1)
    result, oracle = _assert_matches_oracle(FACILITY, PERIODS)
    assert result.status == "optimal"
    assert [d.injection_mwh for d in result.decisions] == pytest.approx([3, 3])
    assert [d.withdrawal_mwh for d in result.decisions] == pytest.approx([0, 0])
    assert [d.ending_inventory_mwh for d in result.decisions] == pytest.approx([3, 6])
    assert oracle.inventory_mwh == pytest.approx((3, 6))
    assert result.objective_value_gbp == pytest.approx(-150)
    assert result.objective_value_gbp == pytest.approx(finer_grid.objective_value_gbp)


def test_true_infeasibility() -> None:
    facility = replace(FACILITY, terminal_inventory_mwh=7)
    result, oracle = _assert_matches_oracle(facility, PERIODS)
    assert result.status == oracle.status == "infeasible"
    assert result.warnings == ("TERMINAL_INVENTORY_UNREACHABLE",)
    # No plan, so no objective or ending inventory in either engine (audit EN-13).
    dp = optimize_storage_dispatch(facility, PERIODS, solver="dp")
    for unsolved in (result, dp):
        assert unsolved.status == "infeasible"
        assert unsolved.objective_value_gbp is None
        assert unsolved.terminal_inventory_mwh is None


def test_no_simultaneous_cycling_at_negative_price() -> None:
    # Reproduction on main: HiGHS optimal +150, injecting 2.0 and withdrawing 0.5 at once.
    facility = StorageFacility(2, 0, 8, 2, 2, 0.5, 0.5, terminal_inventory_mwh=2)
    periods = [StoragePeriod("negative", -100)]
    result, oracle = _assert_matches_oracle(facility, periods)
    step = result.decisions[0]
    assert (step.injection_mwh, step.withdrawal_mwh, step.ending_inventory_mwh) == pytest.approx(
        (0, 0, 2)
    )
    assert result.objective_value_gbp == pytest.approx(0)
    assert oracle.objective_gbp == pytest.approx(0)
    dp = optimize_storage_dispatch(facility, periods, solver="dp")
    assert dp.objective_value_gbp == pytest.approx(result.objective_value_gbp)
    assert result.solver_backend == "highs_milp"


# --- Cases the brief adds: zero and negative prices, full and empty store, ratchets ---------


LOSSY = StorageFacility(
    initial_inventory_mwh=50,
    minimum_inventory_mwh=0,
    maximum_inventory_mwh=100,
    maximum_injection_mwh=20,
    maximum_withdrawal_mwh=25,
    injection_efficiency=0.95,
    withdrawal_efficiency=0.97,
    injection_cost_gbp_mwh=0.4,
    withdrawal_cost_gbp_mwh=0.3,
)
RATCHETS = (
    StorageRatchetSegment(0, 20, 10),
    StorageRatchetSegment(50, 20, 25),
    StorageRatchetSegment(100, 8, 25),
)


@pytest.mark.parametrize(
    ("label", "facility", "prices"),
    [
        ("zero prices", LOSSY, [0, 0, 0, 0]),
        ("zero then positive", LOSSY, [0, 0, 12, 15]),
        ("deeply negative", LOSSY, [-80, -60, -40, -20]),
        ("negative then positive", LOSSY, [-30, -5, 10, 25, 40, 15]),
        ("full store, negative", replace(LOSSY, initial_inventory_mwh=100), [-50, -50, 20]),
        ("empty store, negative", replace(LOSSY, initial_inventory_mwh=0), [-50, -50, 20]),
        (
            "full store, must end empty",
            replace(LOSSY, initial_inventory_mwh=100, terminal_inventory_mwh=0),
            [-10, 5, 30, 35, 40],
        ),
        (
            "empty store, must end full",
            replace(LOSSY, initial_inventory_mwh=0, terminal_inventory_mwh=100),
            [-20, -10, 0, 5, 8, 10, 12],
        ),
        (
            "ratchets, negative",
            replace(LOSSY, ratchet_segments=RATCHETS),
            [-40, -20, 5, 30, 45, -15],
        ),
        (
            "ratchets, full store",
            replace(LOSSY, initial_inventory_mwh=100, ratchet_segments=RATCHETS),
            [-25, 10, 50, 50],
        ),
        (
            "lossless, negative",
            replace(LOSSY, injection_efficiency=1.0, withdrawal_efficiency=1.0),
            [-40, -20, 30],
        ),
    ],
)
def test_dispatch_matches_oracle(label: str, facility: StorageFacility, prices) -> None:
    result, oracle = _assert_matches_oracle(facility, _periods(prices))
    assert result.status == "optimal", label
    # Inventory stays in range and follows the balance the facility states.
    inventory = facility.initial_inventory_mwh
    for step in result.decisions:
        inventory += (
            facility.injection_efficiency * step.injection_mwh
            - step.withdrawal_mwh / facility.withdrawal_efficiency
        )
        assert step.ending_inventory_mwh == pytest.approx(inventory, abs=1e-6)
        assert facility.minimum_inventory_mwh - 1e-6 <= inventory
        assert inventory <= facility.maximum_inventory_mwh + 1e-6


def test_seeded_sweep_matches_oracle() -> None:
    rng = random.Random(20261203)
    for _case in range(40):
        capacity = rng.choice([10.0, 100.0, 1_000.0])
        facility = StorageFacility(
            initial_inventory_mwh=round(rng.uniform(0, capacity), 3),
            minimum_inventory_mwh=0.0,
            maximum_inventory_mwh=capacity,
            maximum_injection_mwh=round(capacity * rng.uniform(0.05, 0.4), 3),
            maximum_withdrawal_mwh=round(capacity * rng.uniform(0.05, 0.4), 3),
            injection_efficiency=rng.choice([1.0, 0.99, 0.95, 0.8, 0.5]),
            withdrawal_efficiency=rng.choice([1.0, 0.99, 0.9, 0.5]),
            injection_cost_gbp_mwh=rng.choice([0.0, 0.2, 1.5]),
            withdrawal_cost_gbp_mwh=rng.choice([0.0, 0.3, 1.0]),
        )
        prices = [round(rng.uniform(-60, 60), 2) for _ in range(rng.randint(1, 14))]
        _assert_matches_oracle(facility, _periods(prices))


def test_cycling_threshold() -> None:
    assert cycling_price_threshold(StorageFacility(0, 0, 1, 1, 1)) is None
    lossy = StorageFacility(0, 0, 1, 1, 1, 0.5, 0.5)
    assert cycling_price_threshold(lossy) == pytest.approx(0.0)
    costly = replace(lossy, injection_cost_gbp_mwh=0.3, withdrawal_cost_gbp_mwh=0.4)
    # -(c_inj + c_wd * eta) / (1 - eta) with eta = 0.25.
    assert cycling_price_threshold(costly) == pytest.approx(-(0.3 + 0.4 * 0.25) / 0.75)


def test_positive_prices_stay_a_pure_lp_with_duals() -> None:
    result = optimize_storage_dispatch(LOSSY, _periods([10, 12, 30, 35]), solver="highs")
    assert result.solver_backend == "highs_lp"
    assert len(result.shadow_prices_gbp_mwh) == 4


def test_time_limit_is_stated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(storage_module, "STORAGE_TIME_LIMIT_SECONDS", 0.0)
    rng = random.Random(7)
    prices = [round(rng.uniform(-60, 0), 2) for _ in range(400)]
    result = optimize_storage_dispatch(LOSSY, _periods(prices), solver="highs")
    assert result.status == "time_limit_reached"  # not solved in time; not "no plan exists"
    assert result.solver_backend == "highs_milp"
    assert result.warnings == ("SOLVER_TIME_LIMIT_REACHED",)
