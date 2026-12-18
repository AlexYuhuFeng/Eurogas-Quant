"""LNG fleet MILP: the margin it reports, the mass balance it keeps, and its status strings.

Invented cargo and terminal; no boil-off, laytime or demurrage, so the hand numbers are short.
"""

from __future__ import annotations

from eurogas_quant.lng.milp_optimizer import (
    INFEASIBLE_STATUS,
    LngCargoInput,
    LngTerminalInput,
    VoyageSpeedOption,
    optimize_lng_fleet_milp,
)


def _cargo(cargo_id: str) -> LngCargoInput:
    return LngCargoInput(
        cargo_id, 1_000_000.0, daily_boil_off_rate=0.0, laytime_days=0, demurrage_eur_per_day=0.0
    )


def _terminal(tank_mwh: float = 2_000_000.0) -> LngTerminalInput:
    return LngTerminalInput("T1", "TTF", 30.0, 1.0, tank_mwh, 0.0, 100_000.0)


def test_one_cargo_margin_and_tank_balance_match_the_hand_calculation() -> None:
    # 1,000,000 MWh x (30 hub - 1 regas) - 100,000 voyage = 28,900,000 EUR.
    result = optimize_lng_fleet_milp(
        [_cargo("C1")], [_terminal()], [VoyageSpeedOption("C1", "T1", "normal", 5, 100_000.0)]
    )

    assert result.status == "optimal"
    assert round(result.total_portfolio_margin_eur, 2) == 28_900_000.0
    (schedule,) = result.terminal_schedules
    # Every day: opening tank + unloaded - sent out = closing tank (opening tank 0).
    opening = 0.0
    for unload, sendout, closing in zip(
        schedule.daily_unload_mwh,
        schedule.daily_sendout_mwh,
        schedule.daily_ending_tank_mwh,
        strict=True,
    ):
        assert abs(opening + unload - sendout - closing) < 1e-3
        assert sendout <= 100_000.0 + 1e-6
        opening = closing


def test_a_schedule_that_breaks_berth_exclusivity_reports_infeasible() -> None:
    # Both cargoes can only berth on day 5 at one berth with a two-day turnaround.
    result = optimize_lng_fleet_milp(
        [_cargo("C1"), _cargo("C2")],
        [_terminal()],
        [
            VoyageSpeedOption("C1", "T1", "normal", 5, 100_000.0),
            VoyageSpeedOption("C2", "T1", "normal", 5, 100_000.0),
        ],
        max_anchorage_wait_days=0,
    )

    assert result.feasible is False
    assert result.status == INFEASIBLE_STATUS == "infeasible"
    assert result.assignments == ()


def test_a_cargo_the_tank_cannot_take_is_infeasible_when_it_must_be_delivered() -> None:
    # 1,000,000 MWh into a 500,000 MWh tank sending out 100,000 MWh a day cannot unload.
    options = [VoyageSpeedOption("C1", "T1", "normal", 5, 100_000.0)]
    must = optimize_lng_fleet_milp([_cargo("C1")], [_terminal(500_000.0)], options)
    optional = optimize_lng_fleet_milp(
        [_cargo("C1")], [_terminal(500_000.0)], options, must_deliver_all=False
    )

    assert must.status == "infeasible"
    assert optional.status == "optimal"
    assert optional.assignments == ()
    assert optional.total_portfolio_margin_eur == 0.0
