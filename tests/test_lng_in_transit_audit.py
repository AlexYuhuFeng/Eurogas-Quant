"""Audit of the cargo-in-transit chain (domain/lng/in_transit.py): demurrage, roll due dates."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from eurogas_quant.lng.in_transit import (
    CargoInTransit,
    HedgeLeg,
    SlotWindow,
    build_plan,
    last_trading_day,
)

_NOW = datetime(2026, 12, 30, tzinfo=UTC)
_SLOT = SlotWindow(
    "s1",
    "Terminal",
    "TTF",
    datetime(2027, 1, 10, 6, tzinfo=UTC),
    datetime(2027, 1, 12, 6, tzinfo=UTC),
    100_000.0,
)


def _cargo(eta: datetime, **extra) -> CargoInTransit:
    values = dict(
        cargo_id="c1",
        loaded_mwh=1_000_000.0,
        loaded_at_utc=datetime(2026, 12, 25, tzinfo=UTC),
        eta_utc=eta,
        boil_off_pct_per_day=0.1,
        slot=_SLOT,
    )
    values.update(extra)
    return CargoInTransit(**values)


def test_a_ship_waiting_for_its_window_pays_demurrage_on_the_berth_delay() -> None:
    """60 h of berth delay against 36 h laytime is 24 h of demurrage = 1 day x 100,000, whether
    the ship arrived inside the window or before it; before the fix the early ship paid none."""

    for eta in (datetime(2027, 1, 11, 6, tzinfo=UTC), datetime(2027, 1, 8, 6, tzinfo=UTC)):
        plan = build_plan(
            _cargo(eta, berth_delay_hours=60.0, laytime_hours=36.0, demurrage_per_day=100_000.0),
            now=_NOW,
        )
        assert plan.slot_status in ("on_time", "waiting")
        assert plan.demurrage_hours == pytest.approx(24.0)
        assert plan.demurrage_cost == pytest.approx(100_000.0)


def test_waiting_before_the_window_alone_is_not_demurrage() -> None:
    plan = build_plan(_cargo(datetime(2027, 1, 8, 6, tzinfo=UTC), demurrage_per_day=1.0), now=_NOW)
    assert plan.slot_status == "waiting" and plan.wait_hours == pytest.approx(48.0)
    assert plan.demurrage_hours == 0.0


def test_part_days_of_demurrage_are_pro_rata() -> None:
    plan = build_plan(
        _cargo(
            datetime(2027, 1, 11, 6, tzinfo=UTC),
            berth_delay_hours=42.0,
            laytime_hours=36.0,
            demurrage_per_day=80_000.0,
        ),
        now=_NOW,
    )
    assert plan.demurrage_cost == pytest.approx(20_000.0)  # 6 h = 0.25 day


def test_boil_off_runs_from_loading_to_berth_linearly() -> None:
    # Loaded 25 Dec 00:00, berth 11 Jan 06:00 = 17.25 days; 1,000,000 x 0.1 % x 17.25.
    plan = build_plan(_cargo(datetime(2027, 1, 11, 6, tzinfo=UTC)), now=_NOW)
    assert plan.boil_off_mwh == pytest.approx(17_250.0)
    assert plan.delivered_mwh == pytest.approx(982_750.0)


def test_a_roll_is_due_when_the_first_of_its_two_months_stops_trading() -> None:
    """Hedge short in February, gas now in January: the roll trades both months and is due at
    January's close (two UK business days before 1 Jan 2027: Wed 30 Dec 2026)."""

    assert last_trading_day("2027-01") == date(2026, 12, 30)
    assert last_trading_day("2027-02") == date(2027, 1, 28)
    plan = build_plan(
        _cargo(
            datetime(2027, 1, 11, 6, tzinfo=UTC),
            hedges=(HedgeLeg("TTF", "2027-02", -982_750.0),),
        ),
        now=datetime(2026, 12, 20, tzinfo=UTC),
    )
    rolls = [item for item in plan.suggestions if item.kind == "roll"]
    assert len(rolls) == 1
    assert (rolls[0].from_month, rolls[0].to_month) == ("2027-02", "2027-01")
    assert rolls[0].due_utc == datetime(2026, 12, 31, tzinfo=UTC)
