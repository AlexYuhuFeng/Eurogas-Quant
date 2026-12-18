"""Audit of the disruption engine's arithmetic (domain/lng/disruption/)."""

from __future__ import annotations

from datetime import date

import pytest

from eurogas_quant.lng.disruption import Supply, _arrival_at


@pytest.mark.parametrize(
    ("extra_days", "arrival"),
    [
        (0.4, date(2027, 1, 10)),
        (0.5, date(2027, 1, 11)),
        (1.5, date(2027, 1, 12)),
        (2.5, date(2027, 1, 13)),
        (-0.5, date(2027, 1, 9)),
        (-2.5, date(2027, 1, 7)),
    ],
)
def test_sailing_difference_rounds_half_days_one_way(extra_days: float, arrival: date) -> None:
    """Python's round() took halves to the even day: +0.5 arrived the same day, +2.5 two
    days later and +1.5 also two days later."""

    cargo = Supply("c1", "c1", energy_mwh=1.0, arrival=date(2027, 1, 10), terminal="A")
    assert _arrival_at(cargo, "B", {"A": 0.0, "B": extra_days}) == arrival


def test_boil_off_without_a_hub_price_is_said_not_valued() -> None:
    """_land values the wait's boil-off at the hub's month price, or 0 when none is held; the
    line was then dropped, so 2,000 MWh boiling off read as costing nothing."""

    from datetime import UTC, datetime

    from eurogas_quant.lng.disruption import (
        DeskTerms,
        Landing,
        Market,
        Option,
        Portfolio,
        Scenario,
        SlotTerms,
        _direct,
    )

    cargo = Supply(
        "A", "A", energy_mwh=1_000.0, arrival=date(2027, 1, 10), slot_id="Z", terminal="T"
    )
    slot = SlotTerms("Z", "T", "ZTP", date(2027, 1, 10), 2, 500.0, 1_000.0)
    flows = {date(2027, 1, 12): 500.0, date(2027, 1, 13): 500.0}
    before = {"A": Landing("A", "T", "ZTP", dict(flows), berth=date(2027, 1, 12))}
    after = {
        "A": Landing(
            "A",
            "T",
            "ZTP",
            dict(flows),
            berth=date(2027, 1, 12),
            wait_days=2,
            boil_off_mwh=2_000.0,
            boil_off_eur=0.0,
        )
    }
    v = _direct(
        Portfolio(supplies=(cargo,), slots=(slot,)),
        Market({}, datetime(2027, 1, 1, tzinfo=UTC)),
        DeskTerms(),
        Option("o", "A:stay", "stay", "stay", {}),
        Scenario("base", "base"),
        before,
        after,
    )
    lines = [line for line in v.lines if line["label"] == "boil-off A"]
    assert len(lines) == 1
    assert lines[0]["value"] == 0.0
    assert "not valued" in lines[0]["text"] and "ZTP 2027-01" in lines[0]["text"]
