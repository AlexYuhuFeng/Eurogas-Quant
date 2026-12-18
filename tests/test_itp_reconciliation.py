"""Unit tests for Wave 13A bilateral ENTSOG ITP reconciliation, H/L-gas corridors,
point-in-time interval periodization, and non-destructive Rolling MAD anomaly detection.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from eurogas_quant.fundamentals.itp_reconciliation import (
    EdgeSpec,
    GasQualityClass,
    PointOperatorKey,
    RawFlowInterval,
    ReconciliationStrategy,
    SupplyOriginCorridor,
    UnclassifiedPointError,
    detect_flow_anomalies,
    periodize_intervals,
    reconcile_edge_flows,
    rollup_by_corridor,
)


def _utc(y: int, m: int, d: int, h: int = 5) -> datetime:
    return datetime(y, m, d, h, 0, tzinfo=UTC)


def test_periodize_intervals_honors_as_of_utc_and_preserves_missing_values() -> None:
    ch = PointOperatorKey("ITP-DORNUM", "GASSCO", "entry")
    intervals = [
        # Initial 2-day published flow on Jan 1
        RawFlowInterval(
            channel=ch,
            period_from_utc=_utc(2026, 1, 1, 5),
            period_to_utc=_utc(2026, 1, 3, 5),
            value_gwh_d=1200.0,
            last_update_utc=_utc(2026, 1, 1, 10),
        ),
        # Late revision for Jan 2 published on Jan 5
        RawFlowInterval(
            channel=ch,
            period_from_utc=_utc(2026, 1, 2, 5),
            period_to_utc=_utc(2026, 1, 3, 5),
            value_gwh_d=1350.0,
            last_update_utc=_utc(2026, 1, 5, 12),
        ),
        # Missing observation for Jan 3 (must NOT become 0.0)
        RawFlowInterval(
            channel=ch,
            period_from_utc=_utc(2026, 1, 3, 5),
            period_to_utc=_utc(2026, 1, 4, 5),
            value_gwh_d=None,
            last_update_utc=_utc(2026, 1, 3, 12),
        ),
    ]

    # Point-in-time replay before Jan 5 revision -> sees original 1200.0
    before = periodize_intervals(
        intervals,
        start_day=date(2026, 1, 1),
        end_day=date(2026, 1, 3),
        as_of_utc=_utc(2026, 1, 4, 0),
    )
    assert before[ch][date(2026, 1, 1)] == 1200.0
    assert before[ch][date(2026, 1, 2)] == 1200.0
    assert date(2026, 1, 3) not in before[ch]

    # Replay after Jan 5 revision -> sees revised 1350.0 on Jan 2
    after = periodize_intervals(
        intervals,
        start_day=date(2026, 1, 1),
        end_day=date(2026, 1, 3),
        as_of_utc=_utc(2026, 1, 6, 0),
    )
    assert after[ch][date(2026, 1, 1)] == 1200.0
    assert after[ch][date(2026, 1, 2)] == 1350.0
    assert date(2026, 1, 3) not in after[ch]


def test_reconcile_edge_flows_prevents_double_counting_and_flags_discrepancy() -> None:
    exit_tso = PointOperatorKey("ITP-OUDENBOSCH", "GTS", "exit")
    entry_tso = PointOperatorKey("ITP-OUDENBOSCH", "FLUXYS", "entry")

    edge = EdgeSpec(
        edge_id="NL-BE-H",
        display_name="Oudenbosch NL->BE (H-Gas)",
        from_zone="TTF",
        to_zone="ZTP",
        gas_quality=GasQualityClass.H_GAS,
        corridor=SupplyOriginCorridor.INTRA_EU,
        strategy=ReconciliationStrategy.MEAN,
        channels=(exit_tso, entry_tso),
        max_discrepancy_pct=5.0,
    )

    series = {
        exit_tso: {date(2026, 1, 1): 400.0, date(2026, 1, 2): 500.0},
        entry_tso: {date(2026, 1, 1): 408.0, date(2026, 1, 2): 400.0},
    }

    rows = reconcile_edge_flows(
        series,
        [edge],
        start_day=date(2026, 1, 1),
        end_day=date(2026, 1, 2),
        strict=True,
    )
    assert len(rows) == 2

    # Day 1: 400 vs 408 -> mean 404 (NOT summed 808!), discrepancy 1.96% <= 5% -> no alert
    assert rows[0].reconciled_gwh_d == pytest.approx(404.0)
    assert rows[0].bilateral_discrepancy_pct == pytest.approx(100.0 * 8.0 / 408.0)
    assert rows[0].discrepancy_alert is False

    # Day 2: 500 vs 400 -> mean 450, discrepancy 20.0% > 5% -> alert!
    assert rows[1].reconciled_gwh_d == pytest.approx(450.0)
    assert rows[1].bilateral_discrepancy_pct == pytest.approx(20.0)
    assert rows[1].discrepancy_alert is True


def test_reconcile_edge_flows_fails_closed_on_unclassified_channel() -> None:
    known = PointOperatorKey("ITP-DORNUM", "GASSCO", "entry")
    unknown = PointOperatorKey("ITP-MYSTERY", "UNKNOWN_TSO", "entry")
    edge = EdgeSpec(
        edge_id="NO-DE-DORNUM",
        display_name="Dornum",
        from_zone="NO",
        to_zone="THE",
        gas_quality=GasQualityClass.H_GAS,
        corridor=SupplyOriginCorridor.NORWAY,
        strategy=ReconciliationStrategy.TAKE_PRIMARY,
        channels=(known,),
        primary_channel=known,
    )
    with pytest.raises(UnclassifiedPointError, match="ITP-MYSTERY"):
        reconcile_edge_flows(
            {known: {date(2026, 1, 1): 1000.0}, unknown: {date(2026, 1, 1): 50.0}},
            [edge],
            start_day=date(2026, 1, 1),
            end_day=date(2026, 1, 1),
            strict=True,
        )


def test_rollup_by_corridor_separates_h_gas_and_l_gas() -> None:
    no_h = PointOperatorKey("ITP-EMDEN", "GASSCO", "entry")
    nl_l = PointOperatorKey("ITP-BOCHOLTZ-L", "GTS", "exit")

    edges = [
        EdgeSpec(
            edge_id="NO-DE-H",
            display_name="Emden H-Gas",
            from_zone="NO",
            to_zone="THE",
            gas_quality=GasQualityClass.H_GAS,
            corridor=SupplyOriginCorridor.NORWAY,
            strategy=ReconciliationStrategy.TAKE_PRIMARY,
            channels=(no_h,),
            primary_channel=no_h,
        ),
        EdgeSpec(
            edge_id="NL-DE-L",
            display_name="Bocholtz L-Gas",
            from_zone="TTF",
            to_zone="THE",
            gas_quality=GasQualityClass.L_GAS,
            corridor=SupplyOriginCorridor.INTRA_EU,
            strategy=ReconciliationStrategy.TAKE_PRIMARY,
            channels=(nl_l,),
            primary_channel=nl_l,
        ),
    ]
    rows = reconcile_edge_flows(
        {
            no_h: {date(2026, 1, 1): 1100.0},
            nl_l: {date(2026, 1, 1): 220.0},
        },
        edges,
        start_day=date(2026, 1, 1),
        end_day=date(2026, 1, 1),
    )

    h_only = rollup_by_corridor(rows, gas_quality=GasQualityClass.H_GAS)
    l_only = rollup_by_corridor(rows, gas_quality=GasQualityClass.L_GAS)

    assert SupplyOriginCorridor.NORWAY in h_only
    assert SupplyOriginCorridor.INTRA_EU not in h_only
    assert h_only[SupplyOriginCorridor.NORWAY][date(2026, 1, 1)] == pytest.approx(1100.0)

    assert SupplyOriginCorridor.INTRA_EU in l_only
    assert SupplyOriginCorridor.NORWAY not in l_only
    assert l_only[SupplyOriginCorridor.INTRA_EU][date(2026, 1, 1)] == pytest.approx(220.0)


def test_detect_flow_anomalies_flags_1000x_unit_slip_without_mutating_series() -> None:
    base = date(2026, 1, 1)
    # 35 days of realistic winter flow around 1200 ± 40 GWh/d, then a 1000x kWh/MWh slip
    series: dict[date, float] = {}
    for i in range(35):
        series[base + timedelta(days=i)] = 1200.0 + ((i % 5) - 2) * 20.0
    # Genuine cold snap (+120 GWh/d -> ~4x MAD, should NOT trigger critical 1000x flag)
    series[base + timedelta(days=35)] = 1310.0
    # Telemetry glitch: 1000x kWh reported as GWh
    glitch_day = base + timedelta(days=36)
    series[glitch_day] = 1_200_000.0

    snapshot_before = dict(series)
    flags = detect_flow_anomalies(series, window_days=30, warning_z=5.0, critical_z=10.0)

    # Non-destructive guarantee
    assert series == snapshot_before
    assert len(flags) == 1
    assert flags[0].gas_day == glitch_day
    assert flags[0].severity == "critical"
    assert "unit-scale" in flags[0].reason.lower()


# Gas day D runs 06:00 Central European local time on D to 06:00 on D + 1: 05:00 UTC in winter,
# 04:00 UTC in summer, 23 hours on the spring change day (2026-03-29) and 25 hours on the autumn
# one (2026-10-25). Each case is one ENTSOG-style interval covering exactly one gas day.
@pytest.mark.parametrize(
    ("gas_day", "start_utc", "end_utc"),
    [
        (date(2026, 1, 15), _utc(2026, 1, 15, 5), _utc(2026, 1, 16, 5)),  # winter
        (date(2026, 7, 1), _utc(2026, 7, 1, 4), _utc(2026, 7, 2, 4)),  # summer
        (date(2026, 3, 28), _utc(2026, 3, 28, 5), _utc(2026, 3, 29, 4)),  # 23 h, spring change
        (date(2026, 3, 29), _utc(2026, 3, 29, 4), _utc(2026, 3, 30, 4)),  # first summer day
        (date(2026, 10, 24), _utc(2026, 10, 24, 4), _utc(2026, 10, 25, 5)),  # 25 h, autumn change
        (date(2026, 10, 25), _utc(2026, 10, 25, 5), _utc(2026, 10, 26, 5)),  # first winter day
    ],
)
def test_periodize_intervals_cuts_gas_days_where_gas_day_module_does(
    gas_day: date, start_utc: datetime, end_utc: datetime
) -> None:
    from eurogas_quant.market.gas_day import gas_day_interval_utc, gas_day_label

    # The fixture boundaries are the gas-day module's own boundaries for that day.
    assert gas_day_interval_utc(start_utc) == (start_utc, end_utc)
    assert gas_day_label(start_utc) == gas_day.isoformat()

    ch = PointOperatorKey("ITP-TEST", "TSO-A", "entry")
    one_day = RawFlowInterval(
        channel=ch,
        period_from_utc=start_utc,
        period_to_utc=end_utc,
        value_gwh_d=100.0,
        last_update_utc=end_utc + timedelta(hours=6),
    )
    window = {"start_day": gas_day - timedelta(days=1), "end_day": gas_day + timedelta(days=1)}

    assert periodize_intervals([one_day], **window) == {ch: {gas_day: 100.0}}

    # Naive timestamps are read as UTC, as in the gas-day module.
    naive = RawFlowInterval(
        channel=ch,
        period_from_utc=start_utc.replace(tzinfo=None),
        period_to_utc=end_utc.replace(tzinfo=None),
        value_gwh_d=100.0,
        last_update_utc=(end_utc + timedelta(hours=6)).replace(tzinfo=None),
    )
    assert periodize_intervals([naive], **window) == {ch: {gas_day: 100.0}}

    # An hour after the gas day starts belongs to that day only; an hour before, to the day before.
    def _hour(at: datetime) -> RawFlowInterval:
        return RawFlowInterval(ch, at, at + timedelta(hours=1), 1.0, end_utc + timedelta(hours=6))

    assert periodize_intervals([_hour(start_utc)], **window) == {ch: {gas_day: 1.0}}
    before = gas_day - timedelta(days=1)
    assert periodize_intervals([_hour(start_utc - timedelta(hours=1))], **window) == {
        ch: {before: 1.0}
    }


def test_periodize_intervals_respects_an_explicit_fixed_gas_day_hour() -> None:
    # A caller that passes the hour keeps the old fixed 24-hour day: a summer interval cut at
    # 04:00 UTC then overlaps the 05:00 UTC days on both sides.
    ch = PointOperatorKey("ITP-TEST", "TSO-A", "entry")
    summer_day = RawFlowInterval(
        ch, _utc(2026, 7, 1, 4), _utc(2026, 7, 2, 4), 100.0, _utc(2026, 7, 2, 10)
    )
    fixed = periodize_intervals(
        [summer_day],
        start_day=date(2026, 6, 30),
        end_day=date(2026, 7, 2),
        gas_day_start_hour_utc=5,
    )
    assert fixed == {ch: {date(2026, 6, 30): 100.0, date(2026, 7, 1): 100.0}}
