"""ENTSOG step-function rates are time-weighted over each gas day, revision by revision."""

from datetime import UTC, date, datetime

import pytest

from eurogas_quant.fundamentals.itp_reconciliation import (
    PointOperatorKey,
    RawFlowInterval,
    periodize_intervals,
)

CH = PointOperatorKey("ITP-X", "TSO", "entry")


def _u(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


def test_one_hour_overlap_does_not_take_over_the_next_gas_day() -> None:
    """Summer gas day 2 Jun is 04:00Z-04:00Z; rows stamped 05:00Z. The 1 Jun row (100,
    revised later) covers 1 h of 2 Jun, the 2 Jun row (300) 23 h: (100 + 23 x 300) / 24."""

    intervals = [
        RawFlowInterval(CH, _u(2026, 6, 1, 5), _u(2026, 6, 2, 5), 100.0, _u(2026, 6, 10)),
        RawFlowInterval(CH, _u(2026, 6, 2, 5), _u(2026, 6, 3, 5), 300.0, _u(2026, 6, 3)),
    ]
    out = periodize_intervals(intervals, start_day=date(2026, 6, 2), end_day=date(2026, 6, 2))
    assert out[CH][date(2026, 6, 2)] == pytest.approx((100.0 + 23 * 300.0) / 24)  # was 100.0


def test_sub_daily_rates_are_averaged_over_the_gas_day() -> None:
    intervals = [
        RawFlowInterval(CH, _u(2026, 1, 1, 5), _u(2026, 1, 1, 17), 240.0, _u(2026, 1, 2)),
        RawFlowInterval(CH, _u(2026, 1, 1, 17), _u(2026, 1, 2, 5), 0.0, _u(2026, 1, 1, 18)),
    ]
    out = periodize_intervals(intervals, start_day=date(2026, 1, 1), end_day=date(2026, 1, 1))
    assert out[CH][date(2026, 1, 1)] == pytest.approx(120.0)  # was 240.0


def test_partial_revision_replaces_only_the_part_it_covers() -> None:
    """A full-day 400 row, then a revision of the last 6 h to 0: 18/24 x 400 = 300."""

    intervals = [
        RawFlowInterval(CH, _u(2026, 1, 1, 5), _u(2026, 1, 2, 5), 400.0, _u(2026, 1, 1, 6)),
        RawFlowInterval(CH, _u(2026, 1, 1, 23), _u(2026, 1, 2, 5), 0.0, _u(2026, 1, 2, 9)),
    ]
    out = periodize_intervals(intervals, start_day=date(2026, 1, 1), end_day=date(2026, 1, 1))
    assert out[CH][date(2026, 1, 1)] == pytest.approx(300.0)
    before = periodize_intervals(
        intervals, start_day=date(2026, 1, 1), end_day=date(2026, 1, 1), as_of_utc=_u(2026, 1, 2, 8)
    )
    assert before[CH][date(2026, 1, 1)] == pytest.approx(400.0)
