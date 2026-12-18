"""Nomination windows: a submission is matched on the UTC clock, whatever offset it carries."""

from __future__ import annotations

from datetime import UTC, datetime, time, timedelta, timezone

from eurogas_quant.optimization.nomination import (
    NominationInstruction,
    NominationWindow,
    optimize_nomination_schedule,
)

CET = timezone(timedelta(hours=1))
CEST = timezone(timedelta(hours=2))
WINDOW = [NominationWindow("W", time(13, 0), time(14, 0))]


def test_a_submission_with_an_offset_is_matched_on_its_utc_clock_time() -> None:
    # 14:30+01:00 is 13:30 UTC: inside the 13:00-14:00 UTC window.
    result = optimize_nomination_schedule(
        100.0, [NominationInstruction(datetime(2026, 12, 3, 14, 30, tzinfo=CET), 50.0)], WINDOW
    )

    assert result.decisions[0].reason == "ACCEPTED"
    assert result.final_quantity_mwh == 50.0


def test_a_local_clock_time_inside_the_window_but_outside_in_utc_is_refused() -> None:
    # 13:30+02:00 (summer) is 11:30 UTC: before the window opens.
    result = optimize_nomination_schedule(
        100.0, [NominationInstruction(datetime(2026, 7, 3, 13, 30, tzinfo=CEST), 50.0)], WINDOW
    )

    assert result.decisions[0].reason == "OUTSIDE_NOMINATION_WINDOW"
    assert result.final_quantity_mwh == 100.0


def test_utc_and_naive_timestamps_keep_their_meaning() -> None:
    for stamp in (datetime(2026, 12, 3, 13, 30, tzinfo=UTC), datetime(2026, 12, 3, 13, 30)):
        result = optimize_nomination_schedule(100.0, [NominationInstruction(stamp, 50.0)], WINDOW)
        assert result.decisions[0].reason == "ACCEPTED"
        # The decision echoes the timestamp as submitted.
        assert result.decisions[0].submitted_at == stamp
