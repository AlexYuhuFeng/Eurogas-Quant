"""Gas-day nomination and renomination window validation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, time

from .models import OptimizationStatus


@dataclass(frozen=True, slots=True)
class NominationWindow:
    """One nomination/renomination window of the gas day.

    The times are *clock* times, not instants, and ``_find_window`` matches them against the UTC
    clock time of the submitting instant (``_utc_clock_time``: an aware timestamp is converted to
    UTC first, a naive one is read as UTC). That basis is the one
    ``domain/market/nomination_windows.py`` resolves a gas day against; a master loaded with local
    market times would therefore be matched an hour or two away from the intended deadline, which
    is why the read surface states the basis it assumed.

    Attributes:
        window_id: Stable window id.
        opens_at: Window open time of day, matched against the UTC clock time of a submission.
        closes_at: Window close time of day, on the same UTC date unless it precedes ``opens_at``
            (a window wrapping UTC midnight).
        maximum_change_mwh: Absolute change cap, or None.
        maximum_change_pct: Relative change cap, or None.
    """

    window_id: str
    opens_at: time
    closes_at: time
    maximum_change_mwh: float | None = None
    maximum_change_pct: float | None = None


@dataclass(frozen=True, slots=True)
class NominationInstruction:
    """One submitted nomination/renomination instruction.

    Attributes:
        submitted_at: Submission time.
        requested_quantity_mwh: Requested quantity, MWh.
    """

    submitted_at: datetime
    requested_quantity_mwh: float


@dataclass(frozen=True, slots=True)
class NominationDecision:
    """Outcome of one nomination instruction.

    Attributes:
        submitted_at: Submission time.
        requested_quantity_mwh: Requested quantity.
        accepted_quantity_mwh: Accepted quantity.
        window_id: Window applied, or None when outside any window.
        accepted: Whether the instruction was accepted.
        reason: Machine-readable reason code.
    """

    submitted_at: datetime
    requested_quantity_mwh: float
    accepted_quantity_mwh: float
    window_id: str | None
    accepted: bool
    reason: str


@dataclass(frozen=True, slots=True)
class NominationScheduleResult:
    """Nomination schedule evaluation result.

    Attributes:
        status: Optimization status.
        final_quantity_mwh: Final scheduled quantity, MWh.
        decisions: Per-instruction decisions.
        warnings: Aggregated warnings.
        human_review_required: Always True.
    """

    status: OptimizationStatus
    final_quantity_mwh: float
    decisions: tuple[NominationDecision, ...]
    warnings: tuple[str, ...] = ()
    human_review_required: bool = True


def optimize_nomination_schedule(
    initial_quantity_mwh: float,
    instructions: list[NominationInstruction],
    windows: list[NominationWindow],
) -> NominationScheduleResult:
    """Apply nomination and renomination instructions in chronological order."""

    _validate_inputs(initial_quantity_mwh, instructions, windows)
    current = initial_quantity_mwh
    decisions: list[NominationDecision] = []
    warnings: list[str] = []
    for instruction in sorted(instructions, key=lambda item: item.submitted_at):
        window = _find_window(_utc_clock_time(instruction.submitted_at), windows)
        if window is None:
            decisions.append(
                NominationDecision(
                    submitted_at=instruction.submitted_at,
                    requested_quantity_mwh=instruction.requested_quantity_mwh,
                    accepted_quantity_mwh=current,
                    window_id=None,
                    accepted=False,
                    reason="OUTSIDE_NOMINATION_WINDOW",
                )
            )
            warnings.append("OUTSIDE_NOMINATION_WINDOW")
            continue
        change = instruction.requested_quantity_mwh - current
        absolute_limit = window.maximum_change_mwh
        percentage_limit = (
            abs(current) * window.maximum_change_pct / 100
            if window.maximum_change_pct is not None
            else None
        )
        limits = [limit for limit in (absolute_limit, percentage_limit) if limit is not None]
        maximum_change = min(limits) if limits else None
        if maximum_change is not None and abs(change) > maximum_change + 1e-9:
            accepted_quantity = current + maximum_change * (1 if change > 0 else -1)
            decisions.append(
                NominationDecision(
                    submitted_at=instruction.submitted_at,
                    requested_quantity_mwh=instruction.requested_quantity_mwh,
                    accepted_quantity_mwh=accepted_quantity,
                    window_id=window.window_id,
                    accepted=False,
                    reason="RENOMINATION_CHANGE_LIMIT_APPLIED",
                )
            )
            current = accepted_quantity
            warnings.append("RENOMINATION_CHANGE_LIMIT_APPLIED")
            continue
        current = instruction.requested_quantity_mwh
        decisions.append(
            NominationDecision(
                submitted_at=instruction.submitted_at,
                requested_quantity_mwh=instruction.requested_quantity_mwh,
                accepted_quantity_mwh=current,
                window_id=window.window_id,
                accepted=True,
                reason="ACCEPTED",
            )
        )
    status: OptimizationStatus = "optimal" if not warnings else "feasible"
    return NominationScheduleResult(
        status=status,
        final_quantity_mwh=current,
        decisions=tuple(decisions),
        warnings=tuple(dict.fromkeys(warnings)),
    )


def _validate_inputs(
    initial_quantity_mwh: float,
    instructions: list[NominationInstruction],
    windows: list[NominationWindow],
) -> None:
    if not math.isfinite(initial_quantity_mwh) or initial_quantity_mwh < 0:
        raise ValueError("initial_quantity_mwh must be finite and non-negative")

    window_ids: set[str] = set()
    for window in windows:
        if not window.window_id.strip():
            raise ValueError("window_id must not be empty")
        if window.window_id in window_ids:
            raise ValueError(f"duplicate window_id: {window.window_id}")
        window_ids.add(window.window_id)
        if window.maximum_change_mwh is not None and (
            not math.isfinite(window.maximum_change_mwh) or window.maximum_change_mwh < 0
        ):
            raise ValueError("maximum_change_mwh must be finite and non-negative")
        if window.maximum_change_pct is not None and (
            not math.isfinite(window.maximum_change_pct) or window.maximum_change_pct < 0
        ):
            raise ValueError("maximum_change_pct must be finite and non-negative")

    awareness = {item.submitted_at.tzinfo is not None for item in instructions}
    if len(awareness) > 1:
        raise ValueError("instruction timestamps must use one timezone-awareness convention")
    for instruction in instructions:
        if not math.isfinite(instruction.requested_quantity_mwh):
            raise ValueError("requested_quantity_mwh must be finite")
        if instruction.requested_quantity_mwh < 0:
            raise ValueError("requested_quantity_mwh must be non-negative")


def _utc_clock_time(submitted_at: datetime) -> time:
    """The UTC clock time of a submission, the basis the windows are declared on.

    An aware timestamp is converted to UTC first (14:30+01:00 is 13:30 on the UTC clock); a naive
    one is read as UTC already.
    """

    if submitted_at.tzinfo is None:
        return submitted_at.time()
    return submitted_at.astimezone(UTC).time()


def _find_window(value: time, windows: list[NominationWindow]) -> NominationWindow | None:
    for window in windows:
        if window.opens_at <= window.closes_at:
            if window.opens_at <= value <= window.closes_at:
                return window
        elif value >= window.opens_at or value <= window.closes_at:
            return window
    return None
