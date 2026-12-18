"""The berth queue: disrupted supplies, planned arrivals, berth claims and the plan."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, timedelta

from eurogas_quant.lng.disruption._model import (
    CALL_PREFIX,
    EPS_MWH,
    IN_TURN,
    NEXT_FREE_GAP,
    PIPELINE,
    SWAPPED,
    Portfolio,
    Supply,
)
from eurogas_quant.lng.disruption.landing import (
    Placement,
    _arrival_at,
)


def disrupted(portfolio: Portfolio) -> list[Supply]:
    """The supplies that cannot run as planned: a cargo that berths after its slot starts
    (it loses slot days) and a pipeline supply with curtailed days."""

    out = []
    for supply in portfolio.supplies:
        if supply.kind == PIPELINE:
            if any(mwh > EPS_MWH for _, mwh in supply.curtailed):
                out.append(supply)
            continue
        slot = portfolio.slot(supply.slot_id)
        if slot is not None and supply.arrival is not None and supply.arrival > slot.start:
            out.append(supply)
    return out


def _planned_arrival(portfolio: Portfolio, supply: Supply, hit: set[str]) -> date | None:
    """The arrival the plan before the disruption assumed: the slot's first day for a
    disrupted cargo (the slot was booked for it), else its ETA."""

    if supply.supply_id in hit:
        slot = portfolio.slot(supply.slot_id)
        if slot is not None:
            return slot.start
    return supply.arrival


@dataclass(frozen=True)
class _Claim:
    """A ship's claim on a terminal's berth: a cargo of the book at its placed slot, or a
    line-up call (``call:<id>``)."""

    key: str
    label: str
    terminal: str
    arrival: date
    #: The gas day it can berth: the later of its arrival and its slot's first day.
    ready: date
    window_start: date
    stay: int
    on_time: bool


@dataclass(frozen=True)
class _Berthing:
    berth: date
    held_by: tuple[str, ...]
    priority: str


def _claims(
    portfolio: Portfolio,
    placements: Mapping[str, Placement],
    *,
    planned: bool,
    shift: int,
) -> tuple[dict[str, tuple[Placement, date | None]], list[_Claim], dict[str, str]]:
    """Each LNG supply's placement and arrival for an option (or the plan), every claim on a
    berth, and the swaps of berth turn the option makes."""

    hit = {s.supply_id for s in disrupted(portfolio)}
    wanted: dict[str, tuple[Placement, date | None]] = {}
    for supply in portfolio.supplies:
        if supply.kind == PIPELINE:
            continue
        placement = placements.get(supply.supply_id) if not planned else None
        if placement is None:
            placement = Placement(supply.supply_id, supply.slot_id, supply.arrival)
        slot = portfolio.slot(placement.slot_id)
        if planned:
            arrival = _planned_arrival(portfolio, supply, hit)
        else:
            arrival = (
                _arrival_at(supply, slot.terminal, portfolio.sailing_days)
                if slot is not None
                else supply.arrival
            )
            if supply.supply_id in hit:
                arrival = arrival + timedelta(days=shift)
        wanted[supply.supply_id] = (placement, arrival)
    claims: list[_Claim] = []
    for supply_id, (placement, arrival) in wanted.items():
        slot = portfolio.slot(placement.slot_id)
        if slot is None or arrival is None:
            continue
        rule = portfolio.berth_rule(slot.terminal)
        claims.append(
            _Claim(
                supply_id,
                portfolio.supply(supply_id).label,
                slot.terminal,
                arrival,
                max(arrival, slot.start),
                slot.start,
                portfolio.berth_hold(slot.terminal),
                arrival <= rule.window_end(slot),
            )
        )
    for call in portfolio.berth_calls:
        claims.append(
            _Claim(
                CALL_PREFIX + call.call_id,
                call.label,
                call.terminal,
                call.berth,
                call.berth,
                call.berth,
                max(1, int(call.berth_days)),
                True,
            )
        )
    swaps = {
        supply_id: placement.berth_swap
        for supply_id, (placement, _arrival) in wanted.items()
        if placement.berth_swap and not planned
    }
    return wanted, claims, swaps


def _berth_plan(claims: Iterable[_Claim], swaps: Mapping[str, str]) -> dict[str, _Berthing]:
    """The gas day each claim is berthed under its terminal's rule (the owner, 2026-11-26).

    On-time ships are berthed in turn, in the order they are ready, then by arrival, then by
    the slot's first day (then by key, so the plan is deterministic); each takes the first run
    of free berth days from when it is ready. Late ships then take the next free gap, in the
    order they arrive, without moving an on-time ship. In a swap (``swaps``: the cargo and the
    holder whose turn it takes), the cargo is berthed in the holder's turn and the holder takes
    the next free gap from when it was ready.
    """

    out: dict[str, _Berthing] = {}
    by_terminal: dict[str, dict[str, _Claim]] = {}
    for claim in claims:
        by_terminal.setdefault(claim.terminal, {})[claim.key] = claim
    for terminal in sorted(by_terminal):
        group = by_terminal[terminal]
        taker: dict[str, str] = {}
        for supply_id, holder in sorted(swaps.items()):
            if supply_id in group and holder in group and holder != supply_id:
                taker.setdefault(holder, supply_id)
        takers = set(taker.values())
        in_turn: list[tuple[tuple, _Claim, date, str]] = []
        gap: list[tuple[tuple, _Claim, date, str]] = []
        for claim in group.values():
            if claim.key in takers:
                continue
            order = (claim.ready, claim.arrival, claim.window_start, claim.key)
            if claim.key in taker:
                swapper = group[taker[claim.key]]
                in_turn.append(((*order, 0), swapper, max(swapper.arrival, claim.ready), SWAPPED))
                gap.append((order, claim, claim.ready, NEXT_FREE_GAP))
            elif claim.on_time:
                in_turn.append(((*order, 1), claim, claim.ready, IN_TURN))
            else:
                gap.append((order, claim, claim.ready, NEXT_FREE_GAP))
        held: list[tuple[date, date, str]] = []
        for _order, claim, ready, how in sorted(in_turn, key=lambda x: x[0]) + sorted(
            gap, key=lambda x: x[0]
        ):
            start, blockers = ready, []
            clear = False
            while not clear:
                clear = True
                for first, last, who in sorted(held):
                    if first <= start + timedelta(days=claim.stay - 1) and start <= last:
                        start = last + timedelta(days=1)
                        if who not in blockers:
                            blockers.append(who)
                        clear = False
            held.append((start, start + timedelta(days=claim.stay - 1), claim.label))
            out[claim.key] = _Berthing(start, tuple(blockers), how)
    return out


def _call_waits(
    portfolio: Portfolio,
    placements: Mapping[str, Placement],
    *,
    planned: bool,
    shift: int,
) -> dict[str, _Berthing]:
    """How each line-up call is berthed for an option (or the plan)."""

    _wanted, claims, swaps = _claims(portfolio, placements, planned=planned, shift=shift)
    plan = _berth_plan(claims, swaps)
    return {
        call.call_id: plan[CALL_PREFIX + call.call_id]
        for call in portfolio.berth_calls
        if CALL_PREFIX + call.call_id in plan
    }
