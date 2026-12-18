"""Deterministic Plan-to-Plan Attribution Diff Engine for Whole-Book optimization.

Given two Whole-Book snapshots ``book_a`` (baseline) and ``book_b`` (updated) over the same
horizon, decomposes the exact value difference ``V(book_b) - V(book_a)`` via four telescoping
sequential bridge solves so all attribution buckets sum exactly to the total P&L delta:

1. ``price_and_market_delta``: updating market quotes, depth tranches, cash-out & worth factors.
2. ``physical_book_delta``: updating physical inflows, outflows, links, stores & take floors.
3. ``restrictions_and_outages_delta``: updating REMIT/network/supply restrictions & outages.
4. ``limits_and_clock_delta``: updating mandate limits and intraday clock bounds.

Also computes a deterministic action diff (added, removed, changed hub/capacity actions).
Advisory only (``AGENTS.md`` Rule 8).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from eurogas_quant.optimization.whole_book import (
    Action,
    Book,
    Restriction,
    Result,
    optimise,
)


@dataclass(frozen=True, slots=True)
class ActionDiffRow:
    """One changed, added, or removed action between Plan A and Plan B."""

    status: str  # "added" | "removed" | "changed"
    kind: str
    where: str
    first_day: date
    last_day: date
    mwh_per_day_a: float
    mwh_per_day_b: float
    delta_mwh_per_day: float
    amount_a: float
    amount_b: float
    delta_amount: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "kind": self.kind,
            "where": self.where,
            "first_day": self.first_day.isoformat(),
            "last_day": self.last_day.isoformat(),
            "mwh_per_day_a": round(self.mwh_per_day_a, 3),
            "mwh_per_day_b": round(self.mwh_per_day_b, 3),
            "delta_mwh_per_day": round(self.delta_mwh_per_day, 3),
            "amount_a": round(self.amount_a, 2),
            "amount_b": round(self.amount_b, 2),
            "delta_amount": round(self.delta_amount, 2),
        }


@dataclass(frozen=True, slots=True)
class WholeBookAttributionDiff:
    """Exact telescoping value attribution and action diff between two Whole-Book plans."""

    currency: str
    value_a: float
    value_b: float
    total_delta_value: float
    price_and_market_delta: float
    physical_book_delta: float
    restrictions_and_outages_delta: float
    limits_and_clock_delta: float
    short_mwh_a: float
    short_mwh_b: float
    delta_short_mwh: float
    action_diffs: tuple[ActionDiffRow, ...]
    result_a: Result
    result_b: Result
    human_review_required: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "currency": self.currency,
            "value_a": round(self.value_a, 2),
            "value_b": round(self.value_b, 2),
            "total_delta_value": round(self.total_delta_value, 2),
            "attribution": {
                "price_and_market_delta": round(self.price_and_market_delta, 2),
                "physical_book_delta": round(self.physical_book_delta, 2),
                "restrictions_and_outages_delta": round(self.restrictions_and_outages_delta, 2),
                "limits_and_clock_delta": round(self.limits_and_clock_delta, 2),
            },
            "short_mwh_a": round(self.short_mwh_a, 3),
            "short_mwh_b": round(self.short_mwh_b, 3),
            "delta_short_mwh": round(self.delta_short_mwh, 3),
            "action_diffs": [row.as_dict() for row in self.action_diffs],
            "human_review_required": self.human_review_required,
        }


def _compatible_restrictions(
    restrictions: tuple[Restriction, ...], target_book: Book
) -> tuple[Restriction, ...]:
    """Filter restrictions to targets that exist in ``target_book``."""

    valid = {
        "inflow": {x.inflow_id for x in target_book.inflows},
        "outflow": {x.outflow_id for x in target_book.outflows},
        "link": {x.link_id for x in target_book.links},
        "injection": {x.store_id for x in target_book.stores},
        "withdrawal": {x.store_id for x in target_book.stores},
    }
    return tuple(r for r in restrictions if r.target_id in valid.get(r.target, set()))


def _diff_actions(
    actions_a: tuple[Action, ...], actions_b: tuple[Action, ...]
) -> tuple[ActionDiffRow, ...]:
    key_fn = lambda a: (a.kind, a.where, a.first_day, a.last_day)  # noqa: E731
    map_a = {key_fn(a): a for a in actions_a}
    map_b = {key_fn(b): b for b in actions_b}
    rows: list[ActionDiffRow] = []

    for key in sorted(set(map_a) | set(map_b)):
        a = map_a.get(key)
        b = map_b.get(key)
        kind, where, first_day, last_day = key
        if a is None and b is not None:
            rows.append(
                ActionDiffRow(
                    status="added",
                    kind=kind,
                    where=where,
                    first_day=first_day,
                    last_day=last_day,
                    mwh_per_day_a=0.0,
                    mwh_per_day_b=b.mwh_per_day,
                    delta_mwh_per_day=b.mwh_per_day,
                    amount_a=0.0,
                    amount_b=b.amount,
                    delta_amount=b.amount,
                )
            )
        elif b is None and a is not None:
            rows.append(
                ActionDiffRow(
                    status="removed",
                    kind=kind,
                    where=where,
                    first_day=first_day,
                    last_day=last_day,
                    mwh_per_day_a=a.mwh_per_day,
                    mwh_per_day_b=0.0,
                    delta_mwh_per_day=-a.mwh_per_day,
                    amount_a=a.amount,
                    amount_b=0.0,
                    delta_amount=-a.amount,
                )
            )
        elif a is not None and b is not None:
            if abs(b.mwh_per_day - a.mwh_per_day) > 0.5 or abs(b.amount - a.amount) > 0.5:
                rows.append(
                    ActionDiffRow(
                        status="changed",
                        kind=kind,
                        where=where,
                        first_day=first_day,
                        last_day=last_day,
                        mwh_per_day_a=a.mwh_per_day,
                        mwh_per_day_b=b.mwh_per_day,
                        delta_mwh_per_day=b.mwh_per_day - a.mwh_per_day,
                        amount_a=a.amount,
                        amount_b=b.amount,
                        delta_amount=b.amount - a.amount,
                    )
                )
    return tuple(rows)


def diff_whole_book_plans(book_a: Book, book_b: Book) -> WholeBookAttributionDiff:
    """Decompose ``V(book_b) - V(book_a)`` across Price, Physical, Outages, and Limits/Clock."""

    if book_a.days != book_b.days:
        raise ValueError("book_a and book_b must cover identical gas days for attribution diff")
    if book_a.currency != book_b.currency:
        raise ValueError("book_a and book_b must share the same reporting currency")

    res_0 = optimise(book_a)

    # Step 1: Market prices, depth tranches, cash-out rules & discounting worth.
    book_1 = replace(
        book_a,
        markets=book_b.markets,
        cash_out=book_b.cash_out,
        worth=book_b.worth,
    )
    res_1 = optimise(book_1)

    # Step 2: Physical inflows, outflows, links, stores & take floors.
    book_2 = replace(
        book_1,
        inflows=book_b.inflows,
        outflows=book_b.outflows,
        links=book_b.links,
        stores=book_b.stores,
        floors=book_b.floors,
        restrictions=_compatible_restrictions(book_a.restrictions, book_b),
    )
    res_2 = optimise(book_2)

    # Step 3: Restrictions & REMIT outages.
    book_3 = replace(book_2, restrictions=book_b.restrictions)
    res_3 = optimise(book_3)

    # Step 4: Mandate limits & intraday clock bounds -> book_b.
    res_4 = optimise(book_b)

    v0 = res_0.best.value
    v1 = res_1.best.value
    v2 = res_2.best.value
    v3 = res_3.best.value
    v4 = res_4.best.value

    return WholeBookAttributionDiff(
        currency=book_b.currency,
        value_a=v0,
        value_b=v4,
        total_delta_value=v4 - v0,
        price_and_market_delta=v1 - v0,
        physical_book_delta=v2 - v1,
        restrictions_and_outages_delta=v3 - v2,
        limits_and_clock_delta=v4 - v3,
        short_mwh_a=res_0.best.short_mwh,
        short_mwh_b=res_4.best.short_mwh,
        delta_short_mwh=res_4.best.short_mwh - res_0.best.short_mwh,
        action_diffs=_diff_actions(res_0.best.actions, res_4.best.actions),
        result_a=res_0,
        result_b=res_4,
    )
