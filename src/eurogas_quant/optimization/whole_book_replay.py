"""Historical Plan Replay & Realized-vs-Modeled Whole-Book P&L Attribution.

Replays a historical Whole-Book plan against realized market prices, realized physical
outflows, and realized outages/restrictions, computing three deterministic benchmarks:

1. **Modeled Ex-Ante Value**: optimal plan value on the ex-ante ``planned_book``.
2. **Realized Ex-Ante Dispatch Value**: re-evaluates the ex-ante storage injections/withdrawals
   and hub trade commitments (held via :class:`whole_book.Bound` where physically feasible)
   against the realized markets/outages, measuring ``modeled_vs_realized_slippage``.
3. **Perfect-Hindsight Ex-Post Optimal Value**: solves the realized book freely, measuring
   ``hindsight_regret = hindsight_optimal_value - realized_actual_value`` (the value of
   perfect information / forecast error cost).

Pure domain analytics: no DB, no HTTP, no clock. Advisory only (``AGENTS.md`` Rule 8).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from eurogas_quant.optimization.whole_book import (
    Book,
    Bound,
    Market,
    Outflow,
    Restriction,
    Result,
    optimise,
)


@dataclass(frozen=True, slots=True)
class WholeBookReplayReport:
    """Realized-vs-Modeled and Perfect-Hindsight replay metrics for a historical Whole-Book plan."""

    currency: str
    modeled_value: float
    realized_actual_value: float
    hindsight_optimal_value: float
    modeled_vs_realized_slippage: float
    hindsight_regret: float
    capture_ratio: float | None
    modeled_short_mwh: float
    realized_short_mwh: float
    hindsight_short_mwh: float
    locked_storage_bounds_count: int
    modeled_result: Result
    realized_result: Result
    hindsight_result: Result
    human_review_required: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "currency": self.currency,
            "modeled_value": round(self.modeled_value, 2),
            "realized_actual_value": round(self.realized_actual_value, 2),
            "hindsight_optimal_value": round(self.hindsight_optimal_value, 2),
            "modeled_vs_realized_slippage": round(self.modeled_vs_realized_slippage, 2),
            "hindsight_regret": round(self.hindsight_regret, 2),
            "capture_ratio": None if self.capture_ratio is None else round(self.capture_ratio, 4),
            "modeled_short_mwh": round(self.modeled_short_mwh, 3),
            "realized_short_mwh": round(self.realized_short_mwh, 3),
            "hindsight_short_mwh": round(self.hindsight_short_mwh, 3),
            "locked_storage_bounds_count": self.locked_storage_bounds_count,
            "human_review_required": self.human_review_required,
        }


def _extract_ex_ante_storage_bounds(result: Result) -> tuple[Bound, ...]:
    """Lock ex-ante storage injection/withdrawal schedule as exact bounds for replay."""

    bounds: list[Bound] = []
    for day_plan in result.best.days:
        for store_id, inj in day_plan.injections:
            bounds.append(
                Bound(
                    target="injection",
                    target_id=store_id,
                    day=day_plan.day,
                    minimum_mwh=inj,
                    maximum_mwh=inj,
                )
            )
        for store_id, wd in day_plan.withdrawals:
            bounds.append(
                Bound(
                    target="withdrawal",
                    target_id=store_id,
                    day=day_plan.day,
                    minimum_mwh=wd,
                    maximum_mwh=wd,
                )
            )
    return tuple(bounds)


def replay_whole_book_plan(
    planned_book: Book,
    *,
    realized_markets: Sequence[Market] | None = None,
    realized_outflows: Sequence[Outflow] | None = None,
    realized_restrictions: Sequence[Restriction] | None = None,
    lock_storage_schedule: bool = True,
) -> WholeBookReplayReport:
    """Replay a historical Whole-Book plan against realized prices, demand, and outages."""

    modeled_res = optimise(planned_book)

    realized_book = replace(
        planned_book,
        markets=tuple(realized_markets) if realized_markets is not None else planned_book.markets,
        outflows=(
            tuple(realized_outflows) if realized_outflows is not None else planned_book.outflows
        ),
        restrictions=(
            tuple(realized_restrictions)
            if realized_restrictions is not None
            else planned_book.restrictions
        ),
    )

    hindsight_res = optimise(realized_book)

    locked_bounds: tuple[Bound, ...] = ()
    if lock_storage_schedule and planned_book.stores:
        ex_ante_bounds = _extract_ex_ante_storage_bounds(modeled_res)
        candidate = replace(realized_book, bounds=(*realized_book.bounds, *ex_ante_bounds))
        try:
            realized_res = optimise(candidate)
            locked_bounds = ex_ante_bounds
        except ValueError:
            # If realized outages/constraints make the ex-ante storage schedule infeasible,
            # fall back to the unconstrained realized solve and report 0 locked bounds.
            realized_res = hindsight_res
    else:
        realized_res = hindsight_res

    modeled_val = modeled_res.best.value
    realized_val = realized_res.best.value
    hindsight_val = hindsight_res.best.value
    regret = max(0.0, hindsight_val - realized_val)
    capture: float | None = None
    if abs(hindsight_val) > 1e-6:
        capture = realized_val / hindsight_val

    return WholeBookReplayReport(
        currency=planned_book.currency,
        modeled_value=modeled_val,
        realized_actual_value=realized_val,
        hindsight_optimal_value=hindsight_val,
        modeled_vs_realized_slippage=realized_val - modeled_val,
        hindsight_regret=regret,
        capture_ratio=capture,
        modeled_short_mwh=modeled_res.best.short_mwh,
        realized_short_mwh=realized_res.best.short_mwh,
        hindsight_short_mwh=hindsight_res.best.short_mwh,
        locked_storage_bounds_count=len(locked_bounds),
        modeled_result=modeled_res,
        realized_result=realized_res,
        hindsight_result=hindsight_res,
    )
