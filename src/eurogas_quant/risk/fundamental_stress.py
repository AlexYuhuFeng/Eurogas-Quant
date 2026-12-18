"""Unified Fundamentals -> Whole-Book Optimization -> Margin Risk stress loop.

Connects physical fundamental models that previously ran standalone into one deterministic
end-to-end stress evaluation:

1. **Weather Cold-Snap / Wind-Drought (Dunkelflaute) Stress**
   (:func:`run_weather_demand_stress`): evaluates :func:`predict_nonlinear_demand` under a
   baseline vs. stressed temperature/wind regime, translates the incremental regional demand
   surge (scaled by the desk's customer-load share) into firm demand + optional price shock
   inside :class:`whole_book.Book`, re-optimizes the whole book, and jointly stresses
   clearinghouse Initial/Variation Margin (:func:`compute_margin_stress`).
2. **Cross-Border ITP Flow Discrepancy / Physical Supply Cut Stress**
   (:func:`run_itp_supply_stress`): translates reconciled ITP border anomalies
   (:class:`ReconciledEdgeDay`) into explicit :class:`whole_book.Restriction` link caps,
   re-optimizes the whole book, and evaluates clearinghouse margin impact under the resulting
   tightness shock.

Pure domain analytics: no DB, no HTTP, no clock. Advisory only (``AGENTS.md`` Rule 8).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from eurogas_quant.fundamentals.itp_reconciliation import ReconciledEdgeDay
from eurogas_quant.optimization.whole_book import (
    Book,
    Market,
    MarketTranche,
    Outflow,
    Restriction,
    Result,
    optimise,
)
from eurogas_quant.research.nonlinear_demand import (
    FittedNonlinearDemandModel,
    predict_nonlinear_demand,
)
from eurogas_quant.risk.margin_stress import (
    ClearedPosition,
    MarginScenario,
    MarginStressReport,
    compute_margin_stress,
)


@dataclass(frozen=True, slots=True)
class WeatherStressInput:
    """One gas day's baseline vs. stressed weather & renewable generation conditions."""

    gas_day: date
    baseline_temperature_c: float
    stressed_temperature_c: float
    baseline_power_load_gw: float | None = None
    stressed_power_load_gw: float | None = None
    baseline_wind_gw: float | None = None
    stressed_wind_gw: float | None = None
    baseline_solar_gw: float | None = None
    stressed_solar_gw: float | None = None
    is_holiday: bool = False


@dataclass(frozen=True, slots=True)
class FundamentalStressResult:
    """Joint physical Whole-Book + CCP Margin Stress outcome for a fundamental shock."""

    scenario_name: str
    driver: str  # "weather_demand_shock" | "itp_supply_curtailment"
    hub: str
    baseline_whole_book_value: float
    stressed_whole_book_value: float
    whole_book_pnl_impact: float
    baseline_short_mwh: float
    stressed_short_mwh: float
    incremental_short_mwh: float
    physical_volume_shock_by_day: tuple[tuple[date, float], ...]
    price_shock_pct: float
    margin_stress: MarginStressReport | None
    stressed_result: Result
    human_review_required: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "scenario_name": self.scenario_name,
            "driver": self.driver,
            "hub": self.hub,
            "baseline_whole_book_value": round(self.baseline_whole_book_value, 2),
            "stressed_whole_book_value": round(self.stressed_whole_book_value, 2),
            "whole_book_pnl_impact": round(self.whole_book_pnl_impact, 2),
            "baseline_short_mwh": round(self.baseline_short_mwh, 2),
            "stressed_short_mwh": round(self.stressed_short_mwh, 2),
            "incremental_short_mwh": round(self.incremental_short_mwh, 2),
            "physical_volume_shock_by_day": {
                d.isoformat(): round(v, 2) for d, v in self.physical_volume_shock_by_day
            },
            "price_shock_pct": round(self.price_shock_pct, 4),
            "margin_stress": None if self.margin_stress is None else self.margin_stress.as_dict(),
            "human_review_required": self.human_review_required,
        }


def _shock_book_markets(
    book: Book, *, hub: str | None, price_shock_pct: float
) -> tuple[Market, ...]:
    """Scale market quotes (and depth tranches) by ``1 + price_shock_pct`` on affected hubs."""

    if abs(price_shock_pct) < 1e-12:
        return book.markets
    mult = max(0.01, 1.0 + price_shock_pct)
    out: list[Market] = []
    for m in book.markets:
        if hub is not None and m.node != hub:
            out.append(m)
            continue
        out.append(
            replace(
                m,
                bid=round(m.bid * mult, 6),
                ask=round(m.ask * mult, 6),
                bid_tranches=tuple(
                    MarketTranche(round(tr.price * mult, 6), tr.volume_mwh) for tr in m.bid_tranches
                ),
                ask_tranches=tuple(
                    MarketTranche(round(tr.price * mult, 6), tr.volume_mwh) for tr in m.ask_tranches
                ),
            )
        )
    return tuple(out)


def run_weather_demand_stress(
    book: Book,
    demand_model: FittedNonlinearDemandModel,
    weather_days: Sequence[WeatherStressInput],
    *,
    hub: str,
    desk_load_share: float = 0.05,
    price_shock_pct: float = 0.0,
    im_multiplier: float = 1.25,
    shortfall_penalty_per_mwh: float | None = None,
    cleared_positions: Sequence[ClearedPosition] = (),
    posted_collateral: float = 0.0,
    available_liquidity: float = 0.0,
    scenario_name: str = "cold_snap_dunkelflaute_stress",
) -> FundamentalStressResult:
    """Propagate a nonlinear weather/wind demand shock into Whole-Book LP & CCP Margin Stress."""

    if not (0.0 < desk_load_share <= 1.0):
        raise ValueError("desk_load_share must lie in (0, 1]")
    if not math.isfinite(price_shock_pct) or price_shock_pct <= -1.0:
        raise ValueError("price_shock_pct must be finite and > -1.0")
    if not weather_days:
        raise ValueError("weather_days must be non-empty")

    baseline = optimise(book)
    book_days = set(book.days)
    surge_rows: list[tuple[date, float]] = []
    extra_outflows: list[Outflow] = list(book.outflows)

    for w in weather_days:
        if w.gas_day not in book_days:
            continue
        base_pred = predict_nonlinear_demand(
            demand_model,
            gas_day=w.gas_day,
            temperature_c=w.baseline_temperature_c,
            power_load_gw=w.baseline_power_load_gw,
            wind_gw=w.baseline_wind_gw,
            solar_gw=w.baseline_solar_gw,
            is_holiday=w.is_holiday,
        )
        stress_pred = predict_nonlinear_demand(
            demand_model,
            gas_day=w.gas_day,
            temperature_c=w.stressed_temperature_c,
            power_load_gw=w.stressed_power_load_gw,
            wind_gw=w.stressed_wind_gw,
            solar_gw=w.stressed_solar_gw,
            is_holiday=w.is_holiday,
        )
        delta_mwh = max(0.0, stress_pred.predicted_demand_mwh - base_pred.predicted_demand_mwh)
        desk_surge = delta_mwh * desk_load_share
        surge_rows.append((w.gas_day, desk_surge))
        if desk_surge > 1e-6:
            extra_outflows.append(
                Outflow(
                    outflow_id=f"stress_weather:{hub}",
                    kind="obligation",
                    node=hub,
                    day=w.gas_day,
                    maximum_mwh=desk_surge,
                    firm_mwh=desk_surge,
                    value_per_mwh=0.0,
                    shortfall_cost_per_mwh=shortfall_penalty_per_mwh,
                    priced=False,
                    label=f"Weather demand surge ({stress_pred.active_regime})",
                )
            )

    stressed_book = replace(
        book,
        outflows=tuple(extra_outflows),
        markets=_shock_book_markets(book, hub=None, price_shock_pct=price_shock_pct),
    )
    stressed = optimise(stressed_book)

    margin_rep: MarginStressReport | None = None
    if cleared_positions:
        margin_rep = compute_margin_stress(
            positions=cleared_positions,
            posted_collateral=posted_collateral,
            available_liquidity=available_liquidity,
            reporting_currency=book.currency,
            scenarios=(
                MarginScenario(
                    name=scenario_name,
                    price_shock_pct=price_shock_pct,
                    im_multiplier=im_multiplier,
                ),
            ),
        )

    return FundamentalStressResult(
        scenario_name=scenario_name,
        driver="weather_demand_shock",
        hub=hub,
        baseline_whole_book_value=baseline.best.value,
        stressed_whole_book_value=stressed.best.value,
        whole_book_pnl_impact=stressed.best.value - baseline.best.value,
        baseline_short_mwh=baseline.best.short_mwh,
        stressed_short_mwh=stressed.best.short_mwh,
        incremental_short_mwh=max(0.0, stressed.best.short_mwh - baseline.best.short_mwh),
        physical_volume_shock_by_day=tuple(surge_rows),
        price_shock_pct=price_shock_pct,
        margin_stress=margin_rep,
        stressed_result=stressed,
    )


def run_itp_supply_stress(
    book: Book,
    reconciled_days: Sequence[ReconciledEdgeDay],
    *,
    edge_to_link_id: Mapping[str, str],
    hub: str,
    use_min_channel_on_discrepancy: bool = True,
    price_shock_pct: float = 0.0,
    im_multiplier: float = 1.35,
    cleared_positions: Sequence[ClearedPosition] = (),
    posted_collateral: float = 0.0,
    available_liquidity: float = 0.0,
    scenario_name: str = "itp_border_curtailment_stress",
) -> FundamentalStressResult:
    """Convert reconciled ITP border flow anomalies into Whole-Book link caps + Margin Stress."""

    baseline = optimise(book)
    book_days = set(book.days)
    link_caps: dict[tuple[str, date], float] = {
        (lk.link_id, lk.day): lk.capacity_mwh for lk in book.links
    }
    extra_restrictions: list[Restriction] = list(book.restrictions)
    cut_rows: list[tuple[date, float]] = []

    for idx, row in enumerate(reconciled_days):
        if row.gas_day not in book_days:
            continue
        link_id = edge_to_link_id.get(row.edge_id)
        if not link_id or (link_id, row.gas_day) not in link_caps:
            continue
        # Convert GWh/d -> MWh/d (1 GWh = 1,000 MWh).
        if use_min_channel_on_discrepancy and row.discrepancy_alert and row.channel_values:
            avail_mwh = min(val for _k, val in row.channel_values) * 1000.0
        elif row.reconciled_gwh_d is not None:
            avail_mwh = row.reconciled_gwh_d * 1000.0
        else:
            continue
        nominal = link_caps[(link_id, row.gas_day)]
        cap_mwh = max(0.0, min(nominal, avail_mwh))
        cut_mwh = max(0.0, nominal - cap_mwh)
        cut_rows.append((row.gas_day, cut_mwh))
        if cut_mwh > 1e-6:
            extra_restrictions.append(
                Restriction(
                    restriction_id=f"itp_stress:{row.edge_id}:{idx}",
                    target="link",
                    target_id=link_id,
                    first_day=row.gas_day,
                    last_day=row.gas_day,
                    maximum_mwh=cap_mwh,
                    label=f"ITP {row.display_name} conservative flow cap",
                    kind="itp_discrepancy" if row.discrepancy_alert else "itp_flow_cap",
                )
            )

    stressed_book = replace(
        book,
        restrictions=tuple(extra_restrictions),
        markets=_shock_book_markets(book, hub=None, price_shock_pct=price_shock_pct),
    )
    stressed = optimise(stressed_book)

    margin_rep: MarginStressReport | None = None
    if cleared_positions:
        margin_rep = compute_margin_stress(
            positions=cleared_positions,
            posted_collateral=posted_collateral,
            available_liquidity=available_liquidity,
            reporting_currency=book.currency,
            scenarios=(
                MarginScenario(
                    name=scenario_name,
                    price_shock_pct=price_shock_pct,
                    im_multiplier=im_multiplier,
                ),
            ),
        )

    return FundamentalStressResult(
        scenario_name=scenario_name,
        driver="itp_supply_curtailment",
        hub=hub,
        baseline_whole_book_value=baseline.best.value,
        stressed_whole_book_value=stressed.best.value,
        whole_book_pnl_impact=stressed.best.value - baseline.best.value,
        baseline_short_mwh=baseline.best.short_mwh,
        stressed_short_mwh=stressed.best.short_mwh,
        incremental_short_mwh=max(0.0, stressed.best.short_mwh - baseline.best.short_mwh),
        physical_volume_shock_by_day=tuple(cut_rows),
        price_shock_pct=price_shock_pct,
        margin_stress=margin_rep,
        stressed_result=stressed,
    )
