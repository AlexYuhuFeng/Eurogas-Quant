"""Bidirectional LNG MILP <-> Whole-Book LP coupling and storage extrinsic closing anchor.

Bridges three institutional optimization layers that previously solved in isolation:

1. **Whole-Book LP -> LNG Fleet MILP (Nodal Shadow Prices)**: extracts gauge-invariant
   marginal nodal values ``(day, hub) -> EUR/MWh`` from HiGHS LP duals
   (:func:`whole_book.nodal_shadow_prices`) and injects them into each terminal's
   ``sendout_price_by_day`` so vessel diversion, steaming speed, and berth timing respect
   downstream pipeline congestion, storage ratchets, take-or-pay floors, and trade limits.
2. **LNG Fleet MILP -> Whole-Book LP (Coupled Physical Evaluation)**: injects the MILP's
   optimal discrete cargo arrivals (``terminal_id``, ``speed_mode``, ``berth_day``,
   boil-off-adjusted ``delivered_energy_mwh``) and terminal tank/send-out constraints back
   into :class:`whole_book.Book` and solves the full multi-day portfolio network, with
   damped fixed-point iterations until discrete assignments converge.
3. **Storage Extrinsic -> Whole-Book Closing Value Anchor (Explicit Opt-In)**: computes the
   marginal continuation value ``dV_RI / dI_0`` of ending storage inventory from the
   two-factor Rolling Intrinsic engine (:mod:`storage_extrinsic`) so multi-week whole-book
   runs can explicitly anchor terminal stock against seasonal extrinsic optionality without
   ever silently overriding the default next-day hub mark (``docs/DECISIONS.md``).

Pure domain optimization: no DB, no HTTP, no clock. Advisory only (``AGENTS.md`` Rule 8).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from eurogas_quant.lng.milp_optimizer import (
    LngCargoInput,
    LngMilpResult,
    LngTerminalInput,
    VoyageSpeedOption,
    optimize_lng_fleet_milp,
)
from eurogas_quant.optimization.storage import (
    StorageFacility,
    StoragePeriod,
    optimize_storage_dispatch,
)
from eurogas_quant.optimization.storage_extrinsic import (
    TwoFactorCurveParams,
    _run_rolling_intrinsic,
    _WarmRollingHighs,
    simulate_two_factor_forward_curves,
)
from eurogas_quant.optimization.whole_book import (
    Book,
    Inflow,
    Link,
    Result,
    Store,
    nodal_shadow_prices,
    optimise,
)


@dataclass(frozen=True, slots=True)
class ExtrinsicClosingAnchor:
    """Explicit opt-in marginal continuation value of a store's closing stock."""

    store_id: str
    anchor_inventory_mwh: float
    intrinsic_shadow_price_per_mwh: float
    rolling_intrinsic_marginal_value_per_mwh: float
    extrinsic_uplift_per_mwh: float
    method: str
    anchored_store: Store

    def as_dict(self) -> dict[str, Any]:
        return {
            "store_id": self.store_id,
            "anchor_inventory_mwh": round(self.anchor_inventory_mwh, 3),
            "intrinsic_shadow_price_per_mwh": round(self.intrinsic_shadow_price_per_mwh, 6),
            "rolling_intrinsic_marginal_value_per_mwh": round(
                self.rolling_intrinsic_marginal_value_per_mwh, 6
            ),
            "extrinsic_uplift_per_mwh": round(self.extrinsic_uplift_per_mwh, 6),
            "method": self.method,
        }


def anchor_store_closing_to_extrinsic(
    store: Store,
    post_horizon_periods: Sequence[StoragePeriod],
    *,
    curve_params: TwoFactorCurveParams | None = None,
    anchor_inventory_mwh: float | None = None,
    rolling_intrinsic_paths: int = 32,
    bump_mwh: float | None = None,
    seed: int = 42,
    rebalance_bid_ask_per_mwh: float = 0.0,
) -> ExtrinsicClosingAnchor:
    """Compute marginal continuation value ``dV_RI / dI_0`` and anchor closing stock value.

    Uses common random numbers and a single shared :class:`_WarmRollingHighs` solver across the
    central inventory bump ``(I_0 + h, I_0 - h)`` clamped inside ``[minimum_mwh, maximum_mwh]``.
    """

    if not post_horizon_periods:
        raise ValueError("post_horizon_periods must be non-empty")
    params = curve_params or TwoFactorCurveParams()
    inv0 = store.opening_mwh if anchor_inventory_mwh is None else float(anchor_inventory_mwh)
    if not (store.minimum_mwh <= inv0 <= store.maximum_mwh):
        raise ValueError(
            "anchor_inventory_mwh must lie within [store.minimum_mwh, store.maximum_mwh]"
        )

    span = store.maximum_mwh - store.minimum_mwh
    if span <= 1e-9:
        first_price = float(post_horizon_periods[0].market_price_gbp_mwh)
        return ExtrinsicClosingAnchor(
            store_id=store.store_id,
            anchor_inventory_mwh=inv0,
            intrinsic_shadow_price_per_mwh=first_price,
            rolling_intrinsic_marginal_value_per_mwh=first_price,
            extrinsic_uplift_per_mwh=0.0,
            method="degenerate_zero_working_gas",
            anchored_store=replace(store, closing_value_per_mwh=round(first_price, 6)),
        )

    step_h = (
        float(bump_mwh)
        if bump_mwh is not None
        else max(1.0, min(0.02 * span, 0.25 * max(store.maximum_mwh - store.minimum_mwh, 1.0)))
    )
    if not math.isfinite(step_h) or step_h <= 0.0:
        raise ValueError("bump_mwh must be finite and positive")
    inv_up = min(store.maximum_mwh, inv0 + step_h)
    inv_dn = max(store.minimum_mwh, inv0 - step_h)
    denom = inv_up - inv_dn
    if denom <= 1e-9:
        raise ValueError("inventory bounds leave no room for a continuation-value bump")

    def _facility_at(initial_inv: float) -> StorageFacility:
        return StorageFacility(
            initial_inventory_mwh=initial_inv,
            minimum_inventory_mwh=store.minimum_mwh,
            maximum_inventory_mwh=store.maximum_mwh,
            maximum_injection_mwh=store.injection_limit_mwh,
            maximum_withdrawal_mwh=store.withdrawal_limit_mwh,
            injection_efficiency=store.injection_efficiency,
            withdrawal_efficiency=store.withdrawal_efficiency,
            injection_cost_gbp_mwh=store.injection_cost_per_mwh,
            withdrawal_cost_gbp_mwh=store.withdrawal_cost_per_mwh,
            ratchet_segments=store.ratchet_segments,
        )

    periods_list = list(post_horizon_periods)
    # Intrinsic marginal continuation value via central difference (exact even at boundary kinks).
    intr_up = optimize_storage_dispatch(_facility_at(inv_up), periods_list, solver="highs")
    intr_dn = optimize_storage_dispatch(_facility_at(inv_dn), periods_list, solver="highs")
    if intr_up.status != "optimal" or intr_dn.status != "optimal":
        raise ValueError("post-horizon intrinsic storage dispatch did not solve optimally")
    assert intr_up.objective_value_gbp is not None and intr_dn.objective_value_gbp is not None
    intrinsic_marginal = (intr_up.objective_value_gbp - intr_dn.objective_value_gbp) / denom

    # Zero-volatility fast path: rolling intrinsic equals intrinsic identically.
    if params.short_vol <= 1e-12 and params.long_vol <= 1e-12:
        anchored = replace(store, closing_value_per_mwh=round(intrinsic_marginal, 6))
        return ExtrinsicClosingAnchor(
            store_id=store.store_id,
            anchor_inventory_mwh=inv0,
            intrinsic_shadow_price_per_mwh=intrinsic_marginal,
            rolling_intrinsic_marginal_value_per_mwh=intrinsic_marginal,
            extrinsic_uplift_per_mwh=0.0,
            method="intrinsic_lp_marginal_continuation",
            anchored_store=anchored,
        )

    initial_curve = [float(p.market_price_gbp_mwh) for p in periods_list]
    curves = simulate_two_factor_forward_curves(
        initial_curve, params, n_paths=rolling_intrinsic_paths, seed=seed
    )
    n_steps = len(periods_list)
    fac_up = _facility_at(inv_up)
    fac_dn = _facility_at(inv_dn)
    shared_solver = _WarmRollingHighs(fac_up, n_steps) if n_steps > 1 else None
    val_up, _ = _run_rolling_intrinsic(
        fac_up,
        periods_list,
        curves,
        dt_years=params.dt_years,
        discount_rate=params.discount_rate,
        rebalance_bid_ask_per_mwh=rebalance_bid_ask_per_mwh,
        warm_solver=shared_solver,
    )
    val_dn, _ = _run_rolling_intrinsic(
        fac_dn,
        periods_list,
        curves,
        dt_years=params.dt_years,
        discount_rate=params.discount_rate,
        rebalance_bid_ask_per_mwh=rebalance_bid_ask_per_mwh,
        warm_solver=shared_solver,
    )
    ri_marginal = (val_up - val_dn) / denom
    anchored = replace(store, closing_value_per_mwh=round(ri_marginal, 6))
    return ExtrinsicClosingAnchor(
        store_id=store.store_id,
        anchor_inventory_mwh=inv0,
        intrinsic_shadow_price_per_mwh=intrinsic_marginal,
        rolling_intrinsic_marginal_value_per_mwh=ri_marginal,
        extrinsic_uplift_per_mwh=ri_marginal - intrinsic_marginal,
        method="rolling_intrinsic_marginal_continuation",
        anchored_store=anchored,
    )


def anchor_book_stores_to_extrinsic(
    book: Book,
    post_horizon_periods_by_store: Mapping[str, Sequence[StoragePeriod]],
    *,
    curve_params: TwoFactorCurveParams | None = None,
    rolling_intrinsic_paths: int = 32,
    seed: int = 42,
    rebalance_bid_ask_per_mwh: float = 0.0,
) -> tuple[Book, tuple[ExtrinsicClosingAnchor, ...]]:
    """Anchor every store present in ``post_horizon_periods_by_store`` to its extrinsic value."""

    updated_stores: list[Store] = []
    anchors: list[ExtrinsicClosingAnchor] = []
    for store in book.stores:
        periods = post_horizon_periods_by_store.get(store.store_id)
        if not periods:
            updated_stores.append(store)
            continue
        anchor = anchor_store_closing_to_extrinsic(
            store,
            periods,
            curve_params=curve_params,
            rolling_intrinsic_paths=rolling_intrinsic_paths,
            seed=seed,
            rebalance_bid_ask_per_mwh=rebalance_bid_ask_per_mwh,
        )
        anchors.append(anchor)
        updated_stores.append(anchor.anchored_store)
    return replace(book, stores=tuple(updated_stores)), tuple(anchors)


@dataclass(frozen=True, slots=True)
class CoupledIteration:
    """Telemetry for one iteration of Whole-Book LP <-> LNG MILP price coordination."""

    iteration: int
    assignment_signature: tuple[tuple[str, str, str, int], ...]
    milp_margin_eur: float
    coupled_whole_book_value: float
    incremental_value_over_baseline: float
    max_shadow_price_delta: float


@dataclass(frozen=True, slots=True)
class CoupledLngWholeBookResult:
    """Joint LNG MILP + Whole-Book LP coupled optimization outcome (advisory only)."""

    converged: bool
    iterations_run: int
    baseline_whole_book: Result
    coupled_whole_book: Result | None
    milp_result: LngMilpResult
    incremental_whole_book_value: float | None
    nodal_shadow_prices_used: Mapping[tuple[date, str], float]
    iteration_trace: tuple[CoupledIteration, ...]
    human_review_required: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "converged": self.converged,
            "iterations_run": self.iterations_run,
            "baseline_best_value": self.baseline_whole_book.best.value,
            "coupled_best_value": (
                None if self.coupled_whole_book is None else self.coupled_whole_book.best.value
            ),
            "incremental_whole_book_value": (
                None
                if self.incremental_whole_book_value is None
                else round(self.incremental_whole_book_value, 2)
            ),
            "milp_result": self.milp_result.as_dict(),
            "nodal_shadow_prices_used": {
                f"{day.isoformat()}:{hub}": round(price, 4)
                for (day, hub), price in sorted(self.nodal_shadow_prices_used.items())
            },
            "iteration_trace": [
                {
                    "iteration": it.iteration,
                    "assignments": [
                        {
                            "cargo_id": cid,
                            "terminal_id": tid,
                            "speed_mode": mode,
                            "berth_day": bday,
                        }
                        for cid, tid, mode, bday in it.assignment_signature
                    ],
                    "milp_margin_eur": round(it.milp_margin_eur, 2),
                    "coupled_whole_book_value": round(it.coupled_whole_book_value, 2),
                    "incremental_value_over_baseline": round(it.incremental_value_over_baseline, 2),
                    "max_shadow_price_delta": round(it.max_shadow_price_delta, 4),
                }
                for it in self.iteration_trace
            ],
            "human_review_required": self.human_review_required,
        }


def _apply_shadow_prices_to_terminals(
    terminals: Sequence[LngTerminalInput],
    days: Sequence[date],
    shadow_prices: Mapping[tuple[date, str], float],
) -> tuple[LngTerminalInput, ...]:
    """Inject Whole-Book nodal shadow prices into each terminal's daily send-out curve."""

    updated: list[LngTerminalInput] = []
    for term in terminals:
        day_prices: dict[int, float] = dict(term.sendout_price_by_day or {})
        matched_prices: list[float] = []
        for day_idx, day in enumerate(days):
            val = shadow_prices.get((day, term.hub))
            if val is not None and math.isfinite(val):
                day_prices[day_idx] = float(val)
                matched_prices.append(float(val))
        # Keep terminal hub_price_eur_mwh for post-horizon residual stock & switching spread
        # reference unless all days were shadow-priced and no explicit hub price override exists.
        updated.append(
            replace(
                term,
                sendout_price_by_day=day_prices if day_prices else term.sendout_price_by_day,
            )
        )
    return tuple(updated)


def _inject_milp_assignments_into_book(
    book: Book,
    milp_result: LngMilpResult,
    cargoes: Mapping[str, LngCargoInput],
    terminals: Mapping[str, LngTerminalInput],
) -> Book:
    """Materialize MILP cargo unloads, terminal tanks, and daily send-out links into ``book``."""

    days = book.days
    horizon_len = len(days)
    active_assignments = [a for a in milp_result.assignments if 0 <= a.berth_day < horizon_len]
    if not active_assignments:
        return book

    existing_store_ids = {s.store_id for s in book.stores}
    existing_inflow_ids = {(i.inflow_id, i.day) for i in book.inflows}
    existing_link_ids = {(lk.link_id, lk.day) for lk in book.links}

    new_inflows: list[Inflow] = list(book.inflows)
    new_links: list[Link] = list(book.links)
    new_stores: list[Store] = list(book.stores)

    used_terminals = sorted({a.terminal_id for a in active_assignments})
    for tid in used_terminals:
        term = terminals[tid]
        tank_node = f"lng_terminal:{tid}"
        store_id = f"lng_tank:{tid}"
        if store_id not in existing_store_ids:
            new_stores.append(
                Store(
                    store_id=store_id,
                    node=tank_node,
                    opening_mwh=term.initial_tank_mwh,
                    maximum_mwh=term.tank_capacity_mwh,
                    injection_limit_mwh=term.tank_capacity_mwh,
                    withdrawal_limit_mwh=term.max_sendout_mwh_per_day,
                    minimum_mwh=term.heel_min_mwh,
                    closing_minimum_mwh=term.heel_min_mwh,
                    closing_value_per_mwh=term.hub_price_eur_mwh,
                    label=f"LNG Tank {tid}",
                )
            )
            existing_store_ids.add(store_id)
        for day in days:
            link_id = f"lng_sendout:{tid}"
            if (link_id, day) not in existing_link_ids:
                new_links.append(
                    Link(
                        link_id=link_id,
                        source=tank_node,
                        target=term.hub,
                        day=day,
                        capacity_mwh=term.max_sendout_mwh_per_day,
                        cost_per_mwh=0.0,
                        level="held",
                        label=f"LNG Send-Out {tid} -> {term.hub}",
                    )
                )
                existing_link_ids.add((link_id, day))

    for asgn in active_assignments:
        cargo = cargoes[asgn.cargo_id]
        unload_day = days[asgn.berth_day]
        tank_node = f"lng_terminal:{asgn.terminal_id}"
        fob_total = cargo.loaded_energy_mwh * cargo.fob_cost_eur_mwh
        total_cargo_cost = (
            fob_total + asgn.voyage_cost_eur + asgn.demurrage_cost_eur + asgn.regas_cost_eur
        )
        unit_cost = (
            total_cargo_cost / asgn.delivered_energy_mwh
            if asgn.delivered_energy_mwh > 1e-6
            else 0.0
        )
        inflow_id = f"lng_cargo:{asgn.cargo_id}"
        if (inflow_id, unload_day) not in existing_inflow_ids:
            new_inflows.append(
                Inflow(
                    inflow_id=inflow_id,
                    kind="lng",
                    node=tank_node,
                    day=unload_day,
                    maximum_mwh=asgn.delivered_energy_mwh,
                    minimum_mwh=asgn.delivered_energy_mwh,
                    cost_per_mwh=round(unit_cost, 6),
                    priced=True,
                    label=f"LNG Cargo {asgn.cargo_id} ({asgn.speed_mode})",
                )
            )
            existing_inflow_ids.add((inflow_id, unload_day))

    return replace(
        book,
        inflows=tuple(new_inflows),
        links=tuple(new_links),
        stores=tuple(new_stores),
    )


def couple_lng_milp_with_whole_book(
    book: Book,
    cargoes: Sequence[LngCargoInput],
    terminals: Sequence[LngTerminalInput],
    voyage_options: Sequence[VoyageSpeedOption],
    *,
    horizon_days: int | None = None,
    max_anchorage_wait_days: int = 7,
    must_deliver_all: bool = True,
    eur_usd_fx: float = 1.08,
    max_iterations: int = 3,
    damping: float = 0.5,
    mip_rel_gap: float | None = None,
) -> CoupledLngWholeBookResult:
    """Iteratively couple Whole-Book LP nodal shadow prices with the LNG Fleet MILP.

    1. Solves baseline ``book`` and extracts nodal shadow prices ``(day, hub) -> EUR/MWh``.
    2. Runs :func:`optimize_lng_fleet_milp` using shadow-priced terminal send-out curves.
    3. Materializes the MILP's discrete cargo schedule into ``book`` and re-solves
       :func:`whole_book.optimise` to verify downstream pipeline/storage/limit feasibility.
    4. Repeats with damped shadow-price updates up to ``max_iterations``, returning the
       highest-value coupled plan and convergence trace.
    """

    if max_iterations < 1 or max_iterations > 10:
        raise ValueError("max_iterations must be in [1, 10]")
    if not (0.0 < damping <= 1.0):
        raise ValueError("damping must lie in (0, 1]")

    eff_horizon = max(len(book.days), horizon_days or len(book.days))
    baseline = optimise(book)
    baseline_value = baseline.best.value
    current_shadows = nodal_shadow_prices(book, key=baseline.best.key)

    cargo_map = {c.cargo_id: c for c in cargoes}
    term_map = {t.terminal_id: t for t in terminals}

    trace: list[CoupledIteration] = []
    prev_sig: tuple[tuple[str, str, str, int], ...] | None = None
    best_coupled_wb: Result | None = None
    best_milp: LngMilpResult | None = None
    best_shadows: dict[tuple[date, str], float] = dict(current_shadows)
    best_incremental = -math.inf
    converged = False

    for iteration in range(1, max_iterations + 1):
        shadow_terms = _apply_shadow_prices_to_terminals(terminals, book.days, current_shadows)
        milp_res = optimize_lng_fleet_milp(
            cargoes,
            shadow_terms,
            voyage_options,
            horizon_days=eff_horizon,
            max_anchorage_wait_days=max_anchorage_wait_days,
            must_deliver_all=must_deliver_all,
            eur_usd_fx=eur_usd_fx,
            mip_rel_gap=mip_rel_gap,
        )
        if not milp_res.feasible:
            return CoupledLngWholeBookResult(
                converged=False,
                iterations_run=iteration,
                baseline_whole_book=baseline,
                coupled_whole_book=best_coupled_wb,
                milp_result=milp_res if best_milp is None else best_milp,
                incremental_whole_book_value=(
                    None if best_coupled_wb is None else best_incremental
                ),
                nodal_shadow_prices_used=best_shadows,
                iteration_trace=tuple(trace),
            )

        sig = tuple(
            (a.cargo_id, a.terminal_id, a.speed_mode, a.berth_day) for a in milp_res.assignments
        )
        coupled_book = _inject_milp_assignments_into_book(book, milp_res, cargo_map, term_map)
        coupled_wb = optimise(coupled_book)
        inc_val = round(coupled_wb.best.value - baseline_value, 2)

        next_raw_shadows = nodal_shadow_prices(coupled_book, key=coupled_wb.best.key)
        max_delta = 0.0
        blended: dict[tuple[date, str], float] = {}
        for key_dh, old_p in current_shadows.items():
            new_p = next_raw_shadows.get(key_dh, old_p)
            max_delta = max(max_delta, abs(new_p - old_p))
            blended[key_dh] = (1.0 - damping) * old_p + damping * new_p

        trace.append(
            CoupledIteration(
                iteration=iteration,
                assignment_signature=sig,
                milp_margin_eur=milp_res.total_portfolio_margin_eur,
                coupled_whole_book_value=coupled_wb.best.value,
                incremental_value_over_baseline=inc_val,
                max_shadow_price_delta=max_delta,
            )
        )

        if best_coupled_wb is None or inc_val > best_incremental + 1e-6:
            best_coupled_wb = coupled_wb
            best_milp = milp_res
            best_shadows = dict(current_shadows)
            best_incremental = inc_val

        if prev_sig is not None and sig == prev_sig:
            converged = True
            break
        if iteration == 1 and max_delta < 1e-3:
            converged = True
            break

        prev_sig = sig
        current_shadows = blended

    assert best_milp is not None
    return CoupledLngWholeBookResult(
        converged=converged,
        iterations_run=len(trace),
        baseline_whole_book=baseline,
        coupled_whole_book=best_coupled_wb,
        milp_result=best_milp,
        incremental_whole_book_value=(None if best_coupled_wb is None else best_incremental),
        nodal_shadow_prices_used=best_shadows,
        iteration_trace=tuple(trace),
    )
