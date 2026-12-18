"""Wave 1 solver performance & compute-kernel parity tests.

Verifies that every Wave 1 optimization preserves exact mathematical parity:
1. Persistent warm-started HiGHS LP reuse (``_WarmLp``) in ``whole_book`` matches cold solves
   across multi-day holds, cash-out labels, store losses, unplaced two-pass solves, and
   infeasible holds.
2. Complementary-slackness pre-screening in ``whole_book.optimise`` skips redundant ablation
   solves for strictly non-binding restrictions while matching exact restriction costs.
3. Shared ``_WarmRollingHighs`` + single-pass unit-factor simulation in
   ``compute_storage_extrinsic_greeks`` matches independent per-bump valuations.
4. Exact dominated-candidate and maximal berth-clique pruning + ``mip_rel_gap`` / dual-bound
   diagnostics in ``milp_optimizer`` preserve optimality and time-limit safety.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from eurogas_quant.lng.milp_optimizer import (
    LngCargoInput,
    LngTerminalInput,
    VoyageSpeedOption,
    _prune_berth_cliques,
    optimize_lng_fleet_milp,
)
from eurogas_quant.optimization.storage import StorageFacility, StoragePeriod
from eurogas_quant.optimization.storage_extrinsic import (
    TwoFactorCurveParams,
    _run_rolling_intrinsic,
    compute_storage_extrinsic_greeks,
    simulate_two_factor_forward_curves,
)
from eurogas_quant.optimization.whole_book import (
    Book,
    CashOut,
    Hold,
    Inflow,
    Link,
    Market,
    Outflow,
    Restriction,
    Store,
    _Run,
    hold_costs,
    optimise,
)

D1 = date(2026, 11, 1)
D2 = D1 + timedelta(days=1)
D3 = D1 + timedelta(days=2)


def _sample_multi_day_book(
    *,
    restrictions: tuple[Restriction, ...] = (),
    with_cash_out: bool = True,
) -> Book:
    days = (D1, D2, D3)
    inflows = tuple(
        Inflow(
            "supply-1",
            "contract",
            "TTF",
            d,
            maximum_mwh=500.0,
            minimum_mwh=200.0,
            cost_per_mwh=28.0 + i,
            scheduled_mwh=300.0,
        )
        for i, d in enumerate(days)
    )
    outflows = tuple(
        Outflow(
            "demand-1",
            "obligation",
            "THE",
            d,
            maximum_mwh=350.0,
            firm_mwh=250.0,
            value_per_mwh=42.0,
        )
        for d in days
    )
    links = tuple(
        Link("pipe-1", "TTF", "THE", d, capacity_mwh=600.0, cost_per_mwh=1.2) for d in days
    )
    markets = tuple(
        Market("TTF", d, bid=30.0 + i, ask=31.0 + i, max_buy_mwh=400.0, max_sell_mwh=400.0)
        for i, d in enumerate(days)
    ) + tuple(
        Market("THE", d, bid=33.0 + i, ask=34.5 + i, max_buy_mwh=400.0, max_sell_mwh=400.0)
        for i, d in enumerate(days)
    )
    stores = (
        Store(
            "cavern-1",
            "TTF",
            opening_mwh=400.0,
            maximum_mwh=1000.0,
            injection_limit_mwh=250.0,
            withdrawal_limit_mwh=250.0,
            injection_efficiency=0.98,
            withdrawal_efficiency=0.99,
            injection_cost_per_mwh=0.4,
            withdrawal_cost_per_mwh=0.3,
            closing_value_per_mwh=35.0,
        ),
    )
    cash_out = (
        tuple(CashOut("TTF", d, long_price=15.0, short_price=60.0) for d in days)
        if with_cash_out
        else ()
    )
    return Book(
        currency="EUR",
        days=days,
        inflows=inflows,
        outflows=outflows,
        markets=markets,
        links=links,
        stores=stores,
        restrictions=restrictions,
        cash_out=cash_out,
    )


def test_whole_book_warm_lp_matches_cold_solve_across_holds_and_infeasible_recovery() -> None:
    book = _sample_multi_day_book(with_cash_out=True)
    result = optimise(book)
    best_key = result.best.key

    holds = [
        (Hold("buy", "TTF", D1, 0.0),),
        (Hold("sell", "THE", D2, 0.0),),
        (Hold("link", "pipe-1", D1, 200.0),),
        (Hold("injection", "cavern-1", D1, 0.0),),
        (Hold("withdrawal", "cavern-1", D3, 0.0),),
        # Infeasible stock hold (exceeds reachable stock in 1 day from 400 + 250*0.98)
        (Hold("stock", "cavern-1", D1, 950.0),),
        # Valid hold right after an infeasible hold verifies clean basis recovery
        (Hold("inflow", "supply-1", D2, 300.0),),
    ]
    warm_costs = hold_costs(book, best_key, holds)
    assert warm_costs[5].possible is False
    assert warm_costs[6].possible is True

    # Verify exact parity against independent cold _Run instances per hold.
    levers = dict(
        (
            ("held", frozenset()),
            ("trade", frozenset({"market"})),
            ("book", frozenset({"capacity"})),
            ("trade_and_book", frozenset({"market", "capacity"})),
        )
    )[best_key]
    base_cold = _Run(book).outcome(levers, skip=None)
    for idx, group in enumerate(holds):
        cold_run = _Run(book)
        try:
            held_cold = cold_run.outcome(levers, skip=None, holds=group)
        except ValueError:
            assert warm_costs[idx].possible is False
            continue
        assert warm_costs[idx].possible is True
        expected_cost = max(round(base_cold.money.value - held_cold.money.value, 2), 0.0)
        assert warm_costs[idx].cost == pytest.approx(expected_cost, abs=1e-2)


def test_non_binding_restriction_prescreen_skips_redundant_lp_solve() -> None:
    # Restrict THE hub sales so pipe-1 only carries the 350 MWh/day demand (strictly < 590 cap).
    base = _sample_multi_day_book(with_cash_out=False)
    no_arb_markets = tuple(
        Market(
            m.node,
            m.day,
            m.bid,
            m.ask,
            m.max_buy_mwh,
            0.0 if m.node == "THE" else m.max_sell_mwh,
        )
        for m in base.markets
    )
    slack_cap = Restriction("umm-slack", "link", "pipe-1", D1, D3, maximum_mwh=590.0)
    tight_cap = Restriction("umm-tight", "link", "pipe-1", D1, D1, maximum_mwh=100.0)

    book_slack = Book(
        currency=base.currency,
        days=base.days,
        inflows=base.inflows,
        outflows=base.outflows,
        markets=no_arb_markets,
        links=base.links,
        stores=base.stores,
        restrictions=(slack_cap,),
    )
    res_slack = optimise(book_slack)
    assert len(res_slack.restrictions) == 1
    assert res_slack.restrictions[0].cost == 0.0
    assert res_slack.restrictions[0].short_mwh == 0.0
    # Only the 2 active commitment levels (held, trade) are solved; zero ablation solves.
    assert res_slack.solves == 2

    book_both = Book(
        currency=base.currency,
        days=base.days,
        inflows=base.inflows,
        outflows=base.outflows,
        markets=no_arb_markets,
        links=base.links,
        stores=base.stores,
        restrictions=(slack_cap, tight_cap),
    )
    res_both = optimise(book_both)
    by_id = {r.restriction_id: r for r in res_both.restrictions}
    assert by_id["umm-slack"].cost == 0.0
    assert by_id["umm-tight"].cost is not None and by_id["umm-tight"].cost > 0.0
    # 2 levels + 1 binding ablation solve (umm-slack skipped).
    assert res_both.solves == 3


def test_storage_extrinsic_greeks_shared_solver_matches_independent_simulation() -> None:
    facility = StorageFacility(
        initial_inventory_mwh=200.0,
        minimum_inventory_mwh=0.0,
        maximum_inventory_mwh=600.0,
        maximum_injection_mwh=150.0,
        maximum_withdrawal_mwh=150.0,
        injection_efficiency=0.98,
        withdrawal_efficiency=0.99,
        injection_cost_gbp_mwh=0.4,
        withdrawal_cost_gbp_mwh=0.4,
    )
    periods = [
        StoragePeriod(period_id=f"M{i + 1}", market_price_gbp_mwh=p)
        for i, p in enumerate([28.0, 31.5, 39.0, 35.0, 30.0])
    ]
    params = TwoFactorCurveParams(short_vol=0.45, long_vol=0.18, mean_reversion=2.5)
    bump = 0.5
    fast_greeks = compute_storage_extrinsic_greeks(
        facility,
        periods,
        curve_params=params,
        rolling_intrinsic_paths=12,
        bump_size=bump,
        seed=77,
    )

    # Naive independent reference using fresh curve simulation & fresh solver per bump.
    base_curve = [p.market_price_gbp_mwh for p in periods]

    def _naive(prices: list[float]) -> float:
        curves = simulate_two_factor_forward_curves(prices, params, n_paths=12, seed=77)
        ps = [
            StoragePeriod(period_id=periods[i].period_id, market_price_gbp_mwh=prices[i])
            for i in range(len(periods))
        ]
        val, _ = _run_rolling_intrinsic(
            facility, ps, curves, dt_years=params.dt_years, discount_rate=params.discount_rate
        )
        return val

    v0 = _naive(base_curve)
    for idx, row in enumerate(fast_greeks):
        up = list(base_curve)
        dn = list(base_curve)
        up[idx] += bump
        dn[idx] -= bump
        v_up = _naive(up)
        v_dn = _naive(dn)
        expected_delta = round((v_up - v_dn) / (2.0 * bump), 2)
        expected_gamma = round((v_up - 2.0 * v0 + v_dn) / (bump * bump), 4)
        assert row["extrinsic_delta_mwh"] == pytest.approx(expected_delta, abs=1e-2)
        assert row["extrinsic_gamma_mwh_per_unit"] == pytest.approx(expected_gamma, abs=1e-3)


def test_milp_clique_and_dominance_pruning_and_diagnostics() -> None:
    # Maximal clique pruning drops duplicates and subsets while keeping all maximal sets.
    cliques = [(0, 1), (0, 1, 2), (1, 2), (2, 3), (0, 1, 2)]
    pruned = _prune_berth_cliques(cliques)
    assert set(pruned) == {(0, 1, 2), (2, 3)}

    cargo = LngCargoInput("C1", loaded_energy_mwh=900_000.0, fob_cost_eur_mwh=20.0)
    term = LngTerminalInput(
        "T1",
        "TTF",
        hub_price_eur_mwh=35.0,
        regas_tariff_eur_mwh=1.5,
        tank_capacity_mwh=1_500_000.0,
        initial_tank_mwh=0.0,
        max_sendout_mwh_per_day=150_000.0,
    )
    # Two voyage options arriving on the same day with identical boil-off rate (extra_bor=0)
    # and different costs: the dearer one is strictly dominated and pruned without changing optimum.
    options = [
        VoyageSpeedOption("C1", "T1", "eco", voyage_days=10, voyage_cost_eur=600_000.0),
        VoyageSpeedOption("C1", "T1", "normal", voyage_days=10, voyage_cost_eur=950_000.0),
    ]
    res = optimize_lng_fleet_milp(
        [cargo], [term], options, horizon_days=25, max_anchorage_wait_days=5, mip_rel_gap=1e-4
    )
    assert res.feasible is True
    assert res.status == "optimal"
    assert res.assignments[0].speed_mode == "eco"
    assert res.best_bound_eur is not None
    assert res.mip_gap is not None and res.mip_gap <= 1e-4 + 1e-9
    payload = res.as_dict()
    assert "best_bound_eur" in payload and "mip_gap" in payload
    assert np.isfinite(payload["best_bound_eur"])
