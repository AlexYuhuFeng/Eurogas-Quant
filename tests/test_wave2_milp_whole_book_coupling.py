"""Wave 2 tests: Whole-Book storage ratchets, nodal shadow prices, extrinsic closing anchor,
and bidirectional LNG MILP <-> Whole-Book LP coupling.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from eurogas_quant.lng.milp_optimizer import (
    LngCargoInput,
    LngTerminalInput,
    VoyageSpeedOption,
    optimize_lng_fleet_milp,
)
from eurogas_quant.optimization.storage import (
    StorageFacility,
    StoragePeriod,
    StorageRatchetSegment,
    optimize_storage_dispatch,
)
from eurogas_quant.optimization.storage_extrinsic import TwoFactorCurveParams
from eurogas_quant.optimization.whole_book import (
    Book,
    Inflow,
    Link,
    Market,
    Outflow,
    Store,
    nodal_shadow_prices,
    optimise,
)
from eurogas_quant.optimization.whole_book_milp_bridge import (
    anchor_book_stores_to_extrinsic,
    anchor_store_closing_to_extrinsic,
    couple_lng_milp_with_whole_book,
)

D1 = date(2026, 11, 1)


def _days(n: int) -> tuple[date, ...]:
    return tuple(D1 + timedelta(days=i) for i in range(n))


def test_whole_book_store_ratchet_curves_match_storage_lp_oracle() -> None:
    days = _days(4)
    prices = [20.0, 22.0, 45.0, 48.0]
    ratchets = (
        StorageRatchetSegment(inventory_mwh=0.0, max_injection_mwh=200.0, max_withdrawal_mwh=60.0),
        StorageRatchetSegment(
            inventory_mwh=500.0, max_injection_mwh=140.0, max_withdrawal_mwh=160.0
        ),
        StorageRatchetSegment(
            inventory_mwh=1000.0, max_injection_mwh=40.0, max_withdrawal_mwh=200.0
        ),
    )

    # Solve standalone storage LP with ratchets.
    fac = StorageFacility(
        initial_inventory_mwh=600.0,
        minimum_inventory_mwh=0.0,
        maximum_inventory_mwh=1000.0,
        maximum_injection_mwh=200.0,
        maximum_withdrawal_mwh=200.0,
        injection_efficiency=1.0,
        withdrawal_efficiency=1.0,
        terminal_inventory_mwh=None,
        ratchet_segments=ratchets,
    )
    periods = [
        StoragePeriod(period_id=d.isoformat(), market_price_gbp_mwh=p)
        for d, p in zip(days, prices, strict=True)
    ]
    oracle = optimize_storage_dispatch(fac, periods, solver="highs")
    assert oracle.status == "optimal"

    # Solve identical single-store whole-book LP with ratchets (bid == ask == price).
    markets = tuple(
        Market("TTF", d, bid=p, ask=p, max_buy_mwh=500.0, max_sell_mwh=500.0)
        for d, p in zip(days, prices, strict=True)
    )
    store_ratchet = Store(
        store_id="cavern",
        node="TTF",
        opening_mwh=600.0,
        maximum_mwh=1000.0,
        injection_limit_mwh=200.0,
        withdrawal_limit_mwh=200.0,
        closing_minimum_mwh=0.0,
        closing_value_per_mwh=0.0,
        ratchet_segments=ratchets,
    )
    store_flat = Store(
        store_id="cavern",
        node="TTF",
        opening_mwh=600.0,
        maximum_mwh=1000.0,
        injection_limit_mwh=200.0,
        withdrawal_limit_mwh=200.0,
        closing_minimum_mwh=0.0,
        closing_value_per_mwh=0.0,
    )
    res_ratchet = optimise(Book("EUR", days, markets=markets, stores=(store_ratchet,)))
    res_flat = optimise(Book("EUR", days, markets=markets, stores=(store_flat,)))

    # Ratchet curve strictly constrains dispatch below flat nameplate value and matches oracle.
    assert res_ratchet.best.value < res_flat.best.value
    assert oracle.objective_value_gbp is not None
    assert res_ratchet.best.value == pytest.approx(oracle.objective_value_gbp, abs=0.5)
    # On day 0 at opening inventory 600 MWh (between 500 and 1000), max injection is linearly
    # interpolated: 140 + (600-500)/(1000-500)*(40-140) = 120 MWh.
    day0_inj = dict(res_ratchet.best.days[0].injections).get("cavern", 0.0)
    assert day0_inj <= 120.0 + 1e-4


def test_whole_book_ratchet_validation_rejects_bad_breakpoints() -> None:
    days = _days(2)
    single_bp = (StorageRatchetSegment(0.0, 100.0, 100.0),)
    bad_order = (
        StorageRatchetSegment(500.0, 100.0, 100.0),
        StorageRatchetSegment(500.0, 80.0, 120.0),
    )
    for bad in (single_bp, bad_order):
        store = Store("s1", "TTF", 100.0, 500.0, 100.0, 100.0, ratchet_segments=bad)
        with pytest.raises(ValueError, match="ratchet_segments"):
            optimise(Book("EUR", days, stores=(store,)))


def test_nodal_shadow_prices_capture_pipeline_congestion_rent() -> None:
    days = _days(1)
    # TTF has cheap supply at 30 EUR/MWh; THE has firm demand of 300 MWh with 55 EUR/MWh penalty,
    # connected by a congested 100 MWh pipeline (tariff 1 EUR/MWh).
    book = Book(
        currency="EUR",
        days=days,
        inflows=(Inflow("sup", "contract", "TTF", D1, maximum_mwh=500.0, cost_per_mwh=30.0),),
        outflows=(
            Outflow(
                "dem",
                "obligation",
                "THE",
                D1,
                maximum_mwh=300.0,
                firm_mwh=300.0,
                value_per_mwh=40.0,
                shortfall_cost_per_mwh=15.0,
            ),
        ),
        links=(Link("pipe", "TTF", "THE", D1, capacity_mwh=100.0, cost_per_mwh=1.0),),
    )
    shadows = nodal_shadow_prices(book)
    # Marginal TTF supply costs 30; +1 MWh at THE earns 40 value + avoids 15 penalty = 55.
    assert shadows[(D1, "TTF")] == pytest.approx(30.0, abs=1e-4)
    assert shadows[(D1, "THE")] == pytest.approx(55.0, abs=1e-4)


def test_anchor_store_closing_to_extrinsic_zero_and_positive_vol() -> None:
    store = Store(
        store_id="cavern-1",
        node="TTF",
        opening_mwh=300.0,
        maximum_mwh=800.0,
        injection_limit_mwh=150.0,
        withdrawal_limit_mwh=150.0,
        injection_efficiency=0.98,
        withdrawal_efficiency=0.99,
        injection_cost_per_mwh=0.3,
        withdrawal_cost_per_mwh=0.3,
    )
    post_periods = [
        StoragePeriod("M1", 30.0),
        StoragePeriod("M2", 34.0),
        StoragePeriod("M3", 42.0),
        StoragePeriod("M4", 38.0),
    ]
    zero_vol = TwoFactorCurveParams(short_vol=0.0, long_vol=0.0, mean_reversion=2.0)
    anchor_zero = anchor_store_closing_to_extrinsic(store, post_periods, curve_params=zero_vol)
    assert anchor_zero.method == "intrinsic_lp_marginal_continuation"
    assert anchor_zero.extrinsic_uplift_per_mwh == pytest.approx(0.0, abs=1e-6)
    assert anchor_zero.anchored_store.closing_value_per_mwh == pytest.approx(
        anchor_zero.intrinsic_shadow_price_per_mwh, abs=1e-4
    )
    assert store.closing_value_per_mwh is None  # original store untouched

    pos_vol = TwoFactorCurveParams(short_vol=0.45, long_vol=0.20, mean_reversion=2.5)
    book = Book("EUR", _days(2), stores=(store,))
    anchored_book, anchors = anchor_book_stores_to_extrinsic(
        book,
        {"cavern-1": post_periods},
        curve_params=pos_vol,
        rolling_intrinsic_paths=16,
        seed=17,
    )
    assert len(anchors) == 1
    assert anchors[0].method == "rolling_intrinsic_marginal_continuation"
    assert anchored_book.stores[0].closing_value_per_mwh is not None
    assert anchored_book.stores[0].closing_value_per_mwh > 25.0


def test_coupled_lng_milp_diverts_cargo_to_congested_whole_book_hub() -> None:
    days = _days(6)
    # Whole-book: TTF is well-supplied at 36 EUR/MWh; THE has an uncovered 150,000 MWh/day
    # firm obligation (value 42 + shortfall penalty 18 = 60 EUR/MWh marginal value!) behind a
    # congested 10,000 MWh/day pipeline.
    book = Book(
        currency="EUR",
        days=days,
        inflows=tuple(
            Inflow("ttf_sup", "contract", "TTF", d, maximum_mwh=500_000.0, cost_per_mwh=35.0)
            for d in days
        ),
        outflows=tuple(
            Outflow(
                "the_firm",
                "obligation",
                "THE",
                d,
                maximum_mwh=150_000.0,
                firm_mwh=150_000.0,
                value_per_mwh=42.0,
                shortfall_cost_per_mwh=18.0,
            )
            for d in days
        ),
        links=tuple(
            Link("ttf_the", "TTF", "THE", d, capacity_mwh=10_000.0, cost_per_mwh=1.0) for d in days
        ),
        markets=tuple(
            Market("TTF", d, bid=36.0, ask=36.5, max_buy_mwh=200_000.0, max_sell_mwh=500_000.0)
            for d in days
        ),
    )

    cargo = LngCargoInput(
        cargo_id="CARGO-1",
        loaded_energy_mwh=400_000.0,
        fob_cost_eur_mwh=22.0,
    )
    # Static headline hub price is higher at Gate/TTF (36.0) than Wilhelmshaven/THE (34.0),
    # so an UNCOUPLED MILP sends CARGO-1 to Gate (TTF).
    terminals = [
        LngTerminalInput(
            terminal_id="GATE",
            hub="TTF",
            hub_price_eur_mwh=36.0,
            regas_tariff_eur_mwh=1.5,
            tank_capacity_mwh=600_000.0,
            initial_tank_mwh=0.0,
            max_sendout_mwh_per_day=150_000.0,
        ),
        LngTerminalInput(
            terminal_id="WILHELMSHAVEN",
            hub="THE",
            hub_price_eur_mwh=34.0,
            regas_tariff_eur_mwh=1.5,
            tank_capacity_mwh=600_000.0,
            initial_tank_mwh=0.0,
            max_sendout_mwh_per_day=150_000.0,
        ),
    ]
    options = [
        VoyageSpeedOption("CARGO-1", "GATE", "normal", voyage_days=1, voyage_cost_eur=400_000.0),
        VoyageSpeedOption(
            "CARGO-1", "WILHELMSHAVEN", "normal", voyage_days=1, voyage_cost_eur=420_000.0
        ),
    ]

    uncoupled = optimize_lng_fleet_milp([cargo], terminals, options, horizon_days=6)
    assert uncoupled.feasible is True
    assert uncoupled.assignments[0].terminal_id == "GATE"

    coupled = couple_lng_milp_with_whole_book(
        book,
        [cargo],
        terminals,
        options,
        horizon_days=6,
        max_iterations=3,
    )
    assert coupled.milp_result.feasible is True
    assert coupled.coupled_whole_book is not None
    # Shadow-price coupling sees THE's 60 EUR/MWh marginal shortfall value and diverts to THE!
    assert coupled.milp_result.assignments[0].terminal_id == "WILHELMSHAVEN"
    assert coupled.converged is True
    assert coupled.incremental_whole_book_value is not None
    assert coupled.incremental_whole_book_value > 1_000_000.0
    assert coupled.coupled_whole_book.best.short_mwh < coupled.baseline_whole_book.best.short_mwh
    payload = coupled.as_dict()
    assert payload["human_review_required"] is True
    assert len(payload["iteration_trace"]) >= 1
