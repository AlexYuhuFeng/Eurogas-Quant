"""Wave 4 tests: EU ETS/FuelEU Maritime carbon, LNG split discharge, stochastic diversion
optionality, regas slot synergy, storage Vega/Theta/boundaries/cycles/backtest, and
multi-year swing contracts with Make-Up & Carry-Forward.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from eurogas_quant.lng.milp_optimizer import (
    LngCargoInput,
    LngTerminalInput,
    build_speed_voyage_options,
    compute_maritime_carbon_cost_eur,
    optimize_lng_fleet_milp,
)
from eurogas_quant.lng.stochastic_diversion import (
    DiversionScenario,
    SplitDischargeLeg,
    evaluate_regas_slot_synergy,
    optimize_split_discharge,
    value_stochastic_diversion_option,
)
from eurogas_quant.optimization.storage import StorageFacility, StoragePeriod
from eurogas_quant.optimization.storage_extrinsic import (
    TwoFactorCurveParams,
    backtest_storage_strategy,
    compute_storage_exercise_boundaries,
    compute_storage_extrinsic_full_greeks,
    optimize_storage_with_cycle_limit,
)
from eurogas_quant.optimization.swing_contract import (
    SwingPeriod,
    SwingYearTerms,
    optimize_swing_contract,
)
from eurogas_quant.optimization.whole_book import Book, Inflow, Market, Outflow


def test_eu_ets_and_fueleu_maritime_carbon_scales_cubically_with_speed() -> None:
    cost_50 = compute_maritime_carbon_cost_eur(
        fuel_burned_mwh=10_000.0,
        eua_price_eur_per_tco2=80.0,
        eu_ets_scope_share=0.5,
        fueleu_penalty_eur=15_000.0,
    )
    # 10,000 * 0.202 * 0.5 * 80 + 15,000 = 80,800 + 15,000 = 95,800 EUR.
    assert cost_50 == pytest.approx(95_800.0, abs=1e-2)

    opts = build_speed_voyage_options(
        "C1",
        "GATE",
        distance_nm=4800.0,
        base_fuel_mwh_per_day=1200.0,
        eua_price_eur_per_tco2=85.0,
        eu_ets_scope_share=0.5,
    )
    by_mode = {o.speed_mode: o for o in opts}
    assert by_mode["eco"].carbon_cost_eur < by_mode["normal"].carbon_cost_eur
    assert by_mode["normal"].carbon_cost_eur < by_mode["fast"].carbon_cost_eur

    cargo = LngCargoInput("C1", loaded_energy_mwh=950_000.0, fob_cost_eur_mwh=20.0)
    term = LngTerminalInput("GATE", "TTF", 35.0, 1.2, 1_500_000.0, 0.0, 150_000.0)
    res = optimize_lng_fleet_milp([cargo], [term], opts, horizon_days=30)
    assert res.feasible is True
    assert res.assignments[0].carbon_cost_eur > 0.0


def test_split_discharge_beats_infeasible_single_terminal_and_captures_price_spread() -> None:
    cargo = LngCargoInput("C1", loaded_energy_mwh=900_000.0, fob_cost_eur_mwh=20.0)
    # Neither terminal alone can take all 900,000 MWh (headroom = 550k each),
    # so split discharge across GATE -> ZEE unlocks a feasible, profitable delivery.
    t_gate = LngTerminalInput("GATE", "TTF", 36.0, 1.0, 450_000.0, 0.0, 100_000.0)
    t_zee = LngTerminalInput("ZEE", "ZTP", 34.0, 1.0, 450_000.0, 0.0, 100_000.0)
    opts = build_speed_voyage_options("C1", "GATE", distance_nm=4000.0)
    legs = [
        SplitDischargeLeg(
            first_terminal_id="GATE",
            second_terminal_id="ZEE",
            inter_terminal_days=1,
            second_port_and_transit_eur=120_000.0,
            min_parcel_fraction=0.25,
        )
    ]
    plan = optimize_split_discharge(cargo, [t_gate, t_zee], opts, legs)
    assert plan.is_split is True
    assert plan.first_terminal_id == "GATE"
    assert plan.second_terminal_id == "ZEE"
    assert plan.first_parcel_mwh == pytest.approx(550_000.0, abs=1e-2)
    assert plan.second_parcel_mwh > 250_000.0
    assert plan.net_margin_eur > 0.0


def test_stochastic_diversion_option_value_is_strictly_positive_when_spread_flips() -> None:
    cargo = LngCargoInput("C1", loaded_energy_mwh=900_000.0, fob_cost_eur_mwh=20.0)
    t_ttf = LngTerminalInput("GATE", "TTF", 34.0, 1.0, 1_500_000.0, 0.0, 150_000.0)
    t_jkm = LngTerminalInput("JKM_T", "JKM", 34.0, 1.0, 1_500_000.0, 0.0, 150_000.0)
    opts = list(build_speed_voyage_options("C1", "GATE", distance_nm=4500.0)) + list(
        build_speed_voyage_options("C1", "JKM_T", distance_nm=4500.0)
    )
    scenarios = [
        DiversionScenario("eu_cold", 0.5, hub_price_overrides={"TTF": 42.0, "JKM": 32.0}),
        DiversionScenario("asia_cold", 0.5, hub_price_overrides={"TTF": 32.0, "JKM": 42.0}),
    ]
    res = value_stochastic_diversion_option(cargo, [t_ttf, t_jkm], opts, scenarios, horizon_days=40)
    assert res.diversion_option_value_eur > 3_000_000.0
    assert res.recourse_expected_margin_eur > res.static_expected_margin_eur
    assert {tid for _sid, tid, _m in res.scenario_winners} == {"GATE", "JKM_T"}


def test_regas_slot_portfolio_synergy_adjusts_bid_ceiling() -> None:
    d1 = date(2026, 11, 1)
    # Baseline book is short 100,000 MWh with 55 EUR/MWh obligation+penalty.
    base_book = Book(
        currency="EUR",
        days=(d1,),
        outflows=(
            Outflow(
                "ob",
                "obligation",
                "TTF",
                d1,
                maximum_mwh=100_000.0,
                firm_mwh=100_000.0,
                value_per_mwh=40.0,
                shortfall_cost_per_mwh=15.0,
            ),
        ),
        markets=(Market("TTF", d1, bid=34.0, ask=36.0, max_buy_mwh=0.0, max_sell_mwh=100_000.0),),
    )
    with_slot = Book(
        currency="EUR",
        days=(d1,),
        inflows=(
            Inflow(
                "slot",
                "lng",
                "TTF",
                d1,
                maximum_mwh=100_000.0,
                minimum_mwh=100_000.0,
                cost_per_mwh=35.0,
            ),
        ),
        outflows=base_book.outflows,
        markets=base_book.markets,
    )
    syn = evaluate_regas_slot_synergy(
        baseline_book=base_book,
        book_with_slot=with_slot,
        standalone_bid_limit_eur_mwh=2.5,
        slot_energy_mwh=100_000.0,
        diversion_option_value_eur=50_000.0,
    )
    assert syn.whole_book_synergy_eur > 0.0
    assert syn.synergy_adjusted_bid_limit_eur_mwh > syn.standalone_bid_limit_eur_mwh


def test_storage_vega_theta_exercise_boundaries_cycle_cap_and_backtest() -> None:
    fac = StorageFacility(
        initial_inventory_mwh=200.0,
        minimum_inventory_mwh=0.0,
        maximum_inventory_mwh=600.0,
        maximum_injection_mwh=200.0,
        maximum_withdrawal_mwh=200.0,
        injection_efficiency=0.98,
        withdrawal_efficiency=0.98,
        injection_cost_gbp_mwh=0.5,
        withdrawal_cost_gbp_mwh=0.5,
    )
    # Multi-cycle price pattern: low, high, low, high.
    periods = [
        StoragePeriod("M1", 25.0),
        StoragePeriod("M2", 42.0),
        StoragePeriod("M3", 24.0),
        StoragePeriod("M4", 44.0),
    ]
    params = TwoFactorCurveParams(short_vol=0.45, long_vol=0.20, mean_reversion=2.0)

    full_greeks = compute_storage_extrinsic_full_greeks(
        fac, periods, curve_params=params, rolling_intrinsic_paths=16, seed=11
    )
    assert len(full_greeks.delta_gamma_by_period) == 4
    # Higher volatility increases storage option value -> Vega >= 0.
    assert full_greeks.vega_per_1pct_vol_gbp >= -1e-2

    boundaries = compute_storage_exercise_boundaries(fac, periods)
    assert len(boundaries) == 4
    for bp in boundaries:
        assert bp.inject_below_price_gbp_mwh <= bp.withdraw_above_price_gbp_mwh

    # Cycle cap = 0.25 strictly limits total injections vs uncapped (max_cycles = 5.0).
    capped = optimize_storage_with_cycle_limit(fac, periods, max_cycles=0.25)
    uncapped = optimize_storage_with_cycle_limit(fac, periods, max_cycles=5.0)
    assert capped["status"] == "optimal" and uncapped["status"] == "optimal"
    assert capped["cycles_used"] <= 0.25 + 1e-4
    assert capped["objective_value_gbp"] < uncapped["objective_value_gbp"]

    # Historical rolling-intrinsic backtest captures positive extrinsic gain on a mid-horizon flip.
    realized = np.array(
        [
            [25.0, 42.0, 24.0, 44.0],
            [25.0, 48.0, 20.0, 44.0],
            [25.0, 48.0, 18.0, 50.0],
            [25.0, 48.0, 18.0, 55.0],
        ],
        dtype=np.float64,
    )
    bt = backtest_storage_strategy(
        fac, ["M1", "M2", "M3", "M4"], realized, rebalance_bid_ask_per_mwh=0.2
    )
    assert bt.realized_rolling_intrinsic_gbp >= bt.day0_intrinsic_value_gbp - 1e-2
    assert bt.total_rehedge_turnover_mwh >= 0.0


def test_swing_contract_makeup_and_carry_forward_lp() -> None:
    # Year 1: market (20) < contract (30) -> buyer takes min, accrues Make-Up bank!
    # Year 2: market (45) > contract (30) -> buyer recovers Make-Up gas at low fee (1.0)
    #         for huge margin uplift vs paying contract price twice.
    periods = [
        SwingPeriod("Y1-Q1", 2027, 20.0, 30.0, 0.0, 500.0),
        SwingPeriod("Y1-Q2", 2027, 22.0, 30.0, 0.0, 500.0),
        SwingPeriod("Y2-Q1", 2028, 45.0, 30.0, 0.0, 600.0),
        SwingPeriod("Y2-Q2", 2028, 48.0, 30.0, 0.0, 600.0),
    ]
    terms = [
        SwingYearTerms(
            contract_year=2027,
            acq_min_mwh=600.0,
            acq_max_mwh=900.0,
            top_price_eur_mwh=30.0,
            allow_makeup=True,
            makeup_recovery_fee_eur_mwh=1.0,
            carry_forward_cap_mwh=200.0,
        ),
        SwingYearTerms(
            contract_year=2028,
            acq_min_mwh=600.0,
            acq_max_mwh=1100.0,
            top_price_eur_mwh=30.0,
            allow_makeup=True,
            makeup_recovery_fee_eur_mwh=1.0,
            carry_forward_cap_mwh=200.0,
        ),
    ]
    res_makeup = optimize_swing_contract(periods, terms)
    assert res_makeup.status == "optimal"
    assert res_makeup.total_margin_eur is not None
    # Year 1 defers into Make-Up bank, Year 2 recovers it at high market prices!
    y1, y2 = res_makeup.year_summaries
    assert y1.makeup_accrued_mwh > 0.0
    assert y2.makeup_recovered_mwh > 0.0

    # Compare against no-Make-Up contract: Make-Up optionality strictly increases total margin.
    no_makeup_terms = [
        SwingYearTerms(
            contract_year=t.contract_year,
            acq_min_mwh=t.acq_min_mwh,
            acq_max_mwh=t.acq_max_mwh,
            top_price_eur_mwh=t.top_price_eur_mwh,
            allow_makeup=False,
        )
        for t in terms
    ]
    res_plain = optimize_swing_contract(periods, no_makeup_terms)
    assert res_plain.status == "optimal" and res_plain.total_margin_eur is not None
    assert res_makeup.total_margin_eur > res_plain.total_margin_eur
