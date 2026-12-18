"""Wave 3 tests: Arbitrage-free daily Price Forward Curve (PFC) shaper and
multi-tranche market orderbook depth slippage in whole_book.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from eurogas_quant.optimization.daily_forward_curve import (
    ArbitrageInconsistencyError,
    StripQuote,
    build_arbitrage_free_daily_curve,
)
from eurogas_quant.optimization.storage import StorageFacility, optimize_storage_dispatch
from eurogas_quant.optimization.whole_book import (
    Book,
    Hold,
    Inflow,
    Link,
    Market,
    MarketTranche,
    Outflow,
    hold_costs,
    optimise,
)


def test_arbitrage_free_pfc_reproduces_all_strips_smoothly() -> None:
    # Overlapping strips: DA + Weekend + Jan + Feb + Mar + consistent Q1.
    jan_days = 31
    feb_days = 28
    mar_days = 31
    p_jan, p_feb, p_mar = 38.0, 35.0, 31.0
    p_q1 = (jan_days * p_jan + feb_days * p_feb + mar_days * p_mar) / (
        jan_days + feb_days + mar_days
    )

    quotes = [
        StripQuote("DA", date(2027, 1, 1), date(2027, 1, 1), 40.0),
        StripQuote("WKND", date(2027, 1, 2), date(2027, 1, 3), 37.5),
        StripQuote("M_2027_01", date(2027, 1, 1), date(2027, 1, 31), p_jan),
        StripQuote("M_2027_02", date(2027, 2, 1), date(2027, 2, 28), p_feb),
        StripQuote("M_2027_03", date(2027, 3, 1), date(2027, 3, 31), p_mar),
        StripQuote("Q1_2027", date(2027, 1, 1), date(2027, 3, 31), p_q1),
    ]
    res = build_arbitrage_free_daily_curve(quotes)

    assert len(res.days) == 90
    assert res.redundant_strips_dropped == 1
    assert res.max_strip_error < 1e-8
    assert res.price_on(date(2027, 1, 1)) == pytest.approx(40.0, abs=1e-8)
    wknd_avg = 0.5 * (res.price_on(date(2027, 1, 2)) + res.price_on(date(2027, 1, 3)))
    assert wknd_avg == pytest.approx(37.5, abs=1e-8)

    # Verify smoothness across Jan 31 -> Feb 1 boundary (no flat 3.0 EUR/MWh step cliff).
    boundary_jump = abs(res.price_on(date(2027, 2, 1)) - res.price_on(date(2027, 1, 31)))
    assert boundary_jump < 0.5

    # Hand off directly to HiGHS storage dispatch.
    periods = res.to_storage_periods()
    fac = StorageFacility(
        initial_inventory_mwh=500.0,
        minimum_inventory_mwh=0.0,
        maximum_inventory_mwh=1000.0,
        maximum_injection_mwh=50.0,
        maximum_withdrawal_mwh=50.0,
    )
    dispatch = optimize_storage_dispatch(fac, list(periods), solver="highs")
    assert dispatch.status == "optimal"
    assert dispatch.objective_value_gbp is not None


def test_pfc_refuses_arbitrage_inconsistent_overlapping_strips() -> None:
    # Q1 quoted at 45.0 contradicts Jan=38, Feb=35, Mar=31 (true Q1 average ~34.66).
    quotes = [
        StripQuote("M_2027_01", date(2027, 1, 1), date(2027, 1, 31), 38.0),
        StripQuote("M_2027_02", date(2027, 2, 1), date(2027, 2, 28), 35.0),
        StripQuote("M_2027_03", date(2027, 3, 1), date(2027, 3, 31), 31.0),
        StripQuote("Q1_2027", date(2027, 1, 1), date(2027, 3, 31), 45.0),
    ]
    with pytest.raises(ArbitrageInconsistencyError) as exc_info:
        build_arbitrage_free_daily_curve(quotes)
    assert exc_info.value.max_residual > 1.0
    assert "Q1_2027" in exc_info.value.residuals


def test_pfc_weekend_shaping_and_dst_hour_weighting() -> None:
    # March 2027 includes EU DST spring-forward (23-hour gas day on 2027-03-28).
    quotes = [
        StripQuote(
            "MAR_HOURS",
            date(2027, 3, 1),
            date(2027, 3, 31),
            33.0,
            weight_basis="hours",
        )
    ]
    res = build_arbitrage_free_daily_curve(quotes, weekend_factor=0.92)
    assert res.shaping_applied is True
    assert res.max_strip_error < 1e-8
    # Weekend prices are lower than adjacent weekdays while preserving exact hour-weighted average.
    sat = res.price_on(date(2027, 3, 6))
    fri = res.price_on(date(2027, 3, 5))
    assert sat < fri
    assert sat / fri == pytest.approx(0.92, rel=1e-4)


def test_whole_book_multi_tranche_market_depth_slippage_and_holds() -> None:
    d1 = date(2026, 11, 1)
    # Forced 500 MWh LNG send-out at TTF.
    # Orderbook bid ladder: 200 @ 35.0, 200 @ 34.0, 200 @ 31.0.
    # Pipeline to THE (cost 1.5) can sell into THE firm/flex outflow at 34.0 (net 32.5 > 31.0!).
    # Optimal plan sells 400 MWh at TTF (200@35 + 200@34 = 13,800, VWAP 34.50) and ships
    # remaining 100 MWh to THE (earning 100 * (34.0 - 1.5) = 3,250) instead of hitting 31.0 bid!
    ttf_market = Market(
        node="TTF",
        day=d1,
        bid=35.0,
        ask=36.0,
        max_buy_mwh=0.0,
        max_sell_mwh=0.0,
        bid_tranches=(
            MarketTranche(price=35.0, volume_mwh=200.0),
            MarketTranche(price=34.0, volume_mwh=200.0),
            MarketTranche(price=31.0, volume_mwh=200.0),
        ),
        ask_tranches=(
            MarketTranche(price=36.0, volume_mwh=200.0),
            MarketTranche(price=38.0, volume_mwh=200.0),
        ),
    )
    book = Book(
        currency="EUR",
        days=(d1,),
        inflows=(
            Inflow(
                "lng-1", "lng", "TTF", d1, maximum_mwh=500.0, minimum_mwh=500.0, cost_per_mwh=20.0
            ),
        ),
        outflows=(
            Outflow(
                "the-buyer",
                "sale",
                "THE",
                d1,
                maximum_mwh=300.0,
                firm_mwh=0.0,
                value_per_mwh=34.0,
            ),
        ),
        links=(Link("pipe-1", "TTF", "THE", d1, capacity_mwh=300.0, cost_per_mwh=1.5),),
        markets=(ttf_market,),
    )

    result = optimise(book)
    best = result.best
    assert best.key == "trade"
    assert dict(best.days[0].sells)["TTF"] == pytest.approx(400.0, abs=1e-4)
    assert dict(best.days[0].flows)["pipe-1"] == pytest.approx(100.0, abs=1e-4)
    assert best.money.sold_at_hubs == pytest.approx(200.0 * 35.0 + 200.0 * 34.0, abs=1e-2)
    sell_action = next(a for a in best.actions if a.kind == "sell")
    assert sell_action.price_per_mwh == pytest.approx(34.5, abs=1e-4)

    # Holding TTF sell to 200 MWh forces 200 MWh more over pipe-1 (at net 32.5 instead of 34.0):
    # opportunity cost = 200 * (34.0 - 32.5) = 300.0 EUR.
    hc = hold_costs(book, "trade", [(Hold("sell", "TTF", d1, 200.0),)])
    assert hc[0].possible is True
    assert hc[0].cost == pytest.approx(300.0, abs=1e-2)


def test_whole_book_multi_tranche_validation() -> None:
    d1 = date(2026, 11, 1)
    bad_bids = Market(
        "TTF",
        d1,
        bid=34.0,
        ask=36.0,
        max_buy_mwh=100.0,
        max_sell_mwh=100.0,
        bid_tranches=(MarketTranche(34.0, 100.0), MarketTranche(35.0, 100.0)),
    )
    with pytest.raises(ValueError, match="bid_tranches must descend"):
        optimise(Book("EUR", (d1,), markets=(bad_bids,)))

    crossed = Market(
        "TTF",
        d1,
        bid=34.0,
        ask=36.0,
        max_buy_mwh=100.0,
        max_sell_mwh=100.0,
        bid_tranches=(MarketTranche(37.0, 100.0),),
        ask_tranches=(MarketTranche(36.0, 100.0),),
    )
    with pytest.raises(ValueError, match="top bid tranche above top ask tranche"):
        optimise(Book("EUR", (d1,), markets=(crossed,)))

    # Sanity check unused import avoidance
    assert np.isfinite(timedelta(days=1).total_seconds())
