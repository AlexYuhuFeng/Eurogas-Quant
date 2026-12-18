"""The whole-book run: one network per gas day, ranked complete plans, restrictions costed."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, timedelta

import pytest

from eurogas_quant.optimization import whole_book as wb
from eurogas_quant.optimization import whole_book_lp
from eurogas_quant.optimization.whole_book import (
    Book,
    Bound,
    CashOut,
    Hold,
    HoldCost,
    Inflow,
    Link,
    Market,
    Outflow,
    Restriction,
    Store,
    TakeFloor,
    TradeLimit,
    Worth,
    hold_costs,
    optimise,
    result_dict,
)
from tests.support.whole_book_patch import replace_in_engine

D1 = date(2026, 12, 14)
D2 = D1 + timedelta(days=1)
D3 = D1 + timedelta(days=2)


def _desk(day: date = D1) -> dict:
    """A contract at TTF, a firm delivery at NBP, a held route and a bookable one, two hubs."""

    return {
        "inflows": (
            Inflow("supply", "contract", "TTF", day, maximum_mwh=1000.0, cost_per_mwh=20.0),
        ),
        "outflows": (
            Outflow(
                "delivery",
                "obligation",
                "NBP",
                day,
                maximum_mwh=800.0,
                firm_mwh=800.0,
                value_per_mwh=30.0,
                shortfall_cost_per_mwh=15.0,
            ),
        ),
        "markets": (
            Market("TTF", day, bid=24.9, ask=25.1, max_buy_mwh=2000.0, max_sell_mwh=2000.0),
            Market("NBP", day, bid=28.4, ask=28.6, max_buy_mwh=2000.0, max_sell_mwh=2000.0),
        ),
        "links": (
            Link("held-route", "TTF", "NBP", day, capacity_mwh=660.0, cost_per_mwh=1.0),
            Link(
                "new-route",
                "TTF",
                "NBP",
                day,
                capacity_mwh=500.0,
                cost_per_mwh=3.0,
                level="capacity",
            ),
        ),
    }


def _book(days: tuple[date, ...] = (D1,), **parts) -> Book:
    return Book(currency="EUR", days=days, **parts)


def _plans(result: wb.Result) -> dict[str, wb.Plan]:
    return {plan.key: plan for plan in result.plans}


def test_every_level_of_new_commitment_is_a_complete_plan_ranked_by_value() -> None:
    result = optimise(_book(**_desk()))

    assert [plan.key for plan in result.plans] == ["trade_and_book", "trade", "book", "held"]
    assert [plan.rank for plan in result.plans] == [1, 2, 3, 4]
    plans = _plans(result)

    # What the book holds: 660 over the held route, 140 of the firm delivery short.
    held = plans["held"]
    assert held.needs == ()
    assert held.actions == ()
    assert held.value == 3840.0
    assert held.money.delivered == 19800.0
    assert held.money.supply == 13200.0
    assert held.money.transport == 660.0
    assert held.money.penalties == 2100.0
    assert [(s.outflow_id, s.mwh_per_day, s.amount) for s in held.shortfalls] == [
        ("delivery", 140.0, -2100.0)
    ]

    # Hub trades: buy the missing 140 at NBP, sell the 340 the route cannot carry at TTF.
    trade = plans["trade"]
    assert trade.needs == ("market",)
    assert trade.value == 7802.0
    assert trade.shortfalls == ()
    assert [(a.kind, a.where, a.mwh_per_day, a.price_per_mwh, a.amount) for a in trade.actions] == [
        ("buy", "NBP", 140.0, 28.6, -4004.0),
        ("sell", "TTF", 340.0, 24.9, 8466.0),
    ]

    # New capacity alone: 140 over the bookable route closes the delivery.
    book = plans["book"]
    assert book.needs == ("capacity",)
    assert book.value == 6920.0
    assert book.shortfalls == ()
    assert [(a.kind, a.where, a.mwh_per_day, a.amount) for a in book.actions] == [
        ("book_capacity", "new-route", 140.0, -420.0)
    ]

    # Both: every MWh of both routes pays, 160 bought at TTF and 360 sold at NBP on top.
    both = plans["trade_and_book"]
    assert both.needs == ("capacity", "market")
    assert both.value == 8048.0
    assert both.value_vs_best == 0.0
    assert trade.value_vs_best == -246.0
    assert {(a.kind, a.where): a.mwh_per_day for a in both.actions} == {
        ("buy", "TTF"): 160.0,
        ("sell", "NBP"): 360.0,
        ("book_capacity", "new-route"): 500.0,
    }
    assert both.money.value == both.value
    assert result.best is both
    assert result.currency == "EUR"
    assert result.human_review_required is True


def test_an_outage_is_applied_and_costed_against_the_same_plan_without_it() -> None:
    desk = _desk()
    outage = Restriction("umm-1", "link", "held-route", D1, D1, maximum_mwh=160.0, label="BBL")
    result = optimise(_book(restrictions=(outage,), **desk))
    clear = optimise(_book(**desk))

    held = _plans(result)["held"]
    assert held.days[0].flows == (("held-route", 160.0),)
    assert held.short_mwh == 640.0
    # The best plan re-routes round the outage; what the outage costs is the difference.
    assert result.best.key == "trade_and_book"
    assert result.best.shortfalls == ()
    (cost,) = result.restrictions
    assert cost.restriction_id == "umm-1"
    assert cost.costed is True
    assert cost.cost == round(clear.best.value - result.best.value, 2)
    assert cost.cost > 0
    assert cost.short_mwh == 0.0


def test_ids_may_carry_the_references_the_book_already_uses() -> None:
    desk = _desk()
    renamed = {
        **desk,
        "inflows": tuple(replace(item, inflow_id="contract:c-1") for item in desk["inflows"]),
        "outflows": tuple(replace(item, outflow_id="trade:t-1:nbp") for item in desk["outflows"]),
        "links": tuple(replace(item, link_id=f"route:{item.link_id}") for item in desk["links"]),
    }
    outage = Restriction("outage:umm-1:2", "link", "route:held-route", D1, D1, maximum_mwh=160.0)
    plain = optimise(_book(restrictions=(replace(outage, target_id="held-route"),), **desk))
    result = optimise(_book(restrictions=(outage,), **renamed))

    assert [(plan.key, plan.value) for plan in result.plans] == [
        (plan.key, plan.value) for plan in plain.plans
    ]
    held = _plans(result)["held"]
    assert held.days[0].takes == (("contract:c-1", 160.0),)
    assert held.days[0].flows == (("route:held-route", 160.0),)
    assert held.shortfalls[0].outflow_id == "trade:t-1:nbp"
    assert result.restrictions[0].restriction_id == "outage:umm-1:2"


def test_a_restriction_outside_its_days_changes_nothing_and_costs_nothing() -> None:
    desk_1, desk_2 = _desk(D1), _desk(D2)
    parts = {key: desk_1[key] + desk_2[key] for key in desk_1}
    outage = Restriction("umm-2", "link", "held-route", D2, D2, maximum_mwh=0.0)
    result = optimise(_book(days=(D1, D2), restrictions=(outage,), **parts))

    held = _plans(result)["held"]
    assert held.days[0].flows == (("held-route", 660.0),)
    assert held.days[1].flows == ()
    # Day one is solved once per level; the costing re-solves only the day the outage is on.
    levels = 4
    assert result.solves == levels * 2 + 1


def test_a_firm_delivery_with_no_recorded_penalty_is_served_first_and_never_priced() -> None:
    result = optimise(
        _book(
            inflows=(Inflow("supply", "contract", "TTF", D1, 100.0, cost_per_mwh=20.0),),
            outflows=(
                Outflow("firm", "obligation", "TTF", D1, 100.0, firm_mwh=100.0, priced=False),
                Outflow("spot", "sale", "TTF", D1, 100.0, value_per_mwh=500.0),
            ),
        )
    )

    plan = result.best
    assert plan.days[0].deliveries == (("firm", 100.0),)
    assert plan.shortfalls == ()
    assert plan.money.delivered == 0.0
    assert plan.value == -2000.0
    assert "PENALTY_NOT_RECORDED" in result.warnings
    assert result.not_priced == ("outflow firm",)


def test_less_unpenalised_shortfall_ranks_first_whatever_the_money_says() -> None:
    result = optimise(
        _book(
            outflows=(
                Outflow("firm", "obligation", "NBP", D1, 100.0, firm_mwh=100.0, value_per_mwh=30.0),
            ),
            markets=(Market("NBP", D1, bid=90.0, ask=95.0, max_buy_mwh=60.0, max_sell_mwh=0.0),),
        )
    )

    assert [plan.key for plan in result.plans] == ["trade", "held"]
    trade, held = result.plans
    assert trade.unpenalised_short_mwh == 40.0
    assert held.unpenalised_short_mwh == 100.0
    assert trade.value == round(60 * 30 - 60 * 95, 2)
    assert held.value == 0.0
    assert trade.value < held.value
    (short,) = trade.shortfalls
    assert (short.mwh_per_day, short.penalty_per_mwh, short.amount) == (40.0, None, None)


def test_gas_that_must_be_taken_is_left_long_until_a_level_can_place_it() -> None:
    result = optimise(
        _book(
            inflows=(
                Inflow("cargo", "lng", "ZEE", D1, 500.0, minimum_mwh=500.0, cost_per_mwh=18.0),
            ),
            markets=(Market("ZEE", D1, bid=24.0, ask=24.2, max_buy_mwh=0.0, max_sell_mwh=300.0),),
        )
    )

    plans = _plans(result)
    held = plans["held"]
    assert held.unplaced_mwh == 500.0
    assert [(u.node, u.mwh_per_day) for u in held.unplaced] == [("ZEE", 500.0)]
    assert held.value == -9000.0
    trade = plans["trade"]
    assert trade.unplaced_mwh == 200.0
    assert trade.value == round(300 * 24.0 - 9000.0, 2)
    assert result.best is trade


def test_an_unpriced_inflow_flows_as_scheduled_and_stays_out_of_the_money() -> None:
    result = optimise(
        _book(
            inflows=(Inflow("pipe", "pipeline", "NBP", D1, 400.0, priced=False, label="Langeled"),),
            outflows=(
                Outflow(
                    "firm",
                    "obligation",
                    "NBP",
                    D1,
                    300.0,
                    firm_mwh=300.0,
                    value_per_mwh=31.0,
                    shortfall_cost_per_mwh=5.0,
                ),
            ),
        )
    )

    plan = result.best
    assert plan.days[0].takes == (("pipe", 400.0),)
    assert plan.money.supply == 0.0
    assert plan.money.delivered == 9300.0
    assert plan.unplaced_mwh == 100.0
    assert result.not_priced == ("inflow Langeled",)


def test_a_restriction_on_an_inflow_curtails_what_must_arrive() -> None:
    result = optimise(
        _book(
            inflows=(Inflow("pipe", "pipeline", "NBP", D1, 400.0, minimum_mwh=400.0),),
            outflows=(
                Outflow(
                    "firm",
                    "obligation",
                    "NBP",
                    D1,
                    400.0,
                    firm_mwh=400.0,
                    value_per_mwh=30.0,
                    shortfall_cost_per_mwh=12.0,
                ),
            ),
            restrictions=(Restriction("umm-3", "inflow", "pipe", D1, D1, maximum_mwh=150.0),),
        )
    )

    plan = result.best
    assert plan.days[0].takes == (("pipe", 150.0),)
    assert plan.short_mwh == 250.0
    assert plan.money.penalties == 3000.0
    (cost,) = result.restrictions
    assert cost.cost == round(250 * 30 + 3000, 2)
    assert cost.short_mwh == 250.0


def test_a_store_carries_gas_to_the_dearer_day_in_one_time_expanded_solve() -> None:
    store = Store(
        "cavern",
        "TTF",
        opening_mwh=100.0,
        maximum_mwh=1000.0,
        injection_limit_mwh=300.0,
        withdrawal_limit_mwh=300.0,
        injection_cost_per_mwh=0.5,
        withdrawal_cost_per_mwh=0.25,
        closing_minimum_mwh=100.0,
    )
    result = optimise(
        _book(
            days=(D1, D2),
            inflows=(Inflow("supply", "contract", "TTF", D1, 500.0, cost_per_mwh=20.0),),
            markets=(
                Market("TTF", D1, bid=21.0, ask=21.2, max_buy_mwh=0.0, max_sell_mwh=1000.0),
                Market("TTF", D2, bid=26.0, ask=26.2, max_buy_mwh=0.0, max_sell_mwh=1000.0),
            ),
            stores=(store,),
        )
    )

    plan = _plans(result)["trade"]
    assert plan.days[0].injections == (("cavern", 300.0),)
    assert plan.days[0].stock == (("cavern", 400.0),)
    assert plan.days[1].withdrawals == (("cavern", 300.0),)
    assert plan.days[1].stock == (("cavern", 100.0),)
    assert plan.days[0].sells == (("TTF", 200.0),)
    assert plan.days[1].sells == (("TTF", 300.0),)
    assert plan.money.storage == round(300 * 0.5 + 300 * 0.25, 2)
    assert plan.value == round(200 * 21 + 300 * 26 - 500 * 20 - 225, 2)
    assert plan.money.closing_stock == 0.0
    assert result.not_priced == ("closing stock cavern",)
    # One network for both days, once per level.
    assert result.solves == 2


def test_closing_stock_is_valued_only_when_its_value_is_given() -> None:
    store = Store(
        "tank",
        "ZEE",
        opening_mwh=0.0,
        maximum_mwh=500.0,
        injection_limit_mwh=500.0,
        withdrawal_limit_mwh=500.0,
        closing_value_per_mwh=22.0,
    )
    result = optimise(
        _book(
            inflows=(
                Inflow("cargo", "lng", "ZEE", D1, 400.0, minimum_mwh=400.0, cost_per_mwh=18.0),
            ),
            stores=(store,),
        )
    )

    plan = result.best
    assert plan.days[0].stock == (("tank", 400.0),)
    assert plan.unplaced_mwh == 0.0
    assert plan.money.closing_stock == 8800.0
    assert plan.value == 1600.0


def test_a_level_that_changes_nothing_is_left_out() -> None:
    desk = _desk()
    # Trading cannot pay at these prices, and the held route already carries the delivery.
    desk["links"] = (replace(desk["links"][0], capacity_mwh=1000.0), desk["links"][1])
    desk["markets"] = (Market("TTF", D1, bid=5.0, ask=90.0, max_buy_mwh=100.0, max_sell_mwh=100.0),)
    result = optimise(_book(**desk))

    assert [plan.key for plan in result.plans] == ["held"]
    assert result.best.shortfalls == ()


def test_levels_with_nothing_to_use_are_not_tried() -> None:
    desk = _desk()
    result = optimise(
        _book(inflows=desk["inflows"], outflows=desk["outflows"], links=desk["links"][:1])
    )

    assert [plan.key for plan in result.plans] == ["held"]
    assert result.solves == 1


def test_actions_and_shortfalls_merge_over_consecutive_gas_days() -> None:
    days = (D1, D2, D3)
    parts: dict[str, tuple] = {"outflows": (), "markets": ()}
    for day, quantity in zip(days, (100.0, 100.0, 60.0), strict=True):
        parts["outflows"] += (
            Outflow(
                "firm",
                "obligation",
                "NBP",
                day,
                quantity,
                firm_mwh=quantity,
                value_per_mwh=30.0,
                shortfall_cost_per_mwh=10.0,
            ),
        )
        parts["markets"] += (
            Market("NBP", day, bid=28.0, ask=28.5, max_buy_mwh=500.0, max_sell_mwh=0.0),
        )
    result = optimise(_book(days=days, **parts))

    trade, held = result.plans
    assert [(a.first_day, a.last_day, a.mwh_per_day, a.amount) for a in trade.actions] == [
        (D1, D2, 100.0, -5700.0),
        (D3, D3, 60.0, -1710.0),
    ]
    assert [(s.first_day, s.last_day, s.mwh_per_day, s.amount) for s in held.shortfalls] == [
        (D1, D2, 100.0, -2000.0),
        (D3, D3, 60.0, -600.0),
    ]


def test_a_break_even_commitment_is_not_taken() -> None:
    result = optimise(
        _book(
            inflows=(Inflow("supply", "contract", "TTF", D1, 100.0, cost_per_mwh=20.0),),
            markets=(Market("TTF", D1, bid=20.0, ask=20.0, max_buy_mwh=100.0, max_sell_mwh=100.0),),
        )
    )

    assert [plan.key for plan in result.plans] == ["held"]
    assert result.best.actions == ()


def test_the_parts_of_one_constraint_share_its_id_and_are_costed_together() -> None:
    days = (D1, D2)
    desk = {
        key: tuple(replace(item, day=day) for day in days for item in items)
        for key, items in _desk().items()
    }
    # One outage: the held route is down to 160 on the first day and shut on the second.
    parts = (
        Restriction("umm-1", "link", "held-route", D1, D1, maximum_mwh=160.0, label="BBL"),
        Restriction("umm-1", "link", "held-route", D2, D2, maximum_mwh=0.0, label="BBL"),
    )
    result = optimise(_book(days, restrictions=parts, **desk))
    clear = optimise(_book(days, **desk))

    held = _plans(result)["held"]
    assert [day.flows for day in held.days] == [(("held-route", 160.0),), ()]
    (cost,) = result.restrictions
    assert (cost.restriction_id, cost.label, cost.costed) == ("umm-1", "BBL", True)
    assert cost.cost == round(clear.best.value - result.best.value, 2)
    assert "RESTRICTIONS_NOT_ALL_COSTED" not in result.warnings

    with pytest.raises(ValueError, match="duplicate restriction part"):
        optimise(_book(days, restrictions=(parts[0], parts[0]), **desk))


def test_scheduled_storage_moves_are_lines_like_any_other() -> None:
    result = optimise(
        _book(
            inflows=(Inflow("withdrawal", "storage", "TTF", D1, 300.0, minimum_mwh=300.0),),
            outflows=(Outflow("injection", "storage", "TTF", D1, 300.0, firm_mwh=300.0),),
        )
    )

    assert result.best.days[0].deliveries == (("injection", 300.0),)
    assert result.best.short_mwh == 0.0


def test_only_the_first_restrictions_are_costed_and_the_rest_are_named() -> None:
    desk = _desk()
    restrictions = tuple(
        Restriction(f"r{index:02d}", "link", "held-route", D1, D1, maximum_mwh=600.0 - index)
        for index in range(wb.MAX_COSTED_RESTRICTIONS + 2)
    )
    result = optimise(_book(restrictions=restrictions, **desk))

    assert [item.costed for item in result.restrictions] == [True] * 8 + [False] * 2
    assert result.restrictions[-1].cost is None
    assert "RESTRICTIONS_NOT_ALL_COSTED" in result.warnings
    # Only the tightest cap binds, so lifting any other one changes nothing.
    assert {item.cost for item in result.restrictions[:8]} == {0.0}


def test_the_run_is_deterministic_and_its_result_is_plain_json() -> None:
    desk = _desk()
    outage = Restriction("umm-1", "link", "held-route", D1, D1, maximum_mwh=100.0)
    first = optimise(_book(restrictions=(outage,), **desk))
    shuffled = {key: tuple(reversed(value)) for key, value in desk.items()}
    second = optimise(_book(restrictions=(outage,), **shuffled))

    assert result_dict(first) == result_dict(second)
    data = json.loads(json.dumps(result_dict(first)))
    assert data["model"] == "whole-book/1"
    assert data["days"] == ["2026-12-14"]
    assert data["plans"][0]["money"]["value"] == data["plans"][0]["value"]
    assert data["plans"][0]["actions"][0]["first_day"] == "2026-12-14"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"currency": " "}, "currency"),
        ({"days": ()}, "at least one gas day"),
        ({"days": (D1, D3)}, "consecutive"),
        ({"inflows": (Inflow("a", "contract", "TTF", D2, 1.0),)}, "outside the horizon"),
        ({"inflows": (Inflow("a", "gift", "TTF", D1, 1.0),)}, "unknown inflow kind"),
        ({"inflows": (Inflow("a", "contract", "TTF", D1, 1.0, minimum_mwh=2.0),)}, "minimum above"),
        ({"inflows": (Inflow(" ", "contract", "TTF", D1, 1.0),)}, "cannot be empty"),
        ({"inflows": (Inflow("a", "contract", "TTF", D1, float("nan")),)}, "finite"),
        (
            {"inflows": (Inflow("a", "contract", "TTF", D1, 1.0, scheduled_mwh=-1.0),)},
            "scheduled take cannot be negative",
        ),
        (
            {"inflows": (Inflow("a", "contract", "TTF", D1, 1.0),) * 2},
            "duplicate inflow",
        ),
        (
            {"outflows": (Outflow("o", "sale", "TTF", D1, 1.0, firm_mwh=2.0),)},
            "firm quantity above",
        ),
        (
            {"markets": (Market("TTF", D1, bid=2.0, ask=1.0, max_buy_mwh=1.0, max_sell_mwh=1.0),)},
            "bid above ask",
        ),
        ({"links": (Link("l", "TTF", "TTF", D1, 1.0),)}, "same node"),
        ({"links": (Link("l", "TTF", "NBP", D1, 1.0, cost_per_mwh=-1.0),)}, "cannot be negative"),
        (
            {"stores": (Store("s", "TTF", 5.0, 4.0, 1.0, 1.0),)},
            "opening stock outside",
        ),
        (
            {"stores": (Store("s", "TTF", 1.0, 4.0, 1.0, 1.0, withdrawal_efficiency=0.0),)},
            "must be above 0 and at most 1",
        ),
        (
            {"restrictions": (Restriction("r", "link", "nowhere", D1, D1, 0.0),)},
            "no link nowhere",
        ),
        (
            {"restrictions": (Restriction("r", "store", "s", D1, D1, 0.0),)},
            "unknown restriction target",
        ),
        ({"cash_out": (CashOut("TTF", D2, 20.0, 22.0),)}, "outside the horizon"),
        ({"cash_out": (CashOut("TTF", D1, 23.0, 22.0),)}, "long price above short"),
        ({"cash_out": (CashOut("TTF", D1, -1.0, 22.0),)}, "cannot be negative"),
        ({"cash_out": (CashOut("TTF", D1, 20.0, 22.0),) * 2}, "duplicate cash-out"),
        (
            {"bounds": (Bound("link", "nowhere", D1, maximum_mwh=1.0),)},
            "bound: no link nowhere",
        ),
        (
            {"bounds": (Bound("injection", "nowhere", D1, maximum_mwh=1.0),)},
            "bound: no injection nowhere",
        ),
        ({"bounds": (Bound("stock", "s", D1),)}, "unknown bound target"),
        (
            {
                "links": (Link("l", "TTF", "NBP", D1, 1.0),),
                "bounds": (Bound("link", "l", D2, maximum_mwh=1.0),),
            },
            "bound l: gas day outside the horizon",
        ),
        (
            {
                "links": (Link("l", "TTF", "NBP", D1, 1.0),),
                "bounds": (Bound("link", "l", D1, 2.0, 1.0),),
            },
            "bound l: minimum above maximum",
        ),
        (
            {
                "links": (Link("l", "TTF", "NBP", D1, 1.0),),
                "bounds": (Bound("link", "l", D1, -1.0),),
            },
            "bound l minimum cannot be negative",
        ),
        (
            {
                "links": (Link("l", "TTF", "NBP", D1, 1.0),),
                "bounds": (Bound("link", "l", D1, maximum_mwh=1.0),) * 2,
            },
            "duplicate bound",
        ),
    ],
)
def test_invalid_input_is_refused(change: dict, message: str) -> None:
    parts = {"currency": "EUR", "days": (D1,)} | change
    with pytest.raises(ValueError, match=message):
        optimise(Book(**parts))


def test_a_store_loses_gas_on_the_way_in_and_on_the_way_out() -> None:
    store = Store(
        "cavern",
        "TTF",
        opening_mwh=100.0,
        maximum_mwh=1000.0,
        injection_limit_mwh=300.0,
        withdrawal_limit_mwh=190.0,
        injection_cost_per_mwh=0.5,
        withdrawal_cost_per_mwh=0.25,
        closing_minimum_mwh=100.0,
        injection_efficiency=0.9,
        withdrawal_efficiency=0.95,
    )
    result = optimise(
        _book(
            days=(D1, D2),
            inflows=(Inflow("supply", "contract", "TTF", D1, 500.0, cost_per_mwh=20.0),),
            markets=(
                Market("TTF", D1, bid=21.0, ask=21.2, max_buy_mwh=0.0, max_sell_mwh=1000.0),
                Market("TTF", D2, bid=26.0, ask=26.2, max_buy_mwh=0.0, max_sell_mwh=1000.0),
            ),
            stores=(store,),
        )
    )

    plan = _plans(result)["trade"]
    # 190 MWh at the hub on the dearer day takes 200 MWh out of the stock, which takes
    # 222.222 MWh injected the day before: both are measured at the hub, as nominated.
    injected = round(200 / 0.9, 6)
    assert plan.days[0].injections == (("cavern", injected),)
    assert plan.days[0].stock == (("cavern", 300.0),)
    assert plan.days[1].withdrawals == (("cavern", 190.0),)
    assert plan.days[1].stock == (("cavern", 100.0),)
    assert plan.days[0].sells == (("TTF", round(500 - 200 / 0.9, 6)),)
    assert plan.days[1].sells == (("TTF", 190.0),)
    assert plan.money.storage == round(200 / 0.9 * 0.5 + 190 * 0.25, 2)
    assert plan.value == round((500 - 200 / 0.9) * 21 + 190 * 26 - 500 * 20 - plan.money.storage, 2)


def test_a_cycle_that_loses_more_than_the_spread_pays_is_not_planned() -> None:
    store = Store(
        "cavern",
        "TTF",
        opening_mwh=100.0,
        maximum_mwh=1000.0,
        injection_limit_mwh=300.0,
        withdrawal_limit_mwh=300.0,
        closing_minimum_mwh=100.0,
        injection_efficiency=0.8,
        withdrawal_efficiency=0.8,
    )
    result = optimise(
        _book(
            days=(D1, D2),
            inflows=(Inflow("supply", "contract", "TTF", D1, 500.0, cost_per_mwh=20.0),),
            markets=(
                Market("TTF", D1, bid=21.0, ask=21.2, max_buy_mwh=0.0, max_sell_mwh=1000.0),
                Market("TTF", D2, bid=26.0, ask=26.2, max_buy_mwh=0.0, max_sell_mwh=1000.0),
            ),
            stores=(store,),
        )
    )

    plan = _plans(result)["trade"]
    # 26 x 0.64 is below 21: selling on the first day beats the cycle.
    assert plan.days[0].injections == ()
    assert plan.days[1].withdrawals == ()
    assert plan.days[0].sells == (("TTF", 500.0),)


def test_a_store_that_loses_gas_needs_the_lp_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    store = Store("cavern", "TTF", 10.0, 100.0, 10.0, 10.0, injection_efficiency=0.99)
    replace_in_engine(monkeypatch, "_highs", lambda: None)
    with pytest.raises(ValueError, match="needs the HiGHS solver"):
        optimise(_book(stores=(store,)))


def test_a_store_whose_bounds_cannot_be_met_is_refused() -> None:
    store = Store(
        "cavern",
        "TTF",
        opening_mwh=0.0,
        maximum_mwh=100.0,
        injection_limit_mwh=10.0,
        withdrawal_limit_mwh=10.0,
        closing_minimum_mwh=50.0,
    )
    with pytest.raises(ValueError, match="store's bounds cannot be met"):
        optimise(_book(stores=(store,)))


def _store_case() -> Book:
    store = Store(
        "cavern",
        "TTF",
        opening_mwh=100.0,
        maximum_mwh=1000.0,
        injection_limit_mwh=300.0,
        withdrawal_limit_mwh=300.0,
        injection_cost_per_mwh=0.5,
        withdrawal_cost_per_mwh=0.25,
        closing_minimum_mwh=100.0,
    )
    desk_1, desk_2 = _desk(D1), _desk(D2)
    parts = {key: desk_1[key] + desk_2[key] for key in desk_1}
    parts["markets"] = tuple(
        replace(market, bid=market.bid + 3.0, ask=market.ask + 3.0) if market.day == D2 else market
        for market in parts["markets"]
    )
    outage = Restriction("umm-1", "link", "held-route", D2, D2, maximum_mwh=200.0)
    return _book(days=(D1, D2), stores=(store,), restrictions=(outage,), **parts)


def test_the_kernel_without_highs_gives_the_same_money(monkeypatch: pytest.MonkeyPatch) -> None:
    books = [_book(**_desk()), _store_case()]
    with_highs = [optimise(book) for book in books]
    assert {result.solver for result in with_highs} == {"highs-lp"}

    replace_in_engine(monkeypatch, "_highs", lambda: None)
    for book, expected in zip(books, with_highs, strict=True):
        result = optimise(book)
        assert result.solver == "bounded-circulation/1"
        assert [(plan.key, plan.value) for plan in result.plans] == [
            (plan.key, plan.value) for plan in expected.plans
        ]
        assert [item.cost for item in result.restrictions] == [
            item.cost for item in expected.restrictions
        ]


def test_without_highs_a_network_larger_than_the_kernel_takes_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    days = tuple(D1 + timedelta(days=offset) for offset in range(120))
    store = Store("cavern", "TTF", 0.0, 100.0, 10.0, 10.0)
    inflows = tuple(
        Inflow(f"supply-{index}", "contract", "TTF", day, 10.0, cost_per_mwh=20.0)
        for day in days
        for index in range(20)
    )
    book = _book(days=days, inflows=inflows, stores=(store,))
    assert optimise(book).best.value == 0.0

    replace_in_engine(monkeypatch, "_highs", lambda: None)
    with pytest.raises(ValueError, match="the solver takes at most"):
        optimise(book)


def test_a_solve_that_runs_out_of_time_is_not_a_result(monkeypatch: pytest.MonkeyPatch) -> None:
    replace_in_engine(monkeypatch, "TIME_LIMIT_SECONDS", 0.0)
    with pytest.raises(wb.NotSolved, match="not solved"):
        optimise(_store_case())


def _swing(scheduled: float = 500.0, **market) -> Book:
    quote = {"bid": 22.0, "ask": 22.2} | market
    return _book(
        inflows=(
            Inflow(
                "tender",
                "contract",
                "NBP",
                D1,
                maximum_mwh=600.0,
                minimum_mwh=400.0,
                cost_per_mwh=20.0,
                scheduled_mwh=scheduled,
            ),
        ),
        outflows=(
            Outflow(
                "sale", "sale", "NBP", D1, maximum_mwh=500.0, firm_mwh=500.0, value_per_mwh=25.0
            ),
        ),
        markets=(Market("NBP", D1, max_buy_mwh=1000.0, max_sell_mwh=1000.0, **quote),),
    )


def test_a_take_within_the_swing_goes_up_when_the_hub_pays_more() -> None:
    result = optimise(_swing())

    best = result.best
    assert best.key == "trade"
    assert best.days[0].takes == (("tender", 600.0),)
    assert [(a.kind, a.mwh_per_day) for a in best.actions] == [("sell", 100.0)]
    assert best.money.supply == 12_000.0
    # With no trade allowed the take stays where it is scheduled.
    assert _plans(result)["held"].days[0].takes == (("tender", 500.0),)


def test_a_take_within_the_swing_goes_down_when_the_hub_is_cheaper() -> None:
    result = optimise(_swing(bid=18.0, ask=18.2))

    best = result.best
    assert best.days[0].takes == (("tender", 400.0),)
    assert [(a.kind, a.mwh_per_day) for a in best.actions] == [("buy", 100.0)]
    assert best.value == pytest.approx(500 * 25.0 - 400 * 20.0 - 100 * 18.2)


def test_a_take_that_gains_nothing_stays_at_the_schedule() -> None:
    result = optimise(_swing(bid=20.0, ask=20.0))

    assert [plan.key for plan in result.plans] == ["held"]
    assert result.best.days[0].takes == (("tender", 500.0),)
    assert result.best.actions == ()


def test_an_outage_caps_the_take_below_the_schedule() -> None:
    book = replace(
        _swing(),
        restrictions=(Restriction("outage", "inflow", "tender", D1, D1, 300.0, kind="outage"),),
    )

    result = optimise(book)

    best = result.best
    assert best.days[0].takes == (("tender", 300.0),)
    assert [(a.kind, a.mwh_per_day) for a in best.actions] == [("buy", 200.0)]


def test_a_schedule_outside_the_swing_is_brought_inside_it() -> None:
    book = _swing(scheduled=350.0, bid=19.0, ask=21.0)
    book = replace(book, outflows=(replace(book.outflows[0], maximum_mwh=300.0, firm_mwh=300.0),))

    result = optimise(book)

    # 400 is the least the contract lets the book take, whatever was scheduled.
    assert {plan.days[0].takes for plan in result.plans} == {(("tender", 400.0),)}
    assert _plans(result)["held"].unplaced_mwh == 100.0


def test_the_kernel_without_highs_sets_the_same_take(monkeypatch: pytest.MonkeyPatch) -> None:
    with_highs = optimise(_swing())
    replace_in_engine(monkeypatch, "_highs", lambda: None)

    without = optimise(_swing())

    assert without.best.days[0].takes == with_highs.best.days[0].takes == (("tender", 600.0),)
    assert without.best.value == pytest.approx(with_highs.best.value)
    assert optimise(_swing(bid=20.0, ask=20.0)).best.days[0].takes == (("tender", 500.0),)


# ------------------------------------------------------------------- a cargo at a terminal


def _terminal(
    berth: date = D1,
    *,
    offers: bool = False,
    prices: tuple[float, float, float] = (25.0, 25.0, 25.0),
) -> Book:
    """A 300 MWh cargo into a slot's tank: 100 MWh a day of send-out right over three gas
    days and a storage right that falls to nothing with them."""

    days = (D1, D2, D3)
    tank = Store(
        "tank",
        "Terminal",
        opening_mwh=0.0,
        maximum_mwh=300.0,
        injection_limit_mwh=300.0,
        withdrawal_limit_mwh=300.0,
        closing_value_per_mwh=25.0,
        stock_limits=((D1, 200.0), (D2, 100.0), (D3, 0.0)),
        label="Terminal tank",
    )
    links = [Link("send-out", "Terminal", "TTF", day, capacity_mwh=100.0) for day in days]
    stores = [tank]
    if offers:
        links += [
            Link(
                "extra-send-out",
                "Terminal",
                "TTF",
                day,
                capacity_mwh=50.0,
                cost_per_mwh=0.15,
                level="capacity",
                label="Terminal extra send-out",
            )
            for day in days
        ]
        stores.append(
            Store(
                "extra-storage",
                "Terminal",
                opening_mwh=0.0,
                maximum_mwh=100.0,
                injection_limit_mwh=100.0,
                withdrawal_limit_mwh=100.0,
                closing_value_per_mwh=0.0,
                stock_limits=((D3, 0.0),),
                holding_cost_per_mwh=0.02,
                level="capacity",
                label="Terminal extra storage",
            )
        )
    return _book(
        days=days,
        inflows=(Inflow("cargo", "lng", "Terminal", berth, 300.0, priced=False),),
        markets=tuple(
            Market("TTF", day, bid=price, ask=price + 0.2, max_buy_mwh=900.0, max_sell_mwh=900.0)
            for day, price in zip(days, prices, strict=True)
        ),
        links=tuple(links),
        stores=tuple(stores),
    )


def _sent(plan: wb.Plan, link: str = "send-out") -> list[float]:
    return [dict(day.flows).get(link, 0.0) for day in plan.days]


def test_a_declining_storage_right_sets_the_pace_out_of_the_tank() -> None:
    # The last gas day pays most, but the storage right does not let the cargo wait for it.
    result = optimise(_terminal(prices=(20.0, 25.0, 40.0)))

    best = result.best
    assert best.key == "trade"
    assert _sent(best) == [100.0, 100.0, 100.0]
    assert [dict(day.stock)["tank"] for day in best.days] == [200.0, 100.0, 0.0]
    assert best.unplaced == ()
    assert [(a.kind, a.first_day, a.mwh_per_day) for a in best.actions] == [
        ("sell", D1, 100.0),
        ("sell", D2, 100.0),
        ("sell", D3, 100.0),
    ]


def test_a_storage_right_with_room_lets_the_cargo_wait_for_the_dearer_day() -> None:
    book = _terminal(prices=(20.0, 25.0, 40.0))
    roomy = replace(book.stores[0], stock_limits=((D3, 0.0),))
    wide = tuple(replace(link, capacity_mwh=300.0) for link in book.links)

    best = optimise(replace(book, stores=(roomy,), links=wide)).best

    assert _sent(best) == [0.0, 0.0, 300.0]
    assert best.money.sold_at_hubs == 12000.0


def test_a_late_cargo_has_no_place_for_what_the_slot_no_longer_houses() -> None:
    result = optimise(_terminal(berth=D2))

    best = result.best
    # 300 MWh berth a gas day late: 100 leaves that day, the right houses 100, 100 has no
    # place at the terminal.
    assert _sent(best) == [0.0, 100.0, 100.0]
    assert [(item.node, item.first_day, item.mwh_per_day) for item in best.unplaced] == [
        ("Terminal", D2, 100.0)
    ]
    assert best.unplaced_mwh == 100.0


def test_offered_send_out_and_storage_house_a_late_cargo_at_their_price() -> None:
    result = optimise(_terminal(berth=D2, offers=True))

    plans = _plans(result)
    best = result.best
    assert best.key == "trade_and_book"
    assert best.unplaced == ()
    assert _sent(best) == [0.0, 100.0, 100.0]
    assert _sent(best, "extra-send-out") == [0.0, 50.0, 50.0]
    assert [dict(day.stock) for day in best.days] == [
        {"extra-storage": 0.0, "tank": 0.0},
        {"extra-storage": 50.0, "tank": 100.0},
        {"extra-storage": 0.0, "tank": 0.0},
    ]
    booked = [
        (a.kind, a.where, a.first_day, a.last_day, a.mwh_per_day, a.price_per_mwh, a.amount)
        for a in best.actions
        if a.kind != "sell"
    ]
    assert booked == [
        ("book_capacity", "extra-send-out", D2, D3, 50.0, 0.15, -15.0),
        ("book_storage", "extra-storage", D2, D2, 50.0, 0.02, -1.0),
    ]
    assert best.money.new_capacity == 16.0
    assert best.money.storage == 0.0
    # Hub trades alone leave the 100 MWh with no place; booking alone finds no buyer.
    assert plans["trade"].unplaced_mwh == 100.0
    assert best.value == pytest.approx(plans["trade"].value + 100 * 25.0 - 16.0)
    assert all("extra-storage" not in dict(day.stock) for day in plans["trade"].days)


def test_offered_storage_is_one_step_over_the_gas_days_it_holds_gas() -> None:
    book = _terminal(berth=D1, offers=True)
    # No send-out right on the first two gas days (an outage): the gas waits in storage.
    closed = (Restriction("umm-9", "link", "send-out", D1, D2, 0.0, label="Terminal"),)
    tank = replace(book.stores[0], stock_limits=((D1, 200.0), (D2, 200.0), (D3, 200.0)))
    offered = replace(book.stores[1], stock_limits=())
    links = tuple(link for link in book.links if link.link_id == "send-out")

    with pytest.raises(ValueError, match="starts and ends empty"):
        optimise(replace(book, stores=(tank, replace(offered, closing_minimum_mwh=1.0))))
    result = optimise(
        replace(
            book,
            stores=(tank, replace(offered, stock_limits=((D3, 0.0),))),
            links=links,
            restrictions=closed,
        )
    )

    best = result.best
    booked = [a for a in best.actions if a.kind == "book_storage"]
    assert [(a.first_day, a.last_day, a.mwh_per_day, a.amount) for a in booked] == [
        (D1, D2, 100.0, -4.0)
    ]
    assert [dict(day.stock)["tank"] for day in best.days] == [200.0, 200.0, 200.0]
    assert _sent(best) == [0.0, 0.0, 100.0]
    assert [(item.restriction_id, item.costed) for item in result.restrictions] == [("umm-9", True)]
    assert result.restrictions[0].cost == pytest.approx(4.0)


def test_holding_gas_in_the_books_own_store_is_a_storage_cost() -> None:
    store = Store(
        "cavern",
        "TTF",
        opening_mwh=100.0,
        maximum_mwh=100.0,
        injection_limit_mwh=100.0,
        withdrawal_limit_mwh=100.0,
        closing_minimum_mwh=100.0,
        holding_cost_per_mwh=0.5,
    )

    best = optimise(_book(days=(D1, D2), stores=(store,))).best

    assert best.money.storage == 100.0
    assert best.actions == ()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"stock_limits": ((D2, 1.0),)}, "limit outside the horizon"),
        ({"stock_limits": ((D1, 1.0), (D1, 2.0))}, "duplicate store s limit day"),
        (
            {"stock_limits": ((D1, 0.5),), "minimum_mwh": 1.0, "closing_minimum_mwh": 1.0},
            "below its minimum",
        ),
        ({"stock_limits": ((D1, 1.0),), "closing_minimum_mwh": 2.0}, "above the last limit"),
        ({"holding_cost_per_mwh": -0.1}, "holding cost cannot be negative"),
        ({"level": "borrowed"}, "unknown store level"),
        ({"level": "capacity"}, "starts and ends empty"),
    ],
)
def test_a_store_right_that_does_not_fit_is_refused(change: dict, message: str) -> None:
    store = replace(Store("s", "TTF", 1.0, 4.0, 1.0, 1.0), **change)
    with pytest.raises(ValueError, match=message):
        optimise(_book(stores=(store,)))


def test_the_kernel_without_highs_plans_the_terminal_alike(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    books = [_terminal(prices=(20.0, 25.0, 40.0)), _terminal(berth=D2, offers=True)]
    with_highs = [optimise(book) for book in books]
    replace_in_engine(monkeypatch, "_highs", lambda: None)

    for book, expected in zip(books, with_highs, strict=True):
        result = optimise(book)
        assert result.solver == "bounded-circulation/1"
        assert [(plan.key, plan.value, plan.unplaced_mwh) for plan in result.plans] == [
            (plan.key, plan.value, plan.unplaced_mwh) for plan in expected.plans
        ]


# ----------------------------------------------------------------- one step held, rest re-planned


def _cost(book: Book, key: str, *holds: Hold) -> HoldCost:
    (cost,) = hold_costs(book, key, [holds])
    return cost


def test_a_step_left_out_costs_what_the_rest_of_the_plan_cannot_make_up() -> None:
    book = _book(**_desk())
    plans = _plans(optimise(book))
    best = plans["trade_and_book"]
    assert best.days[0].flows == (("held-route", 660.0), ("new-route", 500.0))
    assert best.days[0].buys == (("TTF", 160.0),)
    assert best.days[0].sells == (("NBP", 360.0),)

    # Without the new capacity the best left is the plan that only trades.
    no_route = _cost(book, "trade_and_book", Hold("link", "new-route", D1, 0.0))
    assert no_route == HoldCost(True, cost=246.0, short_mwh=0.0, unpenalised_short_mwh=0.0)
    assert no_route.cost == round(best.value - plans["trade"].value, 2)
    # Without the sale at NBP the new route carries only the 140 the delivery still needs
    # and 200 is sold at TTF instead: 24,000 - 20,000 - 660 - 420 + 4,980 = 7,900.
    assert _cost(book, "trade_and_book", Hold("sell", "NBP", D1, 0.0)).cost == 148.0
    # The 160 bought at TTF earned 28.4 - 25.1 - 3 each over the new route.
    assert _cost(book, "trade_and_book", Hold("buy", "TTF", D1, 0.0)).cost == 48.0
    # Each set is costed on its own, in order; an empty set costs nothing.
    assert [
        cost.cost
        for cost in hold_costs(
            book,
            "trade_and_book",
            [
                [Hold("sell", "NBP", D1, 0.0)],
                [],
                [Hold("link", "new-route", D1, 0.0), Hold("link", "held-route", D1, 0.0)],
            ],
        )
    ] == [148.0, 0.0, 2028.0]


def test_a_flow_or_a_take_held_at_its_schedule_is_costed_against_the_plan() -> None:
    book = _book(**_desk())

    # 300 on the held route and 500 on the new one serve the delivery; 200 is sold at TTF.
    assert _cost(book, "trade_and_book", Hold("link", "held-route", D1, 300.0)).cost == 868.0
    # 600 MWh of supply at 20 replaced at the TTF ask of 25.1.
    assert _cost(book, "trade_and_book", Hold("inflow", "supply", D1, 400.0)).cost == 3060.0

    swing = _swing()
    costs = hold_costs(
        swing,
        "trade",
        [
            [Hold("inflow", "tender", D1, 500.0)],
            [Hold("inflow", "tender", D1, 600.0)],
            # Below the contract's least: held at the least, 400.
            [Hold("inflow", "tender", D1, 100.0)],
        ],
    )
    assert [cost.cost for cost in costs] == [200.0, 0.0, 420.0]


def test_a_hold_is_kept_inside_what_its_target_can_carry_and_to_its_own_gas_day() -> None:
    book = _book(**_desk())

    assert _cost(book, "trade_and_book", Hold("link", "held-route", D1, 9999.0)).cost == 0.0
    assert _cost(book, "trade_and_book", Hold("link", "new-route", D2, 0.0)).cost == 0.0
    # A target the level does not use, or the book does not hold, is left out.
    assert _cost(book, "held", Hold("link", "new-route", D1, 0.0)).cost == 0.0
    assert _cost(book, "held", Hold("sell", "NBP", D1, 0.0)).cost == 0.0
    assert _cost(book, "trade", Hold("stock", "nowhere", D1, 5.0)).cost == 0.0

    run = wb._Run(book)
    levers = dict(wb.LEVELS)["trade_and_book"]
    run.outcome(levers, skip=None)
    run.outcome(levers, skip=None, holds=(Hold("link", "new-route", D2, 0.0),))
    assert run.solves == 1


def test_a_hold_that_leaves_firm_gas_short_says_how_much() -> None:
    book = _book(**_desk())

    # With nothing new allowed the held route is all that serves the delivery.
    cost = _cost(book, "held", Hold("link", "held-route", D1, 0.0))
    assert cost == HoldCost(True, cost=15840.0, short_mwh=660.0, unpenalised_short_mwh=0.0)

    desk = _desk()
    desk["outflows"] = (replace(desk["outflows"][0], shortfall_cost_per_mwh=None),)
    unpriced = _book(**desk)
    cost = _cost(unpriced, "held", Hold("link", "held-route", D1, 500.0))
    assert cost == HoldCost(True, cost=1440.0, short_mwh=160.0, unpenalised_short_mwh=160.0)


def _lossy_store() -> Book:
    store = Store(
        "cavern",
        "TTF",
        opening_mwh=100.0,
        maximum_mwh=1000.0,
        injection_limit_mwh=300.0,
        withdrawal_limit_mwh=190.0,
        injection_cost_per_mwh=0.5,
        withdrawal_cost_per_mwh=0.25,
        closing_minimum_mwh=100.0,
        injection_efficiency=0.9,
        withdrawal_efficiency=0.95,
    )
    return _book(
        days=(D1, D2),
        inflows=(Inflow("supply", "contract", "TTF", D1, 500.0, cost_per_mwh=20.0),),
        markets=(
            Market("TTF", D1, bid=21.0, ask=21.2, max_buy_mwh=0.0, max_sell_mwh=1000.0),
            Market("TTF", D2, bid=26.0, ask=26.2, max_buy_mwh=0.0, max_sell_mwh=1000.0),
        ),
        stores=(store,),
    )


def test_storage_moves_are_held_at_the_hub_as_they_are_nominated() -> None:
    book = _lossy_store()
    plan = _plans(optimise(book))["trade"]
    assert plan.value == 614.72

    # No injection: all 500 is sold on the first day, 10,500 - 10,000 = 500.
    assert _cost(book, "trade", Hold("injection", "cavern", D1, 0.0)).cost == 114.72
    # Stock held at its opening level through the first day is the same thing.
    assert _cost(book, "trade", Hold("stock", "cavern", D1, 100.0)).cost == 114.72
    # 95 MWh at the hub takes 100 out of the stock, half the plan's cycle: half its gain.
    assert _cost(book, "trade", Hold("withdrawal", "cavern", D2, 95.0)).cost == 57.36
    # A stock level the injection rate cannot reach leaves no plan at all.
    assert _cost(book, "trade", Hold("stock", "cavern", D1, 900.0)) == HoldCost(False)


def test_a_hold_that_names_no_target_or_level_is_refused() -> None:
    book = _book(**_desk())

    with pytest.raises(ValueError, match="a hold's target must be one of"):
        hold_costs(book, "trade_and_book", [[Hold("outflow", "delivery", D1, 0.0)]])
    with pytest.raises(ValueError, match="zero or more"):
        hold_costs(book, "trade_and_book", [[Hold("link", "new-route", D1, -1.0)]])
    with pytest.raises(ValueError, match="no plan level"):
        hold_costs(book, "everything", [])


def test_the_kernel_without_highs_costs_a_hold_alike(monkeypatch: pytest.MonkeyPatch) -> None:
    book = _book(**_desk())
    holds = [
        [Hold("link", "new-route", D1, 0.0)],
        [Hold("sell", "NBP", D1, 0.0)],
        [Hold("link", "held-route", D1, 300.0)],
        [Hold("inflow", "supply", D1, 400.0)],
    ]
    expected = hold_costs(book, "trade_and_book", holds)

    replace_in_engine(monkeypatch, "_highs", lambda: None)
    assert hold_costs(book, "trade_and_book", holds) == expected


# ------------------------------------------------------------------------------- cash-out


def _short_case(**cash_out) -> Book:
    """A firm delivery at NBP with no recorded penalty and a hub that sells 60 of its 100."""

    return _book(
        outflows=(
            Outflow("firm", "obligation", "NBP", D1, 100.0, firm_mwh=100.0, value_per_mwh=30.0),
        ),
        markets=(Market("NBP", D1, bid=90.0, ask=95.0, max_buy_mwh=60.0, max_sell_mwh=0.0),),
        cash_out=(CashOut("NBP", D1, **cash_out),),
    )


def test_firm_gas_the_book_cannot_cover_is_delivered_and_paid_at_the_short_cash_out() -> None:
    result = optimise(_short_case(long_price=85.0, short_price=99.0))

    assert [plan.key for plan in result.plans] == ["trade", "held"]
    trade, held = result.plans
    # The delivery is made in full and paid for; the hub covers what it can, cash-out the rest.
    assert trade.days[0].deliveries == (("firm", 100.0),)
    assert trade.days[0].buys == (("NBP", 60.0),)
    assert trade.days[0].imbalance == (("NBP", -40.0),)
    assert (trade.short_mwh, trade.unpenalised_short_mwh, trade.shortfalls) == (0.0, 0.0, ())
    (left,) = trade.imbalances
    assert (left.node, left.side, left.mwh_per_day, left.price_per_mwh) == (
        "NBP",
        "short",
        40.0,
        99.0,
    )
    assert left.amount == -3960.0
    assert trade.money.cash_out_paid == 3960.0
    assert trade.value == round(100 * 30 - 60 * 95 - 40 * 99, 2)
    assert trade.imbalance_short_mwh == 40.0
    # Doing nothing new leaves the whole delivery to cash-out: priced, so it ranks by money.
    assert held.imbalance_short_mwh == 100.0
    assert held.value == round(100 * 30 - 100 * 99, 2)
    assert trade.value > held.value
    # Every firm delivery has a price for being short, so nothing is unknown.
    assert "PENALTY_NOT_RECORDED" not in result.warnings


def test_a_cash_out_is_never_valued_better_than_the_hubs_own_quote() -> None:
    result = optimise(_short_case(long_price=92.0, short_price=93.0))

    trade = result.best
    # A short price under the ask is counted just over the ask: being out of balance never
    # looks better than trading at the hub.
    assert trade.days[0].buys == (("NBP", 60.0),)
    (left,) = trade.imbalances
    assert (left.mwh_per_day, left.price_per_mwh) == (40.0, 95.01)


def test_gas_that_must_be_taken_and_cannot_be_placed_is_paid_the_long_cash_out() -> None:
    parts = {
        "inflows": (
            Inflow("cargo", "lng", "ZEE", D1, 500.0, minimum_mwh=500.0, cost_per_mwh=18.0),
        ),
        "markets": (Market("ZEE", D1, bid=24.0, ask=24.2, max_buy_mwh=0.0, max_sell_mwh=300.0),),
    }
    result = optimise(_book(**parts, cash_out=(CashOut("ZEE", D1, 23.0, 26.0),)))

    plans = _plans(result)
    trade, held = plans["trade"], plans["held"]
    assert trade.days[0].sells == (("ZEE", 300.0),)
    assert trade.days[0].imbalance == (("ZEE", 200.0),)
    assert (trade.unplaced_mwh, trade.unplaced) == (0.0, ())
    (left,) = trade.imbalances
    assert (left.side, left.mwh_per_day, left.price_per_mwh, left.amount) == (
        "long",
        200.0,
        23.0,
        4600.0,
    )
    assert trade.value == round(300 * 24.0 + 200 * 23.0 - 9000.0, 2)
    assert held.imbalance_long_mwh == 500.0 and held.value == round(500 * 23.0 - 9000.0, 2)
    # A long price above the bid is counted just under the bid.
    dear = optimise(_book(**parts, cash_out=(CashOut("ZEE", D1, 25.0, 26.0),))).best
    assert dear.days[0].sells == (("ZEE", 300.0),)
    assert dear.imbalances[0].price_per_mwh == 23.99
    # With no long price the gas is left long and not valued, as before.
    bare = optimise(_book(**parts, cash_out=(CashOut("ZEE", D1, None, 26.0),))).best
    assert bare.unplaced_mwh == 200.0 and bare.imbalances == ()


def test_a_long_imbalance_stands_only_for_gas_the_book_had_to_take() -> None:
    flexible = Inflow("swing", "contract", "TTF", D1, 900.0, cost_per_mwh=10.0)
    cash_out = (CashOut("TTF", D1, 23.0, 26.0),)
    # Cheap gas the book may leave is not taken to be handed to cash-out.
    assert optimise(_book(inflows=(flexible,), cash_out=cash_out)).best.days[0].takes == ()
    must = Inflow("must", "contract", "TTF", D1, 100.0, minimum_mwh=100.0, cost_per_mwh=30.0)
    plan = optimise(_book(inflows=(flexible, must), cash_out=cash_out)).best
    # What must arrive is left long; no more than that.
    assert plan.imbalance_long_mwh == 100.0
    assert sum(mwh for _flow, mwh in plan.days[0].takes) == 100.0
    # Nor is it taken where the gas that must arrive has a delivery to go to.
    firm = Outflow("firm", "obligation", "TTF", D1, 100.0, firm_mwh=100.0, value_per_mwh=40.0)
    used = optimise(_book(inflows=(flexible, must), outflows=(firm,), cash_out=cash_out)).best
    assert used.imbalances == () and used.days[0].takes == (("must", 100.0),)


def test_no_sale_the_book_need_not_make_is_served_from_a_short_cash_out() -> None:
    supply = Inflow("supply", "contract", "NBP", D1, 100.0, minimum_mwh=100.0, cost_per_mwh=20.0)
    # 100 firm with no recorded penalty and up to 50 more at the buyer's call, at 120.
    sale = Outflow("sale", "sale", "NBP", D1, 150.0, firm_mwh=100.0, value_per_mwh=120.0)
    plan = optimise(
        _book(inflows=(supply,), outflows=(sale,), cash_out=(CashOut("NBP", D1, 85.0, 99.0),))
    ).best
    # Cash-out at 99 would pay against a sale at 120: the plan does not go short to make it.
    assert plan.days[0].deliveries == (("sale", 100.0),)
    assert plan.imbalances == ()


def test_an_imbalance_is_left_only_where_no_other_way_is_cheaper() -> None:
    parts = {
        "inflows": (
            Inflow("must", "contract", "TTF", D1, 500.0, minimum_mwh=500.0, cost_per_mwh=18.0),
        ),
        "markets": (Market("NBP", D1, bid=24.0, ask=24.2, max_buy_mwh=0.0, max_sell_mwh=900.0),),
        "cash_out": (CashOut("TTF", D1, 23.0, 26.0),),
    }
    # A held route to a hub that nets more than cash-out pays is used to its capacity.
    cheap = optimise(
        _book(**parts, links=(Link("held", "TTF", "NBP", D1, 300.0, cost_per_mwh=0.5),))
    ).best
    assert cheap.days[0].sells == (("NBP", 300.0),)
    assert cheap.days[0].imbalance == (("TTF", 200.0),)
    assert cheap.value == round(300 * (24.0 - 0.5) + 200 * 23.0 - 500 * 18.0, 2)
    # One that nets less is left alone: the gas is worth more at cash-out, and is told so.
    dear = optimise(
        _book(**parts, links=(Link("held", "TTF", "NBP", D1, 300.0, cost_per_mwh=4.0),))
    ).best
    assert dear.days[0].sells == ()
    assert dear.imbalance_long_mwh == 500.0
    assert dear.value == round(500 * 23.0 - 500 * 18.0, 2)


def test_a_recorded_penalty_stands_whatever_the_cash_out_says() -> None:
    result = optimise(
        _book(
            outflows=(
                Outflow(
                    "firm",
                    "obligation",
                    "NBP",
                    D1,
                    100.0,
                    firm_mwh=100.0,
                    value_per_mwh=30.0,
                    shortfall_cost_per_mwh=15.0,
                ),
            ),
            cash_out=(CashOut("NBP", D1, 20.0, 99.0),),
        )
    )

    plan = result.best
    assert plan.imbalances == ()
    (short,) = plan.shortfalls
    assert (short.mwh_per_day, short.penalty_per_mwh, short.amount) == (100.0, 15.0, -1500.0)


def test_an_imbalance_merges_over_gas_days_and_is_plain_json() -> None:
    days = (D1, D2, D3)
    result = optimise(
        _book(
            days,
            inflows=tuple(
                Inflow("must", "contract", "TTF", day, 50.0, minimum_mwh=50.0, cost_per_mwh=20.0)
                for day in days
            ),
            cash_out=tuple(CashOut("TTF", day, 23.0 if day != D3 else 22.0, 26.0) for day in days),
        )
    )

    plan = result.best
    assert [
        (i.first_day, i.last_day, i.mwh_per_day, i.price_per_mwh, i.amount) for i in plan.imbalances
    ] == [
        (D1, D2, 50.0, 23.0, 2300.0),
        (D3, D3, 50.0, 22.0, 1100.0),
    ]
    assert plan.money.cash_out_received == 3400.0
    stored = json.loads(json.dumps(result_dict(result)))
    assert stored["plans"][0]["imbalances"][0]["side"] == "long"
    assert stored["plans"][0]["days"][0]["imbalance"] == [["TTF", 50.0]]
    assert stored["plans"][0]["money"]["cash_out_received"] == 3400.0


def test_the_kernel_without_highs_settles_an_imbalance_alike(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    book = _short_case(long_price=85.0, short_price=99.0)
    expected = optimise(book)
    replace_in_engine(monkeypatch, "_highs", lambda: None)
    result = optimise(book)
    assert result.solver == "bounded-circulation/1"
    assert [(plan.key, plan.value, plan.imbalance_short_mwh) for plan in result.plans] == [
        (plan.key, plan.value, plan.imbalance_short_mwh) for plan in expected.plans
    ]


# ------------------------------------------------------------------------- fees to trade


def _with_fee(parts: dict, fee: float) -> dict:
    return parts | {"markets": tuple(replace(m, fee_per_mwh=fee) for m in parts["markets"])}


def test_the_fee_to_trade_is_counted_on_what_the_plan_buys_and_sells() -> None:
    result = optimise(_book(**_with_fee(_desk(), 0.05)))

    trade = _plans(result)["trade"]
    # The same trades at the same quotes as without a fee, and the fee as its own part.
    assert [(a.kind, a.where, a.mwh_per_day, a.price_per_mwh, a.amount) for a in trade.actions] == [
        ("buy", "NBP", 140.0, 28.6, -4004.0),
        ("sell", "TTF", 340.0, 24.9, 8466.0),
    ]
    assert trade.money.trade_fees == 24.0
    assert trade.value == 7802.0 - 24.0
    # A plan with no hub trade pays no fee.
    assert _plans(result)["held"].money.trade_fees == 0.0
    stored = json.loads(json.dumps(result_dict(result)))
    assert {p["key"]: p["money"]["trade_fees"] for p in stored["plans"]}["trade"] == 24.0


def test_a_trade_that_does_not_pay_its_fees_is_not_made() -> None:
    parts = {
        "markets": (
            Market("TTF", D1, bid=24.8, ask=25.0, max_buy_mwh=500.0, max_sell_mwh=500.0),
            Market("NBP", D1, bid=25.5, ask=25.7, max_buy_mwh=500.0, max_sell_mwh=500.0),
        ),
        "links": (Link("held-route", "TTF", "NBP", D1, capacity_mwh=300.0, cost_per_mwh=0.4),),
    }
    free = optimise(_book(**parts)).best
    # With no fee, buying at TTF and selling at NBP over the held route earns 0.10 a MWh.
    assert (free.key, free.value) == ("trade", 30.0)
    assert free.days[0].buys == (("TTF", 300.0),) and free.days[0].sells == (("NBP", 300.0),)

    # A fee of 0.06 on each side takes more than the 0.10: the plan leaves the trade.
    dear = optimise(_book(**_with_fee(parts, 0.06))).best
    assert (dear.actions, dear.value, dear.money.trade_fees) == ((), 0.0, 0.0)
    # A fee of 0.04 on each side leaves 0.02 a MWh: still made, and the fee is shown.
    thin = optimise(_book(**_with_fee(parts, 0.04))).best
    assert thin.days[0].buys == (("TTF", 300.0),)
    assert (thin.money.trade_fees, thin.value) == (24.0, 6.0)


def test_a_cash_out_stays_worse_than_the_hub_after_its_fee() -> None:
    book = _short_case(long_price=85.0, short_price=95.5)
    book = replace(book, markets=tuple(replace(m, fee_per_mwh=1.0) for m in book.markets))
    trade = optimise(book).best

    # The hub costs 96 a MWh after its fee, so a short price of 95.5 is counted just over it
    # and the hub is still bought first.
    assert trade.days[0].buys == (("NBP", 60.0),)
    (left,) = trade.imbalances
    assert (left.mwh_per_day, left.price_per_mwh) == (40.0, 96.01)
    assert trade.money.trade_fees == 60.0


def test_a_fee_to_trade_below_zero_is_refused() -> None:
    with pytest.raises(ValueError, match="fee to trade"):
        optimise(_book(**_with_fee(_desk(), -0.01)))


def test_the_kernel_without_highs_counts_the_fee_alike(monkeypatch: pytest.MonkeyPatch) -> None:
    book = _book(**_with_fee(_desk(), 0.05))
    expected = optimise(book)
    replace_in_engine(monkeypatch, "_highs", lambda: None)
    result = optimise(book)
    assert result.solver == "bounded-circulation/1"
    assert [(plan.key, plan.value, plan.money.trade_fees) for plan in result.plans] == [
        (plan.key, plan.value, plan.money.trade_fees) for plan in expected.plans
    ]


# ------------------------------------------------------- what the clock leaves of a gas day


def test_a_ceiling_is_all_a_route_can_still_carry_that_gas_day() -> None:
    desk = _desk()
    plans = _plans(optimise(_book(**desk, bounds=(Bound("link", "held-route", D1, 0.0, 300.0),))))

    assert plans["trade"].days[0].flows == (("held-route", 300.0),)
    assert plans["trade_and_book"].days[0].flows == (("held-route", 300.0), ("new-route", 500.0))
    # Without the ceiling the held route carries 660 and the plan is worth 8,048.
    assert (plans["trade_and_book"].value, plans["trade"].value) == (7180.0, 6830.0)

    # A gas day with nothing left to move: neither route is in any plan.
    closed = (
        Bound("link", "held-route", D1, maximum_mwh=0.0),
        Bound("link", "new-route", D1, maximum_mwh=0.0),
    )
    result = optimise(_book(**desk, bounds=closed))
    assert [plan.key for plan in result.plans] == ["trade", "held"]
    assert result.best.days[0].flows == ()
    assert result.best.days[0].buys == (("NBP", 800.0),)


def _no_spread() -> dict:
    """A held route to a hub that pays less than the one the gas is at."""

    return {
        "inflows": (
            Inflow("supply", "contract", "TTF", D1, maximum_mwh=1000.0, cost_per_mwh=20.0),
        ),
        "markets": (
            Market("TTF", D1, bid=24.9, ask=25.1, max_buy_mwh=2000.0, max_sell_mwh=2000.0),
            Market("NBP", D1, bid=24.0, ask=24.2, max_buy_mwh=2000.0, max_sell_mwh=2000.0),
        ),
        "links": (Link("held-route", "TTF", "NBP", D1, capacity_mwh=660.0, cost_per_mwh=1.0),),
    }


def test_gas_that_has_already_flowed_is_carried_whether_it_pays_or_not() -> None:
    plain = optimise(_book(**_no_spread())).best
    assert (plain.days[0].flows, plain.value) == ((), 4900.0)

    floor = (Bound("link", "held-route", D1, 200.0),)
    plan = optimise(_book(**_no_spread(), bounds=floor)).best
    assert plan.days[0].flows == (("held-route", 200.0),)
    assert plan.days[0].sells == (("NBP", 200.0), ("TTF", 800.0))
    # 200 MWh sold 0.9 lower after 1.0 to move it: the money is the book's own, with
    # nothing in it for carrying the floor.
    assert plan.value == round(4900.0 - 200 * (0.9 + 1.0), 2)
    assert plan.money.transport == 200.0


def test_a_floor_the_book_has_no_gas_for_fails_no_plan() -> None:
    desk = _no_spread()
    desk["inflows"] = ()
    desk["markets"] = desk["markets"][1:]
    result = optimise(_book(**desk, bounds=(Bound("link", "held-route", D1, 200.0),)))

    assert result.best.days[0].flows == ()
    assert result.best.value == 0.0


def test_a_route_moves_between_what_has_flowed_and_what_the_hours_left_carry() -> None:
    bounds = (Bound("link", "held-route", D1, 100.0, 500.0),)
    book = _book(**_desk(), bounds=bounds)
    plans = _plans(optimise(book))

    # The flow is one figure, whichever side of the floor it was planned on.
    assert plans["trade"].days[0].flows == (("held-route", 500.0),)
    assert plans["trade"].value == 7370.0
    assert plans["trade"].money.transport == 500.0

    # A hold sets the whole flow, and never below what has already flowed.
    wide = _book(**_desk(), bounds=(Bound("link", "held-route", D1, 100.0, 660.0),))
    assert _cost(wide, "trade_and_book", Hold("link", "held-route", D1, 300.0)).cost == 868.0
    assert _cost(wide, "trade_and_book", Hold("link", "held-route", D1, 9999.0)).cost == 0.0
    at_floor = _cost(wide, "trade_and_book", Hold("link", "held-route", D1, 100.0))
    assert _cost(wide, "trade_and_book", Hold("link", "held-route", D1, 50.0)) == at_floor


def test_an_outage_and_the_clock_both_cap_a_route() -> None:
    outage = (Restriction("outage", "link", "held-route", D1, D1, 250.0),)
    bounds = (Bound("link", "held-route", D1, 300.0, 500.0),)
    plan = _plans(optimise(_book(**_desk(), restrictions=outage, bounds=bounds)))["trade"]

    assert plan.days[0].flows == (("held-route", 250.0),)


def test_storage_moves_are_bounded_at_the_hub_as_they_are_nominated() -> None:
    book = _lossy_store()
    assert _plans(optimise(book))["trade"].value == 614.72

    less_in = replace(book, bounds=(Bound("injection", "cavern", D1, maximum_mwh=100.0),))
    plan = _plans(optimise(less_in))["trade"]
    assert plan.days[0].injections == (("cavern", 100.0),)
    # 100 in keeps 90, and 90 out of the stock is 85.5 at the hub.
    assert plan.days[1].withdrawals == (("cavern", 85.5),)

    # 95 MWh at the hub is half the plan's withdrawal: half its gain, as a hold at 95 costs.
    less_out = replace(book, bounds=(Bound("withdrawal", "cavern", D2, 50.0, 95.0),))
    plan = _plans(optimise(less_out))["trade"]
    assert plan.days[1].withdrawals == (("cavern", 95.0),)
    assert plan.value == round(614.72 - 57.36, 2)

    # A withdrawal already made today is in the plan, though selling the gas today pays less.
    made = replace(book, bounds=(Bound("withdrawal", "cavern", D1, 38.0, 190.0),))
    plan = _plans(optimise(made))["trade"]
    assert plan.days[0].withdrawals == (("cavern", 38.0),)
    assert plan.value < 614.72
    held = replace(book, bounds=(Bound("withdrawal", "cavern", D2, 50.0, 190.0),))
    assert _cost(held, "trade", Hold("withdrawal", "cavern", D2, 95.0)).cost == 57.36


def test_the_kernel_without_highs_keeps_the_same_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    books = [
        _book(**_desk(), bounds=(Bound("link", "held-route", D1, 100.0, 500.0),)),
        _book(**_no_spread(), bounds=(Bound("link", "held-route", D1, 200.0),)),
        replace(_store_case(), bounds=(Bound("injection", "cavern", D1, 50.0, 120.0),)),
    ]
    expected = [optimise(book) for book in books]
    replace_in_engine(monkeypatch, "_highs", lambda: None)
    for book, with_highs in zip(books, expected, strict=True):
        result = optimise(book)
        assert result.solver == "bounded-circulation/1"
        assert [(plan.key, plan.value) for plan in result.plans] == [
            (plan.key, plan.value) for plan in with_highs.plans
        ]
        assert [plan.days[0].flows for plan in result.plans] == [
            plan.days[0].flows for plan in with_highs.plans
        ]


def test_a_book_with_bounds_is_plain_json() -> None:
    book = _book(**_desk(), bounds=(Bound("link", "held-route", D1, 100.0),))
    json.dumps(result_dict(optimise(book)), allow_nan=False)


# -------------------------------------------------------------------------- limits on trades


def _needs(per_day: float = 500.0, days: tuple[date, ...] = (D1, D2, D3), **parts) -> Book:
    """A firm delivery at TTF each gas day that only the hub can cover."""

    return _book(
        days,
        outflows=tuple(
            Outflow(
                f"delivery-{index}",
                "obligation",
                "TTF",
                day,
                maximum_mwh=per_day,
                firm_mwh=per_day,
                value_per_mwh=30.0,
                shortfall_cost_per_mwh=15.0,
            )
            for index, day in enumerate(days)
        ),
        markets=tuple(
            Market("TTF", day, bid=24.9, ask=25.1 + index, max_buy_mwh=2000.0, max_sell_mwh=2000.0)
            for index, day in enumerate(days)
        ),
        **parts,
    )


def _traded(plan: wb.Plan, side: str) -> list[float]:
    return [sum(mwh for _node, mwh in getattr(day, side)) for day in plan.days]


def test_a_limit_holds_what_is_bought_over_its_gas_days() -> None:
    free = optimise(_needs()).best
    assert _traded(free, "buys") == [500.0, 500.0, 500.0]

    held = optimise(_needs(limits=(TradeLimit("TTF", D1, D3, most_bought_mwh=800.0),))).best
    # The room goes where a MWh is cheapest, and the rest of the delivery goes short.
    assert _traded(held, "buys") == [500.0, 300.0, 0.0]
    assert held.short_mwh == 700.0
    assert held.value == round(free.value - 200 * (30.0 + 15.0 - 26.1) - 500 * (45.0 - 27.1), 2)


def test_a_limit_counts_only_its_own_node_and_gas_days() -> None:
    limits = (TradeLimit("TTF", D2, D3, most_bought_mwh=0.0), TradeLimit("NBP", D1, D3, 0.0, 0.0))
    plan = optimise(_needs(limits=limits)).best
    assert _traded(plan, "buys") == [500.0, 0.0, 0.0]


def test_a_sale_inside_a_limit_makes_room_to_buy() -> None:
    spare = (Inflow("supply", "contract", "TTF", D1, maximum_mwh=400.0, minimum_mwh=400.0),)
    book = _needs(0.0, inflows=spare, limits=(TradeLimit("TTF", D1, D3, 0.0, 0.0),))
    book = replace(
        book,
        outflows=(Outflow("late", "obligation", "TTF", D3, 300.0, 300.0, 30.0, 15.0),),
    )
    plan = optimise(book).best
    # Nothing may be bought or sold net: 300 MWh sold on the first gas day is 300 MWh of
    # room for the last, and the rest of the supply has no buyer.
    assert _traded(plan, "sells") == [300.0, 0.0, 0.0]
    assert _traded(plan, "buys") == [0.0, 0.0, 300.0]


def test_a_limit_holds_what_is_sold() -> None:
    spare = tuple(
        Inflow(f"supply-{index}", "contract", "TTF", day, maximum_mwh=400.0, minimum_mwh=400.0)
        for index, day in enumerate((D1, D2, D3))
    )
    book = _needs(0.0, inflows=spare, limits=(TradeLimit("TTF", D1, D3, most_sold_mwh=500.0),))
    plan = optimise(replace(book, outflows=()))
    assert sum(_traded(plan.best, "sells")) == 500.0


def test_no_limit_and_a_limit_out_of_reach_plan_the_same() -> None:
    wide = (TradeLimit("TTF", D1, D1, 1e9, 1e9), TradeLimit("NBP", D1, D1))
    plain, held = optimise(_book(**_desk())), optimise(_book(**_desk(), limits=wide))
    assert [(plan.key, plan.value) for plan in held.plans] == [
        (plan.key, plan.value) for plan in plain.plans
    ]
    assert [plan.days[0].buys for plan in held.plans] == [plan.days[0].buys for plan in plain.plans]


def test_a_step_left_out_is_costed_inside_the_limit() -> None:
    book = _needs(limits=(TradeLimit("TTF", D1, D3, most_bought_mwh=800.0),))
    (cost,) = hold_costs(book, "trade", [(Hold("buy", "TTF", D1, 0.0),)])
    # Without the first gas day's purchase its room buys the next days' gas instead.
    assert cost.cost == round(500 * (45.0 - 25.1) - 200 * (45.0 - 26.1) - 300 * (45.0 - 27.1), 2)


def test_the_kernel_without_highs_keeps_the_same_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    books = [
        _needs(limits=(TradeLimit("TTF", D1, D3, most_bought_mwh=800.0),)),
        _book(**_desk(), limits=(TradeLimit("NBP", D1, D1, most_sold_mwh=100.0),)),
        replace(_store_case(), limits=(TradeLimit("TTF", D1, D3, 150.0, 50.0),)),
    ]
    expected = [optimise(book) for book in books]
    replace_in_engine(monkeypatch, "_highs", lambda: None)
    for book, with_highs in zip(books, expected, strict=True):
        result = optimise(book)
        assert result.solver == "bounded-circulation/1"
        assert [(plan.key, plan.value) for plan in result.plans] == [
            (plan.key, plan.value) for plan in with_highs.plans
        ]


@pytest.mark.parametrize(
    ("limits", "said"),
    [
        ((TradeLimit("TTF", D2, D1),), "ends before it starts"),
        ((TradeLimit("TTF", D1, D1, most_bought_mwh=-1.0),), "most bought"),
        ((TradeLimit("TTF", D1, D1, most_sold_mwh=float("nan")),), "most sold"),
        ((TradeLimit("", D1, D1),), "node cannot be empty"),
        ((TradeLimit("TTF", D1, D2), TradeLimit("TTF", D2, D3)), "duplicate limit"),
    ],
)
def test_a_limit_that_cannot_be_read_is_refused(limits: tuple, said: str) -> None:
    with pytest.raises(ValueError, match=said):
        optimise(_needs(limits=limits))


def test_a_book_with_limits_is_plain_json() -> None:
    book = _needs(limits=(TradeLimit("TTF", D1, D3, most_bought_mwh=800.0),))
    json.dumps(result_dict(optimise(book)), allow_nan=False)


# ------------------------------------------------ a floor under a contract's takes


def _tender(
    asks: tuple[float, ...] = (18.2, 19.2, 22.2), days: tuple[date, ...] = (D1, D2, D3), **parts
) -> Book:
    """A take of 400 to 600 MWh a day at 20, scheduled at 500, against a firm sale of 500."""

    return _book(
        days=(D1, D2, D3),
        inflows=tuple(
            Inflow(
                "tender",
                "contract",
                "NBP",
                day,
                maximum_mwh=600.0,
                minimum_mwh=400.0,
                cost_per_mwh=20.0,
                scheduled_mwh=500.0,
            )
            for day in days
        ),
        outflows=tuple(
            Outflow(f"sale-{day}", "sale", "NBP", day, 500.0, 500.0, value_per_mwh=25.0)
            for day in (D1, D2, D3)
        ),
        markets=tuple(
            Market("NBP", day, bid=ask - 0.2, ask=ask, max_buy_mwh=1000.0, max_sell_mwh=1000.0)
            for day, ask in zip((D1, D2, D3), asks, strict=True)
        ),
        **parts,
    )


def _takes(plan: wb.Plan) -> list[float]:
    return [sum(mwh for _name, mwh in day.takes) for day in plan.days]


def test_with_no_floor_each_gas_day_takes_what_its_own_price_says() -> None:
    assert _takes(optimise(_tender()).best) == [400.0, 400.0, 600.0]


def test_a_floor_lets_a_take_dip_on_one_gas_day_and_be_made_up_on_another() -> None:
    free = optimise(_tender()).best
    result = optimise(_tender(floors=(TakeFloor("tender", D1, D3, per_day_mwh=500.0),)))

    # 1,500 MWh over the three gas days: the 100 missing are taken where it costs least to
    # take them instead of buying, the second gas day, and the first still dips.
    assert _takes(result.best) == [400.0, 500.0, 600.0]
    assert result.best.value == pytest.approx(free.value - 100 * (20.0 - 19.2))
    # Every level keeps to it.
    assert all(sum(_takes(plan)) >= 1500.0 for plan in result.plans)


def test_a_floor_counts_what_earlier_gas_days_left_to_make_up_or_ran_ahead() -> None:
    behind = (TakeFloor("tender", D1, D3, per_day_mwh=500.0, carried_mwh=100.0),)
    ahead = (TakeFloor("tender", D1, D3, per_day_mwh=500.0, carried_mwh=-200.0),)

    # 1,600 MWh: the second gas day is filled first, where taking costs least.
    assert _takes(optimise(_tender(floors=behind)).best) == [400.0, 600.0, 600.0]
    assert _takes(optimise(_tender(floors=ahead)).best) == [400.0, 400.0, 600.0]


def test_a_floor_covers_only_its_own_gas_days() -> None:
    floors = (TakeFloor("tender", D1, D2, per_day_mwh=550.0),)

    # 1,100 MWh over the first two gas days; the third is as free as before.
    assert _takes(optimise(_tender(floors=floors)).best) == [500.0, 600.0, 600.0]


def test_a_floor_the_gas_days_cannot_carry_is_what_they_can_carry() -> None:
    floors = (TakeFloor("tender", D1, D3, per_day_mwh=500.0, carried_mwh=5000.0),)

    assert _takes(optimise(_tender(floors=floors)).best) == [600.0, 600.0, 600.0]


def test_an_outage_is_made_up_on_other_gas_days_unless_it_relieves_the_floor() -> None:
    outage = (Restriction("outage", "inflow", "tender", D3, D3, 300.0, kind="outage"),)
    owed = TakeFloor("tender", D1, D3, per_day_mwh=500.0)

    # The third gas day can carry 300 of its 500: the 200 missing are owed all the same, and
    # with the 200 the first two would have dipped they fill both to the most.
    result = optimise(_tender(floors=(owed,), restrictions=outage))
    assert _takes(result.best) == [600.0, 600.0, 300.0]
    # Under force majeure the outage's gas day owes what it can carry: 1,300 MWh in all.
    relieved = replace(owed, outage_relieves=True)
    result = optimise(_tender(floors=(relieved,), restrictions=outage))
    assert _takes(result.best) == [400.0, 600.0, 300.0]
    # What the outage costs is the plan without it, under the floor that would then hold.
    (cost,) = result.restrictions
    without = optimise(_tender(floors=(relieved,))).best
    assert cost.cost == pytest.approx(without.value - result.best.value)


def test_a_floor_asks_only_for_the_gas_days_its_inflow_is_in_the_book() -> None:
    floors = (TakeFloor("tender", D1, D3, per_day_mwh=500.0),)

    # The contract ends after the second gas day: 1,000 MWh over the two it is there.
    assert _takes(optimise(_tender(days=(D1, D2), floors=floors)).best) == [400.0, 600.0, 0.0]
    # A floor under an inflow that is not in the book holds nothing.
    other = (TakeFloor("gone", D1, D3, per_day_mwh=500.0),)
    assert _takes(optimise(_tender(floors=other)).best) == [400.0, 400.0, 600.0]


def test_a_take_held_at_its_schedule_is_costed_inside_the_floor() -> None:
    book = _tender(floors=(TakeFloor("tender", D1, D3, per_day_mwh=500.0),))

    (cost,) = hold_costs(book, "trade", [(Hold("inflow", "tender", D1, 500.0),)])

    # Held at 500 on the first gas day, the second may dip instead: 100 MWh taken at 20
    # where buying cost 18.2, in place of 100 where it cost 19.2.
    assert cost.cost == pytest.approx(100 * (19.2 - 18.2))


def test_the_kernel_without_highs_keeps_the_same_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    books = [
        _tender(floors=(TakeFloor("tender", D1, D3, per_day_mwh=500.0),)),
        _tender(floors=(TakeFloor("tender", D1, D3, per_day_mwh=500.0, carried_mwh=100.0),)),
        _tender(floors=(TakeFloor("tender", D1, D2, per_day_mwh=550.0),)),
    ]
    expected = [optimise(book) for book in books]
    replace_in_engine(monkeypatch, "_highs", lambda: None)
    for book, with_highs in zip(books, expected, strict=True):
        result = optimise(book)
        assert result.solver == "bounded-circulation/1"
        assert _takes(result.best) == _takes(with_highs.best)
        assert result.best.value == pytest.approx(with_highs.best.value)


@pytest.mark.parametrize(
    ("floors", "said"),
    [
        ((TakeFloor("tender", D2, D1, 500.0),), "ends before it starts"),
        ((TakeFloor("tender", D1, D3, -1.0),), "per day"),
        ((TakeFloor("tender", D1, D3, 500.0, float("nan")),), "carried"),
        ((TakeFloor("", D1, D3, 500.0),), "floor inflow cannot be empty"),
        (
            (TakeFloor("tender", D1, D2, 500.0), TakeFloor("tender", D2, D3, 500.0)),
            "duplicate floor",
        ),
    ],
)
def test_a_floor_that_cannot_be_read_is_refused(floors: tuple, said: str) -> None:
    with pytest.raises(ValueError, match=said):
        optimise(_tender(floors=floors))


def test_a_book_with_floors_is_plain_json() -> None:
    book = _tender(floors=(TakeFloor("tender", D1, D3, per_day_mwh=500.0, carried_mwh=-50.0),))
    json.dumps(result_dict(optimise(book)), allow_nan=False)


@pytest.mark.parametrize("highs", [True, False])
def test_gas_days_priced_alike_dip_from_the_last_one_back(monkeypatch, highs: bool) -> None:
    if not highs:
        replace_in_engine(monkeypatch, "_highs", lambda: None)
    # Buying in place of taking saves 0.8 on the first gas day and 0.4 on each of the other
    # two; the floor leaves room for two dips of 100.
    alike = _tender(
        asks=(19.2, 19.6, 19.6), floors=(TakeFloor("tender", D1, D3, per_day_mwh=1300.0 / 3),)
    )

    # The first gas day dips because it pays most; of the two priced alike the later one
    # dips: the nearer take is the first that can no longer be taken back.
    assert _takes(optimise(alike).best) == pytest.approx([400.0, 500.0, 400.0])
    # Lifting more works the same way: where no dip pays, the last gas day moves first.
    more = _tender(
        asks=(20.0, 20.0, 20.0),
        floors=(TakeFloor("tender", D1, D3, per_day_mwh=500.0, carried_mwh=100.0),),
    )
    assert _takes(optimise(more).best) == pytest.approx([500.0, 500.0, 600.0])


def test_what_a_floor_asks_and_what_its_gas_days_can_carry() -> None:
    floor = TakeFloor("tender", D1, D3, per_day_mwh=500.0, carried_mwh=100.0)
    relieved = replace(floor, outage_relieves=True)
    outage = (Restriction("outage", "inflow", "tender", D3, D3, 300.0),)

    assert wb.floor_owed(_tender(), floor) == (1600.0, 1800.0)
    # An outage takes from what the gas days can carry, and from what is asked where it
    # relieves the share.
    assert wb.floor_owed(_tender(restrictions=outage), floor) == (1600.0, 1500.0)
    assert wb.floor_owed(_tender(restrictions=outage), relieved) == (1400.0, 1500.0)
    # Only the gas days the take is in the book count, and what ran ahead is never owed back.
    assert wb.floor_owed(_tender(days=(D1, D2)), floor) == (1100.0, 1200.0)
    assert wb.floor_owed(_tender(), replace(floor, carried_mwh=-2000.0)) == (0.0, 1800.0)
    assert wb.floor_owed(_tender(), replace(floor, inflow_id="other")) == (0.0, 0.0)


# ------------------------------------------------- money paid later is worth less (financing)


def _carry(bid_later: float = 20.4, **parts) -> Book:
    """Gas bought on the first gas day can be kept in a free store and sold on the second."""

    store = Store(
        "cavern",
        "TTF",
        opening_mwh=0.0,
        maximum_mwh=1000.0,
        injection_limit_mwh=300.0,
        withdrawal_limit_mwh=300.0,
    )
    return _book(
        days=(D1, D2),
        markets=(
            Market("TTF", D1, bid=19.8, ask=20.0, max_buy_mwh=1000.0, max_sell_mwh=1000.0),
            Market("TTF", D2, bid=bid_later, ask=21.0, max_buy_mwh=1000.0, max_sell_mwh=1000.0),
        ),
        stores=(store,),
        **parts,
    )


def test_a_gas_day_paid_later_counts_for_less_and_the_wait_is_stated() -> None:
    plain = _plans(optimise(_book(**_desk())))["trade"]
    later = _plans(optimise(_book(**_desk(), worth=(Worth(D1, 0.99),))))["trade"]

    # One gas day alone: the same plan at the same prices, each part of the money as it is
    # invoiced, and the wait for the payment as its own part.
    assert later.actions == plain.actions
    assert replace(later.money, financing=0.0) == plain.money
    assert (plain.money.financing, plain.value) == (0.0, 7802.0)
    assert later.money.financing == 78.02
    assert later.value == 7802.0 - 78.02
    stored = json.loads(
        json.dumps(result_dict(optimise(_book(**_desk(), worth=(Worth(D1, 0.99),)))))
    )
    assert {p["key"]: p["money"]["financing"] for p in stored["plans"]}["trade"] == 78.02


@pytest.mark.parametrize("highs", [True, False])
def test_gas_carried_to_a_gas_day_paid_later_has_to_earn_the_wait(monkeypatch, highs: bool) -> None:
    if not highs:
        replace_in_engine(monkeypatch, "_highs", lambda: None)
    # Bought at 20.0 and sold the next gas day at 20.4: 0.40 a MWh on 300 MWh.
    free = optimise(_carry()).best
    assert free.days[0].buys == (("TTF", 300.0),) and free.days[1].sells == (("TTF", 300.0),)
    assert (free.value, free.money.financing) == (120.0, 0.0)

    # The second gas day is paid a month later, worth 1% less: 20.4 counts as 20.196, still
    # above 20.0, so the gas is carried and the wait takes 61.20 of the 120.
    thin = optimise(_carry(worth=(Worth(D2, 0.99),))).best
    assert thin.days[0].buys == (("TTF", 300.0),)
    assert (thin.money.sold_at_hubs, thin.money.bought_at_hubs) == (6120.0, 6000.0)
    assert thin.money.financing == 61.2
    assert thin.value == 58.8

    # Worth 3% less it counts as 19.788, below what the gas costs: nothing is carried.
    dear = optimise(_carry(worth=(Worth(D2, 0.97),))).best
    assert (dear.actions, dear.value, dear.money.financing) == ((), 0.0, 0.0)


def test_paying_later_counts_for_the_book() -> None:
    # A firm delivery on the second gas day can be bought for that day at 21.0, or bought the
    # day before at 20.9 and kept. Paid for a month later, 21.0 counts as 20.79: the gas is
    # bought on the day, and the later payment is in the book's favour.
    need = (Outflow("sale", "sale", "TTF", D2, 300.0, firm_mwh=300.0, value_per_mwh=25.0),)
    early = replace(
        _carry(outflows=need),
        markets=(
            Market("TTF", D1, bid=19.8, ask=20.9, max_buy_mwh=1000.0, max_sell_mwh=1000.0),
            Market("TTF", D2, bid=20.4, ask=21.0, max_buy_mwh=1000.0, max_sell_mwh=1000.0),
        ),
    )
    assert optimise(early).best.days[0].buys == (("TTF", 300.0),)

    late = optimise(replace(early, worth=(Worth(D2, 0.99),))).best
    assert late.days[0].buys == () and late.days[1].buys == (("TTF", 300.0),)
    # 7,500 received and 6,300 paid, both a month later: the net 1,200 is worth 12 less.
    assert late.money.financing == 12.0
    assert late.value == 1200.0 - 12.0


def test_stock_left_at_the_end_is_worth_what_the_day_after_is_paid_at() -> None:
    kept = Store(
        "cavern",
        "TTF",
        opening_mwh=0.0,
        maximum_mwh=1000.0,
        injection_limit_mwh=300.0,
        withdrawal_limit_mwh=300.0,
        closing_value_per_mwh=20.3,
    )
    book = replace(_carry(bid_later=19.9), stores=(kept,))
    # Bought at 20.0 on the first gas day and left in the store, where it is worth 20.3.
    full = optimise(book).best
    assert full.days[0].buys == (("TTF", 300.0),) and full.days[1].stock == (("cavern", 300.0),)
    assert (full.money.closing_stock, full.money.financing, full.value) == (6090.0, 0.0, 90.0)

    # The day after the last is paid a month later. Worth 1% less, 20.3 counts as 20.097:
    # the gas is still left, and the wait takes 60.90 of the 90.
    after = D2 + timedelta(days=1)
    thin = optimise(replace(book, worth=(Worth(after, 0.99),))).best
    assert (thin.money.closing_stock, thin.money.financing, thin.value) == (6090.0, 60.9, 29.1)
    # Worth 2% less it counts as 19.894, under what the gas costs: none is bought to be left.
    none = optimise(replace(book, worth=(Worth(after, 0.98),))).best
    assert (none.actions, none.money.closing_stock, none.value) == ((), 0.0, 0.0)


@pytest.mark.parametrize(
    ("worth", "message"),
    [
        ((Worth(D1 - timedelta(days=1), 0.99),), "no gas day of the run"),
        ((Worth(D2 + timedelta(days=2), 0.99),), "no gas day of the run"),
        ((Worth(D1, 0.0),), "must be above zero"),
        ((Worth(D1, float("nan")),), "finite number"),
        ((Worth(D1, 0.99), Worth(D1, 0.98)), "duplicate worth"),
    ],
)
def test_a_worth_that_does_not_fit_is_refused(worth: tuple[Worth, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        optimise(_carry(worth=worth))


def _gain_on_takes(book: Book, gain: float) -> Book:
    return replace(
        book,
        inflows=tuple(replace(item, minimum_gain_per_mwh=gain) for item in book.inflows),
    )


def _gain_on_stores(book: Book, gain: float, **changes) -> Book:
    return replace(
        book,
        stores=tuple(replace(store, minimum_gain_per_mwh=gain, **changes) for store in book.stores),
    )


@pytest.mark.parametrize("highs", [True, False])
def test_a_take_leaves_its_schedule_only_above_the_minimum_gain(monkeypatch, highs: bool) -> None:
    if not highs:
        replace_in_engine(monkeypatch, "_highs", lambda: None)
    # Taking 100 MWh more at 20 to sell at 22 earns 2.00 a MWh.
    free = optimise(_swing()).best
    assert (free.days[0].takes, free.money.minimum_gain) == ((("tender", 600.0),), 0.0)

    # Above a minimum gain of 1.50 the take still goes up; the 150 is counted against the
    # plan, and every other part of the money is what is invoiced.
    above = optimise(_gain_on_takes(_swing(), 1.5)).best
    assert above.days[0].takes == (("tender", 600.0),)
    assert above.money.minimum_gain == 150.0
    assert replace(above.money, minimum_gain=0.0) == free.money
    assert above.value == free.value - 150.0

    # Below one of 2.50 it stays where it is scheduled, and nothing is counted.
    below = optimise(_gain_on_takes(_swing(), 2.5))
    assert [plan.key for plan in below.plans] == ["held"]
    assert below.best.days[0].takes == (("tender", 500.0),)
    assert below.best.money.minimum_gain == 0.0

    # The same going down: taking 100 MWh less and buying them at 18.2 saves 1.80 a MWh.
    cheap = _swing(bid=18.0, ask=18.2)
    assert optimise(_gain_on_takes(cheap, 1.7)).best.days[0].takes == (("tender", 400.0),)
    assert optimise(_gain_on_takes(cheap, 1.7)).best.money.minimum_gain == 170.0
    assert optimise(_gain_on_takes(cheap, 1.9)).best.days[0].takes == (("tender", 500.0),)


def test_a_minimum_gain_counts_for_nothing_on_a_take_with_no_schedule() -> None:
    book = _book(**_desk())
    plain = optimise(book)
    gained = optimise(_gain_on_takes(book, 5.0))

    assert [plan.value for plan in gained.plans] == [plan.value for plan in plain.plans]
    assert all(plan.money.minimum_gain == 0.0 for plan in gained.plans)


@pytest.mark.parametrize("highs", [True, False])
def test_a_take_moved_to_another_gas_day_under_a_floor_counts_the_minimum_gain_once(
    monkeypatch, highs: bool
) -> None:
    if not highs:
        replace_in_engine(monkeypatch, "_highs", lambda: None)
    floors = (TakeFloor("tender", D1, D3, per_day_mwh=500.0),)
    # Under the floor 100 MWh move from the first gas day (bought at 18.2 instead of taken at
    # 20) to the third (taken at 20 and sold at 22): 3.80 a MWh moved.
    free = optimise(_tender(floors=floors)).best
    assert _takes(free) == [400.0, 500.0, 600.0]

    # A minimum gain of 3.00 is counted once on the 100 MWh moved, not once for each gas day.
    moved = optimise(_gain_on_takes(_tender(floors=floors), 3.0)).best
    assert _takes(moved) == [400.0, 500.0, 600.0]
    assert moved.money.minimum_gain == 300.0
    assert moved.value == pytest.approx(free.value - 300.0)

    # One of 4.00 is more than the move earns: every take stays where it is scheduled.
    kept = optimise(_gain_on_takes(_tender(floors=floors), 4.0)).best
    assert _takes(kept) == [500.0, 500.0, 500.0]
    assert kept.money.minimum_gain == 0.0

    # With no floor each gas day stands alone: at 1.90 only the third gas day's 2.00 pays.
    alone = optimise(_gain_on_takes(_tender(), 1.9)).best
    assert _takes(alone) == [500.0, 500.0, 600.0]
    assert alone.money.minimum_gain == 190.0


def test_takes_above_what_a_floor_schedules_together_count_the_minimum_gain_too() -> None:
    # Only the third gas day pays (sold at 22): 100 MWh more than the gas days are scheduled
    # at together, half the figure on the gas day and half on the total.
    floors = (TakeFloor("tender", D1, D3, per_day_mwh=400.0),)
    book = _tender(asks=(20.2, 20.2, 22.2), floors=floors)

    assert _takes(optimise(book).best) == [500.0, 500.0, 600.0]
    above = optimise(_gain_on_takes(book, 1.5)).best
    assert (_takes(above), above.money.minimum_gain) == ([500.0, 500.0, 600.0], 150.0)
    below = optimise(_gain_on_takes(book, 2.5)).best
    assert (_takes(below), below.money.minimum_gain) == ([500.0, 500.0, 500.0], 0.0)


@pytest.mark.parametrize("highs", [True, False])
def test_gas_through_a_store_counts_the_minimum_gain_once(monkeypatch, highs: bool) -> None:
    if not highs:
        replace_in_engine(monkeypatch, "_highs", lambda: None)
    # Bought at 20.0, kept and sold the next gas day at 20.4: 0.40 a MWh on 300 MWh.
    free = optimise(_carry()).best
    assert (free.value, free.money.minimum_gain) == (120.0, 0.0)

    # A minimum gain of 0.30 is counted once on the 300 MWh, in and out together.
    above = optimise(_gain_on_stores(_carry(), 0.3)).best
    assert above.days[0].injections == (("cavern", 300.0),)
    assert above.days[1].withdrawals == (("cavern", 300.0),)
    assert replace(above.money, minimum_gain=0.0) == free.money
    assert (above.money.minimum_gain, above.value) == (90.0, 30.0)

    # One of 0.50 is more than the two gas days' prices leave: nothing goes into the store.
    below = optimise(_gain_on_stores(_carry(), 0.5)).best
    assert (below.actions, below.value, below.money.minimum_gain) == ((), 0.0, 0.0)


def test_stock_taken_out_or_gas_put_in_and_kept_counts_the_minimum_gain_once() -> None:
    # 300 MWh in stock, worth 20.0 left at the end, 20.4 sold on the first gas day.
    stocked = {"opening_mwh": 300.0, "closing_value_per_mwh": 20.0}
    quiet = replace(
        _carry(bid_later=19.0),
        markets=(
            Market("TTF", D1, bid=20.4, ask=21.0, max_buy_mwh=1000.0, max_sell_mwh=1000.0),
            Market("TTF", D2, bid=19.0, ask=21.0, max_buy_mwh=1000.0, max_sell_mwh=1000.0),
        ),
    )
    out = optimise(_gain_on_stores(quiet, 0.3, **stocked)).best
    assert out.days[0].withdrawals == (("cavern", 300.0),)
    assert (out.money.minimum_gain, out.value) == (90.0, 300 * 20.4 - 90.0)
    held = optimise(_gain_on_stores(quiet, 0.5, **stocked)).best
    assert (held.actions, held.money.minimum_gain) == ((), 0.0)
    assert held.value == held.money.closing_stock == 6000.0

    # Bought at 20.0 and left in the store, where it is worth 20.3 at the end.
    worth = {"closing_value_per_mwh": 20.3}
    kept = optimise(_gain_on_stores(_carry(bid_later=19.9), 0.2, **worth)).best
    assert kept.days[1].stock == (("cavern", 300.0),)
    assert (kept.money.minimum_gain, kept.value) == (60.0, 30.0)
    none = optimise(_gain_on_stores(_carry(bid_later=19.9), 0.4, **worth)).best
    assert (none.actions, none.money.minimum_gain, none.value) == ((), 0.0, 0.0)


def test_gas_that_has_already_flowed_counts_no_minimum_gain() -> None:
    # 100 MWh arrived and went into the store earlier in the gas day: no choice any more.
    # Left there they are worth 19.6 at the end; taken out again they sell at 19.8.
    def flowed(gain: float) -> Book:
        return replace(
            _gain_on_stores(_carry(bid_later=19.0), gain, closing_value_per_mwh=19.6),
            inflows=(Inflow("supply", "contract", "TTF", D1, 100.0, 100.0, cost_per_mwh=19.0),),
            bounds=(Bound("injection", "cavern", D1, 100.0, 300.0),),
        )

    out = optimise(flowed(0.0)).best
    assert out.days[0].withdrawals == (("cavern", 100.0),)

    # Taking them out earns 0.20 a MWh, under a minimum gain of 0.30: they stay, and what
    # had already flowed counts nothing.
    plan = optimise(flowed(0.3)).best
    assert plan.days[0].injections == (("cavern", 100.0),)
    assert plan.days[0].withdrawals == ()
    assert plan.days[1].stock == (("cavern", 100.0),)
    assert plan.money.minimum_gain == 0.0
    # At 0.10 they come out again, and only that move is counted.
    again = optimise(flowed(0.1)).best
    assert again.days[0].withdrawals == (("cavern", 100.0),)
    assert again.money.minimum_gain == 10.0


def test_a_step_left_out_costs_what_it_earns_above_the_minimum_gain() -> None:
    book = _gain_on_stores(_carry(), 0.3)

    # The 300 MWh earn 120, 90 of it the minimum gain: left out, the plan is 30 lower.
    assert _cost(book, "trade", Hold("injection", "cavern", D1, 0.0)).cost == 30.0
    stored = json.loads(json.dumps(result_dict(optimise(book))))
    assert stored["plans"][0]["money"]["minimum_gain"] == 90.0
    assert stored["plans"][0]["money"]["value"] == 30.0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            {"inflows": (Inflow("t", "contract", "TTF", D1, 1.0, minimum_gain_per_mwh=-0.1),)},
            "inflow t minimum gain cannot be negative",
        ),
        (
            {"stores": (Store("s", "TTF", 0.0, 1.0, 1.0, 1.0, minimum_gain_per_mwh=float("nan")),)},
            "store s minimum gain must be a finite number",
        ),
        (
            {
                "days": (D1, D2),
                "inflows": tuple(
                    Inflow(
                        "t", "contract", "TTF", day, 1.0, scheduled_mwh=1.0, minimum_gain_per_mwh=g
                    )
                    for day, g in ((D1, 0.1), (D2, 0.2))
                ),
                "floors": (TakeFloor("t", D1, D2, per_day_mwh=1.0),),
            },
            "floor under t: its takes carry one minimum gain",
        ),
    ],
)
def test_a_minimum_gain_that_does_not_fit_is_refused(change: dict, message: str) -> None:
    parts = {"currency": "EUR", "days": (D1,)} | change
    with pytest.raises(ValueError, match=message):
        optimise(Book(**parts))


# ---------------------------------------- forced gas, unplaced gas and nested levels (D1-D3)
# Owner, 2026-12-14: "You can test all kinds of sizes to see if our whole book optimisation is
# correct." The size sweep found three plans that broke the engine's own rules; each is pinned
# here at its minimal book (docs/DECISIONS.md, 2026-12-14).


def _tank_book(**parts) -> Book:
    """An unpriced 100 MWh cargo landing at a terminal on D1, sent out to TTF at 50 a gas
    day, its tank holding nothing after D1."""

    return _book(
        (D1, D2),
        inflows=(Inflow("cargo", "lng", "Terminal", D1, 100.0, 100.0, priced=False),),
        links=tuple(Link("sendout", "Terminal", "TTF", day, 50.0) for day in (D1, D2)),
        stores=(Store("tank", "Terminal", 0.0, 100.0, 100.0, 100.0, stock_limits=((D2, 0.0),)),),
        **parts,
    )


def test_gas_forced_out_of_a_tank_is_left_long_where_it_is_sent_out() -> None:
    # D1: 50 MWh is sent out on D1 and 50 waits in the tank, which must be empty on D2: both
    # reach TTF the gas day they are sent out and are left long at 10 (was 500: the 50 sent
    # out on D2 was left unplaced at the terminal, though TTF had a long price).
    result = optimise(_tank_book(cash_out=tuple(CashOut("TTF", day, 10.0) for day in (D1, D2))))

    (plan,) = result.plans
    assert plan.value == 1000.0
    assert [d.imbalance for d in plan.days] == [(("TTF", 50.0),), (("TTF", 50.0),)]
    assert (plan.unplaced_mwh, plan.imbalance_long_mwh) == (0.0, 100.0)
    # With no long price on D2 the 50 MWh that cannot be sent out on D1 has nowhere to go
    # with a price: it is unplaced.
    partly = optimise(_tank_book(cash_out=(CashOut("TTF", D1, 10.0),))).best
    assert partly.value == 500.0
    assert (partly.unplaced_mwh, partly.imbalance_long_mwh) == (50.0, 50.0)


def test_gas_that_must_be_taken_under_a_floor_is_left_long_where_it_arrives() -> None:
    # 120 MWh over two gas days must be taken at 20 and has no use: it is taken when its
    # cash-out pays most (the floor leaves the spread to the book) and left long (was: no
    # long price at all for gas a floor forces, and the run failed for want of a place).
    result = optimise(
        _book(
            (D1, D2),
            inflows=tuple(
                Inflow("top", "contract", "NBP", day, 100.0, cost_per_mwh=20.0) for day in (D1, D2)
            ),
            floors=(TakeFloor("top", D1, D2, per_day_mwh=60.0),),
            cash_out=(CashOut("NBP", D1, 10.0), CashOut("NBP", D2, 12.0)),
        )
    )

    (plan,) = result.plans
    assert [d.takes for d in plan.days] == [(("top", 20.0),), (("top", 100.0),)]
    assert plan.imbalance_long_mwh == 120.0 and plan.unplaced_mwh == 0.0
    assert plan.value == 20 * 10.0 + 100 * 12.0 - 120 * 20.0 == -1000.0


def test_gas_kept_in_storage_where_it_could_be_left_long_is_not_left_long_later() -> None:
    # Gas forced on the book at TTF on D1, where it can be left long at 10, is not stored to
    # be left long on D2 at 20: forced gas is cashed out when it is forced out.
    cash_out = (CashOut("TTF", D1, 10.0), CashOut("TTF", D2, 20.0))
    store = Store("cavern", "TTF", 0.0, 100.0, 100.0, 100.0)
    forced = Inflow("cargo", "lng", "TTF", D1, 100.0, 100.0, priced=False)
    plan = optimise(_book((D1, D2), inflows=(forced,), stores=(store,), cash_out=cash_out)).best
    assert plan.value == 1000.0
    assert [d.imbalance for d in plan.days] == [(("TTF", 100.0),), ()]
    assert all(d.injections == () for d in plan.days)
    # Nor by moving it first to a node with no long price and storing it there.
    links = tuple(
        Link(link_id, source, target, day, 100.0)
        for link_id, source, target in (("out", "TTF", "B"), ("back", "B", "TTF"))
        for day in (D1, D2)
    )
    moved = optimise(
        _book(
            (D1, D2),
            inflows=(forced,),
            links=links,
            stores=(replace(store, node="B"),),
            cash_out=cash_out,
        )
    ).best
    assert moved.value == 1000.0 and moved.days[1].imbalance == ()
    # Stock a hub store opens with is the book's to keep: it is never taken out to be left
    # long.
    opened = optimise(
        _book((D1, D2), stores=(replace(store, opening_mwh=100.0),), cash_out=cash_out)
    )
    assert opened.best.imbalances == () and opened.best.value == 0.0


def test_gas_paid_for_by_its_seller_is_never_taken_to_be_left_unplaced() -> None:
    # D2: 100 MWh forced at TTF, sold at TTF's bid of 1; THE pays 5 to take gas (ask -5) and
    # has nowhere to send it. The trade plan sells at TTF and takes nothing at THE: 100 (was
    # 600: it took 100 at THE, was paid 500 and left it unplaced).
    result = optimise(
        _book(
            inflows=(Inflow("cargo", "lng", "TTF", D1, 100.0, 100.0),),
            markets=(
                Market("TTF", D1, bid=1.0, ask=2.0, max_buy_mwh=0.0, max_sell_mwh=100.0),
                Market("THE", D1, bid=-6.0, ask=-5.0, max_buy_mwh=1000.0, max_sell_mwh=1000.0),
            ),
        )
    )

    plans = _plans(result)
    assert plans["trade"].value == 100.0
    assert plans["trade"].days[0].buys == () and plans["trade"].unplaced_mwh == 0.0
    assert plans["held"].value == 0.0 and plans["held"].unplaced_mwh == 100.0


def test_a_mandate_is_not_defeated_by_buying_gas_and_leaving_the_book_s_own_unplaced() -> None:
    # D2: a 200 MWh cargo into a 200 MWh store at TTF; TTF 10/11 on D1, 20/21 on D2; the desk
    # may sell 100 net. The trade plan sells 100 on D2 and keeps 100: 2,000 (was 2,900: it
    # bought 100 on D1, left 100 of the cargo unplaced and sold 200 on D2, 100 net).
    result = optimise(
        _book(
            (D1, D2),
            inflows=(Inflow("cargo", "lng", "TTF", D1, 200.0, 200.0),),
            stores=(Store("tank", "TTF", 0.0, 200.0, 200.0, 200.0),),
            markets=(
                Market("TTF", D1, bid=10.0, ask=11.0, max_buy_mwh=1000.0, max_sell_mwh=1000.0),
                Market("TTF", D2, bid=20.0, ask=21.0, max_buy_mwh=1000.0, max_sell_mwh=1000.0),
            ),
            limits=(TradeLimit("TTF", D1, D2, most_sold_mwh=100.0),),
        )
    )

    plans = _plans(result)
    trade = plans["trade"]
    assert trade.value == 2000.0
    assert all(d.buys == () for d in trade.days) and trade.unplaced_mwh == 0.0
    assert trade.days[1].sells == (("TTF", 100.0),) and trade.days[1].stock == (("tank", 100.0),)
    # Held: the store keeps the whole cargo rather than leave any of it unplaced.
    assert plans["held"].unplaced_mwh == 0.0 and plans["held"].days[1].stock == (("tank", 200.0),)


def test_gas_is_left_unplaced_only_where_no_way_of_placing_it_is_open() -> None:
    # A forced cargo at A, a held route to B costing 3, a sale at B worth 1 for up to 60 MWh:
    # delivering loses 2 a MWh, but it is the only place for the gas, so 60 MWh go there and
    # 40 are unplaced (unknown is not zero; was: all 100 unplaced at no value).
    parts = {
        "inflows": (Inflow("cargo", "lng", "A", D1, 100.0, 100.0, priced=False),),
        "links": (Link("route", "A", "B", D1, 100.0, cost_per_mwh=3.0),),
        "outflows": (Outflow("sale", "sale", "B", D1, 60.0, value_per_mwh=1.0),),
    }
    (plan,) = optimise(_book(**parts)).plans
    assert plan.days[0].deliveries == (("sale", 60.0),)
    assert (plan.unplaced_mwh, plan.value) == (40.0, -120.0)
    # Where a heavier level could also sell at A at a bid below zero, its own plan is worth
    # less than the held one, which is open to it: it keeps the held plan and is left out.
    market = Market("A", D1, bid=-3.0, ask=-2.0, max_buy_mwh=0.0, max_sell_mwh=40.0)
    result = optimise(_book(markets=(market,), **parts))
    assert [(p.key, p.value, p.unplaced_mwh) for p in result.plans] == [("held", -120.0, 40.0)]


def test_no_gas_is_cycled_through_a_lossy_store_to_be_lost_instead_of_unplaced() -> None:
    store = Store("cavern", "TTF", 0.0, 1000.0, 100.0, 100.0, injection_efficiency=0.9)
    plan = optimise(
        _book(
            (D1, D2),
            inflows=(Inflow("cargo", "lng", "TTF", D1, 500.0, 500.0, priced=False),),
            stores=(replace(store, closing_value_per_mwh=None),),
        )
    ).best
    # 100 MWh is put into the store on D1 (90 kept); nothing comes out again to be lost.
    assert [d.injections for d in plan.days] == [(("cavern", 100.0),), ()]
    assert all(d.withdrawals == () for d in plan.days)
    assert plan.unplaced_mwh == 400.0


def test_a_heavier_level_never_ranks_below_a_lighter_level_it_contains() -> None:
    # D3: firm 100 MWh at NBP, no penalty, short cash-out 40; TTF at 44 over a route costing
    # 1; a hub X bids 50. The short price is planned above X's bid so that no plan goes short
    # to sell; so planned, the trade level would cover through TTF for 4,500 although the
    # cash-out the held plan settles for 4,000 is open to it. It keeps the held plan, and is
    # left out as changing nothing (was: trade -4,500 ranked below held -4,000).
    result = optimise(
        _book(
            outflows=(Outflow("firm", "obligation", "NBP", D1, 100.0, firm_mwh=100.0),),
            links=(Link("route", "TTF", "NBP", D1, 1000.0, cost_per_mwh=1.0),),
            markets=(
                Market("TTF", D1, bid=43.0, ask=44.0, max_buy_mwh=1000.0, max_sell_mwh=1000.0),
                Market("X", D1, bid=50.0, ask=51.0, max_buy_mwh=0.0, max_sell_mwh=1000.0),
            ),
            cash_out=(CashOut("NBP", D1, None, 40.0),),
        )
    )

    assert [(plan.key, plan.value) for plan in result.plans] == [("held", -4000.0)]
    (short,) = result.best.imbalances
    assert (short.side, short.mwh_per_day, short.price_per_mwh) == ("short", 100.0, 40.0)


def test_between_two_hubs_firm_gas_is_left_short_where_it_settles_cheaper() -> None:
    # Firm 100 MWh at TTF and at NBP with no penalty; 100 MWh of supply at TTF and a free
    # route to NBP; TTF short 41.96, NBP 42.92; a bid of 50 elsewhere lifts both short prices
    # as planned above it. They are lifted together, so the supply goes to NBP and the plan
    # is short at TTF, where it settles cheaper (the demo's 1 Dec, 2026-12-14: lifted to one
    # figure, the plan could go short at NBP and pay 258.49 more).
    result = optimise(
        _book(
            inflows=(Inflow("supply", "contract", "TTF", D1, 100.0, 100.0, priced=False),),
            outflows=tuple(
                Outflow(f"firm-{hub}", "obligation", hub, D1, 100.0, firm_mwh=100.0)
                for hub in ("TTF", "NBP")
            ),
            links=(Link("route", "TTF", "NBP", D1, 1000.0),),
            markets=(Market("X", D1, bid=50.0, ask=51.0, max_buy_mwh=0.0, max_sell_mwh=10.0),),
            cash_out=(CashOut("TTF", D1, None, 41.96), CashOut("NBP", D1, None, 42.92)),
        )
    )

    plan = result.best
    assert [(i.node, i.side, i.mwh_per_day) for i in plan.imbalances] == [("TTF", "short", 100.0)]
    assert plan.days[0].flows == (("route", 100.0),) and plan.value == -4196.0
    # Which of two equal planned prices a solve returns is not fixed, so the order itself is
    # pinned: both past the bid of 50 (by half a step at most), in the order they settle.
    book = _book(
        cash_out=(CashOut("TTF", D1, None, 41.96), CashOut("NBP", D1, None, 42.92)),
        markets=(Market("X", D1, bid=50.0, ask=51.0, max_buy_mwh=0.0, max_sell_mwh=10.0),),
    )
    planned = wb._cash_out_planned(book, wb._cash_out_prices(book))
    assert planned[(D1, "TTF")][1] == pytest.approx(50.01)
    assert 50.01 < planned[(D1, "NBP")][1] < 50.015


def test_a_short_price_already_above_the_bids_is_weighed_against_stock_as_it_settles() -> None:
    # Firm 100 MWh at CEGH and at TTF with no penalty and no gas; stock at CEGH worth 42.22
    # with a fee of 0.47 to draw (42.69 a MWh); CEGH short 42.67, TTF short 39.935; a bid of
    # 41 elsewhere. TTF's short is planned past 41; CEGH's already is, and stays at 42.67, so
    # the delivery is left short at CEGH rather than drawn from stock at 42.69 (the demo's
    # 17 Nov, 2026-12-14: moving CEGH's price with TTF's drew the stock and lost 184.88).
    days = (D1,)
    store = Store(
        "cavern",
        "CEGH",
        opening_mwh=500.0,
        maximum_mwh=1000.0,
        injection_limit_mwh=500.0,
        withdrawal_limit_mwh=500.0,
        withdrawal_cost_per_mwh=0.47,
        closing_value_per_mwh=42.22,
    )
    book = _book(
        days,
        outflows=tuple(
            Outflow(f"firm-{hub}", "obligation", hub, D1, 100.0, firm_mwh=100.0)
            for hub in ("CEGH", "TTF")
        ),
        stores=(store,),
        markets=(Market("X", D1, bid=41.0, ask=42.0, max_buy_mwh=0.0, max_sell_mwh=10.0),),
        cash_out=(CashOut("CEGH", D1, None, 42.67), CashOut("TTF", D1, None, 39.935)),
    )
    planned = wb._cash_out_planned(book, wb._cash_out_prices(book))
    assert planned[(D1, "CEGH")][1] == 42.67 and planned[(D1, "TTF")][1] == pytest.approx(41.01)

    plan = optimise(book).best
    assert plan.days[0].withdrawals == ()
    assert [(i.node, i.mwh_per_day) for i in plan.imbalances] == [("CEGH", 100.0), ("TTF", 100.0)]


# ------------------------------------------------------------- an overall time budget


def test_a_run_inside_its_time_budget_is_the_same_run() -> None:
    desk = _desk()
    outage = Restriction("umm-1", "link", "held-route", D1, D1, maximum_mwh=100.0)
    free = optimise(_book(restrictions=(outage,), **desk))
    with wb.deadline(600.0):
        assert 0 < whole_book_lp._time_limit() <= wb.TIME_LIMIT_SECONDS
        timed = optimise(_book(restrictions=(outage,), **desk))
    assert result_dict(timed) == result_dict(free)
    assert wb.time_left() is None and whole_book_lp._time_limit() == wb.TIME_LIMIT_SECONDS


def test_each_solve_runs_for_at_most_what_is_left_of_the_budget(monkeypatch) -> None:
    clock = [1000.0]
    replace_in_engine(monkeypatch, "_monotonic", lambda: clock[0])
    with wb.deadline(25.0):
        assert whole_book_lp._time_limit() == wb.TIME_LIMIT_SECONDS
        clock[0] += 21.5
        assert whole_book_lp._time_limit() == pytest.approx(3.5)
        clock[0] += 3.5
        with pytest.raises(wb.BudgetSpent):
            whole_book_lp._time_limit()
        # A spent budget is not solved, and says so: never a plan of nothing.
        with pytest.raises(wb.BudgetSpent):
            optimise(_book(**_desk()))


def test_holds_not_costed_in_time_are_left_out_never_costed_at_nothing(monkeypatch) -> None:
    book = _book(**_desk())
    key = optimise(book).best.key
    holds = [[Hold("sell", "NBP", D1, 0.0)], [Hold("buy", "TTF", D1, 0.0)]]
    in_time = hold_costs(book, key, holds)
    assert len(in_time) == 2
    clock = [0.0]
    solves = [0]
    original = whole_book_lp._run_model

    def counted(model, highspy):
        original(model, highspy)
        solves[0] += 1
        if solves[0] == 2:  # the base plan and the first hold, then the time is gone
            clock[0] += 1e6

    replace_in_engine(monkeypatch, "_monotonic", lambda: clock[0])
    replace_in_engine(monkeypatch, "_run_model", counted)
    with wb.deadline(60.0):
        late = hold_costs(book, key, holds)
    assert late == in_time[:1]
