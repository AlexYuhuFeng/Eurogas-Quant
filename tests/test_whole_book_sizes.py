"""The whole-book plan checked at every size, from a 10 GWh small-scale cargo to 2 TWh cargoes.

Owner, 2026-12-14: "You can test all kinds of sizes to see if our whole book optimisation is
correct." Each plan is checked against the book's inputs and its own steps
(``tests/support/whole_book_audit.py``), not against figures the engine printed once:

1. conservation: gas in equals gas out at every node and gas day; stores and cargo tanks
   evolve by their flows and losses inside their bounds;
2. limits: takes, deliveries, depth, routes, stores, mandates, floors; nothing negative; no
   hub bought and sold on one gas day; firm gas with no penalty served before any sale;
3. money: every part, the value and every step's amount recomputed from quantity x price;
4. optimality: scaling every quantity by k scales the value and the steps by k; relaxing a
   limit never lowers the value; a cheap cargo never lowers it and a dear one never raises
   it; every level is worth at least the lighter levels it contains; a hand-solved and a
   brute-forced case; a second formulation (one ``highspy`` LP with a variable per quantity)
   agrees on every level over deterministic seeds;
5. size: past what the hubs, the mandate, the routes and the storage can absorb, the surplus
   is stated (left long to cash-out with its price, or unplaced), never dropped or failed;
   solve time and model size stay inside a stated bound.

Every figure is invented; hub prices are synthetic (labelled "simulated" on the markets).
"""

from __future__ import annotations

import itertools
import math
import random
import time
from dataclasses import replace
from datetime import date, timedelta

import pytest

pytest.importorskip("highspy")

from eurogas_quant.optimization import whole_book as wb  # noqa: E402
from eurogas_quant.optimization.whole_book import (  # noqa: E402
    Book,
    Inflow,
    Link,
    Market,
    Store,
    optimise,
)
from tests.support.whole_book_audit import (  # noqa: E402
    BIAS_PER_MWH,
    VALUE_ROUNDING,
    Shape,
    audit,
    generated,
    oracle,
    plan_volume,
    scaled,
)

#: Cargo sizes (MWh): a small-scale cargo, the demo's old programme size, a part cargo, a
#: standard carrier (about 154,000 m3 at 6.5 MWh a m3) and a large carrier's worth.
SIZES = (10_000.0, 65_000.0, 300_000.0, 1_000_000.0, 2_000_000.0)
COUNTS = (1, 2, 5)
#: A generous bound on one ``optimise`` (every level) of these books, in seconds; the
#: engine's own limit per solve is ``whole_book.TIME_LIMIT_SECONDS``.
SOLVE_SECONDS = 5.0


def _shape(size: float, count: int, kind: str) -> Shape:
    """A book of ``kind`` around ``count`` cargoes of ``size``: every other quantity in
    proportion, so each kind means the same at every size."""

    k = size / 65_000.0
    base = Shape(
        cargo_mwh=size,
        cargoes=count,
        send_out_mwh=max(size / 6.0, 1.0),
        days=14,
    )
    if kind == "bare":
        return base
    absorbers = replace(
        base,
        depth_mwh=8_000.0 * k,
        mandate_mwh=60_000.0 * k * count,
        held_route_mwh=3_000.0 * k,
        bookable_route_mwh=2_000.0 * k,
        storage_mwh=40_000.0 * k,
        offered_storage_mwh=10_000.0 * k,
    )
    if kind == "absorbers":
        return absorbers
    obligations = replace(
        base,
        depth_mwh=12_000.0 * k,
        take_or_pay_mwh=1_500.0 * k,
        firm_delivery_mwh=2_500.0 * k,
        firm_penalty=None,
        forward_sale_mwh=1_000.0 * k,
        fee=0.02,
    )
    if kind == "obligations":
        return obligations
    if kind == "everything":
        return replace(
            absorbers,
            take_or_pay_mwh=1_500.0 * k,
            firm_delivery_mwh=2_500.0 * k,
            forward_sale_mwh=1_000.0 * k,
            fee=0.02,
        )
    if kind == "hub_cash_out":
        return replace(
            base,
            terminal=False,
            depth_mwh=5_000.0 * k,
            mandate_mwh=40_000.0 * k * count,
            held_route_mwh=3_000.0 * k,
            firm_delivery_mwh=2_500.0 * k,
            firm_penalty=5.0,
            cash_out=True,
        )
    raise ValueError(kind)


KINDS = ("bare", "absorbers", "obligations", "everything", "hub_cash_out")


def _optimised(book: Book):
    started = time.perf_counter()
    result = optimise(book)
    return result, time.perf_counter() - started


def _arcs(book: Book) -> int:
    """The engine's model size at its fullest level: arcs (LP columns) over every group."""

    run = wb._Run(book)
    levers = frozenset({wb.MARKET, wb.CAPACITY})
    return sum(len(run._arcs(days, levers, None)) for days in run.groups)


# ------------------------------------------------------------------ 1-3: every plan, every size


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("count", COUNTS)
@pytest.mark.parametrize("size", SIZES)
def test_every_plan_balances_holds_its_limits_and_adds_up(size, count, kind) -> None:
    book = generated(_shape(size, count, kind))
    result, seconds = _optimised(book)

    assert result.plans and result.solver == wb.LP_SOLVER
    assert audit(book, result) == []
    assert seconds < SOLVE_SECONDS
    assert _arcs(book) < wb.MAX_LP_ARCS


# --------------------------------------------------------------------- 4a: scaling invariance


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("k", (0.01, 7.0, 31.0))
def test_scaling_every_quantity_scales_the_value_and_the_steps(kind, k) -> None:
    book = generated(_shape(65_000.0, 2, kind))
    base = {plan.key: plan for plan in optimise(book).plans}
    big = {plan.key: plan for plan in optimise(scaled(book, k)).plans}

    assert set(big) == set(base)
    for key, plan in big.items():
        before = base[key]
        assert plan.rank == before.rank
        assert abs(plan.value - k * before.value) <= VALUE_ROUNDING * (1 + k) + 1e-9 * abs(
            plan.value
        )
        tol = 2e-6 * max(k, 1.0)
        assert plan.unplaced_mwh == pytest.approx(k * before.unplaced_mwh, abs=tol)
        assert plan.imbalance_long_mwh == pytest.approx(k * before.imbalance_long_mwh, abs=tol)
        if kind == "everything":
            # This book has plans of exactly one value that differ in their steps (gas sent
            # to NBP on 7 Jan and sold there, or stored and sold at TTF on 10 Jan: the same
            # money to the cent); which of them the solver returns is not scale-free.
            continue
        for now, then in zip(plan.days, before.days, strict=True):
            for name in (
                "takes",
                "deliveries",
                "flows",
                "buys",
                "sells",
                "injections",
                "withdrawals",
                "stock",
                "unplaced",
                "imbalance",
            ):
                mine = dict(getattr(now, name))
                theirs = {key2: k * mwh for key2, mwh in getattr(then, name)}
                for item in set(mine) | set(theirs):
                    assert mine.get(item, 0.0) == pytest.approx(theirs.get(item, 0.0), abs=tol), (
                        key,
                        now.day,
                        name,
                        item,
                    )


# ----------------------------------------------------------------------- 4b: monotonicity


def _best(book: Book):
    return optimise(book).best


def _no_lower(relaxed, base) -> None:
    """``relaxed`` (a plan of a book with a limit eased) is worth no less than ``base``: the
    old plan is still open to it. The biases that order plans of one value may cost a plan
    at most ``BIAS_PER_MWH`` a MWh it moves."""

    assert relaxed.unpenalised_short_mwh <= base.unpenalised_short_mwh + 1e-6
    if relaxed.unpenalised_short_mwh < base.unpenalised_short_mwh - 1e-6:
        return
    slack = VALUE_ROUNDING * 2 + BIAS_PER_MWH * plan_volume(base)
    assert relaxed.value >= base.value - slack


def _eased(book: Book, how: str) -> Book:
    if how == "depth":
        return replace(
            book,
            markets=tuple(
                replace(m, max_buy_mwh=m.max_buy_mwh * 2, max_sell_mwh=m.max_sell_mwh * 2)
                for m in book.markets
            ),
        )
    if how == "mandate":
        return replace(
            book,
            limits=tuple(
                replace(t, most_sold_mwh=t.most_sold_mwh * 3, most_bought_mwh=t.most_bought_mwh * 3)
                for t in book.limits
            ),
        )
    if how == "route":
        return replace(
            book,
            links=tuple(
                replace(lk, capacity_mwh=lk.capacity_mwh * 2)
                if lk.link_id in ("route", "route-to-book")
                else lk
                for lk in book.links
            ),
        )
    if how == "storage":
        return replace(
            book,
            stores=tuple(
                replace(
                    s,
                    maximum_mwh=s.maximum_mwh * 2,
                    injection_limit_mwh=s.injection_limit_mwh * 2,
                    withdrawal_limit_mwh=s.withdrawal_limit_mwh * 2,
                )
                if s.store_id in ("storage", "storage-on-offer")
                else s
                for s in book.stores
            ),
        )
    raise ValueError(how)


@pytest.mark.parametrize("how", ("depth", "mandate", "route", "storage"))
@pytest.mark.parametrize("size", SIZES)
def test_easing_a_limit_never_lowers_the_value(size, how) -> None:
    for kind in ("absorbers", "everything"):
        book = generated(_shape(size, 2, kind))
        _no_lower(_best(_eased(book, how)), _best(book))


@pytest.mark.parametrize("size", SIZES)
def test_a_longer_send_out_window_never_lowers_the_value(size) -> None:
    shape = replace(_shape(size, 2, "absorbers"), window_spare_days=0)
    base = _best(generated(shape))
    for spare in (1, 3):
        _no_lower(_best(generated(replace(shape, window_spare_days=spare))), base)


def _with_cargo(book: Book, cost: float, mwh: float) -> Book:
    day = book.days[3]
    return replace(
        book,
        inflows=(
            *book.inflows,
            Inflow("extra", "lng", "TTF", day, maximum_mwh=mwh, minimum_mwh=mwh, cost_per_mwh=cost),
        ),
    )


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("kind", ("bare", "absorbers", "hub_cash_out"))
def test_a_cargo_below_the_market_never_lowers_the_value_and_one_above_never_raises_it(
    size, kind
) -> None:
    book = generated(_shape(size, 1, kind))
    base = _best(book)
    cheapest_bid = min(m.bid for m in book.markets)
    dearest_use = max(
        [m.bid for m in book.markets]
        + [s.closing_value_per_mwh or 0.0 for s in book.stores]
        + [c.long_price or 0.0 for c in book.cash_out]
        + [o.value_per_mwh + (o.shortfall_cost_per_mwh or 0.0) for o in book.outflows]
    )
    # Below every bid less its fee, where the hub can take it all (depth to spare): it pays.
    roomy = replace(
        book,
        markets=tuple(
            replace(m, max_sell_mwh=m.max_sell_mwh + size, max_buy_mwh=m.max_buy_mwh + size)
            for m in book.markets
        ),
        limits=tuple(
            replace(t, most_sold_mwh=t.most_sold_mwh + size, most_bought_mwh=t.most_bought_mwh)
            for t in book.limits
        ),
    )
    roomy_base = _best(roomy)
    cheap = _best(_with_cargo(roomy, cheapest_bid - 1.0, size / 10))
    _no_lower(cheap, roomy_base)
    # Above anything its gas could earn anywhere: it can only cost.
    dear = _best(_with_cargo(book, dearest_use + 1.0, size / 10))
    assert dear.value <= base.value + VALUE_ROUNDING * 2


# ------------------------------------------------------------------------ 4c: dominance


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("size", SIZES)
def test_the_best_plan_and_every_heavier_level_are_worth_at_least_the_lighter(size, kind) -> None:
    result = optimise(generated(_shape(size, 2, kind)))
    plans = {plan.key: plan for plan in result.plans}
    best = result.best
    for plan in result.plans:
        assert best.unpenalised_short_mwh <= plan.unpenalised_short_mwh + 1e-6
        if abs(best.unpenalised_short_mwh - plan.unpenalised_short_mwh) <= 1e-6:
            assert best.value >= plan.value
        assert plan.value_vs_best == pytest.approx(plan.value - best.value, abs=0.011)
    contains = {
        "trade": ("held",),
        "book": ("held",),
        "trade_and_book": ("held", "trade", "book"),
    }
    for heavier, lighter in contains.items():
        if heavier not in plans:
            continue
        for key in lighter:
            if key in plans:
                _no_lower(plans[heavier], plans[key])


# ---------------------------------------------------------- 4d: solved by hand, by enumeration

D1 = date(2027, 1, 4)
D2 = D1 + timedelta(days=1)


def _two_hubs(cargo: float, route: float, depth_a: float, depth_b: float) -> Book:
    """Two hubs A and B, a route A to B, two gas days; a cargo delivered at A each gas day."""

    prices = {
        (D1, "A"): (20.0, 22.0),
        (D1, "B"): (25.0, 27.0),
        (D2, "A"): (24.0, 26.0),
        (D2, "B"): (25.0, 27.0),
    }
    return Book(
        currency="EUR",
        days=(D1, D2),
        inflows=tuple(
            Inflow("cargo", "lng", "A", day, cargo, cargo, cost_per_mwh=18.0) for day in (D1, D2)
        ),
        markets=tuple(
            Market(hub, day, bid, ask, depth, depth)
            for (day, hub), (bid, ask) in prices.items()
            for depth in ((depth_a if hub == "A" else depth_b),)
        ),
        links=tuple(Link("route", "A", "B", day, route, cost_per_mwh=2.0) for day in (D1, D2)),
    )


def test_a_two_hub_two_day_book_solved_by_hand() -> None:
    # 30 MWh a gas day at A, bought at 18. Gas day 1: B pays 25 less 2 to get there (23) and
    # A 20, so the route is filled (15 MWh, 345) and the rest sold at A (15 MWh, 300). Gas
    # day 2: A pays 24, more than B's 23, but A takes 20 MWh only (480): 10 MWh go to B (230).
    # Buying at A (22) to sell at B (23) would pay too, but the route is full. Cost 2 x 540.
    result = optimise(_two_hubs(cargo=30.0, route=15.0, depth_a=20.0, depth_b=25.0))
    plans = {plan.key: plan for plan in result.plans}

    assert plans["trade"].value == 345.0 + 300.0 + 480.0 + 230.0 - 1080.0 == 275.0
    assert [(d.sells, d.flows, d.buys) for d in plans["trade"].days] == [
        ((("A", 15.0), ("B", 15.0)), (("route", 15.0),), ()),
        ((("A", 20.0), ("B", 10.0)), (("route", 10.0),), ()),
    ]
    # Without hub trades the gas has nowhere to go: it is unplaced, its cost still paid.
    assert plans["held"].value == -1080.0 and plans["held"].unplaced_mwh == 60.0


def _enumerated(book: Book) -> float:
    """The best value of a ``_two_hubs`` book, every whole-MWh plan tried. The book is a
    network with whole-MWh limits, so its best plan is whole MWh (total unimodularity)."""

    best = 0.0
    for day in book.days:
        cargo = next(i for i in book.inflows if i.day == day)
        route = next(lk for lk in book.links if lk.day == day)
        a = next(m for m in book.markets if m.day == day and m.node == "A")
        b = next(m for m in book.markets if m.day == day and m.node == "B")
        day_best = -math.inf
        for flow, sell_a, buy_a, sell_b, buy_b in itertools.product(
            range(int(route.capacity_mwh) + 1),
            range(int(a.max_sell_mwh) + 1),
            range(int(a.max_buy_mwh) + 1),
            range(int(b.max_sell_mwh) + 1),
            range(int(b.max_buy_mwh) + 1),
        ):
            left_a = cargo.maximum_mwh + buy_a - sell_a - flow
            left_b = flow + buy_b - sell_b
            if left_a < 0 or left_b < 0 or left_b > 0:
                continue  # gas at B can go nowhere but a sale; gas left at A is unplaced
            if left_a > cargo.maximum_mwh:
                continue  # only gas the book had to take may be left unplaced
            value = (
                sell_a * a.bid
                + sell_b * b.bid
                - buy_a * a.ask
                - buy_b * b.ask
                - flow * route.cost_per_mwh
            )
            day_best = max(day_best, value)
        best += day_best - cargo.maximum_mwh * cargo.cost_per_mwh
    return best


@pytest.mark.parametrize(
    ("cargo", "route", "depth_a", "depth_b"),
    [(6.0, 3.0, 4.0, 5.0), (6.0, 6.0, 2.0, 3.0), (4.0, 1.0, 5.0, 5.0), (7.0, 2.0, 6.0, 1.0)],
)
def test_small_two_hub_books_match_every_plan_tried(cargo, route, depth_a, depth_b) -> None:
    book = _two_hubs(cargo, route, depth_a, depth_b)
    best = optimise(book).best

    assert best.value == pytest.approx(_enumerated(book), abs=0.01)


# --------------------------------------------------------- 4e: a second, independent formulation

#: Deterministic seeds of the random family (recorded: a failure names its seed).
ORACLE_SEEDS = tuple(range(128))


def _random_shape(seed: int) -> Shape:
    """A random book of the family the oracle models, a long cash-out price held in any of
    them (tanks, storage, floors included: 2026-12-14, the oracle tells forced gas from
    chosen as the engine documents it)."""

    rng = random.Random(seed)
    size = rng.choice(SIZES)
    count = rng.choice(COUNTS)
    k = size / 65_000.0
    terminal = rng.random() < 0.6
    storage = rng.choice([0.0, 100_000.0 * k])
    offered = rng.choice([0.0, 40_000.0 * k])
    take_or_pay = rng.choice([0.0, 5_000.0 * k])
    return Shape(
        cargo_mwh=size,
        cargoes=count,
        terminal=terminal,
        send_out_mwh=max(size / rng.choice([3, 6, 10]), 1.0),
        days=rng.choice([7, 14, 21]),
        depth_mwh=rng.choice([None, 20_000.0 * k, 80_000.0 * k]),
        mandate_mwh=rng.choice([None, 100_000.0 * k, 1_000_000.0 * k]),
        held_route_mwh=rng.choice([0.0, 10_000.0 * k]),
        bookable_route_mwh=rng.choice([0.0, 15_000.0 * k]),
        storage_mwh=storage,
        offered_storage_mwh=offered,
        take_or_pay_mwh=take_or_pay,
        firm_delivery_mwh=rng.choice([0.0, 8_000.0 * k]),
        firm_penalty=rng.choice([5.0, None]),
        forward_sale_mwh=rng.choice([0.0, 6_000.0 * k]),
        cash_out=rng.random() < 0.7,
        fee=rng.choice([0.0, 0.02]),
        seed=seed,
    )


@pytest.mark.parametrize("seed", ORACLE_SEEDS)
def test_a_second_formulation_agrees_on_every_level(seed) -> None:
    book = generated(_random_shape(seed))
    result = optimise(book)

    assert audit(book, result) == []
    for plan in result.plans:
        answer = oracle(book, market="market" in plan.needs, capacity="capacity" in plan.needs)
        assert plan.unpenalised_short_mwh == pytest.approx(answer.unpenalised_short_mwh, abs=1e-4)
        # Never above the most a plan can be worth; below it by no more than the biases
        # that order plans of one value could cost the oracle's own plan.
        assert plan.value <= answer.value + VALUE_ROUNDING, plan.key
        assert plan.value >= answer.value - answer.bias - VALUE_ROUNDING, plan.key


# ---------------------------------------------------------------------- 5: size behaviour


@pytest.mark.parametrize("size", SIZES)
def test_a_surplus_past_what_the_book_can_absorb_is_left_long_at_its_cash_out_price(size) -> None:
    # Fixed absorbers (65 GWh's worth): a larger cargo has a surplus. Delivered at the hub,
    # each gas day's gas has a cash-out price: what cannot be placed is left long and valued.
    shape = replace(_shape(65_000.0, 1, "hub_cash_out"), cargo_mwh=size, send_out_mwh=size / 6)
    book = generated(shape)
    result, seconds = _optimised(book)
    best = result.best

    assert audit(book, result) == [] and seconds < SOLVE_SECONDS
    placed = (
        sum(mwh for d in best.days for _hub, mwh in d.sells)
        + sum(mwh for d in best.days for _o, mwh in d.deliveries)
        - sum(mwh for d in best.days for _hub, mwh in d.buys)
    )
    assert best.unplaced_mwh == 0.0
    assert placed + best.imbalance_long_mwh == pytest.approx(size, abs=1e-4)
    if size > 300_000.0:
        assert best.imbalance_long_mwh > 0
        assert all(item.side == "long" and item.amount > 0 for item in best.imbalances)
    assert best.money.cash_out_received == pytest.approx(
        sum(item.amount for item in best.imbalances), abs=0.01 * (len(best.imbalances) + 1)
    )


@pytest.mark.parametrize("count", COUNTS)
@pytest.mark.parametrize("size", SIZES)
def test_a_surplus_from_a_tank_is_stated_never_dropped(size, count) -> None:
    # Fixed absorbers again, cargoes landing in tanks: every MWh of every cargo is sold,
    # delivered, stored or left unplaced in the plan's own figures, and the run never fails.
    shape = replace(_shape(65_000.0, count, "absorbers"), cargo_mwh=size, send_out_mwh=size / 6)
    book = generated(shape)
    result, seconds = _optimised(book)

    assert audit(book, result) == [] and seconds < SOLVE_SECONDS
    for plan in result.plans:
        landed = sum(mwh for d in plan.days for i, mwh in d.takes if i.startswith("cargo-"))
        assert landed == pytest.approx(size * count, rel=1e-9)
        if size >= 1_000_000.0 and plan.key == "held":
            assert plan.unplaced_mwh > 0 and plan.unplaced


def test_solve_time_and_model_size_stay_inside_their_bound_at_every_size() -> None:
    rows = []
    for size, count in itertools.product(SIZES, COUNTS):
        book = generated(_shape(size, count, "everything"))
        _result, seconds = _optimised(book)
        rows.append((size, count, _arcs(book), seconds))
    # The model's size depends on the book's lines and gas days, not on how much gas they
    # carry: a 2 TWh cargo is the same network as a 10 GWh one.
    by_count = {}
    for _size, count, arcs, _seconds in rows:
        by_count.setdefault(count, set()).add(arcs)
    assert all(len(sizes) == 1 for sizes in by_count.values()), by_count
    assert max(seconds for *_rest, seconds in rows) < SOLVE_SECONDS


def test_the_audit_finds_a_plan_that_does_not_balance_or_add_up() -> None:
    # The checks are not empty: one MWh more sold on one gas day breaks the balance at the
    # hub, the money and the step; one MWh more in a tank breaks its stock.
    book = generated(_shape(65_000.0, 1, "absorbers"))
    result = optimise(book)
    plan = result.best
    day = next(d for d in plan.days if d.sells)
    node, mwh = day.sells[0]
    sold_more = replace(day, sells=((node, mwh + 1.0), *day.sells[1:]))
    broken = replace(plan, days=tuple(sold_more if d is day else d for d in plan.days))
    found = audit(book, replace(result, plans=(broken,)))

    assert any("gas in less gas out" in text for text in found)
    assert any("money sold_at_hubs" in text for text in found)
    assert any("steps sell" in text for text in found)
    day = next(d for d in plan.days if d.stock)
    store_id, kept = day.stock[0]
    fuller = replace(day, stock=((store_id, kept + 1.0), *day.stock[1:]))
    broken = replace(plan, days=tuple(fuller if d is day else d for d in plan.days))
    assert any("but flows give" in text for text in audit(book, replace(result, plans=(broken,))))


# ------------------------------------------- 6: forced gas, unplaced gas, nested levels (D1-D3)


def _defect_books() -> dict[str, Book]:
    """The minimal books of the three defects the size sweep found (docs/DECISIONS.md,
    2026-12-14), as pinned in ``tests/optimization/test_whole_book.py``."""

    from eurogas_quant.optimization.whole_book import CashOut, Outflow, TradeLimit

    two = (D1, D2)
    return {
        "tank": Book(
            "EUR",
            two,
            inflows=(Inflow("cargo", "lng", "Terminal", D1, 100.0, 100.0, priced=False),),
            links=tuple(Link("sendout", "Terminal", "TTF", d, 50.0) for d in two),
            stores=(
                Store("tank", "Terminal", 0.0, 100.0, 100.0, 100.0, stock_limits=((D2, 0.0),)),
            ),
            cash_out=tuple(CashOut("TTF", d, 10.0) for d in two),
        ),
        "paid_to_take": Book(
            "EUR",
            (D1,),
            inflows=(Inflow("cargo", "lng", "TTF", D1, 100.0, 100.0),),
            markets=(
                Market("TTF", D1, 1.0, 2.0, 0.0, 100.0),
                Market("THE", D1, -6.0, -5.0, 1000.0, 1000.0),
            ),
        ),
        "mandate": Book(
            "EUR",
            two,
            inflows=(Inflow("cargo", "lng", "TTF", D1, 200.0, 200.0),),
            stores=(Store("tank", "TTF", 0.0, 200.0, 200.0, 200.0),),
            markets=(
                Market("TTF", D1, 10.0, 11.0, 1000.0, 1000.0),
                Market("TTF", D2, 20.0, 21.0, 1000.0, 1000.0),
            ),
            limits=(TradeLimit("TTF", D1, D2, most_sold_mwh=100.0),),
        ),
        "nested": Book(
            "EUR",
            (D1,),
            outflows=(Outflow("firm", "obligation", "NBP", D1, 100.0, firm_mwh=100.0),),
            links=(Link("route", "TTF", "NBP", D1, 1000.0, cost_per_mwh=1.0),),
            markets=(
                Market("TTF", D1, 43.0, 44.0, 1000.0, 1000.0),
                Market("X", D1, 50.0, 51.0, 0.0, 1000.0),
            ),
            cash_out=(CashOut("NBP", D1, None, 40.0),),
        ),
    }


@pytest.mark.parametrize(
    ("name", "best"),
    [("tank", 1000.0), ("paid_to_take", 100.0), ("mandate", 2000.0), ("nested", -4000.0)],
)
def test_the_defect_books_pass_the_audit_and_agree_with_the_oracle(name, best) -> None:
    book = _defect_books()[name]
    result = optimise(book)

    assert result.best.value == best
    assert audit(book, result) == []
    if name == "nested":
        return  # the oracle does not model the short cash-out side
    for plan in result.plans:
        answer = oracle(book, market="market" in plan.needs, capacity="capacity" in plan.needs)
        assert plan.value == pytest.approx(answer.value, abs=VALUE_ROUNDING + answer.bias)


def test_the_audit_finds_gas_left_where_it_may_not_be_and_levels_out_of_order() -> None:
    from tests.support.whole_book_audit import left_gas, nesting

    books = _defect_books()
    # Gas bought at THE and left unplaced there, where no gas the book had to take can be.
    book = books["paid_to_take"]
    trade = next(p for p in optimise(book).plans if p.key == "trade")
    day = replace(trade.days[0], buys=(("THE", 100.0),), unplaced=(("THE", 100.0),))
    dumped = replace(trade, days=(day,), unplaced_mwh=100.0)
    found = left_gas(book, dumped)
    assert any("unplaced where no forced gas can be" in text for text in found)
    # Its own cargo left unplaced too: more is left than the book had to take.
    both = replace(day, sells=(), unplaced=(("THE", 100.0), ("TTF", 100.0)))
    found = left_gas(book, replace(trade, days=(both,), unplaced_mwh=200.0))
    assert any("more than the 100.0 MWh the book had to take" in text for text in found)
    # Gas sent out of the tank on D2 left unplaced at TTF, where it could be left long.
    book = books["tank"]
    (plan,) = optimise(book).plans
    d2 = replace(plan.days[1], imbalance=(), unplaced=(("TTF", 50.0),))
    found = left_gas(book, replace(plan, days=(plan.days[0], d2), unplaced_mwh=50.0))
    assert any("unplaced where it could be left long" in text for text in found)
    # Gas kept in storage where it could have been left long, left long a gas day later.
    store = Store("cavern", "TTF", 0.0, 100.0, 100.0, 100.0)
    parked = Book(
        "EUR",
        (D1, D2),
        inflows=(Inflow("cargo", "lng", "TTF", D1, 100.0, 100.0, priced=False),),
        stores=(store,),
        cash_out=(wb.CashOut("TTF", D1, 10.0), wb.CashOut("TTF", D2, 20.0)),
    )
    (plan,) = optimise(parked).plans
    kept = (
        replace(plan.days[0], imbalance=(), injections=(("cavern", 100.0),)),
        replace(plan.days[1], imbalance=(("TTF", 100.0),), withdrawals=(("cavern", 100.0),)),
    )
    found = left_gas(parked, replace(plan, days=kept))
    assert found == [f"{D2} TTF: 100.0 left long where no forced gas may be"]
    # A heavier level worth less than a lighter one it contains.
    result = optimise(books["mandate"])
    plans = {p.key: p for p in result.plans}
    poorer = replace(plans["trade"], value=plans["held"].value - 1.0)
    assert nesting(replace(result, plans=(plans["held"], poorer))) == [
        f"trade is worth {poorer.value}, less than held's {plans['held'].value}"
    ]
