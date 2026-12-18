"""Independent checks of a whole-book plan, and books of every size to check it on.

Written for the size-sweep correctness suite (owner, 2026-12-14: "You can test all kinds of
sizes to see if our whole book optimisation is correct"). Nothing here imports the engine's
private parts: a plan is checked against the book's inputs and the plan's own steps only.

- :func:`audit` lists what a plan breaks: gas in equals gas out at every node and gas day,
  stores evolve by their flows and losses inside their bounds, every limit holds, and the
  plan's money recomputed from its quantities and the book's prices is the money it states.
- :func:`oracle` is a second formulation of the same planning problem, written directly as a
  ``highspy`` linear programme over one variable per quantity (not the engine's arc network):
  the most value a level can reach. It covers the books :func:`generated` builds (no cost of
  money, no minimum gain, no clock bounds, no cash-out short side).
- :func:`generated` builds a synthetic book from a :class:`Shape`: LNG cargoes from 10 GWh to
  several TWh, landing in a tank and sent out over a window, or delivered at the hub; hubs
  with stated depth, a mandate, a held and a bookable route, storage, a take-or-pay contract,
  a firm delivery, a booked forward sale, cash-out. Every figure is invented.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date, timedelta

from eurogas_quant.optimization.whole_book import (
    Book,
    CashOut,
    Inflow,
    Link,
    Market,
    Outflow,
    Plan,
    Restriction,
    Result,
    Store,
    TakeFloor,
    TradeLimit,
)

#: The engine rounds each money part to the cent (``whole_book._money``): a plan's value can
#: differ from the sum of its parts recomputed unrounded by half a cent a part (14 parts) and
#: the value's own rounding.
VALUE_ROUNDING = 0.005 * 15
#: The engine rounds each quantity it reports to 1e-6 MWh (``whole_book._quantity``).
QUANTITY_ROUNDING = 1e-6
#: What the engine charges itself per MWh to order plans of the same value (never reported):
#: a new commitment (hub trade, booked capacity, a store's move, gas left unplaced) 1e-6, a
#: cash-out 0.5e-6. A plan may give up at most this much value per MWh it moves to them.
BIAS_PER_MWH = 1e-6
#: The settled cash-out price is never better than the hub's own quote after its fee by less
#: than this (``whole_book._CASH_OUT_STEP``, documented on ``CashOut``).
CASH_OUT_STEP = 0.01
#: While the least gas left unplaced is found, a MWh lost in a store weighs this much against
#: one left unplaced (``whole_book._LOST``): gas is not lost to keep it from being unplaced.
LOST_WEIGHT = 1.001


def quantity_tolerance(scale: float) -> float:
    """Solver tolerance for a balance whose flows are of size ``scale`` (MWh)."""

    return 1e-6 + 1e-9 * abs(scale)


# ------------------------------------------------------------------------------- the inputs


def _cap(book: Book, target: str, target_id: str, day: date) -> float:
    return min(
        (
            item.maximum_mwh
            for item in book.restrictions
            if item.target == target
            and item.target_id == target_id
            and item.first_day <= day <= item.last_day
        ),
        default=math.inf,
    )


def _store_limit(store: Store, day: date) -> float:
    for named, most in store.stock_limits:
        if named == day:
            return min(most, store.maximum_mwh)
    return store.maximum_mwh


def settled_cash_out(book: Book) -> dict[tuple[date, str], tuple[float | None, float | None]]:
    """Per gas day and node, the cash-out prices a plan's money counts, as ``CashOut``
    documents them: as given, but never better than the hub's quote after its fee to trade
    (long at most the bid less the fee less a cent, short at least the ask plus the fee plus
    a cent)."""

    quoted = {(m.day, m.node): m for m in book.markets}
    out: dict[tuple[date, str], tuple[float | None, float | None]] = {}
    for item in book.cash_out:
        long_price, short_price = item.long_price, item.short_price
        market = quoted.get((item.day, item.node))
        if market is not None:
            sell_value, buy_cost = market.bid - market.fee_per_mwh, market.ask + market.fee_per_mwh
            if long_price is not None and long_price >= sell_value:
                long_price = max(sell_value - CASH_OUT_STEP, 0.0)
            if short_price is not None and short_price <= buy_cost:
                short_price = buy_cost + CASH_OUT_STEP
        out[(item.day, item.node)] = (long_price, short_price)
    return out


# ------------------------------------------------------------------------------- the audit


def _levers(plan: Plan) -> tuple[bool, bool]:
    return "market" in plan.needs, "capacity" in plan.needs


def _scale(book: Book) -> float:
    """The size of the book's quantities, for a tolerance."""

    return max(
        [1.0]
        + [i.maximum_mwh for i in book.inflows]
        + [o.maximum_mwh for o in book.outflows]
        + [s.maximum_mwh for s in book.stores]
        + [link.capacity_mwh for link in book.links]
    )


def audit(book: Book, result: Result) -> list[str]:
    """What every plan of ``result`` breaks: conservation, limits, money, where gas is left
    long or unplaced, and the order of the levels. Empty: nothing."""

    found: list[str] = []
    for plan in result.plans:
        found += [f"{plan.key}: {text}" for text in conservation(book, plan)]
        found += [f"{plan.key}: {text}" for text in limits(book, plan)]
        found += [f"{plan.key}: {text}" for text in money(book, plan)]
        found += [f"{plan.key}: {text}" for text in left_gas(book, plan)]
    found += nesting(result)
    return found


#: Which lighter levels each level contains (``whole_book.LEVELS``).
CONTAINS = {
    "held": (),
    "trade": ("held",),
    "book": ("held",),
    "trade_and_book": ("held", "trade", "book"),
}


def nesting(result: Result) -> list[str]:
    """Every lighter level's plan is open to a heavier one: no plan ranks below a lighter
    level it contains (more firm gas short with no penalty, or as much and less value)."""

    out: list[str] = []
    plans = {plan.key: plan for plan in result.plans}
    for key, plan in plans.items():
        for lighter in CONTAINS.get(key, ()):
            other = plans.get(lighter)
            if other is None:
                continue
            if plan.unpenalised_short_mwh > other.unpenalised_short_mwh + 1e-6:
                out.append(f"{key} leaves more firm gas short with no penalty than {lighter}")
            elif (
                abs(plan.unpenalised_short_mwh - other.unpenalised_short_mwh) <= 1e-6
                and plan.value < other.value - 0.005 - 1e-9
            ):
                out.append(f"{key} is worth {plan.value}, less than {lighter}'s {other.value}")
    return out


def forced_intake(book: Book, *, capacity: bool) -> float:
    """The gas a plan at this level has to take whatever it decides: every inflow's least
    take (an unpriced one's whole), what each floor's takes must add up to (or their own
    least where that is more), and the stock the stores it uses open with."""

    floored = {
        (i.inflow_id, i.day)
        for f in book.floors
        for i in book.inflows
        if i.inflow_id == f.inflow_id and f.first_day <= i.day <= f.last_day
    }

    def least(item: Inflow) -> float:
        upper = min(item.maximum_mwh, _cap(book, "inflow", item.inflow_id, item.day))
        return min(item.minimum_mwh if item.priced else item.maximum_mwh, upper)

    total = sum(least(i) for i in book.inflows if (i.inflow_id, i.day) not in floored)
    for floor in book.floors:
        under = [
            i
            for i in book.inflows
            if i.inflow_id == floor.inflow_id and floor.first_day <= i.day <= floor.last_day
        ]
        if under:
            owed = max(floor.carried_mwh + floor.per_day_mwh * len(under), 0.0)
            most = sum(min(i.maximum_mwh, _cap(book, "inflow", i.inflow_id, i.day)) for i in under)
            total += max(min(owed, most), sum(least(i) for i in under))
    total += sum(s.opening_mwh for s in book.stores if s.level == "held" or capacity)
    return total


def _reached(book: Book, plan: Plan, *, keep_rule: bool) -> set[tuple[date, str]]:
    """The hub gas days gas forced on the book can stand at, over routes and through stores
    the plan's level uses. With ``keep_rule``, as gas that may still be left long: a store
    holds it only on gas days its node has no long price, and once it has stood where a long
    price is given it is not carried to another gas day."""

    _market, capacity = _levers(plan)
    priced = {key for key, (lp, _sp) in settled_cash_out(book).items() if lp is not None}
    days = list(book.days)
    stores = [s for s in book.stores if s.level == "held" or capacity]
    links = [
        lk
        for lk in book.links
        if (lk.level == "held" or capacity)
        and min(lk.capacity_mwh, _cap(book, "link", lk.link_id, lk.day)) > 0
    ]
    floored = {
        (i.inflow_id, i.day)
        for f in book.floors
        for i in book.inflows
        if i.inflow_id == f.inflow_id
        and f.first_day <= i.day <= f.last_day
        and max(f.carried_mwh + f.per_day_mwh, 0.0) > 0
    }
    # States: ("hub", day, node, cashable) and ("store", store_id, day index).
    todo: list[tuple] = []
    for item in book.inflows:
        forced = (item.minimum_mwh > 0 or not item.priced) or (item.inflow_id, item.day) in floored
        if forced and min(item.maximum_mwh, _cap(book, "inflow", item.inflow_id, item.day)) > 0:
            todo.append(("hub", item.day, item.node, (item.day, item.node) in priced))
    for store in stores:
        if store.opening_mwh > 0 and not (keep_rule and (days[0], store.node) in priced):
            todo.append(("store", store.store_id, 0))
    seen: set[tuple] = set()
    by_id = {s.store_id: s for s in stores}
    while todo:
        state = todo.pop()
        if state in seen:
            continue
        seen.add(state)
        if state[0] == "hub":
            _tag, day, node, cashable = state
            for lk in links:
                if lk.day == day and lk.source == node:
                    todo.append(("hub", day, lk.target, cashable or (day, lk.target) in priced))
            for store in stores:
                if store.node == node and store.injection_limit_mwh > 0:
                    if not keep_rule or (not cashable and (day, node) not in priced):
                        todo.append(("store", store.store_id, days.index(day)))
        else:
            _tag, store_id, t = state
            store = by_id[store_id]
            if store.withdrawal_limit_mwh > 0:
                day = days[t]
                todo.append(("hub", day, store.node, (day, store.node) in priced))
            if t + 1 < len(days) and not (keep_rule and (days[t + 1], store.node) in priced):
                todo.append(("store", store_id, t + 1))
    return {
        (state[1], state[2]) for state in seen if state[0] == "hub" and (not keep_rule or state[3])
    }


def left_gas(book: Book, plan: Plan) -> list[str]:
    """Where gas is left long or unplaced: never more than the book had to take; long only
    at a hub gas day gas forced on the book can stand at and still be left long; unplaced
    only where forced gas can stand at all, and, where a long price is given, only gas that
    could not be left long there."""

    out: list[str] = []
    _market, capacity = _levers(plan)
    tol = quantity_tolerance(_scale(book)) * (len(plan.days) + 1)
    long_mwh = sum(mwh for d in plan.days for _n, mwh in d.imbalance if mwh > 0)
    forced = forced_intake(book, capacity=capacity)
    if plan.unplaced_mwh + long_mwh > forced + tol:
        out.append(
            f"{plan.unplaced_mwh} unplaced and {long_mwh} long, more than the {forced} MWh "
            "the book had to take"
        )
    cashable = _reached(book, plan, keep_rule=True)
    anywhere = _reached(book, plan, keep_rule=False)
    priced = {key for key, (lp, _sp) in settled_cash_out(book).items() if lp is not None}
    for d in plan.days:
        for node, mwh in d.imbalance:
            if mwh > tol and (d.day, node) not in cashable:
                out.append(f"{d.day} {node}: {mwh} left long where no forced gas may be")
        for node, mwh in d.unplaced:
            if mwh <= tol:
                continue
            if (d.day, node) not in anywhere:
                out.append(f"{d.day} {node}: {mwh} unplaced where no forced gas can be")
            elif (d.day, node) in priced and (d.day, node) in cashable:
                out.append(f"{d.day} {node}: {mwh} unplaced where it could be left long")
    return out


def conservation(book: Book, plan: Plan) -> list[str]:
    """Gas in equals gas out at every node and gas day; stores evolve by their flows and
    losses and stay inside their bounds, opening and closing conditions."""

    out: list[str] = []
    tol = quantity_tolerance(_scale(book))
    _market, capacity = _levers(plan)
    inflow_at = {(i.inflow_id, i.day): i for i in book.inflows}
    outflow_at = {(o.outflow_id, o.day): o for o in book.outflows}
    link_at = {(lk.link_id, lk.day): lk for lk in book.links}
    stores = {s.store_id: s for s in book.stores}
    stock_before = {s.store_id: s.opening_mwh for s in book.stores if s.level == "held" or capacity}
    for day_plan in plan.days:
        day = day_plan.day
        balance: dict[str, float] = defaultdict(float)
        size: dict[str, float] = defaultdict(float)

        def add(node: str, mwh: float, sign: float, _b=balance, _s=size) -> None:
            _b[node] += sign * mwh
            _s[node] += abs(mwh)

        for inflow_id, mwh in day_plan.takes:
            add(inflow_at[(inflow_id, day)].node, mwh, +1)
        for outflow_id, mwh in day_plan.deliveries:
            add(outflow_at[(outflow_id, day)].node, mwh, -1)
        for node, mwh in day_plan.buys:
            add(node, mwh, +1)
        for node, mwh in day_plan.sells:
            add(node, mwh, -1)
        for link_id, mwh in day_plan.flows:
            link = link_at[(link_id, day)]
            add(link.source, mwh, -1)
            add(link.target, mwh, +1)
        for store_id, mwh in day_plan.injections:
            add(stores[store_id].node, mwh, -1)
        for store_id, mwh in day_plan.withdrawals:
            add(stores[store_id].node, mwh, +1)
        for node, mwh in day_plan.unplaced:
            add(node, mwh, -1)
        for node, mwh in day_plan.imbalance:
            # Long (positive) leaves the book to the system operator; short arrives from it.
            add(node, mwh, -1)
        for node, net in sorted(balance.items()):
            if abs(net) > tol + 1e-9 * size[node]:
                out.append(f"{day} {node}: gas in less gas out is {net:.6f} MWh")
        injected = dict(day_plan.injections)
        withdrawn = dict(day_plan.withdrawals)
        stock = dict(day_plan.stock)
        for store_id, before in list(stock_before.items()):
            store = stores[store_id]
            expected = (
                before
                + injected.get(store_id, 0.0) * store.injection_efficiency
                - withdrawn.get(store_id, 0.0) / store.withdrawal_efficiency
            )
            held = stock.get(store_id)
            if held is None:
                out.append(f"{day} {store_id}: no stock reported")
                continue
            if abs(held - expected) > tol:
                out.append(f"{day} {store_id}: stock {held} but flows give {expected}")
            if held < store.minimum_mwh - tol or held > _store_limit(store, day) + tol:
                out.append(f"{day} {store_id}: stock {held} outside its bounds")
            stock_before[store_id] = held
        for store_id in stock:
            if store_id not in stock_before:
                out.append(f"{day} {store_id}: a store the level does not use holds gas")
    for store_id, closing in stock_before.items():
        if closing < stores[store_id].closing_minimum_mwh - tol:
            out.append(f"{store_id}: closes at {closing}, below its closing minimum")
    return out


def limits(book: Book, plan: Plan) -> list[str]:
    """Every quantity inside its limit: takes, deliveries, depth, routes, stores, mandates,
    floors; no quantity negative; no hub bought and sold on one gas day; firm gas served
    before any discretionary use unless a shortfall is stated."""

    out: list[str] = []
    tol = quantity_tolerance(_scale(book))
    market, capacity = _levers(plan)
    by_day = {d.day: d for d in plan.days}
    markets = {(m.day, m.node): m for m in book.markets}
    links = {(lk.link_id, lk.day): lk for lk in book.links}
    stores = {s.store_id: s for s in book.stores}
    taken = {(i, d.day): mwh for d in plan.days for i, mwh in d.takes}
    served = {(o, d.day): mwh for d in plan.days for o, mwh in d.deliveries}
    for d in plan.days:
        for name, rows in (
            ("take", d.takes),
            ("delivery", d.deliveries),
            ("flow", d.flows),
            ("buy", d.buys),
            ("sell", d.sells),
            ("injection", d.injections),
            ("withdrawal", d.withdrawals),
            ("stock", d.stock),
            ("unplaced", d.unplaced),
        ):
            for key, mwh in rows:
                if mwh < -tol:
                    out.append(f"{d.day} {name} {key}: negative {mwh}")
    for item in book.inflows:
        cap = _cap(book, "inflow", item.inflow_id, item.day)
        upper = min(item.maximum_mwh, cap)
        lower = min(item.minimum_mwh if item.priced else item.maximum_mwh, upper)
        got = taken.get((item.inflow_id, item.day), 0.0)
        if not lower - tol <= got <= upper + tol:
            out.append(f"{item.day} take {item.inflow_id}: {got} outside [{lower}, {upper}]")
    for item in book.outflows:
        cap = _cap(book, "outflow", item.outflow_id, item.day)
        upper = min(item.maximum_mwh, cap)
        firm = min(item.firm_mwh, upper)
        got = served.get((item.outflow_id, item.day), 0.0)
        most = upper if item.priced else firm
        if got > most + tol:
            out.append(f"{item.day} delivery {item.outflow_id}: {got} above {most}")
        short = sum(
            s.mwh_per_day
            for s in plan.shortfalls
            if s.outflow_id == item.outflow_id and s.first_day <= item.day <= s.last_day
        )
        if got + short < firm - tol:
            out.append(
                f"{item.day} delivery {item.outflow_id}: {got} delivered and {short} stated "
                f"short of {firm} firm"
            )
        if short > max(firm - got, 0.0) + tol:
            out.append(
                f"{item.day} delivery {item.outflow_id}: {short} stated short with {got} of "
                f"{firm} firm delivered"
            )
        if short > tol and item.shortfall_cost_per_mwh is None:
            # Firm gas with no recorded penalty is served ahead of every other use: no gas
            # at its node that gas day is sold, delivered beyond a firm part or left long.
            # (Gas sent on or stored may serve firm gas elsewhere or later: the oracle checks
            # the least short over the whole book.)
            day_plan = by_day[item.day]
            node = item.node
            others = (
                [mwh for n, mwh in day_plan.sells if n == node]
                + [mwh for n, mwh in day_plan.unplaced if n == node]
                + [mwh for n, mwh in day_plan.imbalance if n == node and mwh > 0]
                + [
                    mwh
                    for o, mwh in day_plan.deliveries
                    if o != item.outflow_id
                    and any(
                        x.outflow_id == o
                        and x.day == item.day
                        and x.node == node
                        and x.firm_mwh < mwh - tol
                        for x in book.outflows
                    )
                ]
            )
            if sum(others) > tol:
                out.append(
                    f"{item.day} {item.outflow_id}: firm gas short with no penalty while "
                    f"{sum(others)} MWh at {node} goes elsewhere"
                )
    for d in plan.days:
        bought = dict(d.buys)
        sold = dict(d.sells)
        if not market and (bought or sold):
            out.append(f"{d.day}: hub trades in a plan that adds none")
        for node in set(bought) | set(sold):
            m = markets.get((d.day, node))
            if m is None:
                out.append(f"{d.day} {node}: traded where no market is held")
                continue
            if bought.get(node, 0.0) > m.max_buy_mwh + tol:
                out.append(f"{d.day} {node}: bought {bought[node]} above depth {m.max_buy_mwh}")
            if sold.get(node, 0.0) > m.max_sell_mwh + tol:
                out.append(f"{d.day} {node}: sold {sold[node]} above depth {m.max_sell_mwh}")
            if bought.get(node, 0.0) > tol and sold.get(node, 0.0) > tol:
                out.append(f"{d.day} {node}: bought and sold on the same gas day")
        for link_id, mwh in d.flows:
            link = links[(link_id, d.day)]
            most = min(link.capacity_mwh, _cap(book, "link", link_id, d.day))
            if mwh > most + tol:
                out.append(f"{d.day} {link_id}: {mwh} above capacity {most}")
            if link.level == "capacity" and not capacity:
                out.append(f"{d.day} {link_id}: capacity to book in a plan that books none")
        for store_id, mwh in d.injections:
            if mwh > stores[store_id].injection_limit_mwh + tol:
                out.append(f"{d.day} {store_id}: injects {mwh} above its limit")
        for store_id, mwh in d.withdrawals:
            if mwh > stores[store_id].withdrawal_limit_mwh + tol:
                out.append(f"{d.day} {store_id}: withdraws {mwh} above its limit")
    for limit in book.limits:
        net = sum(
            mwh * sign
            for d in plan.days
            if limit.first_day <= d.day <= limit.last_day
            for rows, sign in ((d.buys, 1.0), (d.sells, -1.0))
            for node, mwh in rows
            if node == limit.node
        )
        if limit.most_bought_mwh is not None and net > limit.most_bought_mwh + tol:
            out.append(f"{limit.node}: bought {net} net above the mandate")
        if limit.most_sold_mwh is not None and -net > limit.most_sold_mwh + tol:
            out.append(f"{limit.node}: sold {-net} net above the mandate")
    for floor in book.floors:
        under = [
            i
            for i in book.inflows
            if i.inflow_id == floor.inflow_id and floor.first_day <= i.day <= floor.last_day
        ]
        if not under:
            continue
        owed = floor.carried_mwh + floor.per_day_mwh * len(under)
        most = sum(min(i.maximum_mwh, _cap(book, "inflow", i.inflow_id, i.day)) for i in under)
        got = sum(taken.get((i.inflow_id, i.day), 0.0) for i in under)
        if got < min(max(owed, 0.0), most) - tol * len(under):
            out.append(f"floor {floor.inflow_id}: takes {got} below {min(owed, most)}")
    return out


def money(book: Book, plan: Plan) -> list[str]:
    """The plan's money recomputed from its own quantities and the book's prices: each part,
    the value, and each step's, shortfall's and imbalance's amount."""

    out: list[str] = []
    _market, capacity = _levers(plan)
    worth = {w.day: w.factor for w in book.worth}
    late = {day: 1.0 - factor for day, factor in worth.items()}
    inflow_at = {(i.inflow_id, i.day): i for i in book.inflows}
    outflow_at = {(o.outflow_id, o.day): o for o in book.outflows}
    markets = {(m.day, m.node): m for m in book.markets}
    links = {(lk.link_id, lk.day): lk for lk in book.links}
    stores = {s.store_id: s for s in book.stores}
    settled = settled_cash_out(book)
    parts = defaultdict(float)
    financing = 0.0
    for d in plan.days:
        lag = late.get(d.day, 0.0)
        for inflow_id, mwh in d.takes:
            item = inflow_at[(inflow_id, d.day)]
            if item.priced:
                parts["supply"] += mwh * item.cost_per_mwh
                financing -= mwh * item.cost_per_mwh * lag
        for outflow_id, mwh in d.deliveries:
            item = outflow_at[(outflow_id, d.day)]
            if item.priced:
                parts["delivered"] += mwh * item.value_per_mwh
                financing += mwh * item.value_per_mwh * lag
        for node, mwh in d.buys:
            m = markets[(d.day, node)]
            parts["bought_at_hubs"] += mwh * m.ask
            parts["trade_fees"] += mwh * m.fee_per_mwh
            financing -= mwh * (m.ask + m.fee_per_mwh) * lag
        for node, mwh in d.sells:
            m = markets[(d.day, node)]
            parts["sold_at_hubs"] += mwh * m.bid
            parts["trade_fees"] += mwh * m.fee_per_mwh
            financing += mwh * (m.bid - m.fee_per_mwh) * lag
        for link_id, mwh in d.flows:
            link = links[(link_id, d.day)]
            part = "new_capacity" if link.level == "capacity" else "transport"
            parts[part] += mwh * link.cost_per_mwh
            financing -= mwh * link.cost_per_mwh * lag
        injected, withdrawn = dict(d.injections), dict(d.withdrawals)
        for store_id, kept in d.stock:
            store = stores[store_id]
            moved = (
                injected.get(store_id, 0.0) * store.injection_cost_per_mwh
                + withdrawn.get(store_id, 0.0) * store.withdrawal_cost_per_mwh
                + kept * store.holding_cost_per_mwh
            )
            parts["new_capacity" if store.level == "capacity" else "storage"] += moved
            financing -= moved * lag
        for node, mwh in d.imbalance:
            long_price, short_price = settled.get((d.day, node), (None, None))
            if mwh > 0:
                parts["cash_out_received"] += mwh * (long_price or 0.0)
                financing += mwh * (long_price or 0.0) * lag
            else:
                parts["cash_out_paid"] += -mwh * (short_price or 0.0)
                financing -= -mwh * (short_price or 0.0) * lag
    if plan.days:
        last = plan.days[-1]
        after = last.day + timedelta(days=1)
        for store_id, kept in last.stock:
            store = stores[store_id]
            if store.closing_value_per_mwh is not None:
                parts["closing_stock"] += kept * store.closing_value_per_mwh
                financing += kept * store.closing_value_per_mwh * late.get(after, 0.0)
    for s in plan.shortfalls:
        if s.penalty_per_mwh is not None:
            span = (s.last_day - s.first_day).days + 1
            parts["penalties"] += s.mwh_per_day * s.penalty_per_mwh * span
            financing -= sum(
                s.mwh_per_day * s.penalty_per_mwh * late.get(s.first_day + timedelta(k), 0.0)
                for k in range(span)
            )
    parts["financing"] = financing
    # Quantities are reported to 1e-6 MWh: a part may move by that times its prices.
    volume = sum(
        abs(mwh)
        for d in plan.days
        for rows in (d.takes, d.deliveries, d.flows, d.buys, d.sells, d.injections)
        for _key, mwh in rows
    )
    prices = max(
        [1.0]
        + [abs(i.cost_per_mwh) for i in book.inflows]
        + [abs(o.value_per_mwh) + (o.shortfall_cost_per_mwh or 0.0) for o in book.outflows]
        + [abs(m.ask) + m.fee_per_mwh for m in book.markets]
        + [abs(c.short_price or 0.0) for c in book.cash_out]
    )
    entries = sum(
        len(rows)
        for d in plan.days
        for rows in (d.takes, d.deliveries, d.flows, d.buys, d.sells, d.stock, d.imbalance)
    )
    slack = 0.006 + QUANTITY_ROUNDING * prices * (entries + 1) + 1e-12 * volume * prices
    for name in (
        "delivered",
        "sold_at_hubs",
        "closing_stock",
        "supply",
        "transport",
        "new_capacity",
        "bought_at_hubs",
        "trade_fees",
        "storage",
        "penalties",
        "cash_out_received",
        "cash_out_paid",
        "financing",
    ):
        stated = getattr(plan.money, name)
        if abs(stated - parts[name]) > slack:
            out.append(f"money {name}: stated {stated}, recomputed {parts[name]:.6f}")
    if any(s.minimum_gain_per_mwh for s in book.stores) or any(
        i.minimum_gain_per_mwh for i in book.inflows
    ):
        gain = plan.money.minimum_gain
    else:
        gain = 0.0
        if plan.money.minimum_gain:
            out.append(f"money minimum_gain {plan.money.minimum_gain} with no minimum gain held")
    value = (
        parts["delivered"]
        + parts["sold_at_hubs"]
        + parts["closing_stock"]
        + parts["cash_out_received"]
        - parts["supply"]
        - parts["transport"]
        - parts["new_capacity"]
        - parts["bought_at_hubs"]
        - parts["trade_fees"]
        - parts["storage"]
        - parts["penalties"]
        - parts["cash_out_paid"]
        - parts["financing"]
        - gain
    )
    if abs(plan.value - value) > VALUE_ROUNDING + 14 * (slack - 0.006):
        out.append(f"value: stated {plan.value}, recomputed {value:.6f}")
    if abs(plan.value - plan.money.value) > 1e-9:
        out.append(f"value {plan.value} is not its money's {plan.money.value}")
    # Each step: its amount is its quantity times its price over its gas days.
    for a in plan.actions:
        span = (a.last_day - a.first_day).days + 1
        if a.kind == "book_storage":
            continue
        sign = 1.0 if a.kind == "sell" else -1.0
        expected = sign * a.mwh_per_day * a.price_per_mwh * span
        if abs(a.amount - expected) > 0.006 + QUANTITY_ROUNDING * abs(a.price_per_mwh) * span:
            out.append(f"step {a.kind} {a.where} {a.first_day}: {a.amount} not {expected:.4f}")
    for kind, rows in (("buy", "buys"), ("sell", "sells")):
        stepped = defaultdict(float)
        for a in plan.actions:
            if a.kind == kind:
                for k in range((a.last_day - a.first_day).days + 1):
                    stepped[(a.first_day + timedelta(k), a.where)] += a.mwh_per_day
        planned = {(d.day, node): mwh for d in plan.days for node, mwh in getattr(d, rows)}
        for key in set(stepped) | set(planned):
            if abs(stepped.get(key, 0.0) - planned.get(key, 0.0)) > 2 * QUANTITY_ROUNDING:
                out.append(f"steps {kind} at {key}: {stepped.get(key)} vs {planned.get(key)}")
    booked = defaultdict(float)
    for a in plan.actions:
        if a.kind == "book_capacity":
            for k in range((a.last_day - a.first_day).days + 1):
                booked[(a.first_day + timedelta(k), a.where)] += a.mwh_per_day
    flowed = {
        (d.day, lk): mwh
        for d in plan.days
        for lk, mwh in d.flows
        if links[(lk, d.day)].level == "capacity"
    }
    for key in set(booked) | set(flowed):
        if abs(booked.get(key, 0.0) - flowed.get(key, 0.0)) > 2 * QUANTITY_ROUNDING:
            out.append(f"steps book_capacity {key}: {booked.get(key)} vs {flowed.get(key)}")
    if not capacity and booked:
        out.append("capacity booked in a plan that books none")
    for i in plan.imbalances:
        span = (i.last_day - i.first_day).days + 1
        sign = 1.0 if i.side == "long" else -1.0
        expected = sign * i.mwh_per_day * i.price_per_mwh * span
        if abs(i.amount - expected) > 0.006 + QUANTITY_ROUNDING * abs(i.price_per_mwh) * span:
            out.append(f"imbalance {i.node} {i.first_day}: {i.amount} not {expected:.4f}")
    for s in plan.shortfalls:
        if s.penalty_per_mwh is None:
            if s.amount is not None:
                out.append(f"shortfall {s.outflow_id}: an amount with no penalty")
            continue
        span = (s.last_day - s.first_day).days + 1
        expected = -s.mwh_per_day * s.penalty_per_mwh * span
        if abs((s.amount or 0.0) - expected) > 0.006 + QUANTITY_ROUNDING * s.penalty_per_mwh * span:
            out.append(f"shortfall {s.outflow_id} {s.first_day}: {s.amount} not {expected:.4f}")
    long_mwh = sum(mwh for d in plan.days for _n, mwh in d.imbalance if mwh > 0)
    short_mwh = sum(-mwh for d in plan.days for _n, mwh in d.imbalance if mwh < 0)
    unplaced = sum(mwh for d in plan.days for _n, mwh in d.unplaced)
    for name, stated, summed in (
        ("imbalance_long_mwh", plan.imbalance_long_mwh, long_mwh),
        ("imbalance_short_mwh", plan.imbalance_short_mwh, short_mwh),
        ("unplaced_mwh", plan.unplaced_mwh, unplaced),
    ):
        if abs(stated - summed) > QUANTITY_ROUNDING * (len(plan.days) + 1):
            out.append(f"{name}: stated {stated}, the gas days add up to {summed}")
    return out


# ------------------------------------------------------------------------------- the oracle


@dataclass(frozen=True)
class OracleAnswer:
    value: float
    unpenalised_short_mwh: float
    #: What the engine's ordering biases would charge the oracle's own plan (an upper bound
    #: on the value the engine may give up to them, ``BIAS_PER_MWH``).
    bias: float
    #: The oracle's own plan: each quantity by name (``take:<id>:<day>``, ``sell:<hub>:<day>``).
    quantities: dict[str, float]


def oracle(book: Book, *, market: bool, capacity: bool) -> OracleAnswer:
    """The most value a plan at this level can reach, solved as one ``highspy`` LP with a
    variable per quantity and kind of gas: not the engine's arcs, bounds or biases.

    The rules, as the engine documents them (``whole_book`` module, ``Unplaced``,
    ``CashOut``): firm gas with no recorded penalty is served first; then gas left unplaced
    is the least the level cannot place (gas lost in a store does not count as placed); then
    the most value. Only gas the book had to take may be left long, at the settled price, on
    a gas day it stands at a hub with a long price or is moved on from one that gas day; gas
    kept in a store on a gas day its node has a long price is the book's to keep. Each
    quantity is split by kind: ``c`` chosen, ``f`` forced and not yet at a priced hub that
    gas day, ``g`` forced at (or moved on from) one. Raises ``NotImplementedError`` for what
    it does not model.
    """

    import highspy

    from eurogas_quant.core.numeric_threads import highs_threads

    if book.worth or book.bounds:
        raise NotImplementedError("the oracle does not model the cost of money or clock bounds")
    if any(i.minimum_gain_per_mwh or i.scheduled_mwh is not None for i in book.inflows) or any(
        s.minimum_gain_per_mwh for s in book.stores
    ):
        raise NotImplementedError("the oracle does not model schedules or minimum gains")
    if any(c.short_price is not None for c in book.cash_out):
        raise NotImplementedError("the oracle does not model the short cash-out side")
    if any(f.outage_relieves for f in book.floors):
        raise NotImplementedError("the oracle does not model force majeure under a floor")

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", highs_threads())
    h.setOptionValue("time_limit", 30.0)
    inf = highspy.kHighsInf
    cost: list[float] = []
    biased: list[float] = []
    names: list[str] = []
    rows: dict[tuple[date, str, str], list[tuple[int, float]]] = defaultdict(list)
    extra: list[tuple[float, float, list[tuple[int, float]]]] = []
    settled = settled_cash_out(book)
    priced = {key for key, (long_price, _short) in settled.items() if long_price is not None}

    def var(name: str, low: float, high: float, value: float, bias: float = 0.0) -> int:
        h.addVar(low, high)
        cost.append(value)
        biased.append(bias)
        names.append(name)
        return len(cost) - 1

    def at(day: date, node: str) -> tuple[str, ...]:
        """The kinds of gas that can stand at ``node`` on ``day``."""

        return ("c", "g") if (day, node) in priced else ("c", "f", "g")

    def arriving(kind: str, day: date, node: str) -> str:
        return "g" if kind != "c" and (day, node) in priced else kind

    def split(
        name: str, kinds: tuple[str, ...], low: float, high: float, value: float, bias: float = 0.0
    ) -> dict[str, int]:
        """One quantity as a variable per kind of gas, together inside ``[low, high]``."""

        out = {k: var(f"{name}:{k}", 0.0, high, value, bias) for k in kinds}
        extra.append((low, high, [(i, 1.0) for i in out.values()]))
        return out

    constant = 0.0
    forced = 0.0
    unpenalised: list[tuple[list[int], float]] = []
    takes: dict[tuple[str, date], dict[str, int]] = {}
    under_floor = {
        (i.inflow_id, i.day)
        for f in book.floors
        for i in book.inflows
        if i.inflow_id == f.inflow_id and f.first_day <= i.day <= f.last_day
    }
    for item in book.inflows:
        cap = _cap(book, "inflow", item.inflow_id, item.day)
        upper = min(item.maximum_mwh, cap)
        lower = min(item.minimum_mwh if item.priced else item.maximum_mwh, upper)
        x = split(
            f"take:{item.inflow_id}:{item.day}",
            ("c", "f"),
            lower,
            upper,
            -item.cost_per_mwh if item.priced else 0.0,
        )
        takes[(item.inflow_id, item.day)] = x
        rows[(item.day, item.node, "c")].append((x["c"], 1.0))
        rows[(item.day, item.node, arriving("f", item.day, item.node))].append((x["f"], 1.0))
        if (item.inflow_id, item.day) not in under_floor:
            # The forced gas of a take is its least take.
            forced += lower
            h.changeColBounds(x["f"], 0.0, lower)
    for floor in book.floors:
        under = [
            i
            for i in book.inflows
            if i.inflow_id == floor.inflow_id and floor.first_day <= i.day <= floor.last_day
        ]
        if not under:
            continue
        owed = max(floor.carried_mwh + floor.per_day_mwh * len(under), 0.0)
        most = sum(min(i.maximum_mwh, _cap(book, "inflow", i.inflow_id, i.day)) for i in under)
        both = [(x, 1.0) for i in under for x in takes[(i.inflow_id, i.day)].values()]
        extra.append((min(owed, most), inf, both))
        # Forced gas under a floor: what the takes must add up to, or what each gas day's own
        # least take asks where that is more.
        least = sum(
            min(
                i.minimum_mwh if i.priced else i.maximum_mwh,
                i.maximum_mwh,
                _cap(book, "inflow", i.inflow_id, i.day),
            )
            for i in under
        )
        floor_forced = max(min(owed, most), least)
        forced += floor_forced
        extra.append((-inf, floor_forced, [(takes[(i.inflow_id, i.day)]["f"], 1.0) for i in under]))
    for store in book.stores:
        if store.level == "held" or capacity:
            forced += store.opening_mwh
    for item in book.outflows:
        cap = _cap(book, "outflow", item.outflow_id, item.day)
        upper = min(item.maximum_mwh, cap)
        firm = min(item.firm_mwh, upper)
        value = item.value_per_mwh if item.priced else 0.0
        kinds = at(item.day, item.node)
        if firm > 0:
            penalty = item.shortfall_cost_per_mwh or 0.0
            x = split(f"firm:{item.outflow_id}:{item.day}", kinds, 0.0, firm, value + penalty)
            constant -= penalty * firm
            for k, i in x.items():
                rows[(item.day, item.node, k)].append((i, -1.0))
            if item.shortfall_cost_per_mwh is None:
                unpenalised.append((list(x.values()), firm))
        if item.priced and upper - firm > 0:
            x = split(f"flex:{item.outflow_id}:{item.day}", kinds, 0.0, upper - firm, value)
            for k, i in x.items():
                rows[(item.day, item.node, k)].append((i, -1.0))
    trades: dict[int, list[tuple[int, float]]] = defaultdict(list)
    if market:
        for m in book.markets:
            within = [
                k
                for k, limit in enumerate(book.limits)
                if limit.node == m.node and limit.first_day <= m.day <= limit.last_day
            ]
            if m.max_buy_mwh > 0:
                # Gas bought is chosen gas.
                x = var(
                    f"buy:{m.node}:{m.day}",
                    0.0,
                    m.max_buy_mwh,
                    -(m.ask + m.fee_per_mwh),
                    BIAS_PER_MWH,
                )
                rows[(m.day, m.node, "c")].append((x, 1.0))
                for k in within:
                    trades[k].append((x, 1.0))
            if m.max_sell_mwh > 0:
                x = split(
                    f"sell:{m.node}:{m.day}",
                    at(m.day, m.node),
                    0.0,
                    m.max_sell_mwh,
                    m.bid - m.fee_per_mwh,
                    BIAS_PER_MWH,
                )
                for k, i in x.items():
                    rows[(m.day, m.node, k)].append((i, -1.0))
                    for limit in within:
                        trades[limit].append((i, -1.0))
    for link in book.links:
        if link.level == "capacity" and not capacity:
            continue
        upper = min(link.capacity_mwh, _cap(book, "link", link.link_id, link.day))
        if upper <= 0:
            continue
        x = split(
            f"flow:{link.link_id}:{link.day}",
            at(link.day, link.source),
            0.0,
            upper,
            -link.cost_per_mwh,
            BIAS_PER_MWH if link.level == "capacity" else 0.0,
        )
        for k, i in x.items():
            rows[(link.day, link.source, k)].append((i, -1.0))
            rows[(link.day, link.target, arriving(k, link.day, link.target))].append((i, 1.0))
    # Per store variable, the share of it lost on the way (counted as unplaced while the
    # least unplaced is found).
    lost: list[tuple[int, float]] = []
    for store in book.stores:
        if store.level == "capacity" and not capacity:
            continue
        before: dict[str, int] | None = None
        for t, day in enumerate(book.days):
            # Gas kept where its node has a long price that gas day is the book's to keep:
            # the store holds forced gas only where its node has none.
            here = ("c",) if (day, store.node) in priced else ("c", "f")
            inj = split(
                f"inject:{store.store_id}:{day}",
                at(day, store.node),
                0.0,
                store.injection_limit_mwh,
                -store.injection_cost_per_mwh,
                BIAS_PER_MWH,
            )
            wd = split(
                f"withdraw:{store.store_id}:{day}",
                here,
                0.0,
                store.withdrawal_limit_mwh,
                -store.withdrawal_cost_per_mwh,
                BIAS_PER_MWH,
            )
            last = t == len(book.days) - 1
            closing = store.closing_value_per_mwh or 0.0
            low = max(store.minimum_mwh, store.closing_minimum_mwh if last else 0.0)
            stock = split(
                f"stock:{store.store_id}:{day}",
                here,
                low,
                _store_limit(store, day),
                -store.holding_cost_per_mwh + (closing if last else 0.0),
            )
            for k, i in inj.items():
                rows[(day, store.node, k)].append((i, -1.0))
                lost.append((i, 1.0 - store.injection_efficiency))
            for k, i in wd.items():
                rows[(day, store.node, arriving(k, day, store.node))].append((i, 1.0))
                lost.append((i, 1.0 / store.withdrawal_efficiency - 1.0))
            for k in here:
                # Forced gas stays forced in the store; everything else kept is chosen.
                entering = [i for kind, i in inj.items() if (kind == "f") == (k == "f")]
                carried = [k] if k == "f" or "f" in here else ["c", "f"]
                terms = [(stock[k], 1.0), (wd[k], 1.0 / store.withdrawal_efficiency)]
                terms += [(i, -store.injection_efficiency) for i in entering]
                if before is None:
                    opening = store.opening_mwh if "f" in carried else 0.0
                    extra.append((opening, opening, terms))
                else:
                    terms += [(before[c], -1.0) for c in carried if c in before]
                    extra.append((0.0, 0.0, terms))
            before = stock
    if forced > 0:
        for (day, node), (long_price, _short) in settled.items():
            if long_price is not None:
                # Only forced gas standing at a hub with a long price may be left long.
                x = var(f"long:{node}:{day}", 0.0, inf, long_price, BIAS_PER_MWH / 2)
                rows[(day, node, "g")].append((x, -1.0))
    unplaced: list[int] = []
    if forced > 0:
        for day, node in sorted({(day, node) for day, node, _k in rows}):
            for k in at(day, node):
                x = var(f"unplaced:{node}:{day}:{k}", 0.0, inf, 0.0, BIAS_PER_MWH)
                rows[(day, node, k)].append((x, -1.0))
                unplaced.append(x)
    for _key, terms in sorted(rows.items()):
        h.addRow(0.0, 0.0, len(terms), [i for i, _ in terms], [v for _, v in terms])
    for low, high, terms in extra:
        h.addRow(low, high, len(terms), [i for i, _ in terms], [v for _, v in terms])
    for k, terms in trades.items():
        limit = book.limits[k]
        low = -inf if limit.most_sold_mwh is None else -limit.most_sold_mwh
        high = inf if limit.most_bought_mwh is None else limit.most_bought_mwh
        h.addRow(low, high, len(terms), [i for i, _ in terms], [v for _, v in terms])
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)
    everything = list(range(len(cost)))
    short = 0.0
    if unpenalised:
        h.changeColsCost(len(cost), everything, [0.0] * len(cost))
        idx = [x for xs, _firm in unpenalised for x in xs]
        h.changeColsCost(len(idx), idx, [1.0] * len(idx))
        _run(h, highspy)
        served = h.getInfo().objective_function_value
        short = sum(firm for _xs, firm in unpenalised) - served
        h.addRow(served - 1e-7, inf, len(idx), idx, [1.0] * len(idx))
    if unplaced:
        # Placing gas first: the least left unplaced, a MWh lost in a store weighed a little
        # more than one left unplaced (``LOST_WEIGHT``).
        h.changeColsCost(len(cost), everything, [0.0] * len(cost))
        weights: dict[int, float] = defaultdict(float)
        for x in unplaced:
            weights[x] -= 1.0
        for x, share in lost:
            weights[x] -= LOST_WEIGHT * share
        idx = sorted(weights)
        h.changeColsCost(len(idx), idx, [weights[x] for x in idx])
        _run(h, highspy)
        solution = h.getSolution().col_value
        least = sum(solution[x] for x in unplaced)
        h.addRow(-inf, least + 1e-7 + 1e-9 * least, len(unplaced), unplaced, [1.0] * len(unplaced))
    h.changeColsCost(len(cost), everything, cost)
    _run(h, highspy)
    solution = h.getSolution().col_value
    quantities: dict[str, float] = defaultdict(float)
    for i, name in enumerate(names):
        base = name.rsplit(":", 1)[0] if name.endswith((":c", ":f", ":g")) else name
        quantities[base] += float(solution[i])
    return OracleAnswer(
        value=h.getInfo().objective_function_value + constant,
        unpenalised_short_mwh=max(short, 0.0),
        bias=sum(b * abs(solution[i]) for i, b in enumerate(biased)),
        quantities=dict(quantities),
    )


def _run(h, highspy) -> None:
    h.run()
    status = h.getModelStatus()
    if status != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(f"oracle not solved: {status.name}")


# ------------------------------------------------------------------------------- the books

START = date(2027, 1, 4)
#: The product's LNG factor (``domain/market/units.DESK_ASSUMED_LNG_MWH_PER_M3``), MWh a m3.
LNG_MWH_PER_M3 = 6.5


@dataclass(frozen=True)
class Shape:
    """A synthetic book's size and what it holds. Quantities in MWh (a gas day's where daily).

    ``depth_mwh`` ``None``: the hubs trade without a stated depth (a side as deep as the
    whole book). ``mandate_mwh`` ``None``: no mandate.
    """

    cargo_mwh: float = 65_000.0
    cargoes: int = 1
    #: True: a cargo lands in a tank of its own and is sent out over a window, as the run
    #: plans a cargo at a terminal; False: it is delivered at the hub as scheduled.
    terminal: bool = True
    send_out_mwh: float = 100_000.0
    window_spare_days: int = 1
    days: int = 14
    depth_mwh: float | None = None
    mandate_mwh: float | None = None
    held_route_mwh: float = 0.0
    bookable_route_mwh: float = 0.0
    storage_mwh: float = 0.0
    offered_storage_mwh: float = 0.0
    take_or_pay_mwh: float = 0.0
    firm_delivery_mwh: float = 0.0
    firm_penalty: float | None = 5.0
    forward_sale_mwh: float = 0.0
    cash_out: bool = False
    fee: float = 0.0
    #: The cargo's price against the TTF mid of its berth gas day (EUR/MWh).
    cargo_discount: float = 1.0
    seed: int | None = None


def _prices(shape: Shape) -> dict[tuple[date, str], tuple[float, float]]:
    rng = random.Random(shape.seed) if shape.seed is not None else None
    out = {}
    for k in range(shape.days + 1):
        day = START + timedelta(days=k)
        ttf = 30.0 + 0.4 * (k % 5) - 0.25 * (k % 3)
        nbp = ttf + 1.5 - 0.5 * (k % 4)
        if rng is not None:
            ttf += round(rng.uniform(-2.0, 2.0), 2)
            nbp = ttf + round(rng.uniform(-1.0, 2.5), 2)
        for hub, mid in (("TTF", ttf), ("NBP", nbp)):
            out[(day, hub)] = (round(mid - 0.1, 4), round(mid + 0.1, 4))
    return out


def generated(shape: Shape) -> Book:
    """A book of ``shape``: two hubs (TTF and NBP), a route between them, the cargoes."""

    days = tuple(START + timedelta(days=k) for k in range(shape.days))
    after = days[-1] + timedelta(days=1)
    prices = _prices(shape)
    inflows: list[Inflow] = []
    outflows: list[Outflow] = []
    links: list[Link] = []
    stores: list[Store] = []
    cargo_total = shape.cargo_mwh * shape.cargoes
    spacing = max(1, shape.days // max(shape.cargoes, 1))
    for j in range(shape.cargoes):
        berth = days[(j * spacing) % len(days)]
        hub = "TTF" if j % 2 == 0 else "NBP"
        bid, ask = prices[(berth, "TTF")]
        cost = round((bid + ask) / 2 - shape.cargo_discount, 4)
        cargo_id = f"cargo-{j + 1}"
        label = f"Cargo {j + 1} (invented)"
        sending = math.ceil(shape.cargo_mwh / shape.send_out_mwh - 1e-9)
        window = [berth + timedelta(days=k) for k in range(sending + shape.window_spare_days)]
        if shape.terminal:
            node = f"Terminal {hub} {j + 1}"
            inflows.append(
                Inflow(
                    cargo_id,
                    "lng",
                    node,
                    berth,
                    maximum_mwh=shape.cargo_mwh,
                    minimum_mwh=shape.cargo_mwh,
                    cost_per_mwh=cost,
                    label=label,
                )
            )
            for day in window:
                if day <= days[-1]:
                    links.append(
                        Link(
                            f"sendout:{cargo_id}",
                            node,
                            hub,
                            day,
                            capacity_mwh=shape.send_out_mwh,
                            label=f"{label} send-out",
                        )
                    )
            still = shape.send_out_mwh * sum(1 for day in window if day > days[-1])
            limits = tuple(
                (day, 0.0 if day > window[-1] else min(shape.cargo_mwh, still))
                for day in days
                if day > window[-1] or day == days[-1]
            )
            closing = prices.get((after, hub), prices[(days[-1], hub)])[0] - shape.fee
            stores.append(
                Store(
                    f"tank:{cargo_id}",
                    node,
                    opening_mwh=0.0,
                    maximum_mwh=shape.cargo_mwh,
                    injection_limit_mwh=shape.cargo_mwh,
                    withdrawal_limit_mwh=shape.cargo_mwh,
                    closing_value_per_mwh=round(closing, 4),
                    label=f"{label} tank",
                    stock_limits=limits,
                )
            )
        else:
            left = shape.cargo_mwh
            for day in window:
                if left <= 0 or day > days[-1]:
                    break
                mwh = min(shape.send_out_mwh, left)
                left -= mwh
                inflows.append(
                    Inflow(
                        cargo_id,
                        "lng",
                        hub,
                        day,
                        maximum_mwh=mwh,
                        minimum_mwh=mwh,
                        cost_per_mwh=cost,
                        label=label,
                    )
                )
    volume = cargo_total + shape.take_or_pay_mwh * shape.days + shape.storage_mwh
    depth = shape.depth_mwh if shape.depth_mwh is not None else 2.0 * max(volume, 1.0)
    markets = tuple(
        Market(
            hub,
            day,
            bid=prices[(day, hub)][0],
            ask=prices[(day, hub)][1],
            max_buy_mwh=depth,
            max_sell_mwh=depth,
            label=f"{hub} day-ahead (simulated)",
            fee_per_mwh=shape.fee,
        )
        for day in days
        for hub in ("TTF", "NBP")
    )
    if shape.held_route_mwh:
        links += [
            Link("route", "TTF", "NBP", day, shape.held_route_mwh, 0.8, label="TTF to NBP held")
            for day in days
        ]
    if shape.bookable_route_mwh:
        links += [
            Link(
                "route-to-book",
                "TTF",
                "NBP",
                day,
                shape.bookable_route_mwh,
                1.6,
                level="capacity",
                label="TTF to NBP on offer",
            )
            for day in days
        ]
    if shape.storage_mwh:
        stores.append(
            Store(
                "storage",
                "TTF",
                opening_mwh=shape.storage_mwh / 2,
                maximum_mwh=shape.storage_mwh,
                injection_limit_mwh=shape.storage_mwh / 10,
                withdrawal_limit_mwh=shape.storage_mwh / 8,
                injection_cost_per_mwh=0.1,
                withdrawal_cost_per_mwh=0.1,
                closing_value_per_mwh=round(prices[(after, "TTF")][0] - 0.3, 4),
                label="TTF storage held",
                injection_efficiency=0.995,
            )
        )
    if shape.offered_storage_mwh:
        stores.append(
            Store(
                "storage-on-offer",
                "TTF",
                opening_mwh=0.0,
                maximum_mwh=shape.offered_storage_mwh,
                injection_limit_mwh=shape.offered_storage_mwh / 4,
                withdrawal_limit_mwh=shape.offered_storage_mwh / 4,
                closing_value_per_mwh=0.0,
                holding_cost_per_mwh=0.02,
                level="capacity",
                stock_limits=((days[-1], 0.0),),
                label="TTF storage on offer",
            )
        )
    floors: tuple[TakeFloor, ...] = ()
    if shape.take_or_pay_mwh:
        for day in days:
            bid, ask = prices[(day, "NBP")]
            inflows.append(
                Inflow(
                    "take-or-pay",
                    "contract",
                    "NBP",
                    day,
                    maximum_mwh=shape.take_or_pay_mwh,
                    minimum_mwh=0.2 * shape.take_or_pay_mwh,
                    cost_per_mwh=round((bid + ask) / 2 - 0.3, 4),
                    label="Swing contract (invented)",
                )
            )
        floors = (
            TakeFloor("take-or-pay", days[0], days[-1], per_day_mwh=0.8 * shape.take_or_pay_mwh),
        )
    if shape.firm_delivery_mwh:
        outflows += [
            Outflow(
                "firm-delivery",
                "obligation",
                "NBP",
                day,
                maximum_mwh=shape.firm_delivery_mwh,
                firm_mwh=shape.firm_delivery_mwh,
                value_per_mwh=33.0,
                shortfall_cost_per_mwh=shape.firm_penalty,
                label="Firm delivery (invented)",
            )
            for day in days
        ]
    if shape.forward_sale_mwh:
        outflows += [
            Outflow(
                "forward-sale",
                "sale",
                "TTF",
                day,
                maximum_mwh=shape.forward_sale_mwh,
                firm_mwh=shape.forward_sale_mwh,
                value_per_mwh=31.0,
                shortfall_cost_per_mwh=None,
                label="Booked forward sale (invented)",
            )
            for day in days[:5]
        ]
    limits: tuple[TradeLimit, ...] = ()
    if shape.mandate_mwh is not None:
        limits = (
            TradeLimit(
                "TTF",
                days[0],
                days[-1],
                most_bought_mwh=shape.mandate_mwh,
                most_sold_mwh=shape.mandate_mwh,
                label="TTF trader mandate (invented)",
            ),
        )
    cash_out: tuple[CashOut, ...] = ()
    if shape.cash_out:
        cash_out = tuple(
            CashOut(hub, day, long_price=round(prices[(day, hub)][0] - 6.0, 4))
            for day in days
            for hub in ("TTF", "NBP")
        )
    return Book(
        currency="EUR",
        days=days,
        inflows=tuple(inflows),
        outflows=tuple(outflows),
        markets=markets,
        links=tuple(links),
        stores=tuple(stores),
        cash_out=cash_out,
        limits=limits,
        floors=floors,
    )


def scaled(book: Book, k: float) -> Book:
    """``book`` with every quantity and capacity times ``k``; prices as they are."""

    return replace(
        book,
        inflows=tuple(
            replace(
                i,
                maximum_mwh=i.maximum_mwh * k,
                minimum_mwh=i.minimum_mwh * k,
                scheduled_mwh=None if i.scheduled_mwh is None else i.scheduled_mwh * k,
            )
            for i in book.inflows
        ),
        outflows=tuple(
            replace(o, maximum_mwh=o.maximum_mwh * k, firm_mwh=o.firm_mwh * k)
            for o in book.outflows
        ),
        markets=tuple(
            replace(m, max_buy_mwh=m.max_buy_mwh * k, max_sell_mwh=m.max_sell_mwh * k)
            for m in book.markets
        ),
        links=tuple(replace(lk, capacity_mwh=lk.capacity_mwh * k) for lk in book.links),
        stores=tuple(
            replace(
                s,
                opening_mwh=s.opening_mwh * k,
                maximum_mwh=s.maximum_mwh * k,
                minimum_mwh=s.minimum_mwh * k,
                injection_limit_mwh=s.injection_limit_mwh * k,
                withdrawal_limit_mwh=s.withdrawal_limit_mwh * k,
                closing_minimum_mwh=s.closing_minimum_mwh * k,
                stock_limits=tuple((d, m * k) for d, m in s.stock_limits),
            )
            for s in book.stores
        ),
        restrictions=tuple(replace(r, maximum_mwh=r.maximum_mwh * k) for r in book.restrictions),
        limits=tuple(
            replace(
                t,
                most_bought_mwh=None if t.most_bought_mwh is None else t.most_bought_mwh * k,
                most_sold_mwh=None if t.most_sold_mwh is None else t.most_sold_mwh * k,
            )
            for t in book.limits
        ),
        floors=tuple(
            replace(f, per_day_mwh=f.per_day_mwh * k, carried_mwh=f.carried_mwh * k)
            for f in book.floors
        ),
    )


def plan_volume(plan: Plan) -> float:
    """Every MWh the plan moves, counted once per quantity: a bound on the biases' reach."""

    return sum(
        abs(mwh)
        for d in plan.days
        for rows in (
            d.takes,
            d.deliveries,
            d.flows,
            d.buys,
            d.sells,
            d.injections,
            d.withdrawals,
            d.stock,
            d.unplaced,
            d.imbalance,
        )
        for _key, mwh in rows
    )


__all__ = [
    "CONTAINS",
    "LNG_MWH_PER_M3",
    "OracleAnswer",
    "Restriction",
    "Shape",
    "audit",
    "conservation",
    "forced_intake",
    "generated",
    "left_gas",
    "limits",
    "money",
    "nesting",
    "oracle",
    "plan_volume",
    "scaled",
    "settled_cash_out",
]
