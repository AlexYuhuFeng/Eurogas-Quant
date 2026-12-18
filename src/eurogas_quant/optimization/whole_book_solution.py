"""Arc and hub names, and projecting a solved network onto the result (see ``whole_book``)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from datetime import date, timedelta
from typing import Any

from .circulation import Arc
from .whole_book_types import (
    _CASH_OUT_STEP,
    _QUANTITY,
    BOUND_TARGETS,
    INFLOW_KINDS,
    OUTFLOW_KINDS,
    RESTRICTION_TARGETS,
    Action,
    Book,
    Imbalance,
    Inflow,
    Link,
    Money,
    Outflow,
    Restriction,
    Result,
    Shortfall,
    Store,
    Unplaced,
    _money,
    _quantity,
    _take_gain,
)


def _forced(arcs: Sequence[Arc]) -> dict[str, float]:
    """Per arc out of the source, the gas on it the book has to take whatever is decided.

    An arc's own least (an inflow's least take, a store's opening stock, a held quantity);
    into a floor's node, what its takes must add up to, or what each gas day's own least
    take asks of them where that is more.
    """

    forced = {
        arc.arc_id: arc.lower for arc in arcs if arc.source == "source" and arc.lower > _QUANTITY
    }
    into: dict[str, float] = {}
    out_of: dict[str, float] = {}
    for arc in arcs:
        if arc.source == "source" and arc.target.startswith("take:"):
            into[arc.target] = into.get(arc.target, 0.0) + arc.lower
        if arc.source.startswith("take:"):
            out_of[arc.source] = out_of.get(arc.source, 0.0) + arc.lower
    for node, least in sorted(out_of.items()):
        more = least - into.get(node, 0.0)
        for arc in sorted(arcs, key=lambda item: item.arc_id):
            if more <= _QUANTITY:
                break
            if arc.source == "source" and arc.target == node:
                added = min(arc.upper - forced.get(arc.arc_id, 0.0), more)
                if added > 0:
                    forced[arc.arc_id] = forced.get(arc.arc_id, 0.0) + added
                    more -= added
    return forced


_STORE_BOUNDS = (
    "a store's bounds cannot be met over the horizon (opening stock, limits and closing "
    "minimum do not fit together)"
)


def _hub(day: date, node: str) -> str:
    return f"hub:{day}:{node}"


def _state(store: Store, index: int) -> str:
    return f"state:{store.store_id}:{index}"


def _inflow_arc(item: Inflow) -> str:
    return f"in:{item.day}:{item.inflow_id}"


def _outflow_arc(item: Outflow, part: str) -> str:
    return f"out:{item.day}:{item.outflow_id}:{part}"


def _link_arc(item: Link) -> str:
    return f"link:{item.day}:{item.link_id}"


def _must_serve_price(book: Book) -> float:
    """A price per MWh above anything serving a firm delivery can cost, so a firm delivery
    with no recorded penalty is served ahead of every other use of the gas."""

    dearest_gas = max(
        [0.0]
        + [abs(item.cost_per_mwh) for item in book.inflows]
        + [abs(item.ask) + item.fee_per_mwh for item in book.markets]
        + [abs(item.short_price or 0.0) for item in book.cash_out]
    )
    dearest_use = max(
        [0.0]
        + [
            abs(item.value_per_mwh) + abs(item.shortfall_cost_per_mwh or 0.0)
            for item in book.outflows
        ]
        + [abs(item.bid) + item.fee_per_mwh for item in book.markets]
        + [abs(item.long_price or 0.0) for item in book.cash_out]
        + [abs(item.closing_value_per_mwh or 0.0) for item in book.stores]
    )
    by_day: dict[date, float] = {}
    for item in book.links:
        by_day[item.day] = by_day.get(item.day, 0.0) + abs(item.cost_per_mwh)
    moving = max(by_day.values(), default=0.0) * max(len(book.days), 1)
    keeping = sum(
        store.injection_cost_per_mwh
        + store.withdrawal_cost_per_mwh
        + store.holding_cost_per_mwh * len(book.days)
        for store in book.stores
    )
    return 10.0 * (dearest_gas + dearest_use + moving + keeping) + 1.0


def _runs(
    rows: Iterable[tuple[tuple, date, float, tuple]],
) -> list[tuple[tuple, date, date, float, tuple]]:
    """Merge rows of one key into runs of consecutive gas days at one quantity and price."""

    out: list[tuple[tuple, date, date, float, tuple]] = []
    for key, day, quantity, extra in sorted(rows, key=lambda row: (row[0], row[1])):
        if out:
            last_key, first, last, last_quantity, last_extra = out[-1]
            if (
                last_key == key
                and last + timedelta(days=1) == day
                and abs(last_quantity - quantity) < _QUANTITY
                and last_extra == extra
            ):
                out[-1] = (key, first, day, last_quantity, extra)
                continue
        out.append((key, day, day, quantity, extra))
    return out


def _span(first: date, last: date) -> int:
    return (last - first).days + 1


def _actions(rows: Sequence[tuple[str, str, str, date, float, float]]) -> tuple[Action, ...]:
    merged = _runs(
        ((kind, where, label), day, quantity, (round(price, 9),))
        for kind, where, label, day, quantity, price in rows
    )
    actions = []
    for (kind, where, label), first, last, quantity, (price,) in merged:
        sign = 1.0 if kind == "sell" else -1.0
        actions.append(
            Action(
                kind=kind,
                where=where,
                label=label,
                first_day=first,
                last_day=last,
                mwh_per_day=_quantity(quantity),
                price_per_mwh=price,
                amount=_money(sign * quantity * price * _span(first, last)),
            )
        )
    return tuple(actions)


def _storage_actions(rows: Sequence[tuple[str, str, date, float, float]]) -> tuple[Action, ...]:
    """Offered storage a plan uses: one action per store and run of gas days it holds gas."""

    actions: list[Action] = []
    run: list[tuple[str, str, date, float, float]] = []

    def close() -> None:
        if not run:
            return
        store_id, label, first, _held, price = run[0]
        actions.append(
            Action(
                kind="book_storage",
                where=store_id,
                label=label,
                first_day=first,
                last_day=run[-1][2],
                mwh_per_day=_quantity(max(row[3] for row in run)),
                price_per_mwh=round(price, 9),
                amount=_money(-sum(row[3] * row[4] for row in run)),
            )
        )
        run.clear()

    for row in sorted(rows, key=lambda item: (item[0], item[2])):
        if run and (run[-1][0] != row[0] or run[-1][2] + timedelta(days=1) != row[2]):
            close()
        run.append(row)
    close()
    return tuple(actions)


_ACTION_ORDER = {"buy": 0, "sell": 1, "book_capacity": 2, "book_storage": 3}


def _ordered(actions: Iterable[Action]) -> tuple[Action, ...]:
    return tuple(sorted(actions, key=lambda a: (a.first_day, _ACTION_ORDER[a.kind], a.where)))


def _shortfalls(
    rows: Sequence[tuple[str, str, date, float, float | None]],
) -> tuple[Shortfall, ...]:
    merged = _runs(
        ((outflow_id, label), day, quantity, (penalty,))
        for outflow_id, label, day, quantity, penalty in rows
    )
    return tuple(
        Shortfall(
            outflow_id=outflow_id,
            label=label,
            first_day=first,
            last_day=last,
            mwh_per_day=_quantity(quantity),
            penalty_per_mwh=penalty,
            amount=None if penalty is None else _money(-quantity * penalty * _span(first, last)),
        )
        for (outflow_id, label), first, last, quantity, (penalty,) in merged
    )


def _imbalances(rows: Sequence[tuple[str, str, date, float, float]]) -> tuple[Imbalance, ...]:
    merged = _runs(
        ((node, side), day, quantity, (price,)) for node, side, day, quantity, price in rows
    )
    return tuple(
        Imbalance(
            node=node,
            side=side,
            first_day=first,
            last_day=last,
            mwh_per_day=_quantity(quantity),
            price_per_mwh=price,
            amount=_money((1 if side == "long" else -1) * quantity * price * _span(first, last)),
        )
        for (node, side), first, last, quantity, (price,) in merged
    )


def _cash_out_prices(book: Book) -> dict[tuple[date, str], tuple[float | None, float | None]]:
    """Per gas day and node, the long and the short cash-out price the run plans at: as
    given, and always worse than the hub's own quote after its fee that gas day, so the hub
    is traded first."""

    quoted = {(item.day, item.node): item for item in book.markets}
    prices: dict[tuple[date, str], tuple[float | None, float | None]] = {}
    for item in book.cash_out:
        long_price, short_price = item.long_price, item.short_price
        market = quoted.get((item.day, item.node))
        if market is not None:
            if long_price is not None and long_price >= market.worst_sell_value:
                long_price = max(market.worst_sell_value - _CASH_OUT_STEP, 0.0)
            if short_price is not None and short_price <= market.worst_buy_cost:
                short_price = market.worst_buy_cost + _CASH_OUT_STEP
        prices[(item.day, item.node)] = (long_price, short_price)
    return prices


def _cash_out_planned(
    book: Book, settled: Mapping[tuple[date, str], tuple[float | None, float | None]]
) -> dict[tuple[date, str], tuple[float, float]]:
    """Per gas day and node, the long and the short price the run weighs an imbalance at.

    The settled price, held below the cheapest gas the book may leave that gas day when long
    (a take above its minimum, a hub's ask) and above the dearest use it need not serve when
    short (a delivery above its firm part, a hub's bid): an imbalance is then never worth
    making, only worth leaving where every other way is worse. A gas day's prices move
    together, so between two hubs the plan leaves an imbalance where it settles better. The
    plan's money counts the settled price.
    """

    cheapest: dict[date, float] = {}
    dearest: dict[date, float] = {}
    for item in book.inflows:
        # An inflow or outflow with no price is taken or delivered as scheduled: no choice.
        if item.priced and item.maximum_mwh > item.minimum_mwh:
            cost = item.cost_per_mwh
            cheapest[item.day] = min(cheapest.get(item.day, cost), cost)
    for item in book.outflows:
        if item.priced and item.maximum_mwh > item.firm_mwh:
            value = item.value_per_mwh
            dearest[item.day] = max(dearest.get(item.day, value), value)
    for item in book.markets:
        if item.total_buy_mwh > 0:
            cheapest[item.day] = min(cheapest.get(item.day, item.buy_cost), item.buy_cost)
        if item.total_sell_mwh > 0:
            dearest[item.day] = max(dearest.get(item.day, item.sell_value), item.sell_value)
    planned: dict[tuple[date, str], tuple[float, float]] = {}
    # A price that has to move is moved to within half a step past the figure it must clear,
    # in the order the prices settle in, and no further: between two hubs the plan leaves an
    # imbalance where it settles better (2026-12-14: moved each to the same figure, two
    # hubs' shorts were planned alike and the plan could go short at the dearer one), and a
    # price that need not move is weighed against storage and routes as it settles.
    by_day: dict[date, dict[str, tuple[float | None, float | None]]] = {}
    for (day, node), prices in settled.items():
        by_day.setdefault(day, {})[node] = prices
    for day, nodes in by_day.items():
        longs = {node: lp for node, (lp, _sp) in nodes.items() if lp is not None}
        shorts = {node: sp for node, (_lp, sp) in nodes.items() if sp is not None}
        if day in cheapest:
            longs = {
                node: max(-price, 0.0)
                for node, price in _past(
                    {node: -price for node, price in longs.items()},
                    -(cheapest[day] - _CASH_OUT_STEP),
                ).items()
            }
        if day in dearest:
            shorts = _past(shorts, dearest[day] + _CASH_OUT_STEP)
        for node in nodes:
            planned[(day, node)] = (longs.get(node, 0.0), shorts.get(node, 0.0))
    return planned


def _past(prices: Mapping[str, float], least: float) -> dict[str, float]:
    """``prices`` with every one below ``least`` raised to within half a cash-out step past
    it, in their own order, and below any price that was at ``least`` or above already."""

    low = {node: price for node, price in prices.items() if price < least}
    if not low:
        return dict(prices)
    above = min((price for price in prices.values() if price >= least), default=math.inf)
    room = (min(above, least + _CASH_OUT_STEP) - least) / 2.0
    lowest = min(low.values())
    span = least - lowest
    out = dict(prices)
    for node, price in low.items():
        out[node] = least + room * (price - lowest) / span
    return out


def _unplaced(rows: Sequence[tuple[str, date, float]]) -> tuple[Unplaced, ...]:
    merged = _runs(((node,), day, quantity, ()) for node, day, quantity in rows)
    return tuple(
        Unplaced(node, first, last, _quantity(quantity))
        for (node,), first, last, quantity, _extra in merged
    )


def _validate(book: Book) -> None:
    if not book.currency or not book.currency.strip():
        raise ValueError("the run needs the currency its money is in")
    if not book.days:
        raise ValueError("the run needs at least one gas day")
    if any(b - a != timedelta(days=1) for a, b in zip(book.days, book.days[1:], strict=False)):
        raise ValueError("gas days must be consecutive and in order")
    days = set(book.days)

    def number(value: float, name: str, *, negative: bool = False) -> None:
        if not isinstance(value, int | float) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        if not negative and value < 0:
            raise ValueError(f"{name} cannot be negative")

    def unique(keys: list, name: str) -> None:
        if len(set(keys)) != len(keys):
            raise ValueError(f"duplicate {name}")

    def named(value: str, name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} cannot be empty")

    for item in book.inflows:
        named(item.inflow_id, "inflow id")
        named(item.node, "node")
        if item.kind not in INFLOW_KINDS:
            raise ValueError(f"unknown inflow kind: {item.kind}")
        if item.day not in days:
            raise ValueError(f"inflow {item.inflow_id}: gas day outside the horizon")
        number(item.maximum_mwh, f"inflow {item.inflow_id} maximum")
        number(item.minimum_mwh, f"inflow {item.inflow_id} minimum")
        number(item.cost_per_mwh, f"inflow {item.inflow_id} cost", negative=True)
        if item.minimum_mwh > item.maximum_mwh:
            raise ValueError(f"inflow {item.inflow_id}: minimum above maximum")
        if item.scheduled_mwh is not None:
            number(item.scheduled_mwh, f"inflow {item.inflow_id} scheduled take")
        number(item.minimum_gain_per_mwh, f"inflow {item.inflow_id} minimum gain")
    unique([(item.inflow_id, item.day) for item in book.inflows], "inflow on one gas day")
    for item in book.outflows:
        named(item.outflow_id, "outflow id")
        named(item.node, "node")
        if item.kind not in OUTFLOW_KINDS:
            raise ValueError(f"unknown outflow kind: {item.kind}")
        if item.day not in days:
            raise ValueError(f"outflow {item.outflow_id}: gas day outside the horizon")
        number(item.maximum_mwh, f"outflow {item.outflow_id} maximum")
        number(item.firm_mwh, f"outflow {item.outflow_id} firm quantity")
        number(item.value_per_mwh, f"outflow {item.outflow_id} value", negative=True)
        if item.shortfall_cost_per_mwh is not None:
            number(item.shortfall_cost_per_mwh, f"outflow {item.outflow_id} penalty")
        if item.firm_mwh > item.maximum_mwh:
            raise ValueError(f"outflow {item.outflow_id}: firm quantity above maximum")
    unique([(item.outflow_id, item.day) for item in book.outflows], "outflow on one gas day")
    for item in book.markets:
        named(item.node, "node")
        if item.day not in days:
            raise ValueError(f"market {item.node}: gas day outside the horizon")
        number(item.bid, f"market {item.node} bid", negative=True)
        number(item.ask, f"market {item.node} ask", negative=True)
        number(item.max_buy_mwh, f"market {item.node} buy limit")
        number(item.max_sell_mwh, f"market {item.node} sell limit")
        number(item.fee_per_mwh, f"market {item.node} fee to trade")
        if item.bid > item.ask:
            raise ValueError(f"market {item.node}: bid above ask")
        prev_bid = math.inf
        for tr in item.bid_tranches:
            number(tr.price, f"market {item.node} bid tranche price", negative=True)
            number(tr.volume_mwh, f"market {item.node} bid tranche volume")
            if tr.price > prev_bid:
                raise ValueError(f"market {item.node}: bid_tranches must descend in price")
            prev_bid = tr.price
        prev_ask = -math.inf
        for tr in item.ask_tranches:
            number(tr.price, f"market {item.node} ask tranche price", negative=True)
            number(tr.volume_mwh, f"market {item.node} ask tranche volume")
            if tr.price < prev_ask:
                raise ValueError(f"market {item.node}: ask_tranches must ascend in price")
            prev_ask = tr.price
        top_bid = item.bid_tranches[0].price if item.bid_tranches else item.bid
        top_ask = item.ask_tranches[0].price if item.ask_tranches else item.ask
        if top_bid > top_ask:
            raise ValueError(f"market {item.node}: top bid tranche above top ask tranche")
    unique([(item.node, item.day) for item in book.markets], "market on one gas day")
    for item in book.cash_out:
        named(item.node, "node")
        if item.day not in days:
            raise ValueError(f"cash-out {item.node}: gas day outside the horizon")
        if item.long_price is not None:
            number(item.long_price, f"cash-out {item.node} long price")
        if item.short_price is not None:
            number(item.short_price, f"cash-out {item.node} short price")
        if (
            item.long_price is not None
            and item.short_price is not None
            and item.long_price > item.short_price
        ):
            raise ValueError(f"cash-out {item.node}: long price above short price")
    unique([(item.node, item.day) for item in book.cash_out], "cash-out on one gas day")
    for item in book.links:
        named(item.link_id, "link id")
        named(item.source, "node")
        named(item.target, "node")
        if item.level not in ("held", "capacity"):
            raise ValueError(f"unknown link level: {item.level}")
        if item.source == item.target:
            raise ValueError(f"link {item.link_id}: source and target are the same node")
        if item.day not in days:
            raise ValueError(f"link {item.link_id}: gas day outside the horizon")
        number(item.capacity_mwh, f"link {item.link_id} capacity")
        number(item.cost_per_mwh, f"link {item.link_id} cost")
    unique([(item.link_id, item.day) for item in book.links], "link on one gas day")
    for store in book.stores:
        named(store.store_id, "store id")
        named(store.node, "node")
        for value, name in (
            (store.opening_mwh, "opening stock"),
            (store.maximum_mwh, "maximum"),
            (store.minimum_mwh, "minimum"),
            (store.injection_limit_mwh, "injection limit"),
            (store.withdrawal_limit_mwh, "withdrawal limit"),
            (store.injection_cost_per_mwh, "injection cost"),
            (store.withdrawal_cost_per_mwh, "withdrawal cost"),
            (store.closing_minimum_mwh, "closing minimum"),
        ):
            number(value, f"store {store.store_id} {name}")
        for value, name in (
            (store.injection_efficiency, "injection efficiency"),
            (store.withdrawal_efficiency, "withdrawal efficiency"),
        ):
            if not (math.isfinite(value) and 0.0 < value <= 1.0):
                raise ValueError(f"store {store.store_id} {name} must be above 0 and at most 1")
        if store.closing_value_per_mwh is not None:
            number(
                store.closing_value_per_mwh, f"store {store.store_id} closing value", negative=True
            )
        if not store.minimum_mwh <= store.opening_mwh <= store.maximum_mwh:
            raise ValueError(f"store {store.store_id}: opening stock outside its bounds")
        if not store.minimum_mwh <= store.closing_minimum_mwh <= store.maximum_mwh:
            raise ValueError(f"store {store.store_id}: closing minimum outside its bounds")
        number(store.holding_cost_per_mwh, f"store {store.store_id} holding cost")
        number(store.minimum_gain_per_mwh, f"store {store.store_id} minimum gain")
        if store.level not in ("held", "capacity"):
            raise ValueError(f"unknown store level: {store.level}")
        unique([day for day, _most in store.stock_limits], f"store {store.store_id} limit day")
        for day, most in store.stock_limits:
            if day not in days:
                raise ValueError(f"store {store.store_id}: limit outside the horizon")
            number(most, f"store {store.store_id} limit")
            if most < store.minimum_mwh:
                raise ValueError(f"store {store.store_id}: a day's limit is below its minimum")
        if store.limit(book.days[-1]) < store.closing_minimum_mwh:
            raise ValueError(f"store {store.store_id}: closing minimum above the last limit")
        if store.level == "capacity" and (
            store.opening_mwh > 0 or store.minimum_mwh > 0 or store.closing_minimum_mwh > 0
        ):
            raise ValueError(f"store {store.store_id}: storage on offer starts and ends empty")
        if store.ratchet_segments:
            if len(store.ratchet_segments) < 2:
                raise ValueError(
                    f"store {store.store_id}: ratchet_segments needs at least two breakpoints"
                )
            prev_inv = -math.inf
            for seg in store.ratchet_segments:
                number(seg.inventory_mwh, f"store {store.store_id} ratchet inventory")
                number(seg.max_injection_mwh, f"store {store.store_id} ratchet max injection")
                number(seg.max_withdrawal_mwh, f"store {store.store_id} ratchet max withdrawal")
                if seg.inventory_mwh <= prev_inv:
                    raise ValueError(
                        f"store {store.store_id}: ratchet_segments inventory must strictly ascend"
                    )
                prev_inv = seg.inventory_mwh
    unique([store.store_id for store in book.stores], "store")
    known = {
        "inflow": {item.inflow_id for item in book.inflows},
        "outflow": {item.outflow_id for item in book.outflows},
        "link": {item.link_id for item in book.links},
    }
    stores = {store.store_id for store in book.stores}
    for item in book.bounds:
        if item.target not in BOUND_TARGETS:
            raise ValueError(f"unknown bound target: {item.target}")
        if item.target_id not in (known["link"] if item.target == "link" else stores):
            raise ValueError(f"bound: no {item.target} {item.target_id}")
        if item.day not in days:
            raise ValueError(f"bound {item.target_id}: gas day outside the horizon")
        number(item.minimum_mwh, f"bound {item.target_id} minimum")
        if item.maximum_mwh is not None:
            number(item.maximum_mwh, f"bound {item.target_id} maximum")
            if item.minimum_mwh > item.maximum_mwh:
                raise ValueError(f"bound {item.target_id}: minimum above maximum")
    unique(
        [(item.target, item.target_id, item.day) for item in book.bounds],
        "bound on one gas day",
    )
    for item in book.limits:
        named(item.node, "node")
        if item.last_day < item.first_day:
            raise ValueError(f"limit at {item.node}: ends before it starts")
        for most, side in ((item.most_bought_mwh, "bought"), (item.most_sold_mwh, "sold")):
            if most is not None:
                number(most, f"limit at {item.node} most {side}")
    unique(
        [
            (item.node, day)
            for item in book.limits
            for day in days
            if item.first_day <= day <= item.last_day
        ],
        "limit at a node on one gas day",
    )
    for item in book.floors:
        named(item.inflow_id, "floor inflow")
        if item.last_day < item.first_day:
            raise ValueError(f"floor under {item.inflow_id}: ends before it starts")
        number(item.per_day_mwh, f"floor under {item.inflow_id} per day")
        number(item.carried_mwh, f"floor under {item.inflow_id} carried", negative=True)
        gains = {
            _take_gain(take)
            for take in book.inflows
            if take.inflow_id == item.inflow_id
            and item.first_day <= take.day <= item.last_day
            and take.priced
            and take.scheduled_mwh is not None
        }
        if len(gains) > 1:
            raise ValueError(f"floor under {item.inflow_id}: its takes carry one minimum gain")
    unique(
        [
            (item.inflow_id, day)
            for item in book.floors
            for day in days
            if item.first_day <= day <= item.last_day
        ],
        "floor under an inflow on one gas day",
    )
    for item in book.worth:
        if item.day not in days and item.day != book.days[-1] + timedelta(days=1):
            raise ValueError(f"worth: {item.day} is no gas day of the run, nor the day after")
        number(item.factor, f"worth of {item.day}")
        if item.factor <= 0:
            raise ValueError(f"worth of {item.day} must be above zero")
    unique([item.day for item in book.worth], "worth of one gas day")
    for item in book.restrictions:
        named(item.restriction_id, "restriction id")
        if item.target not in RESTRICTION_TARGETS:
            raise ValueError(f"unknown restriction target: {item.target}")
        if item.target_id not in known[item.target]:
            raise ValueError(
                f"restriction {item.restriction_id}: no {item.target} {item.target_id}"
            )
        if item.last_day < item.first_day:
            raise ValueError(f"restriction {item.restriction_id}: ends before it starts")
        number(item.maximum_mwh, f"restriction {item.restriction_id} maximum")
    unique(
        [
            (item.restriction_id, item.target, item.target_id, item.first_day)
            for item in book.restrictions
        ],
        "restriction part",
    )


def _constraints(restrictions: Sequence[Restriction]) -> list[Restriction]:
    """One part of each constraint, by id: the part that names it (label, kind)."""

    first: dict[str, Restriction] = {}
    for item in sorted(
        restrictions,
        key=lambda item: (item.restriction_id, item.first_day, item.target, item.target_id),
    ):
        first.setdefault(item.restriction_id, item)
    return list(first.values())


def result_dict(result: Result) -> dict[str, Any]:
    """The result as plain JSON values (dates as ISO text), for storing and for the API."""

    def plain(value: Any) -> Any:
        if isinstance(value, date):
            return value.isoformat()
        if isinstance(value, tuple | list):
            return [plain(item) for item in value]
        if hasattr(value, "__dataclass_fields__"):
            data = {name: plain(getattr(value, name)) for name in value.__dataclass_fields__}
            if isinstance(value, Money):
                data["value"] = value.value
            return data
        return value

    return plain(result)
