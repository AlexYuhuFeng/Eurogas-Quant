"""Building the whole-book network: the arcs of inflows, take floors, outflows, trades,
links and stores for a level's gas days (see ``whole_book``; ``_Run`` mixes this in)."""

from __future__ import annotations

from datetime import date, timedelta

from .circulation import Arc
from .whole_book_solution import (
    _forced,
    _hub,
    _inflow_arc,
    _link_arc,
    _outflow_arc,
    _state,
)
from .whole_book_types import (
    _ABOVE,
    _COMMITMENT_BIAS,
    _NEARER_FIRST,
    _QUANTITY,
    _SCHEDULE_BIAS,
    CAPACITY,
    MARKET,
    Hold,
    _take_gain,
)


class _ArcBuilder:
    """The arc builders of a run; ``_Run`` supplies the book, caps, prices and holds."""

    def _arcs(
        self,
        days: tuple[date, ...],
        levers: frozenset[str],
        skip: str | None,
        holds: frozenset[Hold] = frozenset(),
    ) -> list[Arc]:
        wanted = set(days)
        arcs: list[Arc] = []
        hubs: set[tuple[date, str]] = set()
        # Firm gas with no recorded penalty, per gas day and node: the most a short
        # imbalance there can stand for.
        uncovered: dict[tuple[date, str], float] = {}
        self._inflow_arcs(wanted, skip, arcs, hubs)
        self._outflow_arcs(wanted, skip, arcs, hubs, uncovered)
        self._market_arcs(wanted, levers, arcs, hubs)
        self._link_arcs(wanted, levers, skip, arcs, hubs)
        self._store_arcs(days, levers, arcs, hubs)
        if holds:
            arcs = self._held(arcs, holds)
        # Gas that arrives whatever is decided: every least take (a floor's included), the
        # stock the stores open with, and what a hold fixes.
        forced = sum(_forced(arcs).values())
        for (day, node), room in sorted(uncovered.items()):
            short_price = self.cash_out.get((day, node), (None, None))[1]
            if short_price is not None and room > _QUANTITY:
                # Firm gas the book does not cover is delivered all the same: the system
                # operator supplies it at the short cash-out price, dearer than the hub.
                arcs.append(
                    Arc(
                        f"cashshort:{day}:{node}",
                        "source",
                        _hub(day, node),
                        0.0,
                        room,
                        self.cash_planned[(day, node)][1] * self.worth.get(day, 1.0)
                        + _COMMITMENT_BIAS / 2,
                    )
                )
        if forced > _QUANTITY:
            # Gas that arrives whatever is decided can be left to cash-out where a long
            # price is given: on the gas day it stands at that hub, on its way from where it
            # was forced on the book (directly, out of a cargo's tank, over a route). Which
            # gas that is, the solve tracks (``_labels``): no gas the book chose to take, and
            # none it chose to keep in storage past a gas day it could have been left long.
            for day, node in sorted(hubs):
                long_price = self.cash_out.get((day, node), (None, None))[0]
                if long_price is not None:
                    arcs.append(
                        Arc(
                            f"cashlong:{day}:{node}",
                            _hub(day, node),
                            "sink",
                            0.0,
                            forced,
                            -self.cash_planned[(day, node)][0] * self.worth.get(day, 1.0)
                            + _COMMITMENT_BIAS / 2,
                        )
                    )
            # Gas that arrives whatever is decided always has somewhere to go: left long,
            # at no value, only where the level has no way at all to place it. Placing gas
            # comes before any price (unknown is not zero), so gas left unplaced is the
            # least the level cannot place, and no gas is taken to be left there.
            for day, node in sorted(hubs):
                arcs.append(
                    Arc(
                        f"unplaced:{day}:{node}",
                        _hub(day, node),
                        "sink",
                        0.0,
                        forced,
                        self.unplaced_price,
                    )
                )
        total = sum(arc.upper for arc in arcs if arc.source == "source")
        if total > 0:
            arcs.append(Arc("return", "sink", "source", 0.0, total, 0.0))
        return arcs

    def _inflow_arcs(
        self,
        wanted: set[date],
        skip: str | None,
        arcs: list[Arc],
        hubs: set[tuple[date, str]],
    ) -> None:
        """Arcs of the book's inflows, and of each take floor over the gas days under it."""

        book = self.book
        # Per floor, what the gas days its inflow is on owe, the most they can carry and
        # what they are held at.
        floored: dict[int, tuple[float, float, float]] = {}
        for item in book.inflows:
            if item.day not in wanted:
                continue
            cap = self._cap("inflow", item.inflow_id, item.day, skip)
            price = item.cost_per_mwh * self.worth.get(item.day, 1.0)
            lower, held, upper = self._take(item, skip)
            hubs.add((item.day, item.node))
            # A take under a floor comes through the floor's own node, which counts it.
            under = self.floor_at.get((item.inflow_id, item.day))
            origin = "source" if under is None else f"take:{under}"
            if under is not None:
                floor = book.floors[under]
                share = min(floor.per_day_mwh, cap) if floor.outage_relieves else floor.per_day_mwh
                owed_under, most_under, held_under = floored.get(under, (0.0, 0.0, 0.0))
                floored[under] = (owed_under + share, most_under + upper, held_under + held)
            if item.priced and item.scheduled_mwh is not None:
                # The take up to the schedule, then the take above it: moving off the
                # schedule either way has to pay, and to earn the minimum gain first. Under
                # a floor that counts a move to another gas day once, half of it counts
                # here and half on what the gas days take together.
                gain = _take_gain(item) / (2.0 if under in self.floor_gain else 1.0)
                bias = _SCHEDULE_BIAS + gain
                if under is not None:
                    # Under a floor a move is worth the same on gas days priced alike: the
                    # nearer one, the first that can no longer be taken back, moves last.
                    ahead = len(book.days) - 1 - book.days.index(item.day)
                    bias += _SCHEDULE_BIAS * _NEARER_FIRST * ahead / max(len(book.days) - 1, 1)
                arcs.append(
                    Arc(
                        _inflow_arc(item),
                        origin,
                        _hub(item.day, item.node),
                        lower,
                        held,
                        price - bias,
                    )
                )
                if upper - held > _QUANTITY:
                    arcs.append(
                        Arc(
                            _inflow_arc(item) + _ABOVE,
                            origin,
                            _hub(item.day, item.node),
                            0.0,
                            upper - held,
                            price + bias,
                        )
                    )
                continue
            arcs.append(
                Arc(
                    _inflow_arc(item),
                    origin,
                    _hub(item.day, item.node),
                    lower,
                    upper,
                    price if item.priced else 0.0,
                )
            )
        for under, (owed_under, most_under, held_under) in sorted(floored.items()):
            # What the gas days in the book owe and what earlier ones left, no more than the
            # days can carry.
            owed = min(max(0.0, book.floors[under].carried_mwh + owed_under), most_under)
            half = self.floor_gain.get(under, 0.0) / 2.0
            if not half:
                arcs.append(Arc(f"floor:{under}", "source", f"take:{under}", owed, most_under, 0.0))
                continue
            # Taking less than the gas days are held at together, or more, has to earn the
            # other half of the minimum gain: a take moved to another gas day changes
            # nothing here.
            held_under = min(held_under, most_under)
            arcs.append(
                Arc(
                    f"floor:{under}",
                    "source",
                    f"take:{under}",
                    min(owed, held_under),
                    held_under,
                    -half,
                )
            )
            if most_under - held_under > _QUANTITY:
                arcs.append(
                    Arc(
                        f"floor:{under}{_ABOVE}",
                        "source",
                        f"take:{under}",
                        max(owed - held_under, 0.0),
                        most_under - held_under,
                        half,
                    )
                )

    def _outflow_arcs(
        self,
        wanted: set[date],
        skip: str | None,
        arcs: list[Arc],
        hubs: set[tuple[date, str]],
        uncovered: dict[tuple[date, str], float],
    ) -> None:
        """Arcs of the book's outflows; firm gas without a penalty is added to ``uncovered``."""

        book = self.book
        for item in book.outflows:
            if item.day not in wanted:
                continue
            cap = self._cap("outflow", item.outflow_id, item.day, skip)
            upper = min(item.maximum_mwh, cap)
            firm = min(item.firm_mwh, upper)
            at = self.worth.get(item.day, 1.0)
            value = item.value_per_mwh * at if item.priced else 0.0
            penalty = (
                self.must_serve
                if item.shortfall_cost_per_mwh is None
                else item.shortfall_cost_per_mwh * at
            )
            hubs.add((item.day, item.node))
            if firm > 0 and item.shortfall_cost_per_mwh is None:
                key = (item.day, item.node)
                uncovered[key] = uncovered.get(key, 0.0) + firm
            if firm > 0:
                arcs.append(
                    Arc(
                        _outflow_arc(item, "firm"),
                        _hub(item.day, item.node),
                        "sink",
                        0.0,
                        firm,
                        -(value + penalty),
                    )
                )
            if item.priced and upper - firm > 0:
                arcs.append(
                    Arc(
                        _outflow_arc(item, "flex"),
                        _hub(item.day, item.node),
                        "sink",
                        0.0,
                        upper - firm,
                        -value,
                    )
                )

    def _market_arcs(
        self,
        wanted: set[date],
        levers: frozenset[str],
        arcs: list[Arc],
        hubs: set[tuple[date, str]],
    ) -> None:
        """Arcs of the market's trades, held to their limits, when the market is a lever."""

        book = self.book
        if MARKET in levers:
            # Trades held to a limit pass through its account: what is bought leaves it and
            # what is sold enters it, so only the net of the two draws on the limit's room.
            open_to: dict[int, list[float]] = {}
            for item in book.markets:
                if item.day not in wanted:
                    continue
                hubs.add((item.day, item.node))
                at = self.worth.get(item.day, 1.0)
                held_to = self.limit_at.get((item.day, item.node))
                account = "source" if held_to is None else f"account:{held_to}"
                if item.ask_tranches:
                    for t_idx, tr in enumerate(item.ask_tranches):
                        if tr.volume_mwh > 0:
                            arcs.append(
                                Arc(
                                    f"buy:{item.day}:{item.node}#t{t_idx}",
                                    account,
                                    _hub(item.day, item.node),
                                    0.0,
                                    tr.volume_mwh,
                                    (tr.price + item.fee_per_mwh) * at + _COMMITMENT_BIAS,
                                )
                            )
                elif item.max_buy_mwh > 0:
                    arcs.append(
                        Arc(
                            f"buy:{item.day}:{item.node}",
                            account,
                            _hub(item.day, item.node),
                            0.0,
                            item.max_buy_mwh,
                            item.buy_cost * at + _COMMITMENT_BIAS,
                        )
                    )
                if item.bid_tranches:
                    for t_idx, tr in enumerate(item.bid_tranches):
                        if tr.volume_mwh > 0:
                            arcs.append(
                                Arc(
                                    f"sell:{item.day}:{item.node}#t{t_idx}",
                                    _hub(item.day, item.node),
                                    "sink" if held_to is None else account,
                                    0.0,
                                    tr.volume_mwh,
                                    -(tr.price - item.fee_per_mwh) * at + _COMMITMENT_BIAS,
                                )
                            )
                elif item.max_sell_mwh > 0:
                    arcs.append(
                        Arc(
                            f"sell:{item.day}:{item.node}",
                            _hub(item.day, item.node),
                            "sink" if held_to is None else account,
                            0.0,
                            item.max_sell_mwh,
                            -item.sell_value * at + _COMMITMENT_BIAS,
                        )
                    )
                if held_to is not None:
                    sides = open_to.setdefault(held_to, [0.0, 0.0])
                    sides[0] += item.total_buy_mwh
                    sides[1] += item.total_sell_mwh
            for held_to, (buys, sells) in sorted(open_to.items()):
                limit = book.limits[held_to]
                bought = buys if limit.most_bought_mwh is None else limit.most_bought_mwh
                sold = sells if limit.most_sold_mwh is None else limit.most_sold_mwh
                if min(bought, buys) > _QUANTITY:
                    arcs.append(
                        Arc(
                            f"room:buy:{held_to}",
                            "source",
                            f"account:{held_to}",
                            0.0,
                            min(bought, buys),
                            0.0,
                        )
                    )
                if min(sold, sells) > _QUANTITY:
                    arcs.append(
                        Arc(
                            f"room:sell:{held_to}",
                            f"account:{held_to}",
                            "sink",
                            0.0,
                            min(sold, sells),
                            0.0,
                        )
                    )

    def _link_arcs(
        self,
        wanted: set[date],
        levers: frozenset[str],
        skip: str | None,
        arcs: list[Arc],
        hubs: set[tuple[date, str]],
    ) -> None:
        """Arcs of the book's links (routes and capacity)."""

        book = self.book
        for item in book.links:
            if item.day not in wanted or (item.level == "capacity" and CAPACITY not in levers):
                continue
            upper = min(item.capacity_mwh, self._cap("link", item.link_id, item.day, skip))
            if upper <= 0:
                continue
            hubs.add((item.day, item.source))
            hubs.add((item.day, item.target))
            arcs.extend(
                self._bounded(
                    Arc(
                        _link_arc(item),
                        _hub(item.day, item.source),
                        _hub(item.day, item.target),
                        0.0,
                        upper,
                        item.cost_per_mwh * self.worth.get(item.day, 1.0)
                        + (_COMMITMENT_BIAS if item.level == "capacity" else 0.0),
                    ),
                    "link",
                    item.link_id,
                    item.day,
                )
            )

    def _store_arcs(
        self,
        days: tuple[date, ...],
        levers: frozenset[str],
        arcs: list[Arc],
        hubs: set[tuple[date, str]],
    ) -> None:
        """Arcs of the book's stores: injection, withdrawal and stock carried between days."""

        book = self.book
        for store in book.stores:
            if store.level == "capacity" and CAPACITY not in levers:
                continue
            arcs.append(
                Arc(
                    f"open:{store.store_id}",
                    "source",
                    _state(store, 0),
                    store.opening_mwh,
                    store.opening_mwh,
                    0.0,
                )
            )
            # Half the minimum gain counts on each MWh put in or taken out at the hub, half
            # on what the closing stock differs by from the stock kept: so a MWh through the
            # store counts it once, kept in, taken out, or both.
            half = store.minimum_gain_per_mwh / 2.0
            for index, day in enumerate(days):
                before = f"before:{store.store_id}:{index}"
                at = self.worth.get(day, 1.0)
                hubs.add((day, store.node))
                arcs.append(
                    Arc(
                        f"held:{day}:{store.store_id}",
                        _state(store, index),
                        before,
                        0.0,
                        store.maximum_mwh,
                        0.0,
                    )
                )
                if store.injection_limit_mwh > 0:
                    arcs.extend(
                        self._bounded(
                            Arc(
                                f"inject:{day}:{store.store_id}",
                                _hub(day, store.node),
                                before,
                                0.0,
                                store.injection_limit_mwh,
                                store.injection_cost_per_mwh * at + _COMMITMENT_BIAS + half,
                            ),
                            "injection",
                            store.store_id,
                            day,
                        )
                    )
                if store.withdrawal_limit_mwh > 0:
                    # The arc carries what leaves the stock; the limit and the cost are
                    # stated per MWh arriving at the hub.
                    kept = store.withdrawal_efficiency
                    arcs.extend(
                        self._bounded(
                            Arc(
                                f"withdraw:{day}:{store.store_id}",
                                before,
                                _hub(day, store.node),
                                0.0,
                                store.withdrawal_limit_mwh / kept,
                                (store.withdrawal_cost_per_mwh * at + _COMMITMENT_BIAS + half)
                                * kept,
                            ),
                            "withdrawal",
                            store.store_id,
                            day,
                            1.0 / kept,
                        )
                    )
                arcs.append(
                    Arc(
                        f"stock:{day}:{store.store_id}",
                        before,
                        _state(store, index + 1),
                        store.minimum_mwh,
                        store.limit(day),
                        store.holding_cost_per_mwh * at,
                    )
                )
            ending = -(store.closing_value_per_mwh or 0.0) * self.worth.get(
                days[-1] + timedelta(days=1), 1.0
            )
            if not half:
                arcs.append(
                    Arc(
                        f"close:{store.store_id}",
                        _state(store, len(days)),
                        "sink",
                        store.closing_minimum_mwh,
                        store.maximum_mwh,
                        ending,
                    )
                )
                continue
            kept_stock = self._stock_kept(store, days)
            arcs.append(
                Arc(
                    f"close:{store.store_id}",
                    _state(store, len(days)),
                    "sink",
                    store.closing_minimum_mwh,
                    kept_stock,
                    ending - half,
                )
            )
            if store.maximum_mwh - kept_stock > _QUANTITY:
                arcs.append(
                    Arc(
                        f"close:{store.store_id}{_ABOVE}",
                        _state(store, len(days)),
                        "sink",
                        0.0,
                        store.maximum_mwh - kept_stock,
                        ending + half,
                    )
                )
