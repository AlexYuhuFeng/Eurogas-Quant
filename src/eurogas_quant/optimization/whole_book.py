"""One run over the whole book: every supply, delivery, route and store, by gas day.

The single-purpose engines each answer one question (a route, a capacity product, a contract's
take, a cargo). This run puts the book's physical gas in one network per gas day, so a changed
constraint is answered for the whole book at once:

- **inflows**: gas the book receives at a node (a supply contract, a pipeline supply, a
  cargo's send-out, a purchase, a scheduled storage withdrawal). ``minimum_mwh`` is gas that
  arrives whatever is decided;
- **outflows**: gas the book delivers (an obligation, a sale, a scheduled storage
  injection). The firm part not delivered
  costs its penalty, or, when no penalty is recorded, is served before anything else and
  reported as a shortfall with no money put on it (unknown is not zero);
- **markets**: a hub the desk can buy and sell at, each side to a stated limit, with what
  trading a MWh there costs in fees;
- **cash-out**: what the system operator settles an imbalance at. Where its prices are given,
  gas that arrives and has no better use is left long and paid the long price, and firm gas
  with no recorded penalty that the book has no cheaper way to cover is still delivered and
  paid for at the short price. Neither is ever better than the hub's own quote, so the hub is
  traded first; no gas the book may leave is taken, and no gas it need not sell is sold, to
  be settled at cash-out; and each is reported as an imbalance with its price, never as a
  step. Gas left long is gas the book had to take, on a gas day it stands at that hub on its
  way from where it was forced on the book (directly, out of a cargo's tank, over a route);
  gas kept in storage on a gas day it could have been left long is the book's to keep and is
  not left long later;
- **unplaced**: gas the book has to take and has nowhere to put at a level, at any price, is
  left at its node with no value (unknown is not zero). Placing gas comes before any price,
  so what is left unplaced is the least the level cannot place, and no gas is taken to be
  left there;
- **links**: transport between two nodes, on capacity the book holds or on capacity it
  would have to book;
- **stores**: storage the book holds, carrying gas from one gas day to the next;
- **restrictions**: a changed constraint (an outage) as a cap on one inflow, outflow or link
  for its days. One constraint may have several parts (other days at another cap, other
  targets): the parts share its id. The run applies every restriction and states what each
  constraint costs;
- **bounds**: what the clock still lets a link's flow or a store's injection or withdrawal be
  on a gas day that is partly gone: no less than what has already flowed, no more than that
  and what the hours left can carry;
- **limits**: the most the desk may still buy net, and still sell net, at a hub over a run of
  gas days (the room its mandates leave in a delivery month). Every plan stays inside them;
- **floors**: the least a contract's takes add up to over a run of gas days (the share of its
  quantity the contract obliges the book to lift), so a take may dip on one gas day and be
  made up on another. Where a move is worth the same on several gas days the later ones
  move: the nearer take is the first that can no longer be taken back;
- **worth**: what money settled for a gas day is worth against money settled for the first,
  where a later gas day is paid later (the cost of money over the wait). Every price of that
  gas day counts at that worth, so gas bought for one payment date and sold for a later one
  has to earn the wait. What the waits come to is stated as the plan's ``financing``;
- **minimum gain**: what using a right the book could keep for later has to earn first, per
  MWh (``minimum_gain_per_mwh`` on a store and on a take with a schedule). A MWh put into a
  store, taken out of it, or both within the gas days counts it once, and so does a MWh a
  take leaves its schedule by, or one moved from one gas day to another under a floor. What
  it comes to over the flexibility a plan uses is that plan's ``minimum_gain``, taken off its
  value, so a plan uses such a right only where it earns more than the figure.

The result is never one answer (Decision 36): it is the complete plan at each level of new
commitment, ranked. ``held`` uses only what the book already holds; ``trade`` adds hub
trades; ``book`` adds new capacity; ``trade_and_book`` adds both. Every lighter level's plan
is open to a heavier one, so a heavier level is never ranked below a lighter level it
contains: it keeps the lighter plan where its own ranks lower. A level that changes nothing
against a lighter one is left out. Every new commitment is an action a person takes;
nothing here trades, books or nominates (AGENTS rule 8).

Money is in one currency, stated on the result; the caller converts before the run. Gas days
are solved one by one, or as one time-expanded network when a store, a limit or a floor
links them, as a linear programme in HiGHS (Decision 42); without HiGHS the bounded
circulation kernel solves the same network, to its size limit. The run is deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

from .circulation import Arc
from .whole_book_arcs import _ArcBuilder
from .whole_book_lp import (
    _CHOSEN,
    TIME_LIMIT_SECONDS,
    BudgetSpent,
    NotSolved,
    _DayLists,
    _highs,
    _Labels,
    _solve,
    _WarmLp,
    deadline,
    time_left,
)
from .whole_book_solution import (
    _actions,
    _cash_out_planned,
    _cash_out_prices,
    _constraints,
    _forced,
    _hub,
    _imbalances,
    _inflow_arc,
    _link_arc,
    _must_serve_price,
    _ordered,
    _outflow_arc,
    _shortfalls,
    _storage_actions,
    _unplaced,
    _validate,
    result_dict,
)
from .whole_book_types import (
    _ABOVE,
    _QUANTITY,
    _SAME_VALUE,
    BOUND_TARGETS,
    CAPACITY,
    HOLD_TARGETS,
    INFLOW_KINDS,
    LEVELS,
    LP_SOLVER,
    MARKET,
    MAX_COSTED_RESTRICTIONS,
    MAX_LP_ARCS,
    MODEL,
    OUTFLOW_KINDS,
    RESTRICTION_TARGETS,
    Action,
    Book,
    Bound,
    CashOut,
    DayPlan,
    Hold,
    HoldCost,
    Imbalance,
    Inflow,
    Level,
    Link,
    Market,
    MarketTranche,
    Money,
    Outflow,
    Plan,
    Restriction,
    RestrictionCost,
    Result,
    Shortfall,
    Store,
    TakeFloor,
    TradeLimit,
    Unplaced,
    Worth,
    _money,
    _quantity,
    _take_gain,
    floor_owed,
)


def optimise(book: Book) -> Result:
    """Plan the whole book at every level of new commitment and rank the plans.

    Args:
        book: The inflows, outflows, markets, links, stores and restrictions of the horizon.

    Returns:
        The plans, best first (least firm gas short with no recorded penalty, then the
        highest value, then the fewest new commitments), and each restriction's cost.

    Raises:
        ValueError: An input is invalid, the network is larger than the solver takes, or a
            store's own bounds cannot be met.
        NotSolved: The solver ran out of time or stopped without a plan.
    """

    _validate(book)
    run = _Run(book)
    candidates: list[tuple[str, frozenset[str], _Outcome]] = []
    for key, levers in LEVELS:
        if MARKET in levers and not run.has_markets:
            continue
        if CAPACITY in levers and not run.has_bookable:
            continue
        own = run.outcome(levers, skip=None)
        # A level contains every lighter one: its plan is open to it. Where the level's own
        # plan ranks below a lighter level's (the short cash-out price is planned above the
        # dearest bid that gas day, so a heavier level may cover firm gas dearer than the
        # cash-out a lighter one settles), the level keeps the lighter plan, and is then
        # left out as changing nothing.
        for _key, lighter, other in candidates:
            if lighter < levers and _better(other, own):
                own = other
        candidates.append((key, levers, own))
    kept: list[tuple[str, frozenset[str], _Outcome]] = []
    for key, levers, outcome in candidates:
        # A level that changes nothing against a lighter one adds a commitment for nothing.
        if any(lighter < levers and _same(outcome, other) for _key, lighter, other in kept):
            continue
        kept.append((key, levers, outcome))
    ordered = sorted(
        kept,
        key=lambda item: (
            round(item[2].unpenalised_short_mwh, 6),
            -item[2].money.value,
            len(item[1]),
            item[0],
        ),
    )
    best_value = ordered[0][2].money.value
    plans = tuple(
        Plan(
            key=key,
            needs=tuple(sorted(levers)),
            rank=index + 1,
            value=outcome.money.value,
            value_vs_best=_money(outcome.money.value - best_value),
            money=outcome.money,
            actions=outcome.actions,
            shortfalls=outcome.shortfalls,
            unplaced=outcome.unplaced,
            days=outcome.days,
            short_mwh=_quantity(outcome.short_mwh),
            unpenalised_short_mwh=_quantity(outcome.unpenalised_short_mwh),
            unplaced_mwh=_quantity(outcome.unplaced_mwh),
            imbalances=outcome.imbalances,
            imbalance_long_mwh=_quantity(outcome.imbalance_long_mwh),
            imbalance_short_mwh=_quantity(outcome.imbalance_short_mwh),
        )
        for index, (key, levers, outcome) in enumerate(ordered)
    )
    best_levers = ordered[0][1]
    best = ordered[0][2]
    costs = []
    for index, restriction in enumerate(_constraints(book.restrictions)):
        if index >= MAX_COSTED_RESTRICTIONS:
            costs.append(
                RestrictionCost(
                    restriction.restriction_id, restriction.label, restriction.kind, False
                )
            )
            continue
        if not run._restriction_can_bind(restriction, best, best_levers):
            costs.append(
                RestrictionCost(
                    restriction.restriction_id,
                    restriction.label,
                    restriction.kind,
                    True,
                    cost=0.0,
                    short_mwh=0.0,
                )
            )
            continue
        without = run.outcome(best_levers, skip=restriction.restriction_id)
        costs.append(
            RestrictionCost(
                restriction.restriction_id,
                restriction.label,
                restriction.kind,
                True,
                cost=_money(without.money.value - best.money.value),
                short_mwh=_quantity(best.short_mwh - without.short_mwh),
            )
        )
    return Result(
        model=MODEL,
        currency=book.currency,
        days=book.days,
        plans=plans,
        restrictions=tuple(costs),
        not_priced=run.not_priced,
        warnings=run.warnings,
        solver=run.solver,
        solves=run.solves,
    )


def hold_costs(book: Book, key: str, holds: Sequence[Sequence[Hold]]) -> tuple[HoldCost, ...]:
    """What each set of held quantities costs the plan of level ``key``.

    The level is planned as ``optimise`` plans it, then once more per set with the set's
    quantities held and everything else free.

    Args:
        book: The book ``optimise`` planned.
        key: The plan's level (a ``Plan.key``).
        holds: The sets, each costed on its own.

    Returns:
        One ``HoldCost`` per set, in order; under a :func:`deadline` that runs out, one per
        set costed in time (the rest are not computed).

    Raises:
        ValueError: An input is invalid, ``key`` names no level or a hold names no target.
        NotSolved: The level itself could not be solved.
    """

    _validate(book)
    levers = dict(LEVELS).get(key)
    if levers is None:
        raise ValueError(f"no plan level {key!r}")
    for group in holds:
        for hold in group:
            if hold.target not in HOLD_TARGETS:
                raise ValueError(f"a hold's target must be one of {sorted(HOLD_TARGETS)}")
            if not math.isfinite(hold.mwh) or hold.mwh < 0:
                raise ValueError("a held quantity must be a finite number, zero or more")
    run = _Run(book)
    base = run.outcome(levers, skip=None)
    costs = []
    for group in holds:
        try:
            held = run.outcome(levers, skip=None, holds=tuple(group))
        except ValueError:
            costs.append(HoldCost(False))
            continue
        except BudgetSpent:
            # The caller's time is spent: the sets not costed yet are left out of the answer
            # (fewer costs than sets), never given as costing nothing.
            break
        except NotSolved:
            costs.append(HoldCost(True))
            continue
        costs.append(
            HoldCost(
                True,
                cost=max(_money(base.money.value - held.money.value), 0.0),
                short_mwh=_quantity(max(held.short_mwh - base.short_mwh, 0.0)),
                unpenalised_short_mwh=_quantity(
                    max(held.unpenalised_short_mwh - base.unpenalised_short_mwh, 0.0)
                ),
            )
        )
    return tuple(costs)


def nodal_shadow_prices(book: Book, *, key: str | None = None) -> dict[tuple[date, str], float]:
    """Gauge-invariant marginal value (per MWh, in ``book.currency``) at each ``(day, node)``.

    Extracted directly from HiGHS LP mass-balance duals relative to the circulation ``source``
    node, undone for financing discount factors (``Worth``) so prices are in nominal gas-day
    currency/MWh. Requires the HiGHS solver.
    """

    _validate(book)
    if key is None:
        result = optimise(book)
        key = result.best.key
    levers = dict(LEVELS).get(key)
    if levers is None:
        raise ValueError(f"no plan level {key!r}")
    run = _Run(book)
    shadows: dict[tuple[date, str], float] = {}
    for days in run.groups:
        arcs = run._arcs(days, levers, None)
        labels = run._labels(arcs, days)
        ratchets = run._ratchets(days, levers)
        highspy = _highs()
        if highspy is None:
            raise ValueError("nodal shadow prices need the HiGHS solver")
        sorted_arcs = sorted(arcs, key=lambda arc: arc.arc_id)
        if not sorted_arcs:
            continue
        lost = {
            arc.arc_id: run.losses[arc.arc_id] for arc in sorted_arcs if arc.arc_id in run.losses
        }
        warm = _WarmLp(sorted_arcs, lost, labels, highspy, ratchets=ratchets)
        warm.solve(sorted_arcs, labels, update_bounds=False)
        duals = warm.last_row_dual
        source_row = warm.rows.get(("source", None))
        source_dual = duals[source_row] if source_row is not None else 0.0
        for (node_name, kind), row_idx in warm.rows.items():
            if not node_name.startswith("hub:"):
                continue
            # With cash-out labels, "chosen" gas is the marginal tradable gas at the hub.
            if labels is not None and kind != _CHOSEN:
                continue
            if labels is None and kind is not None:
                continue
            _tag, day_text, hub = node_name.split(":", 2)
            day = date.fromisoformat(day_text)
            factor = run.worth.get(day, 1.0) or 1.0
            shadows[(day, hub)] = round((duals[row_idx] - source_dual) / factor, 6)
    return shadows


@dataclass(frozen=True, slots=True)
class _Outcome:
    money: Money
    actions: tuple[Action, ...]
    shortfalls: tuple[Shortfall, ...]
    unplaced: tuple[Unplaced, ...]
    days: tuple[DayPlan, ...]
    short_mwh: float
    unpenalised_short_mwh: float
    unplaced_mwh: float
    imbalances: tuple[Imbalance, ...] = ()
    imbalance_long_mwh: float = 0.0
    imbalance_short_mwh: float = 0.0


def _better(a: _Outcome, b: _Outcome) -> bool:
    """Whether plan ``a`` ranks above plan ``b``: less firm gas short with no recorded
    penalty, or as much and a value higher by more than ``_SAME_VALUE``."""

    if abs(a.unpenalised_short_mwh - b.unpenalised_short_mwh) >= _QUANTITY:
        return a.unpenalised_short_mwh < b.unpenalised_short_mwh
    return a.money.value > b.money.value + _SAME_VALUE


def _same(a: _Outcome, b: _Outcome) -> bool:
    return (
        abs(a.money.value - b.money.value) < _SAME_VALUE
        and abs(a.unpenalised_short_mwh - b.unpenalised_short_mwh) < _QUANTITY
    )


class _Run(_ArcBuilder):
    """The book as arcs, solved per group of gas days and per level, each solve kept once."""

    def __init__(self, book: Book) -> None:
        self.book = book
        self.has_markets = any(m.total_buy_mwh > 0 or m.total_sell_mwh > 0 for m in book.markets)
        self.has_bookable = any(
            link.level == "capacity" and link.capacity_mwh > 0 for link in book.links
        ) or any(store.level == "capacity" and store.maximum_mwh > 0 for store in book.stores)
        # A store carries gas between gas days, and a limit on hub trades or a floor under a
        # contract's takes counts them over several, so every day is one network; without any
        # each gas day stands alone and is solved alone.
        self.groups: tuple[tuple[date, ...], ...] = (
            (book.days,)
            if book.stores or book.limits or book.floors
            else tuple((day,) for day in book.days)
        )
        # Per inflow and gas day, the floor its take counts toward (its place in the book).
        self.floor_at: dict[tuple[str, date], int] = {
            (item.inflow_id, day): index
            for index, item in enumerate(book.floors)
            for day in book.days
            if item.first_day <= day <= item.last_day
        }
        # Per gas day and node, the limit its hub trades count against (its place in the book).
        self.limit_at: dict[tuple[date, str], int] = {
            (day, item.node): index
            for index, item in enumerate(book.limits)
            for day in book.days
            if item.first_day <= day <= item.last_day
        }
        # Per floor whose takes carry a minimum gain, that figure: a MWh one gas day gives up
        # and another takes counts it once. Not where a take under the floor has no schedule
        # and is still a choice: there each scheduled take counts its own moves in full.
        self.floor_gain: dict[int, float] = {}
        for index, floor in enumerate(book.floors):
            under = [
                item
                for item in book.inflows
                if item.inflow_id == floor.inflow_id
                and floor.first_day <= item.day <= floor.last_day
            ]
            gain = max((_take_gain(item) for item in under), default=0.0)
            loose = any(
                item.priced
                and item.scheduled_mwh is None
                and item.maximum_mwh > item.minimum_mwh + _QUANTITY
                for item in under
            )
            if gain > 0 and not loose:
                self.floor_gain[index] = gain
        self.must_serve = _must_serve_price(book)
        # What leaving a MWh unplaced is weighed at: above anything placing it can cost, so
        # gas is left unplaced only where the level has nowhere to put it, and below serving
        # a firm delivery with no recorded penalty, which still comes first.
        self.unplaced_price = self.must_serve / 2.0
        # Per gas day, what its money is worth against the first gas day's.
        self.worth: dict[date, float] = {item.day: item.factor for item in book.worth}
        # Per gas day and node, what a long and a short imbalance settle at, and what the
        # run plans them at.
        self.cash_out = _cash_out_prices(book)
        self.cash_planned = _cash_out_planned(book, self.cash_out)
        # The share of an injection or of gas leaving the stock that is lost on the way.
        self.losses: dict[str, float] = {}
        for store in book.stores:
            for day in book.days:
                for arc_id in (
                    f"inject:{day}:{store.store_id}",
                    f"withdraw:{day}:{store.store_id}",
                ):
                    kept = (
                        store.injection_efficiency
                        if arc_id.startswith("inject")
                        else store.withdrawal_efficiency
                    )
                    if kept < 1.0:
                        self.losses[arc_id] = self.losses[arc_id + _ABOVE] = 1.0 - kept
        # Per target and gas day, the floor and the ceiling the clock leaves it.
        self.bounds: dict[tuple[str, str, date], tuple[float, float]] = {
            (item.target, item.target_id, item.day): (
                item.minimum_mwh,
                math.inf if item.maximum_mwh is None else item.maximum_mwh,
            )
            for item in book.bounds
        }
        self.solver = ""
        self.solves = 0
        self._solved: dict[
            tuple[int, frozenset[str], str | None, frozenset[Hold]], dict[str, float]
        ] = {}
        self._warm_lps: dict[tuple[int, tuple], _WarmLp] = {}
        self.not_priced = tuple(
            sorted(
                {
                    f"inflow {item.label or item.inflow_id}"
                    for item in book.inflows
                    if not item.priced
                }
                | {
                    f"outflow {item.label or item.outflow_id}"
                    for item in book.outflows
                    if not item.priced
                }
                | {
                    f"closing stock {item.label or item.store_id}"
                    for item in book.stores
                    if item.closing_value_per_mwh is None
                }
            )
        )
        warnings = []
        if any(
            item.firm_mwh > 0
            and item.shortfall_cost_per_mwh is None
            and self.cash_out.get((item.day, item.node), (None, None))[1] is None
            for item in book.outflows
        ):
            warnings.append("PENALTY_NOT_RECORDED")
        if len(_constraints(book.restrictions)) > MAX_COSTED_RESTRICTIONS:
            warnings.append("RESTRICTIONS_NOT_ALL_COSTED")
        self.warnings = tuple(warnings)

    # ------------------------------------------------------------------------------ limits

    def _cap(self, target: str, target_id: str, day: date, skip: str | None) -> float:
        cap = math.inf
        for item in self.book.restrictions:
            if (
                item.restriction_id != skip
                and item.target == target
                and item.target_id == target_id
                and item.first_day <= day <= item.last_day
            ):
                cap = min(cap, item.maximum_mwh)
        return cap

    def _take(self, item: Inflow, skip: str | None) -> tuple[float, float, float]:
        """An inflow's least take that gas day, the take it is held at (its schedule inside
        what the gas day can still carry; its least where it has none) and its most."""

        upper = min(item.maximum_mwh, self._cap("inflow", item.inflow_id, item.day, skip))
        lower = min(item.minimum_mwh if item.priced else item.maximum_mwh, upper)
        if item.priced and item.scheduled_mwh is not None:
            return lower, min(max(item.scheduled_mwh, lower), upper), upper
        return lower, lower, upper

    def _flowed(self, store: Store, target: str, day: date) -> float:
        """What has already gone into (``injection``) or come out of (``withdrawal``) a store
        that gas day, at the hub: no choice any more."""

        floor, most = self.bounds.get((target, store.store_id, day), (0.0, math.inf))
        limit = store.injection_limit_mwh if target == "injection" else store.withdrawal_limit_mwh
        return max(min(floor, most, limit), 0.0)

    def _stock_kept(self, store: Store, days: Sequence[date]) -> float:
        """The stock a store ends the gas days with where no choice moves it: what it opened
        with and what has already flowed, inside what it may end with."""

        stock = store.opening_mwh + sum(
            self._flowed(store, "injection", day) * store.injection_efficiency
            - self._flowed(store, "withdrawal", day) / store.withdrawal_efficiency
            for day in days
        )
        return min(max(stock, store.closing_minimum_mwh), store.maximum_mwh)

    def _touches(self, restriction_id: str | None, days: tuple[date, ...]) -> bool:
        if restriction_id is None:
            return False
        return any(
            item.restriction_id == restriction_id
            and item.first_day <= days[-1]
            and item.last_day >= days[0]
            for item in self.book.restrictions
        )

    def _restriction_can_bind(
        self, restriction: Restriction, outcome: _Outcome, levers: frozenset[str]
    ) -> bool:
        """Conservative LP slack check: False only if relaxing ``restriction`` cannot change it."""

        tol = 1e-4
        rid = restriction.restriction_id
        if restriction.target == "link":
            flows = {(dp.day, link_id): qty for dp in outcome.days for link_id, qty in dp.flows}
            for item in self.book.links:
                if item.link_id != restriction.target_id:
                    continue
                if not (restriction.first_day <= item.day <= restriction.last_day):
                    continue
                if item.level == "capacity" and CAPACITY not in levers:
                    continue
                cap_with = min(item.capacity_mwh, self._cap("link", item.link_id, item.day, None))
                cap_without = min(item.capacity_mwh, self._cap("link", item.link_id, item.day, rid))
                if cap_with >= cap_without - _QUANTITY:
                    continue
                floor = self.bounds.get(("link", item.link_id, item.day), (0.0, math.inf))[0]
                if floor >= cap_with - tol:
                    return True
                if flows.get((item.day, item.link_id), 0.0) >= cap_with - tol:
                    return True
            return False

        if restriction.target == "outflow":
            deliveries = {
                (dp.day, outflow_id): qty
                for dp in outcome.days
                for outflow_id, qty in dp.deliveries
            }
            for item in self.book.outflows:
                if item.outflow_id != restriction.target_id:
                    continue
                if not (restriction.first_day <= item.day <= restriction.last_day):
                    continue
                cap_with = min(
                    item.maximum_mwh, self._cap("outflow", item.outflow_id, item.day, None)
                )
                cap_without = min(
                    item.maximum_mwh, self._cap("outflow", item.outflow_id, item.day, rid)
                )
                if cap_with >= cap_without - _QUANTITY:
                    continue
                if item.firm_mwh > cap_with + _QUANTITY:
                    return True
                if deliveries.get((item.day, item.outflow_id), 0.0) >= cap_with - tol:
                    return True
            return False

        if restriction.target == "inflow":
            takes = {(dp.day, inflow_id): qty for dp in outcome.days for inflow_id, qty in dp.takes}
            for item in self.book.inflows:
                if item.inflow_id != restriction.target_id:
                    continue
                if not (restriction.first_day <= item.day <= restriction.last_day):
                    continue
                cap_with = min(
                    item.maximum_mwh, self._cap("inflow", item.inflow_id, item.day, None)
                )
                cap_without = min(
                    item.maximum_mwh, self._cap("inflow", item.inflow_id, item.day, rid)
                )
                if cap_with >= cap_without - _QUANTITY:
                    continue
                under = self.floor_at.get((item.inflow_id, item.day))
                if under is not None and self.book.floors[under].outage_relieves:
                    return True
                if not item.priced:
                    return True
                if item.minimum_mwh >= cap_with - tol:
                    return True
                if item.scheduled_mwh is not None and item.scheduled_mwh >= cap_with - tol:
                    return True
                if takes.get((item.day, item.inflow_id), 0.0) >= cap_with - tol:
                    return True
            return False

        return True

    # ------------------------------------------------------------------------------- solve

    def _ratchets(
        self, days: tuple[date, ...], levers: frozenset[str]
    ) -> tuple[tuple[str, str, date, float, float, float], ...]:
        """Piecewise-linear ratchet inequalities ``move * scale - slope * held <= intercept``."""

        rows: list[tuple[str, str, date, float, float, float]] = []
        for store in self.book.stores:
            if store.level == "capacity" and CAPACITY not in levers:
                continue
            segs = store.ratchet_segments
            if len(segs) < 2:
                continue
            for seg_idx in range(len(segs) - 1):
                a, b = segs[seg_idx], segs[seg_idx + 1]
                span = b.inventory_mwh - a.inventory_mwh
                slope_u = (b.max_injection_mwh - a.max_injection_mwh) / span
                intercept_u = a.max_injection_mwh - slope_u * a.inventory_mwh
                slope_w = (b.max_withdrawal_mwh - a.max_withdrawal_mwh) / span
                intercept_w = a.max_withdrawal_mwh - slope_w * a.inventory_mwh
                for day in days:
                    if store.injection_limit_mwh > 0:
                        rows.append(("inject", store.store_id, day, slope_u, intercept_u, 1.0))
                    if store.withdrawal_limit_mwh > 0:
                        rows.append(
                            (
                                "withdraw",
                                store.store_id,
                                day,
                                slope_w,
                                intercept_w,
                                store.withdrawal_efficiency,
                            )
                        )
        return tuple(rows)

    def _flows(
        self,
        index: int,
        levers: frozenset[str],
        skip: str | None,
        holds: tuple[Hold, ...] = (),
    ) -> dict[str, float]:
        days = self.groups[index]
        # A restriction or a hold outside these gas days cannot change them: reuse the solve.
        within = frozenset(hold for hold in holds if days[0] <= hold.day <= days[-1])
        key = (index, levers, skip if self._touches(skip, days) else None, within)
        if key not in self._solved:
            arcs = self._arcs(days, levers, key[2], within)
            flows, self.solver = _solve(
                arcs,
                self.losses,
                self._labels(arcs, days),
                ratchets=self._ratchets(days, levers),
                warm_cache=self._warm_lps,
                warm_group=index,
            )
            self.solves += 1
            self._solved[key] = flows
        return self._solved[key]

    def _labels(self, arcs: list[Arc], days: tuple[date, ...]) -> _Labels | None:
        """Which gas each arc may carry, where gas may be left long at cash-out.

        Gas is told apart by why the book has it: ``forced`` gas arrives whatever is decided
        (an inflow's least take, what a floor's takes must add up to, a store's opening
        stock) and has not yet stood at a hub on a gas day with a long price; ``cashable`` is
        forced gas standing at such a hub that gas day, or moved on from it over a route the
        same gas day; ``chosen`` is everything else (gas bought, taken above the least, or
        kept). Every arc carries the three together inside its own bounds; only cashable gas
        may be left long. Forced gas keeps its kind through a store at a node with no long
        price that gas day (a cargo's tank at its terminal, where gas waits for send-out),
        and is left long where it is sent out; gas kept in a store on a gas day its node
        could have left it long, or carried there after standing where it could, is chosen:
        the book does not keep gas to leave it long on a better gas day. ``None`` where no
        long price is given: the labels then change nothing and the network is solved as one.
        """

        if not any(arc.arc_id.startswith("cashlong:") for arc in arcs):
            return None
        priced = {
            _hub(day, node)
            for (day, node), (long_price, _short) in self.cash_out.items()
            if long_price is not None
        }
        # Per store's gas-day node, whether its node has a long price that gas day.
        kept_where_priced = {
            f"before:{store.store_id}:{index}": _hub(day, store.node) in priced
            for store in self.book.stores
            for index, day in enumerate(days)
        }
        return _Labels(priced, kept_where_priced, _forced(arcs))

    def _held(self, arcs: list[Arc], holds: Iterable[Hold]) -> list[Arc]:
        """``arcs`` with each held quantity fixed (inside what its arc can carry)."""

        efficiency = {store.store_id: store.withdrawal_efficiency for store in self.book.stores}
        wanted: dict[str, float] = {}
        # Quantities that may run over two arcs: up to a schedule or a floor, then above it.
        split: dict[str, float] = {}
        # What has already flowed: a hold never sets a quantity below its floor.
        least: dict[str, float] = {}
        for hold in holds:
            floor = self.bounds.get((hold.target, hold.target_id, hold.day), (0.0, 0.0))[0]
            if hold.target in ("buy", "sell"):
                wanted[f"{hold.target}:{hold.day}:{hold.target_id}"] = hold.mwh
            elif hold.target == "link":
                split[f"link:{hold.day}:{hold.target_id}"] = hold.mwh
                least[f"link:{hold.day}:{hold.target_id}"] = floor
            elif hold.target == "injection":
                split[f"inject:{hold.day}:{hold.target_id}"] = hold.mwh
                least[f"inject:{hold.day}:{hold.target_id}"] = floor
            elif hold.target == "withdrawal":
                # The arc carries what leaves the stock.
                kept = efficiency.get(hold.target_id, 1.0)
                split[f"withdraw:{hold.day}:{hold.target_id}"] = hold.mwh / kept
                least[f"withdraw:{hold.day}:{hold.target_id}"] = floor / kept
            elif hold.target == "stock":
                wanted[f"stock:{hold.day}:{hold.target_id}"] = hold.mwh
            elif hold.target == "inflow":
                split[f"in:{hold.day}:{hold.target_id}"] = hold.mwh
        by_id = {arc.arc_id: arc for arc in arcs}
        # Multi-tranche market holds: distribute held quantity across best-priced tranches.
        for hold in holds:
            if hold.target not in ("buy", "sell"):
                continue
            prefix = f"{hold.target}:{hold.day}:{hold.target_id}#t"
            tranches = sorted(
                (arc for arc in arcs if arc.arc_id.startswith(prefix)),
                key=lambda a: int(a.arc_id.rsplit("#t", 1)[1]),
            )
            if not tranches:
                continue
            wanted.pop(f"{hold.target}:{hold.day}:{hold.target_id}", None)
            rem = hold.mwh
            for tr_arc in tranches:
                take = min(max(rem, 0.0), tr_arc.upper)
                wanted[tr_arc.arc_id] = take
                rem -= take
        for arc_id, mwh in split.items():
            base, above = by_id.get(arc_id), by_id.get(arc_id + _ABOVE)
            if base is None:
                continue
            most = base.upper + (above.upper if above is not None else 0.0)
            take = min(max(mwh, base.lower, least.get(arc_id, 0.0)), most)
            wanted[arc_id] = min(take, base.upper)
            if above is not None:
                wanted[arc_id + _ABOVE] = take - min(take, base.upper)
        fixed = []
        for arc in arcs:
            if arc.arc_id in wanted:
                value = min(max(wanted[arc.arc_id], arc.lower), arc.upper)
                arc = Arc(arc.arc_id, arc.source, arc.target, value, value, arc.cost)
            fixed.append(arc)
        return fixed

    def _bounded(
        self, arc: Arc, target: str, target_id: str, day: date, scale: float = 1.0
    ) -> list[Arc]:
        """``arc`` inside the bound the clock leaves its target that gas day.

        The floor is the arc itself, worth more than anything else the gas could do (a firm
        delivery included: the gas has moved), so it is carried first; what may flow above
        it is a second arc at the arc's own cost.
        ``scale`` turns the bound's MWh at the hub into the arc's (a withdrawal's arc carries
        what leaves the stock).
        """

        found = self.bounds.get((target, target_id, day))
        if found is None:
            return [arc]
        upper = min(arc.upper, found[1] * scale)
        if upper <= _QUANTITY:
            return []
        floor = min(found[0] * scale, upper)
        if floor <= _QUANTITY:
            return [Arc(arc.arc_id, arc.source, arc.target, arc.lower, upper, arc.cost)]
        reward = 2.0 * self.must_serve
        arcs = [Arc(arc.arc_id, arc.source, arc.target, 0.0, floor, arc.cost - reward)]
        if upper - floor > _QUANTITY:
            arcs.append(
                Arc(arc.arc_id + _ABOVE, arc.source, arc.target, 0.0, upper - floor, arc.cost)
            )
        return arcs

    # ----------------------------------------------------------------------------- outcome

    def outcome(
        self, levers: frozenset[str], *, skip: str | None, holds: tuple[Hold, ...] = ()
    ) -> _Outcome:
        book = self.book
        flows: dict[str, float] = {}
        for index in range(len(self.groups)):
            flows.update(self._flows(index, levers, skip, holds))

        def flow(arc_id: str) -> float:
            value = flows.get(arc_id, 0.0)
            return value if value > _QUANTITY else 0.0

        # The share of a gas day's money the wait for its payment takes, and what the waits
        # come to over the plan: money received later counts for, money paid later against.
        late = {day: 1.0 - factor for day, factor in self.worth.items()}
        financing = 0.0
        # What the minimum gain comes to on the flexibility used, and per floor what its gas
        # days take together above (below) what they are held at.
        gain_used = 0.0
        off_floor: dict[int, float] = {}
        plans = {day: _DayLists() for day in book.days}
        delivered = supply = transport = capacity = 0.0
        bought = sold = fees = storage = closing = penalties = 0.0
        short_total = short_unpenalised = 0.0
        short_rows: list[tuple[str, str, date, float, float | None]] = []
        action_rows: list[tuple[str, str, str, date, float, float]] = []
        for item in sorted(book.inflows, key=lambda x: (x.day, x.inflow_id)):
            taken = flow(_inflow_arc(item)) + flow(_inflow_arc(item) + _ABOVE)
            if taken:
                plans[item.day].takes.append((item.inflow_id, _quantity(taken)))
                if item.priced:
                    supply += taken * item.cost_per_mwh
                    financing -= taken * item.cost_per_mwh * late.get(item.day, 0.0)
            under = self.floor_at.get((item.inflow_id, item.day))
            shared = under in self.floor_gain
            if shared or _take_gain(item):
                off = taken - self._take(item, skip)[1]
                if shared:
                    off_floor[under] = off_floor.get(under, 0.0) + off
                if abs(off) > _QUANTITY:
                    gain_used += abs(off) * _take_gain(item) / (2.0 if shared else 1.0)
        for under, off in sorted(off_floor.items()):
            if abs(off) > _QUANTITY:
                gain_used += abs(off) * self.floor_gain[under] / 2.0
        for item in sorted(book.outflows, key=lambda x: (x.day, x.outflow_id)):
            cap = self._cap("outflow", item.outflow_id, item.day, skip)
            firm = min(item.firm_mwh, item.maximum_mwh, cap)
            served_firm = flow(_outflow_arc(item, "firm"))
            served = served_firm + flow(_outflow_arc(item, "flex"))
            if served:
                plans[item.day].deliveries.append((item.outflow_id, _quantity(served)))
                if item.priced:
                    delivered += served * item.value_per_mwh
                    financing += served * item.value_per_mwh * late.get(item.day, 0.0)
            # A restriction on the outflow itself lowers what is owed that day: what is
            # short is measured against what can be taken, not the contract's full quantity.
            short = firm - served_firm
            if short > _QUANTITY:
                short_total += short
                if item.shortfall_cost_per_mwh is None:
                    short_unpenalised += short
                else:
                    penalties += short * item.shortfall_cost_per_mwh
                    financing -= short * item.shortfall_cost_per_mwh * late.get(item.day, 0.0)
                short_rows.append(
                    (
                        item.outflow_id,
                        item.label or item.outflow_id,
                        item.day,
                        short,
                        item.shortfall_cost_per_mwh,
                    )
                )
        for item in sorted(book.markets, key=lambda x: (x.day, x.node)):
            if item.ask_tranches:
                buy = 0.0
                buy_money = 0.0
                for t_idx, tr in enumerate(item.ask_tranches):
                    q = flow(f"buy:{item.day}:{item.node}#t{t_idx}")
                    if q:
                        buy += q
                        buy_money += q * tr.price
                buy_price = buy_money / buy if buy > 0.0 else item.ask
            else:
                buy = flow(f"buy:{item.day}:{item.node}")
                buy_money = buy * item.ask
                buy_price = item.ask
            if item.bid_tranches:
                sell = 0.0
                sell_money = 0.0
                for t_idx, tr in enumerate(item.bid_tranches):
                    q = flow(f"sell:{item.day}:{item.node}#t{t_idx}")
                    if q:
                        sell += q
                        sell_money += q * tr.price
                sell_price = sell_money / sell if sell > 0.0 else item.bid
            else:
                sell = flow(f"sell:{item.day}:{item.node}")
                sell_money = sell * item.bid
                sell_price = item.bid
            label = item.label or item.node
            financing += (
                (sell_money - sell * item.fee_per_mwh) - (buy_money + buy * item.fee_per_mwh)
            ) * late.get(item.day, 0.0)
            if buy:
                plans[item.day].buys.append((item.node, _quantity(buy)))
                bought += buy_money
                fees += buy * item.fee_per_mwh
                action_rows.append(("buy", item.node, label, item.day, buy, buy_price))
            if sell:
                plans[item.day].sells.append((item.node, _quantity(sell)))
                sold += sell_money
                fees += sell * item.fee_per_mwh
                action_rows.append(("sell", item.node, label, item.day, sell, sell_price))
        for item in sorted(book.links, key=lambda x: (x.day, x.link_id)):
            moved = flow(_link_arc(item)) + flow(_link_arc(item) + _ABOVE)
            if not moved:
                continue
            plans[item.day].flows.append((item.link_id, _quantity(moved)))
            financing -= moved * item.cost_per_mwh * late.get(item.day, 0.0)
            if item.level == "capacity":
                capacity += moved * item.cost_per_mwh
                action_rows.append(
                    (
                        "book_capacity",
                        item.link_id,
                        item.label or item.link_id,
                        item.day,
                        moved,
                        item.cost_per_mwh,
                    )
                )
            else:
                transport += moved * item.cost_per_mwh
        held_rows: list[tuple[str, str, date, float, float]] = []
        for store in sorted(book.stores, key=lambda x: x.store_id):
            if store.level == "capacity" and CAPACITY not in levers:
                continue
            through = 0.0
            for day in book.days:
                injected = flow(f"inject:{day}:{store.store_id}") + flow(
                    f"inject:{day}:{store.store_id}{_ABOVE}"
                )
                withdrawn = (
                    flow(f"withdraw:{day}:{store.store_id}")
                    + flow(f"withdraw:{day}:{store.store_id}{_ABOVE}")
                ) * store.withdrawal_efficiency
                if injected:
                    plans[day].injections.append((store.store_id, _quantity(injected)))
                if withdrawn:
                    plans[day].withdrawals.append((store.store_id, _quantity(withdrawn)))
                through += max(injected - self._flowed(store, "injection", day), 0.0)
                through += max(withdrawn - self._flowed(store, "withdrawal", day), 0.0)
                kept = flow(f"stock:{day}:{store.store_id}")
                plans[day].stock.append((store.store_id, _quantity(kept)))
                moved = (
                    injected * store.injection_cost_per_mwh
                    + withdrawn * store.withdrawal_cost_per_mwh
                    + kept * store.holding_cost_per_mwh
                )
                financing -= moved * late.get(day, 0.0)
                if store.level == "capacity":
                    capacity += moved
                    if kept:
                        held_rows.append(
                            (
                                store.store_id,
                                store.label or store.store_id,
                                day,
                                kept,
                                store.holding_cost_per_mwh,
                            )
                        )
                else:
                    storage += moved
            closed = flows.get(f"close:{store.store_id}", 0.0) + flows.get(
                f"close:{store.store_id}{_ABOVE}", 0.0
            )
            if store.minimum_gain_per_mwh:
                through += abs(closed - self._stock_kept(store, book.days))
                if through > _QUANTITY:
                    gain_used += through * store.minimum_gain_per_mwh / 2.0
            if store.closing_value_per_mwh is not None:
                ending = closed * store.closing_value_per_mwh
                closing += ending
                financing += ending * late.get(book.days[-1] + timedelta(days=1), 0.0)
        unplaced_rows: list[tuple[str, date, float]] = []
        unplaced_total = 0.0
        for arc_id, value in sorted(flows.items()):
            if arc_id.startswith("unplaced:") and value > _QUANTITY:
                _tag, day_text, node = arc_id.split(":", 2)
                day = date.fromisoformat(day_text)
                plans[day].unplaced.append((node, _quantity(value)))
                unplaced_rows.append((node, day, value))
                unplaced_total += value
        imbalance_rows: list[tuple[str, str, date, float, float]] = []
        received = paid = long_total = short_cashed = 0.0
        for (day, node), (long_price, short_price) in sorted(self.cash_out.items()):
            left = flow(f"cashlong:{day}:{node}") if long_price is not None else 0.0
            owed = flow(f"cashshort:{day}:{node}") if short_price is not None else 0.0
            if left:
                plans[day].imbalance.append((node, _quantity(left)))
                imbalance_rows.append((node, "long", day, left, long_price))
                received += left * long_price
                financing += left * long_price * late.get(day, 0.0)
                long_total += left
            if owed:
                plans[day].imbalance.append((node, -_quantity(owed)))
                imbalance_rows.append((node, "short", day, owed, short_price))
                paid += owed * short_price
                financing -= owed * short_price * late.get(day, 0.0)
                short_cashed += owed
        money = Money(
            delivered=_money(delivered),
            sold_at_hubs=_money(sold),
            closing_stock=_money(closing),
            supply=_money(supply),
            transport=_money(transport),
            new_capacity=_money(capacity),
            bought_at_hubs=_money(bought),
            trade_fees=_money(fees),
            storage=_money(storage),
            penalties=_money(penalties),
            cash_out_received=_money(received),
            cash_out_paid=_money(paid),
            financing=_money(financing),
            minimum_gain=_money(gain_used),
        )
        return _Outcome(
            money=money,
            actions=_ordered((*_actions(action_rows), *_storage_actions(held_rows))),
            shortfalls=_shortfalls(short_rows),
            unplaced=_unplaced(unplaced_rows),
            days=tuple(plans[day].freeze(day) for day in book.days),
            short_mwh=short_total,
            unpenalised_short_mwh=short_unpenalised,
            unplaced_mwh=unplaced_total,
            imbalances=_imbalances(imbalance_rows),
            imbalance_long_mwh=long_total,
            imbalance_short_mwh=short_cashed,
        )


__all__ = [
    "Action",
    "BOUND_TARGETS",
    "Book",
    "Bound",
    "BudgetSpent",
    "CAPACITY",
    "CashOut",
    "DayPlan",
    "HOLD_TARGETS",
    "Hold",
    "HoldCost",
    "INFLOW_KINDS",
    "Imbalance",
    "Inflow",
    "LEVELS",
    "LP_SOLVER",
    "Level",
    "Link",
    "MARKET",
    "MAX_COSTED_RESTRICTIONS",
    "MAX_LP_ARCS",
    "MODEL",
    "Market",
    "MarketTranche",
    "Money",
    "NotSolved",
    "OUTFLOW_KINDS",
    "Outflow",
    "Plan",
    "RESTRICTION_TARGETS",
    "Restriction",
    "RestrictionCost",
    "Result",
    "Shortfall",
    "Store",
    "TIME_LIMIT_SECONDS",
    "TakeFloor",
    "TradeLimit",
    "Unplaced",
    "Worth",
    "deadline",
    "floor_owed",
    "hold_costs",
    "nodal_shadow_prices",
    "optimise",
    "result_dict",
    "time_left",
]
