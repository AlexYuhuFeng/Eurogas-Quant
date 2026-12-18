"""The whole-book model's inputs, results and constants (see ``whole_book``)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Literal

from .storage import StorageRatchetSegment

MODEL = "whole-book/1"


#: New commitments a plan may need, lightest first.
MARKET, CAPACITY = "market", "capacity"


#: The plan levels, in the order they are tried: what each adds to what the book holds.
LEVELS: tuple[tuple[str, frozenset[str]], ...] = (
    ("held", frozenset()),
    ("trade", frozenset({MARKET})),
    ("book", frozenset({CAPACITY})),
    ("trade_and_book", frozenset({MARKET, CAPACITY})),
)


#: A cash-out price given as good as the hub's quote or better is planned this much worse
#: than the quote (money per MWh): being out of balance never beats trading at the hub.
_CASH_OUT_STEP = 0.01


INFLOW_KINDS = frozenset({"contract", "pipeline", "lng", "purchase", "storage"})


OUTFLOW_KINDS = frozenset({"obligation", "sale", "storage"})


RESTRICTION_TARGETS = frozenset({"inflow", "outflow", "link"})


BOUND_TARGETS = frozenset({"link", "injection", "withdrawal"})


HOLD_TARGETS = frozenset({"buy", "sell", "inflow", "link", "injection", "withdrawal", "stock"})


#: A new commitment has to pay: it is not taken to break even (money per MWh, never reported).
_COMMITMENT_BIAS = 1e-6


#: A take moved off its schedule has to pay too, by less than a new commitment does.
_SCHEDULE_BIAS = _COMMITMENT_BIAS / 2


#: How much more a move off the schedule has to pay on the nearest gas day than on the last,
#: under a floor (a share of the schedule bias; the whole stays below a new commitment's).
_NEARER_FIRST = 0.8


#: While the least gas left unplaced is found, what a MWh lost in a store weighs against
#: one left unplaced: a little more, so gas is never lost to keep it from being unplaced.
_LOST = 1.001


#: Two plans whose value differs by less than this are the same plan for ranking.
_SAME_VALUE = 0.005


_QUANTITY = 1e-6


#: The arc that carries a quantity above its floor (a bound's) or above its schedule (a take's).
_ABOVE = "+"


#: How many restrictions are costed one by one; the rest are named as not costed.
MAX_COSTED_RESTRICTIONS = 8


#: The largest network one linear programme takes, and how long it may run.
MAX_LP_ARCS = 200_000


LP_SOLVER = "highs-lp"


Level = Literal["held", "capacity"]


@dataclass(frozen=True, slots=True)
class Inflow:
    """Gas the book receives at ``node`` on ``day``.

    ``minimum_mwh`` arrives whatever is decided (a take-or-pay floor, a cargo's send-out, a
    purchase); the rest up to ``maximum_mwh`` is the book's choice. An inflow whose cost is
    not known (``priced`` false) is taken as scheduled, in full, and left out of the money.
    ``scheduled_mwh`` is the take nominated now, where the take is a choice (a contract's
    swing): a different take has to pay, so a plan that gains nothing leaves it there.
    ``minimum_gain_per_mwh`` is what a MWh off that schedule has to earn first (it counts for
    nothing on a take with no schedule); under a floor a MWh one gas day gives up and another
    takes counts it once, and every take under the floor carries the same figure.
    """

    inflow_id: str
    kind: str
    node: str
    day: date
    maximum_mwh: float
    minimum_mwh: float = 0.0
    cost_per_mwh: float = 0.0
    priced: bool = True
    label: str = ""
    book_id: str = ""
    scheduled_mwh: float | None = None
    minimum_gain_per_mwh: float = 0.0


@dataclass(frozen=True, slots=True)
class Outflow:
    """Gas the book delivers at ``node`` on ``day``.

    ``firm_mwh`` must be delivered: each MWh short costs ``shortfall_cost_per_mwh``, or, when
    that is ``None`` (no penalty recorded), is served ahead of every other use and reported
    with no amount. The rest up to ``maximum_mwh`` is delivered when it pays. An outflow
    whose price is not known (``priced`` false) delivers its firm part only, with no revenue.
    """

    outflow_id: str
    kind: str
    node: str
    day: date
    maximum_mwh: float
    firm_mwh: float = 0.0
    value_per_mwh: float = 0.0
    shortfall_cost_per_mwh: float | None = None
    priced: bool = True
    label: str = ""
    book_id: str = ""


@dataclass(frozen=True, slots=True)
class MarketTranche:
    """One price/volume level on a hub orderbook ladder (for multi-tranche slippage)."""

    price: float
    volume_mwh: float


@dataclass(frozen=True, slots=True)
class Market:
    """A hub the desk can trade at on ``day``: sell at ``bid``, buy at ``ask``, each side to
    its limit (zero closes that side).

    ``fee_per_mwh`` is what trading one MWh costs on either side (exchange, clearing and
    broker fees): a purchase costs the ask plus the fee, a sale brings the bid less the fee.
    Optional ``bid_tranches`` (descending price) and ``ask_tranches`` (ascending price) model
    piecewise-linear orderbook depth slippage when L2 ladder depth is recorded; when omitted,
    the single flat ``bid``/``ask`` up to ``max_sell_mwh``/``max_buy_mwh`` applies.
    """

    node: str
    day: date
    bid: float
    ask: float
    max_buy_mwh: float
    max_sell_mwh: float
    label: str = ""
    fee_per_mwh: float = 0.0
    bid_tranches: tuple[MarketTranche, ...] = ()
    ask_tranches: tuple[MarketTranche, ...] = ()

    @property
    def buy_cost(self) -> float:
        """What one MWh bought at top-of-book costs: the ask and the fee to trade."""

        top = self.ask_tranches[0].price if self.ask_tranches else self.ask
        return top + self.fee_per_mwh

    @property
    def sell_value(self) -> float:
        """What one MWh sold at top-of-book brings: the bid less the fee to trade."""

        top = self.bid_tranches[0].price if self.bid_tranches else self.bid
        return top - self.fee_per_mwh

    @property
    def total_buy_mwh(self) -> float:
        if self.ask_tranches:
            return sum(tr.volume_mwh for tr in self.ask_tranches)
        return self.max_buy_mwh

    @property
    def total_sell_mwh(self) -> float:
        if self.bid_tranches:
            return sum(tr.volume_mwh for tr in self.bid_tranches)
        return self.max_sell_mwh

    @property
    def worst_buy_cost(self) -> float:
        worst = self.ask_tranches[-1].price if self.ask_tranches else self.ask
        return worst + self.fee_per_mwh

    @property
    def worst_sell_value(self) -> float:
        worst = self.bid_tranches[-1].price if self.bid_tranches else self.bid
        return worst - self.fee_per_mwh


@dataclass(frozen=True, slots=True)
class CashOut:
    """What the system operator settles an imbalance at ``node`` on ``day`` at, per MWh.

    Gas left long is paid ``long_price``; firm gas the book is short of is delivered all the
    same and the book pays ``short_price``. ``None`` leaves that side as it is without a
    cash-out: gas left long is not valued, and a firm delivery with no recorded penalty is
    served ahead of everything else. Where the hub is quoted that gas day, an imbalance is
    planned worse than the quote after its fee to trade (long under the bid, short over the
    ask).
    """

    node: str
    day: date
    long_price: float | None = None
    short_price: float | None = None
    label: str = ""


@dataclass(frozen=True, slots=True)
class Link:
    """Transport from ``source`` to ``target`` on ``day``.

    ``level`` says what moving gas over it takes: ``held`` capacity is the book's already
    (``cost_per_mwh`` is what flowing costs a holder); ``capacity`` has to be booked first
    (``cost_per_mwh`` then includes the booking).
    """

    link_id: str
    source: str
    target: str
    day: date
    capacity_mwh: float
    cost_per_mwh: float = 0.0
    level: Level = "held"
    label: str = ""


@dataclass(frozen=True, slots=True)
class Store:
    """Storage the book holds at ``node`` over the whole horizon.

    Injection and withdrawal are measured at the hub, as nominated: of each MWh injected
    ``injection_efficiency`` reaches the stock, and a MWh withdrawn takes
    ``1 / withdrawal_efficiency`` out of it. The limits and the costs are per MWh at the hub.
    ``closing_value_per_mwh`` is what a MWh left at the end of the horizon is worth; ``None``
    leaves the closing stock out of the money (it is still reported).

    ``stock_limits`` names the gas days at whose end the store may hold less than
    ``maximum_mwh`` (a storage right that declines, or one that covers some gas days only).
    ``holding_cost_per_mwh`` is charged on what is held at the end of each gas day. A store of
    level ``capacity`` is storage on offer: it is part of a plan only at a level that books
    capacity, starts and ends empty, and what it holds is a ``book_storage`` action.
    ``minimum_gain_per_mwh`` is what a MWh through the store has to earn first: one put in and
    kept, one taken out of the stock the gas days opened with, or one put in and taken out
    again within them counts it once. Gas that has already flowed (a bound's least) counts
    nothing.
    """

    store_id: str
    node: str
    opening_mwh: float
    maximum_mwh: float
    injection_limit_mwh: float
    withdrawal_limit_mwh: float
    minimum_mwh: float = 0.0
    injection_cost_per_mwh: float = 0.0
    withdrawal_cost_per_mwh: float = 0.0
    closing_minimum_mwh: float = 0.0
    closing_value_per_mwh: float | None = None
    label: str = ""
    injection_efficiency: float = 1.0
    withdrawal_efficiency: float = 1.0
    stock_limits: tuple[tuple[date, float], ...] = ()
    holding_cost_per_mwh: float = 0.0
    level: Level = "held"
    minimum_gain_per_mwh: float = 0.0
    ratchet_segments: tuple[StorageRatchetSegment, ...] = ()

    def limit(self, day: date) -> float:
        """The most the store may hold at the end of ``day``."""

        for named, most in self.stock_limits:
            if named == day:
                return min(most, self.maximum_mwh)
        return self.maximum_mwh


@dataclass(frozen=True, slots=True)
class Bound:
    """What a quantity can still be on ``day``: at least ``minimum_mwh``, the gas that has
    already flowed, and at most ``maximum_mwh`` (``None``: whatever its target carries).

    ``target`` is a ``link``'s flow or a store's ``injection`` or ``withdrawal`` (at the hub,
    as nominated). The floor is gas that moved whatever is decided now: a plan carries it
    before anything else is weighed, a firm delivery included, wherever the book has the
    gas or can get it, and no plan fails for it (a book with no gas for it at any price
    shows the flow below it).
    """

    target: str
    target_id: str
    day: date
    minimum_mwh: float = 0.0
    maximum_mwh: float | None = None


@dataclass(frozen=True, slots=True)
class TradeLimit:
    """The room for hub trades at ``node`` from ``first_day`` to ``last_day`` inclusive.

    Over those gas days what a plan buys there less what it sells is at most
    ``most_bought_mwh``, and what it sells less what it buys at most ``most_sold_mwh``
    (``None``: that side is not held). A side at zero still lets a plan trade both ways,
    as long as the two net off within the limit's days.
    """

    node: str
    first_day: date
    last_day: date
    most_bought_mwh: float | None = None
    most_sold_mwh: float | None = None
    label: str = ""


@dataclass(frozen=True, slots=True)
class TakeFloor:
    """The least the takes of inflow ``inflow_id`` add up to from ``first_day`` to ``last_day``.

    ``per_day_mwh`` for each of those gas days the inflow is in the book, and ``carried_mwh``
    on top: what the gas days before the book left to make up (negative where they ran
    ahead). How the total is spread over the gas days is the book's choice, within each gas
    day's own least and most. With ``outage_relieves`` (force majeure) a gas day whose take a
    restriction caps below its share owes only what the cap leaves, and no other gas day has
    to make that up. Where the gas days cannot carry the total (a take that is no longer a
    choice) the floor is what they can carry: it never leaves a plan unsolved. A floor whose
    inflow is on no gas day of its span holds nothing.
    """

    inflow_id: str
    first_day: date
    last_day: date
    per_day_mwh: float
    carried_mwh: float = 0.0
    outage_relieves: bool = False
    label: str = ""


@dataclass(frozen=True, slots=True)
class Worth:
    """What money settled for a gas day is worth against money settled for the first.

    A gas day paid later than the first is worth less by what money costs over the wait
    (``factor`` below 1; above 1 where waiting pays). ``day`` is a gas day of the book, or
    the day after the last: the gas day stock left at the end is valued for. A gas day with
    no entry counts in full.
    """

    day: date
    factor: float


@dataclass(frozen=True, slots=True)
class Restriction:
    """A changed constraint: ``target_id`` (an inflow, outflow or link) can carry at most
    ``maximum_mwh`` a day from ``first_day`` to ``last_day`` inclusive.

    Parts of one constraint (an outage that caps a route on some days and a supply on
    others) carry the same ``restriction_id`` and are costed together.
    """

    restriction_id: str
    target: str
    target_id: str
    first_day: date
    last_day: date
    maximum_mwh: float
    kind: str = "outage"
    label: str = ""
    reference: str = ""


@dataclass(frozen=True, slots=True)
class Book:
    """Everything one run reads. ``days`` are consecutive gas days, in order."""

    currency: str
    days: tuple[date, ...]
    inflows: tuple[Inflow, ...] = ()
    outflows: tuple[Outflow, ...] = ()
    markets: tuple[Market, ...] = ()
    links: tuple[Link, ...] = ()
    stores: tuple[Store, ...] = ()
    restrictions: tuple[Restriction, ...] = ()
    cash_out: tuple[CashOut, ...] = ()
    bounds: tuple[Bound, ...] = ()
    limits: tuple[TradeLimit, ...] = ()
    floors: tuple[TakeFloor, ...] = ()
    worth: tuple[Worth, ...] = ()


def floor_owed(book: Book, floor: TakeFloor) -> tuple[float, float]:
    """What ``floor`` asks of the takes in ``book`` with every restriction in force, and the
    most its gas days can carry: a plan holds the smaller of the two. ``(0, 0)`` where its
    inflow is on none of them."""

    owed, most, found = floor.carried_mwh, 0.0, False
    for item in book.inflows:
        if item.inflow_id != floor.inflow_id or not floor.first_day <= item.day <= floor.last_day:
            continue
        found = True
        cap = min(
            (
                part.maximum_mwh
                for part in book.restrictions
                if part.target == "inflow"
                and part.target_id == item.inflow_id
                and part.first_day <= item.day <= part.last_day
            ),
            default=math.inf,
        )
        owed += min(floor.per_day_mwh, cap) if floor.outage_relieves else floor.per_day_mwh
        most += min(item.maximum_mwh, cap)
    return (max(owed, 0.0), most) if found else (0.0, 0.0)


@dataclass(frozen=True, slots=True)
class Action:
    """One new commitment a plan needs, over consecutive gas days at one daily quantity.

    ``kind`` is ``buy`` or ``sell`` (at hub ``where``), ``book_capacity`` (on link ``where``)
    or ``book_storage`` (in the offered store ``where``). ``amount`` is the money over the
    days: a receipt positive, a cost negative. For ``book_storage`` ``mwh_per_day`` is the
    most held at the end of any of the gas days, ``price_per_mwh`` the price per MWh held over
    one gas day, and ``amount`` what the stock held each day comes to.
    """

    kind: str
    where: str
    label: str
    first_day: date
    last_day: date
    mwh_per_day: float
    price_per_mwh: float
    amount: float


@dataclass(frozen=True, slots=True)
class Shortfall:
    """Firm gas not delivered, over consecutive gas days at one daily quantity. ``amount`` is
    the penalty over the days (negative), or ``None`` when no penalty is recorded."""

    outflow_id: str
    label: str
    first_day: date
    last_day: date
    mwh_per_day: float
    penalty_per_mwh: float | None
    amount: float | None


@dataclass(frozen=True, slots=True)
class Unplaced:
    """Gas the book has to take and has nowhere to go at this level, at any price: left long
    at ``node``, not valued. Gas the book may leave long at a cash-out price is left long
    there instead (an ``Imbalance``); unplaced gas stands where no long price is given that
    gas day, or is gas the book kept in storage where it could have been left long."""

    node: str
    first_day: date
    last_day: date
    mwh_per_day: float


@dataclass(frozen=True, slots=True)
class Imbalance:
    """Gas left to the system operator's cash-out at ``node``, over consecutive gas days at
    one daily quantity and price. ``side`` is ``long`` (gas the book could not place, paid
    ``price_per_mwh``) or ``short`` (firm gas the book could not cover, bought at
    ``price_per_mwh``). ``amount`` is the money over the days: a receipt positive, a cost
    negative."""

    node: str
    side: str
    first_day: date
    last_day: date
    mwh_per_day: float
    price_per_mwh: float
    amount: float


@dataclass(frozen=True, slots=True)
class DayPlan:
    """What flows on one gas day: ``(id, MWh)`` pairs; zero quantities are left out."""

    day: date
    takes: tuple[tuple[str, float], ...] = ()
    deliveries: tuple[tuple[str, float], ...] = ()
    flows: tuple[tuple[str, float], ...] = ()
    buys: tuple[tuple[str, float], ...] = ()
    sells: tuple[tuple[str, float], ...] = ()
    injections: tuple[tuple[str, float], ...] = ()
    withdrawals: tuple[tuple[str, float], ...] = ()
    stock: tuple[tuple[str, float], ...] = ()
    unplaced: tuple[tuple[str, float], ...] = ()
    #: ``(node, MWh)`` left to cash-out: long positive, short negative.
    imbalance: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class Money:
    """A plan's money by part (every figure positive as named; ``value`` is the net)."""

    delivered: float = 0.0
    sold_at_hubs: float = 0.0
    closing_stock: float = 0.0
    supply: float = 0.0
    transport: float = 0.0
    new_capacity: float = 0.0
    bought_at_hubs: float = 0.0
    #: Fees to trade at the hubs, on what the plan buys and sells there.
    trade_fees: float = 0.0
    storage: float = 0.0
    penalties: float = 0.0
    #: What the system operator pays for gas left long, and charges for firm gas short.
    cash_out_received: float = 0.0
    cash_out_paid: float = 0.0
    #: What the money above is worth less for the part of it paid later than the first gas
    #: day's (negative where the later payments are mostly the book's own).
    financing: float = 0.0
    #: The minimum gain on the flexibility the plan uses (storage, takes off their schedule):
    #: no payment, the figure those uses have to earn before they count for the plan.
    minimum_gain: float = 0.0

    @property
    def value(self) -> float:
        return _money(
            self.delivered
            + self.sold_at_hubs
            + self.closing_stock
            + self.cash_out_received
            - self.supply
            - self.transport
            - self.new_capacity
            - self.bought_at_hubs
            - self.trade_fees
            - self.storage
            - self.penalties
            - self.cash_out_paid
            - self.financing
            - self.minimum_gain
        )


@dataclass(frozen=True, slots=True)
class Plan:
    """The complete plan at one level of new commitment.

    ``unpenalised_short_mwh`` is firm gas not delivered that has no recorded penalty: it is
    not in ``value``, so a plan with less of it ranks first whatever the money says.
    """

    key: str
    needs: tuple[str, ...]
    rank: int
    value: float
    value_vs_best: float
    money: Money
    actions: tuple[Action, ...]
    shortfalls: tuple[Shortfall, ...]
    unplaced: tuple[Unplaced, ...]
    days: tuple[DayPlan, ...]
    short_mwh: float
    unpenalised_short_mwh: float
    unplaced_mwh: float
    #: What the plan leaves to cash-out, and the MWh of it on each side over the gas days.
    imbalances: tuple[Imbalance, ...] = ()
    imbalance_long_mwh: float = 0.0
    imbalance_short_mwh: float = 0.0


@dataclass(frozen=True, slots=True)
class RestrictionCost:
    """What one restriction (every part of it) costs the best plan: its value with every
    other restriction in force less its value with this one too. ``costed`` false: beyond the
    number costed one by one. ``short_mwh`` is the firm gas the restriction leaves undelivered
    in the best plan."""

    restriction_id: str
    label: str
    kind: str
    costed: bool
    cost: float | None = None
    short_mwh: float | None = None


@dataclass(frozen=True, slots=True)
class Result:
    """The ranked plans (best first) and what each restriction costs."""

    model: str
    currency: str
    days: tuple[date, ...]
    plans: tuple[Plan, ...]
    restrictions: tuple[RestrictionCost, ...] = ()
    not_priced: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    solver: str = ""
    solves: int = 0
    human_review_required: bool = True

    @property
    def best(self) -> Plan:
        return self.plans[0]


@dataclass(frozen=True, slots=True)
class Hold:
    """One quantity held at ``mwh`` on ``day`` while the rest of the book is planned again.

    ``target`` is a hub's ``buy`` or ``sell`` (``target_id`` the hub), an ``inflow``'s take,
    a ``link``'s flow, a store's ``injection`` or ``withdrawal`` (at the hub, as nominated)
    or the ``stock`` it holds at the end of the gas day. A figure the target cannot carry
    that day is held at the nearest one it can; a target the level does not use is left out.
    """

    target: str
    target_id: str
    day: date
    mwh: float


@dataclass(frozen=True, slots=True)
class HoldCost:
    """What holding a set of quantities costs the plan of one level.

    ``cost`` is the plan's value less its value with them held (never negative), and
    ``short_mwh`` the firm gas left undelivered on top. ``possible`` false: no plan exists
    with them held. ``cost`` ``None`` with ``possible`` true: the solver gave no answer.
    """

    possible: bool
    cost: float | None = None
    short_mwh: float | None = None
    unpenalised_short_mwh: float | None = None


def _take_gain(item: Inflow) -> float:
    """What a MWh off the take's schedule has to earn first; nothing without a schedule."""

    return item.minimum_gain_per_mwh if item.priced and item.scheduled_mwh is not None else 0.0


def _money(value: float) -> float:
    rounded = round(value, 2)
    return 0.0 if rounded == 0 else rounded


def _quantity(value: float) -> float:
    rounded = round(value, 6)
    return 0.0 if rounded == 0 else rounded
