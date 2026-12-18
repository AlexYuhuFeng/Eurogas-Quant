"""Reference slot prices for a regas auction, and what drives them (the regas auction desk).

The desk acts as a regasification agent: a terminal auctions a slot, a cargo owner offers a
cargo for it (fixed price or a formula on a hub index, valid for the auction window), and the
desk nets back. Energy and money are carried as exact totals and divided at the end::

    E_unl     slot energy unloaded from the ship (MWh) = slot quantity x stated factor
    E_out     = E_unl x (1 - losses %)                          sent out to the grid
    q_d       = E_out x w_d / sum(w)                             send-out profile, gas day d
    gross     = sum_d E_unl x w_d / sum(w) x P_d                 the energy at the hub
    revenue   = sum_d q_d x P_d                                  P_d: the price for that day
    cargo     = E_unl x cargo price per MWh (hub currency)       fixed, or slope x index + const
    costs     = sum of the cost lines                            regas fee, berthing, entry ...
    price at target margin = revenue - costs - cargo             a total for the slot (the
                                                                 desk's margin is a cost line)
    quoted    = that total / E_unl (per MWh) or the total (per slot), as the auction quotes
    headroom  = quoted - current auction level
    break-even slot price = the same with the desk's margin line added back (zero margin)

Both are references for the trader's own decision, never an instruction (the code keeps the
field name ``max_bid`` for the first, which other readers use).

Cost lines by basis: ``per_slot`` (a total), ``per_mwh_unloaded`` (x E_unl), ``per_mwh_sent_out``
(x E_out), ``percent_of_energy`` (reduces E_out; its money effect is ``gross - revenue``),
``hedge_spread`` (half the bid/offer of each hedge leg times its volume) and ``financing``
(the cargo payment x rate x days tied / day count).

**Residual exposure and hedges.** Revenue is long the slot's hub on the send-out days. A cargo
priced on a formula is short its index hub over the pricing period (``slope x E_unl`` MWh,
spread evenly over the send-out days, or all in the named month). Per hub and month the formula
covers ``min(long, short)`` where both are the same hub; the rest is the residual, and the
hedge that locks the margin sells (or buys) exactly that, by hub and delivery month.

**Missing is never zero.** An input that is not held leaves the answer uncomputed and named in
``missing``; a simulated input makes the answer an illustration, never a bid level.

Pure, Decimal, deterministic: no I/O and no clock.

LNG 再气化档期竞拍：按枢纽远期价格的送出收入减去全部成本与船货价格，
得出目标利润下的价位与盈亏平衡价位（供交易员参考）。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

from eurogas_quant.lng.cargo_economics import Valued, missing
from eurogas_quant.lng.price_terms import (  # THERM_PER_MWH: re-exported
    THERM_PER_MWH,  # noqa: F401
    formula_per_mwh,
    price_per_mwh,
)
from eurogas_quant.valuation.quality import InputClass, weakest

_HUNDRED = Decimal(100)
_CENT = Decimal("0.01")
_UNIT = Decimal("0.0001")
_ENERGY = Decimal("0.001")

BASES = (
    "per_slot",
    "per_mwh_unloaded",
    "per_mwh_sent_out",
    "percent_of_energy",
    "hedge_spread",
    "financing",
    "per_day",
    "capacity_x_tariff",
)
#: Who carries a cost: the desk, the cargo owner, or both in a stated proportion.
BEARERS = ("desk", "owner", "shared")
#: When a cost applies: always, or only when the ship is late or early beyond free days.
WHEN = ("always", "late", "early")
#: What a financing line charges interest on.
FINANCING_ON = ("cargo_payment", "hub_value")
QUOTATIONS = ("per_mwh", "per_slot")
#: ``none``: the desk does not buy the cargo (it acts for the owner, who keeps the gas).
OFFER_KINDS = ("fixed", "formula", "none")
PRICING = ("send_out_days", "month")
PRICE_UNITS = ("EUR/MWh", "GBP/MWh", "USD/MWh", "USD/MMBtu", "GBp/th")
#: A hub price whose move changes the price at target margin by less than this share of the
#: energy sent out does not decide the bid (a formula cargo on the same hub): no break-even
#: price is given.
BREAK_EVEN_MIN_SHARE = Decimal("0.05")
STATES = (
    "missing_inputs",
    "illustration",
    "no_level",
    "room",
    "at_limit",
    "stop",
    "bid_limit_undefined",
    "bid_limit_unbound",
)


class RegasAuctionError(ValueError):
    """An input the calculation cannot take (not a missing value: a wrong one)."""


@dataclass(frozen=True)
class CostLine:
    """One cost of getting the gas to the hub, with where its value came from."""

    key: str
    label: str
    basis: str
    #: In the unit of its basis (hub currency, per MWh, or percent); missing when not held.
    value: Valued
    #: register | publication | computed | hand | default
    origin: str = "hand"
    entered_by: str = ""
    entered_at: str = ""
    link: str = ""
    #: Who carries it (the first version: always the desk).
    bearer: str = "desk"
    #: The desk's percent of a shared cost.
    desk_share_pct: Decimal = Decimal(100)
    #: Paid by the desk for the owner and recharged at cost: the owner carries it.
    pass_through: bool = False
    when: str = "always"
    #: Days late (or early) before the cost starts.
    free_days: int = 0
    #: ``per_day`` charged ``always``: the days charged (0: every send-out day).
    days: int = 0
    #: ``capacity_x_tariff``: the capacity booked per day (MWh/d).
    capacity: Valued | None = None
    #: ``financing``: interest on the cargo payment or on the hub value of the gas.
    financing_on: str = "cargo_payment"

    def __post_init__(self) -> None:
        if self.basis not in BASES:
            raise RegasAuctionError(f"cost line {self.key}: basis {self.basis!r} is not known")
        if self.bearer not in BEARERS:
            raise RegasAuctionError(f"cost line {self.key}: bearer {self.bearer!r} is not known")
        if self.when not in WHEN:
            raise RegasAuctionError(f"cost line {self.key}: when {self.when!r} is not known")
        if self.financing_on not in FINANCING_ON:
            raise RegasAuctionError(f"cost line {self.key}: financing on {self.financing_on!r}")
        if not 0 <= self.desk_share_pct <= 100:
            raise RegasAuctionError(f"cost line {self.key}: the desk's share is 0 to 100 %")

    @property
    def desk_fraction(self) -> Decimal:
        """The share of the cost the desk carries in the end (0 to 1)."""

        if self.bearer == "desk":
            return Decimal(1)
        if self.bearer == "owner":
            return Decimal(0)
        return self.desk_share_pct / _HUNDRED

    def applies(self, delay: int) -> bool:
        return self.charged_days(delay) is not None

    def charged_days(self, delay: int) -> int | None:
        """Days a late/early cost runs at this delay; None when it does not apply."""

        if self.when == "late":
            n = delay - self.free_days
        elif self.when == "early":
            n = -delay - self.free_days
        else:
            return self.days
        return n if n > 0 else None


@dataclass(frozen=True)
class CargoTerms:
    """The cargo owner's offer: a fixed price, or ``slope x index + constant``.

    A fixed price is in ``price_unit`` (its currency per MWh, MMBtu or therm). A formula is in
    the index hub's currency: the index is that hub's price per MWh for the pricing period
    (the send-out days, each day weighted the same, or one delivery month), the constant is
    per ``constant_unit`` (``MWh`` or ``MMBtu``). ``none``: the desk does not buy the cargo.
    """

    kind: str
    fixed_price: Valued = field(default_factory=missing)
    price_unit: str = "EUR/MWh"
    index_hub: str = ""
    pricing: str = "send_out_days"
    pricing_month: str = ""
    slope: Valued = field(default_factory=missing)
    constant: Valued = field(default_factory=missing)
    tolerance_pct: Decimal = Decimal(0)
    constant_unit: str = "MWh"

    def __post_init__(self) -> None:
        if self.kind not in OFFER_KINDS:
            raise RegasAuctionError("the offer is fixed or formula")
        if self.constant_unit not in ("MWh", "MMBtu"):
            raise RegasAuctionError("a formula constant is per MWh or per MMBtu")
        if self.kind == "fixed" and self.price_unit not in PRICE_UNITS:
            raise RegasAuctionError(f"price unit {self.price_unit!r} is not known")
        if self.kind == "formula":
            if not self.index_hub:
                raise RegasAuctionError("a formula names its index hub")
            if self.pricing not in PRICING:
                raise RegasAuctionError("a formula prices on the send-out days or a month")
            if self.pricing == "month" and len(self.pricing_month) != 7:
                raise RegasAuctionError("a month pricing period names its month (YYYY-MM)")

    @property
    def price_currency(self) -> str:
        """The currency of a fixed price (``GBp`` counts as GBP)."""

        code = self.price_unit.split("/")[0]
        return "GBP" if code == "GBp" else code


@dataclass(frozen=True)
class SlotCase:
    """Everything the answer needs except the market (``Market``)."""

    hub: str
    currency: str
    energy_mwh: Valued
    days: tuple[date, ...]
    weights: tuple[Decimal, ...]
    cargo: CargoTerms
    cost_lines: tuple[CostLine, ...]
    quotation: str = "per_mwh"
    level: Valued | None = None
    at_limit_within_pct: Decimal = Decimal(2)
    delay_days: int = 0
    financing_days: Decimal = Decimal(30)
    day_count: Decimal = Decimal(365)
    #: Annual percent, benchmark plus the desk's spread.
    rate_pct: Valued = field(default_factory=missing)
    #: Hub currency per one unit of the fixed price's currency (1 when the same).
    cargo_fx: Valued = field(default_factory=lambda: Valued(Decimal(1), InputClass.SOURCED, "same"))
    #: Hub currency per one unit of the index hub's currency (1 when the same).
    index_fx: Valued = field(default_factory=lambda: Valued(Decimal(1), InputClass.SOURCED, "same"))
    index_currency: str = ""
    #: Half the bid/offer per MWh for a hedge leg with no quotes held (desk default).
    hedge_default_half_spread: Decimal = Decimal("0.05")
    #: Who gets what under the contract (``regas_contract.Settlement``); None: the first
    #: version, where the desk buys the cargo and carries every cost.
    settlement: object | None = None

    def __post_init__(self) -> None:
        if self.quotation not in QUOTATIONS:
            raise RegasAuctionError("the auction quotes per MWh or per slot")
        if not self.days:
            raise RegasAuctionError("the slot has at least one send-out day")
        if len(self.weights) != len(self.days):
            raise RegasAuctionError("one send-out weight per day")
        if any(w < 0 for w in self.weights) or sum(self.weights) <= 0:
            raise RegasAuctionError("send-out weights are positive")
        in_kind = sum(
            (
                line.value.value
                for line in self.cost_lines
                if line.basis == "percent_of_energy" and line.value.held
            ),
            Decimal(0),
        )
        if in_kind >= _HUNDRED:
            # Nothing would be sent out: every per-MWh figure would divide by zero.
            raise RegasAuctionError(
                f"the gas kept in kind adds up to {in_kind} %: it must stay "
                "under 100 % of the energy unloaded"
            )


@dataclass(frozen=True)
class Market:
    """Prices per MWh in each hub's own currency, keyed ``(hub, "YYYY-MM-DD" | "YYYY-MM")``,
    and half the bid/offer per ``(hub, "YYYY-MM")``."""

    prices: Mapping[tuple[str, str], Valued]
    half_spreads: Mapping[tuple[str, str], Valued] = field(default_factory=dict)

    def bumped(self, hub: str, step: Decimal) -> Market:
        return Market(
            {
                key: replace(value, value=value.value + step)
                if key[0] == hub and value.value is not None
                else value
                for key, value in self.prices.items()
            },
            self.half_spreads,
        )


@dataclass(frozen=True)
class HedgeLeg:
    hub: str
    month: str
    side: str  # sell | buy
    mwh: Decimal
    half_spread: Valued
    cost: Decimal  # slot hub currency
    long_mwh: Decimal
    formula_mwh: Decimal
    covered_mwh: Decimal


@dataclass(frozen=True)
class _Core:
    days: tuple[date, ...]
    e_unl: Decimal
    e_out: Decimal
    gross: Decimal
    revenue: Decimal
    cargo_price: Decimal  # hub currency per MWh unloaded
    cargo_cost: Decimal
    index_value: Decimal | None
    lines: tuple[tuple[str, Decimal], ...]
    hedges: tuple[HedgeLeg, ...]
    #: Every hub and month the case is exposed in, including those the formula balances.
    exposures: tuple[HedgeLeg, ...]
    max_bid: Decimal | None
    day_rows: tuple[tuple[date, Decimal, Decimal], ...]  # day, MWh sent out, price
    #: Revenue less every cost and the cargo: what the slot is worth to the parties together.
    margin_before_slot: Decimal = Decimal(0)
    #: Money effect of each in-kind line (key, amount), sharing ``gross - revenue``.
    in_kind: tuple[tuple[str, Decimal], ...] = ()
    #: Why ``max_bid`` is None under a contract: ``no_limit`` (the slot price sets none),
    #: ``minimum_unreachable`` (no slot price leaves the measured party its minimum), or "".
    limit_reason: str = ""


@dataclass(frozen=True)
class Answer:
    computed: bool
    state: str
    missing: tuple[str, ...] = ()
    simulated: bool = False
    hand_entered: tuple[str, ...] = ()
    defaults: tuple[str, ...] = ()
    grade: InputClass = InputClass.MISSING
    core: _Core | None = None
    quoted: Decimal | None = None
    quoted_low: Decimal | None = None
    quoted_high: Decimal | None = None
    level: Decimal | None = None
    headroom: Decimal | None = None
    waterfall: tuple[tuple[str, str, Decimal], ...] = ()
    sensitivities: tuple[tuple[str, str, Decimal | None, str], ...] = ()
    break_even: Decimal | None = None
    break_even_note: str = ""
    inputs: tuple[tuple[str, Valued], ...] = ()


def shifted(days: tuple[date, ...], delay: int) -> tuple[date, ...]:
    return tuple(day + timedelta(days=delay) for day in days)


def _month(day: date) -> str:
    return f"{day.year:04d}-{day.month:02d}"


def fixed_price_per_mwh(price: Decimal, unit: str) -> Decimal:
    """A fixed price in its currency per MWh (``GBp/th`` to GBP/MWh)."""

    return price_per_mwh(price, unit)[0]


def even_weights(days: int) -> tuple[Decimal, ...]:
    return tuple(Decimal(1) for _ in range(days))


def _needed(case: SlotCase, market: Market) -> list[tuple[str, Valued]]:
    """Every input the answer rests on, by name, as held (missing ones included)."""

    days = shifted(case.days, case.delay_days)
    out: list[tuple[str, Valued]] = [("slot_energy", case.energy_mwh)]
    for day in days:
        key = (case.hub, day.isoformat())
        out.append((f"price:{case.hub}:{day.isoformat()}", market.prices.get(key, missing())))
    cargo = case.cargo
    if cargo.kind == "none":
        pass
    elif cargo.kind == "fixed":
        out.append(("cargo_price", cargo.fixed_price))
        if cargo.price_currency != case.currency:
            out.append(("cargo_fx", case.cargo_fx))
    else:
        out += [("formula_slope", cargo.slope), ("formula_constant", cargo.constant)]
        if cargo.pricing == "month":
            key = (cargo.index_hub, cargo.pricing_month)
            out.append(
                (
                    f"price:{cargo.index_hub}:{cargo.pricing_month}",
                    market.prices.get(key, missing()),
                )
            )
        elif cargo.index_hub != case.hub:
            for day in days:
                key = (cargo.index_hub, day.isoformat())
                out.append(
                    (
                        f"price:{cargo.index_hub}:{day.isoformat()}",
                        market.prices.get(key, missing()),
                    )
                )
        if cargo.index_hub != case.hub and case.index_currency != case.currency:
            out.append(("index_fx", case.index_fx))
    for line in case.cost_lines:
        if not line.applies(case.delay_days):
            continue
        if line.basis == "capacity_x_tariff":
            out.append((f"capacity:{line.key}", line.capacity or missing("capacity booked")))
        if line.basis == "financing":
            out.append(("financing_rate", case.rate_pct))
        elif line.basis == "hedge_spread":
            if line.origin == "hand":
                out.append(("cost:hedging", line.value))
        else:
            out.append((f"cost:{line.key}", line.value))
    if case.level is not None:
        out.append(("auction_level", case.level))
    if case.settlement is not None:
        out += case.settlement.needed(case)
    return out


def _core(case: SlotCase, market: Market) -> _Core:
    """The arithmetic, every input held (the caller checked)."""

    days = shifted(case.days, case.delay_days)
    e_unl = case.energy_mwh.value
    kind_lines = [
        line
        for line in case.cost_lines
        if line.basis == "percent_of_energy" and line.applies(case.delay_days)
    ]
    loss_pct = sum((line.value.value for line in kind_lines), Decimal(0))
    keep = 1 - loss_pct / _HUNDRED
    e_out = e_unl * keep
    total_w = sum(case.weights)
    gross = revenue = Decimal(0)
    rows = []
    long_by: dict[tuple[str, str], Decimal] = {}
    for day, weight in zip(days, case.weights, strict=True):
        share = weight / total_w
        price = market.prices[(case.hub, day.isoformat())].value
        sent = e_out * share
        gross += e_unl * share * price
        revenue += sent * price
        rows.append((day, sent, price))
        bucket = (case.hub, _month(day))
        long_by[bucket] = long_by.get(bucket, Decimal(0)) + sent

    cargo = case.cargo
    short_by: dict[tuple[str, str], Decimal] = {}
    index_value: Decimal | None = None
    if cargo.kind == "none":
        cargo_price = Decimal(0)
    elif cargo.kind == "fixed":
        per_mwh = fixed_price_per_mwh(cargo.fixed_price.value, cargo.price_unit)
        fx = Decimal(1) if cargo.price_currency == case.currency else case.cargo_fx.value
        cargo_price = per_mwh * fx
    else:
        if cargo.pricing == "month":
            index_value = market.prices[(cargo.index_hub, cargo.pricing_month)].value
            short_by[(cargo.index_hub, cargo.pricing_month)] = cargo.slope.value * e_unl
        else:
            prices = [market.prices[(cargo.index_hub, day.isoformat())].value for day in days]
            index_value = sum(prices, Decimal(0)) / len(prices)
            per_day = cargo.slope.value * e_unl / len(days)
            for day in days:
                bucket = (cargo.index_hub, _month(day))
                short_by[bucket] = short_by.get(bucket, Decimal(0)) + per_day
        fx = case.index_fx.value if cargo.index_hub != case.hub else Decimal(1)
        cargo_price = (
            formula_per_mwh(
                cargo.slope.value, index_value, cargo.constant.value, cargo.constant_unit
            )
            * fx
        )
    cargo_cost = e_unl * cargo_price

    hedging_line = next((line for line in case.cost_lines if line.basis == "hedge_spread"), None)
    hand_spread = (
        hedging_line.value
        if hedging_line is not None and hedging_line.origin == "hand" and hedging_line.value.held
        else None
    )
    default_spread = Valued(
        case.hedge_default_half_spread
        if hedging_line is None or not hedging_line.value.held
        else hedging_line.value.value,
        InputClass.ASSUMPTION,
        "desk default: no bid/offer held for this contract",
    )
    hedges = []
    for bucket in sorted(set(long_by) | set(short_by)):
        hub, month = bucket
        long = long_by.get(bucket, Decimal(0))
        short = short_by.get(bucket, Decimal(0))
        net = long - short
        spread = hand_spread or market.half_spreads.get(bucket)
        if spread is None or not spread.held:
            spread = default_spread
        to_slot = Decimal(1) if hub == case.hub else case.index_fx.value
        hedges.append(
            HedgeLeg(
                hub=hub,
                month=month,
                side="sell" if net > 0 else "buy",
                mwh=abs(net),
                half_spread=spread,
                cost=abs(net) * spread.value * to_slot,
                long_mwh=long,
                formula_mwh=short,
                covered_mwh=min(long, short),
            )
        )

    exposures = tuple(hedges)
    hedges = [leg for leg in hedges if leg.mwh != 0]
    lines: list[tuple[str, Decimal]] = []
    for line in case.cost_lines:
        charged = line.charged_days(case.delay_days)
        if line.basis == "percent_of_energy" or charged is None:
            continue
        if line.basis == "per_slot":
            amount = line.value.value
        elif line.basis == "per_mwh_unloaded":
            amount = line.value.value * e_unl
        elif line.basis == "per_mwh_sent_out":
            amount = line.value.value * e_out
        elif line.basis == "hedge_spread":
            amount = sum((leg.cost for leg in hedges), Decimal(0))
        elif line.basis == "per_day":
            amount = line.value.value * (charged or len(days))
        elif line.basis == "capacity_x_tariff":
            amount = line.value.value * line.capacity.value * len(days)
        else:  # financing
            days_tied = max(case.financing_days + case.delay_days, Decimal(0))
            principal = (
                max(cargo_cost, Decimal(0)) if line.financing_on == "cargo_payment" else revenue
            )
            amount = principal * case.rate_pct.value / _HUNDRED * (days_tied / case.day_count)
        lines.append((line.key, amount))
    margin = revenue - sum((amount for _, amount in lines), Decimal(0)) - cargo_cost
    lost = gross - revenue
    in_kind = tuple(
        (line.key, lost * line.value.value / loss_pct if loss_pct else Decimal(0))
        for line in kind_lines
    )
    core = _Core(
        days=days,
        e_unl=e_unl,
        e_out=e_out,
        gross=gross,
        revenue=revenue,
        cargo_price=cargo_price,
        cargo_cost=cargo_cost,
        index_value=index_value,
        lines=tuple(lines),
        hedges=tuple(hedges),
        exposures=exposures,
        max_bid=margin,
        day_rows=tuple(rows),
        margin_before_slot=margin,
        in_kind=in_kind,
    )
    if case.settlement is not None:
        bid, reason = case.settlement.solve(case, core)
        core = replace(core, max_bid=bid, limit_reason=reason)
    return core


#: The cost line that holds the desk's own margin in a first-version case (regas_auction.toml).
DESK_MARGIN_KEY = "margin"


def break_even_slot(case: SlotCase, core: _Core) -> Decimal | None:
    """The break-even slot price: the slot price at which the desk nets zero, its margin line
    (when the case carries one) added back. None when no slot price brings the desk to zero, or
    the slot price does not move the desk's account (the owner pays the slot): absent, never
    invented."""

    if case.settlement is None:
        margin = sum((amount for key, amount in core.lines if key == DESK_MARGIN_KEY), Decimal(0))
        return core.margin_before_slot + margin
    return case.settlement.break_even(case, core)


def _quoted(case: SlotCase, core: _Core) -> Decimal | None:
    if core.max_bid is None:
        return None
    return core.max_bid / core.e_unl if case.quotation == "per_mwh" else core.max_bid


def _holds(case: SlotCase, market: Market) -> bool:
    return all(value.held for _, value in _needed(case, market))


def _delta(case: SlotCase, market: Market, base: Decimal) -> Decimal | None:
    if not _holds(case, market):
        return None
    moved = _core(case, market).max_bid
    return None if moved is None else moved - base


def evaluate(
    case: SlotCase,
    market: Market,
    *,
    price_steps: Mapping[str, tuple[Decimal, str]] | None = None,
) -> Answer:
    """The answer for one case on one market.

    ``price_steps`` is the move each hub's sensitivity is stated for, in that hub's currency
    per MWh, with its label in the hub's own quotation (NBP: ``0.01 x therms per MWh`` labelled
    ``1 p/th``); default 1 per MWh.
    """

    needed = _needed(case, market)
    gaps = tuple(name for name, value in needed if not value.held)
    classes = [value.input_class for _, value in needed if value.held]
    simulated = any(value.input_class == InputClass.SIMULATED for _, value in needed)
    hand: list[str] = [
        name
        for name, value in needed
        if value.held and value.source.startswith(("entered", "hand"))
    ]
    defaults: list[str] = []
    for line in case.cost_lines:
        name = f"cost:{line.key}"
        if line.basis == "financing" or not line.value.held:
            continue
        if line.origin == "hand" and name not in hand:
            hand.append(name)
        elif line.origin == "default":
            defaults.append(name)
    if gaps:
        return Answer(
            computed=False,
            state="missing_inputs",
            missing=gaps,
            simulated=simulated,
            hand_entered=tuple(hand),
            defaults=tuple(defaults),
            grade=InputClass.MISSING,
            inputs=tuple(needed),
        )
    core = _core(case, market)
    quoted = _quoted(case, core)
    if core.max_bid is None:
        # The contract does not say what the bid is measured against; or the measured party
        # keeps its minimum whatever the slot costs (the slot price sets no limit); or it keeps
        # it at no slot price at all, which is a stop, not an open question.
        unbound = case.settlement is not None and case.settlement.measured_against
        if core.limit_reason == "minimum_unreachable":
            state = "illustration" if simulated else "stop"
        else:
            state = "bid_limit_unbound" if unbound else "bid_limit_undefined"
        return Answer(
            computed=True,
            state=state,
            simulated=simulated,
            hand_entered=tuple(hand),
            defaults=tuple(defaults),
            grade=weakest(classes),
            core=core,
            inputs=tuple(needed),
            level=case.level.value if case.level is not None and case.level.held else None,
        )
    tolerance = case.cargo.tolerance_pct / _HUNDRED
    low = high = None
    if tolerance > 0:
        bounds = []
        for factor in (1 - tolerance, 1 + tolerance):
            scaled = replace(
                case, energy_mwh=replace(case.energy_mwh, value=case.energy_mwh.value * factor)
            )
            other = _core(scaled, market)
            if other.max_bid is None:
                continue
            # Quoted per MWh of the slot's stated energy: the slot is what is auctioned.
            bounds.append(
                other.max_bid / core.e_unl if case.quotation == "per_mwh" else other.max_bid
            )
        if bounds:
            low, high = min(bounds), max(bounds)

    level = case.level.value if case.level is not None and case.level.held else None
    headroom = None if level is None else quoted - level
    if simulated:
        state = "illustration"
    elif core.max_bid <= 0:
        state = "stop"
    elif headroom is None:
        state = "no_level"
    elif headroom < 0:
        state = "stop"
    elif headroom <= abs(quoted) * case.at_limit_within_pct / _HUNDRED:
        state = "at_limit"
    else:
        state = "room"

    lost = core.gross - core.revenue
    labels = {line.key: line.label for line in case.cost_lines}
    if case.settlement is not None:
        waterfall = list(case.settlement.waterfall(case, core))
    else:
        waterfall = [("gross", "Hub value of the slot's energy", core.gross)]
        if lost:
            waterfall.append(("losses", labels.get("losses", "Losses"), -lost))
        waterfall += [(key, labels[key], -amount) for key, amount in core.lines]
        waterfall += [
            ("cargo", "Cargo under the offer", -core.cargo_cost),
            ("max_bid", "Price at target margin", core.max_bid),
        ]

    steps = dict(price_steps or {})
    sens: list[tuple[str, str, Decimal | None, str]] = []
    hubs = [case.hub]
    if case.cargo.kind == "formula" and case.cargo.index_hub not in hubs:
        hubs.append(case.cargo.index_hub)
    for hub in hubs:
        step, label = steps.get(hub, (Decimal(1), "1 per MWh"))
        sens.append(
            (f"price:{hub}", hub, _delta(case, market.bumped(hub, step), core.max_bid), label)
        )
    sens.append(
        (
            "delay",
            "one day late",
            _delta(replace(case, delay_days=case.delay_days + 1), market, core.max_bid),
            "1 day",
        )
    )
    sens.append(
        (
            "early",
            "one day early",
            _delta(replace(case, delay_days=case.delay_days - 1), market, core.max_bid),
            "1 day",
        )
    )
    loss_lines = [line for line in case.cost_lines if line.basis == "percent_of_energy"]
    if loss_lines:
        first = loss_lines[0]
        bumped_lines = tuple(
            replace(line, value=replace(line.value, value=line.value.value + 1))
            if line is first
            else line
            for line in case.cost_lines
        )
        sens.append(
            (
                "losses",
                "losses",
                _delta(replace(case, cost_lines=bumped_lines), market, core.max_bid),
                "1 percentage point",
            )
        )
    if case.cargo.kind == "fixed" and case.cargo.price_currency != case.currency:
        moved = replace(
            case, cargo_fx=replace(case.cargo_fx, value=case.cargo_fx.value * Decimal("1.01"))
        )
        sens.append(
            (
                "fx",
                f"{case.cargo.price_currency}/{case.currency}",
                _delta(moved, market, core.max_bid),
                "+1 %",
            )
        )
    if (
        case.cargo.kind == "formula"
        and case.cargo.index_hub != case.hub
        and case.index_currency
        and case.index_currency != case.currency
    ):
        moved = replace(
            case, index_fx=replace(case.index_fx, value=case.index_fx.value * Decimal("1.01"))
        )
        sens.append(
            (
                "fx",
                f"{case.index_currency}/{case.currency}",
                _delta(moved, market, core.max_bid),
                "+1 %",
            )
        )

    break_even = None
    note = ""
    if level is not None:
        per_unit = _delta(case, market.bumped(case.hub, Decimal(1)), core.max_bid)
        target = level * core.e_unl if case.quotation == "per_mwh" else level
        # Under 5 % of the energy sent out, the formula carries the hub price: a break-even
        # would be a price far from any market and decide nothing.
        if per_unit is None or abs(per_unit) < core.e_out * BREAK_EVEN_MIN_SHARE:
            note = "price_does_not_decide"
        else:
            shift = (target - core.max_bid) / per_unit
            break_even = core.revenue / core.e_out + shift
    return Answer(
        computed=True,
        state=state,
        simulated=simulated,
        hand_entered=tuple(hand),
        defaults=tuple(defaults),
        grade=weakest(classes),
        core=core,
        quoted=quoted,
        quoted_low=low,
        quoted_high=high,
        level=level,
        headroom=headroom,
        waterfall=tuple(waterfall),
        sensitivities=tuple(sens),
        break_even=break_even,
        break_even_note=note,
        inputs=tuple(needed),
    )


# ----------------------------------------------------------------------------- payload


def money(value: Decimal | None) -> str | None:
    return None if value is None else str(value.quantize(_CENT, rounding=ROUND_HALF_UP))


def unit(value: Decimal | None) -> str | None:
    return None if value is None else str(value.quantize(_UNIT, rounding=ROUND_HALF_UP))


def energy(value: Decimal | None) -> str | None:
    return None if value is None else str(value.quantize(_ENERGY, rounding=ROUND_HALF_UP))


def serialise(case: SlotCase, answer: Answer) -> dict[str, object]:
    """The answer as exact decimal text: money to the cent, per-unit figures to four places."""

    core = answer.core
    out: dict[str, object] = {
        "computed": answer.computed,
        "state": answer.state,
        "missing": list(answer.missing),
        "simulated": answer.simulated,
        "hand_entered": list(answer.hand_entered),
        "defaults": list(answer.defaults),
        "grade": str(answer.grade),
        "currency": case.currency,
        "quotation": case.quotation,
    }
    if core is None:
        return out
    per = core.e_unl
    zero_margin = break_even_slot(case, core) if answer.computed else None

    def quoted_as_auction(value: Decimal | None) -> str | None:
        if value is None:
            return None
        return unit(value / per) if case.quotation == "per_mwh" else money(value)

    out.update(
        {
            # The two reference prices: the slot price at the desk's target margin (``max_bid``,
            # the field name other readers use, and its alias) and at zero desk margin.
            "price_at_target_margin_total": money(core.max_bid),
            "price_at_target_margin_quoted": quoted_as_auction(core.max_bid),
            "break_even_slot_total": money(zero_margin),
            "break_even_slot_quoted": quoted_as_auction(zero_margin),
            "max_bid_total": money(core.max_bid),
            "limit_reason": core.limit_reason or None,
            "max_bid_quoted": unit(answer.quoted)
            if case.quotation == "per_mwh"
            else money(answer.quoted),
            "max_bid_per_mwh": None if core.max_bid is None else unit(core.max_bid / per),
            "margin_before_slot": money(core.margin_before_slot),
            "quoted_low": None if answer.quoted_low is None else unit(answer.quoted_low),
            "quoted_high": None if answer.quoted_high is None else unit(answer.quoted_high),
            "level": None if answer.level is None else unit(answer.level),
            "headroom": None if answer.headroom is None else unit(answer.headroom),
            "energy_unloaded_mwh": energy(core.e_unl),
            "energy_sent_out_mwh": energy(core.e_out),
            "revenue": money(core.revenue),
            "gross": money(core.gross),
            "average_hub_price": unit(core.revenue / core.e_out),
            "cargo_price_per_mwh": unit(core.cargo_price),
            "cargo_cost": money(core.cargo_cost),
            "index_value": unit(core.index_value),
            "lines": [
                {"key": key, "total": money(amount), "per_mwh": unit(amount / per)}
                for key, amount in core.lines
            ],
            "days": [
                {
                    "day": day.isoformat(),
                    "sent_out_mwh": energy(sent),
                    "price": unit(price),
                    "revenue": money(sent * price),
                }
                for day, sent, price in core.day_rows
            ],
            "waterfall": [
                {"key": key, "label": label, "total": money(amount), "per_mwh": unit(amount / per)}
                for key, label, amount in answer.waterfall
            ],
            "sensitivities": [
                {
                    "key": key,
                    "label": label,
                    "per": step,
                    "max_bid_total": money(delta),
                    "max_bid_quoted": None
                    if delta is None
                    else (unit(delta / per) if case.quotation == "per_mwh" else money(delta)),
                }
                for key, label, delta, step in answer.sensitivities
            ],
            "break_even_hub_price": unit(answer.break_even),
            "break_even_note": answer.break_even_note,
            "hedges": [
                {
                    "hub": leg.hub,
                    "month": leg.month,
                    "side": leg.side,
                    "mwh": energy(leg.mwh),
                    "half_spread": unit(leg.half_spread.value),
                    "half_spread_source": leg.half_spread.source,
                    "half_spread_class": str(leg.half_spread.input_class),
                    "cost": money(leg.cost),
                    "long_mwh": energy(leg.long_mwh),
                    "formula_mwh": energy(leg.formula_mwh),
                    "covered_mwh": energy(leg.covered_mwh),
                }
                for leg in core.hedges
            ],
            "exposure": [
                {
                    "hub": leg.hub,
                    "month": leg.month,
                    "long_mwh": energy(leg.long_mwh),
                    "formula_mwh": energy(leg.formula_mwh),
                    "covered_mwh": energy(leg.covered_mwh),
                    "residual_mwh": energy(leg.long_mwh - leg.formula_mwh),
                    # Money per one unit move of that hub's price, in that hub's currency.
                    "per_unit_move": money(leg.long_mwh - leg.formula_mwh),
                }
                for leg in core.exposures
            ],
        }
    )
    return out
