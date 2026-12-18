"""Constants, errors and the desk's terms: slots, supplies, berth rules, market, portfolio."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from eurogas_quant.lng.in_transit import last_trading_day
from eurogas_quant.tariffs.precedence import offer_rank

#: Below this an energy figure is rounding, not a position (MWh).
EPS_MWH = 1.0


#: Below this a money figure is rounding (EUR).
EPS_EUR = 1.0


#: How many gas days after a slot ends the engine follows a tail on interruptible or bought
#: send-out before it calls the rest stranded.
TAIL_DAYS = 14


#: A bound on the options built per disrupted supply and on combinations across supplies.
MAX_OPTIONS_PER_SUPPLY = 24


MAX_COMBINATIONS = 256


LNG = "lng"


PIPELINE = "pipeline"


OBJECTIVES: tuple[tuple[str, str], ...] = (
    ("pnl_expected", "max"),
    ("pnl_worst", "max"),
    ("cost", "min"),
    ("flexibility_mwh", "max"),
    ("disrupted_mwh", "min"),
    ("contract_breaches", "min"),
)


#: The bases of a recommendation, in the order they are named (LNG-4).
CLEAN = "clean"


BEST_EXPECTED = "best_expected"


OVERALL = "overall"


RECOMMENDATION_BASES = (CLEAN, BEST_EXPECTED, OVERALL)


#: A spot slot bought from a ``slot`` offer is placed as ``spot:<offer_id>``.
SPOT_PREFIX = "spot:"


#: Substitute gas delivered for an option lands as ``cover:<source_id>``.
COVER_PREFIX = "cover:"


#: Gas days a call holds a berth where the terminal terms do not say (desk standard).
DEFAULT_BERTH_DAYS = 1


class DisruptionError(ValueError):
    """An input the optimiser cannot work from."""


def _month(day: date) -> str:
    return f"{day.year:04d}-{day.month:02d}"


def _days(first: date, last: date) -> Iterable[date]:
    day = first
    while day <= last:
        yield day
        day += timedelta(days=1)


def _fmt(value: float) -> str:
    return f"{value:,.0f}"


def _signed(value: float) -> str:
    return f"{value:+,.0f}"


@dataclass(frozen=True)
class SlotTerms:
    """A slot the book holds at a terminal and its day-by-day entitlement."""

    slot_id: str
    terminal: str
    hub: str
    start: date
    days: int
    send_out_mwh_per_day: float
    storage_mwh: float
    #: ``linear_decline`` (storage falls to zero over the slot) or ``flat``.
    profile: str = "linear_decline"
    #: What the secondary market would pay per MWh of send-out right if the slot is released
    #: unused (indicative); ``None``: not known, the slot is kept.
    release_value_eur_mwh: float | None = None
    #: The supply the slot is booked for; ``None``: a spare slot of the book.
    holder: str | None = None
    source: str = ""

    def __post_init__(self) -> None:
        if self.days <= 0:
            raise DisruptionError(f"slot {self.slot_id}: days must be positive")
        if self.send_out_mwh_per_day <= 0 or self.storage_mwh < 0:
            raise DisruptionError(f"slot {self.slot_id}: send-out must be positive")
        if self.profile not in ("linear_decline", "flat"):
            raise DisruptionError(f"slot {self.slot_id}: profile {self.profile!r} is unknown")

    @property
    def last_day(self) -> date:
        return self.start + timedelta(days=self.days - 1)

    def right(self, k: int) -> float:
        """The send-out right on slot day ``k`` (0-based)."""

        return self.send_out_mwh_per_day if 0 <= k < self.days else 0.0

    def storage_cap_end(self, k: int) -> float:
        """The storage right at the end of slot day ``k``."""

        if k < 0:
            return self.storage_mwh
        if k >= self.days - 1:
            return 0.0
        if self.profile == "flat":
            return self.storage_mwh
        return self.storage_mwh * (self.days - 1 - k) / self.days

    def entitlement(self) -> list[dict[str, Any]]:
        """The slot's rights day by day, for a reader."""

        return [
            {
                "gas_day": (self.start + timedelta(days=k)).isoformat(),
                "send_out_mwh": round(self.right(k), 1),
                "storage_end_mwh": round(self.storage_cap_end(k), 1),
            }
            for k in range(self.days)
        ]


@dataclass(frozen=True)
class Supply:
    """A cargo or pipeline supply of the portfolio."""

    supply_id: str
    label: str
    kind: str = LNG
    #: LNG: energy delivered at berth (after boil-off to the ETA and gas in kind).
    energy_mwh: float = 0.0
    #: LNG: the gas day the ship arrives at ``terminal`` (its ETA).
    arrival: date | None = None
    slot_id: str | None = None
    terminal: str | None = None
    eta_confidence: str | None = None
    laytime_hours: float = 36.0
    demurrage_eur_per_day: float = 0.0
    #: Energy that boils off per day of waiting at anchor.
    boil_off_mwh_per_day: float = 0.0
    #: Whether the cargo's contract lets the desk send it to another terminal.
    can_divert: bool = True
    diversion_note: str = ""
    #: The cargo's contract (Confirmation Notice) or pipeline supply contract, when held.
    contract_id: str | None = None
    #: How the demurrage rate was read and converted to EUR, for the arithmetic line.
    demurrage_note: str = ""
    #: Where the laytime and demurrage terms came from (Confirmation Notice, voyage terms...).
    demurrage_source: str = ""
    #: Pipeline: the hub, the delivery point and the daily quantity in ``[start, end]``.
    hub: str | None = None
    point: str | None = None
    daily_mwh: float = 0.0
    start: date | None = None
    end: date | None = None
    #: Pipeline: gas days with the energy not delivered on each.
    curtailed: tuple[tuple[date, float], ...] = ()
    #: Pipeline: what the contract charges per MWh delivered (not paid on gas not delivered).
    cost_eur_mwh: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in (LNG, PIPELINE):
            raise DisruptionError(f"supply {self.supply_id}: kind {self.kind!r} is unknown")
        if self.kind == LNG and (self.arrival is None or self.energy_mwh <= 0):
            raise DisruptionError(f"cargo {self.supply_id} needs an arrival and its energy")
        if self.kind == PIPELINE and (
            self.hub is None or self.start is None or self.end is None or self.daily_mwh <= 0
        ):
            raise DisruptionError(f"pipeline supply {self.supply_id} needs hub, period, MWh/d")


@dataclass(frozen=True)
class Obligation:
    """Gas the book must deliver at a terminal or point each day of a window."""

    obligation_id: str
    counterparty: str
    #: A terminal name (LNG send-out there counts) or a hub code (any supply at it counts).
    point: str
    hub: str
    start: date
    end: date
    mwh_per_day: float
    firm: bool = True
    #: A non-firm obligation: what each MWh short costs (``None`` counts as 0). A firm one:
    #: the contract's liquidated damages per MWh short, when the contract data holds them;
    #: ``None`` means the penalty is not held, so a breach is stated but not valued.
    penalty_eur_mwh: float | None = None
    contract_id: str | None = None
    tolerance_mwh: float = EPS_MWH
    #: The breach terms as the contract states them (a cap, a cure period), for the reader.
    penalty_terms: str = ""


@dataclass(frozen=True)
class CapacityOffer:
    """Terminal capacity the desk could borrow or buy (quoted, indicative or a tariff).

    ``borrow``: LNG lent in the tank by another user for gas days in the window, up to
    ``max_mwh_per_day``, returned from the cargo after it berths; ``price_eur_mwh`` per MWh
    borrowed. ``send_out``: extra firm send-out up to ``max_mwh_per_day``, per MWh sent.
    ``storage``: extra firm storage up to ``max_mwh``, per MWh and day. ``interruptible``:
    unused rights of other users, send-out per MWh (``price_eur_mwh``, up to
    ``max_mwh_per_day``) and storage per MWh and day (``storage_price_eur_mwh_day``, up to
    ``max_mwh``), granted only when others do not use them. ``slot`` (LNG-4): a spot slot at a
    terminal the book holds no slot at, from ``start`` to ``end`` with ``max_mwh_per_day``
    send-out and ``max_mwh`` storage (declining linearly), at ``price_eur_mwh`` per MWh of
    send-out right bought; ``hub`` names the hub its gas reaches.

    A per-day limit is shared by every cargo of the book at the terminal (LNG-4): what one
    cargo takes on a gas day is not there for the next.
    """

    offer_id: str
    terminal: str
    kind: str
    start: date
    end: date
    price_eur_mwh: float
    max_mwh_per_day: float = 0.0
    max_mwh: float = 0.0
    storage_price_eur_mwh_day: float = 0.0
    basis: str = "indicative"
    source: str = ""
    hub: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("borrow", "send_out", "storage", "interruptible", "slot"):
            raise DisruptionError(f"offer {self.offer_id}: kind {self.kind!r} is unknown")

    def covers(self, day: date) -> bool:
        return self.start <= day <= self.end

    @property
    def where(self) -> str:
        """The offer as a source for the arithmetic: its reference and basis."""

        return f"{self.source or self.offer_id} ({self.basis})"


@dataclass(frozen=True)
class BerthCall:
    """A ship of another company due at a terminal's berth (LNG-4): a call in the terminal's
    line-up, where the data holds it. It holds its berth turn as an on-time slot holder: a
    late cargo of the book never displaces it (:class:`BerthRule`).

    Its demurrage and boil-off are its owner's, never the book's (the owner, 2026-11-26): an
    option that takes its turn is a swap the trader negotiates, and the other company's quote
    bundles its demurrage with its margin as one total. So the call carries that quote
    (``quote_eur``, converted to EUR before it reaches the engine, with ``quote_note`` saying
    how) or none, in which case the quote is pending: a figure to obtain, not in the P&L."""

    call_id: str
    terminal: str
    label: str
    #: The gas day it is due to berth.
    berth: date
    hub: str = ""
    berth_days: int = 1
    #: The company whose ship it is (the party to negotiate a swap with).
    counterparty: str = ""
    #: Its quote to give up its berth turn, one total in EUR; ``None``: pending, to obtain.
    quote_eur: float | None = None
    quote_note: str = ""
    quote_source: str = ""
    source: str = ""

    @property
    def party(self) -> str:
        return self.counterparty or "another company"


#: A late ship's laytime starts when it is berthed, or at its arrival (notice of readiness).
LAYTIME_FROM_BERTHING = "berthing"


LAYTIME_FROM_ARRIVAL = "arrival"


#: Where a berth rule comes from: the default (no access code recorded), a terminal's access
#: code (cited), an example (illustrative, not a terminal's published code) or a desk
#: assumption.
RULE_BASES = ("default", "terminal_code", "example", "assumption")


#: How a ship is berthed: in turn (on time), at the next free gap (late: no priority), or in
#: the turn of a holder it swapped with.
IN_TURN = "in_turn"


NEXT_FREE_GAP = "next_free_gap"


SWAPPED = "swap"


#: An option takes the berth turn of a line-up call ``call:<call_id>`` or of a cargo of the
#: book (its supply id).
CALL_PREFIX = "call:"


@dataclass(frozen=True)
class BerthRule:
    """A terminal's berth access rule, a hard constraint (the owner, 2026-11-26).

    A ship that arrives within its arrival window (``arrival_window_days`` gas days from its
    slot's first gas day) is berthed in turn: on-time ships berth in the order they are ready
    (the later of the arrival and the window's first day), then by arrival, then by the slot's
    first day. A ship that arrives after its window loses priority: it takes the next free
    berth gap without displacing any on-time slot holder, and its laytime starts at berthing
    (``late_laytime_from``), not at its arrival. Changing the order (a swap with another cargo
    of the book or with another company's call) needs the terminal's approval
    (``swap_needs_terminal_approval``).

    Where the terminal's access code gives a specific rule, it is recorded per terminal with its
    ``citation``; otherwise this default applies and says so (``basis`` ``default``). A rule
    added as an illustration is ``example`` and is never presented as a terminal's code.
    """

    terminal: str = ""
    arrival_window_days: int = 1
    late_laytime_from: str = LAYTIME_FROM_BERTHING
    swap_needs_terminal_approval: bool = True
    basis: str = "default"
    #: The clause or document the rule is read from (empty for the default).
    citation: str = ""
    #: The rule as the code words it, where held.
    text: str = ""

    def __post_init__(self) -> None:
        if self.arrival_window_days < 1:
            raise DisruptionError(f"berth rule {self.terminal}: arrival window must be >= 1 day")
        if self.late_laytime_from not in (LAYTIME_FROM_BERTHING, LAYTIME_FROM_ARRIVAL):
            raise DisruptionError(
                f"berth rule {self.terminal}: laytime start {self.late_laytime_from!r} is unknown"
            )
        if self.basis not in RULE_BASES:
            raise DisruptionError(f"berth rule {self.terminal}: basis {self.basis!r} is unknown")
        if self.basis in ("terminal_code", "example") and not self.citation:
            raise DisruptionError(
                f"berth rule {self.terminal}: a {self.basis} rule needs a citation"
            )

    def window_end(self, slot: SlotTerms) -> date:
        """The last gas day of the slot's arrival window."""

        return slot.start + timedelta(days=self.arrival_window_days - 1)

    def describe(self) -> str:
        """The rule in a sentence, with where it comes from."""

        laytime = (
            "starts at berthing"
            if self.late_laytime_from == LAYTIME_FROM_BERTHING
            else "starts at its arrival (notice of readiness)"
        )
        body = (
            f"a ship arriving within its arrival window ({self.arrival_window_days} gas day(s) "
            "from its slot's first gas day) is berthed in turn; a ship arriving after it loses "
            "priority and takes the next free berth gap without displacing on-time slot "
            f"holders, and its laytime {laytime}"
        )
        if self.basis == "default":
            return f"default berth rule (no access code recorded for {self.terminal}): {body}"
        where = {
            "terminal_code": f"{self.terminal} access code",
            "example": f"example rule for {self.terminal} (illustrative, not a published code)",
            "assumption": f"desk assumption for {self.terminal}",
        }[self.basis]
        said = f"; as worded: {self.text}" if self.text else ""
        cite = f" [{self.citation}]" if self.citation else ""
        return f"{where}{cite}: {body}{said}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "terminal": self.terminal,
            "arrival_window_days": self.arrival_window_days,
            "late_laytime_from": self.late_laytime_from,
            "swap_needs_terminal_approval": self.swap_needs_terminal_approval,
            "basis": self.basis,
            "citation": self.citation or None,
            "text": self.text or None,
            "rule": self.describe(),
        }


#: The kinds of substitute supply (LNG-4): gas the book holds upstream (an equity field or a
#: supply contract's swing), gas bought at a hub and moved on transport capacity, gas
#: withdrawn from the firm's storage.
SUBSTITUTE_KINDS = ("upstream", "hub", "storage")


@dataclass(frozen=True)
class SubstituteSource:
    """Gas from elsewhere in the portfolio that can reach a delivery point (LNG-4).

    It delivers at ``point`` (a delivery point or hub code an obligation names) up to
    ``max_mwh_per_day`` each gas day in ``[start, end]`` and ``max_mwh`` in all (0: no total).
    What it costs per MWh delivered:

    * ``upstream``: ``price_eur_mwh`` (the contract's price, in EUR) plus ``transport_eur_mwh``;
    * ``hub``: the month price at ``price_hub`` plus ``premium_eur_mwh`` (short notice) plus
      ``transport_eur_mwh`` (capacity to the point, contracted first, else the public tariff);
    * ``storage``: ``fee_eur_mwh`` (withdrawal) plus ``transport_eur_mwh`` paid now, and, as an
      opportunity cost, the value of the gas at ``price_hub`` in ``value_month``, the month it
      would otherwise have been withdrawn and sold.

    ``sources`` names where each figure came from (``gas``, ``transport``, ``fee``, ``value``,
    ``fx``), in the order they were applied.
    """

    source_id: str
    kind: str
    label: str
    point: str
    start: date
    end: date
    max_mwh_per_day: float
    max_mwh: float = 0.0
    price_eur_mwh: float | None = None
    price_hub: str | None = None
    premium_eur_mwh: float = 0.0
    transport_eur_mwh: float = 0.0
    fee_eur_mwh: float = 0.0
    value_month: str | None = None
    sources: Mapping[str, str] = field(default_factory=dict)
    note: str = ""

    def __post_init__(self) -> None:
        if self.kind not in SUBSTITUTE_KINDS:
            raise DisruptionError(f"substitute {self.source_id}: kind {self.kind!r} is unknown")
        if self.max_mwh_per_day <= 0:
            raise DisruptionError(f"substitute {self.source_id}: a daily quantity is needed")
        if self.kind == "upstream" and self.price_eur_mwh is None:
            raise DisruptionError(f"substitute {self.source_id}: an upstream price is needed")
        if self.kind in ("hub", "storage") and not self.price_hub:
            raise DisruptionError(f"substitute {self.source_id}: a price hub is needed")
        if self.kind == "storage" and not self.value_month:
            raise DisruptionError(f"substitute {self.source_id}: the month it would be used")

    def covers(self, day: date) -> bool:
        return self.start <= day <= self.end

    def direct_unit(self, market: Market, day: date, factor: float = 1.0) -> float | None:
        """EUR per MWh paid to deliver on ``day``."""

        if self.kind == "upstream":
            gas = self.price_eur_mwh or 0.0
        elif self.kind == "hub":
            price = market.price(self.price_hub or "", _month(day))
            if price is None:
                return None
            gas = price * factor + self.premium_eur_mwh
        else:
            gas = self.fee_eur_mwh
        return gas + self.transport_eur_mwh

    def forgone_unit(self, market: Market, factor: float = 1.0) -> float | None:
        """EUR per MWh of value given up elsewhere (storage gas not there when planned)."""

        if self.kind != "storage":
            return 0.0
        price = market.price(self.price_hub or "", self.value_month or "")
        return None if price is None else price * factor


@dataclass(frozen=True)
class Market:
    """Month prices per hub (EUR/MWh) and the instant the plan is judged at."""

    prices: Mapping[tuple[str, str], float]
    now: datetime
    holidays: tuple[date, ...] = ()
    #: Where each price came from, for the arithmetic.
    sources: Mapping[tuple[str, str], str] = field(default_factory=dict)

    def price(self, hub: str, month: str) -> float | None:
        return self.prices.get((hub.upper(), month))

    def trading(self, month: str) -> bool:
        return self.now.date() <= last_trading_day(month, self.holidays)

    @property
    def nominated_through(self) -> date:
        """The last gas day already nominated (and sold or bought) day-ahead."""

        return self.now.date() + timedelta(days=1)


@dataclass(frozen=True)
class DeskTerms:
    """Execution costs, scenario widths and the preference weights, with their sources."""

    trade_cost_eur_mwh: float = 0.01
    short_notice_premium_eur_mwh: float = 0.25
    cash_out_pct: float = 3.0
    stranded_discount_eur_mwh: float = 3.0
    price_shock_pct: float = 10.0
    eta_spread_days: Mapping[str, int] = field(
        default_factory=lambda: {"high": 0, "medium": 1, "low": 2, "": 2}
    )
    swap_cost_eur: float = 0.0
    risk_weight: float = 0.5
    disruption_eur_per_mwh: float = 0.5
    disruption_eur_per_supply: float = 0.0
    flexibility_eur_per_mwh: float = 0.0
    #: Ordering only: EUR taken off the score per contract an option breaks (LNG-4).
    breach_eur_per_contract: float = 0.0
    #: The value forgone per MWh of send-out right when a spare slot of the book is used and
    #: the slot holds no indicative release value: its best other use (LNG-4). ``None``: not
    #: held, so the forgone value is stated as not known and left out.
    spare_slot_value_eur_mwh: float | None = None
    #: Material change of the recommended option's expected P&L (EUR) for a new notice.
    material_change_eur: float = 50_000.0
    sources: Mapping[str, str] = field(default_factory=dict)

    def spread(self, confidence: str | None) -> int:
        return int(self.eta_spread_days.get(confidence or "", self.eta_spread_days.get("", 2)))


@dataclass(frozen=True)
class Portfolio:
    supplies: tuple[Supply, ...]
    slots: tuple[SlotTerms, ...]
    obligations: tuple[Obligation, ...] = ()
    offers: tuple[CapacityOffer, ...] = ()
    #: Extra sailing days to each terminal versus the reference terminal (lng_terminal_terms).
    sailing_days: Mapping[str, float] = field(default_factory=dict)
    #: Other users' ships due at the terminals' berths (LNG-4), where the data holds them.
    berth_calls: tuple[BerthCall, ...] = ()
    #: Gas days a cargo of the book holds a terminal's berth (berthing, unloading, sailing).
    berth_days: Mapping[str, int] = field(default_factory=dict)
    #: Gas from elsewhere in the portfolio that can cover a short delivery (LNG-4).
    substitutes: tuple[SubstituteSource, ...] = ()
    #: Each terminal's berth access rule where one is recorded; the default otherwise.
    berth_rules: Mapping[str, BerthRule] = field(default_factory=dict)

    def berth_rule(self, terminal: str) -> BerthRule:
        """The terminal's recorded rule, else the default rule named for it."""

        rule = self.berth_rules.get(terminal)
        return rule if rule is not None else BerthRule(terminal=terminal)

    def call(self, call_id: str) -> BerthCall | None:
        return next((c for c in self.berth_calls if c.call_id == call_id), None)

    def slot(self, slot_id: str | None) -> SlotTerms | None:
        for slot in self.slots:
            if slot.slot_id == slot_id:
                return slot
        if slot_id and slot_id.startswith(SPOT_PREFIX):
            offer = next(
                (
                    o
                    for o in self.offers
                    if o.kind == "slot" and SPOT_PREFIX + o.offer_id == slot_id
                ),
                None,
            )
            if offer is not None:
                return spot_slot(offer)
        return None

    def berth_hold(self, terminal: str) -> int:
        return int(self.berth_days.get(terminal, DEFAULT_BERTH_DAYS))

    def spot_offers(self) -> list[CapacityOffer]:
        return sorted(
            (o for o in self.offers if o.kind == "slot"), key=lambda o: (o.terminal, o.offer_id)
        )

    def supply(self, supply_id: str) -> Supply:
        for supply in self.supplies:
            if supply.supply_id == supply_id:
                return supply
        raise DisruptionError(f"no supply {supply_id}")

    def offers_at(self, terminal: str, kind: str) -> list[CapacityOffer]:
        # TAR-2: capacity the firm holds (basis "contracted") before any public or quoted
        # offer, then the cheapest (domain/tariffs/precedence.offer_rank).
        return sorted(
            (o for o in self.offers if o.terminal == terminal and o.kind == kind),
            key=lambda o: (offer_rank(o.basis), o.price_eur_mwh, o.offer_id),
        )


def spot_slot(offer: CapacityOffer) -> SlotTerms:
    """The slot a ``slot`` offer would give the book."""

    return SlotTerms(
        slot_id=SPOT_PREFIX + offer.offer_id,
        terminal=offer.terminal,
        hub=(offer.hub or "").upper(),
        start=offer.start,
        days=(offer.end - offer.start).days + 1,
        send_out_mwh_per_day=offer.max_mwh_per_day,
        storage_mwh=offer.max_mwh,
        source=offer.where,
    )
