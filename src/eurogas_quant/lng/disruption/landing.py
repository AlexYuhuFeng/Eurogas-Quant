"""Where a cargo lands: placements, landings, covers and the landing of one supply."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

from eurogas_quant.lng.disruption._model import (
    EPS_MWH,
    IN_TURN,
    LAYTIME_FROM_ARRIVAL,
    LAYTIME_FROM_BERTHING,
    TAIL_DAYS,
    CapacityOffer,
    Market,
    Portfolio,
    Supply,
    _days,
    _month,
)


@dataclass(frozen=True)
class Placement:
    """Where and how one supply lands in an option."""

    supply_id: str
    slot_id: str | None = None
    #: The arrival in the base scenario at that slot's terminal (LNG).
    arrival: date | None = None
    #: In-tank borrowing fixed in advance: (gas day, MWh).
    borrow: tuple[tuple[date, float], ...] = ()
    borrow_offer: str | None = None
    #: Extra firm send-out and storage booked at the terminal (daily products, up to limits).
    buy_offer: str | None = None
    storage_offer: str | None = None
    #: Pipeline cover: extra send-out from this cargo on fixed days, (gas day, MWh).
    cover: tuple[tuple[date, float], ...] = ()
    cover_offer: str | None = None
    #: The berth turn this cargo takes in a swap: another cargo of the book (its supply id) or
    #: a line-up call (``call:<call_id>``); the holder then takes the next free gap.
    berth_swap: str | None = None


@dataclass(frozen=True)
class Landing:
    """One supply's day-by-day result in one scenario."""

    supply_id: str
    terminal: str
    hub: str
    flows: dict[date, float]
    stranded_mwh: float = 0.0
    stranded_month: str | None = None
    unhoused_mwh: float = 0.0
    unhoused_day: date | None = None
    wait_days: int = 0
    demurrage_eur: float = 0.0
    boil_off_mwh: float = 0.0
    boil_off_eur: float = 0.0
    fees: dict[str, float] = field(default_factory=dict)
    usage: dict[str, float] = field(default_factory=dict)
    berth: date | None = None
    returned: tuple[date, float] | None = None
    #: Gas days the ship waited for the berth after it was ready (LNG-4), and who held it.
    hold_days: int = 0
    held_by: str | None = None
    #: The berth rule as applied: whether the ship arrived after its arrival window, how it
    #: was berthed (in turn, next free gap, a swap), and where its laytime started.
    late: bool = False
    priority: str = IN_TURN
    laytime_from: str = LAYTIME_FROM_ARRIVAL
    #: Gas days of waiting counted against laytime (a late ship's wait before berthing is not
    #: counted where its laytime starts at berthing).
    laytime_wait_days: int = 0
    #: Where each fee's price came from (the offer's reference and basis).
    fee_sources: dict[str, str] = field(default_factory=dict)
    #: The hub the ship's own gas is priced at (boil-off).
    price_source: str = ""


@dataclass(frozen=True)
class Cover:
    """Substitute gas delivered at an obligation's point on fixed gas days (LNG-4)."""

    source_id: str
    obligation_id: str
    days: tuple[tuple[date, float], ...]

    @property
    def mwh(self) -> float:
        return sum(mwh for _, mwh in self.days)


class Pool:
    """What is left of each shared per-day limit of the terminals' offers (LNG-4)."""

    def __init__(self) -> None:
        self.used: dict[tuple[str, str, date], float] = {}

    def left(self, offer: CapacityOffer, what: str, day: date, limit: float) -> float:
        return max(0.0, limit - self.used.get((offer.offer_id, what, day), 0.0))

    def take(self, offer: CapacityOffer, what: str, day: date, mwh: float) -> None:
        key = (offer.offer_id, what, day)
        self.used[key] = self.used.get(key, 0.0) + mwh


def _arrival_at(supply: Supply, terminal: str, sailing: Mapping[str, float]) -> date:
    """The gas day the cargo can reach ``terminal``: its ETA plus the sailing difference."""

    assert supply.arrival is not None
    if supply.terminal is None or terminal == supply.terminal:
        return supply.arrival
    diff = sailing.get(terminal, 0.0) - sailing.get(supply.terminal, 0.0)
    # To the nearest gas day, a half day away from zero: Python's round() takes halves to the
    # even day, so 0.5 extra days arrived the same day and 1.5 two days later.
    whole = int(Decimal(str(diff)).quantize(Decimal(1), rounding=ROUND_HALF_UP))
    return supply.arrival + timedelta(days=whole)


def _land(
    portfolio: Portfolio,
    supply: Supply,
    placement: Placement,
    arrival: date,
    market: Market,
    *,
    strand_unhoused: bool,
    hold_days: int = 0,
    held_by: str | None = None,
    pool: Pool | None = None,
    late: bool = False,
    priority: str = IN_TURN,
    laytime_from: str = LAYTIME_FROM_ARRIVAL,
) -> Landing:
    """Simulate a cargo landing at its placed slot, gas day by gas day.

    ``hold_days``: the berth is held by other ships for that many gas days after the ship is
    ready to berth (:func:`_berth_plan`), so it waits at anchor longer. ``pool``: the shared
    per-day limits of the terminal's offers, drawn down by the cargoes landed before this one.
    ``laytime_from``: where the berth rule starts the ship's laytime; from berthing, the wait
    at anchor before it is not counted against laytime (the boil-off of the wait still is).
    """

    slot = portfolio.slot(placement.slot_id)
    if slot is None:
        return Landing(supply.supply_id, supply.terminal or "", "", {}, supply.energy_mwh, None)
    offers = {o.offer_id: o for o in portfolio.offers}
    buy = offers.get(placement.buy_offer or "")
    storage = offers.get(placement.storage_offer or "")
    cover = offers.get(placement.cover_offer or "")
    interruptible = next(iter(portfolio.offers_at(slot.terminal, "interruptible")), None)
    borrowed = {day: mwh for day, mwh in placement.borrow}
    covered = {day: mwh for day, mwh in placement.cover}
    borrow_offer = offers.get(placement.borrow_offer or "")
    borrow_fee = borrow_offer.price_eur_mwh if borrow_offer is not None else 0.0
    shared = pool if pool is not None else Pool()
    trial = Pool()

    k_arrival = (arrival - slot.start).days
    wait_days = max(0, -k_arrival) + hold_days
    berth_k = max(0, k_arrival) + hold_days
    berth = slot.start + timedelta(days=berth_k)
    energy = supply.energy_mwh
    stranded = 0.0
    for _attempt in range(2):
        trial = Pool()
        trial.used = dict(shared.used)
        flows: dict[date, float] = {}
        fees: dict[str, float] = {}
        usage: dict[str, float] = {}
        inventory = 0.0
        liability = 0.0
        unhoused = 0.0
        unhoused_day = None
        returned = None
        last_k = slot.days + TAIL_DAYS
        for k in range(0, last_k):
            day = slot.start + timedelta(days=k)
            right = slot.right(k)
            sent = 0.0
            lend = borrowed.get(day, 0.0)
            if lend > 0 and borrow_offer is not None:
                lend = min(
                    lend, right, trial.left(borrow_offer, "lend", day, borrow_offer.max_mwh_per_day)
                )
                trial.take(borrow_offer, "lend", day, lend)
                sent += lend
                liability += lend
                right -= lend
                usage["borrowed_mwh"] = usage.get("borrowed_mwh", 0.0) + lend
                fees["borrow"] = fees.get("borrow", 0.0) + lend * borrow_fee
            if k == berth_k:
                inventory += energy
                if liability > 0:
                    pay = min(liability, inventory)
                    inventory -= pay
                    liability -= pay
                    returned = (day, pay)
            if k >= berth_k:
                own = min(inventory, right)
                inventory -= own
                sent += own
                fixed = min(covered.get(day, 0.0), inventory)
                if fixed > 0 and cover is not None:
                    inventory -= fixed
                    sent += fixed
                    usage["cover_mwh"] = usage.get("cover_mwh", 0.0) + fixed
                    fees["cover_send_out"] = fees.get("cover_send_out", 0.0) + (
                        fixed * cover.price_eur_mwh
                    )
                ahead = slot.send_out_mwh_per_day * max(0, slot.days - k - 1)
                if buy is not None and buy.covers(day) and inventory > ahead + EPS_MWH:
                    extra = min(
                        inventory - ahead, trial.left(buy, "send", day, buy.max_mwh_per_day)
                    )
                    trial.take(buy, "send", day, extra)
                    inventory -= extra
                    sent += extra
                    usage["extra_send_out_mwh"] = usage.get("extra_send_out_mwh", 0.0) + extra
                    fees["extra_send_out"] = fees.get("extra_send_out", 0.0) + (
                        extra * buy.price_eur_mwh
                    )
                if (
                    k >= slot.days
                    and inventory > EPS_MWH
                    and interruptible is not None
                    and interruptible.covers(day)
                ):
                    extra = min(
                        inventory,
                        trial.left(interruptible, "send", day, interruptible.max_mwh_per_day),
                    )
                    trial.take(interruptible, "send", day, extra)
                    inventory -= extra
                    sent += extra
                    usage["interruptible_send_out_mwh"] = (
                        usage.get("interruptible_send_out_mwh", 0.0) + extra
                    )
                    fees["interruptible_send_out"] = fees.get("interruptible_send_out", 0.0) + (
                        extra * interruptible.price_eur_mwh
                    )
                over = inventory - slot.storage_cap_end(k)
                if over > EPS_MWH:
                    if storage is not None and storage.covers(day):
                        held = min(over, trial.left(storage, "store", day, storage.max_mwh))
                        trial.take(storage, "store", day, held)
                        over -= held
                        usage["extra_storage_mwh_days"] = (
                            usage.get("extra_storage_mwh_days", 0.0) + held
                        )
                        fees["extra_storage"] = fees.get("extra_storage", 0.0) + (
                            held * storage.price_eur_mwh
                        )
                    if over > EPS_MWH and interruptible is not None and interruptible.covers(day):
                        held = (
                            min(
                                over, trial.left(interruptible, "store", day, interruptible.max_mwh)
                            )
                            if interruptible.max_mwh
                            else over
                        )
                        trial.take(interruptible, "store", day, held)
                        over -= held
                        usage["interruptible_storage_mwh_days"] = (
                            usage.get("interruptible_storage_mwh_days", 0.0) + held
                        )
                        fees["interruptible_storage"] = (
                            fees.get("interruptible_storage", 0.0)
                            + held * interruptible.storage_price_eur_mwh_day
                        )
                    if over > unhoused + EPS_MWH:
                        unhoused = over
                        unhoused_day = unhoused_day or day
            if sent > 0:
                flows[day] = flows.get(day, 0.0) + sent
            if k >= berth_k and inventory <= EPS_MWH and liability <= EPS_MWH:
                break
        leftover = inventory if inventory > EPS_MWH else 0.0
        if strand_unhoused and unhoused > EPS_MWH and _attempt == 0:
            # In a scenario the part that has no storage right cannot be unloaded: it is
            # stranded aboard and sold where it lies; land the rest.
            stranded = unhoused
            energy = max(supply.energy_mwh - unhoused, 0.0)
            continue
        stranded += leftover
        break
    shared.used = trial.used

    fee_sources = {}
    for name, offer in (
        ("borrow", borrow_offer),
        ("extra_send_out", buy),
        ("extra_storage", storage),
        ("interruptible_send_out", interruptible),
        ("interruptible_storage", interruptible),
        ("cover_send_out", cover),
    ):
        if offer is not None and name in fees:
            fee_sources[name] = offer.where
    counted = 0 if laytime_from == LAYTIME_FROM_BERTHING else wait_days
    wait_hours = counted * 24.0
    demurrage = max(0.0, wait_hours - supply.laytime_hours) / 24.0 * supply.demurrage_eur_per_day
    boil = wait_days * supply.boil_off_mwh_per_day
    price = market.price(slot.hub, _month(berth)) or 0.0
    return Landing(
        supply_id=supply.supply_id,
        terminal=slot.terminal,
        hub=slot.hub,
        flows=flows,
        stranded_mwh=stranded,
        stranded_month=_month(slot.last_day) if stranded > EPS_MWH else None,
        unhoused_mwh=0.0 if strand_unhoused else unhoused,
        unhoused_day=None if strand_unhoused else unhoused_day,
        wait_days=wait_days,
        demurrage_eur=demurrage,
        boil_off_mwh=boil,
        boil_off_eur=boil * price,
        fees=fees,
        usage=usage,
        berth=berth,
        returned=returned,
        hold_days=hold_days,
        held_by=held_by,
        late=late,
        priority=priority,
        laytime_from=laytime_from,
        laytime_wait_days=counted,
        fee_sources=fee_sources,
        price_source=market.sources.get((slot.hub.upper(), _month(berth)), ""),
    )


def _pipeline_flows(supply: Supply, *, curtailed: bool) -> Landing:
    assert supply.start is not None and supply.end is not None and supply.hub is not None
    lost = {day: mwh for day, mwh in supply.curtailed} if curtailed else {}
    flows = {
        day: max(supply.daily_mwh - lost.get(day, 0.0), 0.0)
        for day in _days(supply.start, supply.end)
    }
    return Landing(supply.supply_id, supply.point or supply.hub, supply.hub, flows)
