"""The options for a disrupted supply and the scenarios they are valued in."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from itertools import product
from typing import Any

from eurogas_quant.lng.disruption._model import (
    CALL_PREFIX,
    EPS_MWH,
    LNG,
    MAX_COMBINATIONS,
    MAX_OPTIONS_PER_SUPPLY,
    PIPELINE,
    BerthCall,
    DeskTerms,
    Market,
    Portfolio,
    SlotTerms,
    Supply,
    _fmt,
    spot_slot,
)
from eurogas_quant.lng.disruption.berths import (
    _berth_plan,
    _claims,
    disrupted,
)
from eurogas_quant.lng.disruption.landing import (
    Cover,
    Landing,
    Placement,
    _arrival_at,
)


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    label: str
    #: Days added to each disrupted cargo's arrival.
    eta_shift_days: int = 0
    price_factor: float = 1.0


@dataclass
class Valuation:
    """The P&L change of one option in one scenario, by component (EUR)."""

    scenario: Scenario
    physical_moved: float = 0.0
    hedge_cost: float = 0.0
    cash_out: float = 0.0
    capacity_fees: float = 0.0
    demurrage: float = 0.0
    boil_off: float = 0.0
    stranded: float = 0.0
    release: float = 0.0
    swap_cost: float = 0.0
    obligation_penalty: float = 0.0
    #: Liquidated damages for a firm obligation the option breaks, where the contract holds
    #: them (LNG-4); a breach whose penalty is not held adds nothing here and says so.
    contract_exposure: float = 0.0
    #: Substitute gas bought or drawn to cover a short delivery: gas, fees, transport (LNG-4).
    substitute_cost: float = 0.0
    #: The negotiated quote of another company whose berth turn the option takes, one total
    #: (its demurrage and its margin), where entered; a pending quote adds nothing and says so.
    counterparty_quote: float = 0.0
    #: Opportunity cost (LNG-4): what the option does to the rest of the book's cargoes (a
    #: berth taken, shared send-out or storage left short) ...
    knock_on: float = 0.0
    #: ... the value forgone of a spare slot it uses (release value or best other use) ...
    capacity_forgone: float = 0.0
    #: ... and the value of storage gas at the time it would otherwise have been used.
    storage_forgone: float = 0.0
    lines: list[dict[str, Any]] = field(default_factory=list)
    hedge_legs: list[dict[str, Any]] = field(default_factory=list)
    landings: dict[str, Landing] = field(default_factory=dict)
    #: The consequences behind the opportunity cost, each naming the cargo it hits.
    opportunity: list[dict[str, Any]] = field(default_factory=list)
    #: What the option does to other companies' ships (a later berth): stated, never in the
    #: book's P&L; where the option takes a call's turn, its cost is the call's quote.
    counterparty: list[dict[str, Any]] = field(default_factory=list)

    @property
    def opportunity_cost(self) -> float:
        return self.knock_on + self.capacity_forgone + self.storage_forgone

    @property
    def direct_pnl(self) -> float:
        """The P&L change before the opportunity cost."""

        return self.pnl + self.opportunity_cost

    @property
    def pnl(self) -> float:
        return (
            self.physical_moved
            - self.hedge_cost
            - self.cash_out
            - self.capacity_fees
            - self.demurrage
            - self.boil_off
            - self.stranded
            + self.release
            - self.swap_cost
            - self.obligation_penalty
            - self.contract_exposure
            - self.substitute_cost
            - self.counterparty_quote
            - self.knock_on
            - self.capacity_forgone
            - self.storage_forgone
        )

    @property
    def cash_cost(self) -> float:
        return (
            self.hedge_cost
            + self.cash_out
            + self.capacity_fees
            + self.demurrage
            + self.swap_cost
            + self.obligation_penalty
            + self.contract_exposure
            + self.substitute_cost
            + self.counterparty_quote
        )

    def components(self) -> dict[str, float]:
        return {
            "physical_moved": round(self.physical_moved, 2),
            "hedge_cost": round(-self.hedge_cost, 2),
            "cash_out": round(-self.cash_out, 2),
            "capacity_fees": round(-self.capacity_fees, 2),
            "demurrage": round(-self.demurrage, 2),
            "boil_off": round(-self.boil_off, 2),
            "stranded": round(-self.stranded, 2),
            "release": round(self.release, 2),
            "swap_cost": round(-self.swap_cost, 2),
            "obligation_penalty": round(-self.obligation_penalty, 2),
            "contract_exposure": round(-self.contract_exposure, 2),
            "substitute_cost": round(-self.substitute_cost, 2),
            "counterparty_quote": round(-self.counterparty_quote, 2),
            "knock_on": round(-self.knock_on, 2),
            "capacity_forgone": round(-self.capacity_forgone, 2),
            "storage_forgone": round(-self.storage_forgone, 2),
        }

    def split(self) -> dict[str, float]:
        """Direct P&L, opportunity cost and the P&L that includes both (EUR)."""

        return {
            "direct_pnl": round(self.direct_pnl, 2),
            "opportunity_cost": round(self.opportunity_cost, 2),
            "pnl": round(self.pnl, 2),
        }


@dataclass
class Option:
    option_id: str
    key: str
    kind: str
    title: str
    placements: dict[str, Placement]
    releases: tuple[str, ...] = ()
    swaps: tuple[tuple[str, str], ...] = ()
    #: Substitute gas delivered to cover a short obligation (LNG-4).
    covers: tuple[Cover, ...] = ()
    #: Negotiated quotes the option needs from other companies whose berth turn it takes:
    #: each ``entered`` (in the P&L) or ``pending`` (a quote to obtain).
    quotes: list[dict[str, Any]] = field(default_factory=list)
    #: What the option needs the terminal operator to approve (a change of berth order or of
    #: the ship in a slot), each in a sentence.
    approvals: list[str] = field(default_factory=list)
    #: The same approvals as data, one per sentence of ``approvals``, so a client words them in
    #: its own language: ``kind`` (``berth_order``: a change of berth turn; ``ship_substitution``:
    #: another ship of the book in the slot), ``terminal``, ``with`` (the other cargo's or
    #: call's label) and ``party`` (the other company, ``None`` for a cargo of the book).
    approval_requests: list[dict[str, Any]] = field(default_factory=list)
    feasible: bool = True
    reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    base: Valuation | None = None
    scenarios: list[Valuation] = field(default_factory=list)
    objectives: dict[str, float] = field(default_factory=dict)
    disrupted_supplies: list[str] = field(default_factory=list)
    interruptible_mwh: float = 0.0
    obligations: list[dict[str, Any]] = field(default_factory=list)
    #: Contracts the option breaks (LNG-4): what, how and the exposure where it is held.
    breaches: list[dict[str, Any]] = field(default_factory=list)
    #: Supplies running to plan that the option moves, with the MWh moved.
    disrupts: list[dict[str, Any]] = field(default_factory=list)
    score: float = 0.0
    on_frontier: bool = False
    dominated_by: str | None = None
    dominated_why: list[str] = field(default_factory=list)
    #: Place in the ranked list of possible options (1 is first); ``None``: not possible.
    rank: int | None = None
    #: The bases it is recommended on (``clean``, ``best_expected``, ``overall``) and why.
    recommended_as: list[str] = field(default_factory=list)
    recommended_why: list[str] = field(default_factory=list)

    @property
    def quote_pending(self) -> bool:
        """Whether its cost waits on a quote not yet entered."""

        return any(q["status"] == "pending" for q in self.quotes)

    @property
    def flags(self) -> dict[str, bool]:
        """The consequences a trader weighs, as labelled flags."""

        return {
            "physically_possible": self.feasible,
            "contract_breach": bool(self.breaches),
            "disrupts_normal_cargo": bool(self.disrupts),
            "needs_terminal_approval": bool(self.approvals),
            "counterparty_quote_pending": self.quote_pending,
        }


def _option_id(key: str) -> str:
    return "opt-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def _borrow_days(
    portfolio: Portfolio, supply: Supply, slot: SlotTerms, arrival: date
) -> tuple[tuple[tuple[date, float], ...], str | None]:
    """Borrow for each slot day before the berth, up to the energy the late berth leaves
    without a send-out right, from the cheapest in-tank offer at the terminal."""

    berth_k = max(0, (arrival - slot.start).days)
    if berth_k <= 0:
        return (), None
    gap = supply.energy_mwh - slot.send_out_mwh_per_day * max(0, slot.days - berth_k)
    for offer in portfolio.offers_at(slot.terminal, "borrow"):
        days = []
        left = gap
        for k in range(berth_k):
            day = slot.start + timedelta(days=k)
            if left <= EPS_MWH or not offer.covers(day):
                continue
            amount = min(slot.send_out_mwh_per_day, offer.max_mwh_per_day, left)
            if amount > EPS_MWH:
                days.append((day, amount))
                left -= amount
        if days:
            return tuple(days), offer.offer_id
    return (), None


def _capacity_variants(
    portfolio: Portfolio, supply: Supply, slot: SlotTerms, arrival: date
) -> list[tuple[str, Placement]]:
    """How a cargo can land at ``slot``: absorb, borrow, buy, borrow and buy."""

    base = Placement(supply.supply_id, slot.slot_id, arrival)
    variants = [("absorb", base)]
    late = arrival > slot.start
    borrow, offer = _borrow_days(portfolio, supply, slot, arrival) if late else ((), None)
    buy = next(iter(portfolio.offers_at(slot.terminal, "send_out")), None)
    storage = next(iter(portfolio.offers_at(slot.terminal, "storage")), None)
    if borrow:
        variants.append(("borrow", replace(base, borrow=borrow, borrow_offer=offer)))
    gap = supply.energy_mwh - slot.send_out_mwh_per_day * max(
        0, slot.days - max(0, (arrival - slot.start).days)
    )
    if late and buy is not None:
        bought = replace(
            base,
            buy_offer=buy.offer_id,
            storage_offer=None if storage is None else storage.offer_id,
        )
        variants.append(("buy", bought))
        borrowed = sum(mwh for _, mwh in borrow)
        if borrow and borrowed < gap - EPS_MWH:
            variants.append(("borrow_buy", replace(bought, borrow=borrow, borrow_offer=offer)))
    return variants


_CAPACITY_WORDS = {
    "absorb": "absorb the delay",
    "borrow": "borrow in tank before berthing, return after",
    "buy": "buy extra send-out and storage",
    "borrow_buy": "borrow in tank and buy extra send-out",
}


def generate(portfolio: Portfolio, market: Market, terms: DeskTerms) -> list[Option]:
    """The option set for every disrupted supply, combined across supplies (bounded)."""

    hit = disrupted(portfolio)
    per_supply: list[list[tuple]] = []
    for supply in hit:
        per_supply.append(_supply_options(portfolio, supply, market)[:MAX_OPTIONS_PER_SUPPLY])
    options: list[Option] = []
    if not per_supply:
        return options
    combos = list(product(*per_supply))[:MAX_COMBINATIONS]
    for combo in combos:
        placements: dict[str, Placement] = {}
        releases: list[str] = []
        swaps: list[tuple[str, str]] = []
        notes: list[str] = []
        quotes: list[dict[str, Any]] = []
        approvals: list[str] = []
        requests: dict[str, dict[str, Any]] = {}
        keys, titles, kinds = [], [], []
        clash = False
        for key, kind, title, placed, released, swapped, note, extra in combo:
            for supply_id, placement in placed.items():
                if supply_id in placements and placements[supply_id] != placement:
                    clash = True
                placements[supply_id] = placement
            releases.extend(released)
            swaps.extend(swapped)
            notes.extend(note)
            quotes.extend(extra.get("quotes", ()))
            approvals.extend(extra.get("approvals", ()))
            for request in extra.get("approval_requests", ()):
                requests.setdefault(request["text"], dict(request))
            keys.append(key)
            titles.append(title)
            kinds.append(kind)
        used = [p.slot_id for p in placements.values() if p.slot_id is not None]
        taken = [p.berth_swap for p in placements.values() if p.berth_swap is not None]
        if (
            clash
            or len(used) != len(set(used))
            or set(used) & set(releases)
            or len(taken) != len(set(taken))
            or set(taken) & set(placements)
        ):
            continue
        key = " | ".join(keys)
        options.append(
            Option(
                option_id=_option_id(key),
                key=key,
                kind=kinds[0] if len(kinds) == 1 else "combined",
                title="; ".join(titles),
                placements=placements,
                releases=tuple(sorted(set(releases))),
                swaps=tuple(swaps),
                notes=notes,
                quotes=[dict(q) for q in quotes],
                approvals=list(dict.fromkeys(approvals)),
                approval_requests=list(requests.values()),
            )
        )
    return options


def _supply_options(portfolio: Portfolio, supply: Supply, market: Market):
    """``(key, kind, title, placements, releases, swaps, notes)`` for one disrupted supply."""

    out = []
    hit = disrupted(portfolio)
    if supply.kind == PIPELINE:
        out.append(
            (
                f"{supply.supply_id}:absorb",
                "absorb",
                f"{supply.label}: absorb the curtailment and re-hedge",
                {},
                (),
                (),
                [],
                {},
            )
        )
        for cargo in portfolio.supplies:
            if cargo.kind != LNG or cargo in hit:
                continue
            slot = portfolio.slot(cargo.slot_id)
            if slot is None or slot.hub != supply.hub:
                continue
            offer = next(iter(portfolio.offers_at(slot.terminal, "send_out")), None)
            if offer is None:
                continue
            days = tuple(
                (day, min(mwh, offer.max_mwh_per_day))
                for day, mwh in supply.curtailed
                if offer.covers(day) and slot.start <= day and mwh > EPS_MWH
            )
            if not days:
                continue
            placement = Placement(
                cargo.supply_id,
                cargo.slot_id,
                cargo.arrival,
                cover=days,
                cover_offer=offer.offer_id,
            )
            out.append(
                (
                    f"{supply.supply_id}:cover:{cargo.supply_id}",
                    "cover",
                    f"{supply.label}: cover from {cargo.label}'s send-out at {slot.terminal}",
                    {cargo.supply_id: placement},
                    (),
                    (),
                    [],
                    {},
                )
            )
        return out

    own = portfolio.slot(supply.slot_id)
    positions: list[dict[str, Any]] = []

    def position(key, words, slot, released=(), swaps=(), note=(), approvals=()) -> None:
        """``approvals``: the requests to the terminals, each a dict with its ``text``."""

        positions.append(
            {
                "key": key,
                "words": words,
                "slot": slot,
                "released": tuple(released),
                "swaps": tuple(swaps),
                "note": list(note),
                "approvals": [request["text"] for request in approvals],
                "approval_requests": [dict(request) for request in approvals],
            }
        )

    if own is not None:
        position("stay", f"stay at {own.terminal}", own)
    for slot in portfolio.slots:
        if slot.holder is not None or own is None or slot.slot_id == own.slot_id:
            continue
        reach = _arrival_at(supply, slot.terminal, portfolio.sailing_days)
        if (reach - slot.start).days >= slot.days:
            continue
        released = (own.slot_id,) if own.release_value_eur_mwh is not None else ()
        note = (
            []
            if supply.can_divert
            else [supply.diversion_note or "the cargo's contract does not allow a diversion"]
        )
        position(f"divert:{slot.slot_id}", f"divert to {slot.terminal}", slot, released, (), note)
    for offer in portfolio.spot_offers():
        if own is None or offer.terminal == own.terminal:
            continue
        slot = spot_slot(offer)
        reach = _arrival_at(supply, slot.terminal, portfolio.sailing_days)
        if (reach - slot.start).days >= slot.days:
            continue
        released = (own.slot_id,) if own.release_value_eur_mwh is not None else ()
        note = (
            []
            if supply.can_divert
            else [supply.diversion_note or "the cargo's contract does not allow a diversion"]
        )
        position(
            f"spot:{offer.offer_id}",
            f"buy a spot slot at {offer.terminal}",
            slot,
            released,
            (),
            note,
        )
    for other in portfolio.supplies:
        if other.kind != LNG or other.supply_id == supply.supply_id or own is None:
            continue
        theirs = portfolio.slot(other.slot_id)
        if theirs is None or theirs.terminal == own.terminal:
            continue
        mine_there = _arrival_at(supply, theirs.terminal, portfolio.sailing_days)
        theirs_here = _arrival_at(other, own.terminal, portfolio.sailing_days)
        if (mine_there - theirs.start).days >= theirs.days:
            continue
        if (theirs_here - own.start).days >= own.days:
            continue
        needs = [
            {
                "kind": "ship_substitution",
                "terminal": rule.terminal,
                "with": name,
                "party": None,
                "text": f"{rule.terminal} to accept {name} in place of the ship nominated for "
                "the slot",
            }
            for rule, name in (
                (portfolio.berth_rule(theirs.terminal), supply.label),
                (portfolio.berth_rule(own.terminal), other.label),
            )
            if rule.swap_needs_terminal_approval
        ]
        position(
            f"swap:{other.supply_id}",
            f"swap terminals with {other.label}",
            theirs,
            (),
            ((supply.supply_id, other.supply_id),),
            (),
            needs,
        )

    # The terminal's berth rule (the owner, 2026-11-26): where the cargo arrives after its
    # arrival window it takes the next free gap; a swap of berth turn with an on-time holder,
    # another cargo of the book or another company's call, is offered beside it.
    for item in list(positions):
        if item["swaps"]:
            continue
        slot = item["slot"]
        rule = portfolio.berth_rule(slot.terminal)
        arrival = _arrival_at(supply, slot.terminal, portfolio.sailing_days)
        if arrival <= rule.window_end(slot):
            continue
        item["note"].append(
            f"arrives {arrival:%d %b}, after its arrival window at {slot.terminal} (to "
            f"{rule.window_end(slot):%d %b}): under the {rule.describe()}"
        )
        for holder, blocked in _turns_ahead(portfolio, supply, slot, arrival):
            if holder.startswith(CALL_PREFIX):
                call = portfolio.call(holder[len(CALL_PREFIX) :])
                assert call is not None
                quote = _quote(call)
                requests = (
                    [
                        _berth_order_request(
                            slot.terminal,
                            call.label,
                            call.party,
                            f"{slot.terminal} to accept the change of berth order with "
                            f"{call.label} ({call.party})",
                        )
                    ]
                    if rule.swap_needs_terminal_approval
                    else []
                )
                needs = [request["text"] for request in requests]
                positions.append(
                    {
                        "key": f"{item['key']}/counterparty_swap:{call.call_id}",
                        "kind": "counterparty_swap",
                        "words": f"{item['words']}, take the berth turn of {call.label} "
                        f"({blocked:%d %b}) in a swap negotiated with {call.party}"
                        + (" (quote pending)" if quote["status"] == "pending" else ""),
                        "slot": slot,
                        "released": item["released"],
                        "swaps": (),
                        "note": [*item["note"][:-1], quote["text"]],
                        "approvals": needs,
                        "approval_requests": requests,
                        "berth_swap": holder,
                        "quotes": [quote],
                    }
                )
            else:
                other = portfolio.supply(holder)
                requests = (
                    [
                        _berth_order_request(
                            slot.terminal,
                            other.label,
                            None,
                            f"{slot.terminal} to accept the change of berth order between "
                            f"{supply.label} and {other.label}",
                        )
                    ]
                    if rule.swap_needs_terminal_approval
                    else []
                )
                needs = [request["text"] for request in requests]
                positions.append(
                    {
                        "key": f"{item['key']}/berth_swap:{other.supply_id}",
                        "kind": "berth_swap",
                        "words": f"{item['words']}, take the berth turn of {other.label} "
                        f"({blocked:%d %b}), which then takes the next free gap",
                        "slot": slot,
                        "released": item["released"],
                        "swaps": (),
                        "note": list(item["note"][:-1]),
                        "approvals": needs,
                        "approval_requests": requests,
                        "berth_swap": holder,
                        "quotes": [],
                    }
                )

    for item in positions:
        slot = item["slot"]
        swaps = item["swaps"]
        arrival = _arrival_at(supply, slot.terminal, portfolio.sailing_days)
        for capacity, placement in _capacity_variants(portfolio, supply, slot, arrival):
            if item.get("berth_swap"):
                placement = replace(placement, berth_swap=item["berth_swap"])
            placed = {supply.supply_id: placement}
            if swaps:
                other = portfolio.supply(swaps[0][1])
                placed[other.supply_id] = Placement(
                    other.supply_id,
                    own.slot_id if own else None,
                    _arrival_at(other, own.terminal, portfolio.sailing_days) if own else None,
                )
            kind = item.get("kind")
            if kind is None:
                kind = "wait" if item["key"] == "stay" else item["key"].split(":", 1)[0]
                if kind == "wait" and capacity != "absorb":
                    kind = capacity
            out.append(
                (
                    f"{supply.supply_id}:{item['key']}+{capacity}",
                    kind,
                    f"{supply.label}: {item['words']}, {_CAPACITY_WORDS[capacity]}",
                    placed,
                    item["released"],
                    swaps,
                    list(item["note"]),
                    {
                        "quotes": item.get("quotes", []),
                        "approvals": item["approvals"],
                        "approval_requests": item.get("approval_requests", []),
                    },
                )
            )
    return out


def _berth_order_request(
    terminal: str, with_label: str, party: str | None, text: str
) -> dict[str, Any]:
    """A change of berth order the terminal has to accept, as data and in a sentence."""

    return {
        "kind": "berth_order",
        "terminal": terminal,
        "with": with_label,
        "party": party,
        "text": text,
    }


def _quote(call: BerthCall) -> dict[str, Any]:
    """The negotiated quote an option taking ``call``'s berth turn needs: entered or pending.

    One total from the other company (its demurrage and its margin together), never a
    demurrage line of the book's."""

    base = {
        "call_id": call.call_id,
        "label": call.label,
        "counterparty": call.party,
        "terminal": call.terminal,
        "berth": call.berth.isoformat(),
        "source": call.quote_source or None,
        "note": call.quote_note or None,
    }
    if call.quote_eur is None:
        return {
            **base,
            "status": "pending",
            "amount_eur": None,
            "text": f"quote to obtain from {call.party} for {call.label}'s berth turn at "
            f"{call.terminal}: one negotiated total (its demurrage and margin), not in the P&L "
            "until entered",
        }
    return {
        **base,
        "status": "entered",
        "amount_eur": round(call.quote_eur, 2),
        "text": f"quote from {call.party} for {call.label}'s berth turn at {call.terminal}: "
        f"{_fmt(call.quote_eur)} EUR, one negotiated total (its demurrage and margin)",
    }


def _turns_ahead(
    portfolio: Portfolio, supply: Supply, slot: SlotTerms, arrival: date
) -> list[tuple[str, date]]:
    """The on-time holders a late cargo waits behind at ``slot``'s terminal in the base
    scenario, with the gas day each is berthed: those berthed from its arrival until it gets
    its gap. Each is a berth turn it could take in a swap."""

    wanted, claims, _swaps = _claims(
        portfolio,
        {supply.supply_id: Placement(supply.supply_id, slot.slot_id, arrival)},
        planned=False,
        shift=0,
    )
    plan = _berth_plan(claims, {})
    mine = plan.get(supply.supply_id)
    if mine is None:
        return []
    hit = {s.supply_id for s in disrupted(portfolio)}
    out = []
    for claim in claims:
        if claim.terminal != slot.terminal or claim.key == supply.supply_id:
            continue
        if claim.key in hit or not claim.on_time:
            continue
        day = plan[claim.key].berth
        if arrival <= day < mine.berth:
            out.append((claim.key, day))
    return sorted(out, key=lambda pair: (pair[1], pair[0]))


def _scenarios(portfolio: Portfolio, terms: DeskTerms) -> list[Scenario]:
    hit = disrupted(portfolio)
    spread = max((terms.spread(s.eta_confidence) for s in hit if s.kind == LNG), default=0)
    out = [Scenario("base", "ETA as reported, prices as marked")]
    if spread:
        out.append(Scenario("early", f"ETA {spread} day(s) earlier", eta_shift_days=-spread))
        out.append(Scenario("late", f"ETA {spread} day(s) later", eta_shift_days=spread))
    if terms.price_shock_pct:
        shock = terms.price_shock_pct / 100
        out.append(
            Scenario("prices_up", f"prices +{terms.price_shock_pct:g} %", price_factor=1 + shock)
        )
        out.append(
            Scenario("prices_down", f"prices -{terms.price_shock_pct:g} %", price_factor=1 - shock)
        )
    return out
