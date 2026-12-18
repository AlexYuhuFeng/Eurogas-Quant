"""Valuing an option across the portfolio: direct cost, knock-on, checks, flexibility."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, timedelta
from typing import Any

from eurogas_quant.lng.disruption._model import (
    CALL_PREFIX,
    COVER_PREFIX,
    EPS_EUR,
    EPS_MWH,
    IN_TURN,
    LAYTIME_FROM_ARRIVAL,
    LNG,
    PIPELINE,
    SPOT_PREFIX,
    DeskTerms,
    Market,
    Obligation,
    Portfolio,
    Supply,
    _days,
    _fmt,
    _month,
    _signed,
    spot_slot,
)
from eurogas_quant.lng.disruption.berths import (
    _berth_plan,
    _call_waits,
    _claims,
    disrupted,
)
from eurogas_quant.lng.disruption.landing import (
    Cover,
    Landing,
    Placement,
    Pool,
    _land,
    _pipeline_flows,
)
from eurogas_quant.lng.disruption.scenarios import (
    Option,
    Scenario,
    Valuation,
    _scenarios,
)


def _landings(
    portfolio: Portfolio,
    market: Market,
    placements: Mapping[str, Placement],
    *,
    planned: bool,
    shift: int,
    strand: bool,
    plan: Mapping[str, Landing] | None = None,
    knock_on: bool = True,
    covers: tuple[Cover, ...] = (),
) -> dict[str, Landing]:
    """Every supply landed for an option (or the plan, ``planned``).

    Each terminal's berth is assigned by its rule (:func:`_berth_plan`): on-time ships in turn,
    late ships at the next free gap without displacing an on-time slot holder, a swap in the
    holder's turn. For an option (LNG-4), the cargoes it places somewhere, on another day or in
    another berth turn than the plan's (``plan``) are "moved": they draw the terminals' shared
    per-day limits first. With ``knock_on`` false the other cargoes land as if the moved ones
    were not there (their berth and the shared limits): the difference is the option's knock-on
    on the rest of the portfolio. ``covers`` add the substitute gas the option delivers.
    """

    wanted, claims, swaps = _claims(portfolio, placements, planned=planned, shift=shift)
    out: dict[str, Landing] = {}
    for supply in portfolio.supplies:
        if supply.kind == PIPELINE:
            out[supply.supply_id] = _pipeline_flows(supply, curtailed=not planned)

    def ready_of(supply_id: str) -> tuple[str, date | None]:
        placement, arrival = wanted[supply_id]
        slot = portfolio.slot(placement.slot_id)
        if slot is None or arrival is None:
            return "", arrival
        return slot.terminal, max(arrival, slot.start)

    moved = set()
    if plan is not None:
        for supply_id in wanted:
            was = plan.get(supply_id)
            terminal, day = ready_of(supply_id)
            was_ready = (
                None
                if was is None or was.berth is None
                else (was.berth - timedelta(days=was.hold_days))
            )
            if (
                was is None
                or was.terminal != terminal
                or was_ready != day
                or wanted[supply_id][0].berth_swap
            ):
                moved.add(supply_id)
    full = _berth_plan(claims, swaps)
    free = (
        _berth_plan([c for c in claims if c.key not in moved], {})
        if moved and not knock_on
        else full
    )
    by_key = {claim.key: claim for claim in claims}
    order = sorted(
        wanted,
        key=lambda sid: (
            sid not in moved,
            full[sid].berth if sid in full else date.max,
            sid,
        ),
    )
    pool, free_pool = Pool(), Pool()
    for supply_id in order:
        supply = portfolio.supply(supply_id)
        placement, arrival = wanted[supply_id]
        use, berths = pool, full
        if supply_id not in moved and moved and not knock_on:
            use, berths = free_pool, free
        terminal, ready = ready_of(supply_id)
        hold, held_by, late, how, laytime = 0, None, False, IN_TURN, LAYTIME_FROM_ARRIVAL
        claim, berthing = by_key.get(supply_id), berths.get(supply_id)
        if claim is not None and berthing is not None and ready is not None:
            hold = max(0, (berthing.berth - ready).days)
            held_by = ", ".join(berthing.held_by) or None
            late = not claim.on_time
            how = berthing.priority
            if late:
                laytime = portfolio.berth_rule(terminal).late_laytime_from
        out[supply_id] = _land(
            portfolio,
            supply,
            placement,
            arrival or supply.arrival,
            market,
            strand_unhoused=strand,
            hold_days=hold,
            held_by=held_by,
            pool=use,
            late=late,
            priority=how,
            laytime_from=laytime,
        )
    by_id = {item.obligation_id: item for item in portfolio.obligations}
    sources = {item.source_id: item for item in portfolio.substitutes}
    for cover in covers:
        item, source = by_id.get(cover.obligation_id), sources.get(cover.source_id)
        if item is None or source is None:
            continue
        out[COVER_PREFIX + cover.source_id] = Landing(
            supply_id=COVER_PREFIX + cover.source_id,
            terminal=item.point,
            hub=item.hub,
            flows={d: m for d, m in cover.days},
        )
    return out


def _by_hub_month(
    landings: Mapping[str, Landing], skip_through: date | None = None
) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for landing in landings.values():
        for day, mwh in landing.flows.items():
            if skip_through is not None and day <= skip_through:
                continue
            key = (landing.hub, _month(day))
            out[key] = out.get(key, 0.0) + mwh
        if landing.stranded_mwh > EPS_MWH and landing.stranded_month:
            key = (landing.hub, landing.stranded_month)
            out[key] = out.get(key, 0.0) + landing.stranded_mwh
    return out


def _by_hub_day(landings: Mapping[str, Landing]) -> dict[tuple[str, date], float]:
    out: dict[tuple[str, date], float] = {}
    for landing in landings.values():
        for day, mwh in landing.flows.items():
            out[(landing.hub, day)] = out.get((landing.hub, day), 0.0) + mwh
    return out


def _value(
    portfolio: Portfolio,
    market: Market,
    terms: DeskTerms,
    option: Option,
    scenario: Scenario,
    before: Mapping[str, Landing],
) -> Valuation:
    """The option's P&L change in one scenario: its direct effect (the cargoes it places, the
    capacity it buys, the substitute gas it brings in) and its opportunity cost (LNG-4): what
    it does to the rest of the portfolio (a cargo whose berth it takes, the shared send-out or
    storage it leaves less of) and the value of what it uses that could have been used or
    released elsewhere. Another company's ship is never costed at its demurrage: where the
    option takes its berth turn, the cost is that company's negotiated quote (direct)."""

    strand = scenario.scenario_id != "base"
    common = {
        "planned": False,
        "shift": scenario.eta_shift_days,
        "strand": strand,
        "plan": before,
        "covers": option.covers,
    }
    after = _landings(portfolio, market, option.placements, knock_on=True, **common)
    free = _landings(portfolio, market, option.placements, knock_on=False, **common)
    full = _direct(portfolio, market, terms, option, scenario, before, after)
    v = _direct(portfolio, market, terms, option, scenario, before, free)
    v.landings = after
    v.hedge_legs = full.hedge_legs
    _knock_on(portfolio, market, v, full, free, after, before, scenario)
    _counterparty(portfolio, option, v, scenario)
    _forgone(portfolio, market, terms, option, v, scenario)
    return v


def _direct(
    portfolio: Portfolio,
    market: Market,
    terms: DeskTerms,
    option: Option,
    scenario: Scenario,
    before: Mapping[str, Landing],
    after: Mapping[str, Landing],
) -> Valuation:
    v = Valuation(scenario=scenario, landings=dict(after))
    factor = scenario.price_factor
    nominated = market.nominated_through

    # Physical moved, valued at the hub's month price.
    was = _by_hub_month(before)
    now = _by_hub_month(after)
    for key in sorted(set(was) | set(now), key=lambda k: (k[1], k[0])):
        change = now.get(key, 0.0) - was.get(key, 0.0)
        if abs(change) < EPS_MWH:
            continue
        price = market.price(*key)
        if price is None:
            v.lines.append(
                {
                    "label": f"{key[0]} {key[1]}",
                    "value": 0.0,
                    "text": f"{key[0]} {key[1]}: {_signed(change)} MWh has no price; not valued",
                    "sources": [f"no {key[0]} {key[1]} price held"],
                }
            )
            continue
        amount = change * price * factor
        v.physical_moved += amount
        v.lines.append(
            {
                "label": f"physical {key[0]} {key[1]}",
                "value": round(amount, 2),
                "text": f"{key[0]} {key[1]}: {_signed(change)} MWh x {price * factor:,.2f} "
                f"= {_signed(amount)} EUR",
                "sources": [_price_source(market, *key, factor)],
            }
        )

    # A pipeline supply's gas that is not delivered is not paid for either.
    for supply in portfolio.supplies:
        if supply.kind != PIPELINE or not supply.cost_eur_mwh:
            continue
        change = sum(after[supply.supply_id].flows.values()) - sum(
            before[supply.supply_id].flows.values()
        )
        if abs(change) < EPS_MWH:
            continue
        amount = -change * supply.cost_eur_mwh
        v.physical_moved += amount
        v.lines.append(
            {
                "label": f"contract {supply.supply_id}",
                "value": round(amount, 2),
                "text": f"{supply.label}: {_signed(change)} MWh at the contract price "
                f"{supply.cost_eur_mwh:,.2f} = {_signed(amount)} EUR",
                "sources": [f"supply contract {supply.contract_id or supply.supply_id} price"],
            }
        )

    # Re-align hedges per hub and month (gas days already nominated settle at cash-out).
    was_open = _by_hub_month(before, skip_through=nominated)
    now_open = _by_hub_month(after, skip_through=nominated)
    for key in sorted(set(was_open) | set(now_open), key=lambda k: (k[1], k[0])):
        change = now_open.get(key, 0.0) - was_open.get(key, 0.0)
        if abs(change) < EPS_MWH:
            continue
        trading = market.trading(key[1])
        unit = terms.trade_cost_eur_mwh if trading else terms.short_notice_premium_eur_mwh
        cost = abs(change) * unit
        v.hedge_cost += cost
        action = "sell" if change > 0 else "buy back"
        venue = "futures" if trading else "balance-of-month or day-ahead (month stopped trading)"
        v.hedge_legs.append(
            {
                "hub": key[0],
                "month": key[1],
                "action": action,
                "mwh": round(abs(change), 1),
                "venue": venue,
                "trading": trading,
                "unit_cost_eur_mwh": unit,
                "cost_eur": round(cost, 2),
            }
        )
        v.lines.append(
            {
                "label": f"hedge {key[0]} {key[1]}",
                "value": round(-cost, 2),
                "text": f"{action} {_fmt(abs(change))} MWh {key[0]} {key[1]} in {venue}: "
                f"{_fmt(abs(change))} x {unit:.2f} = {_fmt(cost)} EUR",
                "sources": [
                    _term_source(
                        terms, "trade_cost_eur_mwh" if trading else "short_notice_premium_eur_mwh"
                    )
                ],
            }
        )
    was_day = _by_hub_day(before)
    now_day = _by_hub_day(after)
    for key in sorted(set(was_day) | set(now_day), key=lambda k: (k[1], k[0])):
        if key[1] > nominated:
            continue
        change = now_day.get(key, 0.0) - was_day.get(key, 0.0)
        if abs(change) < EPS_MWH:
            continue
        price = (market.price(key[0], _month(key[1])) or 0.0) * factor
        cost = abs(change) * price * terms.cash_out_pct / 100
        v.cash_out += cost
        v.lines.append(
            {
                "label": f"cash-out {key[0]} {key[1].isoformat()}",
                "value": round(-cost, 2),
                "text": f"gas day {key[1]:%d %b} already nominated: {_fmt(abs(change))} MWh "
                f"settles at cash-out, {terms.cash_out_pct:g} % of {price:,.2f} "
                f"= {_fmt(cost)} EUR",
                "sources": [
                    _price_source(market, key[0], _month(key[1]), factor),
                    _term_source(terms, "cash_out_pct"),
                ],
            }
        )

    # Capacity, demurrage, boil-off and stranded energy: the option's less the plan's.
    def total(landings: Mapping[str, Landing], attr: str) -> float:
        return sum(getattr(item, attr) for item in landings.values())

    fees_after = sum(sum(item.fees.values()) for item in after.values())
    fees_before = sum(sum(item.fees.values()) for item in before.values())
    v.capacity_fees = fees_after - fees_before
    v.demurrage = total(after, "demurrage_eur") - total(before, "demurrage_eur")
    boil_after = sum(item.boil_off_eur for item in after.values())
    boil_before = sum(item.boil_off_eur for item in before.values())
    v.boil_off = (boil_after - boil_before) * factor
    for landing in after.values():
        for name, amount in sorted(landing.fees.items()):
            if amount > EPS_EUR:
                v.lines.append(
                    {
                        "label": f"{name.replace('_', ' ')} {landing.supply_id}",
                        "value": round(-amount, 2),
                        "text": _fee_text(name, landing, amount),
                        "sources": [landing.fee_sources.get(name) or "offer not named"],
                    }
                )
        if landing.stranded_mwh > EPS_MWH:
            price = (market.price(landing.hub, landing.stranded_month or "") or 0.0) * factor
            loss = landing.stranded_mwh * terms.stranded_discount_eur_mwh
            v.stranded += loss
            v.lines.append(
                {
                    "label": f"stranded {landing.supply_id}",
                    "value": round(-loss, 2),
                    "text": f"{_fmt(landing.stranded_mwh)} MWh of {landing.supply_id} cannot be "
                    f"landed: sold where it lies at {price:,.2f} less "
                    f"{terms.stranded_discount_eur_mwh:.2f} = {_fmt(loss)} EUR",
                    "sources": [
                        _price_source(market, landing.hub, landing.stranded_month or "", factor),
                        _term_source(terms, "stranded_discount_eur_mwh"),
                    ],
                }
            )
    for supply_id in sorted(set(after) | set(before)):
        a, b = after.get(supply_id), before.get(supply_id)
        dem = (a.demurrage_eur if a else 0.0) - (b.demurrage_eur if b else 0.0)
        boil = ((a.boil_off_eur if a else 0.0) - (b.boil_off_eur if b else 0.0)) * factor
        if abs(dem) > EPS_EUR:
            v.lines.append(
                {
                    "label": f"demurrage {supply_id}",
                    "value": round(-dem, 2),
                    "text": _demurrage_text(portfolio.supply(supply_id), a, b, dem),
                    "sources": [portfolio.supply(supply_id).demurrage_source or "voyage terms"],
                }
            )
        bmwh = (a.boil_off_mwh if a else 0.0) - (b.boil_off_mwh if b else 0.0)
        if abs(boil) <= EPS_EUR and abs(bmwh) > EPS_MWH:
            # The boil-off of the wait had no hub price to value it (``_land`` takes it as 0):
            # said, never a silent zero.
            held = a if a and a.boil_off_mwh else b
            month = _month(held.berth) if held and held.berth else ""
            hub = held.hub if held else ""
            v.lines.append(
                {
                    "label": f"boil-off {supply_id}",
                    "value": 0.0,
                    "text": f"{_signed(bmwh)} MWh boils off waiting at anchor: no {hub} {month} "
                    "price held; not valued",
                    "sources": [
                        "boil-off rate from the voyage terms",
                        f"no {hub} {month} price held",
                    ],
                }
            )
        if abs(boil) > EPS_EUR:
            v.lines.append(
                {
                    "label": f"boil-off {supply_id}",
                    "value": round(-boil, 2),
                    "text": (
                        f"{_signed(bmwh)} MWh boils off waiting at anchor: {_signed(-boil)} EUR"
                    ),
                    "sources": [
                        "boil-off rate from the voyage terms",
                        (a or b).price_source or "hub month mark",
                    ],
                }
            )

    # A slot left unused and released to the secondary market (indicative).
    for slot_id in option.releases:
        slot = portfolio.slot(slot_id)
        if slot is None or slot.release_value_eur_mwh is None:
            continue
        days = sum(1 for k in range(slot.days) if slot.start + timedelta(days=k) > nominated)
        rights = days * slot.send_out_mwh_per_day
        value = rights * slot.release_value_eur_mwh
        v.release += value
        v.lines.append(
            {
                "label": f"release {slot_id}",
                "value": round(value, 2),
                "text": f"release {slot.terminal} slot {slot_id}: {_fmt(rights)} MWh of send-out "
                f"right x {slot.release_value_eur_mwh:.2f} (indicative) = {_fmt(value)} EUR",
                "sources": [f"slot terms {slot.source or slot_id}: indicative release value"],
            }
        )
    if option.swaps:
        v.swap_cost = terms.swap_cost_eur * len(option.swaps)
        if v.swap_cost > EPS_EUR:
            v.lines.append(
                {
                    "label": "swap",
                    "value": -v.swap_cost,
                    "text": f"terminal swap cost {_fmt(v.swap_cost)} EUR",
                    "sources": [_term_source(terms, "swap_cost_eur")],
                }
            )

    # A non-firm obligation costs its penalty. A firm one short is a contract breach (flagged
    # in the base scenario by ``_check``): valued at its liquidated damages where the contract
    # data holds them, otherwise stated and left out of the P&L.
    for item in portfolio.obligations:
        short = _obligation_short(item, after, before)
        if not short:
            continue
        missed = sum(mwh for _, mwh in short)
        if not item.firm:
            unit = item.penalty_eur_mwh or 0.0
            penalty = missed * unit
            v.obligation_penalty += penalty
            v.lines.append(
                {
                    "label": f"penalty {item.obligation_id}",
                    "value": round(-penalty, 2),
                    "text": f"{item.counterparty}: {_fmt(missed)} MWh short x "
                    f"{unit:.2f} = {_fmt(penalty)} EUR",
                    "sources": [f"obligation {item.contract_id or item.obligation_id} penalty"],
                }
            )
            continue
        if item.penalty_eur_mwh is None:
            v.lines.append(
                {
                    "label": f"breach {item.obligation_id}",
                    "value": 0.0,
                    "text": f"breaks the firm delivery to {item.counterparty}: {_fmt(missed)} MWh "
                    "short; the contract's penalty is not held, so it is not in the P&L",
                    "sources": [f"obligation {item.contract_id or item.obligation_id}: no penalty"],
                }
            )
            continue
        exposure = missed * item.penalty_eur_mwh
        v.contract_exposure += exposure
        v.lines.append(
            {
                "label": f"breach {item.obligation_id}",
                "value": round(-exposure, 2),
                "text": f"breaks the firm delivery to {item.counterparty}: {_fmt(missed)} MWh "
                f"short x {item.penalty_eur_mwh:.2f} liquidated damages = {_fmt(exposure)} EUR",
                "sources": [
                    f"obligation {item.contract_id or item.obligation_id} liquidated damages"
                ],
            }
        )
    _substitute_cost(portfolio, market, option, v, scenario)
    _spot_fees(portfolio, option, v)
    for line in v.lines:
        line.setdefault("basis", "direct")
    return v


def _price_source(market: Market, hub: str, month: str, factor: float = 1.0) -> str:
    where = market.sources.get((hub.upper(), month)) or "month mark"
    text = f"{hub} {month} price: {where}"
    return text if factor == 1.0 else f"{text}, scenario x {factor:g}"


def _term_source(terms: DeskTerms, name: str) -> str:
    return f"{name}: {terms.sources.get(name) or 'desk standard'}"


def _spot_fees(portfolio: Portfolio, option: Option, v: Valuation) -> None:
    """A spot slot bought from a ``slot`` offer: its capacity charge (direct)."""

    for placement in option.placements.values():
        if not (placement.slot_id or "").startswith(SPOT_PREFIX):
            continue
        offer = next(
            (o for o in portfolio.spot_offers() if SPOT_PREFIX + o.offer_id == placement.slot_id),
            None,
        )
        if offer is None:
            continue
        slot = spot_slot(offer)
        rights = slot.days * slot.send_out_mwh_per_day
        fee = rights * offer.price_eur_mwh
        v.capacity_fees += fee
        v.lines.append(
            {
                "label": f"spot slot {offer.offer_id}",
                "value": round(-fee, 2),
                "text": f"spot slot at {offer.terminal} {offer.start:%d %b} to {offer.end:%d %b}: "
                f"{_fmt(rights)} MWh of send-out right x {offer.price_eur_mwh:.2f} = "
                f"{_fmt(fee)} EUR",
                "sources": [offer.where],
            }
        )


def _substitute_cost(
    portfolio: Portfolio, market: Market, option: Option, v: Valuation, scenario: Scenario
) -> None:
    """Substitute gas: what it costs to deliver (direct) and, for storage gas, the value it
    would have had in the month it was to be used (opportunity)."""

    factor = scenario.price_factor
    sources = {item.source_id: item for item in portfolio.substitutes}
    obligations = {item.obligation_id: item for item in portfolio.obligations}
    for cover in option.covers:
        source = sources.get(cover.source_id)
        item = obligations.get(cover.obligation_id)
        if source is None or item is None:
            continue
        cost = 0.0
        units = set()
        for day, mwh in cover.days:
            unit = source.direct_unit(market, day, factor) or 0.0
            units.add(round(unit, 4))
            cost += mwh * unit
        v.substitute_cost += cost
        parts = {
            "upstream": f"contract price {source.price_eur_mwh or 0:.2f}",
            "hub": f"{source.price_hub} month price"
            + (f" + {source.premium_eur_mwh:.2f} short notice" if source.premium_eur_mwh else ""),
            "storage": f"withdrawal fee {source.fee_eur_mwh:.2f}",
        }[source.kind]
        unit_text = (
            f"{next(iter(units)):.2f}" if len(units) == 1 else f"{min(units):.2f}-{max(units):.2f}"
        )
        ordered = [source.sources.get(k) for k in ("gas", "fee", "transport", "fx")]
        v.lines.append(
            {
                "label": f"substitute {source.source_id}",
                "value": round(-cost, 2),
                "text": f"cover {item.counterparty} at {item.point} with {_fmt(cover.mwh)} MWh of "
                f"{source.label}: {parts} + transport {source.transport_eur_mwh:.2f} = "
                f"{unit_text} EUR/MWh = {_fmt(cost)} EUR",
                "sources": [text for text in ordered if text] or [f"substitute {source.source_id}"],
            }
        )
        if source.kind == "storage":
            unit = source.forgone_unit(market, factor) or 0.0
            value = cover.mwh * unit
            v.storage_forgone += value
            v.lines.append(
                {
                    "label": f"storage gas {source.source_id}",
                    "value": round(-value, 2),
                    "basis": "opportunity",
                    "text": f"{_fmt(cover.mwh)} MWh drawn from {source.label} is not there to "
                    f"sell in {source.value_month}: x {unit:.2f} = {_fmt(value)} EUR",
                    "sources": [
                        source.sources.get("value")
                        or _price_source(market, source.price_hub or "", source.value_month or "")
                    ],
                }
            )
            v.opportunity.append(
                {
                    "kind": "storage_used",
                    "source_id": source.source_id,
                    "label": source.label,
                    "mwh": round(cover.mwh, 1),
                    "month": source.value_month,
                    "value_eur": round(-value, 2),
                    "text": f"uses {_fmt(cover.mwh)} MWh of {source.label} planned for "
                    f"{source.value_month}",
                }
            )


def _knock_on(
    portfolio: Portfolio,
    market: Market,
    v: Valuation,
    full: Valuation,
    free: Mapping[str, Landing],
    after: Mapping[str, Landing],
    before: Mapping[str, Landing],
    scenario: Scenario,
) -> None:
    """What the cargoes the option moves do to the book's other cargoes: the P&L of the
    portfolio as it lands, less the P&L had the others landed untouched."""

    knock = v.pnl - full.pnl
    hit = []
    dem_total = boil_total = 0.0
    for supply_id in sorted(after):
        if supply_id.startswith(COVER_PREFIX) or supply_id not in free:
            continue
        a, f = after[supply_id], free[supply_id]
        delay = a.hold_days - f.hold_days
        if a.flows == f.flows and a.demurrage_eur == f.demurrage_eur and not delay:
            continue
        supply = portfolio.supply(supply_id)
        dem = a.demurrage_eur - f.demurrage_eur
        boil = (a.boil_off_eur - f.boil_off_eur) * scenario.price_factor
        dem_total += dem
        boil_total += boil
        moved = (
            sum(abs(a.flows.get(d, 0.0) - f.flows.get(d, 0.0)) for d in set(a.flows) | set(f.flows))
            / 2
        )
        if delay > 0:
            text = (
                f"{supply.label} waits {delay} more gas day(s) at {a.terminal}: "
                f"{a.held_by} holds the berth; demurrage {_fmt(dem)} EUR, boil-off "
                f"{_fmt(boil)} EUR"
            )
            kind = "berth_delay"
        else:
            text = (
                f"{supply.label} at {a.terminal} finds less shared send-out or storage left: "
                f"{_fmt(moved)} MWh sent out on other days"
            )
            kind = "capacity_squeezed"
        hit.append(
            {
                "kind": kind,
                "owner": "own",
                "supply_id": supply_id,
                "label": supply.label,
                "terminal": a.terminal,
                "delay_days": max(0, delay),
                "held_by": a.held_by if delay > 0 else None,
                "demurrage_eur": round(-dem, 2),
                "boil_off_eur": round(-boil, 2),
                "mwh_moved": round(moved, 1),
                "text": text,
                "sources": [supply.demurrage_source or "voyage terms", a.price_source or "mark"],
            }
        )
    if abs(knock) <= EPS_EUR and not hit:
        return
    v.knock_on = knock
    rest = knock - dem_total - boil_total
    v.opportunity.extend(hit)
    names = ", ".join(item["label"] for item in hit) or "the book's other cargoes"
    v.lines.append(
        {
            "label": "knock-on",
            "value": round(-knock, 2),
            "basis": "opportunity",
            "text": f"knock-on on {names}: demurrage {_fmt(dem_total)} + boil-off "
            f"{_fmt(boil_total)} + hedges, send-out timing and deliveries {_fmt(rest)} "
            f"= {_fmt(knock)} EUR",
            "sources": sorted({src for item in hit for src in item["sources"]})
            or ["the portfolio as landed"],
        }
    )


def _counterparty(portfolio: Portfolio, option: Option, v: Valuation, scenario: Scenario) -> None:
    """Other companies' ships (the owner, 2026-11-26): their demurrage is never in the book's
    P&L. Where the option takes a call's berth turn, the cost is the call's negotiated quote,
    one total, entered or pending; any call that berths later than in the plan is stated,
    unvalued."""

    for quote in option.quotes:
        amount = quote["amount_eur"]
        if quote["status"] == "entered" and amount is not None:
            v.counterparty_quote += amount
        v.lines.append(
            {
                "label": f"quote {quote['call_id']}",
                "value": round(-(amount or 0.0), 2),
                "basis": "direct",
                "quote": quote["status"],
                "text": quote["text"],
                "sources": [quote["source"] or f"{quote['counterparty']} (quote to obtain)"],
            }
        )
    after = _call_waits(portfolio, option.placements, planned=False, shift=scenario.eta_shift_days)
    before = _call_waits(portfolio, {}, planned=True, shift=0)
    taken = {
        p.berth_swap[len(CALL_PREFIX) :]
        for p in option.placements.values()
        if p.berth_swap and p.berth_swap.startswith(CALL_PREFIX)
    }
    for call in sorted(portfolio.berth_calls, key=lambda c: (c.terminal, c.berth, c.call_id)):
        now, was = after.get(call.call_id), before.get(call.call_id)
        if now is None or was is None:
            continue
        delay = (now.berth - was.berth).days
        if delay <= 0:
            continue
        held_by = ", ".join(now.held_by) or None
        covered = call.call_id in taken
        text = (
            f"{call.label} ({call.party}), due at {call.terminal} on {call.berth:%d %b}, "
            f"berths {delay} gas day(s) later"
            + (f" while {held_by} holds the berth" if held_by else "")
            + ": "
            + (
                "the swap negotiated with them; its cost is their quote, not their demurrage"
                if covered
                else "their cost, not the book's; it is not in the P&L"
            )
        )
        v.counterparty.append(
            {
                "kind": "berth_delay",
                "owner": "third_party",
                "call_id": call.call_id,
                "label": call.label,
                "counterparty": call.party,
                "terminal": call.terminal,
                "delay_days": delay,
                "held_by": held_by,
                "swapped": covered,
                "in_pnl": False,
                "value_eur": None,
                "text": text,
                "sources": [call.source or "terminal line-up"],
            }
        )


def _forgone(
    portfolio: Portfolio,
    market: Market,
    terms: DeskTerms,
    option: Option,
    v: Valuation,
    scenario: Scenario,
) -> None:
    """A spare slot of the book the option uses: the value it could have had released or
    used elsewhere (its indicative release value, else the desk's value of a spare slot)."""

    nominated = market.nominated_through
    swapped = {sid for pair in option.swaps for sid in pair}
    for supply_id, placement in sorted(option.placements.items()):
        supply = portfolio.supply(supply_id)
        slot = portfolio.slot(placement.slot_id)
        if (
            slot is None
            or slot.slot_id.startswith(SPOT_PREFIX)
            or slot.slot_id == supply.slot_id
            or slot.holder is not None
            or supply_id in swapped
        ):
            continue
        days = sum(1 for k in range(slot.days) if slot.start + timedelta(days=k) > nominated)
        rights = days * slot.send_out_mwh_per_day
        if slot.release_value_eur_mwh is not None:
            unit, where = slot.release_value_eur_mwh, f"slot terms {slot.source or slot.slot_id}"
        elif terms.spare_slot_value_eur_mwh is not None:
            unit, where = (
                terms.spare_slot_value_eur_mwh,
                _term_source(terms, "spare_slot_value_eur_mwh"),
            )
        else:
            unit, where = None, "no release value or other use held"
        value = rights * unit if unit is not None else 0.0
        v.capacity_forgone += value
        text = (
            f"uses the book's spare {slot.terminal} slot {slot.slot_id}: {_fmt(rights)} MWh of "
            + (
                f"send-out right x {unit:.2f} that could have been released or used "
                f"elsewhere = {_fmt(value)} EUR"
                if unit is not None
                else "send-out right; no release value or other use is held, so the value "
                "forgone is not known and is left out"
            )
        )
        v.lines.append(
            {
                "label": f"forgone {slot.slot_id}",
                "value": round(-value, 2),
                "basis": "opportunity",
                "text": text,
                "sources": [where],
            }
        )
        v.opportunity.append(
            {
                "kind": "capacity_forgone",
                "slot_id": slot.slot_id,
                "terminal": slot.terminal,
                "mwh": round(rights, 1),
                "unit_eur_mwh": unit,
                "value_eur": round(-value, 2),
                "held": unit is not None,
                "text": text,
                "sources": [where],
            }
        )


def _fee_text(name: str, landing: Landing, amount: float) -> str:
    usage = landing.usage
    words = {
        "borrow": f"borrow {_fmt(usage.get('borrowed_mwh', 0))} MWh in tank at {landing.terminal}",
        "extra_send_out": f"extra send-out {_fmt(usage.get('extra_send_out_mwh', 0))} MWh at "
        f"{landing.terminal}",
        "extra_storage": f"extra storage {_fmt(usage.get('extra_storage_mwh_days', 0))} "
        f"MWh-days at {landing.terminal}",
        "interruptible_send_out": f"interruptible send-out "
        f"{_fmt(usage.get('interruptible_send_out_mwh', 0))} MWh at "
        f"{landing.terminal}",
        "interruptible_storage": f"interruptible storage "
        f"{_fmt(usage.get('interruptible_storage_mwh_days', 0))} "
        f"MWh-days at {landing.terminal}",
        "cover_send_out": f"extra send-out {_fmt(usage.get('cover_mwh', 0))} MWh at "
        f"{landing.terminal} to cover a pipeline curtailment",
    }
    return f"{words.get(name, name)}: {_fmt(amount)} EUR"


def _demurrage_text(
    supply: Supply, after: Landing | None, before: Landing | None, amount: float
) -> str:
    wait_a = after.wait_days if after else 0
    wait_b = before.wait_days if before else 0
    rate = f"{supply.demurrage_eur_per_day:,.0f} EUR/day"
    if supply.demurrage_note:
        rate += f" ({supply.demurrage_note})"
    return (
        f"{supply.label} waits {wait_a * 24:.0f} h at anchor (plan: {wait_b * 24:.0f} h) against "
        f"{supply.laytime_hours:.0f} h laytime at {rate}: {_signed(-amount)} EUR"
    )


def _delivered_at(item: Obligation, landings: Mapping[str, Landing]) -> dict[date, float]:
    out: dict[date, float] = {}
    for landing in landings.values():
        if item.point not in (landing.terminal, landing.hub):
            continue
        for day, mwh in landing.flows.items():
            out[day] = out.get(day, 0.0) + mwh
    return out


def _obligation_short(
    item: Obligation,
    landings: Mapping[str, Landing],
    plan: Mapping[str, Landing] | None = None,
) -> list[tuple[date, float]]:
    """The days the obligation is short, and by how much. With ``plan``, only what the
    option adds to the shortfall the plan already had (an option is not blamed for a short
    day it did not cause; that one is reported as ``short_in_plan``)."""

    delivered = _delivered_at(item, landings)
    planned = _delivered_at(item, plan) if plan is not None else None
    short = []
    for day in _days(item.start, item.end):
        gap = item.mwh_per_day - delivered.get(day, 0.0)
        if planned is not None:
            gap -= max(0.0, item.mwh_per_day - planned.get(day, 0.0))
        if gap > item.tolerance_mwh:
            short.append((day, gap))
    return short


def _check(
    portfolio: Portfolio, option: Option, base: Valuation, before: Mapping[str, Landing]
) -> None:
    """Physical possibility and contract breaches, in the base scenario, against the plan
    before the disruption. What cannot physically happen goes to ``reasons`` (the option is
    not possible); what breaks a contract goes to ``breaches`` (the option stays listed)."""

    for supply_id, placement in option.placements.items():
        supply = portfolio.supply(supply_id)
        slot = portfolio.slot(placement.slot_id)
        if supply.kind != LNG or slot is None:
            continue
        if (
            slot.slot_id != supply.slot_id
            and not any(supply_id in pair for pair in option.swaps)
            and not supply.can_divert
        ):
            why = supply.diversion_note or "its contract does not allow a diversion"
            option.breaches.append(
                {
                    "kind": "no_diversion_right",
                    "supply_id": supply_id,
                    "contract_id": supply.contract_id,
                    "counterparty": None,
                    "text": f"diverts {supply.label} to {slot.terminal} although {why}; "
                    "the penalty for a diversion without the right is not held",
                    "shortfall_mwh": None,
                    "days": [],
                    "penalty_eur_mwh": None,
                    "penalty_held": False,
                    "exposure_eur": None,
                }
            )
        landing = base.landings.get(supply_id)
        if landing is not None and landing.unhoused_mwh > EPS_MWH:
            option.feasible = False
            option.reasons.append(
                f"{supply.label} at {slot.terminal}: the tank holds "
                f"{_fmt(landing.unhoused_mwh)} MWh over the storage right from "
                f"{landing.unhoused_day:%d %b} and no storage can be bought or used there"
            )
        if landing is not None and landing.stranded_mwh > EPS_MWH:
            option.feasible = False
            option.reasons.append(
                f"{supply.label} at {slot.terminal}: {_fmt(landing.stranded_mwh)} MWh has no "
                "send-out right before the tail ends"
            )
    for item in portfolio.obligations:
        short = _obligation_short(item, base.landings, before)
        in_plan = _obligation_short(item, before)
        status = {
            "obligation_id": item.obligation_id,
            "counterparty": item.counterparty,
            "point": item.point,
            "firm": item.firm,
            "met": not short,
            "short": [{"gas_day": d.isoformat(), "mwh": round(m, 1)} for d, m in short],
            "short_in_plan": [{"gas_day": d.isoformat(), "mwh": round(m, 1)} for d, m in in_plan],
        }
        option.obligations.append(status)
        if item.firm and short:
            missed = sum(m for _, m in short)
            held = item.penalty_eur_mwh is not None
            exposure = missed * item.penalty_eur_mwh if held else None
            text = (
                f"breaks the firm delivery to {item.counterparty} at {item.point}: "
                f"{_fmt(missed)} MWh short on "
                + ", ".join(f"{d:%d %b}" for d, _ in short[:5])
                + ("..." if len(short) > 5 else "")
            )
            text += (
                f"; liquidated damages {item.penalty_eur_mwh:.2f} EUR/MWh = {_fmt(exposure)} EUR"
                if held
                else "; the contract's penalty is not held, so the P&L leaves it out"
            )
            option.breaches.append(
                {
                    "kind": "short_delivery",
                    "obligation_id": item.obligation_id,
                    "contract_id": item.contract_id,
                    "counterparty": item.counterparty,
                    "point": item.point,
                    "text": text,
                    "shortfall_mwh": round(missed, 1),
                    "days": [{"gas_day": d.isoformat(), "mwh": round(m, 1)} for d, m in short],
                    "penalty_eur_mwh": item.penalty_eur_mwh,
                    "penalty_held": held,
                    "penalty_terms": item.penalty_terms or None,
                    "exposure_eur": None if exposure is None else round(exposure, 2),
                }
            )


def _disruption(
    portfolio: Portfolio,
    option: Option,
    before: Mapping[str, Landing],
    after: Mapping[str, Landing],
) -> list[dict[str, Any]]:
    """Each normally running supply that no longer leaves where and when planned, with the
    energy moved."""

    hit = {s.supply_id for s in disrupted(portfolio)}
    out = []
    for supply in portfolio.supplies:
        if supply.supply_id in hit:
            continue
        a, b = after.get(supply.supply_id), before.get(supply.supply_id)
        if a is None or b is None:
            continue
        was = {(b.terminal, day): mwh for day, mwh in b.flows.items()}
        now = {(a.terminal, day): mwh for day, mwh in a.flows.items()}
        gone = sum(max(0.0, mwh - now.get(key, 0.0)) for key, mwh in was.items())
        if gone > EPS_MWH:
            if a.hold_days:
                cause = f"waits {a.hold_days} gas day(s) for the berth {a.held_by} takes"
            elif supply.supply_id in option.placements:
                cause = "placed elsewhere by the option"
            else:
                cause = "less shared send-out or storage left at its terminal"
            out.append(
                {
                    "supply_id": supply.supply_id,
                    "label": supply.label,
                    "kind": supply.kind,
                    "mwh": round(gone, 1),
                    "from": b.terminal,
                    "to": a.terminal,
                    "cause": cause,
                }
            )
    return out


def _flexibility(
    portfolio: Portfolio, option: Option, base: Valuation, market: Market
) -> tuple[float, float]:
    """Firm send-out still held spare after the option, and interruptible relied on."""

    used = {p.slot_id for p in option.placements.values() if p.slot_id}
    held = {s.slot_id for s in portfolio.supplies if s.slot_id}
    spare = 0.0
    nominated = market.nominated_through
    for slot in portfolio.slots:
        if slot.slot_id in used or slot.slot_id in option.releases:
            continue
        if slot.slot_id in held and slot.slot_id not in {
            portfolio.supply(sid).slot_id for sid in option.placements
        }:
            continue  # still holds its own cargo
        if slot.holder is not None and slot.slot_id in held:
            continue
        days = sum(1 for k in range(slot.days) if slot.start + timedelta(days=k) > nominated)
        spare += days * slot.send_out_mwh_per_day
    interrupt = sum(
        item.usage.get("interruptible_send_out_mwh", 0.0) for item in base.landings.values()
    )
    return spare - interrupt, interrupt


def planned_landings(portfolio: Portfolio, market: Market) -> dict[str, Landing]:
    """Every supply as the plan before the disruption lands it (the baseline)."""

    return _landings(portfolio, market, {}, planned=True, shift=0, strand=False)


def evaluate(
    portfolio: Portfolio, market: Market, terms: DeskTerms, options: list[Option]
) -> list[Scenario]:
    """Value every option in every scenario, check constraints, fill the objectives."""

    scenarios = _scenarios(portfolio, terms)
    before = _landings(portfolio, market, {}, planned=True, shift=0, strand=False)
    for option in options:
        option.scenarios = [
            _value(portfolio, market, terms, option, scenario, before) for scenario in scenarios
        ]
        option.base = option.scenarios[0]
        _check(portfolio, option, option.base, before)
        option.disrupts = _disruption(portfolio, option, before, option.base.landings)
        who = [item["supply_id"] for item in option.disrupts]
        moved = sum(item["mwh"] for item in option.disrupts)
        flexibility, interrupt = _flexibility(portfolio, option, option.base, market)
        option.disrupted_supplies = who
        option.interruptible_mwh = interrupt
        if interrupt > EPS_MWH:
            option.notes.append(
                f"relies on {_fmt(interrupt)} MWh of interruptible send-out, granted only if "
                "other terminal users leave theirs unused"
            )
        option.objectives = {
            "pnl_expected": round(option.base.pnl, 2),
            "pnl_worst": round(min(v.pnl for v in option.scenarios), 2),
            "pnl_best": round(max(v.pnl for v in option.scenarios), 2),
            "cost": round(option.base.cash_cost, 2),
            "flexibility_mwh": round(flexibility, 1),
            "disrupted_mwh": round(moved, 1),
            "disrupted_supplies": len(who),
            "contract_breaches": len(option.breaches),
            "direct_pnl_expected": round(option.base.direct_pnl, 2),
            "opportunity_cost": round(option.base.opportunity_cost, 2),
        }
        o = option.objectives
        option.score = (
            o["pnl_expected"]
            - terms.risk_weight * (o["pnl_expected"] - o["pnl_worst"])
            - terms.disruption_eur_per_mwh * o["disrupted_mwh"]
            - terms.disruption_eur_per_supply * o["disrupted_supplies"]
            + terms.flexibility_eur_per_mwh * o["flexibility_mwh"]
            - terms.breach_eur_per_contract * o["contract_breaches"]
        )
    return scenarios
