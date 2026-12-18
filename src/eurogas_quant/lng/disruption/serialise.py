"""Plain dictionaries of placements, options and results for the API."""

from __future__ import annotations

from typing import Any

from eurogas_quant.lng.disruption._model import (
    OBJECTIVES,
    Portfolio,
)
from eurogas_quant.lng.disruption.optimise import (
    Result,
)
from eurogas_quant.lng.disruption.scenarios import (
    Option,
)


def placement_legs(portfolio: Portfolio, option: Option) -> list[dict[str, Any]]:
    """Each supply's leg in the option: terminal, slot days, capacity borrowed, bought,
    returned, waiting and demurrage, as the base scenario lands it."""

    base = option.base
    legs = []
    for supply_id in sorted(option.placements):
        placement = option.placements[supply_id]
        supply = portfolio.supply(supply_id)
        landing = base.landings.get(supply_id) if base else None
        slot = portfolio.slot(placement.slot_id)
        flows = sorted((landing.flows if landing else {}).items())
        legs.append(
            {
                "supply_id": supply_id,
                "label": supply.label,
                "kind": supply.kind,
                "terminal": None if slot is None else slot.terminal,
                "hub": None if slot is None else slot.hub,
                "slot_id": placement.slot_id,
                "moved": slot is not None and placement.slot_id != supply.slot_id,
                "arrival": None if placement.arrival is None else placement.arrival.isoformat(),
                "berth": None
                if landing is None or landing.berth is None
                else landing.berth.isoformat(),
                "wait_hours": 0 if landing is None else landing.wait_days * 24,
                # The terminal's berth rule as applied (the owner, 2026-11-26).
                "on_time": None if landing is None or slot is None else not landing.late,
                "berth_priority": None if landing is None or slot is None else landing.priority,
                "held_by": None if landing is None else landing.held_by,
                "laytime_from": None if landing is None or slot is None else landing.laytime_from,
                "laytime_wait_hours": 0 if landing is None else landing.laytime_wait_days * 24,
                "berth_swap": placement.berth_swap,
                "berth_rule": None
                if slot is None
                else portfolio.berth_rule(slot.terminal).as_dict(),
                "send_out_first": flows[0][0].isoformat() if flows else None,
                "send_out_last": flows[-1][0].isoformat() if flows else None,
                "send_out_mwh": round(sum(m for _, m in flows), 1),
                "borrowed": [
                    {"gas_day": d.isoformat(), "mwh": round(m, 1)} for d, m in placement.borrow
                ],
                "returned": None
                if landing is None or landing.returned is None
                else {
                    "gas_day": landing.returned[0].isoformat(),
                    "mwh": round(landing.returned[1], 1),
                },
                "covered": [
                    {"gas_day": d.isoformat(), "mwh": round(m, 1)} for d, m in placement.cover
                ],
                "usage": {k: round(v, 1) for k, v in (landing.usage if landing else {}).items()},
                "fees_eur": {k: round(v, 2) for k, v in (landing.fees if landing else {}).items()},
                "demurrage_eur": 0.0 if landing is None else round(landing.demurrage_eur, 2),
                "boil_off_mwh": 0.0 if landing is None else round(landing.boil_off_mwh, 1),
                "send_out": [{"gas_day": d.isoformat(), "mwh": round(m, 1)} for d, m in flows],
            }
        )
    return legs


def option_dict(portfolio: Portfolio, option: Option, *, detail: bool = False) -> dict[str, Any]:
    base = option.base
    out: dict[str, Any] = {
        "option_id": option.option_id,
        "key": option.key,
        "kind": option.kind,
        "title": option.title,
        "feasible": option.feasible,
        "possible": option.feasible,
        "rank": option.rank,
        "flags": option.flags,
        "breaches": [dict(item) for item in option.breaches],
        "disrupts": [dict(item) for item in option.disrupts],
        "recommended_as": list(option.recommended_as),
        "recommended_why": list(option.recommended_why),
        "reasons": list(option.reasons),
        "notes": list(option.notes),
        "on_frontier": option.on_frontier,
        "dominated_by": option.dominated_by,
        "dominated_why": list(option.dominated_why),
        "objectives": dict(option.objectives),
        "score": round(option.score, 2),
        "affects_other_supplies": list(option.disrupted_supplies),
        "interruptible_mwh": round(option.interruptible_mwh, 1),
        "releases": list(option.releases),
        "swaps": [list(pair) for pair in option.swaps],
        "covers": [
            {
                "source_id": c.source_id,
                "obligation_id": c.obligation_id,
                "mwh": round(c.mwh, 1),
                "days": [{"gas_day": d.isoformat(), "mwh": round(m, 1)} for d, m in c.days],
            }
            for c in option.covers
        ],
        "direct_pnl_expected": None if base is None else round(base.direct_pnl, 2),
        "opportunity_cost_expected": None if base is None else round(base.opportunity_cost, 2),
        "opportunity": [] if base is None else [dict(item) for item in base.opportunity],
        # Other companies (the owner, 2026-11-26): a negotiated quote where the option takes
        # their berth turn, and their ships it berths later, stated and never in the P&L.
        "quotes": [dict(q) for q in option.quotes],
        "approvals": list(option.approvals),
        "approval_requests": [dict(r) for r in option.approval_requests],
        "counterparty_effects": [] if base is None else [dict(item) for item in base.counterparty],
        "obligations": list(option.obligations),
        "scenarios": [
            {
                "scenario_id": v.scenario.scenario_id,
                "label": v.scenario.label,
                "pnl": round(v.pnl, 2),
                "direct_pnl": round(v.direct_pnl, 2),
                "opportunity_cost": round(v.opportunity_cost, 2),
            }
            for v in option.scenarios
        ],
        "hedge_legs": [] if base is None else list(base.hedge_legs),
        "legs": placement_legs(portfolio, option),
    }
    if detail and base is not None:
        out["components"] = base.components()
        out["arithmetic"] = list(base.lines)
        out["scenario_detail"] = [
            {
                "scenario_id": v.scenario.scenario_id,
                "label": v.scenario.label,
                "pnl": round(v.pnl, 2),
                "components": v.components(),
                "arithmetic": v.lines,
            }
            for v in option.scenarios[1:]
        ]
    return out


def result_dict(portfolio: Portfolio, result: Result) -> dict[str, Any]:
    terms = result.terms
    return {
        "disrupted": [
            {
                "supply_id": s.supply_id,
                "label": s.label,
                "kind": s.kind,
                "arrival": None if s.arrival is None else s.arrival.isoformat(),
                "slot_id": s.slot_id,
                "terminal": s.terminal or s.point,
                "eta_confidence": s.eta_confidence,
                "curtailed": [
                    {"gas_day": d.isoformat(), "mwh": round(m, 1)} for d, m in s.curtailed
                ],
            }
            for s in result.disrupted
        ],
        "scenarios": [
            {
                "scenario_id": s.scenario_id,
                "label": s.label,
                "eta_shift_days": s.eta_shift_days,
                "price_factor": s.price_factor,
            }
            for s in result.scenarios
        ],
        "objectives": [{"name": name, "sense": sense} for name, sense in OBJECTIVES],
        "valuation": "P&L = direct P&L - opportunity cost: the direct effect of the cargoes "
        "the option places, the capacity it buys, the gas it brings in and any negotiated "
        "quote it pays another company for its berth turn, less what it costs the rest of the "
        "portfolio (a berth turn it takes from a cargo of the book, shared send-out or storage "
        "it leaves short, a spare slot's value forgone, storage gas not there when planned). "
        "Another company's demurrage is never counted: a swap with its berth turn is costed "
        "at its quote, one total, and is pending until the quote is entered",
        "berth_rules": [
            portfolio.berth_rule(terminal).as_dict()
            for terminal in sorted({slot.terminal for slot in portfolio.slots})
        ],
        "options": [option_dict(portfolio, o) for o in result.options],
        "frontier": [o.option_id for o in result.frontier],
        "recommended": None if result.recommended is None else result.recommended.option_id,
        "recommended_set": [
            {
                "option_id": item.option.option_id,
                "key": item.option.key,
                "title": item.option.title,
                "basis": item.basis,
                "reason": item.reason,
            }
            for item in result.recommended_set
        ],
        "digest": result.digest(),
        "preference": {
            "use": "ordering only: the weights rank the options and pick the recommended set; "
            "they never exclude an option, and the trader decides",
            "risk_weight": terms.risk_weight,
            "disruption_eur_per_mwh": terms.disruption_eur_per_mwh,
            "disruption_eur_per_supply": terms.disruption_eur_per_supply,
            "flexibility_eur_per_mwh": terms.flexibility_eur_per_mwh,
            "breach_eur_per_contract": terms.breach_eur_per_contract,
            "spare_slot_value_eur_mwh": terms.spare_slot_value_eur_mwh,
            "rule": "score = expected - risk_weight x (expected - worst) - "
            "disruption_eur_per_mwh x disrupted MWh - disruption_eur_per_supply x "
            "supplies disturbed + flexibility_eur_per_mwh x spare MWh - "
            "breach_eur_per_contract x contracts broken",
            "sources": dict(terms.sources),
        },
        "costs": {
            "trade_cost_eur_mwh": terms.trade_cost_eur_mwh,
            "short_notice_premium_eur_mwh": terms.short_notice_premium_eur_mwh,
            "cash_out_pct": terms.cash_out_pct,
            "stranded_discount_eur_mwh": terms.stranded_discount_eur_mwh,
            "price_shock_pct": terms.price_shock_pct,
        },
    }
