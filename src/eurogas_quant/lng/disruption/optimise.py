"""The whole run: cover options for what no option lands, and the optimised result."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date

from eurogas_quant.lng.disruption._model import (
    EPS_MWH,
    MAX_COMBINATIONS,
    DeskTerms,
    Market,
    Portfolio,
    SubstituteSource,
    Supply,
)
from eurogas_quant.lng.disruption.berths import (
    disrupted,
)
from eurogas_quant.lng.disruption.impact import (
    _obligation_short,
    evaluate,
    planned_landings,
)
from eurogas_quant.lng.disruption.landing import (
    Cover,
)
from eurogas_quant.lng.disruption.ranking import (
    Recommendation,
    pareto,
    rank,
    recommend_set,
)
from eurogas_quant.lng.disruption.scenarios import (
    Option,
    Scenario,
    _option_id,
    generate,
)


@dataclass
class Result:
    disrupted: list[Supply]
    options: list[Option]
    scenarios: list[Scenario]
    frontier: list[Option]
    #: The first of the recommended set (kept for LNG-3 readers); ``None`` when nothing is
    #: possible or nothing is disrupted.
    recommended: Option | None
    terms: DeskTerms
    recommended_set: list[Recommendation] = field(default_factory=list)

    def recommended_keys(self) -> list[list[str]]:
        """``[[basis, key], ...]``: what a notice about the recommended set is about."""

        return [[item.basis, item.option.key] for item in self.recommended_set]

    def digest(self) -> str:
        """What a notice is about: what is disrupted, the recommended set and the frontier
        (so a disruption with no workable option and its clearing are told apart)."""

        body = {
            "disrupted": sorted(s.supply_id for s in self.disrupted),
            "recommended": self.recommended_keys(),
            "frontier": sorted(o.key for o in self.frontier),
        }
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:20]

    def option(self, option_id: str) -> Option | None:
        for option in self.options:
            if option.option_id == option_id:
                return option
        return None


def _cover_days(
    source: SubstituteSource,
    short: list[tuple[date, float]],
    market: Market,
    taken: Mapping[date, float] | None = None,
) -> tuple[tuple[date, float], ...]:
    days = []
    total = 0.0
    for day, mwh in short:
        if not source.covers(day) or source.direct_unit(market, day) is None:
            continue
        amount = min(mwh - (taken or {}).get(day, 0.0), source.max_mwh_per_day)
        if source.max_mwh:
            amount = min(amount, source.max_mwh - total)
        if amount > EPS_MWH:
            days.append((day, amount))
            total += amount
    return tuple(days)


def _unit_cost(source: SubstituteSource, market: Market, day: date) -> float:
    return (source.direct_unit(market, day) or 0.0) + (source.forgone_unit(market) or 0.0)


def cover_options(portfolio: Portfolio, market: Market, options: list[Option]) -> list[Option]:
    """For each possible option that leaves a delivery obligation short, the same option with
    the shortfall covered from substitute gas (LNG-4): from each source that reaches the
    obligation's point alone, and, where several do, from all of them cheapest first."""

    out: list[Option] = []
    if not portfolio.substitutes:
        return out
    for option in options:
        if not option.feasible or option.base is None or option.covers:
            continue
        covers: list[tuple[str, str, tuple[Cover, ...]]] = []
        for item in portfolio.obligations:
            short = _obligation_short(
                item, option.base.landings, planned_landings(portfolio, market)
            )
            if not short:
                continue
            fits = [
                src
                for src in sorted(portfolio.substitutes, key=lambda x: x.source_id)
                if src.point.upper() in (item.point.upper(), item.hub.upper())
            ]
            for src in fits:
                days = _cover_days(src, short, market)
                if days:
                    covers.append(
                        (
                            f"cover:{src.source_id}",
                            f"cover {item.counterparty} from {src.label}",
                            (Cover(src.source_id, item.obligation_id, days),),
                        )
                    )
            if len(fits) > 1:
                merit = sorted(
                    fits, key=lambda x: (_unit_cost(x, market, short[0][0]), x.source_id)
                )
                taken: dict[date, float] = {}
                parts = []
                for src in merit:
                    days = _cover_days(src, short, market, taken)
                    if days:
                        parts.append(Cover(src.source_id, item.obligation_id, days))
                        for day, mwh in days:
                            taken[day] = taken.get(day, 0.0) + mwh
                if len(parts) > 1:
                    covers.append(
                        (
                            "cover:merit",
                            f"cover {item.counterparty} cheapest first from "
                            + " then ".join(
                                next(x.label for x in fits if x.source_id == c.source_id)
                                for c in parts
                            ),
                            tuple(parts),
                        )
                    )
        for suffix, words, chosen in covers:
            key = f"{option.key} + {suffix}"
            out.append(
                Option(
                    option_id=_option_id(key),
                    key=key,
                    kind="substitute",
                    title=f"{option.title}; {words}",
                    placements=dict(option.placements),
                    releases=option.releases,
                    swaps=option.swaps,
                    covers=chosen,
                    notes=list(option.notes),
                    quotes=[dict(q) for q in option.quotes],
                    approvals=list(option.approvals),
                    approval_requests=[dict(r) for r in option.approval_requests],
                )
            )
    return out[:MAX_COMBINATIONS]


def optimise(portfolio: Portfolio, market: Market, terms: DeskTerms | None = None) -> Result:
    """Generate, value, constrain and rank the options for the portfolio's disruptions."""

    terms = terms or DeskTerms()
    options = generate(portfolio, market, terms)
    scenarios = evaluate(portfolio, market, terms, options)
    covered = cover_options(portfolio, market, options)
    if covered:
        evaluate(portfolio, market, terms, covered)
        options.extend(covered)
    frontier = pareto(options)
    rank(options)
    chosen = recommend_set(options)
    # The ranked possible options first, then those that cannot physically happen.
    options.sort(key=lambda o: (not o.feasible, o.rank or 0, o.key))
    return Result(
        disrupted=disrupted(portfolio),
        options=options,
        scenarios=scenarios,
        frontier=sorted(frontier, key=lambda o: (-o.score, o.key)),
        recommended=chosen[0].option if chosen else None,
        terms=terms,
        recommended_set=chosen,
    )
