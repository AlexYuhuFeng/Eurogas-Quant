"""Comparing options: the Pareto frontier, the ranked list and the recommendations."""

from __future__ import annotations

from dataclasses import dataclass

from eurogas_quant.lng.disruption._model import (
    BEST_EXPECTED,
    CLEAN,
    EPS_EUR,
    EPS_MWH,
    OBJECTIVES,
    OVERALL,
    _fmt,
    _signed,
)
from eurogas_quant.lng.disruption.scenarios import (
    Option,
)


def _better(a: Option, b: Option) -> tuple[bool, list[str]]:
    """Whether ``a`` dominates ``b``, and the objectives where it is strictly better."""

    strictly = []
    for name, sense in OBJECTIVES:
        x, y = a.objectives[name], b.objectives[name]
        tol = 0.5 if name == "contract_breaches" else EPS_MWH if name.endswith("_mwh") else EPS_EUR
        if sense == "max":
            if x < y - tol:
                return False, []
            if x > y + tol:
                strictly.append(name)
        else:
            if x > y + tol:
                return False, []
            if x < y - tol:
                strictly.append(name)
    return bool(strictly), strictly


_OBJECTIVE_WORDS = {
    "pnl_expected": "higher expected P&L",
    "pnl_worst": "a better worst case",
    "cost": "lower cost",
    "flexibility_mwh": "more spare capacity",
    "disrupted_mwh": "disturbs less of the portfolio",
    "contract_breaches": "breaks fewer contracts",
}


def pareto(options: list[Option]) -> list[Option]:
    """Mark the feasible options no other feasible option dominates; say why for the rest."""

    # An option whose cost waits on a counterparty quote is compared with nothing until the
    # quote is entered: it can neither dominate nor be on the frontier.
    for option in options:
        if option.feasible and option.quote_pending:
            option.dominated_why = [
                "its cost waits on a quote from "
                + ", ".join(sorted({q["counterparty"] for q in option.quotes}))
            ]
    feasible = [o for o in options if o.feasible and not o.quote_pending]
    frontier = []
    for option in feasible:
        dominators = []
        for other in feasible:
            if other is option:
                continue
            wins, where = _better(other, option)
            if wins:
                dominators.append((other, where))
        if not dominators:
            option.on_frontier = True
            frontier.append(option)
            continue
        best, where = max(dominators, key=lambda pair: (pair[0].score, pair[0].key))
        option.dominated_by = best.option_id
        option.dominated_why = [_OBJECTIVE_WORDS[name] for name in where]
    return frontier


def _order_key(option: Option) -> tuple:
    """Best first: an option whose cost is known before one waiting on a counterparty quote,
    then score (the named ordering weights), fewer contracts broken, the frontier, fewer
    supplies moved, then the lexically first key, so the order is deterministic."""

    return (
        option.quote_pending,
        -round(option.score, 2),
        len(option.breaches),
        not option.on_frontier,
        option.objectives.get("disrupted_supplies", 0),
        option.key,
    )


def rank(options: list[Option]) -> list[Option]:
    """Number the possible options best first; a physically impossible option has no rank."""

    possible = sorted((o for o in options if o.feasible), key=_order_key)
    for place, option in enumerate(possible, start=1):
        option.rank = place
    for option in options:
        if not option.feasible:
            option.rank = None
    return possible


@dataclass(frozen=True)
class Recommendation:
    """One recommended option, the basis it is recommended on and the one-line reason."""

    basis: str
    option: Option
    reason: str


def _consequence_words(option: Option) -> str:
    parts = []
    for item in option.breaches:
        if item["kind"] == "short_delivery":
            exposure = (
                f"liquidated damages {_fmt(item['exposure_eur'])} EUR in the P&L"
                if item["penalty_held"]
                else "penalty not held, not in the P&L"
            )
            parts.append(
                f"breaks the firm delivery to {item['counterparty']} "
                f"({_fmt(item['shortfall_mwh'])} MWh short; {exposure})"
            )
        else:
            parts.append(item["text"].split(";")[0])
    if option.disrupts:
        moved = ", ".join(f"{d['label']} {_fmt(d['mwh'])} MWh" for d in option.disrupts)
        parts.append(f"moves supplies running to plan ({moved})")
    for quote in option.quotes:
        if quote["status"] == "entered":
            parts.append(f"pays {quote['counterparty']}'s quote of {_fmt(quote['amount_eur'])} EUR")
    if option.approvals:
        parts.append("needs the terminal's approval")
    return "; ".join(parts)


def recommend_set(options: list[Option]) -> list[Recommendation]:
    """The recommended options, each named once on the first basis it earns:

    * ``clean``: the best ranked option that breaks no contract and moves nothing running to
      plan;
    * ``best_expected``: the highest expected P&L among options that break no contract (it
      may move other cargoes, and says which);
    * ``overall``: the best ranked of all possible options, breaches included.

    An option whose cost waits on a counterparty quote is not recommended until the quote is
    entered. The trader decides; none is chosen for them."""

    possible = sorted((o for o in options if o.feasible and not o.quote_pending), key=_order_key)
    keeps = [o for o in possible if not o.breaches]
    by_value = sorted(keeps, key=lambda o: (-o.objectives["pnl_expected"], _order_key(o)))
    picks = (
        (CLEAN, [o for o in keeps if not o.disrupts]),
        (BEST_EXPECTED, by_value),
        (OVERALL, possible),
    )
    out: list[Recommendation] = []
    seen: set[str] = set()
    for basis, pool in picks:
        if not pool or pool[0].option_id in seen:
            continue
        best = pool[0]
        seen.add(best.option_id)
        o = best.objectives
        figures = f"expected {_signed(o['pnl_expected'])} EUR, worst {_signed(o['pnl_worst'])} EUR"
        consequence = _consequence_words(best)
        tail = f"; it {consequence}." if consequence else "."
        if basis == CLEAN:
            reason = (
                "Best ranked option that breaks no contract and moves no cargo running to "
                f"plan: {figures}."
            )
        elif basis == BEST_EXPECTED:
            reason = f"Highest expected P&L that breaks no contract: {figures}{tail}"
        else:
            reason = f"Best ranked of all possible options: {figures}{tail}"
        out.append(Recommendation(basis, best, reason))
    for item in out:
        item.option.recommended_as.append(item.basis)
        item.option.recommended_why.append(item.reason)
    return out


def recommend(frontier: list[Option]) -> Option | None:
    """The first recommendation among ``frontier`` (kept for callers of LNG-3)."""

    chosen = recommend_set(frontier)
    for item in frontier:
        item.recommended_as.clear()
        item.recommended_why.clear()
    return chosen[0].option if chosen else None
