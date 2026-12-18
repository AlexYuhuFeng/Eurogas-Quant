"""EFET Master Agreement close-out netting credit engine and liquidity-constrained hedge selector.

Pure domain module (zero DB/HTTP dependencies):
- ``compute_efet_netted_credit`` nets offsetting positive and negative MTM
  exposures within the same ``(counterparty, netting_set_id)`` when EFET
  close-out netting is enabled, versus gross positive-only exposure when
  disabled, and fails closed on counterparties without a configured credit limit.
- ``select_optimal_hedge_venue`` compares cleared exchange hedging (spread + IM
  funding + stress VM cash liquidity requirement) against bilateral OTC hedging
  (spread + EFET stress credit usage) and recommends an optimal split/venue with
  ``human_review_required=True`` (Rule 8: advisory only, never auto-executes).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def _require_finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return num


@dataclass(frozen=True)
class CounterpartyExposure:
    """Single trade/position MTM exposure toward a counterparty inside a netting set."""

    counterparty: str
    netting_set_id: str
    mtm_eur: float
    trade_id: str = ""


@dataclass(frozen=True)
class CounterpartyCreditLimit:
    """Approved credit line and EFET close-out netting status for a counterparty."""

    counterparty: str
    credit_limit_eur: float
    efet_netting_enabled: bool = True
    collateral_held_eur: float = 0.0


@dataclass(frozen=True)
class CounterpartyCreditResult:
    """Netted/gross credit exposure, utilization, headroom, and breach state."""

    counterparty: str
    efet_netting_enabled: bool
    gross_positive_exposure_eur: float
    netted_exposure_eur: float
    netting_benefit_eur: float
    collateral_held_eur: float
    effective_exposure_eur: float
    credit_limit_eur: float
    utilization_pct: float
    headroom_eur: float
    breached: bool
    status: str
    netting_sets: dict[str, float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "counterparty": self.counterparty,
            "efet_netting_enabled": self.efet_netting_enabled,
            "gross_positive_exposure_eur": self.gross_positive_exposure_eur,
            "netted_exposure_eur": self.netted_exposure_eur,
            "netting_benefit_eur": self.netting_benefit_eur,
            "collateral_held_eur": self.collateral_held_eur,
            "effective_exposure_eur": self.effective_exposure_eur,
            "credit_limit_eur": self.credit_limit_eur,
            "utilization_pct": self.utilization_pct,
            "headroom_eur": self.headroom_eur,
            "breached": self.breached,
            "status": self.status,
            "netting_sets": dict(self.netting_sets),
        }


@dataclass(frozen=True)
class EfetCreditSummary:
    """Portfolio-level EFET credit netting summary across all counterparties."""

    by_counterparty: dict[str, CounterpartyCreditResult]
    total_gross_exposure_eur: float
    total_netted_exposure_eur: float
    total_netting_benefit_eur: float
    breached_counterparties: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "by_counterparty": {k: v.as_dict() for k, v in sorted(self.by_counterparty.items())},
            "total_gross_exposure_eur": self.total_gross_exposure_eur,
            "total_netted_exposure_eur": self.total_netted_exposure_eur,
            "total_netting_benefit_eur": self.total_netting_benefit_eur,
            "breached_counterparties": list(self.breached_counterparties),
        }


def compute_efet_netted_credit(
    exposures: Sequence[CounterpartyExposure],
    credit_limits: Sequence[CounterpartyCreditLimit] | Mapping[str, CounterpartyCreditLimit],
) -> EfetCreditSummary:
    """Compute per-counterparty EFET netted vs gross positive-only credit utilization.

    When ``efet_netting_enabled=True`` for a counterparty, positive and negative
    MTMs within the same ``(counterparty, netting_set_id)`` offset each other
    before flooring each netting set at zero. Different netting sets never net
    against each other. Counterparties without a configured limit fail closed
    with ``credit_limit_eur=0.0`` and ``efet_netting_enabled=False``.
    """

    if isinstance(credit_limits, Mapping):
        limits_by_cp: dict[str, CounterpartyCreditLimit] = dict(credit_limits)
    else:
        limits_by_cp = {lim.counterparty: lim for lim in credit_limits}

    for cp, lim in limits_by_cp.items():
        if _require_finite(f"credit_limit_eur[{cp}]", lim.credit_limit_eur) < 0.0:
            raise ValueError(f"credit_limit_eur for {cp!r} must be non-negative")
        if _require_finite(f"collateral_held_eur[{cp}]", lim.collateral_held_eur) < 0.0:
            raise ValueError(f"collateral_held_eur for {cp!r} must be non-negative")

    grouped: dict[str, dict[str, list[float]]] = {cp: {} for cp in limits_by_cp}
    for exp in exposures:
        mtm = _require_finite(f"mtm_eur[{exp.counterparty}]", exp.mtm_eur)
        cp_sets = grouped.setdefault(exp.counterparty, {})
        cp_sets.setdefault(exp.netting_set_id, []).append(mtm)

    results: dict[str, CounterpartyCreditResult] = {}
    breached_list: list[str] = []

    for cp in sorted(grouped):
        limit_cfg = limits_by_cp.get(cp)
        if limit_cfg is None:
            credit_limit = 0.0
            netting_enabled = False
            collateral = 0.0
        else:
            credit_limit = float(limit_cfg.credit_limit_eur)
            netting_enabled = bool(limit_cfg.efet_netting_enabled)
            collateral = float(limit_cfg.collateral_held_eur)

        gross_positive = 0.0
        netted_total = 0.0
        netting_set_breakdown: dict[str, float] = {}

        for ns_id, mtms in sorted(grouped[cp].items()):
            ns_gross = sum(max(0.0, m) for m in mtms)
            gross_positive += ns_gross
            if netting_enabled:
                ns_exposure = max(0.0, sum(mtms))
            else:
                ns_exposure = ns_gross
            netted_total += ns_exposure
            netting_set_breakdown[ns_id] = ns_exposure

        netting_benefit = gross_positive - netted_total
        effective_exposure = max(0.0, netted_total - collateral)
        headroom = credit_limit - effective_exposure
        breached = effective_exposure > credit_limit + 1e-9

        if credit_limit > 0.0:
            utilization_pct = (effective_exposure / credit_limit) * 100.0
        else:
            utilization_pct = 100.0 if effective_exposure > 1e-9 else 0.0

        if breached:
            status = "BREACH"
            breached_list.append(cp)
        elif utilization_pct >= 80.0:
            status = "WARNING"
        else:
            status = "OK"

        results[cp] = CounterpartyCreditResult(
            counterparty=cp,
            efet_netting_enabled=netting_enabled,
            gross_positive_exposure_eur=gross_positive,
            netted_exposure_eur=netted_total,
            netting_benefit_eur=netting_benefit,
            collateral_held_eur=collateral,
            effective_exposure_eur=effective_exposure,
            credit_limit_eur=credit_limit,
            utilization_pct=utilization_pct,
            headroom_eur=headroom,
            breached=breached,
            status=status,
            netting_sets=netting_set_breakdown,
        )

    return EfetCreditSummary(
        by_counterparty=results,
        total_gross_exposure_eur=sum(r.gross_positive_exposure_eur for r in results.values()),
        total_netted_exposure_eur=sum(r.netted_exposure_eur for r in results.values()),
        total_netting_benefit_eur=sum(r.netting_benefit_eur for r in results.values()),
        breached_counterparties=tuple(breached_list),
    )


@dataclass(frozen=True)
class HedgeVenueRecommendation:
    """Advisory optimal hedge allocation between cleared (ICE/EEX) and bilateral OTC."""

    recommended_venue: str
    feasible: bool
    hedge_mwh: float
    cleared_mwh: float
    otc_mwh: float
    unhedged_shortfall_mwh: float
    cleared_all_in_eur_mwh: float
    otc_all_in_eur_mwh: float
    cleared_im_eur: float
    cleared_stress_vm_eur: float
    cleared_cash_required_eur: float
    cleared_total_cost_eur: float
    otc_credit_used_eur: float
    otc_total_cost_eur: float
    total_hedge_cost_eur: float
    human_review_required: bool
    rationale: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "recommended_venue": self.recommended_venue,
            "feasible": self.feasible,
            "hedge_mwh": self.hedge_mwh,
            "cleared_mwh": self.cleared_mwh,
            "otc_mwh": self.otc_mwh,
            "unhedged_shortfall_mwh": self.unhedged_shortfall_mwh,
            "cleared_all_in_eur_mwh": self.cleared_all_in_eur_mwh,
            "otc_all_in_eur_mwh": self.otc_all_in_eur_mwh,
            "cleared_im_eur": self.cleared_im_eur,
            "cleared_stress_vm_eur": self.cleared_stress_vm_eur,
            "cleared_cash_required_eur": self.cleared_cash_required_eur,
            "cleared_total_cost_eur": self.cleared_total_cost_eur,
            "otc_credit_used_eur": self.otc_credit_used_eur,
            "otc_total_cost_eur": self.otc_total_cost_eur,
            "total_hedge_cost_eur": self.total_hedge_cost_eur,
            "human_review_required": self.human_review_required,
            "rationale": self.rationale,
        }


def select_optimal_hedge_venue(
    *,
    hedge_mwh: float,
    mark_price: float,
    cleared_spread_eur_mwh: float,
    otc_spread_eur_mwh: float,
    cleared_im_rate_pct: float,
    stress_price_shock_pct: float,
    available_cash_liquidity_eur: float,
    available_otc_credit_eur: float,
    funding_rate_pct: float,
    horizon_days: int,
) -> HedgeVenueRecommendation:
    """Recommend an optimal cleared vs bilateral OTC hedge split under cash & credit limits.

    Evaluates:
    - Cleared (ICE/EEX): all-in cost = ``cleared_spread + IM funding over horizon``;
      cash requirement = ``IM + stress VM`` bounded by ``available_cash_liquidity_eur``.
    - Bilateral OTC (EFET): all-in cost = ``otc_spread``; stress credit usage
      bounded by ``available_otc_credit_eur``.

    Always sets ``human_review_required=True`` (Rule 8: advisory only).
    """

    qty = _require_finite("hedge_mwh", hedge_mwh)
    price = _require_finite("mark_price", mark_price)
    c_spread = _require_finite("cleared_spread_eur_mwh", cleared_spread_eur_mwh)
    o_spread = _require_finite("otc_spread_eur_mwh", otc_spread_eur_mwh)
    im_pct = _require_finite("cleared_im_rate_pct", cleared_im_rate_pct)
    shock_pct = _require_finite("stress_price_shock_pct", stress_price_shock_pct)
    cash_avail = _require_finite("available_cash_liquidity_eur", available_cash_liquidity_eur)
    credit_avail = _require_finite("available_otc_credit_eur", available_otc_credit_eur)
    funding_pct = _require_finite("funding_rate_pct", funding_rate_pct)
    days = int(_require_finite("horizon_days", horizon_days))

    if qty < 0.0:
        raise ValueError(f"hedge_mwh must be non-negative, got {qty}")
    if price <= 0.0:
        raise ValueError(f"mark_price must be strictly positive, got {price}")
    if c_spread < 0.0 or o_spread < 0.0:
        raise ValueError("Spreads must be non-negative")
    if not (0.0 <= im_pct <= 100.0) or not (0.0 <= shock_pct <= 100.0):
        raise ValueError("cleared_im_rate_pct and stress_price_shock_pct must be in [0, 100]")
    if cash_avail < 0.0 or credit_avail < 0.0 or funding_pct < 0.0 or days < 0:
        raise ValueError("Liquidity, credit, funding rate, and horizon_days must be non-negative")

    im_per_mwh = price * (im_pct / 100.0)
    stress_vm_per_mwh = price * (shock_pct / 100.0)
    cleared_cash_per_mwh = im_per_mwh + stress_vm_per_mwh
    im_funding_per_mwh = im_per_mwh * (funding_pct / 100.0) * (days / 365.0)
    cleared_all_in = c_spread + im_funding_per_mwh

    otc_credit_per_mwh = price * (shock_pct / 100.0)
    otc_all_in = o_spread

    max_cleared = (
        qty if cleared_cash_per_mwh <= 0.0 else min(qty, cash_avail / cleared_cash_per_mwh)
    )
    max_otc = qty if otc_credit_per_mwh <= 0.0 else min(qty, credit_avail / otc_credit_per_mwh)

    if cleared_all_in <= otc_all_in:
        cleared_mwh = max_cleared
        otc_mwh = min(qty - cleared_mwh, max_otc)
        cheaper = "cleared"
    else:
        otc_mwh = max_otc
        cleared_mwh = min(qty - otc_mwh, max_cleared)
        cheaper = "otc"

    shortfall = max(0.0, qty - cleared_mwh - otc_mwh)
    feasible = shortfall <= 1e-6

    if qty <= 1e-9:
        venue = "NONE"
        rationale = "Zero hedge volume requested."
    elif not feasible:
        venue = "CONSTRAINED_PARTIAL"
        rationale = (
            f"Combined cash liquidity and OTC credit cover {cleared_mwh + otc_mwh:,.1f} of "
            f"{qty:,.1f} MWh ({shortfall:,.1f} MWh shortfall); escalate to treasury/credit."
        )
    elif cleared_mwh > 1e-9 and otc_mwh <= 1e-9:
        venue = "CLEARED"
        rationale = (
            f"Cleared venue is cheaper all-in ({cleared_all_in:.4f} vs {otc_all_in:.4f} EUR/MWh) "
            "and fits within available cash liquidity for IM + stress VM."
        )
    elif otc_mwh > 1e-9 and cleared_mwh <= 1e-9:
        venue = "BILATERAL_OTC"
        if cheaper == "otc":
            rationale = (
                f"Bilateral OTC is cheaper all-in ({otc_all_in:.4f} vs {cleared_all_in:.4f} "
                "EUR/MWh) and fits within available EFET credit headroom."
            )
        else:
            rationale = (
                "Cleared cash liquidity is exhausted; full hedge routed to bilateral OTC within "
                "available EFET credit headroom."
            )
    else:
        venue = "SPLIT"
        constraint = "cash liquidity" if cheaper == "cleared" else "EFET OTC credit"
        rationale = (
            f"Preferred venue ({cheaper}) capped by {constraint}; optimal split places "
            f"{cleared_mwh:,.1f} MWh cleared and {otc_mwh:,.1f} MWh bilateral OTC."
        )

    cleared_im = cleared_mwh * im_per_mwh
    cleared_stress_vm = cleared_mwh * stress_vm_per_mwh
    cleared_cash_req = cleared_mwh * cleared_cash_per_mwh
    cleared_cost = cleared_mwh * cleared_all_in
    otc_credit_used = otc_mwh * otc_credit_per_mwh
    otc_cost = otc_mwh * otc_all_in

    return HedgeVenueRecommendation(
        recommended_venue=venue,
        feasible=feasible,
        hedge_mwh=qty,
        cleared_mwh=cleared_mwh,
        otc_mwh=otc_mwh,
        unhedged_shortfall_mwh=shortfall,
        cleared_all_in_eur_mwh=cleared_all_in,
        otc_all_in_eur_mwh=otc_all_in,
        cleared_im_eur=cleared_im,
        cleared_stress_vm_eur=cleared_stress_vm,
        cleared_cash_required_eur=cleared_cash_req,
        cleared_total_cost_eur=cleared_cost,
        otc_credit_used_eur=otc_credit_used,
        otc_total_cost_eur=otc_cost,
        total_hedge_cost_eur=cleared_cost + otc_cost,
        human_review_required=True,
        rationale=rationale,
    )


__all__ = [
    "CounterpartyCreditLimit",
    "CounterpartyCreditResult",
    "CounterpartyExposure",
    "EfetCreditSummary",
    "HedgeVenueRecommendation",
    "compute_efet_netted_credit",
    "select_optimal_hedge_venue",
]
