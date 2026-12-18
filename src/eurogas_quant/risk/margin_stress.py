"""Clearinghouse Initial Margin (IM) & Variation Margin (VM) Liquidity Stress Engine.

Post-2022 European gas trading risk management requires modeling exchange clearinghouse
margin calls (ICE Clear Europe / EEX ECC) alongside bilateral credit exposure.

Implements an IRM2 / SPAN-inspired transparent analytical margin & liquidity stress engine:
1. **Initial Margin (IM)** per clearinghouse & hub:
   - Outright scanning range: ``|net_mwh| * price * im_scan_pct`` (default 2-day MPOR 99% scan).
   - Inter-month calendar spread charge on offsetting months within the same hub.
   - Inter-commodity correlation credit (e.g., offsetting TTF vs THE / NBP positions).
   - Volatility-regime multiplier under crisis shocks (e.g., 2022-style CCP margin add-on).
2. **Variation Margin (VM)** across directional & crisis stress scenarios:
   - ``+1sigma``, ``-1sigma``, ``+3sigma``, ``-3sigma``, ``2022_spike (+150%)``, ``crash (-60%)``.
3. **Liquidity Buffer & Runway**:
   - ``net_margin_call = max(0, stressed_im + vm_outflow - posted_collateral)``
   - Compares worst-case call against ``available_cash + undrawn_credit_facilities`` to flag
     ``ADEQUATE``, ``WATCH``, or ``BREACH`` liquidity status.

Pure domain module: no DB, no HTTP, no clock. Advisory analytics only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from eurogas_quant.ontology.markets import european_gas_hubs

#: Default 2-day MPOR 99% scanning range as fraction of notional price (calibrated to cleared
#: European gas & LNG/US benchmarks; explicitly allowlisted as CCP margin calibration subset).
DEFAULT_IM_SCAN_PCT_BY_HUB: dict[str, float] = {
    "TTF": 0.14,
    "THE": 0.145,
    "NBP": 0.16,
    "PEG": 0.15,
    "ZTP": 0.145,
    "PSV": 0.165,
    "JKM": 0.18,
    "HH": 0.15,
}

#: Inter-commodity correlation IM credit rate between tightly coupled European hubs.
INTER_HUB_CREDIT_RATE = 0.45
#: Calendar spread charge rate on matched opposite-sign months within the same hub.
INTER_MONTH_SPREAD_CHARGE_RATE = 0.25


@dataclass(frozen=True, slots=True)
class ClearedPosition:
    """One cleared exchange position (ICE Clear Europe or ECC)."""

    ccp: str  # e.g. "ICE_CLEAR_EUROPE", "ECC"
    hub: str
    tenor: str  # "YYYY-MM"
    net_mwh: float  # +long, -short
    mark_price: float  # in reporting currency / MWh
    daily_vol_pct: float = 0.045  # 1-day price volatility fraction (e.g. 4.5%)


@dataclass(frozen=True, slots=True)
class MarginScenario:
    """One stress scenario for Variation Margin & CCP IM regime scaling."""

    name: str
    price_shock_pct: float  # e.g. +0.15 (+15%), +1.50 (+150%), -0.60 (-60%)
    im_multiplier: float = 1.0  # CCP margin rate step-up in stressed regimes


DEFAULT_STRESS_SCENARIOS: tuple[MarginScenario, ...] = (
    MarginScenario("shock_up_1sigma", +0.05, 1.00),
    MarginScenario("shock_down_1sigma", -0.05, 1.00),
    MarginScenario("shock_up_3sigma", +0.15, 1.25),
    MarginScenario("shock_down_3sigma", -0.15, 1.25),
    MarginScenario("crisis_2022_spike_up_150pct", +1.50, 2.20),
    MarginScenario("crisis_collapse_down_60pct", -0.60, 1.80),
)


@dataclass(frozen=True)
class ScenarioMarginOutcome:
    """Margin call & liquidity impact under one stress scenario."""

    scenario: str
    price_shock_pct: float
    im_multiplier: float
    stressed_im: float
    variation_margin_pnl: float  # negative = VM cash outflow
    variation_margin_call: float  # >= 0 cash outflow required
    gross_margin_requirement: float
    net_cash_call: float
    liquidity_headroom: float
    status: str  # ADEQUATE | WATCH | BREACH

    def as_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "price_shock_pct": round(self.price_shock_pct, 4),
            "im_multiplier": round(self.im_multiplier, 2),
            "stressed_im": round(self.stressed_im, 2),
            "variation_margin_pnl": round(self.variation_margin_pnl, 2),
            "variation_margin_call": round(self.variation_margin_call, 2),
            "gross_margin_requirement": round(self.gross_margin_requirement, 2),
            "net_cash_call": round(self.net_cash_call, 2),
            "liquidity_headroom": round(self.liquidity_headroom, 2),
            "status": self.status,
        }


@dataclass(frozen=True)
class MarginStressReport:
    """Full portfolio clearinghouse IM/VM stress and liquidity report."""

    reporting_currency: str
    baseline_im: float
    baseline_im_by_ccp: dict[str, float]
    posted_collateral: float
    available_liquidity: float
    worst_case_scenario: str
    worst_case_net_call: float
    worst_case_headroom: float
    liquidity_coverage_ratio: float | None
    overall_status: str  # ADEQUATE | WATCH | BREACH
    scenarios: tuple[ScenarioMarginOutcome, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "reporting_currency": self.reporting_currency,
            "baseline_im": round(self.baseline_im, 2),
            "baseline_im_by_ccp": {
                k: round(v, 2) for k, v in sorted(self.baseline_im_by_ccp.items())
            },
            "posted_collateral": round(self.posted_collateral, 2),
            "available_liquidity": round(self.available_liquidity, 2),
            "worst_case_scenario": self.worst_case_scenario,
            "worst_case_net_call": round(self.worst_case_net_call, 2),
            "worst_case_headroom": round(self.worst_case_headroom, 2),
            "liquidity_coverage_ratio": (
                None
                if self.liquidity_coverage_ratio is None
                else round(self.liquidity_coverage_ratio, 4)
            ),
            "overall_status": self.overall_status,
            "scenarios": [item.as_dict() for item in self.scenarios],
        }


def compute_baseline_im(
    positions: Sequence[ClearedPosition],
    *,
    scan_pct_by_hub: Mapping[str, float] | None = None,
) -> tuple[float, dict[str, float]]:
    """Compute SPAN/IRM2-style baseline Initial Margin grouped by CCP and hub."""

    scan_table = {**DEFAULT_IM_SCAN_PCT_BY_HUB, **(scan_pct_by_hub or {})}
    by_ccp: dict[str, list[ClearedPosition]] = {}
    for pos in positions:
        by_ccp.setdefault(pos.ccp.upper(), []).append(pos)

    ccp_im: dict[str, float] = {}
    for ccp, legs in by_ccp.items():
        # Group by hub within the same CCP (cross-CCP margining is not allowed).
        hub_net_notional: dict[str, float] = {}
        hub_im: dict[str, float] = {}
        for pos in legs:
            hub = pos.hub.upper()
            scan = float(scan_table.get(hub, 0.16))
            notional = float(pos.net_mwh) * float(pos.mark_price)
            hub_net_notional[hub] = hub_net_notional.get(hub, 0.0) + notional
            hub_im.setdefault(hub, 0.0)

        # Within each hub: outright risk on net notional + calendar spread charge on offset legs.
        hub_signed_notional_list: dict[str, list[float]] = {}
        for pos in legs:
            hub_signed_notional_list.setdefault(pos.hub.upper(), []).append(
                float(pos.net_mwh) * float(pos.mark_price)
            )
        total_ccp = 0.0
        positive_eu_im = 0.0
        negative_eu_im = 0.0
        eu_hubs = set(european_gas_hubs())
        for hub, notionals in hub_signed_notional_list.items():
            scan = float(scan_table.get(hub, 0.16))
            long_notional = sum(v for v in notionals if v > 0)
            short_notional = sum(-v for v in notionals if v < 0)
            net_abs = abs(long_notional - short_notional)
            matched_spread = min(long_notional, short_notional)
            im_h = net_abs * scan + matched_spread * scan * INTER_MONTH_SPREAD_CHARGE_RATE
            total_ccp += im_h
            if hub in eu_hubs:
                if long_notional >= short_notional:
                    positive_eu_im += net_abs * scan
                else:
                    negative_eu_im += net_abs * scan

        # Inter-commodity correlation offset across European hubs within the same CCP.
        cross_hub_offset = min(positive_eu_im, negative_eu_im) * INTER_HUB_CREDIT_RATE
        ccp_im[ccp] = max(0.0, total_ccp - cross_hub_offset)

    return sum(ccp_im.values()), ccp_im


def compute_margin_stress(
    *,
    positions: Sequence[ClearedPosition],
    posted_collateral: float = 0.0,
    available_liquidity: float = 0.0,
    reporting_currency: str = "EUR",
    scenarios: Sequence[MarginScenario] = DEFAULT_STRESS_SCENARIOS,
    scan_pct_by_hub: Mapping[str, float] | None = None,
) -> MarginStressReport:
    """Evaluate IM + VM margin calls and liquidity adequacy across stress scenarios."""

    baseline_im, im_by_ccp = compute_baseline_im(positions, scan_pct_by_hub=scan_pct_by_hub)
    outcomes: list[ScenarioMarginOutcome] = []

    for sc in scenarios:
        # Variation margin P&L across all cleared legs under shock.
        vm_pnl = sum(
            float(pos.net_mwh) * float(pos.mark_price) * float(sc.price_shock_pct)
            for pos in positions
        )
        vm_call = max(0.0, -vm_pnl)
        stressed_im = baseline_im * float(sc.im_multiplier)
        gross_req = stressed_im + vm_call
        net_call = max(0.0, gross_req - float(posted_collateral))
        headroom = float(available_liquidity) - net_call
        if headroom < 0.0:
            status = "BREACH"
        elif float(available_liquidity) > 0 and headroom < 0.20 * float(available_liquidity):
            status = "WATCH"
        else:
            status = "ADEQUATE"
        outcomes.append(
            ScenarioMarginOutcome(
                scenario=sc.name,
                price_shock_pct=sc.price_shock_pct,
                im_multiplier=sc.im_multiplier,
                stressed_im=stressed_im,
                variation_margin_pnl=vm_pnl,
                variation_margin_call=vm_call,
                gross_margin_requirement=gross_req,
                net_cash_call=net_call,
                liquidity_headroom=headroom,
                status=status,
            )
        )

    if outcomes:
        worst = max(outcomes, key=lambda o: o.net_cash_call)
        worst_name = worst.scenario
        worst_call = worst.net_cash_call
        worst_headroom = worst.liquidity_headroom
        overall = worst.status
        lcr = (float(available_liquidity) / worst_call) if worst_call > 1e-9 else None
    else:
        worst_name = "none"
        worst_call = 0.0
        worst_headroom = float(available_liquidity)
        overall = "ADEQUATE"
        lcr = None

    return MarginStressReport(
        reporting_currency=reporting_currency.upper(),
        baseline_im=baseline_im,
        baseline_im_by_ccp=im_by_ccp,
        posted_collateral=float(posted_collateral),
        available_liquidity=float(available_liquidity),
        worst_case_scenario=worst_name,
        worst_case_net_call=worst_call,
        worst_case_headroom=worst_headroom,
        liquidity_coverage_ratio=lcr,
        overall_status=overall,
        scenarios=tuple(outcomes),
    )
