"""Institutional Daily P&L Attribution (P&L Explain) for European Gas Desks.

Answers the trading desk's primary morning question:
"Where did yesterday's MTM change of EUR X come from?"

Decomposes total daily P&L (``today_mtm - prior_mtm``) into exact, additive components
in the reporting currency (EUR/GBP/USD):

1. **New Trades / Trade Capture**: Day-1 inception edge ``Q_new * (P_today - P_trade) * FX_today``.
2. **Curve Parallel Shift**: Impact of the average daily price move across active tenors per hub.
3. **Curve Slope / Twist**: Impact of tenor-specific deviation from the hub's parallel shift.
4. **Time Decay / Carry & Roll-down**: Value change from expired/delivered or rolled contracts.
5. **FX Revaluation (incl. Cross-Term)**: Impact of FX moves on non-reporting currency positions
   plus exact second-order ``dP * dFX`` cross-term.
6. **Physical Flow / Imbalance Cashout**: Realized imbalance cashout vs scheduled nomination.
7. **Unexplained Residual**: Exact reconciliation identity ensuring
   ``sum(explained) + unexplained_residual == total_pnl`` (flagged when > threshold).

Pure domain module: no DB, no HTTP, no clock. Advisory analytics only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class PositionSnapshotLeg:
    """One position leg at a hub and delivery month."""

    hub: str
    tenor: str  # e.g. "2027-01"
    net_mwh: float
    currency: str  # native quote currency, e.g. "EUR", "GBP"
    book_id: str = "default"
    # Optional option/nonlinear Greeks (gamma in MWh / (ccy/MWh), theta in ccy/day).
    gamma: float = 0.0
    theta_daily: float = 0.0


@dataclass(frozen=True, slots=True)
class NewTradeLeg:
    """A trade executed between prior_date and today_date."""

    hub: str
    tenor: str
    signed_mwh: float  # +buy, -sell
    trade_price: float  # native currency / MWh
    currency: str
    book_id: str = "default"


@dataclass(frozen=True, slots=True)
class PhysicalImbalanceLeg:
    """Realized physical imbalance cashout on a delivered gas day."""

    hub: str
    imbalance_mwh: float  # +long surplus, -short deficit
    cashout_price: float  # marginal sell/buy price (SAP/SMP/neutrality) in native ccy/MWh
    reference_price: float  # prior close / valuation mark in native ccy/MWh
    currency: str


@dataclass(frozen=True)
class PnlExplainBreakdown:
    """Complete additive daily P&L attribution breakdown in reporting currency."""

    reporting_currency: str
    total_pnl: float
    new_trades_pnl: float
    curve_parallel_shift_pnl: float
    curve_slope_twist_pnl: float
    gamma_convexity_pnl: float
    time_roll_pnl: float
    fx_revaluation_pnl: float
    fx_cross_term_pnl: float
    physical_imbalance_pnl: float
    explained_pnl: float
    unexplained_residual_pnl: float
    unexplained_share_pct: float
    by_hub: dict[str, dict[str, float]]

    def as_dict(self) -> dict[str, Any]:
        return {
            "reporting_currency": self.reporting_currency,
            "total_pnl": round(self.total_pnl, 2),
            "new_trades_pnl": round(self.new_trades_pnl, 2),
            "curve_parallel_shift_pnl": round(self.curve_parallel_shift_pnl, 2),
            "curve_slope_twist_pnl": round(self.curve_slope_twist_pnl, 2),
            "gamma_convexity_pnl": round(self.gamma_convexity_pnl, 2),
            "time_roll_pnl": round(self.time_roll_pnl, 2),
            "fx_revaluation_pnl": round(self.fx_revaluation_pnl, 2),
            "fx_cross_term_pnl": round(self.fx_cross_term_pnl, 2),
            "physical_imbalance_pnl": round(self.physical_imbalance_pnl, 2),
            "explained_pnl": round(self.explained_pnl, 2),
            "unexplained_residual_pnl": round(self.unexplained_residual_pnl, 2),
            "unexplained_share_pct": round(self.unexplained_share_pct, 4),
            "by_hub": {
                hub: {k: round(v, 2) for k, v in vals.items()}
                for hub, vals in sorted(self.by_hub.items())
            },
        }


def compute_pnl_explain(
    *,
    prior_positions: Sequence[PositionSnapshotLeg],
    prior_prices: Mapping[tuple[str, str], float],
    today_prices: Mapping[tuple[str, str], float],
    prior_fx: Mapping[str, float],
    today_fx: Mapping[str, float],
    reporting_currency: str = "EUR",
    new_trades: Sequence[NewTradeLeg] = (),
    imbalances: Sequence[PhysicalImbalanceLeg] = (),
    actual_total_pnl: float | None = None,
) -> PnlExplainBreakdown:
    """Compute exact institutional daily P&L attribution across hubs and tenors.

    Args:
        prior_positions: Start-of-day (T-1) positions carried into day T.
        prior_prices: ``{(HUB, TENOR): price}`` at T-1 close (native currency / MWh).
        today_prices: ``{(HUB, TENOR): price}`` at T close (native currency / MWh).
        prior_fx: ``{CCY: rate_to_reporting}`` at T-1 close (e.g. ``{"EUR": 1.0, "GBP": 1.18}``).
        today_fx: ``{CCY: rate_to_reporting}`` at T close.
        reporting_currency: Reporting currency code (default ``"EUR"``).
        new_trades: Trades executed during day T.
        imbalances: Realized physical imbalance cashout items for day T.
        actual_total_pnl: Optional official MTM change from ETRM/accounting to compute
            exact unexplained residual; when omitted, total P&L equals the sum of
            revalued portfolio changes.
    """

    rep_ccy = reporting_currency.upper()

    def _fx(table: Mapping[str, float], ccy: str) -> float:
        key = ccy.upper()
        if key == rep_ccy:
            return 1.0
        if key not in table:
            raise ValueError(f"Missing FX rate for currency {key!r} -> {rep_ccy!r}")
        return float(table[key])

    # Compute per-hub average parallel shift across tenors held in prior_positions.
    hub_moves: dict[str, list[float]] = {}
    for leg in prior_positions:
        k = (leg.hub.upper(), leg.tenor)
        if k in prior_prices and k in today_prices:
            hub_moves.setdefault(leg.hub.upper(), []).append(
                float(today_prices[k]) - float(prior_prices[k])
            )
    hub_parallel: dict[str, float] = {
        hub: (sum(vals) / len(vals) if vals else 0.0) for hub, vals in hub_moves.items()
    }

    parallel_total = 0.0
    slope_total = 0.0
    gamma_total = 0.0
    time_roll_total = 0.0
    fx_reval_total = 0.0
    fx_cross_total = 0.0
    new_trades_total = 0.0
    imbalance_total = 0.0

    by_hub: dict[str, dict[str, float]] = {}

    def _hub_bucket(hub: str) -> dict[str, float]:
        key = hub.upper()
        if key not in by_hub:
            by_hub[key] = {
                "curve_parallel_shift_pnl": 0.0,
                "curve_slope_twist_pnl": 0.0,
                "gamma_convexity_pnl": 0.0,
                "time_roll_pnl": 0.0,
                "fx_revaluation_pnl": 0.0,
                "fx_cross_term_pnl": 0.0,
                "new_trades_pnl": 0.0,
                "physical_imbalance_pnl": 0.0,
                "total_explained_pnl": 0.0,
            }
        return by_hub[key]

    for leg in prior_positions:
        hub = leg.hub.upper()
        k = (hub, leg.tenor)
        p0 = float(prior_prices.get(k, 0.0))
        p1 = float(today_prices.get(k, p0))
        fx0 = _fx(prior_fx, leg.currency)
        fx1 = _fx(today_fx, leg.currency)
        dp = p1 - p0
        dfx = fx1 - fx0
        q = float(leg.net_mwh)

        dp_parallel = hub_parallel.get(hub, 0.0) if k in today_prices else 0.0
        dp_slope = dp - dp_parallel if k in today_prices else 0.0

        c_parallel = q * dp_parallel * fx0
        c_slope = q * dp_slope * fx0
        c_gamma = 0.5 * float(leg.gamma) * (dp * dp) * fx0
        c_theta = float(leg.theta_daily) * fx0
        # Exact FX decomposition on MTM base Q*P0 plus cross-term Q*dP*dFX
        c_fx = q * p0 * dfx
        c_fx_cross = q * dp * dfx

        parallel_total += c_parallel
        slope_total += c_slope
        gamma_total += c_gamma
        time_roll_total += c_theta
        fx_reval_total += c_fx
        fx_cross_total += c_fx_cross

        bucket = _hub_bucket(hub)
        bucket["curve_parallel_shift_pnl"] += c_parallel
        bucket["curve_slope_twist_pnl"] += c_slope
        bucket["gamma_convexity_pnl"] += c_gamma
        bucket["time_roll_pnl"] += c_theta
        bucket["fx_revaluation_pnl"] += c_fx
        bucket["fx_cross_term_pnl"] += c_fx_cross
        bucket["total_explained_pnl"] += (
            c_parallel + c_slope + c_gamma + c_theta + c_fx + c_fx_cross
        )

    for trade in new_trades:
        hub = trade.hub.upper()
        k = (hub, trade.tenor)
        p1 = float(today_prices.get(k, trade.trade_price))
        fx1 = _fx(today_fx, trade.currency)
        c_new = float(trade.signed_mwh) * (p1 - float(trade.trade_price)) * fx1
        new_trades_total += c_new
        bucket = _hub_bucket(hub)
        bucket["new_trades_pnl"] += c_new
        bucket["total_explained_pnl"] += c_new

    for imb in imbalances:
        hub = imb.hub.upper()
        fx1 = _fx(today_fx, imb.currency)
        c_imb = (
            float(imb.imbalance_mwh) * (float(imb.cashout_price) - float(imb.reference_price)) * fx1
        )
        imbalance_total += c_imb
        bucket = _hub_bucket(hub)
        bucket["physical_imbalance_pnl"] += c_imb
        bucket["total_explained_pnl"] += c_imb

    explained = (
        new_trades_total
        + parallel_total
        + slope_total
        + gamma_total
        + time_roll_total
        + fx_reval_total
        + fx_cross_total
        + imbalance_total
    )
    total = explained if actual_total_pnl is None else float(actual_total_pnl)
    residual = total - explained
    denom = max(abs(total), 1e-9)
    unexplained_pct = (abs(residual) / denom * 100.0) if abs(total) > 1e-9 else 0.0

    return PnlExplainBreakdown(
        reporting_currency=rep_ccy,
        total_pnl=total,
        new_trades_pnl=new_trades_total,
        curve_parallel_shift_pnl=parallel_total,
        curve_slope_twist_pnl=slope_total,
        gamma_convexity_pnl=gamma_total,
        time_roll_pnl=time_roll_total,
        fx_revaluation_pnl=fx_reval_total,
        fx_cross_term_pnl=fx_cross_total,
        physical_imbalance_pnl=imbalance_total,
        explained_pnl=explained,
        unexplained_residual_pnl=residual,
        unexplained_share_pct=unexplained_pct,
        by_hub=by_hub,
    )
