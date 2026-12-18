r"""Full-curve Filtered Historical Simulation (FHS) VaR, CVaR (ES 97.5%) and 3-factor PCA.

Institutional European gas trading portfolios routinely hold calendar spreads (e.g., long
Winter / short Summer on TTF or NBP) and cross-currency hub spreads (NBP in GBP/MWh vs
TTF in EUR/MWh). A single flat-hub close series cannot value offsetting delivery months
and misses volatility clustering and gas-FX correlation.

This pure-domain module provides vectorized NumPy implementations of:

* **Full-Curve Filtered Historical Simulation (FHS-VaR)** with EWMA volatility scaling
  (:math:`\\lambda = 0.94`, Barone-Adesi / Hull-White), respecting the gas-market gap
  filter (``max_gap_days = 4``) and contract-roll exclusion rules.
* **Coherent Tail Risk (CVaR / Expected Shortfall at 97.5% and 95%)** per Basel III / FRTB,
  with exact Euler **Component ES by hub** that sums identically to portfolio CVaR.
* **Joint Hub + FX Correlation**: when historical daily FX series are supplied, daily
  revaluation captures the empirical covariance between gas prices and FX rates (including
  the cross-term :math:`\\Delta P \\cdot \\Delta FX`).
* **3-Factor Curve PCA (Level / Slope / Curvature)** via SVD on the tenor change matrix,
  giving portfolio sensitivity per :math:`1\\sigma` move on each curve mode.

Pure: no database, no HTTP, no clock. Advisory analytics only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np

from eurogas_quant.market.returns import Contract, contract_move
from eurogas_quant.ontology.markets import quote_currency

DEFAULT_EWMA_LAMBDA = 0.94
DEFAULT_MAX_GAP_DAYS = 4
DEFAULT_MIN_OBSERVATIONS = 250
#: Why ``compute_full_curve_var`` gave no figure although every held month has a history:
#: the last day common to every held series is more than ``max_gap_days`` behind the newest
#: close of any of them, or a held month is in delivery (its own contract has stopped
#: trading). A figure then would carry a latest market move weeks old (review of PR #90, B1).
CURVE_REFUSAL_STALE = "tenor_history_stale"
#: Taken off (added to) ``(1 - confidence) * n`` before the ceiling (floor) of a tail count.
#: ``1 - 0.975`` is 0.025000000000000022 in binary, so 280 scenarios gave an ES 97.5 % tail of
#: ``ceil(7.000000000000006) = 8`` instead of 7, and 100 an ES 95 % tail of 6 instead of 5
#: (audit 2026-12-03). Far below 1/n for any scenario count; the Rust kernel uses the same.
TAIL_COUNT_TOLERANCE = 1e-9
_PCA_LABELS = ("PC1_SHIFT", "PC2_SLOPE", "PC3_CURVATURE")


@dataclass(frozen=True)
class CurveExposure:
    """Net flat-price exposure at one hub and delivery month."""

    hub: str
    month: str
    mwh: float
    currency: str | None = None

    @property
    def hub_upper(self) -> str:
        return self.hub.upper()

    @property
    def resolved_currency(self) -> str:
        return (self.currency or quote_currency(self.hub_upper)).upper()


@dataclass(frozen=True)
class OptionGreekExposure:
    """Nonlinear option / storage convexity exposure at one hub and delivery month.

    Used for delta-gamma quadratic Taylor revaluation inside full-curve FHS-VaR:
    ``dV = delta_mwh * dP + 0.5 * gamma_mwh_per_unit * dP^2``.
    """

    hub: str
    month: str
    delta_mwh: float
    gamma_mwh_per_unit: float = 0.0
    currency: str | None = None

    @property
    def hub_upper(self) -> str:
        return self.hub.upper()

    @property
    def resolved_currency(self) -> str:
        return (self.currency or quote_currency(self.hub_upper)).upper()


@dataclass(frozen=True)
class VarBacktestResult:
    """Kupiec (1995) POF + Christoffersen (1998) Independence & Conditional Coverage backtest."""

    observations: int
    exceptions: int
    expected_exceptions: float
    exception_rate: float
    confidence: float
    kupiec_lr_pof: float
    kupiec_p_value: float
    christoffersen_lr_ind: float
    christoffersen_p_value: float
    christoffersen_lr_cc: float
    christoffersen_cc_p_value: float
    basel_zone: str  # GREEN | YELLOW | RED

    def as_dict(self) -> dict[str, Any]:
        return {
            "observations": self.observations,
            "exceptions": self.exceptions,
            "expected_exceptions": round(self.expected_exceptions, 2),
            "exception_rate": round(self.exception_rate, 6),
            "confidence": self.confidence,
            "kupiec_lr_pof": round(self.kupiec_lr_pof, 4),
            "kupiec_p_value": round(self.kupiec_p_value, 4),
            "christoffersen_lr_ind": round(self.christoffersen_lr_ind, 4),
            "christoffersen_p_value": round(self.christoffersen_p_value, 4),
            "christoffersen_lr_cc": round(self.christoffersen_lr_cc, 4),
            "christoffersen_cc_p_value": round(self.christoffersen_cc_p_value, 4),
            "basel_zone": self.basel_zone,
        }


def _chi2_sf_df1(x: float) -> float:
    """Exact survival function P(Chi2_1 >= x) = erfc(sqrt(x / 2))."""

    if x <= 0.0:
        return 1.0
    return float(math.erfc(math.sqrt(x / 2.0)))


def _chi2_sf_df2(x: float) -> float:
    """Exact survival function P(Chi2_2 >= x) = exp(-x / 2)."""

    if x <= 0.0:
        return 1.0
    return float(math.exp(-x / 2.0))


def backtest_var_series(
    realized_pnl: Sequence[float],
    var_forecasts: Sequence[float],
    *,
    confidence: float = 0.99,
) -> VarBacktestResult:
    """Run Kupiec POF (1995) + Christoffersen (1998) Independence & Conditional Coverage tests.

    An exception occurs on day ``t`` whenever ``realized_pnl[t] < -var_forecasts[t]``.
    Basel traffic-light zone uses the standard 250-day 99% scaling (``<=4`` GREEN,
    ``5..9`` YELLOW, ``>=10`` RED, scaled proportionally for other window lengths/levels).
    """

    if len(realized_pnl) != len(var_forecasts) or not realized_pnl:
        raise ValueError("realized_pnl and var_forecasts must have equal non-zero length")
    if not (0.5 < confidence < 1.0):
        raise ValueError("confidence must lie strictly in (0.5, 1.0)")

    n = len(realized_pnl)
    p = 1.0 - confidence
    hits = [
        1 if float(pnl) < -float(var_f) else 0
        for pnl, var_f in zip(realized_pnl, var_forecasts, strict=True)
    ]
    x = sum(hits)
    rate = x / n

    # Kupiec Proportion of Failures (LR_pof ~ Chi2(1))
    eps = 1e-12
    p_hat = min(max(rate, eps), 1.0 - eps)
    ll_null = (n - x) * math.log(1.0 - p) + x * math.log(p)
    ll_alt = (
        (n - x) * math.log(1.0 - p_hat) + x * math.log(p_hat)
        if 0 < x < n
        else (n * math.log(1.0 - p) if x == 0 else n * math.log(p))
    )
    if x == 0:
        lr_pof = max(0.0, -2.0 * (n * math.log(1.0 - p)))
    elif x == n:
        lr_pof = max(0.0, -2.0 * (n * math.log(p)))
    else:
        lr_pof = max(0.0, -2.0 * (ll_null - ll_alt))

    # Christoffersen Markov Independence (LR_ind ~ Chi2(1))
    n00 = n01 = n10 = n11 = 0
    for prev, curr in zip(hits, hits[1:], strict=False):
        if prev == 0 and curr == 0:
            n00 += 1
        elif prev == 0 and curr == 1:
            n01 += 1
        elif prev == 1 and curr == 0:
            n10 += 1
        else:
            n11 += 1
    total_trans = n00 + n01 + n10 + n11
    if total_trans == 0 or (n01 + n11) == 0 or (n00 + n10) == 0:
        lr_ind = 0.0
    else:
        pi_all = (n01 + n11) / total_trans
        pi0 = n01 / (n00 + n01) if (n00 + n01) > 0 else pi_all
        pi1 = n11 / (n10 + n11) if (n10 + n11) > 0 else pi_all

        def _term(cnt: int, prob: float) -> float:
            return 0.0 if cnt == 0 else cnt * math.log(min(max(prob, eps), 1.0 - eps))

        ll_ind_null = _term(n00 + n10, 1.0 - pi_all) + _term(n01 + n11, pi_all)
        ll_ind_alt = (
            _term(n00, 1.0 - pi0) + _term(n01, pi0) + _term(n10, 1.0 - pi1) + _term(n11, pi1)
        )
        lr_ind = max(0.0, -2.0 * (ll_ind_null - ll_ind_alt))

    lr_cc = lr_pof + lr_ind
    expected = n * p
    # Basel traffic light scaled to expected exceptions (250d/99%: <=4 green, <=9 yellow)
    is_basel_250 = abs(confidence - 0.99) < 1e-6 and n == 250
    green_cap = max(4.0, expected * 1.6) if is_basel_250 else expected * 1.6 + 1.0
    yellow_cap = max(9.0, expected * 3.6) if is_basel_250 else expected * 3.0 + 2.0
    if x <= green_cap:
        zone = "GREEN"
    elif x <= yellow_cap:
        zone = "YELLOW"
    else:
        zone = "RED"

    return VarBacktestResult(
        observations=n,
        exceptions=x,
        expected_exceptions=expected,
        exception_rate=rate,
        confidence=confidence,
        kupiec_lr_pof=lr_pof,
        kupiec_p_value=_chi2_sf_df1(lr_pof),
        christoffersen_lr_ind=lr_ind,
        christoffersen_p_value=_chi2_sf_df1(lr_ind),
        christoffersen_lr_cc=lr_cc,
        christoffersen_cc_p_value=_chi2_sf_df2(lr_cc),
        basel_zone=zone,
    )


@dataclass(frozen=True)
class PcaFactorExposure:
    """One principal component of the forward curve and its portfolio sensitivity."""

    factor: str  # PC1_SHIFT, PC2_SLOPE, PC3_CURVATURE
    explained_variance_ratio: float
    daily_factor_sigma: float
    portfolio_pnl_per_1sigma: float
    top_loadings: tuple[tuple[str, float], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "factor": self.factor,
            "explained_variance_ratio": round(self.explained_variance_ratio, 4),
            "daily_factor_sigma": round(self.daily_factor_sigma, 4),
            "portfolio_pnl_per_1sigma": round(self.portfolio_pnl_per_1sigma, 2),
            "top_loadings": [
                {"tenor": tenor, "loading": round(loading, 4)}
                for tenor, loading in self.top_loadings
            ],
        }


@dataclass(frozen=True)
class CurveVarResult:
    """Full-curve VaR, Expected Shortfall (CVaR), hub decomposition and 3-factor PCA."""

    var_95_1d: float | None
    var_99_1d: float | None
    cvar_975_1d: float | None
    cvar_95_1d: float | None
    observations: int
    method: str
    ewma_lambda: float | None
    fx_correlation_included: bool
    reporting_currency: str | None = None
    tenors_priced: int = 0
    pca_factors: tuple[PcaFactorExposure, ...] = ()
    pca_parametric_var_95_1d: float | None = None
    component_cvar_975_by_hub: tuple[tuple[str, float], ...] = ()
    current_portfolio_vol_1d: float | None = None
    #: The first and last close day the scenarios were taken from (``closes_to`` is the day
    #: whose prices value the position); ``None`` when no day was used.
    closes_from: date | None = None
    closes_to: date | None = None
    #: ``CURVE_REFUSAL_STALE`` when the history was refused as stale, with the held series
    #: (``"HUB:YYYY-MM"``, or ``"FX:CCY"``) behind it and the newest close of any held month.
    refusal: str | None = None
    stale_series: tuple[str, ...] = ()
    newest_close: date | None = None
    #: Tenor exposures mapped onto an active front pillar when ``map_in_delivery_to_front=True``
    #: (pairs of ``("HUB:YYYY-MM", "HUB:YYYY-MM")``). Empty when no mapping occurred.
    mapped_pillars: tuple[tuple[str, str], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "var_95_1d": None if self.var_95_1d is None else round(self.var_95_1d, 2),
            "var_99_1d": None if self.var_99_1d is None else round(self.var_99_1d, 2),
            "cvar_975_1d": None if self.cvar_975_1d is None else round(self.cvar_975_1d, 2),
            "cvar_95_1d": None if self.cvar_95_1d is None else round(self.cvar_95_1d, 2),
            "observations": self.observations,
            "method": self.method,
            "ewma_lambda": self.ewma_lambda,
            "fx_correlation_included": self.fx_correlation_included,
            "reporting_currency": self.reporting_currency,
            "tenors_priced": self.tenors_priced,
            "pca_factors": [item.as_dict() for item in self.pca_factors],
            "pca_parametric_var_95_1d": (
                None
                if self.pca_parametric_var_95_1d is None
                else round(self.pca_parametric_var_95_1d, 2)
            ),
            "component_cvar_975_by_hub": {
                hub: round(val, 2) for hub, val in self.component_cvar_975_by_hub
            },
            "current_portfolio_vol_1d": (
                None
                if self.current_portfolio_vol_1d is None
                else round(self.current_portfolio_vol_1d, 2)
            ),
            "closes_from": None if self.closes_from is None else self.closes_from.isoformat(),
            "closes_to": None if self.closes_to is None else self.closes_to.isoformat(),
            "refusal": self.refusal,
            "stale_series": list(self.stale_series),
            "newest_close": None if self.newest_close is None else self.newest_close.isoformat(),
            "mapped_pillars": [
                {"from": source, "to": target} for source, target in self.mapped_pillars
            ],
        }


def ewma_scale_matrix(moves: np.ndarray, lam: float) -> np.ndarray:
    """Apply Barone-Adesi / Hull-White EWMA volatility filtering to a (T, K) change matrix.

    Each column ``k`` is standardized by its recursive EWMA volatility ``sigma[t, k]`` and
    rescaled to the end-of-sample volatility ``sigma[T, k]`` so historical innovations
    reflect today's volatility regime while preserving the empirical cross-sectional
    copula (correlations, fat tails and skewness).
    """

    if not (0.0 < lam < 1.0):
        raise ValueError(f"ewma_lambda must be strictly between 0 and 1, got {lam!r}")
    t_len, k_len = moves.shape
    if t_len < 2 or k_len == 0:
        return moves.copy()

    init_window = min(20, t_len)
    init_var = np.mean(moves[:init_window] ** 2, axis=0)
    # Guard zero-variance columns (e.g., flat prices or fixed currency).
    init_var = np.where(init_var > 1e-24, init_var, np.mean(moves**2, axis=0))

    variances = np.empty((t_len + 1, k_len), dtype=np.float64)
    variances[0] = init_var
    one_minus = 1.0 - lam
    sq = moves * moves
    for idx in range(t_len):
        variances[idx + 1] = lam * variances[idx] + one_minus * sq[idx]

    sigma_t = np.sqrt(np.maximum(variances[:t_len], 0.0))
    sigma_now = np.sqrt(np.maximum(variances[t_len], 0.0))
    active = (sigma_t > 1e-12) & (sigma_now > 1e-12)
    scale = np.where(active, sigma_now / np.where(active, sigma_t, 1.0), 1.0)
    # Cap extreme scale factors on near-zero early regimes to avoid numerical blow-up.
    scale = np.clip(scale, 0.1, 10.0)
    return moves * scale


def tail_risk_metrics(
    pnl_scenarios: np.ndarray,
    *,
    confidence_var: float = 0.95,
    confidence_es: float = 0.975,
) -> tuple[float, float, float, float, np.ndarray]:
    """Compute (VaR_95, VaR_99, CVaR_975, CVaR_95, es_975_tail_mask) from 1D P&L array."""

    n = int(pnl_scenarios.shape[0])
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, np.zeros(0, dtype=bool)

    order = np.argsort(pnl_scenarios)
    sorted_pnl = pnl_scenarios[order]

    def _var_at(conf: float) -> float:
        idx = max(0, math.floor((1.0 - conf) * n + TAIL_COUNT_TOLERANCE) - 1)
        return max(0.0, float(-sorted_pnl[idx]))

    def _cvar_indices(conf: float) -> np.ndarray:
        tail_count = max(1, math.ceil((1.0 - conf) * n - TAIL_COUNT_TOLERANCE))
        return order[:tail_count]

    var_95 = _var_at(confidence_var)
    var_99 = _var_at(0.99)

    es_975_idx = _cvar_indices(confidence_es)
    es_95_idx = _cvar_indices(0.95)
    cvar_975 = max(0.0, float(-np.mean(pnl_scenarios[es_975_idx])))
    cvar_95 = max(0.0, float(-np.mean(pnl_scenarios[es_95_idx])))

    tail_mask = np.zeros(n, dtype=bool)
    tail_mask[es_975_idx] = True
    return var_95, var_99, cvar_975, cvar_95, tail_mask


def compute_curve_pca(
    price_moves: np.ndarray,
    tenor_labels: Sequence[str],
    dollar_weights: np.ndarray,
    *,
    n_factors: int = 3,
) -> tuple[tuple[PcaFactorExposure, ...], float | None]:
    """Decompose daily forward-curve changes into Level/Slope/Curvature via SVD."""

    t_len, k_len = price_moves.shape
    if t_len < 3 or k_len == 0:
        return (), None

    centered = price_moves - np.mean(price_moves, axis=0, keepdims=True)
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    eigvals = (singular_values**2) / max(1, t_len - 1)
    total_var = float(np.sum(eigvals))
    if total_var <= 1e-24:
        return (), 0.0

    count = min(n_factors, len(eigvals))
    factors: list[PcaFactorExposure] = []
    sum_sq_pnl = 0.0
    for idx in range(count):
        sigma = math.sqrt(float(eigvals[idx]))
        loading = vt[idx].copy()
        # Canonical sign orientation: PC1 points positively on average across the curve.
        if idx == 0 and float(np.sum(loading)) < 0.0:
            loading = -loading
        elif idx == 1 and k_len >= 2 and float(loading[-1] - loading[0]) < 0.0:
            loading = -loading

        pnl_1sigma = float(np.dot(dollar_weights, loading) * sigma)
        sum_sq_pnl += pnl_1sigma * pnl_1sigma
        top_idx = np.argsort(np.abs(loading))[::-1][: min(5, k_len)]
        top_loadings = tuple((tenor_labels[j], float(loading[j])) for j in top_idx)
        factors.append(
            PcaFactorExposure(
                factor=_PCA_LABELS[idx] if idx < len(_PCA_LABELS) else f"PC{idx + 1}",
                explained_variance_ratio=float(eigvals[idx] / total_var),
                daily_factor_sigma=sigma,
                portfolio_pnl_per_1sigma=pnl_1sigma,
                top_loadings=top_loadings,
            )
        )

    # 95% one-sided normal quantile (1.6448536...) times 3-factor portfolio sigma.
    parametric_var_95 = 1.6448536269514722 * math.sqrt(sum_sq_pnl)
    return tuple(factors), parametric_var_95


def compute_full_curve_var(
    exposures: Sequence[CurveExposure],
    daily_closes_by_hub_tenor: Mapping[tuple[str, str], Mapping[date, float]],
    *,
    fx_by_hub: Mapping[str, float] | None = None,
    daily_fx_by_currency: Mapping[str, Mapping[date, float]] | None = None,
    contracts_by_hub_tenor: Mapping[tuple[str, str], Mapping[date, Contract]] | None = None,
    reporting_currency: str | None = None,
    ewma_lambda: float | None = DEFAULT_EWMA_LAMBDA,
    min_observations: int = DEFAULT_MIN_OBSERVATIONS,
    max_gap_days: int = DEFAULT_MAX_GAP_DAYS,
    as_of: date | None = None,
    map_in_delivery_to_front: bool = False,
    return_mode: str = "additive",
    horizon_days: int = 1,
    option_exposures: Sequence[OptionGreekExposure] = (),
) -> CurveVarResult:
    """Compute Full-Curve FHS-VaR, CVaR (ES 97.5%), Component ES and 3-factor PCA.

    Parameters
    ----------
    exposures:
        Open flat-price exposures per ``(hub, month)`` (long positive, short negative).
        Calendar spreads (long Winter, short Summer on the same hub) are fully supported.
    daily_closes_by_hub_tenor:
        Historical daily closes keyed by ``(HUB, YYYY-MM)`` -> ``{date: close_price}``.
    fx_by_hub:
        Spot FX multiplier from each hub's quotation currency to ``reporting_currency``.
        If omitted, all held hubs must share one currency (multiplier 1.0).
    daily_fx_by_currency:
        Optional historical daily FX rates keyed by currency code (e.g. ``"GBP"``) ->
        ``{date: fx_to_reporting}``. When provided for non-reporting currencies, daily
        scenarios jointly revalue gas price and FX rate to capture cross-asset correlation.
    ewma_lambda:
        EWMA volatility decay parameter (default ``0.94`` for Filtered Historical
        Simulation). Pass ``None`` for unweighted full-curve historical simulation.
    as_of:
        The valuation day. A held month whose delivery has begun by then is in delivery: its
        own contract has stopped trading, so its history ends before today's market.

    Freshness: the scenarios end on the last day common to every held series. When a held
    month is in delivery (``as_of`` given), or that last common day is more than
    ``max_gap_days`` behind the newest close of any held month, no figure is given
    (``refusal`` is ``CURVE_REFUSAL_STALE``, ``stale_series`` names the series behind it):
    the latest move in the scenarios would be weeks old. ``closes_to`` is the last common
    day actually used.
    """

    if return_mode not in {"additive", "log"}:
        raise ValueError(f"return_mode must be 'additive' or 'log', got {return_mode!r}")
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1")
    method = "fhs_full_curve_ewma" if ewma_lambda is not None else "hs_full_curve"
    if return_mode == "log":
        method = f"{method}_log"
    if horizon_days > 1:
        method = f"{method}_{horizon_days}d"
    # Aggregate duplicate (hub, month) entries deterministically, folding option deltas + gammas.
    agg: dict[tuple[str, str], tuple[float, str]] = {}
    gamma_by_key: dict[tuple[str, str], float] = {}
    for exp in exposures:
        key = (exp.hub_upper, exp.month)
        prev_mwh, _ = agg.get(key, (0.0, exp.resolved_currency))
        agg[key] = (prev_mwh + float(exp.mwh), exp.resolved_currency)
    for opt in option_exposures:
        key = (opt.hub_upper, opt.month)
        prev_mwh, _ = agg.get(key, (0.0, opt.resolved_currency))
        agg[key] = (prev_mwh + float(opt.delta_mwh), opt.resolved_currency)
        gamma_by_key[key] = gamma_by_key.get(key, 0.0) + float(opt.gamma_mwh_per_unit)

    active = [
        (hub, month, mwh, ccy)
        for (hub, month), (mwh, ccy) in sorted(agg.items())
        if abs(mwh) > 1e-9
    ]
    if not active:
        return CurveVarResult(
            var_95_1d=0.0,
            var_99_1d=0.0,
            cvar_975_1d=0.0,
            cvar_95_1d=0.0,
            observations=0,
            method=method,
            ewma_lambda=ewma_lambda,
            fx_correlation_included=False,
            reporting_currency=reporting_currency,
            tenors_priced=0,
        )

    held_currencies = {ccy for _, _, _, ccy in active}
    if fx_by_hub is None and daily_fx_by_currency is None and len(held_currencies) > 1:
        raise ValueError(
            "hubs quote in different currencies ("
            + ", ".join(sorted(held_currencies))
            + "); pass fx_by_hub or daily_fx_by_currency"
        )

    # Normalize lookup keys to uppercase hub.
    normalized_closes: dict[tuple[str, str], Mapping[date, float]] = {
        (h.upper(), m): series for (h, m), series in daily_closes_by_hub_tenor.items()
    }
    normalized_contracts: dict[tuple[str, str], Mapping[date, Contract]] = {
        (h.upper(), m): series for (h, m), series in (contracts_by_hub_tenor or {}).items()
    }
    normalized_fx_hist: dict[str, Mapping[date, float]] = {
        ccy.upper(): series for ccy, series in (daily_fx_by_currency or {}).items()
    }

    as_of_month = None if as_of is None else f"{as_of.year:04d}-{as_of.month:02d}"
    mapped_pillars: list[tuple[str, str]] = []
    if map_in_delivery_to_front:
        # Map in-delivery, missing, or stale-history tenors onto the nearest fresh active
        # pillar on the same hub (standard institutional rolling-pillar mapping) so prompt
        # physical books can still compute continuous VaR/CVaR instead of refusing wholesale.
        hub_candidates: dict[str, list[str]] = {}
        hub_newest_close: dict[str, date] = {}
        for (h, m), series in normalized_closes.items():
            if not series:
                continue
            if as_of_month is not None and m <= as_of_month:
                continue
            latest_day = max(series)
            prev_newest = hub_newest_close.get(h)
            if prev_newest is None or latest_day > prev_newest:
                hub_newest_close[h] = latest_day
        for (h, m), series in normalized_closes.items():
            if not series:
                continue
            if as_of_month is not None and m <= as_of_month:
                continue
            newest_day = hub_newest_close.get(h)
            if newest_day is not None and (newest_day - max(series)).days <= max_gap_days:
                hub_candidates.setdefault(h, []).append(m)
        for months in hub_candidates.values():
            months.sort()

        remapped: dict[tuple[str, str], tuple[float, str]] = {}
        for hub, month, mwh, ccy in active:
            series = normalized_closes.get((hub, month))
            newest_day = hub_newest_close.get(hub)
            is_in_delivery = as_of_month is not None and month <= as_of_month
            is_stale = not series or (
                newest_day is not None and (newest_day - max(series)).days > max_gap_days
            )
            candidates = hub_candidates.get(hub)
            target_month = month
            if (is_in_delivery or is_stale) and candidates:
                target_month = next((m for m in candidates if m >= month), candidates[0])
                if target_month != month:
                    mapped_pillars.append((f"{hub}:{month}", f"{hub}:{target_month}"))
            prev_mwh, _ = remapped.get((hub, target_month), (0.0, ccy))
            remapped[(hub, target_month)] = (prev_mwh + mwh, ccy)

        active = [
            (hub, month, mwh, ccy)
            for (hub, month), (mwh, ccy) in sorted(remapped.items())
            if abs(mwh) > 1e-9
        ]
        if not active:
            return CurveVarResult(
                var_95_1d=0.0,
                var_99_1d=0.0,
                cvar_975_1d=0.0,
                cvar_95_1d=0.0,
                observations=0,
                method=method,
                ewma_lambda=ewma_lambda,
                fx_correlation_included=False,
                reporting_currency=reporting_currency,
                tenors_priced=0,
                mapped_pillars=tuple(mapped_pillars),
            )
    mapped_pillars_tuple = tuple(mapped_pillars)

    target_ccy = (
        reporting_currency.upper()
        if reporting_currency
        else (next(iter(held_currencies)) if len(held_currencies) == 1 else None)
    )

    # Determine whether joint FX history covers every non-reporting currency held.
    fx_currencies_needed = {
        ccy for ccy in held_currencies if target_ccy is None or ccy != target_ccy
    }
    use_fx_history = bool(
        fx_currencies_needed
        and all(
            ccy in normalized_fx_hist and normalized_fx_hist[ccy] for ccy in fx_currencies_needed
        )
    )

    # Resolve spot FX fallback for each active tenor.
    spot_fx = np.ones(len(active), dtype=np.float64)
    for idx, (hub, _month, _mwh, ccy) in enumerate(active):
        if fx_by_hub is not None:
            rate = fx_by_hub.get(hub)
            if rate is None:
                return CurveVarResult(
                    var_95_1d=None,
                    var_99_1d=None,
                    cvar_975_1d=None,
                    cvar_95_1d=None,
                    observations=0,
                    method=method,
                    ewma_lambda=ewma_lambda,
                    fx_correlation_included=False,
                    reporting_currency=reporting_currency,
                    tenors_priced=len(active),
                )
            spot_fx[idx] = float(rate)
        elif use_fx_history and ccy in normalized_fx_hist:
            latest_day = max(normalized_fx_hist[ccy])
            spot_fx[idx] = float(normalized_fx_hist[ccy][latest_day])

    # Intersect common trading days across all held (hub, month) series (+ FX if joint).
    common_days: set[date] | None = None
    for hub, month, _mwh, _ccy in active:
        series = normalized_closes.get((hub, month))
        if not series:
            return CurveVarResult(
                var_95_1d=None,
                var_99_1d=None,
                cvar_975_1d=None,
                cvar_95_1d=None,
                observations=0,
                method=method,
                ewma_lambda=ewma_lambda,
                fx_correlation_included=use_fx_history,
                reporting_currency=reporting_currency,
                tenors_priced=0,
            )
        days = set(series)
        common_days = days if common_days is None else (common_days & days)

    if use_fx_history:
        for ccy in fx_currencies_needed:
            days = set(normalized_fx_hist[ccy])
            common_days = days if common_days is None else (common_days & days)

    ordered_days = sorted(common_days or ())

    # Freshness: never value the book on a history whose latest move is weeks old.
    last_close = {
        f"{hub}:{month}": max(normalized_closes[(hub, month)]) for hub, month, _mwh, _ccy in active
    }
    if use_fx_history:
        last_close.update(
            {f"FX:{ccy}": max(normalized_fx_hist[ccy]) for ccy in fx_currencies_needed}
        )
    newest = max(last_close[f"{hub}:{month}"] for hub, month, _mwh, _ccy in active)
    in_delivery = {
        f"{hub}:{month}"
        for hub, month, _mwh, _ccy in active
        if as_of_month is not None and month <= as_of_month
    }
    latest_common = ordered_days[-1] if ordered_days else None
    lagging = (
        {name for name, day in last_close.items() if (newest - day).days > max_gap_days}
        if latest_common is not None and (newest - latest_common).days > max_gap_days
        else set()
    )
    if in_delivery or lagging:
        return CurveVarResult(
            var_95_1d=None,
            var_99_1d=None,
            cvar_975_1d=None,
            cvar_95_1d=None,
            observations=0,
            method=method,
            ewma_lambda=ewma_lambda,
            fx_correlation_included=use_fx_history,
            reporting_currency=reporting_currency,
            tenors_priced=len(active),
            closes_to=latest_common,
            refusal=CURVE_REFUSAL_STALE,
            stale_series=tuple(sorted(in_delivery | lagging)),
            newest_close=newest,
            mapped_pillars=mapped_pillars_tuple,
        )

    price_moves_rows: list[list[float]] = []
    fx_moves_rows: list[list[float]] = []
    last_prices = np.zeros(len(active), dtype=np.float64)
    last_fx = spot_fx.copy()

    if ordered_days:
        latest = ordered_days[-1]
        for idx, (hub, month, _mwh, ccy) in enumerate(active):
            last_prices[idx] = float(normalized_closes[(hub, month)][latest])
            if use_fx_history and ccy in normalized_fx_hist:
                last_fx[idx] = float(normalized_fx_hist[ccy][latest])

    used_days: list[date] = []
    for prev_day, curr_day in zip(ordered_days, ordered_days[1:], strict=False):
        if (curr_day - prev_day).days > max_gap_days:
            continue
        row_p: list[float] = []
        skip = False
        for hub, month, _mwh, _ccy in active:
            series = normalized_closes[(hub, month)]
            held = normalized_contracts.get((hub, month)) or {}
            mv = contract_move(
                series[prev_day],
                series[curr_day],
                held.get(prev_day),
                held.get(curr_day),
            )
            if mv is None:
                skip = True
                break
            if return_mode == "log":
                p_prev = float(series[prev_day])
                p_curr = float(series[curr_day])
                if p_prev <= 0.0 or p_curr <= 0.0:
                    skip = True
                    break
                row_p.append(math.log(p_curr / p_prev))
            else:
                row_p.append(float(mv))
        if skip:
            continue
        price_moves_rows.append(row_p)
        used_days.extend((prev_day, curr_day))
        if use_fx_history:
            row_fx = [
                (
                    float(normalized_fx_hist[ccy][curr_day])
                    - float(normalized_fx_hist[ccy][prev_day])
                )
                if ccy in normalized_fx_hist
                else 0.0
                for _hub, _month, _mwh, ccy in active
            ]
            fx_moves_rows.append(row_fx)

    n_obs = len(price_moves_rows)
    if n_obs < min_observations:
        return CurveVarResult(
            var_95_1d=None,
            var_99_1d=None,
            cvar_975_1d=None,
            cvar_95_1d=None,
            observations=n_obs,
            method=method,
            ewma_lambda=ewma_lambda,
            fx_correlation_included=use_fx_history,
            reporting_currency=reporting_currency,
            tenors_priced=len(active),
            closes_from=min(used_days) if used_days else None,
            closes_to=latest_common if used_days else None,
            newest_close=newest,
        )

    from eurogas_quant.compute_kernel import (
        ewma_scale_matrix_fast,
        kernel_backend,
        tail_risk_fast,
    )

    raw_price_moves = np.asarray(price_moves_rows, dtype=np.float64)
    if ewma_lambda is not None:
        scaled_price_moves = ewma_scale_matrix_fast(raw_price_moves, ewma_lambda)
    else:
        scaled_price_moves = raw_price_moves

    horizon_scale = math.sqrt(float(horizon_days))
    if return_mode == "log":
        # Convert filtered log returns into price moves at today's level:
        # P_0 * (exp(r * sqrt(h)) - 1)
        effective_price_moves = last_prices[None, :] * (
            np.exp(scaled_price_moves * horizon_scale) - 1.0
        )
    else:
        effective_price_moves = scaled_price_moves * horizon_scale

    q_vec = np.asarray([mwh for _hub, _month, mwh, _ccy in active], dtype=np.float64)
    g_vec = np.asarray(
        [gamma_by_key.get((hub, month), 0.0) for hub, month, _mwh, _ccy in active],
        dtype=np.float64,
    )
    gamma_term = 0.5 * g_vec[None, :] * (effective_price_moves * effective_price_moves)

    if use_fx_history:
        raw_fx_moves = np.asarray(fx_moves_rows, dtype=np.float64)
        scaled_fx_moves = (
            ewma_scale_matrix_fast(raw_fx_moves, ewma_lambda)
            if ewma_lambda is not None
            else raw_fx_moves
        ) * horizon_scale
        # Joint revaluation: Q * ((P_0 + dP)*(FX_0 + dFX) - P_0*FX_0) + 0.5*Gamma*dP^2*FX_0
        leg_pnl = (
            q_vec[None, :]
            * (
                effective_price_moves * last_fx[None, :]
                + last_prices[None, :] * scaled_fx_moves
                + effective_price_moves * scaled_fx_moves
            )
            + gamma_term * last_fx[None, :]
        )
    else:
        leg_pnl = effective_price_moves * (q_vec * last_fx)[None, :] + gamma_term * last_fx[None, :]

    portfolio_pnl = np.sum(leg_pnl, axis=1)
    if kernel_backend() == "rust_cdylib":
        var_95, var_99, cvar_975, cvar_95 = tail_risk_fast(portfolio_pnl)
        tail_count = max(1, math.ceil((1.0 - 0.975) * n_obs - TAIL_COUNT_TOLERANCE))
        tail_mask = np.zeros(n_obs, dtype=bool)
        tail_mask[np.argsort(portfolio_pnl)[:tail_count]] = True
    else:
        var_95, var_99, cvar_975, cvar_95, tail_mask = tail_risk_metrics(portfolio_pnl)
    portfolio_vol = float(np.std(portfolio_pnl, ddof=1)) if n_obs > 1 else 0.0

    # Exact Euler Component CVaR (97.5%) by hub: sums identically to portfolio cvar_975.
    hub_indices: dict[str, list[int]] = {}
    for idx, (hub, _month, _mwh, _ccy) in enumerate(active):
        hub_indices.setdefault(hub, []).append(idx)
    component_cvar: list[tuple[str, float]] = []
    for hub in sorted(hub_indices):
        hub_tail_pnl = np.sum(leg_pnl[tail_mask][:, hub_indices[hub]], axis=1)
        component_cvar.append((hub, float(-np.mean(hub_tail_pnl))))

    # 3-factor PCA on the volatility-filtered forward curve moves.
    tenor_labels = [f"{hub}:{month}" for hub, month, _mwh, _ccy in active]
    dollar_weights = q_vec * last_fx
    pca_factors, pca_var_95 = compute_curve_pca(
        scaled_price_moves, tenor_labels, dollar_weights, n_factors=3
    )

    return CurveVarResult(
        var_95_1d=var_95,
        var_99_1d=var_99,
        cvar_975_1d=cvar_975,
        cvar_95_1d=cvar_95,
        observations=n_obs,
        method=method,
        ewma_lambda=ewma_lambda,
        fx_correlation_included=use_fx_history,
        reporting_currency=reporting_currency,
        tenors_priced=len(active),
        pca_factors=pca_factors,
        pca_parametric_var_95_1d=pca_var_95,
        component_cvar_975_by_hub=tuple(component_cvar),
        current_portfolio_vol_1d=portfolio_vol,
        closes_from=min(used_days),
        closes_to=latest_common,
        newest_close=newest,
        mapped_pillars=mapped_pillars_tuple,
    )
