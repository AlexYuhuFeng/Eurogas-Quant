"""Arbitrage-free maximum-smoothness daily Price Forward Curve (PFC) shaper.

Reconciles overlapping European gas forward strip quotes (Day-Ahead, Weekend, Balance-of-Month,
Calendar Month, Quarter, Season, Gas Year) into a smooth daily forward curve that preserves
every quoted strip's exact average without artificial weekend or month-boundary cliffs
(Benth, Koekebakker & Ollmar, 2007).

Key guarantees:
* **Exact no-arbitrage strip reproduction**: every quoted strip's weighted average (equal gas
  days or DST-aware gas-day hours) matches the input quote to numerical precision (``< 1e-8``).
* **Contradictory quotes are refused, never silently averaged**: if overlapping quotes violate
  no-arbitrage (e.g. Q1 != weighted mean of Jan, Feb, Mar), :class:`ArbitrageInconsistencyError`
  is raised naming the inconsistent residual (``docs/DECISIONS.md``).
* **Redundant consistent strips are rank-reduced via SVD**: providing both Q1 and its consistent
  constituent months produces a well-conditioned full-rank KKT system.
* **Optional seasonal / day-of-week shaping prior**: smooths the de-seasonalized curve
  ``g_t = f_t / s_t`` when prior factors ``s_t`` are supplied; flat prior (1.0) by default.
* **Direct hand-off to storage valuation**: :meth:`DailyForwardCurveResult.to_storage_periods`
  produces daily :class:`StoragePeriod` objects for :mod:`storage` and :mod:`storage_extrinsic`.

Pure domain analytics (NumPy only): no DB, no HTTP, no clock. Advisory only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Literal

import numpy as np

from eurogas_quant.optimization.storage import StoragePeriod

WeightBasis = Literal["equal", "hours"]
DEFAULT_CONSISTENCY_TOL = 1e-5
DEFAULT_FIRST_DIFF_REG = 1e-4
DEFAULT_RIDGE_REG = 1e-12


class ArbitrageInconsistencyError(ValueError):
    """Raised when overlapping strip quotes violate no-arbitrage consistency."""

    def __init__(self, message: str, *, max_residual: float, residuals: dict[str, float]) -> None:
        super().__init__(message)
        self.max_residual = max_residual
        self.residuals = residuals


@dataclass(frozen=True, slots=True)
class StripQuote:
    """One market forward strip quote covering ``[start_day, end_day]`` inclusive."""

    product_id: str
    start_day: date
    end_day: date
    price_per_mwh: float
    weight_basis: WeightBasis = "equal"

    def __post_init__(self) -> None:
        if not self.product_id or not self.product_id.strip():
            raise ValueError("product_id must be non-empty")
        if self.end_day < self.start_day:
            raise ValueError(f"strip {self.product_id}: end_day precedes start_day")
        if not math.isfinite(self.price_per_mwh):
            raise ValueError(f"strip {self.product_id}: price_per_mwh must be finite")
        if self.weight_basis not in ("equal", "hours"):
            raise ValueError(f"strip {self.product_id}: unknown weight_basis {self.weight_basis!r}")


@dataclass(frozen=True, slots=True)
class DailyForwardCurveResult:
    """Arbitrage-free daily forward curve and verification diagnostics."""

    days: tuple[date, ...]
    prices_per_mwh: tuple[float, ...]
    strip_residuals: tuple[tuple[str, float], ...]
    max_strip_error: float
    curvature_l2: float
    redundant_strips_dropped: int
    shaping_applied: bool

    def price_on(self, day: date) -> float:
        idx = (day - self.days[0]).days
        if not (0 <= idx < len(self.days)) or self.days[idx] != day:
            raise KeyError(day)
        return self.prices_per_mwh[idx]

    def by_day(self) -> dict[date, float]:
        return dict(zip(self.days, self.prices_per_mwh, strict=True))

    def to_storage_periods(self) -> tuple[StoragePeriod, ...]:
        """Convert daily PFC into :class:`StoragePeriod` inputs for storage LP / extrinsic."""

        return tuple(
            StoragePeriod(period_id=d.isoformat(), market_price_gbp_mwh=p)
            for d, p in zip(self.days, self.prices_per_mwh, strict=True)
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "days": [d.isoformat() for d in self.days],
            "prices_per_mwh": [round(p, 6) for p in self.prices_per_mwh],
            "strip_residuals": {pid: round(res, 9) for pid, res in self.strip_residuals},
            "max_strip_error": round(self.max_strip_error, 9),
            "curvature_l2": round(self.curvature_l2, 6),
            "redundant_strips_dropped": self.redundant_strips_dropped,
            "shaping_applied": self.shaping_applied,
        }


def _day_hours(day: date) -> float:
    from eurogas_quant.market.gas_day import gas_day_start_for_date

    start = gas_day_start_for_date(day)
    end = gas_day_start_for_date(day + timedelta(days=1))
    return max(1.0, (end - start).total_seconds() / 3600.0)


def build_arbitrage_free_daily_curve(
    quotes: Sequence[StripQuote],
    *,
    start_day: date | None = None,
    end_day: date | None = None,
    shaping_factors: Mapping[date, float] | None = None,
    weekend_factor: float = 1.0,
    consistency_tol: float = DEFAULT_CONSISTENCY_TOL,
    first_diff_weight: float = DEFAULT_FIRST_DIFF_REG,
) -> DailyForwardCurveResult:
    """Build the maximum-smoothness arbitrage-free daily forward curve from ``quotes``.

    Args:
        quotes: Non-empty sequence of strip quotes covering gas days in the horizon.
        start_day: Optional explicit horizon start date (default: earliest quote start).
        end_day: Optional explicit horizon end date (default: latest quote end).
        shaping_factors: Optional positive multiplicative seasonal prior per gas day.
        weekend_factor: Optional positive multiplier applied to Sat/Sun when
            ``shaping_factors`` does not explicitly specify a day (default ``1.0``, flat).
        consistency_tol: Maximum allowed inconsistency across overlapping strip quotes.
        first_diff_weight: Small first-difference smoothness tie-breaker for horizon endpoints.
    """

    if not quotes:
        raise ValueError("quotes must be non-empty")
    if not math.isfinite(weekend_factor) or weekend_factor <= 0.0:
        raise ValueError("weekend_factor must be finite and positive")
    if not math.isfinite(consistency_tol) or consistency_tol < 0.0:
        raise ValueError("consistency_tol must be finite and non-negative")
    if not math.isfinite(first_diff_weight) or first_diff_weight < 0.0:
        raise ValueError("first_diff_weight must be finite and non-negative")

    horizon_start = start_day or min(q.start_day for q in quotes)
    horizon_end = end_day or max(q.end_day for q in quotes)
    if horizon_end < horizon_start:
        raise ValueError("end_day must be on or after start_day")
    n_days = (horizon_end - horizon_start).days + 1
    if n_days > 1826:
        raise ValueError("daily forward curve horizon cannot exceed 5 years (1826 days)")

    days = tuple(horizon_start + timedelta(days=i) for i in range(n_days))

    # Build positive multiplicative shaping prior s_t (flat 1.0 when none supplied).
    prior = np.ones(n_days, dtype=np.float64)
    shaping_applied = abs(weekend_factor - 1.0) > 1e-12 or bool(shaping_factors)
    for idx, day in enumerate(days):
        if shaping_factors is not None and day in shaping_factors:
            fac = float(shaping_factors[day])
            if not math.isfinite(fac) or fac <= 0.0:
                raise ValueError(f"shaping factor on {day.isoformat()} must be finite and positive")
            prior[idx] = fac
        elif day.weekday() >= 5:
            prior[idx] = float(weekend_factor)

    # Assemble weighted strip-average constraint matrix A_f @ f = p_vec.
    m_quotes = len(quotes)
    a_f = np.zeros((m_quotes, n_days), dtype=np.float64)
    p_vec = np.empty(m_quotes, dtype=np.float64)
    hours_cache: dict[date, float] = {}
    for q_idx, q in enumerate(quotes):
        if q.start_day < horizon_start or q.end_day > horizon_end:
            raise ValueError(
                f"strip {q.product_id} ({q.start_day}..{q.end_day}) lies outside "
                f"horizon ({horizon_start}..{horizon_end})"
            )
        i0 = (q.start_day - horizon_start).days
        i1 = (q.end_day - horizon_start).days
        if q.weight_basis == "hours":
            weights = np.array(
                [hours_cache.setdefault(days[t], _day_hours(days[t])) for t in range(i0, i1 + 1)],
                dtype=np.float64,
            )
        else:
            weights = np.ones(i1 - i0 + 1, dtype=np.float64)
        a_f[q_idx, i0 : i1 + 1] = weights / float(np.sum(weights))
        p_vec[q_idx] = float(q.price_per_mwh)

    # Change variables to de-seasonalized curve g = f / prior -> C @ g = p_vec.
    c_full = a_f * prior[None, :]

    # SVD rank-reduction + exact no-arbitrage consistency check:
    # C = U @ diag(S) @ Vt. A solution exists iff U_null^T @ p == 0 (within consistency_tol).
    u_mat, s_vals, vt_mat = np.linalg.svd(c_full, full_matrices=True)
    tol_rank = max(c_full.shape) * np.finfo(np.float64).eps * (s_vals[0] if s_vals.size else 1.0)
    rank = int(np.sum(s_vals > tol_rank))
    redundant_dropped = m_quotes - rank

    if redundant_dropped > 0:
        # Project p_vec onto column space of C and inspect exact strip-by-strip discrepancy.
        u_r = u_mat[:, :rank]
        p_proj = u_r @ (u_r.T @ p_vec)
        discrepancy = p_vec - p_proj
        max_disc = float(np.max(np.abs(discrepancy)))
        if max_disc > consistency_tol:
            res_map = {
                quotes[i].product_id: round(float(discrepancy[i]), 6)
                for i in range(m_quotes)
                if abs(float(discrepancy[i])) > consistency_tol * 0.1
            }
            raise ArbitrageInconsistencyError(
                f"overlapping strip quotes are arbitrage-inconsistent "
                f"(max residual {max_disc:.6f} > tol {consistency_tol:.6f}): {res_map}",
                max_residual=max_disc,
                residuals=res_map,
            )

    # Reduced full-row-rank constraints: Vt[:rank] @ g = (U[:, :rank]^T @ p_vec) / S[:rank].
    c_red = vt_mat[:rank, :]
    b_red = (u_mat[:, :rank].T @ p_vec) / s_vals[:rank]

    # Build SPD quadratic smoothness Hessian H on g:
    #   H = D2^T D2 + first_diff_weight * D1^T D1 + ridge * I
    h_mat = DEFAULT_RIDGE_REG * np.eye(n_days, dtype=np.float64)
    if n_days >= 3:
        d2 = np.zeros((n_days - 2, n_days), dtype=np.float64)
        idx = np.arange(n_days - 2)
        d2[idx, idx] = 1.0
        d2[idx, idx + 1] = -2.0
        d2[idx, idx + 2] = 1.0
        h_mat += d2.T @ d2
    if n_days >= 2 and first_diff_weight > 0.0:
        d1 = np.zeros((n_days - 1, n_days), dtype=np.float64)
        idx1 = np.arange(n_days - 1)
        d1[idx1, idx1] = -1.0
        d1[idx1, idx1 + 1] = 1.0
        h_mat += float(first_diff_weight) * (d1.T @ d1)

    # Solve KKT block system: [[2H, C_red^T], [C_red, 0]] [g; mu] = [0; b_red].
    kkt_size = n_days + rank
    kkt = np.zeros((kkt_size, kkt_size), dtype=np.float64)
    kkt[:n_days, :n_days] = 2.0 * h_mat
    kkt[:n_days, n_days:] = c_red.T
    kkt[n_days:, :n_days] = c_red
    rhs = np.zeros(kkt_size, dtype=np.float64)
    rhs[n_days:] = b_red

    sol = np.linalg.solve(kkt, rhs)
    g_opt = sol[:n_days]
    f_opt = g_opt * prior

    strip_averages = a_f @ f_opt
    residuals = strip_averages - p_vec
    max_err = float(np.max(np.abs(residuals)))
    if n_days >= 3:
        d2_g = g_opt[2:] - 2.0 * g_opt[1:-1] + g_opt[:-2]
        curvature_l2 = float(math.sqrt(float(np.sum(d2_g * d2_g))))
    else:
        curvature_l2 = 0.0

    return DailyForwardCurveResult(
        days=days,
        prices_per_mwh=tuple(float(v) for v in f_opt),
        strip_residuals=tuple((quotes[i].product_id, float(residuals[i])) for i in range(m_quotes)),
        max_strip_error=max_err,
        curvature_l2=curvature_l2,
        redundant_strips_dropped=redundant_dropped,
        shaping_applied=shaping_applied,
    )
