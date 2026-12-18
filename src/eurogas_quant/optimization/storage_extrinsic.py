r"""Storage extrinsic valuation: Rolling Intrinsic (HiGHS LP) + LSMC (Boogert & de Jong).

In European gas storage trading, static intrinsic value (locking the Summer-Winter
spread on Day 0) typically captures only 50-75% of a fast-cycle salt cavern's or
depleted field's true economic value. The remaining **extrinsic value** comes from
re-optimizing injection/withdrawal decisions as prompt and forward spreads fluctuate.

This module implements both institutional valuation benchmarks on top of the exact
HiGHS LP storage engine (``optimization.storage``):

1. **Two-Factor Forward Curve Simulator (Clewlow-Strickland / Schwartz-Smith)**:
   Martingale log-normal forward curve dynamics with short-term mean reversion
   (:math:`\\kappa, \\sigma_s`), long-term volatility (:math:`\\sigma_l`), factor
   correlation (:math:`\\rho`), and antithetic variates for low Monte Carlo variance.
2. **Rolling Intrinsic (RI)**:
   Along each simulated forward-curve evolution, re-solves the remaining horizon with
   HiGHS LP (honoring nonlinear ratchet curves) and rebalances the forward hedge,
   giving a tight, tradeable lower bound on total storage value.
3. **Least-Squares Monte Carlo (LSMC, Boogert & de Jong 2008)**:
   Backward dynamic programming over an inventory grid aligned to the full-rate moves, with
   cubic regression of continuation values on spot, regressed on one path set and valued
   out of sample on another. Reported as a cross-check with a zero-volatility convergence
   flag (it must reproduce intrinsic within 0.5 %).

The headline (``total_value_gbp``) is the rolling-intrinsic value, stated in
``headline_method``; it is never the larger of the legs. Every ``*_gbp`` figure is in the
currency of the prices supplied (the suffix is historical); the request layer states it
beside the result (``optimization/storage_extrinsic_request.py``, ``run_currency.py``).

Pure domain analytics: no DB, no HTTP, advisory only.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from eurogas_quant.compute_kernel import (
    LsmcMoveTable,
    lsmc_backward_step_rust,
    lsmc_forward_step_rust,
)
from eurogas_quant.optimization.storage import (
    StorageFacility,
    StoragePeriod,
    optimize_storage_dispatch,
)
from eurogas_quant.optimization.storage_lsmc import (
    _basis,
    _candidate_moves,
    _interp_rows,
    _lsmc_backward_step,
    _lsmc_move_tables,
    _refine_grid,
    _terminal_values,
)

_DEFAULT_OPTIMIZE_STORAGE_DISPATCH = optimize_storage_dispatch


class StorageSolveNotOptimal(ValueError):  # noqa: N818 - reads as the condition it names
    """A storage dispatch solve inside a valuation did not return an optimal plan.

    ``status`` is the dispatch status (``infeasible``, ``time_limit_reached``); ``stage`` says
    which solve: ``intrinsic`` (today's curve) or ``rolling_intrinsic`` (a re-solve of the
    remaining periods on one simulated curve, ``path`` and ``step`` naming it). Raised instead
    of indexing into an empty plan, so the route answers with a named error, never a 500.
    """

    def __init__(
        self, status: str, *, stage: str, path: int | None = None, step: int | None = None
    ) -> None:
        self.status, self.stage, self.path, self.step = status, stage, path, step
        where = "" if path is None else f" on simulated path {path}, period {step}"
        super().__init__(
            f"storage dispatch not solved ({status}) in the {stage.replace('_', ' ')} "
            f"valuation{where}; no value is given"
        )


@dataclass(frozen=True)
class TwoFactorCurveParams:
    """Two-factor seasonal forward curve volatility parameters (annualized)."""

    short_vol: float = 0.55  # prompt/spot volatility (e.g. 55% annualized on TTF/NBP)
    long_vol: float = 0.22  # back-end volatility
    mean_reversion: float = 3.5  # kappa (1/year): ~3.4-month half-life
    correlation: float = 0.45  # rho between short and long factors
    dt_years: float = 1.0 / 12.0  # step size (1/12 monthly, 1/365 daily)
    discount_rate: float = 0.0  # continuous annual risk-free rate

    def __post_init__(self) -> None:
        if self.short_vol < 0.0 or self.long_vol < 0.0:
            raise ValueError("volatilities must be non-negative")
        if self.mean_reversion < 0.0:
            raise ValueError("mean_reversion must be non-negative")
        if not (-1.0 <= self.correlation <= 1.0):
            raise ValueError("correlation must be in [-1, 1]")
        if self.dt_years <= 0.0:
            raise ValueError("dt_years must be positive")
        if self.discount_rate < -0.5 or self.discount_rate > 1.0:
            raise ValueError("discount_rate out of plausible range")


#: The leg reported as ``total_value_gbp`` (and in the ``path_value_p*`` fields).
HEADLINE_METHOD = "rolling_intrinsic"
#: v2: rolling-intrinsic headline (no maximum of legs), per-leg percentiles, LSMC on an aligned
#: grid valued out of sample with a zero-volatility convergence flag.
STORAGE_EXTRINSIC_METHOD = "highs_rolling_intrinsic_headline_lsmc_check_v2"
#: Rolling intrinsic re-solves the dispatch once per path for every period after the first, so
#: its work is ``rolling_intrinsic_paths * (periods - 1)`` HiGHS solves (about 0.6-0.75 ms each
#: at 30-60 periods). The API bounds that product so a request stays a few seconds: the default
#: of 64 paths over 60 periods (3,776 solves) is about 3 s; 256 paths over 60 periods was 11 s.
MAX_ROLLING_INTRINSIC_SOLVES = 4096
#: The budget of one background valuation (a functional run of kind ``STORAGE_EXTRINSIC``):
#: 256 paths over 60 periods, the old route maximum, 15,104 solves. Measured on one thread
#: (4-core machine, 2026-12-04) at the request maxima (60 periods, 256 rolling-intrinsic paths,
#: 4,096 LSMC paths, 51 levels): 11.4 s for a plain facility, 16.1 s for one whose rates do not
#: divide the working range and 21.7 s with a three-point ratchet (its solves take about 1.2 ms
#: rather than 0.7 ms, and its LSMC grid is refined). That stays inside a run's default 60 s
#: deadline with room for a busy machine. Every request the field limits accept is inside it;
#: the budget is checked on its own so that widening a field limit cannot widen the work.
MAX_BACKGROUND_ROLLING_INTRINSIC_SOLVES = 15_104


def rolling_intrinsic_solves(periods: int, rolling_intrinsic_paths: int) -> int:
    """HiGHS solves the rolling-intrinsic leg makes for this many periods and paths."""

    return rolling_intrinsic_paths * max(periods - 1, 0)


@dataclass(frozen=True)
class StorageExtrinsicResult:
    """Intrinsic, Rolling Intrinsic, and LSMC extrinsic storage valuation.

    ``total_value_gbp`` is the leg named by ``headline_method`` (rolling intrinsic), and the
    ``path_value_p*`` fields are that leg's percentiles. Each leg also carries its own
    percentiles and standard error. LSMC is a cross-check: use it only when
    ``lsmc_converged`` is True.
    """

    intrinsic_value_gbp: float
    rolling_intrinsic_value_gbp: float
    lsmc_total_value_gbp: float
    extrinsic_rolling_intrinsic_gbp: float
    extrinsic_lsmc_gbp: float
    extrinsic_value_gbp: float
    total_value_gbp: float
    extrinsic_share_pct: float
    delta_hedge_mwh: tuple[tuple[str, float], ...]
    path_value_p10_gbp: float
    path_value_p50_gbp: float
    path_value_p90_gbp: float
    lsmc_paths: int
    rolling_intrinsic_paths: int
    inventory_grid_points: int
    solve_ms: float
    rolling_intrinsic_p10_gbp: float = 0.0
    rolling_intrinsic_p50_gbp: float = 0.0
    rolling_intrinsic_p90_gbp: float = 0.0
    rolling_intrinsic_std_error_gbp: float = 0.0
    lsmc_p10_gbp: float = 0.0
    lsmc_p50_gbp: float = 0.0
    lsmc_p90_gbp: float = 0.0
    lsmc_std_error_gbp: float = 0.0
    lsmc_zero_vol_value_gbp: float = 0.0
    lsmc_converged: bool = False
    lsmc_grid_aligned: bool = False
    lsmc_inventory_levels: int = 0
    headline_method: str = HEADLINE_METHOD
    method: str = STORAGE_EXTRINSIC_METHOD

    def as_dict(self) -> dict[str, Any]:
        return {
            "intrinsic_value_gbp": round(self.intrinsic_value_gbp, 2),
            "rolling_intrinsic_value_gbp": round(self.rolling_intrinsic_value_gbp, 2),
            "lsmc_total_value_gbp": round(self.lsmc_total_value_gbp, 2),
            "extrinsic_rolling_intrinsic_gbp": round(self.extrinsic_rolling_intrinsic_gbp, 2),
            "extrinsic_lsmc_gbp": round(self.extrinsic_lsmc_gbp, 2),
            "extrinsic_value_gbp": round(self.extrinsic_value_gbp, 2),
            "total_value_gbp": round(self.total_value_gbp, 2),
            "extrinsic_share_pct": round(self.extrinsic_share_pct, 2),
            "delta_hedge_mwh": [
                {"period_id": pid, "net_sell_mwh": round(val, 2)}
                for pid, val in self.delta_hedge_mwh
            ],
            "path_value_p10_gbp": round(self.path_value_p10_gbp, 2),
            "path_value_p50_gbp": round(self.path_value_p50_gbp, 2),
            "path_value_p90_gbp": round(self.path_value_p90_gbp, 2),
            "lsmc_paths": self.lsmc_paths,
            "rolling_intrinsic_paths": self.rolling_intrinsic_paths,
            "inventory_grid_points": self.inventory_grid_points,
            "solve_ms": round(self.solve_ms, 2),
            "rolling_intrinsic_p10_gbp": round(self.rolling_intrinsic_p10_gbp, 2),
            "rolling_intrinsic_p50_gbp": round(self.rolling_intrinsic_p50_gbp, 2),
            "rolling_intrinsic_p90_gbp": round(self.rolling_intrinsic_p90_gbp, 2),
            "rolling_intrinsic_std_error_gbp": round(self.rolling_intrinsic_std_error_gbp, 2),
            "lsmc_p10_gbp": round(self.lsmc_p10_gbp, 2),
            "lsmc_p50_gbp": round(self.lsmc_p50_gbp, 2),
            "lsmc_p90_gbp": round(self.lsmc_p90_gbp, 2),
            "lsmc_std_error_gbp": round(self.lsmc_std_error_gbp, 2),
            "lsmc_zero_vol_value_gbp": round(self.lsmc_zero_vol_value_gbp, 2),
            "lsmc_converged": self.lsmc_converged,
            "lsmc_grid_aligned": self.lsmc_grid_aligned,
            "lsmc_inventory_levels": self.lsmc_inventory_levels,
            "headline_method": self.headline_method,
            "method": self.method,
        }


def simulate_two_factor_forward_curves(
    initial_curve: Sequence[float],
    params: TwoFactorCurveParams,
    *,
    n_paths: int = 256,
    seed: int = 42,
) -> np.ndarray:
    """Simulate risk-neutral two-factor forward curve evolutions with antithetic variates.

    Returns an array ``curves`` of shape ``(n_paths, N, N)`` where ``curves[p, m, k]``
    is the simulated forward price at decision step ``m`` for delivery period ``k >= m``
    (and ``curves[p, m, m]`` is the realized spot price at period ``m``).
    """

    f0 = np.asarray(initial_curve, dtype=np.float64)
    n_steps = int(f0.shape[0])
    if n_steps == 0:
        raise ValueError("initial_curve must be non-empty")
    if np.any(f0 <= 0.0):
        raise ValueError("two-factor log-normal curve simulation requires strictly positive prices")
    if n_paths < 2:
        raise ValueError("n_paths must be at least 2")

    # Round to even count for exact antithetic pairing.
    half = (n_paths + 1) // 2

    rng = np.random.default_rng(seed)
    z1_half = rng.standard_normal((half, n_steps))
    z2_half = rng.standard_normal((half, n_steps))
    z1 = np.concatenate([z1_half, -z1_half], axis=0)
    z2_indep = np.concatenate([z2_half, -z2_half], axis=0)

    rho = params.correlation
    sqrt_one_minus_rho2 = math.sqrt(max(0.0, 1.0 - rho * rho))
    w1 = z1
    w2 = rho * z1 + sqrt_one_minus_rho2 * z2_indep

    from eurogas_quant.compute_kernel import two_factor_forward_curves_fast

    curves = two_factor_forward_curves_fast(
        f0,
        w1,
        w2,
        short_vol=params.short_vol,
        long_vol=params.long_vol,
        mean_reversion=params.mean_reversion,
        rho=rho,
        dt=params.dt_years,
    )
    return curves[:n_paths]


#: Relative gap between the zero-volatility LSMC value and the intrinsic value within which the
#: LSMC leg is said to converge (review 2026-12-03, finding 2 and test 2: "within 0.5 %").
LSMC_CONVERGENCE_TOLERANCE = 0.005
#: An aligned grid is used when it has at most this many levels, even if fewer were asked for:
#: on an aligned grid LSMC is exact at zero volatility, which is worth the extra time.
LSMC_ALIGNED_LEVEL_CAP = 41
#: Inventory resolution used to find a grid that every full-rate move lands on (1 kWh).
_LATTICE_UNIT_MWH = 1e-3
#: Seed offsets of the independent path sets (rolling intrinsic uses ``seed`` itself).
_LSMC_REGRESSION_SEED_OFFSET = 1009
_LSMC_VALUATION_SEED_OFFSET = 2003


def lsmc_inventory_grid(facility: StorageFacility, max_points: int) -> tuple[np.ndarray, bool]:
    """Inventory levels for LSMC, and whether every full-rate move lands on one of them.

    Boogert & de Jong price storage on an inventory grid. A uniform grid whose step does not
    divide the injection and withdrawal rates cannot hold a full-rate move: with 15 levels on a
    1,000 MWh store the 100 MWh/period rate became 71.4 MWh and LSMC came out 29 % below
    intrinsic at zero volatility (review 2026-12-03, finding 2). The grid here is the lattice
    spanned by the working range, the start and target inventory, the ratchet breakpoints and
    the full-rate inventory moves (their greatest common step, to 1 kWh) when that lattice has
    at most ``max_points`` (or :data:`LSMC_ALIGNED_LEVEL_CAP`) levels; ``aligned`` is True then,
    unless a ratchet curve makes the rate move with inventory. Otherwise it is a uniform grid
    of ``max_points`` levels that also holds the start and target inventory (``aligned``
    False).
    Either way the policy may also move at full rate to a level between grid points, valued by
    linear interpolation in inventory (:func:`_run_lsmc`).
    """

    low, high = facility.minimum_inventory_mwh, facility.maximum_inventory_mwh
    span = high - low
    if span <= 0.0:
        return np.asarray([low], dtype=np.float64), True
    moves = [
        span,
        facility.initial_inventory_mwh - low,
        facility.maximum_injection_mwh * facility.injection_efficiency,
        facility.maximum_withdrawal_mwh / facility.withdrawal_efficiency,
    ]
    if facility.terminal_inventory_mwh is not None:
        moves.append(facility.terminal_inventory_mwh - low)
    for segment in facility.ratchet_segments:
        moves.extend(
            (
                segment.inventory_mwh - low,
                segment.max_injection_mwh * facility.injection_efficiency,
                segment.max_withdrawal_mwh / facility.withdrawal_efficiency,
            )
        )
    step_units = 0
    exact = True
    for value in moves:
        units = round(abs(value) / _LATTICE_UNIT_MWH)
        if abs(units * _LATTICE_UNIT_MWH - abs(value)) > 1e-9 * max(1.0, abs(value)):
            exact = False
        step_units = math.gcd(step_units, units)
    if exact and step_units > 0:
        step = step_units * _LATTICE_UNIT_MWH
        count = round(span / step) + 1
        if count <= max(max_points, LSMC_ALIGNED_LEVEL_CAP):
            # Under a ratchet curve the rate moves with inventory, so a part-rate move can
            # still fall between levels: the lattice is a good start but not exact.
            aligned = not facility.ratchet_segments
            return low + step * np.arange(count, dtype=np.float64), aligned
    grid = np.linspace(low, high, max_points)
    extra = [facility.initial_inventory_mwh]
    if facility.terminal_inventory_mwh is not None:
        extra.append(facility.terminal_inventory_mwh)
    return np.unique(np.concatenate([grid, np.asarray(extra, dtype=np.float64)])), False


def calibrate_two_factor_from_iv_term_structure(
    maturities_years: Sequence[float],
    atm_implied_vols: Sequence[float],
    *,
    correlation: float = 0.45,
    dt_years: float = 1.0 / 12.0,
    discount_rate: float = 0.0,
) -> TwoFactorCurveParams:
    """Calibrate ``TwoFactorCurveParams`` to an observed ATM implied volatility term structure.

    In the Clewlow-Strickland two-factor model, the annualized integrated variance of a
    forward contract maturing at ``T`` is:
    ``(sigma_s^2 / (2*kappa*T))*(1 - exp(-2*kappa*T)) + sigma_l^2``
    ``+ 2*rho*sigma_s*sigma_l*(1 - exp(-kappa*T)) / (kappa*T)``.
    Fits ``(short_vol, long_vol, mean_reversion)`` by deterministic grid + coordinate refinement
    against observed ``options.py`` Black-76 ATM implied volatilities.
    """

    if len(maturities_years) != len(atm_implied_vols) or len(maturities_years) < 2:
        raise ValueError("Need at least 2 (maturity_years, atm_implied_vol) points to calibrate")
    taus = np.asarray(maturities_years, dtype=np.float64)
    vols = np.asarray(atm_implied_vols, dtype=np.float64)
    if np.any(taus <= 0.0) or np.any(vols <= 0.0):
        raise ValueError("maturities_years and atm_implied_vols must be strictly positive")

    target_var = vols * vols
    best_err = math.inf
    best_tuple = (float(vols[0]), float(vols[-1]), 3.5)
    rho = float(correlation)

    def _model_var(sig_s: float, sig_l: float, kappa: float) -> np.ndarray:
        kt = np.maximum(1e-8, kappa * taus)
        term_s = (sig_s * sig_s) * (1.0 - np.exp(-2.0 * kt)) / (2.0 * kt)
        term_l = sig_l * sig_l
        term_c = 2.0 * rho * sig_s * sig_l * (1.0 - np.exp(-kt)) / kt
        return term_s + term_l + term_c

    long_floor = max(0.05, float(np.min(vols)) * 0.5)
    long_ceil = float(np.max(vols)) * 1.1
    short_ceil = float(np.max(vols)) * 2.5

    for kappa in (0.75, 1.5, 2.5, 3.5, 5.0, 7.5, 10.0):
        for sig_l in np.linspace(long_floor, long_ceil, 9):
            for sig_s in np.linspace(0.05, short_ceil, 12):
                pred = _model_var(float(sig_s), float(sig_l), float(kappa))
                err = float(np.mean((pred - target_var) ** 2))
                if err < best_err:
                    best_err = err
                    best_tuple = (float(sig_s), float(sig_l), float(kappa))

    # Local coordinate refinement around best coarse point.
    sig_s, sig_l, kappa = best_tuple
    for step_scale in (0.15, 0.05, 0.015):
        improved = True
        while improved:
            improved = False
            for d_s, d_l, d_k in (
                (step_scale, 0.0, 0.0),
                (-step_scale, 0.0, 0.0),
                (0.0, step_scale, 0.0),
                (0.0, -step_scale, 0.0),
                (0.0, 0.0, step_scale * 4.0),
                (0.0, 0.0, -step_scale * 4.0),
            ):
                ns = max(0.01, sig_s + d_s)
                nl = max(0.01, sig_l + d_l)
                nk = max(0.1, kappa + d_k)
                err = float(np.mean((_model_var(ns, nl, nk) - target_var) ** 2))
                if err < best_err - 1e-12:
                    best_err = err
                    sig_s, sig_l, kappa = ns, nl, nk
                    improved = True

    return TwoFactorCurveParams(
        short_vol=round(sig_s, 6),
        long_vol=round(sig_l, 6),
        mean_reversion=round(kappa, 6),
        correlation=rho,
        dt_years=dt_years,
        discount_rate=discount_rate,
    )


def _run_lsmc(
    facility: StorageFacility,
    periods: Sequence[StoragePeriod],
    regression_paths: np.ndarray,
    valuation_paths: np.ndarray,
    *,
    dt_years: float,
    discount_rate: float,
    grid: np.ndarray,
    regression_next_fwd: np.ndarray | None = None,
    valuation_next_fwd: np.ndarray | None = None,
    checkpoint: Callable[[], None] | None = None,
) -> tuple[float, np.ndarray]:
    """Least-Squares Monte Carlo (Boogert & de Jong 2008), valued out of sample.

    When ``regression_next_fwd`` / ``valuation_next_fwd`` (next-period forward prices
    ``curves[:, t, t+1]``) are provided, uses a 2-factor state regression basis
    ``(1, S_t, S_t^2, S_t^3, F_{t,t+1}, S_t * F_{t,t+1})`` to capture prompt-vs-forward
    spread optionality in two-factor gas storage valuation. ``checkpoint`` is called before
    each period of the backward pass.
    """

    n_reg, n_steps = regression_paths.shape
    df_step = math.exp(-discount_rate * dt_years)
    f0 = np.asarray([p.market_price_gbp_mwh for p in periods], dtype=np.float64)
    max_price = float(max(np.max(np.abs(regression_paths)), np.max(np.abs(valuation_paths))))
    levels = grid.size
    eta_inj = facility.injection_efficiency
    eta_wd = facility.withdrawal_efficiency
    c_inj = facility.injection_cost_gbp_mwh
    c_wd = facility.withdrawal_cost_gbp_mwh

    precomp_moves = _lsmc_move_tables(facility, grid)

    reg_rows = np.arange(n_reg)
    move_table = LsmcMoveTable(precomp_moves)
    coefficients: list[np.ndarray] = [np.empty(0)] * n_steps
    val_next = _terminal_values(facility, grid, n_reg, max_price)
    tick = checkpoint or _no_checkpoint
    for t in range(n_steps - 1, -1, -1):
        tick()
        spot = regression_paths[:, t]
        use_2f = (
            regression_next_fwd is not None
            and valuation_next_fwd is not None
            and t + 1 < n_steps
            and n_reg >= 12
        )
        reg_nf = regression_next_fwd[:, t] if use_2f else None
        nf0 = float(f0[t + 1]) if use_2f else None
        b_mat = _basis(spot, f0[t], reg_nf, nf0)
        disc_next = df_step * val_next
        if t == 0:
            # Every path shares today's price: the conditional mean is the plain mean.
            coeffs = np.zeros((b_mat.shape[1], levels), dtype=np.float64)
            coeffs[0, :] = np.mean(disc_next, axis=0)
        else:
            coeffs, _, _, _ = np.linalg.lstsq(b_mat, disc_next, rcond=None)
        coefficients[t] = coeffs
        regressed = b_mat @ coeffs
        native = lsmc_backward_step_rust(
            spot, regressed, disc_next, move_table, c_wd=c_wd, c_inj=c_inj
        )
        val_next = (
            native
            if native is not None
            else _lsmc_backward_step(
                spot, regressed, disc_next, precomp_moves, reg_rows, c_wd, c_inj
            )
        )

    n_val = valuation_paths.shape[0]
    val_rows = np.arange(n_val)
    val_rows_2d = val_rows[:, None]
    inventory = np.full(n_val, facility.initial_inventory_mwh, dtype=np.float64)
    value = np.zeros(n_val, dtype=np.float64)
    discount = 1.0
    terminal = _terminal_values(facility, grid, n_val, max_price)
    for t in range(n_steps):
        spot = valuation_paths[:, t]
        if t == n_steps - 1:
            continuation = df_step * terminal
        else:
            use_2f = (
                regression_next_fwd is not None
                and valuation_next_fwd is not None
                and t + 1 < n_steps
                and n_reg >= 12
            )
            val_nf = valuation_next_fwd[:, t] if use_2f else None
            nf0 = float(f0[t + 1]) if use_2f else None
            continuation = _basis(spot, f0[t], val_nf, nf0) @ coefficients[t]
        cand = np.column_stack(_candidate_moves(facility, grid, inventory))
        if lsmc_forward_step_rust(
            cand,
            spot,
            continuation,
            grid,
            inventory,
            value,
            eta_inj=eta_inj,
            eta_wd=eta_wd,
            c_wd=c_wd,
            c_inj=c_inj,
            discount=discount,
        ):
            discount *= df_step
            continue
        ok = ~np.isnan(cand)
        target = np.where(ok, cand, inventory[:, None])
        delta = target - inventory[:, None]
        inj_v = np.where(delta > 1e-9, delta / eta_inj, 0.0)
        wdr_v = np.where(delta < -1e-9, -delta * eta_wd, 0.0)
        cash = wdr_v * (spot[:, None] - c_wd) - inj_v * (spot[:, None] + c_inj)
        if levels == 1:
            cont_v = np.broadcast_to(continuation[:, 0:1], target.shape)
        else:
            hi = np.clip(np.searchsorted(grid, target, side="left"), 1, levels - 1)
            lo = hi - 1
            wt = np.clip((target - grid[lo]) / (grid[hi] - grid[lo]), 0.0, 1.0)
            cont_v = (1.0 - wt) * continuation[val_rows_2d, lo] + wt * continuation[val_rows_2d, hi]
        est = np.where(ok, cash + cont_v, -np.inf)
        best_m = np.argmax(est, axis=1)
        value += discount * cash[val_rows, best_m]
        inventory = target[val_rows, best_m]
        discount *= df_step
    # A policy that misses the required end inventory pays for the miss (zero when it lands).
    value += discount * _interp_rows(grid, terminal, inventory)
    return float(np.mean(value)), value


class _WarmRollingHighs:
    """Persistent HiGHS LP solver reused across all rolling-intrinsic paths and steps.

    Builds the ``3 * n_steps`` constraint matrix (including any piecewise-linear ratchet
    segments) ONCE, then updates only ``row 0`` initial inventory, inactive column upper
    bounds, and remaining objective costs per ``(path, step)`` so HiGHS warm-starts dual
    simplex directly from the prior basis instead of rebuilding thousands of LP instances.
    """

    def __init__(self, facility: StorageFacility, n_steps: int) -> None:
        import highspy

        from eurogas_quant.core.numeric_threads import new_highs
        from eurogas_quant.optimization.storage import STORAGE_TIME_LIMIT_SECONDS

        self.facility = facility
        self.n = n_steps
        self._highspy = highspy
        h = new_highs(highspy)
        h.setOptionValue("time_limit", float(STORAGE_TIME_LIMIT_SECONDS))
        h.changeObjectiveSense(highspy.ObjSense.kMaximize)

        inf = highspy.kHighsInf
        col_costs = [0.0] * (3 * n_steps)
        col_lower: list[float] = [0.0] * (2 * n_steps)
        col_upper: list[float] = [facility.maximum_injection_mwh] * n_steps + [
            facility.maximum_withdrawal_mwh
        ] * n_steps
        for idx in range(n_steps):
            if idx == n_steps - 1 and facility.terminal_inventory_mwh is not None:
                col_lower.append(facility.terminal_inventory_mwh)
                col_upper.append(facility.terminal_inventory_mwh)
            else:
                col_lower.append(facility.minimum_inventory_mwh)
                col_upper.append(facility.maximum_inventory_mwh)
        h.addCols(3 * n_steps, col_costs, col_lower, col_upper, 0, [], [], [])

        eta_inj = facility.injection_efficiency
        inv_eta_wd = 1.0 / facility.withdrawal_efficiency
        row_lower: list[float] = []
        row_upper: list[float] = []
        row_starts: list[int] = []
        row_indices: list[int] = []
        row_values: list[float] = []

        for t in range(n_steps):
            row_starts.append(len(row_indices))
            row_indices.extend((t, n_steps + t, 2 * n_steps + t))
            row_values.extend((-eta_inj, inv_eta_wd, 1.0))
            if t == 0:
                row_lower.append(facility.initial_inventory_mwh)
                row_upper.append(facility.initial_inventory_mwh)
            else:
                row_indices.append(2 * n_steps + t - 1)
                row_values.append(-1.0)
                row_lower.append(0.0)
                row_upper.append(0.0)

        if len(facility.ratchet_segments) >= 2:
            segs = facility.ratchet_segments
            for seg_idx in range(len(segs) - 1):
                a, b = segs[seg_idx], segs[seg_idx + 1]
                span = b.inventory_mwh - a.inventory_mwh
                slope_u = (b.max_injection_mwh - a.max_injection_mwh) / span
                intercept_u = a.max_injection_mwh - slope_u * a.inventory_mwh
                slope_w = (b.max_withdrawal_mwh - a.max_withdrawal_mwh) / span
                intercept_w = a.max_withdrawal_mwh - slope_w * a.inventory_mwh
                for t in range(1, n_steps):
                    prev_i = 2 * n_steps + t - 1
                    row_starts.append(len(row_indices))
                    row_indices.extend((t, prev_i))
                    row_values.extend((1.0, -slope_u))
                    row_lower.append(-inf)
                    row_upper.append(intercept_u)

                    row_starts.append(len(row_indices))
                    row_indices.extend((n_steps + t, prev_i))
                    row_values.extend((1.0, -slope_w))
                    row_lower.append(-inf)
                    row_upper.append(intercept_w)

        h.addRows(
            len(row_lower),
            row_lower,
            row_upper,
            len(row_indices),
            row_starts,
            row_indices,
            row_values,
        )
        # Period 0 is always locked (rolling steps start at m >= 1).
        h.changeColBounds(0, 0.0, 0.0)
        h.changeColBounds(n_steps, 0.0, 0.0)
        self._h = h
        self._all_uw_cols = np.arange(2 * n_steps, dtype=np.int32)
        self._zeros_uw = np.zeros(2 * n_steps, dtype=np.float64)
        self._full_upper = np.concatenate(
            [
                np.full(n_steps, facility.maximum_injection_mwh, dtype=np.float64),
                np.full(n_steps, facility.maximum_withdrawal_mwh, dtype=np.float64),
            ]
        )
        self._full_upper[0] = 0.0
        self._full_upper[n_steps] = 0.0
        self._locked_up_to = 1
        self._rem_cols: dict[int, np.ndarray] = {
            m: np.concatenate(
                [
                    np.arange(m, n_steps, dtype=np.int32),
                    np.arange(n_steps + m, 2 * n_steps, dtype=np.int32),
                ]
            )
            for m in range(1, n_steps)
        }
        self._cost_buf = np.empty(2 * n_steps, dtype=np.float64)

    def solve_remaining(
        self, m: int, inv: float, rem_prices: np.ndarray
    ) -> tuple[str, np.ndarray, float, float, float]:
        """Solve remaining horizon ``m..n-1`` from inventory ``inv`` with warm start."""

        n = self.n
        fac = self.facility
        clamped_inv = min(max(float(inv), fac.minimum_inventory_mwh), fac.maximum_inventory_mwh)
        self._h.changeRowBounds(0, clamped_inv, clamped_inv)

        if m < self._locked_up_to:
            # Start of a new path: restore active upper bounds for 1..n-1, lock 0..m-1.
            upper = self._full_upper.copy()
            upper[:m] = 0.0
            upper[n : n + m] = 0.0
            self._h.changeColsBounds(2 * n, self._all_uw_cols, self._zeros_uw, upper)
        elif m > self._locked_up_to:
            # Incremental step along the same path: only lock newly elapsed columns.
            for t in range(self._locked_up_to, m):
                self._h.changeColBounds(t, 0.0, 0.0)
                self._h.changeColBounds(n + t, 0.0, 0.0)
        self._locked_up_to = m

        rem_len = n - m
        cols = self._rem_cols[m]
        costs = self._cost_buf[: 2 * rem_len]
        costs[:rem_len] = -(rem_prices + fac.injection_cost_gbp_mwh)
        costs[rem_len:] = rem_prices - fac.withdrawal_cost_gbp_mwh
        self._h.changeColsCost(2 * rem_len, cols, costs)
        self._h.run()
        status = self._h.getModelStatus()
        if status != self._highspy.HighsModelStatus.kOptimal:
            label = (
                "time_limit_reached"
                if status == self._highspy.HighsModelStatus.kTimeLimit
                else "infeasible"
            )
            return label, np.empty(0, dtype=np.float64), 0.0, 0.0, clamped_inv

        sol = self._h.getSolution().col_value
        u_rem = np.maximum(0.0, np.asarray(sol[m:n], dtype=np.float64))
        w_rem = np.maximum(0.0, np.asarray(sol[n + m : 2 * n], dtype=np.float64))
        new_hedge = w_rem - u_rem
        return "optimal", new_hedge, float(u_rem[0]), float(w_rem[0]), float(sol[2 * n + m])


def _run_rolling_intrinsic(
    facility: StorageFacility,
    periods: Sequence[StoragePeriod],
    curves: np.ndarray,
    *,
    dt_years: float,
    discount_rate: float,
    rebalance_bid_ask_per_mwh: float = 0.0,
    checkpoint: Callable[[], None] | None = None,
    warm_solver: _WarmRollingHighs | None = None,
) -> tuple[float, np.ndarray]:
    """Rolling Intrinsic valuation: re-optimize remaining horizon with warm-started HiGHS LP.

    ``checkpoint`` is called before each path (see :func:`value_storage_extrinsic`).
    """

    from eurogas_quant.optimization.storage import cycling_price_threshold

    n_paths, n_steps, _ = curves.shape
    tick = checkpoint or _no_checkpoint
    period_ids = [p.period_id for p in periods]
    dfs = np.array([math.exp(-discount_rate * t * dt_years) for t in range(n_steps)])

    base_res = optimize_storage_dispatch(facility, list(periods), solver="highs")
    if base_res.status != "optimal":
        raise StorageSolveNotOptimal(base_res.status, stage="intrinsic")
    base_hedge = np.array(
        [step.withdrawal_mwh - step.injection_mwh for step in base_res.decisions],
        dtype=np.float64,
    )
    base_locked_pv = float(sum(dfs[t] * base_res.decisions[t].cashflow_gbp for t in range(n_steps)))
    if n_steps <= 1:
        vals = np.full(n_paths, base_locked_pv, dtype=np.float64)
        return base_locked_pv, vals

    use_warm = optimize_storage_dispatch is _DEFAULT_OPTIMIZE_STORAGE_DISPATCH
    if warm_solver is None and use_warm:
        warm_solver = _WarmRollingHighs(facility, n_steps)
    elif not use_warm:
        warm_solver = None
    threshold = cycling_price_threshold(facility)
    half_spread = 0.5 * max(0.0, float(rebalance_bid_ask_per_mwh))
    base_pv0 = float(
        sum(dfs[t] * base_hedge[t] * periods[t].market_price_gbp_mwh for t in range(n_steps))
    )
    step0 = base_res.decisions[0]
    step0_cost = dfs[0] * (
        step0.injection_mwh * facility.injection_cost_gbp_mwh
        + step0.withdrawal_mwh * facility.withdrawal_cost_gbp_mwh
    )

    path_values = np.empty(n_paths, dtype=np.float64)
    for p_idx in range(n_paths):
        tick()
        hedge = base_hedge.copy()
        pv = base_pv0 - step0_cost
        inv = step0.ending_inventory_mwh

        for m in range(1, n_steps):
            rem_prices = curves[p_idx, m, m:]
            needs_milp = threshold is not None and bool(np.any(rem_prices <= threshold + 1e-9))
            if warm_solver is not None and not needs_milp:
                status, new_hedge, u_m, w_m, end_inv = warm_solver.solve_remaining(
                    m, inv, rem_prices
                )
                if status != "optimal":
                    raise StorageSolveNotOptimal(
                        status, stage="rolling_intrinsic", path=p_idx, step=m
                    )
            else:
                rem_periods = [
                    StoragePeriod(
                        period_id=period_ids[m + j], market_price_gbp_mwh=float(rem_prices[j])
                    )
                    for j in range(n_steps - m)
                ]
                sub_fac = StorageFacility(
                    initial_inventory_mwh=inv,
                    minimum_inventory_mwh=facility.minimum_inventory_mwh,
                    maximum_inventory_mwh=facility.maximum_inventory_mwh,
                    maximum_injection_mwh=facility.maximum_injection_mwh,
                    maximum_withdrawal_mwh=facility.maximum_withdrawal_mwh,
                    injection_efficiency=facility.injection_efficiency,
                    withdrawal_efficiency=facility.withdrawal_efficiency,
                    injection_cost_gbp_mwh=facility.injection_cost_gbp_mwh,
                    withdrawal_cost_gbp_mwh=facility.withdrawal_cost_gbp_mwh,
                    terminal_inventory_mwh=facility.terminal_inventory_mwh,
                    ratchet_segments=facility.ratchet_segments,
                )
                sub_res = optimize_storage_dispatch(sub_fac, rem_periods, solver="highs")
                if sub_res.status != "optimal" or len(sub_res.decisions) != n_steps - m:
                    raise StorageSolveNotOptimal(
                        sub_res.status, stage="rolling_intrinsic", path=p_idx, step=m
                    )
                new_hedge = np.array(
                    [s.withdrawal_mwh - s.injection_mwh for s in sub_res.decisions],
                    dtype=np.float64,
                )
                step_m = sub_res.decisions[0]
                u_m = step_m.injection_mwh
                w_m = step_m.withdrawal_mwh
                end_inv = step_m.ending_inventory_mwh

            delta_h = new_hedge - hedge[m:]
            pv += float(np.sum(dfs[m:] * delta_h * rem_prices))
            if half_spread > 0.0:
                pv -= float(np.sum(dfs[m:] * np.abs(delta_h) * half_spread))
            hedge[m:] = new_hedge

            inv = end_inv
            pv -= dfs[m] * (
                u_m * facility.injection_cost_gbp_mwh + w_m * facility.withdrawal_cost_gbp_mwh
            )

        path_values[p_idx] = pv

    return float(np.mean(path_values)), path_values


def _no_checkpoint() -> None:
    """The checkpoint of a valuation nobody needs to stop (the live route)."""


def _percentiles(values: np.ndarray) -> tuple[float, float, float]:
    p10, p50, p90 = np.percentile(values, [10.0, 50.0, 90.0])
    return float(p10), float(p50), float(p90)


def _std_error(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0
    return float(np.std(values, ddof=1) / math.sqrt(values.size))


def _spot_paths(curves: np.ndarray) -> np.ndarray:
    return np.diagonal(curves, axis1=1, axis2=2).copy()


def _next_forward_paths(curves: np.ndarray) -> np.ndarray:
    """Extract ``curves[:, t, min(t+1, N-1)]`` for 2-factor LSMC continuation regression."""

    n_paths, n_steps, _ = curves.shape
    out = np.empty((n_paths, n_steps), dtype=np.float64)
    for t in range(n_steps):
        k = min(t + 1, n_steps - 1)
        out[:, t] = curves[:, t, k]
    return out


def value_storage_extrinsic(
    facility: StorageFacility,
    periods: Sequence[StoragePeriod],
    *,
    curve_params: TwoFactorCurveParams | None = None,
    lsmc_paths: int = 512,
    rolling_intrinsic_paths: int = 64,
    inventory_grid_points: int = 15,
    seed: int = 42,
    rebalance_bid_ask_per_mwh: float = 0.0,
    checkpoint: Callable[[], None] | None = None,
) -> StorageExtrinsicResult:
    """Value a storage contract three ways and state which one is the headline.

    * Intrinsic: the HiGHS dispatch on today's curve.
    * Rolling intrinsic (the headline): re-solve with HiGHS on each simulated curve and roll the
      forward hedge; the mean over paths is the value of that tradeable strategy.
    * LSMC (a cross-check): Boogert & de Jong on an inventory grid aligned to the full-rate moves
      where possible, regressed on one path set and valued on another. ``lsmc_converged`` says
      whether it reproduces intrinsic within :data:`LSMC_CONVERGENCE_TOLERANCE` when the
      volatility is zero; when it does not, its value is still reported but should not be used.

    The headline is never the larger of the legs: taking the maximum of noisy Monte Carlo
    estimates biases the value up and hides a leg that has gone wrong (review 2026-12-03,
    finding 2). Each leg carries its own percentiles and standard error.

    ``checkpoint``, when given, is called between units of work (before each rolling-intrinsic
    path and each LSMC period). It returns nothing and changes nothing in the valuation; it may
    raise to stop it. The background run (``application/functional_runs.py``) passes one that
    raises at the run's deadline or when the run is cancelled, so a long valuation stops there
    instead of running to the end. The live route passes none.
    """

    t0 = time.perf_counter()
    if not periods:
        raise ValueError("periods must be non-empty")
    if lsmc_paths < 16 or lsmc_paths > 20_000:
        raise ValueError("lsmc_paths must be between 16 and 20000")
    if rolling_intrinsic_paths < 2 or rolling_intrinsic_paths > 1000:
        raise ValueError("rolling_intrinsic_paths must be between 2 and 1000")
    if inventory_grid_points < 5 or inventory_grid_points > 101:
        raise ValueError("inventory_grid_points must be between 5 and 101")

    params = curve_params or TwoFactorCurveParams()
    initial_curve = [float(p.market_price_gbp_mwh) for p in periods]

    intrinsic_res = optimize_storage_dispatch(facility, list(periods), solver="highs")
    if intrinsic_res.status != "optimal":
        raise StorageSolveNotOptimal(intrinsic_res.status, stage="intrinsic")
    dfs = [math.exp(-params.discount_rate * i * params.dt_years) for i in range(len(periods))]
    intrinsic_pv = float(
        sum(dfs[i] * step.cashflow_gbp for i, step in enumerate(intrinsic_res.decisions))
    )

    delta_hedge = tuple(
        (step.period_id, step.withdrawal_mwh - step.injection_mwh)
        for step in intrinsic_res.decisions
    )

    ri_curves = simulate_two_factor_forward_curves(
        initial_curve, params, n_paths=rolling_intrinsic_paths, seed=seed
    )
    ri_val, ri_path_vals = _run_rolling_intrinsic(
        facility,
        periods,
        ri_curves,
        dt_years=params.dt_years,
        discount_rate=params.discount_rate,
        rebalance_bid_ask_per_mwh=rebalance_bid_ask_per_mwh,
        checkpoint=checkpoint,
    )

    reg_curves = simulate_two_factor_forward_curves(
        initial_curve, params, n_paths=lsmc_paths, seed=seed + _LSMC_REGRESSION_SEED_OFFSET
    )
    val_curves = simulate_two_factor_forward_curves(
        initial_curve, params, n_paths=lsmc_paths, seed=seed + _LSMC_VALUATION_SEED_OFFSET
    )
    regression_paths = _spot_paths(reg_curves)
    valuation_paths = _spot_paths(val_curves)
    reg_next_fwd = _next_forward_paths(reg_curves)
    val_next_fwd = _next_forward_paths(val_curves)
    lsmc_kwargs = {
        "dt_years": params.dt_years,
        "discount_rate": params.discount_rate,
        "checkpoint": checkpoint,
    }
    # Convergence check: with no volatility every path is today's curve, so LSMC must
    # reproduce intrinsic. A grid that cannot hold the dispatch shows up here. An unaligned
    # grid is refined (up to LSMC_ALIGNED_LEVEL_CAP levels) and the first grid that converges,
    # or else the closest, is used; LSMC is flagged as not converged in the second case.
    flat = np.broadcast_to(np.asarray(initial_curve, dtype=np.float64), (2, len(periods))).copy()
    scale = max(abs(intrinsic_pv), 1.0)
    grid, grid_aligned = lsmc_inventory_grid(facility, inventory_grid_points)
    candidates = [grid]
    if not grid_aligned:
        finer = grid
        while 2 * finer.size - 1 <= LSMC_ALIGNED_LEVEL_CAP:
            finer = _refine_grid(finer)
            candidates.append(finer)
        if candidates[-1].size < LSMC_ALIGNED_LEVEL_CAP:
            candidates.append(lsmc_inventory_grid(facility, LSMC_ALIGNED_LEVEL_CAP)[0])
    best_gap = math.inf
    for candidate in candidates:
        zero_vol, _ = _run_lsmc(facility, periods, flat, flat, grid=candidate, **lsmc_kwargs)
        gap = abs(zero_vol - intrinsic_pv)
        if gap < best_gap - 1e-9:
            grid, lsmc_zero_vol, best_gap = candidate, zero_vol, gap
        if gap <= LSMC_CONVERGENCE_TOLERANCE * scale:
            break
    lsmc_converged = best_gap <= LSMC_CONVERGENCE_TOLERANCE * scale
    lsmc_val, lsmc_path_vals = _run_lsmc(
        facility,
        periods,
        regression_paths,
        valuation_paths,
        grid=grid,
        regression_next_fwd=reg_next_fwd,
        valuation_next_fwd=val_next_fwd,
        **lsmc_kwargs,
    )

    total_val = ri_val
    extrinsic = max(0.0, total_val - intrinsic_pv)
    ext_share = (100.0 * extrinsic / total_val) if total_val > 1e-9 else 0.0
    ri_p10, ri_p50, ri_p90 = _percentiles(ri_path_vals)
    lsmc_p10, lsmc_p50, lsmc_p90 = _percentiles(lsmc_path_vals)

    solve_ms = (time.perf_counter() - t0) * 1000.0
    return StorageExtrinsicResult(
        intrinsic_value_gbp=intrinsic_pv,
        rolling_intrinsic_value_gbp=ri_val,
        lsmc_total_value_gbp=lsmc_val,
        extrinsic_rolling_intrinsic_gbp=max(0.0, ri_val - intrinsic_pv),
        extrinsic_lsmc_gbp=max(0.0, lsmc_val - intrinsic_pv),
        extrinsic_value_gbp=extrinsic,
        total_value_gbp=total_val,
        extrinsic_share_pct=ext_share,
        delta_hedge_mwh=delta_hedge,
        path_value_p10_gbp=ri_p10,
        path_value_p50_gbp=ri_p50,
        path_value_p90_gbp=ri_p90,
        lsmc_paths=lsmc_paths,
        rolling_intrinsic_paths=rolling_intrinsic_paths,
        inventory_grid_points=inventory_grid_points,
        solve_ms=solve_ms,
        rolling_intrinsic_p10_gbp=ri_p10,
        rolling_intrinsic_p50_gbp=ri_p50,
        rolling_intrinsic_p90_gbp=ri_p90,
        rolling_intrinsic_std_error_gbp=_std_error(ri_path_vals),
        lsmc_p10_gbp=lsmc_p10,
        lsmc_p50_gbp=lsmc_p50,
        lsmc_p90_gbp=lsmc_p90,
        lsmc_std_error_gbp=_std_error(lsmc_path_vals),
        lsmc_zero_vol_value_gbp=lsmc_zero_vol,
        lsmc_converged=lsmc_converged,
        lsmc_grid_aligned=grid_aligned,
        lsmc_inventory_levels=int(grid.size),
    )


def compute_storage_extrinsic_greeks(
    facility: StorageFacility,
    periods: Sequence[StoragePeriod],
    *,
    curve_params: TwoFactorCurveParams | None = None,
    rolling_intrinsic_paths: int = 32,
    bump_size: float = 0.5,
    seed: int = 42,
    rebalance_bid_ask_per_mwh: float = 0.0,
) -> list[dict[str, Any]]:
    """Compute stochastic Rolling-Intrinsic Delta & Gamma per period via common random numbers."""

    if bump_size <= 0.0:
        raise ValueError("bump_size must be positive")
    if not periods:
        return []
    params = curve_params or TwoFactorCurveParams()
    n_steps = len(periods)
    base_curve = [float(p.market_price_gbp_mwh) for p in periods]
    if any(p <= 0.0 for p in base_curve):
        raise ValueError("two-factor log-normal curve simulation requires strictly positive prices")

    # Forward evolutions are strictly linear in F_0(k): simulate unit multipliers once and
    # scale only the bumped delivery column in place across all 2N + 1 evaluations, sharing
    # one warm-started HiGHS LP instance.
    unit_factors = simulate_two_factor_forward_curves(
        [1.0] * n_steps, params, n_paths=rolling_intrinsic_paths, seed=seed
    )
    base_curves = unit_factors * np.asarray(base_curve, dtype=np.float64)[None, None, :]
    bumped_curves = base_curves.copy()
    use_warm = optimize_storage_dispatch is _DEFAULT_OPTIMIZE_STORAGE_DISPATCH and n_steps > 1
    shared_solver = _WarmRollingHighs(facility, n_steps) if use_warm else None

    def _ri_val(curve_prices: Sequence[float], curves_arr: np.ndarray) -> float:
        bumped_periods = [
            StoragePeriod(period_id=periods[i].period_id, market_price_gbp_mwh=curve_prices[i])
            for i in range(n_steps)
        ]
        val, _ = _run_rolling_intrinsic(
            facility,
            bumped_periods,
            curves_arr,
            dt_years=params.dt_years,
            discount_rate=params.discount_rate,
            rebalance_bid_ask_per_mwh=rebalance_bid_ask_per_mwh,
            warm_solver=shared_solver,
        )
        return val

    v0 = _ri_val(base_curve, base_curves)
    greeks: list[dict[str, Any]] = []
    for idx, period in enumerate(periods):
        up = list(base_curve)
        dn = list(base_curve)
        up[idx] = max(0.01, base_curve[idx] + bump_size)
        dn[idx] = max(0.01, base_curve[idx] - bump_size)
        h_up = up[idx] - base_curve[idx]
        h_dn = base_curve[idx] - dn[idx]

        bumped_curves[:, :, idx] = unit_factors[:, :, idx] * up[idx]
        v_up = _ri_val(up, bumped_curves)

        bumped_curves[:, :, idx] = unit_factors[:, :, idx] * dn[idx]
        v_dn = _ri_val(dn, bumped_curves)

        bumped_curves[:, :, idx] = base_curves[:, :, idx]
        delta = (v_up - v_dn) / max(1e-9, h_up + h_dn)
        gamma = (v_up - 2.0 * v0 + v_dn) / max(1e-9, h_up * h_dn)
        greeks.append(
            {
                "period_id": period.period_id,
                "extrinsic_delta_mwh": round(delta, 2),
                "extrinsic_gamma_mwh_per_unit": round(gamma, 4),
            }
        )
    return greeks


@dataclass(frozen=True)
class StorageExtrinsicFullGreeks:
    """Complete stochastic storage Greeks: Delta, Gamma, Vega (per +1% vol), and Theta."""

    base_rolling_intrinsic_value_gbp: float
    delta_gamma_by_period: tuple[dict[str, Any], ...]
    vega_per_1pct_vol_gbp: float
    theta_1_period_gbp: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "base_rolling_intrinsic_value_gbp": round(self.base_rolling_intrinsic_value_gbp, 2),
            "delta_gamma_by_period": list(self.delta_gamma_by_period),
            "vega_per_1pct_vol_gbp": round(self.vega_per_1pct_vol_gbp, 2),
            "theta_1_period_gbp": round(self.theta_1_period_gbp, 2),
        }


def compute_storage_extrinsic_full_greeks(
    facility: StorageFacility,
    periods: Sequence[StoragePeriod],
    *,
    curve_params: TwoFactorCurveParams | None = None,
    rolling_intrinsic_paths: int = 32,
    bump_size: float = 0.5,
    vol_bump: float = 0.01,
    seed: int = 42,
    rebalance_bid_ask_per_mwh: float = 0.0,
) -> StorageExtrinsicFullGreeks:
    """Compute Delta/Gamma per period plus parallel Vega (+1% vol) and 1-period Theta."""

    if vol_bump <= 0.0:
        raise ValueError("vol_bump must be positive")
    params = curve_params or TwoFactorCurveParams()
    base_curve = [float(p.market_price_gbp_mwh) for p in periods]
    n_steps = len(periods)
    delta_gamma = compute_storage_extrinsic_greeks(
        facility,
        periods,
        curve_params=params,
        rolling_intrinsic_paths=rolling_intrinsic_paths,
        bump_size=bump_size,
        seed=seed,
        rebalance_bid_ask_per_mwh=rebalance_bid_ask_per_mwh,
    )
    use_warm = optimize_storage_dispatch is _DEFAULT_OPTIMIZE_STORAGE_DISPATCH and n_steps > 1
    shared_solver = _WarmRollingHighs(facility, n_steps) if use_warm else None

    def _eval_params(p_cfg: TwoFactorCurveParams) -> float:
        curves = simulate_two_factor_forward_curves(
            base_curve, p_cfg, n_paths=rolling_intrinsic_paths, seed=seed
        )
        val, _ = _run_rolling_intrinsic(
            facility,
            periods,
            curves,
            dt_years=p_cfg.dt_years,
            discount_rate=p_cfg.discount_rate,
            rebalance_bid_ask_per_mwh=rebalance_bid_ask_per_mwh,
            warm_solver=shared_solver,
        )
        return val

    v0 = _eval_params(params)
    up_params = TwoFactorCurveParams(
        short_vol=params.short_vol + vol_bump,
        long_vol=params.long_vol + vol_bump,
        mean_reversion=params.mean_reversion,
        correlation=params.correlation,
        dt_years=params.dt_years,
        discount_rate=params.discount_rate,
    )
    dn_params = TwoFactorCurveParams(
        short_vol=max(0.0, params.short_vol - vol_bump),
        long_vol=max(0.0, params.long_vol - vol_bump),
        mean_reversion=params.mean_reversion,
        correlation=params.correlation,
        dt_years=params.dt_years,
        discount_rate=params.discount_rate,
    )
    v_vol_up = _eval_params(up_params)
    v_vol_dn = _eval_params(dn_params)
    vol_span = (up_params.short_vol - dn_params.short_vol) or (2.0 * vol_bump)
    vega_per_1pct = ((v_vol_up - v_vol_dn) / vol_span) * 0.01

    # 1-period Theta: value after rolling forward 1 period at unchanged initial inventory.
    if n_steps >= 2:
        rem_periods = list(periods[1:])
        rem_curves = simulate_two_factor_forward_curves(
            base_curve[1:], params, n_paths=rolling_intrinsic_paths, seed=seed
        )
        v_next, _ = _run_rolling_intrinsic(
            facility,
            rem_periods,
            rem_curves,
            dt_years=params.dt_years,
            discount_rate=params.discount_rate,
            rebalance_bid_ask_per_mwh=rebalance_bid_ask_per_mwh,
        )
        theta_1p = v_next - v0
    else:
        theta_1p = -v0

    return StorageExtrinsicFullGreeks(
        base_rolling_intrinsic_value_gbp=v0,
        delta_gamma_by_period=tuple(delta_gamma),
        vega_per_1pct_vol_gbp=vega_per_1pct,
        theta_1_period_gbp=theta_1p,
    )


@dataclass(frozen=True)
class ExerciseBoundaryPoint:
    """Spot price thresholds for injecting or withdrawing in one period."""

    period_id: str
    forward_price_gbp_mwh: float
    marginal_continuation_value_gbp_mwh: float
    inject_below_price_gbp_mwh: float
    withdraw_above_price_gbp_mwh: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "period_id": self.period_id,
            "forward_price_gbp_mwh": round(self.forward_price_gbp_mwh, 4),
            "marginal_continuation_value_gbp_mwh": round(
                self.marginal_continuation_value_gbp_mwh, 4
            ),
            "inject_below_price_gbp_mwh": round(self.inject_below_price_gbp_mwh, 4),
            "withdraw_above_price_gbp_mwh": round(self.withdraw_above_price_gbp_mwh, 4),
        }


def compute_storage_exercise_boundaries(
    facility: StorageFacility,
    periods: Sequence[StoragePeriod],
    *,
    inventory_mwh: float | None = None,
) -> tuple[ExerciseBoundaryPoint, ...]:
    """Compute per-period spot exercise thresholds from HiGHS LP continuation shadow prices.

    In period ``t``, injecting is profitable when ``P_t + c_inj < eta_inj * lambda_t``, and
    withdrawing is profitable when ``P_t - c_wd > lambda_t / eta_wd``, where ``lambda_t`` is
    the marginal continuation value of storage inventory after period ``t``.
    """

    if not periods:
        return ()
    inv0 = facility.initial_inventory_mwh if inventory_mwh is None else float(inventory_mwh)
    fac = StorageFacility(
        initial_inventory_mwh=inv0,
        minimum_inventory_mwh=facility.minimum_inventory_mwh,
        maximum_inventory_mwh=facility.maximum_inventory_mwh,
        maximum_injection_mwh=facility.maximum_injection_mwh,
        maximum_withdrawal_mwh=facility.maximum_withdrawal_mwh,
        injection_efficiency=facility.injection_efficiency,
        withdrawal_efficiency=facility.withdrawal_efficiency,
        injection_cost_gbp_mwh=facility.injection_cost_gbp_mwh,
        withdrawal_cost_gbp_mwh=facility.withdrawal_cost_gbp_mwh,
        terminal_inventory_mwh=facility.terminal_inventory_mwh,
        ratchet_segments=facility.ratchet_segments,
    )
    res = optimize_storage_dispatch(fac, list(periods), solver="highs")
    if res.status != "optimal" or len(res.shadow_prices_gbp_mwh) != len(periods):
        raise StorageSolveNotOptimal(res.status, stage="exercise_boundaries")

    out: list[ExerciseBoundaryPoint] = []
    for idx, period in enumerate(periods):
        # Marginal continuation value of 1 MWh held into period t+1 (or period t dual at horizon).
        lam = (
            float(res.shadow_prices_gbp_mwh[idx + 1])
            if idx + 1 < len(periods)
            else float(res.shadow_prices_gbp_mwh[idx])
        )
        inject_below = facility.injection_efficiency * lam - facility.injection_cost_gbp_mwh
        withdraw_above = (lam / facility.withdrawal_efficiency) + facility.withdrawal_cost_gbp_mwh
        out.append(
            ExerciseBoundaryPoint(
                period_id=period.period_id,
                forward_price_gbp_mwh=float(period.market_price_gbp_mwh),
                marginal_continuation_value_gbp_mwh=lam,
                inject_below_price_gbp_mwh=inject_below,
                withdraw_above_price_gbp_mwh=withdraw_above,
            )
        )
    return tuple(out)


def optimize_storage_with_cycle_limit(
    facility: StorageFacility,
    periods: Sequence[StoragePeriod],
    *,
    max_cycles: float,
) -> dict[str, Any]:
    """Solve continuous HiGHS storage LP with a contractual annual working-gas cycle cap.

    Enforces ``sum_t (eta_inj * u_t) <= max_cycles * (max_inv - min_inv)`` in addition to
    mass balance, inventory bounds, and optional ratchet curves.
    """

    import highspy

    if not periods:
        raise ValueError("periods must be non-empty")
    if not math.isfinite(max_cycles) or max_cycles < 0.0:
        raise ValueError("max_cycles must be finite and non-negative")

    n = len(periods)
    working_gas = max(0.0, facility.maximum_inventory_mwh - facility.minimum_inventory_mwh)
    max_injected_stock = max_cycles * working_gas

    warm = _WarmRollingHighs(facility, n)
    h = warm._h
    # Unlock period 0 (which _WarmRollingHighs locks for rolling m>=1).
    h.changeColBounds(0, 0.0, facility.maximum_injection_mwh)
    h.changeColBounds(n, 0.0, facility.maximum_withdrawal_mwh)

    prices = np.asarray([float(p.market_price_gbp_mwh) for p in periods], dtype=np.float64)
    all_uw = np.arange(2 * n, dtype=np.int32)
    costs = np.concatenate(
        [-(prices + facility.injection_cost_gbp_mwh), prices - facility.withdrawal_cost_gbp_mwh]
    )
    h.changeColsCost(2 * n, all_uw, costs)

    # Add cycle-count cap row: sum_{t=0}^{n-1} eta_inj * u_t <= max_injected_stock
    h.addRow(
        -highspy.kHighsInf,
        max_injected_stock,
        n,
        list(range(n)),
        [facility.injection_efficiency] * n,
    )
    h.run()
    status = h.getModelStatus()
    if status != highspy.HighsModelStatus.kOptimal:
        return {
            "status": "infeasible",
            "objective_value_gbp": None,
            "cycles_used": 0.0,
            "max_cycles": max_cycles,
            "decisions": [],
        }
    sol = list(h.getSolution().col_value)
    injected_stock = sum(max(0.0, sol[t]) * facility.injection_efficiency for t in range(n))
    cycles_used = injected_stock / working_gas if working_gas > 1e-9 else 0.0
    decisions = [
        {
            "period_id": periods[t].period_id,
            "injection_mwh": round(max(0.0, sol[t]), 3),
            "withdrawal_mwh": round(max(0.0, sol[n + t]), 3),
            "ending_inventory_mwh": round(float(sol[2 * n + t]), 3),
        }
        for t in range(n)
    ]
    return {
        "status": "optimal",
        "objective_value_gbp": round(float(h.getObjectiveValue()), 2),
        "cycles_used": round(cycles_used, 4),
        "max_cycles": max_cycles,
        "decisions": decisions,
    }


@dataclass(frozen=True)
class StorageBacktestResult:
    """Realized historical Rolling-Intrinsic backtest vs. Day-0 Intrinsic lock-in."""

    periods: int
    day0_intrinsic_value_gbp: float
    realized_rolling_intrinsic_gbp: float
    realized_extrinsic_gain_gbp: float
    total_rehedge_turnover_mwh: float
    transaction_costs_paid_gbp: float
    ending_inventory_mwh: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "periods": self.periods,
            "day0_intrinsic_value_gbp": round(self.day0_intrinsic_value_gbp, 2),
            "realized_rolling_intrinsic_gbp": round(self.realized_rolling_intrinsic_gbp, 2),
            "realized_extrinsic_gain_gbp": round(self.realized_extrinsic_gain_gbp, 2),
            "total_rehedge_turnover_mwh": round(self.total_rehedge_turnover_mwh, 2),
            "transaction_costs_paid_gbp": round(self.transaction_costs_paid_gbp, 2),
            "ending_inventory_mwh": round(self.ending_inventory_mwh, 2),
        }


def backtest_storage_strategy(
    facility: StorageFacility,
    period_ids: Sequence[str],
    realized_forward_curves: np.ndarray,
    *,
    dt_years: float = 1.0 / 12.0,
    discount_rate: float = 0.0,
    rebalance_bid_ask_per_mwh: float = 0.0,
) -> StorageBacktestResult:
    """Replay historical forward curve evolution ``(N, N)`` under Rolling-Intrinsic hedging.

    ``realized_forward_curves[m, k]`` is the observed market forward price on decision date
    ``m`` for delivery period ``k >= m`` (with ``realized_forward_curves[0, :]`` the Day-0 curve).
    """

    arr = np.asarray(realized_forward_curves, dtype=np.float64)
    n = len(period_ids)
    if arr.ndim != 2 or arr.shape != (n, n):
        raise ValueError(f"realized_forward_curves must have shape ({n}, {n}), got {arr.shape}")
    if n == 0:
        raise ValueError("period_ids must be non-empty")

    day0_periods = [
        StoragePeriod(period_id=period_ids[t], market_price_gbp_mwh=float(arr[0, t]))
        for t in range(n)
    ]
    base_res = optimize_storage_dispatch(facility, day0_periods, solver="highs")
    if base_res.status != "optimal":
        raise StorageSolveNotOptimal(base_res.status, stage="backtest_intrinsic")
    dfs = np.array([math.exp(-discount_rate * t * dt_years) for t in range(n)])
    day0_pv = float(sum(dfs[t] * base_res.decisions[t].cashflow_gbp for t in range(n)))

    # Replay the single realized path through _run_rolling_intrinsic and track turnover.
    ri_val, _ = _run_rolling_intrinsic(
        facility,
        day0_periods,
        arr[None, :, :],
        dt_years=dt_years,
        discount_rate=discount_rate,
        rebalance_bid_ask_per_mwh=rebalance_bid_ask_per_mwh,
    )
    # Track turnover & ending inventory along the realized trajectory.
    hedge = np.array(
        [s.withdrawal_mwh - s.injection_mwh for s in base_res.decisions], dtype=np.float64
    )
    inv = base_res.decisions[0].ending_inventory_mwh
    turnover = 0.0
    half_spread = 0.5 * max(0.0, float(rebalance_bid_ask_per_mwh))
    tx_costs = 0.0
    warm = _WarmRollingHighs(facility, n) if n > 1 else None
    for m in range(1, n):
        assert warm is not None
        status, new_hedge, _u, _w, inv = warm.solve_remaining(m, inv, arr[m, m:])
        if status != "optimal":
            raise StorageSolveNotOptimal(status, stage="backtest_rolling", step=m)
        delta_h = np.abs(new_hedge - hedge[m:])
        turnover += float(np.sum(delta_h))
        tx_costs += float(np.sum(dfs[m:] * delta_h * half_spread))
        hedge[m:] = new_hedge

    return StorageBacktestResult(
        periods=n,
        day0_intrinsic_value_gbp=day0_pv,
        realized_rolling_intrinsic_gbp=ri_val,
        realized_extrinsic_gain_gbp=ri_val - day0_pv,
        total_rehedge_turnover_mwh=turnover,
        transaction_costs_paid_gbp=tx_costs,
        ending_inventory_mwh=inv,
    )
