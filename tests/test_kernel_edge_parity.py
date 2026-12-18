"""The Rust kernel and the NumPy path agree on edge inputs (AGENTS.md Rule 5).

``test_rust_compute_kernel_parity.py`` compares the two on the shapes the engines produce. This
file compares them where code usually differs: empty and single-observation inputs, all-zero and
constant series, NaN and infinity, a lambda or a boil-off rate at its bounds, and magnitudes near
the ends of the float range. Architecture review finding: the two paths had never been compared
there.

Each case runs the kernel entry point once with the library (``rust``) and once against the
engine's own NumPy code (``numpy``: the engine function itself, or, for the entry points whose
fallback is inside the kernel module, ``force_numpy=True`` or a reference copied below). "Agree"
means the same exception type and message, or the same result to the tolerance of the existing
parity test (``rtol=1e-11, atol=1e-9``; NaN equals NaN, infinities equal themselves).

Two cases differ today; they are recorded as strict ``xfail`` with their inputs, not fixed here,
because a changed number is the owner's decision (AGENTS.md Rule 4):

* ``boil_off_delivered_fast`` with a NaN daily or extra voyage rate: Rust returns
  ``(nan, nan)``, NumPy ``(loaded, 0.0)`` (Python's ``min``/``max`` drop the NaN).
* ``tail_risk_fast`` on a 2-D array: Rust reads it as a flat vector, NumPy raises ``TypeError``.

Without a built library every test skips; the ``kernel`` CI job builds it and sets
``EUROGAS_EXPECT_RUST_KERNEL=1``, under which a missing library fails instead of skipping.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from eurogas_quant.compute_kernel import (
    LsmcMoveTable,
    boil_off_delivered_fast,
    ewma_scale_matrix_fast,
    lsmc_backward_step_rust,
    lsmc_forward_step_rust,
    tail_risk_fast,
    two_factor_forward_curves_fast,
)
from eurogas_quant.lng.milp_optimizer import delivered_energy_after_boil_off
from eurogas_quant.risk.curve_var import ewma_scale_matrix, tail_risk_metrics
from tests.support.rust_kernel import EXPECT_RUST_KERNEL_ENV, active_kernel_backend

RTOL = 1e-11
ATOL = 1e-9


@pytest.fixture(autouse=True)
def rust_backend() -> str:
    backend = active_kernel_backend()
    if backend != "rust_cdylib":
        pytest.skip(
            "Rust compute kernel not built (cargo build --release in crates/eurogas-compute); "
            f"set {EXPECT_RUST_KERNEL_ENV}=1 to make this a failure"
        )
    return backend


def _outcome(fn: Callable[[], Any]) -> tuple[str, Any]:
    """The result as arrays, or the exception's type and message."""

    with np.errstate(all="ignore"):
        try:
            value = fn()
        except Exception as error:  # the comparison is of the failure itself
            return "raised", (type(error).__name__, str(error))
    if isinstance(value, tuple):
        return "value", tuple(np.asarray(part, dtype=np.float64) for part in value)
    return "value", (np.asarray(value, dtype=np.float64),)


def _assert_agree(rust: Callable[[], Any], numpy: Callable[[], Any]) -> None:
    kind_r, got = _outcome(rust)
    kind_n, want = _outcome(numpy)
    assert kind_r == kind_n, f"rust {kind_r} {got!r}, numpy {kind_n} {want!r}"
    if kind_r == "raised":
        assert got == want
        return
    assert len(got) == len(want)
    for a, b in zip(got, want, strict=True):
        assert a.shape == b.shape
        np.testing.assert_allclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True)
        # allclose treats +inf and -inf as unequal to anything but themselves; NaN positions
        # must match too, which equal_nan checks only where both are NaN.
        assert np.array_equal(np.isnan(a), np.isnan(b))


# --- EWMA scale matrix ---------------------------------------------------------------------

_RNG = np.random.default_rng(20261218)
_NOISE = _RNG.standard_normal((60, 4))


def _with(value: float, row: int = 7, col: int = 1) -> np.ndarray:
    moves = _NOISE.copy()
    moves[row, col] = value
    return moves


_EWMA_MOVES: dict[str, np.ndarray] = {
    "empty": np.zeros((0, 0)),
    "no_rows": np.zeros((0, 3)),
    "no_columns": np.zeros((5, 0)),
    "single_observation": np.array([[0.4, -1.2, 0.0]]),
    "two_observations": np.array([[0.4, -1.2], [0.1, 0.3]]),
    "all_zero": np.zeros((40, 3)),
    "constant": np.full((40, 3), 2.5),
    "constant_negative": np.full((40, 3), -0.75),
    "nan_inside": _with(np.nan),
    "nan_first_row": _with(np.nan, row=0, col=0),
    "positive_infinity": _with(np.inf),
    "negative_infinity": _with(-np.inf),
    "very_large": _NOISE * 1e150,
    "overflowing_squares": _NOISE * 1e200,
    "very_small": _NOISE * 1e-150,
    "underflowing_squares": _NOISE * 1e-170,
    "mixed_magnitudes": _NOISE * np.array([1e150, 1.0, 1e-150, 0.0]),
}

#: The bounds of ``0 < lambda < 1`` and the refused values just outside and on them.
_LAMBDAS = [
    0.5,
    0.94,
    float(np.nextafter(0.0, 1.0)),
    1e-12,
    float(np.nextafter(1.0, 0.0)),
    0.0,
    1.0,
    -0.0,
    -0.1,
    1.1,
    math.nan,
    math.inf,
]


@pytest.mark.parametrize("lam", _LAMBDAS, ids=repr)
@pytest.mark.parametrize("name", sorted(_EWMA_MOVES))
def test_ewma_scale_matrix_edge_inputs(name: str, lam: float) -> None:
    moves = _EWMA_MOVES[name]
    _assert_agree(
        lambda: ewma_scale_matrix_fast(moves, lam),
        lambda: ewma_scale_matrix(np.ascontiguousarray(moves, dtype=np.float64), lam),
    )


@pytest.mark.parametrize("shape", [(), (5,), (2, 3, 4)], ids=str)
def test_ewma_scale_matrix_refuses_non_matrices_alike(shape: tuple[int, ...]) -> None:
    moves = np.ones(shape)
    kind, error = _outcome(lambda: ewma_scale_matrix_fast(moves, 0.94))
    assert kind == "raised"
    assert error == ("ValueError", "moves must be a 2D array")


# --- Tail risk -----------------------------------------------------------------------------

_PNL: dict[str, np.ndarray] = {
    "empty": np.array([]),
    "single_loss": np.array([-5.0]),
    "single_gain": np.array([5.0]),
    "single_zero": np.array([0.0]),
    "all_zero": np.zeros(40),
    "constant_loss": np.full(40, -7.0),
    "constant_gain": np.full(40, 7.0),
    "nan_inside": np.r_[_RNG.standard_normal(39), np.nan],
    "nan_first": np.r_[np.nan, _RNG.standard_normal(39)],
    "all_nan": np.full(8, np.nan),
    "negative_infinity": np.r_[_RNG.standard_normal(39), -np.inf],
    "positive_infinity": np.r_[_RNG.standard_normal(39), np.inf],
    "both_infinities": np.r_[-np.inf, _RNG.standard_normal(38), np.inf],
    "very_large": _RNG.standard_normal(300) * 1e300,
    "very_small": _RNG.standard_normal(300) * 1e-300,
    "subnormal": np.full(40, -5e-324),
    "largest_float": np.full(40, -np.finfo(np.float64).max),
    "mixed_magnitudes": _RNG.standard_normal(300) * np.where(np.arange(300) % 2, 1e300, 1e-300),
}


@pytest.mark.parametrize("name", sorted(_PNL))
def test_tail_risk_edge_inputs(name: str) -> None:
    pnl = _PNL[name]
    _assert_agree(
        lambda: tail_risk_fast(pnl),
        lambda: tail_risk_metrics(np.ascontiguousarray(pnl, dtype=np.float64))[:4],
    )
    _assert_agree(lambda: tail_risk_fast(pnl), lambda: tail_risk_fast(pnl, force_numpy=True))


@pytest.mark.parametrize("n", [1, 2, 19, 20, 21, 39, 40, 41])
def test_tail_risk_sizes_around_the_tail_count_steps(n: int) -> None:
    pnl = -np.arange(1.0, n + 1.0)
    _assert_agree(lambda: tail_risk_fast(pnl), lambda: tail_risk_metrics(pnl)[:4])


def test_the_confidence_levels_are_fixed_in_both_paths() -> None:
    """The kernel takes no confidence argument: it fixes 95 %, 99 % and 97.5 %, the defaults of
    ``tail_risk_metrics``. The bounds of confidence are therefore compared through those
    levels, and ``tail_risk_metrics`` with a level at 0 or 1 is not a kernel input."""

    with pytest.raises(TypeError):
        tail_risk_fast(np.arange(10.0), confidence_var=0.95)  # type: ignore[call-arg]
    pnl = -np.arange(1.0, 201.0)
    defaults = tail_risk_metrics(pnl)[:4]
    assert tail_risk_fast(pnl) == pytest.approx(defaults, rel=RTOL, abs=ATOL)


@pytest.mark.xfail(
    strict=True,
    reason="Rust reads a 2-D P&L array as a flat vector; the NumPy path raises TypeError "
    "(inputs: np.zeros((3, 3))). Owner decision, not fixed here.",
)
def test_tail_risk_two_dimensional_input() -> None:
    pnl = np.zeros((3, 3))
    _assert_agree(lambda: tail_risk_fast(pnl), lambda: tail_risk_metrics(pnl)[:4])


# --- Boil-off ------------------------------------------------------------------------------

_BIG_DAYS = 10**9
_BOIL_OFF: dict[str, tuple[float, float, int, int, float]] = {
    "empty_voyage": (1_000_000.0, 0.0012, 0, 0, 0.0),
    "zero_energy": (0.0, 0.0012, 5, 5, 0.0),
    "negative_energy": (-1_000_000.0, 0.1, 3, 3, 0.0),
    "zero_rate": (1_000_000.0, 0.0, 5, 5, 0.0),
    "rate_at_the_clamp": (1_000_000.0, 0.99, 1, 0, 0.0),
    "rate_above_the_clamp": (1_000_000.0, 1.0, 5, 5, 0.0),
    "rate_far_above_the_clamp": (1_000_000.0, 7.0, 5, 5, 0.0),
    "negative_rate": (1_000_000.0, -0.5, 5, 5, 0.0),
    "negative_days": (1_000_000.0, 0.0012, -3, -9, 0.0),
    "extra_pushes_over_the_clamp": (1_000_000.0, 0.9, 4, 2, 0.5),
    "very_large_energy": (1e300, 0.5, 3, 3, 0.0),
    "very_small_energy": (1e-300, 0.5, 3, 3, 0.0),
    "years_at_sea": (1_000_000.0, 0.001, 36_500, 36_500, 0.0),
    "huge_day_count": (1_000_000.0, 0.5, _BIG_DAYS, 0, 0.0),
    "infinite_rate": (1_000_000.0, math.inf, 3, 3, 0.0),
    "nan_energy": (math.nan, 0.1, 3, 3, 0.0),
    "infinite_energy": (math.inf, 0.1, 3, 3, 0.0),
    "negative_infinite_energy": (-math.inf, 0.1, 3, 3, 0.0),
    "infinite_extra_rate": (1_000_000.0, 0.1, 3, 3, math.inf),
}


@pytest.mark.parametrize("name", sorted(_BOIL_OFF))
def test_boil_off_edge_inputs(name: str) -> None:
    loaded, rate, voyage, wait, extra = _BOIL_OFF[name]
    _assert_agree(
        lambda: boil_off_delivered_fast(loaded, rate, voyage, wait, extra_voy_bor=extra),
        lambda: delivered_energy_after_boil_off(
            loaded, rate, voyage, wait, extra_voyage_boil_off_rate=extra
        ),
    )


@pytest.mark.xfail(
    strict=True,
    reason="a NaN boil-off rate: Rust returns (nan, nan), NumPy returns (loaded, 0.0) because "
    "Python's min/max drop the NaN (inputs: 1e6 MWh, 3 + 3 days, daily rate NaN, or extra "
    "voyage rate NaN with daily rate 0.1). Owner decision, not fixed here.",
)
@pytest.mark.parametrize(("rate", "extra"), [(math.nan, 0.0), (0.1, math.nan)])
def test_boil_off_nan_rate(rate: float, extra: float) -> None:
    _assert_agree(
        lambda: boil_off_delivered_fast(1_000_000.0, rate, 3, 3, extra_voy_bor=extra),
        lambda: delivered_energy_after_boil_off(
            1_000_000.0, rate, 3, 3, extra_voyage_boil_off_rate=extra
        ),
    )


# --- Two-factor forward curves -------------------------------------------------------------


def _two_factor(
    n_paths: int,
    n_steps: int,
    *,
    short_vol: float = 0.55,
    long_vol: float = 0.25,
    mean_reversion: float = 3.0,
    rho: float = 0.35,
    dt: float = 1.0 / 12.0,
    f0: np.ndarray | None = None,
    shocks: tuple[np.ndarray, np.ndarray] | None = None,
    force_numpy: bool,
) -> np.ndarray:
    rng = np.random.default_rng(n_paths * 31 + n_steps)
    w1, w2 = shocks or (
        rng.standard_normal((n_paths, n_steps)),
        rng.standard_normal((n_paths, n_steps)),
    )
    start = np.linspace(32.0, 46.5, n_steps) if f0 is None else f0
    return two_factor_forward_curves_fast(
        start,
        w1,
        w2,
        short_vol=short_vol,
        long_vol=long_vol,
        mean_reversion=mean_reversion,
        rho=rho,
        dt=dt,
        force_numpy=force_numpy,
    )


def _nan_shocks() -> tuple[np.ndarray, np.ndarray]:
    w1 = np.random.default_rng(1).standard_normal((6, 5))
    w2 = np.random.default_rng(2).standard_normal((6, 5))
    w1[2, 3] = np.nan
    return w1, w2


def _inf_shocks() -> tuple[np.ndarray, np.ndarray]:
    w1 = np.random.default_rng(1).standard_normal((6, 5))
    w2 = np.random.default_rng(2).standard_normal((6, 5))
    w2[4, 1] = np.inf
    return w1, w2


_TWO_FACTOR: dict[str, dict[str, Any]] = {
    "no_paths": {"n_paths": 0, "n_steps": 4},
    "no_steps": {"n_paths": 3, "n_steps": 0},
    "empty": {"n_paths": 0, "n_steps": 0},
    "single_path_single_step": {"n_paths": 1, "n_steps": 1},
    "single_path": {"n_paths": 1, "n_steps": 12},
    "single_step": {"n_paths": 50, "n_steps": 1},
    "zero_volatility": {"n_paths": 20, "n_steps": 8, "short_vol": 0.0, "long_vol": 0.0},
    "zero_shocks": {
        "n_paths": 20,
        "n_steps": 8,
        "shocks": (np.zeros((20, 8)), np.zeros((20, 8))),
    },
    "constant_curve": {"n_paths": 20, "n_steps": 8, "f0": np.full(8, 30.0)},
    "zero_curve": {"n_paths": 20, "n_steps": 8, "f0": np.zeros(8)},
    "negative_curve": {"n_paths": 20, "n_steps": 8, "f0": np.linspace(-5.0, -1.0, 8)},
    "correlation_plus_one": {"n_paths": 30, "n_steps": 8, "rho": 1.0},
    "correlation_minus_one": {"n_paths": 30, "n_steps": 8, "rho": -1.0},
    "no_mean_reversion": {"n_paths": 30, "n_steps": 8, "mean_reversion": 0.0},
    "huge_mean_reversion": {"n_paths": 30, "n_steps": 8, "mean_reversion": 1e6},
    "negative_mean_reversion": {"n_paths": 30, "n_steps": 8, "mean_reversion": -2.0},
    "zero_dt": {"n_paths": 30, "n_steps": 8, "dt": 0.0},
    "tiny_dt": {"n_paths": 30, "n_steps": 8, "dt": 1e-300},
    "huge_dt": {"n_paths": 30, "n_steps": 8, "dt": 1e6},
    "huge_volatility": {"n_paths": 30, "n_steps": 8, "short_vol": 1e3, "long_vol": 1e3},
    "tiny_volatility": {"n_paths": 30, "n_steps": 8, "short_vol": 1e-200, "long_vol": 1e-200},
    "very_large_curve": {"n_paths": 20, "n_steps": 8, "f0": np.full(8, 1e300)},
    "very_small_curve": {"n_paths": 20, "n_steps": 8, "f0": np.full(8, 1e-300)},
    "nan_in_the_curve": {"n_paths": 6, "n_steps": 5, "f0": np.array([1.0, np.nan, 3.0, 4.0, 5.0])},
    "infinite_curve": {"n_paths": 6, "n_steps": 5, "f0": np.array([1.0, np.inf, 3.0, 4.0, 5.0])},
    "nan_shock": {"n_paths": 6, "n_steps": 5, "shocks": _nan_shocks()},
    "infinite_shock": {"n_paths": 6, "n_steps": 5, "shocks": _inf_shocks()},
    "nan_volatility": {"n_paths": 6, "n_steps": 5, "short_vol": math.nan},
    "nan_correlation": {"n_paths": 6, "n_steps": 5, "rho": math.nan},
}


@pytest.mark.parametrize("name", sorted(_TWO_FACTOR))
def test_two_factor_forward_curves_edge_inputs(name: str) -> None:
    case = _TWO_FACTOR[name]
    _assert_agree(
        lambda: _two_factor(**case, force_numpy=False),
        lambda: _two_factor(**case, force_numpy=True),
    )


@pytest.mark.parametrize(
    ("f0", "w1", "w2"),
    [
        (np.zeros(3), np.zeros((2, 4)), np.zeros((2, 4))),
        (np.zeros(4), np.zeros((2, 4)), np.zeros((2, 3))),
        (np.zeros((4, 1)), np.zeros((2, 4)), np.zeros((2, 4))),
        (np.zeros(4), np.zeros(4), np.zeros(4)),
    ],
    ids=["curve_length", "shock_shapes", "curve_2d", "shocks_1d"],
)
def test_two_factor_forward_curves_refuse_mismatched_shapes_alike(f0, w1, w2) -> None:
    kwargs = {"short_vol": 0.5, "long_vol": 0.2, "mean_reversion": 3.0, "rho": 0.3, "dt": 0.1}

    def rust() -> np.ndarray:
        return two_factor_forward_curves_fast(f0, w1, w2, **kwargs)

    def numpy() -> np.ndarray:
        return two_factor_forward_curves_fast(f0, w1, w2, force_numpy=True, **kwargs)

    assert _outcome(rust)[0] == "raised"
    _assert_agree(rust, numpy)


# --- Storage LSMC steps --------------------------------------------------------------------
# The storage engine has not moved here, so the NumPy reference of each step is copied below
# from its Eurogas Nexus home (``optimization/storage_lsmc.py::_lsmc_backward_step`` and the
# NumPy branch of ``optimization/storage_extrinsic.py::_run_lsmc``) on synthetic move tables.


def _move_tables(levels: int, per_level: int, seed: int) -> list[tuple[np.ndarray, ...]]:
    rng = np.random.default_rng(seed)
    tables = []
    for _ in range(levels):
        lo = rng.integers(0, max(levels - 1, 1), per_level)
        hi = np.minimum(lo + 1, levels - 1)
        tables.append(
            (
                rng.uniform(0.0, 100.0, per_level),
                rng.uniform(0.0, 100.0, per_level),
                lo.astype(np.uintp),
                hi.astype(np.uintp),
                rng.uniform(0.0, 1.0, per_level),
            )
        )
    return tables


def _backward_reference(spot, regressed, disc_next, moves, c_wd, c_inj) -> np.ndarray:
    n_reg, levels = regressed.shape
    reg_rows = np.arange(n_reg)
    val_curr = np.empty((n_reg, levels), dtype=np.float64)
    spot_col = spot[:, None]
    spot_sell = spot_col - c_wd
    spot_buy = spot_col + c_inj
    for g_idx, (inj, wdr, lo, hi, wt) in enumerate(moves):
        cash = wdr[None, :] * spot_sell - inj[None, :] * spot_buy
        cont_est = (1.0 - wt)[None, :] * regressed[:, lo] + wt[None, :] * regressed[:, hi]
        best_m = np.argmax(cash + cont_est, axis=1)
        b_lo = lo[best_m]
        b_hi = hi[best_m]
        b_wt = wt[best_m]
        realised = (1.0 - b_wt) * disc_next[reg_rows, b_lo] + b_wt * disc_next[reg_rows, b_hi]
        val_curr[:, g_idx] = cash[reg_rows, best_m] + realised
    return val_curr


def _backward_inputs(n_paths: int, levels: int = 5, per_level: int = 4) -> dict[str, Any]:
    rng = np.random.default_rng(n_paths * 7 + levels)
    return {
        "spot": 30.0 * np.exp(rng.normal(0.0, 0.4, n_paths)),
        "regressed": rng.normal(0.0, 5_000.0, (n_paths, levels)),
        "disc_next": rng.normal(0.0, 5_000.0, (n_paths, levels)),
        "moves": _move_tables(levels, per_level, n_paths + levels),
        "c_wd": 0.2,
        "c_inj": 0.3,
    }


def _backward_cases() -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {
        "no_paths": _backward_inputs(0),
        "single_path": _backward_inputs(1),
        "single_level": _backward_inputs(8, levels=1, per_level=1),
        "single_move": _backward_inputs(8, per_level=1),
        "many_paths": _backward_inputs(300),
    }
    zero = _backward_inputs(10)
    zero["spot"] = np.zeros(10)
    zero["regressed"] = np.zeros((10, 5))
    zero["disc_next"] = np.zeros((10, 5))
    cases["all_zero"] = zero
    const = _backward_inputs(10)
    const["spot"] = np.full(10, 30.0)
    const["regressed"] = np.full((10, 5), 100.0)
    const["disc_next"] = np.full((10, 5), 100.0)
    cases["constant"] = const
    nan_spot = _backward_inputs(10)
    nan_spot["spot"][3] = np.nan
    cases["nan_spot"] = nan_spot
    nan_cont = _backward_inputs(10)
    nan_cont["regressed"][2, 1] = np.nan
    cases["nan_continuation"] = nan_cont
    inf_spot = _backward_inputs(10)
    inf_spot["spot"][4] = np.inf
    cases["infinite_spot"] = inf_spot
    big = _backward_inputs(10)
    big["spot"] = big["spot"] * 1e150
    big["regressed"] = big["regressed"] * 1e150
    cases["very_large"] = big
    small = _backward_inputs(10)
    small["spot"] = small["spot"] * 1e-150
    small["regressed"] = small["regressed"] * 1e-150
    small["disc_next"] = small["disc_next"] * 1e-150
    cases["very_small"] = small
    zero_cost = _backward_inputs(10)
    zero_cost["c_wd"] = zero_cost["c_inj"] = 0.0
    cases["zero_costs"] = zero_cost
    return cases


_BACKWARD = _backward_cases()


@pytest.mark.parametrize("name", sorted(_BACKWARD))
def test_lsmc_backward_step_edge_inputs(name: str) -> None:
    case = _BACKWARD[name]
    table = LsmcMoveTable(case["moves"])

    def rust() -> np.ndarray | None:
        return lsmc_backward_step_rust(
            case["spot"],
            case["regressed"],
            case["disc_next"],
            table,
            c_wd=case["c_wd"],
            c_inj=case["c_inj"],
        )

    def reference() -> np.ndarray:
        return _backward_reference(
            case["spot"],
            case["regressed"],
            case["disc_next"],
            case["moves"],
            case["c_wd"],
            case["c_inj"],
        )

    kind, got = _outcome(rust)
    assert kind == "value", got
    _assert_agree(rust, reference)


def _forward_reference(
    cand, spot, continuation, grid, inventory, value, *, eta_inj, eta_wd, c_wd, c_inj, discount
) -> tuple[np.ndarray, np.ndarray]:
    """One valuation step, as the NumPy branch of ``_run_lsmc`` does it (inputs unchanged)."""

    inventory = inventory.copy()
    value = value.copy()
    n_val = spot.shape[0]
    val_rows = np.arange(n_val)
    val_rows_2d = val_rows[:, None]
    levels = grid.size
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
    return inventory, value


def _forward_inputs(n_val: int, levels: int = 5, moves: int = 4) -> dict[str, Any]:
    rng = np.random.default_rng(n_val * 13 + levels)
    grid = np.linspace(0.0, 400.0, levels)
    cand = rng.choice(grid, size=(n_val, moves))
    cand[:, -1] = np.nan  # one infeasible move per path
    return {
        "cand": cand,
        "spot": 30.0 * np.exp(rng.normal(0.0, 0.4, n_val)),
        "continuation": rng.normal(0.0, 5_000.0, (n_val, levels)),
        "grid": grid,
        "inventory": rng.choice(grid, size=n_val),
        "value": rng.normal(0.0, 1_000.0, n_val),
        "eta_inj": 0.98,
        "eta_wd": 0.99,
        "c_wd": 0.2,
        "c_inj": 0.3,
        "discount": 0.97,
    }


def _forward_cases() -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {
        "no_paths": _forward_inputs(0),
        "single_path": _forward_inputs(1),
        "single_move": _forward_inputs(6, moves=1),
        "many_paths": _forward_inputs(300),
    }
    zero = _forward_inputs(10)
    zero.update(
        spot=np.zeros(10), continuation=np.zeros((10, 5)), value=np.zeros(10), c_wd=0.0, c_inj=0.0
    )
    cases["all_zero"] = zero
    const = _forward_inputs(10)
    const.update(spot=np.full(10, 30.0), continuation=np.full((10, 5), 100.0))
    cases["constant"] = const
    nan_spot = _forward_inputs(10)
    nan_spot["spot"][3] = np.nan
    cases["nan_spot"] = nan_spot
    inf_spot = _forward_inputs(10)
    inf_spot["spot"][4] = np.inf
    cases["infinite_spot"] = inf_spot
    nan_cont = _forward_inputs(10)
    nan_cont["continuation"][2, 1] = np.nan
    cases["nan_continuation"] = nan_cont
    big = _forward_inputs(10)
    big["spot"] = big["spot"] * 1e150
    big["continuation"] = big["continuation"] * 1e150
    cases["very_large"] = big
    small = _forward_inputs(10)
    small["spot"] = small["spot"] * 1e-150
    small["continuation"] = small["continuation"] * 1e-150
    cases["very_small"] = small
    stay = _forward_inputs(10)
    stay["cand"][:] = np.nan  # no feasible move: every path stays where it is
    cases["no_feasible_move"] = stay
    return cases


_FORWARD = _forward_cases()


@pytest.mark.parametrize("name", sorted(_FORWARD))
def test_lsmc_forward_step_edge_inputs(name: str) -> None:
    case = _FORWARD[name]
    args = {k: v for k, v in case.items() if k not in {"cand", "spot", "continuation", "grid"}}
    scalars = {k: case[k] for k in ("eta_inj", "eta_wd", "c_wd", "c_inj", "discount")}

    def rust() -> tuple[np.ndarray, np.ndarray]:
        inventory = args["inventory"].copy()
        value = args["value"].copy()
        done = lsmc_forward_step_rust(
            case["cand"],
            case["spot"],
            case["continuation"],
            case["grid"],
            inventory,
            value,
            **scalars,
        )
        assert done is True
        return inventory, value

    def reference() -> tuple[np.ndarray, np.ndarray]:
        return _forward_reference(
            case["cand"],
            case["spot"],
            case["continuation"],
            case["grid"],
            args["inventory"],
            args["value"],
            **scalars,
        )

    _assert_agree(rust, reference)
