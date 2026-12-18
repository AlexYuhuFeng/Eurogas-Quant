"""Rust compute kernel parity with the engines' own NumPy code, on the shapes the engines use.

``crates/eurogas-compute`` (ADR Decision 43) is an optional native build of inner loops: the
EWMA volatility filter and the tail metrics of ``risk.curve_var``, the compounded boil-off
of ``lng.milp_optimizer`` and the two-factor forward-curve simulation, and the storage LSMC's
backward and valuation steps (``optimization.storage_extrinsic._run_lsmc``; these are checked
for exact equality, as they repeat NumPy's operations in NumPy's order).
``eurogas_quant.compute_kernel`` dispatches to it when the shared library is built and to NumPy
otherwise, and promises identical figures either way.

These tests compare the Rust results with the engine functions themselves (not with the
kernel's ``force_numpy`` path, which calls the same functions) on inputs shaped as the engines
produce them: 520 daily closes of 90 tenors give a 519 x 90 change matrix; the portfolio P&L
vector has as many rows; tail metrics also on short and odd lengths where the index rounding
matters; boil-off with no voyage or no waiting days, and rates outside the clamp.

Without a built library there is nothing to compare, so each test skips; the ``kernel`` CI
job builds the crate and sets ``EUROGAS_EXPECT_RUST_KERNEL=1``, under which a missing
library fails instead of skipping (``tests/support/rust_kernel.py``). The tolerances are the ones
the original parity test set (``test_wave12_tier3_duckdb_rust_kernel.py``).
"""

from __future__ import annotations

import numpy as np
import pytest

import eurogas_quant.compute_kernel as compute_kernel
import eurogas_quant.optimization.storage_extrinsic as storage_extrinsic
import eurogas_quant.optimization.storage_lsmc as storage_lsmc
from eurogas_quant.compute_kernel import (
    LsmcMoveTable,
    boil_off_delivered_fast,
    ewma_scale_matrix_fast,
    lsmc_backward_step_rust,
    lsmc_forward_step_rust,
    reset_kernel_cache,
    tail_risk_fast,
    two_factor_forward_curves_fast,
)
from eurogas_quant.lng.milp_optimizer import delivered_energy_after_boil_off
from eurogas_quant.optimization.storage import (
    StorageFacility,
    StoragePeriod,
    StorageRatchetSegment,
)
from eurogas_quant.optimization.storage_extrinsic import (
    TwoFactorCurveParams,
    simulate_two_factor_forward_curves,
)
from eurogas_quant.risk.curve_var import (
    DEFAULT_EWMA_LAMBDA,
    ewma_scale_matrix,
    tail_risk_metrics,
)
from tests.support.rust_kernel import (
    EXPECT_RUST_KERNEL_ENV,
    active_kernel_backend,
)


@pytest.fixture
def rust_backend() -> str:
    backend = active_kernel_backend()
    if backend != "rust_cdylib":
        pytest.skip(
            "Rust compute kernel not built (cargo build --release in crates/eurogas-compute); "
            f"set {EXPECT_RUST_KERNEL_ENV}=1 to make this a failure"
        )
    return backend


def _curve_moves(rng: np.random.Generator, days: int, tenors: int) -> np.ndarray:
    """Day-on-day close changes of a forward curve: fat tails, a calm then a volatile regime,
    one tenor that never moved (a fixed currency leg) and one that was flat for its first month
    (a tenor that started trading late), which take the variance-initialisation fallback, and
    two tenors whose early regime was far calmer or far wilder than today's, so the rescaling
    reaches both ends of its [0.1, 10] clamp."""

    level = rng.uniform(0.3, 2.5, size=tenors)
    moves = rng.standard_t(4, size=(days - 1, tenors)) * level
    moves[-120:] *= 2.2
    if tenors >= 3:
        moves[:, 1] = 0.0
        moves[:30, 2] = 0.0
    if tenors >= 5 and days > 200:
        moves[:100, 3] *= 0.002
        moves[:100, 4] *= 400.0
    return moves


@pytest.mark.parametrize(
    ("days", "tenors", "lam"),
    [
        (520, 90, DEFAULT_EWMA_LAMBDA),
        (520, 90, 0.97),
        (261, 24, DEFAULT_EWMA_LAMBDA),
        (21, 3, DEFAULT_EWMA_LAMBDA),
        (3, 1, 0.5),
        (2, 5, DEFAULT_EWMA_LAMBDA),
    ],
)
def test_ewma_scale_matrix_matches_curve_var(
    rust_backend: str, days: int, tenors: int, lam: float
) -> None:
    rng = np.random.default_rng(days * 1000 + tenors)
    moves = _curve_moves(rng, days, tenors)

    native = ewma_scale_matrix_fast(moves, lam)
    engine = ewma_scale_matrix(moves, lam)

    assert native.shape == engine.shape == moves.shape
    assert np.allclose(native, engine, rtol=1e-11, atol=1e-11)
    if tenors >= 5 and days > 200:
        # Both ends of the scale clamp are exercised, so a changed bound would show here.
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.abs(engine[:, 3:5] / moves[:, 3:5])
        assert np.isclose(np.nanmax(scale[:, 0]), 10.0)
        assert np.isclose(np.nanmin(scale[:, 1]), 0.1)
    if tenors >= 3:
        # The never-moving tenor stays exactly zero on both sides.
        assert not native[:, 1].any() and not engine[:, 1].any()


def test_ewma_scale_matrix_rejects_the_same_lambdas_as_curve_var(rust_backend: str) -> None:
    moves = _curve_moves(np.random.default_rng(1), 30, 4)
    for lam in (0.0, 1.0, -0.2, 1.5):
        with pytest.raises(ValueError, match="ewma_lambda"):
            ewma_scale_matrix_fast(moves, lam)
        with pytest.raises(ValueError, match="ewma_lambda"):
            ewma_scale_matrix(moves, lam)


@pytest.mark.parametrize(
    "n", [1, 2, 3, 7, 19, 20, 21, 39, 40, 41, 99, 100, 101, 249, 250, 519, 520, 1000]
)
def test_tail_metrics_match_curve_var(rust_backend: str, n: int) -> None:
    pnl = np.random.default_rng(n).normal(0.0, 50_000.0, size=n)

    native = tail_risk_fast(pnl)
    engine = tail_risk_metrics(pnl)[:4]

    for a, b in zip(native, engine, strict=True):
        assert a == pytest.approx(b, rel=1e-11, abs=1e-9)


def test_tail_metrics_match_on_the_portfolio_pnl_of_a_519_day_curve(rust_backend: str) -> None:
    # The vector compute_full_curve_var hands to tail_risk_metrics: filtered moves times the
    # signed volume per tenor, summed across the curve (long winter, short summer months).
    rng = np.random.default_rng(519)
    moves = _curve_moves(rng, 520, 90)
    volumes_mwh = np.where(np.arange(90) % 12 < 3, 7_200.0, -7_440.0)
    pnl = np.sum(ewma_scale_matrix(moves, DEFAULT_EWMA_LAMBDA) * volumes_mwh[None, :], axis=1)

    native = tail_risk_fast(pnl)
    engine = tail_risk_metrics(pnl)[:4]

    for a, b in zip(native, engine, strict=True):
        assert a == pytest.approx(b, rel=1e-11, abs=1e-9)


@pytest.mark.parametrize(
    "pnl",
    [
        [1.0, 2.0, 3.0],  # no loss in any scenario: every figure is 0
        [-5.0, -5.0, -5.0, -5.0, -5.0, 3.0, 3.0],  # ties at the quantile
        [-250.0] * 40 + [10.0] * 41,  # ties across the whole tail, odd length
        [0.0] * 20,
    ],
)
def test_tail_metrics_match_on_ties_and_all_gains(rust_backend: str, pnl: list[float]) -> None:
    arr = np.asarray(pnl, dtype=np.float64)

    native = tail_risk_fast(arr)
    engine = tail_risk_metrics(arr)[:4]

    for a, b in zip(native, engine, strict=True):
        assert a == pytest.approx(b, rel=1e-11, abs=1e-9)


@pytest.mark.parametrize(
    ("loaded_mwh", "daily_bor", "voyage_days", "wait_days", "extra_bor"),
    [
        (1_000_000.0, 0.0012, 0, 0, 0.0),  # loaded at the terminal: nothing boils off
        (1_000_000.0, 0.0012, 0, 5, 0.0),  # waiting only
        (1_000_000.0, 0.0012, 14, 0, 0.0),  # the switching-price path passes wait 0
        (1_000_000.0, 0.0012, 14, 3, 0.0),
        (3_400_000.0, 0.0015, 22, 4, 0.0003),  # fast steaming adds voyage boil-off
        (1_000_000.0, 0.0, 10, 10, 0.0),
        (1_000_000.0, 2.0, 3, 1, 0.0),  # rate clamped at 0.99
        (1_000_000.0, -0.1, 3, 1, 0.0),  # rate clamped at 0
        (1_000_000.0, 0.0012, -3, -2, 0.0),  # negative days count as 0
    ],
)
def test_boil_off_matches_the_lng_optimizer(
    rust_backend: str,
    loaded_mwh: float,
    daily_bor: float,
    voyage_days: int,
    wait_days: int,
    extra_bor: float,
) -> None:
    native = boil_off_delivered_fast(
        loaded_mwh, daily_bor, voyage_days, wait_days, extra_voy_bor=extra_bor
    )
    engine = delivered_energy_after_boil_off(
        loaded_mwh,
        daily_bor,
        voyage_days,
        wait_days,
        extra_voyage_boil_off_rate=extra_bor,
    )

    assert native[0] == pytest.approx(engine[0], rel=1e-12)
    assert native[1] == pytest.approx(engine[1], rel=1e-12)
    if max(voyage_days, 0) == 0 and max(wait_days, 0) == 0:
        assert native == (loaded_mwh, 0.0) == engine


def test_the_expectation_fails_when_the_library_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The guard itself must be able to fail: with nowhere to load the library from and the CI
    # expectation set, the probe is a test failure, not a quiet NumPy-with-NumPy comparison.
    monkeypatch.setenv(EXPECT_RUST_KERNEL_ENV, "1")
    monkeypatch.setattr(compute_kernel, "_candidate_library_paths", lambda: [])
    try:
        with pytest.raises(AssertionError, match="Rust library was not built"):
            active_kernel_backend()
    finally:
        monkeypatch.undo()
        reset_kernel_cache()


@pytest.mark.parametrize(
    ("n_paths", "n_steps", "short_vol", "long_vol", "mean_reversion", "rho", "dt"),
    [
        (256, 12, 0.55, 0.25, 3.0, 0.35, 1.0 / 12.0),
        (512, 24, 0.80, 0.30, 4.5, -0.4, 1.0 / 12.0),
        (64, 1, 0.55, 0.25, 3.0, 0.35, 1.0 / 12.0),
        (128, 12, 0.0, 0.0, 3.0, 0.0, 1.0 / 12.0),
    ],
)
def test_two_factor_forward_curves_match_numpy_reference(
    rust_backend: str,
    n_paths: int,
    n_steps: int,
    short_vol: float,
    long_vol: float,
    mean_reversion: float,
    rho: float,
    dt: float,
) -> None:
    rng = np.random.default_rng(n_paths * 100 + n_steps)
    f0 = np.linspace(32.0, 46.5, n_steps, dtype=np.float64)
    w1 = rng.standard_normal((n_paths, n_steps))
    w2 = rng.standard_normal((n_paths, n_steps))

    native = two_factor_forward_curves_fast(
        f0,
        w1,
        w2,
        short_vol=short_vol,
        long_vol=long_vol,
        mean_reversion=mean_reversion,
        rho=rho,
        dt=dt,
        force_numpy=False,
    )
    reference = two_factor_forward_curves_fast(
        f0,
        w1,
        w2,
        short_vol=short_vol,
        long_vol=long_vol,
        mean_reversion=mean_reversion,
        rho=rho,
        dt=dt,
        force_numpy=True,
    )

    assert native.shape == reference.shape == (n_paths, n_steps, n_steps)
    assert np.allclose(native, reference, rtol=1e-12, atol=1e-12)


def test_simulate_two_factor_forward_curves_uses_rust_parity(
    rust_backend: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f0 = [30.0 + 1.5 * i for i in range(12)]
    vol = TwoFactorCurveParams(
        short_vol=0.60,
        long_vol=0.22,
        mean_reversion=3.5,
        correlation=0.4,
        dt_years=1.0 / 12.0,
    )
    native = simulate_two_factor_forward_curves(f0, vol, n_paths=128, seed=42)

    real_fast = compute_kernel.two_factor_forward_curves_fast

    def _force_numpy(*args: object, **kwargs: object) -> np.ndarray:
        kwargs["force_numpy"] = True
        return real_fast(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(compute_kernel, "two_factor_forward_curves_fast", _force_numpy)
    reference = simulate_two_factor_forward_curves(f0, vol, n_paths=128, seed=42)

    assert native.shape == reference.shape == (128, 12, 12)
    assert np.allclose(native, reference, rtol=1e-12, atol=1e-12)


# --- Storage LSMC (Wave 20A): the backward step and the valuation step of ``_run_lsmc`` ---


#: Shapes the engine runs: an aligned store, a lossy one with costs and an end inventory (whose
#: grid is refined), and one under rate ratchets.
_FACILITIES = {
    "aligned": StorageFacility(0, 0, 4_000, 100, 100),
    "lossy": StorageFacility(
        500,
        0,
        2_000,
        100,
        120,
        injection_efficiency=0.98,
        withdrawal_efficiency=0.99,
        injection_cost_gbp_mwh=0.3,
        withdrawal_cost_gbp_mwh=0.2,
        terminal_inventory_mwh=500,
    ),
    "ratchet": StorageFacility(
        0,
        0,
        1_000,
        100,
        100,
        ratchet_segments=(
            StorageRatchetSegment(0, 100, 50),
            StorageRatchetSegment(500, 100, 100),
            StorageRatchetSegment(1_000, 50, 100),
        ),
        terminal_inventory_mwh=0,
    ),
}


def _assert_identical(native: np.ndarray, reference: np.ndarray) -> None:
    np.testing.assert_allclose(native, reference, rtol=1e-11, atol=1e-11)
    # Same operations in the same order: not close, equal.
    assert np.array_equal(native, reference)


@pytest.mark.parametrize("facility_name", sorted(_FACILITIES))
@pytest.mark.parametrize("n_paths", [512, 1024, 2048])
def test_lsmc_backward_step_matches_the_engine(
    rust_backend: str, facility_name: str, n_paths: int
) -> None:
    facility = _FACILITIES[facility_name]
    grid, _ = storage_extrinsic.lsmc_inventory_grid(facility, 41)
    moves = storage_lsmc._lsmc_move_tables(facility, grid)
    rng = np.random.default_rng(n_paths)
    spot = 30.0 * np.exp(rng.normal(0.0, 0.4, n_paths))
    regressed = rng.normal(0.0, 5_000.0, (n_paths, grid.size))
    disc_next = regressed + rng.normal(0.0, 500.0, (n_paths, grid.size))
    native = lsmc_backward_step_rust(
        spot, regressed, disc_next, LsmcMoveTable(moves), c_wd=0.2, c_inj=0.3
    )
    assert native is not None
    reference = storage_lsmc._lsmc_backward_step(
        spot, regressed, disc_next, moves, np.arange(n_paths), 0.2, 0.3
    )
    _assert_identical(native, reference)


def test_lsmc_backward_step_breaks_ties_like_argmax(rust_backend: str) -> None:
    # Flat continuation and zero spot: every move of a level is worth the same; the first wins.
    facility = _FACILITIES["aligned"]
    grid, _ = storage_extrinsic.lsmc_inventory_grid(facility, 41)
    moves = storage_lsmc._lsmc_move_tables(facility, grid)
    spot = np.zeros(16)
    flat = np.ones((16, grid.size))
    native = lsmc_backward_step_rust(spot, flat, flat, LsmcMoveTable(moves), c_wd=0.0, c_inj=0.0)
    assert native is not None
    _assert_identical(
        native,
        storage_lsmc._lsmc_backward_step(spot, flat, flat, moves, np.arange(16), 0.0, 0.0),
    )


def _run_lsmc(facility_name: str, n_paths: int, *, native: bool, monkeypatch) -> tuple:
    facility = _FACILITIES[facility_name]
    grid, _ = storage_extrinsic.lsmc_inventory_grid(facility, 41)
    periods = [StoragePeriod(f"P{i:02d}", 30.0 + 5.0 * np.sin(i / 3.0)) for i in range(24)]
    rng = np.random.default_rng(11)
    regression = 30.0 * np.exp(rng.normal(0.0, 0.3, (n_paths, 24)))
    valuation = 30.0 * np.exp(rng.normal(0.0, 0.3, (n_paths, 24)))
    if not native:
        monkeypatch.setattr(storage_extrinsic, "lsmc_backward_step_rust", lambda *a, **k: None)
        monkeypatch.setattr(storage_extrinsic, "lsmc_forward_step_rust", lambda *a, **k: False)
    value, per_path = storage_extrinsic._run_lsmc(
        facility, periods, regression, valuation, dt_years=1 / 12, discount_rate=0.03, grid=grid
    )
    monkeypatch.undo()
    return value, per_path


@pytest.mark.parametrize("facility_name", sorted(_FACILITIES))
@pytest.mark.parametrize("n_paths", [512, 2048])
def test_the_whole_lsmc_valuation_is_identical_with_the_kernel(
    rust_backend: str, facility_name: str, n_paths: int, monkeypatch
) -> None:
    native_value, native_paths = _run_lsmc(
        facility_name, n_paths, native=True, monkeypatch=monkeypatch
    )
    numpy_value, numpy_paths = _run_lsmc(
        facility_name, n_paths, native=False, monkeypatch=monkeypatch
    )
    assert native_value == numpy_value
    _assert_identical(native_paths, numpy_paths)


def test_lsmc_forward_step_refuses_arrays_it_cannot_update_in_place(rust_backend: str) -> None:
    grid = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match="contiguous float64"):
        lsmc_forward_step_rust(
            np.zeros((2, 1)),
            np.zeros(2),
            np.zeros((2, 2)),
            grid,
            np.zeros(2, dtype=np.float32),
            np.zeros(2),
            eta_inj=1.0,
            eta_wd=1.0,
            c_wd=0.0,
            c_inj=0.0,
            discount=1.0,
        )
