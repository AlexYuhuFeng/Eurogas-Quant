"""Storage extrinsic valuation: a stated headline, per-leg percentiles and an LSMC that converges.

Review 2026-12-03, finding 2 and test 2. On main the headline was ``max(intrinsic, rolling
intrinsic, LSMC)`` with the percentiles of whichever leg won, and LSMC on the default 15-level
grid came out 28.6 % below intrinsic at zero volatility (4,571.43 against 6,400 on the case
below) because a 71.4 MWh grid step cannot hold the 100 MWh/period rate. All fixtures are
invented values.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("highspy")

from eurogas_quant.optimization.storage import (  # noqa: E402
    StorageFacility,
    StoragePeriod,
    StorageRatchetSegment,
)
from eurogas_quant.optimization.storage_extrinsic import (  # noqa: E402
    HEADLINE_METHOD,
    LSMC_CONVERGENCE_TOLERANCE,
    STORAGE_EXTRINSIC_METHOD,
    TwoFactorCurveParams,
    lsmc_inventory_grid,
    value_storage_extrinsic,
)

#: 1,000 MWh store, 100 MWh per period in or out, no losses or costs, empty at the start.
STORE = StorageFacility(0, 0, 1_000, 100, 100)
PRICES = [20, 19, 18, 19, 21, 24, 28, 32, 35, 34, 30, 26]
PERIODS = [StoragePeriod(f"M{i + 1:02d}", float(p)) for i, p in enumerate(PRICES)]
#: Known answer by hand: the store never holds more than 600 MWh, so the best dispatch buys
#: 100 MWh in each of the six cheapest months (18, 19, 19, 20, 21, 24: 121) and sells in each
#: of the six dearest (35, 34, 32, 30, 28, 26: 185), all of which come later:
#: 100 x (185 - 121) = 6,400.
KNOWN_INTRINSIC = 6_400.0
ZERO_VOL = TwoFactorCurveParams(short_vol=0.0, long_vol=0.0)
LIVE_VOL = TwoFactorCurveParams(short_vol=0.5, long_vol=0.2)


def _value(facility=STORE, params=ZERO_VOL, **kwargs):
    kwargs.setdefault("lsmc_paths", 256)
    kwargs.setdefault("rolling_intrinsic_paths", 16)
    return value_storage_extrinsic(facility, PERIODS, curve_params=params, **kwargs)


def test_grid_is_aligned_to_the_full_rate_moves() -> None:
    grid, aligned = lsmc_inventory_grid(STORE, 15)
    assert aligned
    assert grid == pytest.approx(np.arange(0.0, 1_001.0, 100.0))


def test_zero_volatility_every_leg_equals_the_known_answer() -> None:
    result = _value()
    assert result.intrinsic_value_gbp == pytest.approx(KNOWN_INTRINSIC, abs=1e-6)
    assert result.rolling_intrinsic_value_gbp == pytest.approx(KNOWN_INTRINSIC, abs=1e-6)
    # Stated tolerance: LSMC within 0.5 % of intrinsic (it is exact on an aligned grid).
    assert result.lsmc_total_value_gbp == pytest.approx(
        KNOWN_INTRINSIC, rel=LSMC_CONVERGENCE_TOLERANCE
    )
    assert result.lsmc_zero_vol_value_gbp == pytest.approx(KNOWN_INTRINSIC, abs=1e-6)
    assert result.lsmc_converged
    assert result.lsmc_grid_aligned
    assert result.lsmc_inventory_levels == 11
    assert result.extrinsic_value_gbp == pytest.approx(0.0, abs=1e-6)


def test_headline_is_rolling_intrinsic_with_its_own_percentiles() -> None:
    result = _value(params=LIVE_VOL)
    assert result.headline_method == HEADLINE_METHOD == "rolling_intrinsic"
    assert result.method == STORAGE_EXTRINSIC_METHOD
    assert result.total_value_gbp == result.rolling_intrinsic_value_gbp
    assert result.extrinsic_value_gbp == pytest.approx(
        max(0.0, result.rolling_intrinsic_value_gbp - result.intrinsic_value_gbp)
    )
    assert (result.path_value_p10_gbp, result.path_value_p50_gbp, result.path_value_p90_gbp) == (
        result.rolling_intrinsic_p10_gbp,
        result.rolling_intrinsic_p50_gbp,
        result.rolling_intrinsic_p90_gbp,
    )
    assert result.lsmc_p10_gbp <= result.lsmc_p50_gbp <= result.lsmc_p90_gbp
    assert result.rolling_intrinsic_p10_gbp <= result.rolling_intrinsic_p90_gbp
    assert result.lsmc_std_error_gbp > 0.0
    assert result.rolling_intrinsic_std_error_gbp > 0.0


def test_headline_is_not_the_larger_leg() -> None:
    # Few rolling-intrinsic paths and many LSMC paths: whichever leg is larger, the headline
    # stays the rolling-intrinsic value.
    for seed in (1, 2, 3, 4):
        result = _value(params=LIVE_VOL, rolling_intrinsic_paths=2, seed=seed)
        assert result.total_value_gbp == result.rolling_intrinsic_value_gbp


def test_lsmc_with_volatility_is_not_below_intrinsic_beyond_noise() -> None:
    result = _value(params=LIVE_VOL, lsmc_paths=1_024)
    assert result.lsmc_converged
    # The LSMC value is the cash of one policy on independent paths: it can sit below
    # intrinsic only by sampling noise. Three standard errors is the stated tolerance.
    assert result.lsmc_total_value_gbp >= (
        result.intrinsic_value_gbp - 3.0 * result.lsmc_std_error_gbp
    )


def test_unaligned_grid_is_refined_until_it_converges() -> None:
    lossy = StorageFacility(
        0,
        0,
        1_000,
        100,
        100,
        injection_efficiency=0.97,
        withdrawal_efficiency=0.99,
        injection_cost_gbp_mwh=0.3,
        terminal_inventory_mwh=0,
    )
    _, aligned = lsmc_inventory_grid(lossy, 15)
    assert not aligned
    result = _value(facility=lossy)
    assert result.lsmc_converged
    assert result.lsmc_inventory_levels > 15
    assert result.lsmc_zero_vol_value_gbp == pytest.approx(
        result.intrinsic_value_gbp, rel=LSMC_CONVERGENCE_TOLERANCE
    )


def test_convergence_flag_says_what_the_zero_volatility_run_shows() -> None:
    # Under a ratchet curve the rate moves with inventory, so a grid holds the part-rate moves
    # only approximately. Whatever the outcome, the flag must agree with the stated tolerance.
    ratchet = StorageFacility(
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
    )
    result = _value(facility=ratchet)
    gap = abs(result.lsmc_zero_vol_value_gbp - result.intrinsic_value_gbp)
    assert result.lsmc_converged == (
        gap <= LSMC_CONVERGENCE_TOLERANCE * max(abs(result.intrinsic_value_gbp), 1.0)
    )
    assert not result.lsmc_grid_aligned
    # The headline does not depend on LSMC.
    assert result.total_value_gbp == result.rolling_intrinsic_value_gbp


def test_terminal_inventory_is_honoured_at_zero_volatility() -> None:
    must_end_half = StorageFacility(0, 0, 1_000, 100, 100, terminal_inventory_mwh=500)
    result = _value(facility=must_end_half)
    assert result.lsmc_converged
    assert result.lsmc_total_value_gbp == pytest.approx(result.intrinsic_value_gbp, abs=1e-6)


def test_same_seed_same_answer_and_payload_names_the_method() -> None:
    first = _value(params=LIVE_VOL, seed=9).as_dict()
    second = _value(params=LIVE_VOL, seed=9).as_dict()
    first.pop("solve_ms")
    second.pop("solve_ms")
    assert first == second
    assert first["headline_method"] == "rolling_intrinsic"
    assert first["method"] == STORAGE_EXTRINSIC_METHOD
    for key in (
        "rolling_intrinsic_p10_gbp",
        "lsmc_p90_gbp",
        "lsmc_converged",
        "lsmc_grid_aligned",
        "lsmc_inventory_levels",
        "lsmc_zero_vol_value_gbp",
    ):
        assert key in first
    assert all(math.isfinite(v) for v in first.values() if isinstance(v, float))
