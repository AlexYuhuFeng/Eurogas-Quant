"""Full-curve tail metrics: whole-number tails count exactly (audit 2026-12-03).

``tail_risk_metrics`` took ``ceil((1 - confidence) * n)`` scenarios for Expected Shortfall.
``1 - 0.975`` is 0.025000000000000022 in binary, so 280 scenarios gave a tail of 8 instead of
7 (ES 97.5 % diluted by one scenario), and 100 scenarios an ES 95 % tail of 6 instead of 5;
the flat-hub ladder method counted these tails right, so the two methods disagreed on the same
P&L. The Rust kernel had the same expression and is checked in the same way.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from eurogas_quant.risk.curve_var import tail_risk_metrics


def _losses(n: int) -> np.ndarray:
    """P&L of -1, -2, ..., -n: the k worst average to n - (k - 1) / 2."""

    return -np.arange(1, n + 1, dtype=np.float64)


@pytest.mark.parametrize(
    ("n", "es975", "es95", "var95", "var99"),
    [
        # Hand: ES 97.5 % = mean of ceil(0.025 n) worst; ES 95 % = mean of ceil(0.05 n) worst;
        # VaR at the floor(0.05 n)-th and floor(0.01 n)-th worst.
        (280, 277.0, 273.5, 267.0, 279.0),  # 7 and 14 worst; 14th and 2nd worst
        (100, 99.0, 98.0, 96.0, 100.0),  # 3 (ceil 2.5) and 5 worst; 5th and 1st worst
        (269, 266.0, 262.5, 257.0, 268.0),  # 7 (ceil 6.725) and 14 (ceil 13.45); 13th, 2nd
        (320, 316.5, 312.5, 305.0, 318.0),  # 8 and 16 worst; 16th and 3rd worst
    ],
)
def test_whole_number_tails_take_exactly_that_many_scenarios(n, es975, es95, var95, var99):
    v95, v99, cvar975, cvar95, mask = tail_risk_metrics(_losses(n))
    assert (cvar975, cvar95, v95, v99) == (es975, es95, var95, var99)
    assert int(mask.sum()) == -(-n * 25 // 1000)  # ceil(0.025 n) in integers


def test_the_rust_kernel_counts_the_same_tails():
    from eurogas_quant import compute_kernel

    compute_kernel.reset_kernel_cache()
    if compute_kernel.kernel_backend() != "rust_cdylib":
        if os.environ.get("EUROGAS_EXPECT_RUST_KERNEL") == "1":
            pytest.fail("the Rust kernel is expected but not loaded")
        pytest.skip("Rust kernel not built")
    for n in (100, 269, 280, 320):
        pnl = _losses(n)
        assert compute_kernel.tail_risk_fast(pnl) == compute_kernel.tail_risk_fast(
            pnl, force_numpy=True
        )
    assert compute_kernel.tail_risk_fast(_losses(280))[2] == 277.0
