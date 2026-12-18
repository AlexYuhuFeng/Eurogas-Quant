"""Least-Squares Monte Carlo building blocks for the storage extrinsic valuation.

Inventory-grid interpolation, ratchet-aware move sets, cash flows, terminal values, the
regression basis and the backward step of the LSMC leg of ``storage_extrinsic``. The Rust
kernel in ``compute_kernel`` repeats the backward step operation for operation.

Pure domain analytics: no DB, no HTTP, advisory only.
"""

from __future__ import annotations

import numpy as np

from eurogas_quant.optimization.storage import StorageFacility


def _ratchet_caps_at_inventory(
    facility: StorageFacility,
    inventory: float,
) -> tuple[float, float]:
    """Effective injection and withdrawal caps at inventory (piecewise-linear ratchet curve)."""

    inj_cap = facility.maximum_injection_mwh
    wdr_cap = facility.maximum_withdrawal_mwh
    if not facility.ratchet_segments:
        return inj_cap, wdr_cap
    ordered = sorted(facility.ratchet_segments, key=lambda seg: seg.inventory_mwh)
    if inventory <= ordered[0].inventory_mwh:
        return (
            min(inj_cap, ordered[0].max_injection_mwh),
            min(wdr_cap, ordered[0].max_withdrawal_mwh),
        )
    if inventory >= ordered[-1].inventory_mwh:
        return (
            min(inj_cap, ordered[-1].max_injection_mwh),
            min(wdr_cap, ordered[-1].max_withdrawal_mwh),
        )
    for left, right in zip(ordered, ordered[1:], strict=False):
        if left.inventory_mwh <= inventory <= right.inventory_mwh:
            span = max(1e-12, right.inventory_mwh - left.inventory_mwh)
            frac = (inventory - left.inventory_mwh) / span
            inj = left.max_injection_mwh + frac * (right.max_injection_mwh - left.max_injection_mwh)
            wdr = left.max_withdrawal_mwh + frac * (
                right.max_withdrawal_mwh - left.max_withdrawal_mwh
            )
            return min(inj_cap, inj), min(wdr_cap, wdr)
    return inj_cap, wdr_cap


def _refine_grid(grid: np.ndarray) -> np.ndarray:
    """The grid with a level added halfway between each pair of neighbours."""

    if grid.size < 2:
        return grid
    return np.sort(np.concatenate([grid, 0.5 * (grid[1:] + grid[:-1])]))


def _interp_rows(grid: np.ndarray, values: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Per path ``p``: ``values[p, :]`` (given on ``grid``) linearly interpolated at ``at[p]``."""

    if grid.size == 1:
        return values[:, 0].copy()
    hi = np.clip(np.searchsorted(grid, at, side="left"), 1, grid.size - 1)
    lo = hi - 1
    weight = np.clip((at - grid[lo]) / (grid[hi] - grid[lo]), 0.0, 1.0)
    rows = np.arange(values.shape[0])
    return (1.0 - weight) * values[rows, lo] + weight * values[rows, hi]


def _interp_column(grid: np.ndarray, values: np.ndarray, at: float) -> np.ndarray:
    """``values[:, :]`` (given on ``grid``) linearly interpolated at one inventory ``at``."""

    if grid.size == 1:
        return values[:, 0].copy()
    hi = int(np.clip(np.searchsorted(grid, at, side="left"), 1, grid.size - 1))
    lo = hi - 1
    weight = min(1.0, max(0.0, (at - grid[lo]) / (grid[hi] - grid[lo])))
    if weight <= 1e-12:
        return values[:, lo]
    if weight >= 1.0 - 1e-12:
        return values[:, hi]
    return (1.0 - weight) * values[:, lo] + weight * values[:, hi]


def _rate_limits(facility: StorageFacility, inventory: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Largest inventory rise and fall in one period at each beginning inventory (ratchets)."""

    if not facility.ratchet_segments:
        up = np.full(
            inventory.shape, facility.maximum_injection_mwh * facility.injection_efficiency
        )
        down = np.full(
            inventory.shape, facility.maximum_withdrawal_mwh / facility.withdrawal_efficiency
        )
        return up, down
    caps = np.asarray(
        [_ratchet_caps_at_inventory(facility, float(x)) for x in inventory], dtype=np.float64
    )
    return (
        caps[:, 0] * facility.injection_efficiency,
        caps[:, 1] / facility.withdrawal_efficiency,
    )


def _candidate_moves(
    facility: StorageFacility, grid: np.ndarray, inventory: np.ndarray
) -> list[np.ndarray]:
    """Next-inventory candidates per path: hold, full-rate injection and withdrawal, and every
    grid level within the rate limits at the current inventory (``nan`` where out of reach)."""

    low, high = facility.minimum_inventory_mwh, facility.maximum_inventory_mwh
    up, down = _rate_limits(facility, inventory)
    candidates = [
        inventory.copy(),
        np.minimum(inventory + up, high),
        np.maximum(inventory - down, low),
    ]
    for level in grid:
        delta = level - inventory
        reachable = (delta <= up + 1e-6) & (-delta <= down + 1e-6)
        candidates.append(np.where(reachable, level, np.nan))
    return candidates


def _move_cash(
    facility: StorageFacility, inventory: np.ndarray, nxt: np.ndarray, spot: np.ndarray
) -> np.ndarray:
    """Cash of moving inventory from ``inventory`` to ``nxt`` at ``spot``, with the dispatch
    engine's conventions (inventory rises by ``eta_inj * u`` and falls by ``w / eta_wd``)."""

    delta = nxt - inventory
    inject = np.where(delta > 1e-9, delta / facility.injection_efficiency, 0.0)
    withdraw = np.where(delta < -1e-9, -delta * facility.withdrawal_efficiency, 0.0)
    return withdraw * (spot - facility.withdrawal_cost_gbp_mwh) - inject * (
        spot + facility.injection_cost_gbp_mwh
    )


def _terminal_values(
    facility: StorageFacility, grid: np.ndarray, n_paths: int, max_price: float
) -> np.ndarray:
    """Value after the last period: zero, or a charge per MWh off the required end inventory.

    The charge is linear in the miss (ten times the largest price plus costs, per MWh), not a
    flat penalty: linear interpolation between grid levels then keeps it exact, where a flat
    penalty leaks into every level between a feasible and an infeasible one and makes the
    policy avoid inventory it could in fact use.
    """

    values = np.zeros((n_paths, grid.size), dtype=np.float64)
    if facility.terminal_inventory_mwh is not None:
        rate = (
            10.0
            * (
                abs(max_price)
                + facility.injection_cost_gbp_mwh
                + facility.withdrawal_cost_gbp_mwh
                + 1.0
            )
            / min(facility.injection_efficiency, facility.withdrawal_efficiency, 1.0)
        )
        values[:, :] = -rate * np.abs(grid - facility.terminal_inventory_mwh)[None, :]
    return values


def _basis(
    spot: np.ndarray,
    forward: float,
    next_forward: np.ndarray | None = None,
    next_f0: float | None = None,
) -> np.ndarray:
    """1-factor cubic spot basis, upgraded to 2-factor (S_t, F_{t,t+1}) when curves are supplied."""

    x = spot / max(1e-6, forward)
    if next_forward is not None and next_f0 is not None:
        y = next_forward / max(1e-6, next_f0)
        return np.column_stack([np.ones(spot.size), x, x * x, x * x * x, y, x * y])
    return np.column_stack([np.ones(spot.size), x, x * x, x * x * x])


def _lsmc_move_tables(
    facility: StorageFacility, grid: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Per grid level: the injected and withdrawn volume of each reachable move and its target's
    interpolation (``lo``, ``hi``, ``wt``) on ``grid``: the LSMC backward pass's tables."""

    levels = grid.size
    eta_inj = facility.injection_efficiency
    eta_wd = facility.withdrawal_efficiency
    # Precompute constant move volumes and grid interpolation weights per grid level ONCE
    # outside the time loop (eliminates ~600k inner Python allocations & searchsorted calls).
    precomp_moves: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for level in grid:
        targets = np.asarray(
            [
                float(nxt[0])
                for nxt in _candidate_moves(facility, grid, np.asarray([level]))
                if not np.isnan(nxt[0])
            ],
            dtype=np.float64,
        )
        delta = targets - float(level)
        inj = np.where(delta > 1e-9, delta / eta_inj, 0.0)
        wdr = np.where(delta < -1e-9, -delta * eta_wd, 0.0)
        if levels == 1:
            lo = np.zeros(targets.size, dtype=np.intp)
            hi = np.zeros(targets.size, dtype=np.intp)
            wt = np.zeros(targets.size, dtype=np.float64)
        else:
            hi = np.clip(np.searchsorted(grid, targets, side="left"), 1, levels - 1)
            lo = hi - 1
            wt = np.clip((targets - grid[lo]) / (grid[hi] - grid[lo]), 0.0, 1.0)
        precomp_moves.append((inj, wdr, lo, hi, wt))
    return precomp_moves


def _lsmc_backward_step(
    spot: np.ndarray,
    regressed: np.ndarray,
    disc_next: np.ndarray,
    precomp_moves: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    reg_rows: np.ndarray,
    c_wd: float,
    c_inj: float,
) -> np.ndarray:
    """One LSMC backward step in NumPy: per regression path and grid level, the best candidate
    move's cash plus its realised discounted continuation (the native kernel's reference)."""

    n_reg, levels = regressed.shape
    val_curr = np.empty((n_reg, levels), dtype=np.float64)
    spot_col = spot[:, None]
    spot_sell = spot_col - c_wd
    spot_buy = spot_col + c_inj
    for g_idx, (inj, wdr, lo, hi, wt) in enumerate(precomp_moves):
        cash = wdr[None, :] * spot_sell - inj[None, :] * spot_buy
        cont_est = (1.0 - wt)[None, :] * regressed[:, lo] + wt[None, :] * regressed[:, hi]
        best_m = np.argmax(cash + cont_est, axis=1)
        b_lo = lo[best_m]
        b_hi = hi[best_m]
        b_wt = wt[best_m]
        realised_cont = (1.0 - b_wt) * disc_next[reg_rows, b_lo] + b_wt * disc_next[reg_rows, b_hi]
        val_curr[:, g_idx] = cash[reg_rows, best_m] + realised_cont
    return val_curr
