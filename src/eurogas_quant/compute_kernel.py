"""Optional native Rust compute kernel bridge with transparent NumPy fallback (ADR Decision 43).

If the compiled zero-dependency Rust shared library (``crates/eurogas-compute``) is
available on disk (or via ``EUROGAS_COMPUTE_LIB``), hot inner loops execute at native
C-ABI speed via ``ctypes`` with zero GIL contention. Otherwise, calls dispatch
transparently to bit-equivalent vectorized NumPy implementations so pure-Python
deployments, SDK wheels, and cross-platform builds remain frictionless.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

_LIB_CACHE: ctypes.CDLL | None = None
_LIB_PROBED = False


def _candidate_library_paths() -> list[Path]:
    env_path = os.environ.get("EUROGAS_COMPUTE_LIB")
    paths: list[Path] = []
    if env_path:
        paths.append(Path(env_path))

    if sys.platform.startswith("linux"):
        filename = "libeurogas_compute.so"
    elif sys.platform == "darwin":
        filename = "libeurogas_compute.dylib"
    elif sys.platform == "win32":
        filename = "eurogas_compute.dll"
    else:
        filename = "libeurogas_compute.so"

    repo_root = Path(__file__).resolve().parents[2]
    paths.append(repo_root / "crates" / "eurogas-compute" / "target" / "release" / filename)
    paths.append(repo_root / "crates" / "eurogas-compute" / "target" / "debug" / filename)
    return paths


def _load_rust_lib() -> ctypes.CDLL | None:
    global _LIB_CACHE, _LIB_PROBED
    if _LIB_PROBED:
        return _LIB_CACHE
    _LIB_PROBED = True
    for candidate in _candidate_library_paths():
        if not candidate.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(candidate))
            lib.egn_ewma_scale_matrix.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_double,
            ]
            lib.egn_ewma_scale_matrix.restype = ctypes.c_int

            lib.egn_boil_off_delivered.argtypes = [
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_double,
            ]
            lib.egn_boil_off_delivered.restype = ctypes.c_double

            lib.egn_tail_risk_metrics.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.egn_tail_risk_metrics.restype = ctypes.c_int

            if hasattr(lib, "egn_two_factor_forward_curves"):
                lib.egn_two_factor_forward_curves.argtypes = [
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                ]
                lib.egn_two_factor_forward_curves.restype = ctypes.c_int
            if hasattr(lib, "egn_lsmc_backward_step"):
                lib.egn_lsmc_backward_step.argtypes = [
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_size_t),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_size_t),
                    ctypes.POINTER(ctypes.c_size_t),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.POINTER(ctypes.c_double),
                ]
                lib.egn_lsmc_backward_step.restype = ctypes.c_int
            if hasattr(lib, "egn_lsmc_forward_step"):
                lib.egn_lsmc_forward_step.argtypes = [
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_size_t,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                ]
                lib.egn_lsmc_forward_step.restype = ctypes.c_int

            _LIB_CACHE = lib
            return lib
        except OSError:
            continue
    return None


def reset_kernel_cache() -> None:
    """Clear cached library probe (useful in tests switching between Rust and NumPy)."""

    global _LIB_CACHE, _LIB_PROBED
    _LIB_CACHE = None
    _LIB_PROBED = False


def kernel_backend() -> str:
    """Return active compute backend: ``rust_cdylib`` or ``numpy``."""

    return "rust_cdylib" if _load_rust_lib() is not None else "numpy"


def ewma_scale_matrix_fast(
    moves: np.ndarray, lam: float, *, force_numpy: bool = False
) -> np.ndarray:
    """Accelerated EWMA volatility filter dispatching to Rust cdylib when present."""

    arr = np.ascontiguousarray(moves, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("moves must be a 2D array")
    if not force_numpy:
        lib = _load_rust_lib()
        if lib is not None:
            out = np.empty_like(arr)
            rc = lib.egn_ewma_scale_matrix(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                arr.shape[0],
                arr.shape[1],
                float(lam),
            )
            if rc == 0:
                return out

    from eurogas_quant.risk.curve_var import ewma_scale_matrix

    return ewma_scale_matrix(arr, lam)


def tail_risk_fast(
    pnl: np.ndarray, *, force_numpy: bool = False
) -> tuple[float, float, float, float]:
    """Return ``(var_95, var_99, cvar_975, cvar_95)`` using Rust cdylib when present."""

    arr = np.ascontiguousarray(pnl, dtype=np.float64)
    # Only a 1-D P&L array goes to the kernel; any other shape takes the NumPy path, which
    # refuses it, so both backends answer the same.
    if not force_numpy and arr.ndim == 1:
        lib = _load_rust_lib()
        if lib is not None:
            out = (ctypes.c_double * 4)()
            rc = lib.egn_tail_risk_metrics(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                arr.size,
                out,
            )
            if rc == 0:
                return float(out[0]), float(out[1]), float(out[2]), float(out[3])

    from eurogas_quant.risk.curve_var import tail_risk_metrics

    v95, v99, es975, es95, _ = tail_risk_metrics(arr)
    return v95, v99, es975, es95


def boil_off_delivered_fast(
    loaded_mwh: float,
    daily_bor: float,
    voyage_days: int,
    wait_days: int,
    *,
    extra_voy_bor: float = 0.0,
    force_numpy: bool = False,
) -> tuple[float, float]:
    """Return ``(delivered_mwh, lost_mwh)`` using Rust cdylib when present.

    A rate that is not a finite number is refused by both backends.
    """

    from eurogas_quant.lng.milp_optimizer import (
        _require_finite_boil_off_rates,
        delivered_energy_after_boil_off,
    )

    _require_finite_boil_off_rates(daily_bor, extra_voy_bor)
    if not force_numpy:
        lib = _load_rust_lib()
        if lib is not None:
            delivered = float(
                lib.egn_boil_off_delivered(
                    float(loaded_mwh),
                    float(daily_bor),
                    max(0, int(voyage_days)),
                    max(0, int(wait_days)),
                    float(extra_voy_bor),
                )
            )
            return delivered, float(loaded_mwh) - delivered

    return delivered_energy_after_boil_off(
        loaded_mwh,
        daily_bor,
        voyage_days,
        wait_days,
        extra_voyage_boil_off_rate=extra_voy_bor,
    )


def two_factor_forward_curves_fast(
    f0: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    *,
    short_vol: float,
    long_vol: float,
    mean_reversion: float,
    rho: float,
    dt: float,
    force_numpy: bool = False,
) -> np.ndarray:
    """Evolve ``(n_paths, n_steps, n_steps)`` two-factor forward curves via Rust cdylib or NumPy."""

    f0_arr = np.ascontiguousarray(f0, dtype=np.float64)
    w1_arr = np.ascontiguousarray(w1, dtype=np.float64)
    w2_arr = np.ascontiguousarray(w2, dtype=np.float64)
    if f0_arr.ndim != 1 or w1_arr.ndim != 2 or w2_arr.shape != w1_arr.shape:
        raise ValueError("f0 must be 1D and w1/w2 must be matching 2D arrays")
    n_paths, n_steps = w1_arr.shape
    if f0_arr.shape[0] != n_steps:
        raise ValueError("f0 length must match w1/w2 second dimension")

    if not force_numpy:
        lib = _load_rust_lib()
        if lib is not None and hasattr(lib, "egn_two_factor_forward_curves"):
            out = np.empty((n_paths, n_steps, n_steps), dtype=np.float64)
            rc = lib.egn_two_factor_forward_curves(
                f0_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                w1_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                w2_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                n_paths,
                n_steps,
                float(short_vol),
                float(long_vol),
                float(mean_reversion),
                float(rho),
                float(dt),
            )
            if rc == 0:
                return out

    sqrt_dt = float(np.sqrt(dt))
    curves = np.empty((n_paths, n_steps, n_steps), dtype=np.float64)
    current = np.broadcast_to(f0_arr[None, :], (n_paths, n_steps)).copy()
    curves[:, 0, :] = current
    k_idx = np.arange(n_steps, dtype=np.float64)
    for m in range(1, n_steps):
        tau = np.maximum(0.0, (k_idx[m:] - (m - 1)) * dt)
        sig_s = short_vol * np.exp(-mean_reversion * tau)
        inst_var = sig_s * sig_s + long_vol * long_vol + 2.0 * rho * sig_s * long_vol
        drift = -0.5 * inst_var * dt
        shock = sig_s[None, :] * (w1_arr[:, m : m + 1] * sqrt_dt) + long_vol * (
            w2_arr[:, m : m + 1] * sqrt_dt
        )
        current[:, m:] = current[:, m:] * np.exp(drift[None, :] + shock)
        curves[:, m, :] = current
    return curves


class LsmcMoveTable:
    """A storage LSMC's candidate moves per grid level, flattened once for the native kernel.

    Level ``g`` owns ``offsets[g]:offsets[g + 1]`` of the move arrays: the injected and withdrawn
    volumes and the target's interpolation (``lo``, ``hi``, ``wt``) on the inventory grid.
    """

    def __init__(
        self,
        moves: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    ) -> None:
        counts = [int(inj.size) for inj, *_ in moves]
        self.levels = len(moves)
        offsets = np.concatenate(([0], np.cumsum(counts)))
        self.offsets = np.ascontiguousarray(offsets, dtype=np.uintp)
        self.inj = np.ascontiguousarray(np.concatenate([m[0] for m in moves]), dtype=np.float64)
        self.wdr = np.ascontiguousarray(np.concatenate([m[1] for m in moves]), dtype=np.float64)
        self.lo = np.ascontiguousarray(np.concatenate([m[2] for m in moves]), dtype=np.uintp)
        self.hi = np.ascontiguousarray(np.concatenate([m[3] for m in moves]), dtype=np.uintp)
        self.wt = np.ascontiguousarray(np.concatenate([m[4] for m in moves]), dtype=np.float64)


def lsmc_backward_step_rust(
    spot: np.ndarray,
    regressed: np.ndarray,
    disc_next: np.ndarray,
    table: LsmcMoveTable,
    *,
    c_wd: float,
    c_inj: float,
) -> np.ndarray | None:
    """One storage LSMC backward step in the native kernel, or ``None`` when it is not built.

    The value at every regression path and grid level of the best candidate move (cash plus
    realised discounted continuation), bit-identical to the NumPy loop in
    ``optimization/storage_extrinsic.py::_run_lsmc``, which runs when this returns ``None``.
    """

    lib = _load_rust_lib()
    if lib is None or not hasattr(lib, "egn_lsmc_backward_step"):
        return None
    spot_arr = np.ascontiguousarray(spot, dtype=np.float64)
    reg_arr = np.ascontiguousarray(regressed, dtype=np.float64)
    disc_arr = np.ascontiguousarray(disc_next, dtype=np.float64)
    n_reg = spot_arr.shape[0]
    if reg_arr.shape != (n_reg, table.levels) or disc_arr.shape != reg_arr.shape:
        raise ValueError("regressed and disc_next must be (paths, grid levels)")
    out = np.empty_like(reg_arr)
    dbl = ctypes.POINTER(ctypes.c_double)
    size = ctypes.POINTER(ctypes.c_size_t)
    rc = lib.egn_lsmc_backward_step(
        spot_arr.ctypes.data_as(dbl),
        reg_arr.ctypes.data_as(dbl),
        disc_arr.ctypes.data_as(dbl),
        n_reg,
        table.levels,
        table.offsets.ctypes.data_as(size),
        table.inj.ctypes.data_as(dbl),
        table.wdr.ctypes.data_as(dbl),
        table.lo.ctypes.data_as(size),
        table.hi.ctypes.data_as(size),
        table.wt.ctypes.data_as(dbl),
        float(c_wd),
        float(c_inj),
        out.ctypes.data_as(dbl),
    )
    return out if rc == 0 else None


def lsmc_forward_step_rust(
    cand: np.ndarray,
    spot: np.ndarray,
    continuation: np.ndarray,
    grid: np.ndarray,
    inventory: np.ndarray,
    value: np.ndarray,
    *,
    eta_inj: float,
    eta_wd: float,
    c_wd: float,
    c_inj: float,
    discount: float,
) -> bool:
    """One storage LSMC valuation step in the native kernel; ``False`` when it is not built.

    Updates ``inventory`` and ``value`` (contiguous float64, in place) exactly as the NumPy step
    in ``optimization/storage_extrinsic.py::_run_lsmc`` does, which runs when this is ``False``.
    """

    lib = _load_rust_lib()
    if lib is None or not hasattr(lib, "egn_lsmc_forward_step"):
        return False
    for array in (inventory, value):
        if array.dtype != np.float64 or not array.flags.c_contiguous:
            raise ValueError("inventory and value must be contiguous float64 arrays")
    cand_arr = np.ascontiguousarray(cand, dtype=np.float64)
    spot_arr = np.ascontiguousarray(spot, dtype=np.float64)
    cont_arr = np.ascontiguousarray(continuation, dtype=np.float64)
    grid_arr = np.ascontiguousarray(grid, dtype=np.float64)
    n_val, k = cand_arr.shape
    if cont_arr.shape != (n_val, grid_arr.size) or spot_arr.shape != (n_val,):
        raise ValueError("continuation must be (paths, grid levels) and spot (paths,)")
    dbl = ctypes.POINTER(ctypes.c_double)
    rc = lib.egn_lsmc_forward_step(
        cand_arr.ctypes.data_as(dbl),
        n_val,
        k,
        spot_arr.ctypes.data_as(dbl),
        cont_arr.ctypes.data_as(dbl),
        grid_arr.ctypes.data_as(dbl),
        grid_arr.size,
        float(eta_inj),
        float(eta_wd),
        float(c_wd),
        float(c_inj),
        float(discount),
        inventory.ctypes.data_as(dbl),
        value.ctypes.data_as(dbl),
    )
    return rc == 0
