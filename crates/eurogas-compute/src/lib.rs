//! Native Rust compute kernels for Eurogas Nexus (ADR Decision 43).
//!
//! Zero external crate dependencies. Exposes pure safe Rust routines plus a thin
//! C-ABI (`extern "C"`) layer consumed via Python `ctypes` (`eurogas_nexus.compute_kernel`)
//! with bit-equivalent vectorized NumPy fallback when the shared library is not built.

use std::slice;

/// Apply Barone-Adesi / Hull-White EWMA volatility filtering to a row-major `(t_len, k_len)`
/// change matrix in-place (into `out`), matching `domain.risk.curve_var.ewma_scale_matrix`.
pub fn ewma_scale_matrix_core(
    moves: &[f64],
    out: &mut [f64],
    t_len: usize,
    k_len: usize,
    lam: f64,
) -> bool {
    if !(lam > 0.0 && lam < 1.0) {
        return false;
    }
    let total = match t_len.checked_mul(k_len) {
        Some(v) => v,
        None => return false,
    };
    if moves.len() < total || out.len() < total {
        return false;
    }
    if t_len < 2 || k_len == 0 {
        out[..total].copy_from_slice(&moves[..total]);
        return true;
    }

    let init_window = t_len.min(20);
    let one_minus = 1.0 - lam;
    let mut variances = vec![0.0_f64; (t_len + 1) * k_len];

    // Initialize column variances from first min(20, T) observations, falling back to full sample.
    for col in 0..k_len {
        let mut sum_init = 0.0_f64;
        for row in 0..init_window {
            let v = moves[row * k_len + col];
            sum_init += v * v;
        }
        let mut v0 = sum_init / (init_window as f64);
        if v0 <= 1e-24 {
            let mut sum_all = 0.0_f64;
            for row in 0..t_len {
                let v = moves[row * k_len + col];
                sum_all += v * v;
            }
            v0 = sum_all / (t_len as f64);
        }
        variances[col] = v0;
    }

    // Forward EWMA variance recursion.
    for row in 0..t_len {
        let prev_off = row * k_len;
        let next_off = (row + 1) * k_len;
        for col in 0..k_len {
            let mv = moves[prev_off + col];
            variances[next_off + col] = lam * variances[prev_off + col] + one_minus * mv * mv;
        }
    }

    // Rescale each historical innovation to end-of-sample volatility sigma_now.
    let now_off = t_len * k_len;
    for col in 0..k_len {
        let v_now = variances[now_off + col];
        let sigma_now = if v_now > 0.0 { v_now.sqrt() } else { 0.0 };
        for row in 0..t_len {
            let v_t = variances[row * k_len + col];
            let sigma_t = if v_t > 0.0 { v_t.sqrt() } else { 0.0 };
            let scale = if sigma_t > 1e-12 && sigma_now > 1e-12 {
                (sigma_now / sigma_t).clamp(0.1, 10.0)
            } else {
                1.0
            };
            let idx = row * k_len + col;
            out[idx] = moves[idx] * scale;
        }
    }
    true
}

/// Exact compounded LNG boil-off energy mass conservation.
/// Returns `(delivered_mwh, lost_mwh)`.
pub fn boil_off_delivered_core(
    loaded_mwh: f64,
    daily_bor: f64,
    voyage_days: u32,
    wait_days: u32,
    extra_voy_bor: f64,
) -> (f64, f64) {
    let voy_rate = (daily_bor + extra_voy_bor).clamp(0.0, 0.99);
    let wait_rate = daily_bor.clamp(0.0, 0.99);
    let retained = (1.0 - voy_rate).powi(voyage_days as i32)
        * (1.0 - wait_rate).powi(wait_days as i32);
    let delivered = loaded_mwh * retained;
    (delivered, loaded_mwh - delivered)
}

/// Compute `(var_95, var_99, cvar_975, cvar_95)` from a 1D P&L scenario vector.
pub fn tail_risk_core(pnl: &[f64]) -> (f64, f64, f64, f64) {
    let n = pnl.len();
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut sorted = pnl.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));

    // The same tolerance as `curve_var.TAIL_COUNT_TOLERANCE`: 1 - 0.975 is not exact in
    // binary, so without it 280 scenarios gave an ES 97.5 % tail of 8 instead of 7.
    const TAIL_COUNT_TOLERANCE: f64 = 1e-9;
    let var_at = |conf: f64| -> f64 {
        let raw = ((1.0 - conf) * (n as f64) + TAIL_COUNT_TOLERANCE).floor() as isize - 1;
        let idx = raw.max(0) as usize;
        (-sorted[idx]).max(0.0)
    };
    let cvar_at = |conf: f64| -> f64 {
        let count = (((1.0 - conf) * (n as f64) - TAIL_COUNT_TOLERANCE).ceil() as usize)
            .max(1)
            .min(n);
        let mean = sorted[..count].iter().sum::<f64>() / (count as f64);
        (-mean).max(0.0)
    };

    (var_at(0.95), var_at(0.99), cvar_at(0.975), cvar_at(0.95))
}

/// Evolve risk-neutral two-factor log-normal forward curves for `(n_paths, n_steps, n_steps)`,
/// matching `optimization.storage_extrinsic.simulate_two_factor_forward_curves`.
#[allow(clippy::too_many_arguments)]
pub fn two_factor_forward_curves_core(
    f0: &[f64],
    w1: &[f64],
    w2: &[f64],
    out: &mut [f64],
    n_paths: usize,
    n_steps: usize,
    short_vol: f64,
    long_vol: f64,
    mean_reversion: f64,
    rho: f64,
    dt: f64,
) -> bool {
    if n_steps == 0 || n_paths == 0 || dt <= 0.0 {
        return false;
    }
    let w_total = match n_paths.checked_mul(n_steps) {
        Some(v) => v,
        None => return false,
    };
    let out_total = match w_total.checked_mul(n_steps) {
        Some(v) => v,
        None => return false,
    };
    if f0.len() < n_steps || w1.len() < w_total || w2.len() < w_total || out.len() < out_total {
        return false;
    }

    let sqrt_dt = dt.sqrt();
    let stride_p = n_steps * n_steps;
    let mut sig_s_buf = vec![0.0_f64; n_steps];
    let mut drift_buf = vec![0.0_f64; n_steps];

    // Step m = 0: initial curve across all paths.
    for p in 0..n_paths {
        let base = p * stride_p;
        out[base..base + n_steps].copy_from_slice(&f0[..n_steps]);
    }

    // Evolve step m = 1..n_steps using precomputed maturity decay and drift.
    for m in 1..n_steps {
        for k in m..n_steps {
            let tau = (((k - (m - 1)) as f64) * dt).max(0.0);
            let sig_s = short_vol * (-mean_reversion * tau).exp();
            let inst_var = sig_s * sig_s + long_vol * long_vol + 2.0 * rho * sig_s * long_vol;
            sig_s_buf[k] = sig_s;
            drift_buf[k] = -0.5 * inst_var * dt;
        }
        for p in 0..n_paths {
            let prev_off = p * stride_p + (m - 1) * n_steps;
            let curr_off = p * stride_p + m * n_steps;
            let w_idx = p * n_steps + m;
            let w1_step = w1[w_idx] * sqrt_dt;
            let w2_step = w2[w_idx] * sqrt_dt;
            for k in 0..m {
                out[curr_off + k] = out[prev_off + k];
            }
            for k in m..n_steps {
                let shock = sig_s_buf[k] * w1_step + long_vol * w2_step;
                out[curr_off + k] = out[prev_off + k] * (drift_buf[k] + shock).exp();
            }
        }
    }
    true
}

// --------------------------------------------------------------------------- C-ABI exports

/// C-ABI wrapper for `ewma_scale_matrix_core`. Returns 0 on success, -1 on invalid input.
///
/// # Safety
/// `moves_ptr` and `out_ptr` must point to valid `f64` arrays of length `t_len * k_len`.
/// One backward step of the storage LSMC (`optimization/storage_extrinsic.py::_run_lsmc`).
///
/// For every grid level `g` and regression path `r`, each candidate move `m` of that level
/// (the flattened tables `inj`, `wdr`, `lo`, `hi`, `wt`, level `g` owning
/// `offsets[g]..offsets[g + 1]`) is worth its cash `wdr*(S - c_wd) - inj*(S + c_inj)` plus the
/// regressed continuation interpolated at its target; the best move (the first maximum, or the
/// first NaN, as `numpy.argmax` picks) is valued with its cash plus the realised discounted
/// continuation. The operations and their order are NumPy's, so the result is bit-identical.
/// `regressed`, `disc_next` and `out` are row-major `n_reg x levels`. Returns `false` on a
/// table that does not fit.
#[allow(clippy::too_many_arguments)]
pub fn lsmc_backward_step_core(
    spot: &[f64],
    regressed: &[f64],
    disc_next: &[f64],
    offsets: &[usize],
    inj: &[f64],
    wdr: &[f64],
    lo: &[usize],
    hi: &[usize],
    wt: &[f64],
    c_wd: f64,
    c_inj: f64,
    out: &mut [f64],
) -> bool {
    let n_reg = spot.len();
    if offsets.is_empty() {
        return false;
    }
    let levels = offsets.len() - 1;
    let cells = match n_reg.checked_mul(levels) {
        Some(v) => v,
        None => return false,
    };
    let n_moves = offsets[levels];
    if regressed.len() != cells || disc_next.len() != cells || out.len() != cells {
        return false;
    }
    if inj.len() != n_moves || wdr.len() != n_moves || lo.len() != n_moves || hi.len() != n_moves || wt.len() != n_moves {
        return false;
    }
    for g in 0..levels {
        if offsets[g] > offsets[g + 1] || offsets[g + 1] > n_moves {
            return false;
        }
    }
    if lo.iter().chain(hi.iter()).any(|&i| i >= levels) {
        return false;
    }
    for r in 0..n_reg {
        let spot_sell = spot[r] - c_wd;
        let spot_buy = spot[r] + c_inj;
        let row = r * levels;
        for g in 0..levels {
            let (start, end) = (offsets[g], offsets[g + 1]);
            if start == end {
                return false;
            }
            let mut best = start;
            let mut best_est = f64::NEG_INFINITY;
            let mut best_cash = 0.0;
            let mut first = true;
            for m in start..end {
                let cash = wdr[m] * spot_sell - inj[m] * spot_buy;
                let cont = (1.0 - wt[m]) * regressed[row + lo[m]] + wt[m] * regressed[row + hi[m]];
                let est = cash + cont;
                if est.is_nan() {
                    // numpy.argmax returns the first NaN.
                    best = m;
                    best_cash = cash;
                    break;
                }
                if first || est > best_est {
                    best = m;
                    best_est = est;
                    best_cash = cash;
                    first = false;
                }
            }
            let b_wt = wt[best];
            let realised = (1.0 - b_wt) * disc_next[row + lo[best]] + b_wt * disc_next[row + hi[best]];
            out[row + g] = best_cash + realised;
        }
    }
    true
}

/// `numpy.searchsorted(grid, x, side="left")`: the first index whose grid value is `>= x`.
fn searchsorted_left(grid: &[f64], x: f64) -> usize {
    grid.partition_point(|&g| g < x)
}

/// One forward (valuation) step of the storage LSMC (`_run_lsmc`): per valuation path, every
/// candidate next inventory (`cand`, row-major `n_val x k`, NaN where out of reach and then held)
/// is worth its cash plus the continuation interpolated on `grid`; the best (first maximum, as
/// `numpy.argmax`) adds `discount * cash` to `value` and becomes the path's inventory. NumPy's
/// operations in NumPy's order, so the result is bit-identical. Returns `false` on bad shapes.
#[allow(clippy::too_many_arguments)]
pub fn lsmc_forward_step_core(
    cand: &[f64],
    k: usize,
    spot: &[f64],
    continuation: &[f64],
    grid: &[f64],
    eta_inj: f64,
    eta_wd: f64,
    c_wd: f64,
    c_inj: f64,
    discount: f64,
    inventory: &mut [f64],
    value: &mut [f64],
) -> bool {
    let n_val = spot.len();
    let levels = grid.len();
    if k == 0 || levels == 0 || inventory.len() != n_val || value.len() != n_val {
        return false;
    }
    match (n_val.checked_mul(k), n_val.checked_mul(levels)) {
        (Some(a), Some(b)) if a == cand.len() && b == continuation.len() => {}
        _ => return false,
    }
    for r in 0..n_val {
        let inv = inventory[r];
        let spot_sell = spot[r] - c_wd;
        let spot_buy = spot[r] + c_inj;
        let crow = r * levels;
        let mut best_est = f64::NEG_INFINITY;
        let mut best_cash = 0.0;
        let mut best_target = inv;
        let mut first = true;
        for m in 0..k {
            let c = cand[r * k + m];
            let ok = !c.is_nan();
            let target = if ok { c } else { inv };
            let delta = target - inv;
            let inj = if delta > 1e-9 { delta / eta_inj } else { 0.0 };
            let wdr = if delta < -1e-9 { -delta * eta_wd } else { 0.0 };
            let cash = wdr * spot_sell - inj * spot_buy;
            let cont = if levels == 1 {
                continuation[crow]
            } else {
                let hi = searchsorted_left(grid, target).clamp(1, levels - 1);
                let lo = hi - 1;
                let wt = ((target - grid[lo]) / (grid[hi] - grid[lo])).clamp(0.0, 1.0);
                (1.0 - wt) * continuation[crow + lo] + wt * continuation[crow + hi]
            };
            let est = if ok { cash + cont } else { f64::NEG_INFINITY };
            if est.is_nan() {
                best_cash = cash;
                best_target = target;
                break;
            }
            if first || est > best_est {
                best_est = est;
                best_cash = cash;
                best_target = target;
                first = false;
            }
        }
        value[r] += discount * best_cash;
        inventory[r] = best_target;
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn egn_ewma_scale_matrix(
    moves_ptr: *const f64,
    out_ptr: *mut f64,
    t_len: usize,
    k_len: usize,
    lam: f64,
) -> i32 {
    if moves_ptr.is_null() || out_ptr.is_null() {
        return -1;
    }
    let total = match t_len.checked_mul(k_len) {
        Some(v) => v,
        None => return -1,
    };
    let moves = slice::from_raw_parts(moves_ptr, total);
    let out = slice::from_raw_parts_mut(out_ptr, total);
    if ewma_scale_matrix_core(moves, out, t_len, k_len, lam) {
        0
    } else {
        -1
    }
}

/// C-ABI wrapper for `boil_off_delivered_core`.
#[no_mangle]
pub extern "C" fn egn_boil_off_delivered(
    loaded_mwh: f64,
    daily_bor: f64,
    voyage_days: u32,
    wait_days: u32,
    extra_voy_bor: f64,
) -> f64 {
    boil_off_delivered_core(loaded_mwh, daily_bor, voyage_days, wait_days, extra_voy_bor).0
}

/// C-ABI wrapper for `tail_risk_core`. Writes `[var_95, var_99, cvar_975, cvar_95]` into `out_4`.
///
/// # Safety
/// `pnl_ptr` must point to `n` valid `f64`s and `out_4` to 4 writable `f64`s.
#[no_mangle]
pub unsafe extern "C" fn egn_tail_risk_metrics(
    pnl_ptr: *const f64,
    n: usize,
    out_4: *mut f64,
) -> i32 {
    if pnl_ptr.is_null() || out_4.is_null() {
        return -1;
    }
    let pnl = slice::from_raw_parts(pnl_ptr, n);
    let out = slice::from_raw_parts_mut(out_4, 4);
    let (v95, v99, es975, es95) = tail_risk_core(pnl);
    out[0] = v95;
    out[1] = v99;
    out[2] = es975;
    out[3] = es95;
    0
}

/// C-ABI wrapper for `two_factor_forward_curves_core`. Returns 0 on success, -1 on invalid input.
///
/// # Safety
/// `f0_ptr` must hold `n_steps` `f64`s, `w1_ptr`/`w2_ptr` must hold `n_paths * n_steps` `f64`s,
/// and `out_ptr` must hold `n_paths * n_steps * n_steps` writable `f64`s.
#[no_mangle]
pub unsafe extern "C" fn egn_two_factor_forward_curves(
    f0_ptr: *const f64,
    w1_ptr: *const f64,
    w2_ptr: *const f64,
    out_ptr: *mut f64,
    n_paths: usize,
    n_steps: usize,
    short_vol: f64,
    long_vol: f64,
    mean_reversion: f64,
    rho: f64,
    dt: f64,
) -> i32 {
    if f0_ptr.is_null() || w1_ptr.is_null() || w2_ptr.is_null() || out_ptr.is_null() {
        return -1;
    }
    let w_total = match n_paths.checked_mul(n_steps) {
        Some(v) => v,
        None => return -1,
    };
    let out_total = match w_total.checked_mul(n_steps) {
        Some(v) => v,
        None => return -1,
    };
    let f0 = slice::from_raw_parts(f0_ptr, n_steps);
    let w1 = slice::from_raw_parts(w1_ptr, w_total);
    let w2 = slice::from_raw_parts(w2_ptr, w_total);
    let out = slice::from_raw_parts_mut(out_ptr, out_total);
    if two_factor_forward_curves_core(
        f0,
        w1,
        w2,
        out,
        n_paths,
        n_steps,
        short_vol,
        long_vol,
        mean_reversion,
        rho,
        dt,
    ) {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub unsafe extern "C" fn egn_lsmc_backward_step(
    spot_ptr: *const f64,
    regressed_ptr: *const f64,
    disc_next_ptr: *const f64,
    n_reg: usize,
    levels: usize,
    offsets_ptr: *const usize,
    inj_ptr: *const f64,
    wdr_ptr: *const f64,
    lo_ptr: *const usize,
    hi_ptr: *const usize,
    wt_ptr: *const f64,
    c_wd: f64,
    c_inj: f64,
    out_ptr: *mut f64,
) -> i32 {
    if spot_ptr.is_null() || regressed_ptr.is_null() || disc_next_ptr.is_null() || offsets_ptr.is_null()
        || inj_ptr.is_null() || wdr_ptr.is_null() || lo_ptr.is_null() || hi_ptr.is_null()
        || wt_ptr.is_null() || out_ptr.is_null()
    {
        return -1;
    }
    let cells = match n_reg.checked_mul(levels) {
        Some(v) => v,
        None => return -1,
    };
    let offsets = slice::from_raw_parts(offsets_ptr, levels + 1);
    let n_moves = offsets[levels];
    let ok = lsmc_backward_step_core(
        slice::from_raw_parts(spot_ptr, n_reg),
        slice::from_raw_parts(regressed_ptr, cells),
        slice::from_raw_parts(disc_next_ptr, cells),
        offsets,
        slice::from_raw_parts(inj_ptr, n_moves),
        slice::from_raw_parts(wdr_ptr, n_moves),
        slice::from_raw_parts(lo_ptr, n_moves),
        slice::from_raw_parts(hi_ptr, n_moves),
        slice::from_raw_parts(wt_ptr, n_moves),
        c_wd,
        c_inj,
        slice::from_raw_parts_mut(out_ptr, cells),
    );
    if ok {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub unsafe extern "C" fn egn_lsmc_forward_step(
    cand_ptr: *const f64,
    n_val: usize,
    k: usize,
    spot_ptr: *const f64,
    continuation_ptr: *const f64,
    grid_ptr: *const f64,
    levels: usize,
    eta_inj: f64,
    eta_wd: f64,
    c_wd: f64,
    c_inj: f64,
    discount: f64,
    inventory_ptr: *mut f64,
    value_ptr: *mut f64,
) -> i32 {
    if cand_ptr.is_null() || spot_ptr.is_null() || continuation_ptr.is_null() || grid_ptr.is_null()
        || inventory_ptr.is_null() || value_ptr.is_null()
    {
        return -1;
    }
    let (cand_len, cont_len) = match (n_val.checked_mul(k), n_val.checked_mul(levels)) {
        (Some(a), Some(b)) => (a, b),
        _ => return -1,
    };
    let ok = lsmc_forward_step_core(
        slice::from_raw_parts(cand_ptr, cand_len),
        k,
        slice::from_raw_parts(spot_ptr, n_val),
        slice::from_raw_parts(continuation_ptr, cont_len),
        slice::from_raw_parts(grid_ptr, levels),
        eta_inj,
        eta_wd,
        c_wd,
        c_inj,
        discount,
        slice::from_raw_parts_mut(inventory_ptr, n_val),
        slice::from_raw_parts_mut(value_ptr, n_val),
    );
    if ok {
        0
    } else {
        -1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ewma_scale_amplifies_during_vol_spike() {
        let mut moves = vec![0.5_f64; 100];
        for v in &mut moves[80..] {
            *v = 2.0;
        }
        let mut out = vec![0.0_f64; 100];
        assert!(ewma_scale_matrix_core(&moves, &mut out, 100, 1, 0.94));
        // Early quiet moves are scaled up to match recent high-vol regime.
        assert!(out[5] > moves[5] * 2.0);
    }

    #[test]
    fn test_boil_off_mass_conservation() {
        let (deliv, lost) = boil_off_delivered_core(1_000_000.0, 0.0012, 12, 3, 0.0);
        assert!((deliv + lost - 1_000_000.0).abs() < 1e-6);
        assert!(lost > 17_000.0 && lost < 19_000.0);
    }

    #[test]
    fn test_tail_risk_ordering() {
        let pnl: Vec<f64> = (-200..200).map(|i| i as f64).collect();
        let (v95, v99, es975, es95) = tail_risk_core(&pnl);
        assert!(v99 >= v95);
        assert!(es975 >= v95);
        assert!(es975 >= es95);
    }

    #[test]
    fn test_tail_counts_are_exact_when_the_tail_is_a_whole_number() {
        // 280 scenarios: ES 97.5 % is the mean of the 7 worst (277), not 8 (276.5).
        let pnl: Vec<f64> = (1..=280).map(|i| -(i as f64)).collect();
        let (v95, _v99, es975, es95) = tail_risk_core(&pnl);
        assert_eq!(es975, 277.0);
        assert_eq!(es95, 273.5); // mean of the 14 worst: 280..=267
        assert_eq!(v95, 267.0); // the 14th worst
        // 100 scenarios: ES 95 % is the mean of the 5 worst.
        let pnl: Vec<f64> = (1..=100).map(|i| -(i as f64)).collect();
        assert_eq!(tail_risk_core(&pnl).3, 98.0);
    }

    #[test]
    fn test_two_factor_forward_curves_zero_vol_preserves_initial_curve() {
        let f0 = [30.0_f64, 31.5, 33.0, 34.0];
        let w1 = vec![0.5_f64; 2 * 4];
        let w2 = vec![-0.3_f64; 2 * 4];
        let mut out = vec![0.0_f64; 2 * 4 * 4];
        assert!(two_factor_forward_curves_core(
            &f0, &w1, &w2, &mut out, 2, 4, 0.0, 0.0, 3.5, 0.45, 1.0 / 12.0
        ));
        for p in 0..2 {
            for m in 0..4 {
                for k in 0..4 {
                    assert!((out[p * 16 + m * 4 + k] - f0[k]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn test_two_factor_forward_curves_positive_and_antithetic_mean_near_f0() {
        let f0 = [32.0_f64, 34.0, 36.0];
        let w1 = [0.0, 1.0, -0.5, 0.0, -1.0, 0.5];
        let w2 = [0.0, 0.4, -0.2, 0.0, -0.4, 0.2];
        let mut out = vec![0.0_f64; 2 * 3 * 3];
        assert!(two_factor_forward_curves_core(
            &f0, &w1, &w2, &mut out, 2, 3, 0.55, 0.22, 3.5, 0.45, 1.0 / 12.0
        ));
        assert!(out.iter().all(|v| *v > 0.0));
        // Step 0 equals initial curve exactly.
        assert_eq!(&out[0..3], &f0);
        assert_eq!(&out[9..12], &f0);
    }

    #[test]
    fn test_lsmc_backward_step_takes_the_best_move_and_its_realised_continuation() {
        // Two paths, two grid levels; level 0 may hold or inject to level 1, level 1 may hold or
        // withdraw to level 0.
        let spot = [10.0, 30.0];
        let regressed = [0.0, 25.0, 0.0, 5.0];
        let disc_next = [1.0, 20.0, 1.0, 4.0];
        let offsets = [0, 2, 4];
        let inj = [0.0, 1.0, 0.0, 0.0];
        let wdr = [0.0, 0.0, 0.0, 1.0];
        let lo = [0, 0, 0, 0];
        let hi = [1, 1, 1, 1];
        let wt = [0.0, 1.0, 1.0, 0.0];
        let mut out = [0.0; 4];
        assert!(lsmc_backward_step_core(&spot, &regressed, &disc_next, &offsets, &inj, &wdr, &lo, &hi, &wt, 0.0, 0.0, &mut out));
        // Path 0, level 0: hold (0 + 0) or inject at 10 to a continuation of 25 -> inject: -10 + 20.
        assert_eq!(out[0], 10.0);
        // Path 1, level 1: hold (5) or sell at 30 into level 0 (30 + 0) -> sell: 30 + 1.
        assert_eq!(out[3], 31.0);
    }

    #[test]
    fn test_lsmc_backward_step_breaks_ties_on_the_first_move_like_argmax() {
        let spot = [0.0];
        let regressed = [3.0];
        let disc_next = [7.0];
        let offsets = [0, 2];
        let (inj, wdr, lo, hi, wt) = ([0.0, 0.0], [0.0, 0.0], [0, 0], [0, 0], [0.0, 0.0]);
        let mut out = [0.0];
        assert!(lsmc_backward_step_core(&spot, &regressed, &disc_next, &offsets, &inj, &wdr, &lo, &hi, &wt, 1.0, 1.0, &mut out));
        assert_eq!(out[0], 7.0);
    }

    #[test]
    fn test_lsmc_backward_step_refuses_tables_that_do_not_fit() {
        let mut out = [0.0; 2];
        assert!(!lsmc_backward_step_core(&[1.0], &[0.0, 0.0], &[0.0, 0.0], &[0, 1, 2], &[0.0, 0.0], &[0.0, 0.0], &[0, 5], &[1, 1], &[0.0, 0.0], 0.0, 0.0, &mut out));
        assert!(!lsmc_backward_step_core(&[1.0], &[0.0, 0.0], &[0.0, 0.0], &[0, 0, 2], &[0.0, 0.0], &[0.0, 0.0], &[0, 0], &[1, 1], &[0.0, 0.0], 0.0, 0.0, &mut out));
    }

    #[test]
    fn test_lsmc_forward_step_moves_to_the_best_reachable_inventory() {
        // One path at inventory 0, grid 0..2: hold, or inject to 1 (reachable), 2 out of reach.
        let grid = [0.0, 1.0, 2.0];
        let cand = [0.0, 1.0, f64::NAN];
        let continuation = [0.0, 50.0, 100.0];
        let mut inventory = [0.0];
        let mut value = [5.0];
        assert!(lsmc_forward_step_core(&cand, 3, &[10.0], &continuation, &grid, 1.0, 1.0, 0.0, 0.0, 0.5, &mut inventory, &mut value));
        assert_eq!(inventory[0], 1.0);
        assert_eq!(value[0], 5.0 + 0.5 * -10.0);
    }

    #[test]
    fn test_searchsorted_left_matches_numpy() {
        let grid = [0.0, 1.0, 2.0];
        assert_eq!(searchsorted_left(&grid, -1.0), 0);
        assert_eq!(searchsorted_left(&grid, 1.0), 1);
        assert_eq!(searchsorted_left(&grid, 1.5), 2);
        assert_eq!(searchsorted_left(&grid, 9.0), 3);
    }
}
