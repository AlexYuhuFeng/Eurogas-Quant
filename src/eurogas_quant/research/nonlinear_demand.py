r"""Nonlinear regional gas demand model: piecewise-linear heating splines + residual power load.

Extends linear HDD modeling (frozen ``weather-calendar-ridge/v1`` in ``weather_demand.py``,
left unchanged) with two physical regimes observed across European gas grids (THE, TTF,
NBP, PEG, PSV):

1. **Piecewise-Linear Heating-Regime Hinges (Splines)**:
   - Mild heating: :math:`\\max(0, 18 - T)`
   - Cold-snap steepening (residential boiler / industrial fuel-switch kink):
     :math:`\\max(0, 5 - T)`
   - Deep-freeze kink (heat-pump COP collapse & peaking surge): :math:`\\max(0, 0 - T)`
   - Summer cooling: :math:`\\max(0, T - 22)`
2. **Wind/Solar Residual Power Load (Dunkelflaute Gas-for-Power)**:
   :math:`\\text{ResidualLoad}_t = \\max(0, \\text{PowerLoad}_t - \\text{Wind}_t - \\text{Solar}_t)`
   captures CCGT/OCGT gas burn surges during low-wind/low-solar episodes independently of
   ambient temperature.

Pure domain analytics: no DB, no HTTP. Fitted via standardized Ridge regression with
expanding-window out-of-sample cross-validation against the linear HDD baseline.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np

NONLINEAR_DEMAND_METHOD_VERSION = "nonlinear-hdd-spline-residual-load-ridge/v1"
DEFAULT_MILD_KNOT_C = 18.0
DEFAULT_COLD_KNOT_C = 5.0
DEFAULT_FREEZE_KNOT_C = 0.0
DEFAULT_COOLING_KNOT_C = 22.0


@dataclass(frozen=True)
class NonlinearDemandObservation:
    """One gas-day observation of demand, temperature, and optional power-sector residual load."""

    gas_day: date
    demand_mwh: float
    temperature_c: float
    power_load_gw: float | None = None
    wind_gw: float | None = None
    solar_gw: float | None = None
    is_holiday: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.demand_mwh) or self.demand_mwh <= 0.0:
            raise ValueError("demand_mwh must be finite and positive")
        if not math.isfinite(self.temperature_c) or not (-60.0 <= self.temperature_c <= 60.0):
            raise ValueError("temperature_c out of plausible range [-60, 60]")
        for name, val in (
            ("power_load_gw", self.power_load_gw),
            ("wind_gw", self.wind_gw),
            ("solar_gw", self.solar_gw),
        ):
            if val is not None and (not math.isfinite(val) or val < 0.0):
                raise ValueError(f"{name} must be finite and non-negative")

    @property
    def residual_load_gw(self) -> float | None:
        """Power load less wind and solar, or ``None`` unless all three are known.

        A missing wind or solar figure used to count as zero, so the residual load (and the
        gas burn the model reads from it) came out as the whole power load: an unknown
        renewable output is not a calm, dark day.
        """

        if self.power_load_gw is None or self.wind_gw is None or self.solar_gw is None:
            return None
        return max(0.0, self.power_load_gw - self.wind_gw - self.solar_gw)


@dataclass(frozen=True)
class FittedNonlinearDemandModel:
    """Fitted standardized Ridge model with OOS validation and physical regime slopes."""

    feature_names: tuple[str, ...]
    intercept_mwh: float
    coefficients: tuple[float, ...]
    uses_residual_load: bool
    ridge_alpha: float
    mild_knot_c: float
    cold_knot_c: float
    freeze_knot_c: float
    cooling_knot_c: float
    # Physical marginal sensitivities (MWh per 1 degC colder in each regime, or per +1 GW residual).
    mild_heating_slope_mwh_per_c: float
    cold_snap_slope_mwh_per_c: float
    deep_freeze_slope_mwh_per_c: float
    residual_load_sensitivity_mwh_per_gw: float | None
    # Expanding-window OOS validation metrics vs linear HDD baseline.
    oos_folds: int
    baseline_oos_mae: float
    nonlinear_oos_mae: float
    mae_improvement_pct: float
    baseline_oos_rmse: float
    nonlinear_oos_rmse: float
    rmse_improvement_pct: float
    oos_r2: float
    residual_p05_mwh: float
    residual_p95_mwh: float
    method_version: str = NONLINEAR_DEMAND_METHOD_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "method_version": self.method_version,
            "uses_residual_load": self.uses_residual_load,
            "ridge_alpha": self.ridge_alpha,
            "knots_c": {
                "mild": self.mild_knot_c,
                "cold": self.cold_knot_c,
                "freeze": self.freeze_knot_c,
                "cooling": self.cooling_knot_c,
            },
            "intercept_mwh": round(self.intercept_mwh, 2),
            "coefficients": {
                name: round(val, 4)
                for name, val in zip(self.feature_names, self.coefficients, strict=True)
            },
            "physical_sensitivities": {
                "mild_heating_slope_mwh_per_c": round(self.mild_heating_slope_mwh_per_c, 2),
                "cold_snap_slope_mwh_per_c": round(self.cold_snap_slope_mwh_per_c, 2),
                "deep_freeze_slope_mwh_per_c": round(self.deep_freeze_slope_mwh_per_c, 2),
                "residual_load_sensitivity_mwh_per_gw": (
                    None
                    if self.residual_load_sensitivity_mwh_per_gw is None
                    else round(self.residual_load_sensitivity_mwh_per_gw, 2)
                ),
            },
            "oos_validation": {
                "folds": self.oos_folds,
                "baseline_oos_mae": round(self.baseline_oos_mae, 2),
                "nonlinear_oos_mae": round(self.nonlinear_oos_mae, 2),
                "mae_improvement_pct": round(self.mae_improvement_pct, 2),
                "baseline_oos_rmse": round(self.baseline_oos_rmse, 2),
                "nonlinear_oos_rmse": round(self.nonlinear_oos_rmse, 2),
                "rmse_improvement_pct": round(self.rmse_improvement_pct, 2),
                "oos_r2": round(self.oos_r2, 4),
            },
        }


@dataclass(frozen=True)
class NonlinearDemandPrediction:
    """Point demand forecast with empirical OOS 90% central interval."""

    gas_day: date
    predicted_demand_mwh: float
    interval_low_p05_mwh: float
    interval_high_p95_mwh: float
    active_regime: str  # "deep_freeze", "cold_snap", "mild_heating", "shoulder", "cooling"

    def as_dict(self) -> dict[str, Any]:
        return {
            "gas_day": self.gas_day.isoformat(),
            "predicted_demand_mwh": round(self.predicted_demand_mwh, 2),
            "interval_low_p05_mwh": round(self.interval_low_p05_mwh, 2),
            "interval_high_p95_mwh": round(self.interval_high_p95_mwh, 2),
            "active_regime": self.active_regime,
        }


def _design_row(
    obs: NonlinearDemandObservation,
    *,
    include_nonlinear: bool,
    include_residual_load: bool,
    mild_knot_c: float,
    cold_knot_c: float,
    freeze_knot_c: float,
    cooling_knot_c: float,
) -> list[float]:
    doy = obs.gas_day.timetuple().tm_yday
    angle = 2.0 * math.pi * doy / 365.25
    is_weekend = 1.0 if obs.gas_day.weekday() >= 5 else 0.0
    is_holiday = 1.0 if obs.is_holiday else 0.0

    hdd_mild = max(0.0, mild_knot_c - obs.temperature_c)
    cdd = max(0.0, obs.temperature_c - cooling_knot_c)

    row = [hdd_mild, cdd, math.sin(angle), math.cos(angle), is_weekend, is_holiday]
    if include_nonlinear:
        hdd_cold = max(0.0, cold_knot_c - obs.temperature_c)
        hdd_freeze = max(0.0, freeze_knot_c - obs.temperature_c)
        row.extend([hdd_cold, hdd_freeze])
        if include_residual_load:
            row.append(obs.residual_load_gw or 0.0)
    return row


def _fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    """Fit Ridge regression with unpenalized intercept on standardized predictors."""

    x_mean = np.mean(x, axis=0)
    x_std = np.std(x, axis=0)
    active = x_std > 1e-12
    x_norm = np.where(
        active[None, :],
        (x - x_mean[None, :]) / np.where(active, x_std, 1.0)[None, :],
        0.0,
    )
    y_mean = float(np.mean(y))
    y_centered = y - y_mean

    p = x.shape[1]
    gram = x_norm.T @ x_norm + alpha * np.eye(p, dtype=np.float64)
    rhs = x_norm.T @ y_centered
    beta_norm = np.linalg.solve(gram, rhs)

    beta = np.where(active, beta_norm / np.where(active, x_std, 1.0), 0.0)
    intercept = y_mean - float(np.dot(x_mean, beta))
    return intercept, beta


def fit_nonlinear_demand_model(
    observations: Sequence[NonlinearDemandObservation],
    *,
    ridge_alpha: float = 1.0,
    min_train_rows: int = 30,
    mild_knot_c: float = DEFAULT_MILD_KNOT_C,
    cold_knot_c: float = DEFAULT_COLD_KNOT_C,
    freeze_knot_c: float = DEFAULT_FREEZE_KNOT_C,
    cooling_knot_c: float = DEFAULT_COOLING_KNOT_C,
) -> FittedNonlinearDemandModel:
    """Fit nonlinear heating-spline + residual-load model and benchmark OOS against linear HDD."""

    if ridge_alpha < 0.0:
        raise ValueError("ridge_alpha must be non-negative")
    ordered = sorted(observations, key=lambda o: o.gas_day)
    n = len(ordered)
    if n < min_train_rows + 5:
        raise ValueError(
            f"Need at least {min_train_rows + 5} daily observations for expanding OOS "
            f"validation, got {n}"
        )

    uses_residual = all(obs.residual_load_gw is not None for obs in ordered)
    feature_names = [
        "hdd_mild",
        "cdd",
        "cal_sin_annual",
        "cal_cos_annual",
        "is_weekend",
        "is_holiday",
        "hdd_cold_kink",
        "hdd_freeze_kink",
    ]
    if uses_residual:
        feature_names.append("residual_load_gw")

    x_base = np.asarray(
        [
            _design_row(
                obs,
                include_nonlinear=False,
                include_residual_load=False,
                mild_knot_c=mild_knot_c,
                cold_knot_c=cold_knot_c,
                freeze_knot_c=freeze_knot_c,
                cooling_knot_c=cooling_knot_c,
            )
            for obs in ordered
        ],
        dtype=np.float64,
    )
    x_nl = np.asarray(
        [
            _design_row(
                obs,
                include_nonlinear=True,
                include_residual_load=uses_residual,
                mild_knot_c=mild_knot_c,
                cold_knot_c=cold_knot_c,
                freeze_knot_c=freeze_knot_c,
                cooling_knot_c=cooling_knot_c,
            )
            for obs in ordered
        ],
        dtype=np.float64,
    )
    y = np.asarray([obs.demand_mwh for obs in ordered], dtype=np.float64)

    # Expanding-window walk-forward OOS evaluation (strict point-in-time ordering).
    base_errs: list[float] = []
    nl_errs: list[float] = []
    oos_actuals: list[float] = []

    for split in range(min_train_rows, n):
        b_int, b_coef = _fit_ridge(x_base[:split], y[:split], ridge_alpha)
        n_int, n_coef = _fit_ridge(x_nl[:split], y[:split], ridge_alpha)

        pred_b = b_int + float(np.dot(x_base[split], b_coef))
        pred_n = n_int + float(np.dot(x_nl[split], n_coef))

        base_errs.append(float(y[split] - pred_b))
        nl_errs.append(float(y[split] - pred_n))
        oos_actuals.append(float(y[split]))

    base_arr = np.asarray(base_errs, dtype=np.float64)
    nl_arr = np.asarray(nl_errs, dtype=np.float64)
    act_arr = np.asarray(oos_actuals, dtype=np.float64)

    base_mae = float(np.mean(np.abs(base_arr)))
    nl_mae = float(np.mean(np.abs(nl_arr)))
    mae_imp = (100.0 * (base_mae - nl_mae) / base_mae) if base_mae > 1e-9 else 0.0

    base_rmse = float(np.sqrt(np.mean(base_arr**2)))
    nl_rmse = float(np.sqrt(np.mean(nl_arr**2)))
    rmse_imp = (100.0 * (base_rmse - nl_rmse) / base_rmse) if base_rmse > 1e-9 else 0.0

    ss_tot = float(np.sum((act_arr - np.mean(act_arr)) ** 2))
    ss_res = float(np.sum(nl_arr**2))
    oos_r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-9 else 0.0

    p05, p95 = np.percentile(nl_arr, [5.0, 95.0])

    # Final full-sample fit for forward prediction.
    full_int, full_coef = _fit_ridge(x_nl, y, ridge_alpha)
    coef_map = dict(zip(feature_names, full_coef.tolist(), strict=True))

    mild_slope = coef_map["hdd_mild"]
    cold_slope = mild_slope + coef_map["hdd_cold_kink"]
    freeze_slope = cold_slope + coef_map["hdd_freeze_kink"]
    res_sens = coef_map.get("residual_load_gw")

    return FittedNonlinearDemandModel(
        feature_names=tuple(feature_names),
        intercept_mwh=full_int,
        coefficients=tuple(float(v) for v in full_coef),
        uses_residual_load=uses_residual,
        ridge_alpha=ridge_alpha,
        mild_knot_c=mild_knot_c,
        cold_knot_c=cold_knot_c,
        freeze_knot_c=freeze_knot_c,
        cooling_knot_c=cooling_knot_c,
        mild_heating_slope_mwh_per_c=mild_slope,
        cold_snap_slope_mwh_per_c=cold_slope,
        deep_freeze_slope_mwh_per_c=freeze_slope,
        residual_load_sensitivity_mwh_per_gw=res_sens,
        oos_folds=len(nl_errs),
        baseline_oos_mae=base_mae,
        nonlinear_oos_mae=nl_mae,
        mae_improvement_pct=mae_imp,
        baseline_oos_rmse=base_rmse,
        nonlinear_oos_rmse=nl_rmse,
        rmse_improvement_pct=rmse_imp,
        oos_r2=oos_r2,
        residual_p05_mwh=float(p05),
        residual_p95_mwh=float(p95),
    )


def predict_nonlinear_demand(
    model: FittedNonlinearDemandModel,
    *,
    gas_day: date,
    temperature_c: float,
    power_load_gw: float | None = None,
    wind_gw: float | None = None,
    solar_gw: float | None = None,
    is_holiday: bool = False,
) -> NonlinearDemandPrediction:
    """Predict native regional gas demand and 90% OOS empirical interval for one gas day."""

    if model.uses_residual_load and (power_load_gw is None or wind_gw is None or solar_gw is None):
        raise ValueError(
            "power_load_gw, wind_gw and solar_gw are required because this model uses "
            "residual power load"
        )
    probe = NonlinearDemandObservation(
        gas_day=gas_day,
        demand_mwh=1.0,
        temperature_c=temperature_c,
        power_load_gw=power_load_gw,
        wind_gw=wind_gw,
        solar_gw=solar_gw,
        is_holiday=is_holiday,
    )
    vec = np.asarray(
        _design_row(
            probe,
            include_nonlinear=True,
            include_residual_load=model.uses_residual_load,
            mild_knot_c=model.mild_knot_c,
            cold_knot_c=model.cold_knot_c,
            freeze_knot_c=model.freeze_knot_c,
            cooling_knot_c=model.cooling_knot_c,
        ),
        dtype=np.float64,
    )
    coef_arr = np.asarray(model.coefficients, dtype=np.float64)
    pred = model.intercept_mwh + float(np.dot(vec, coef_arr))
    if temperature_c < model.freeze_knot_c:
        regime = "deep_freeze"
    elif temperature_c < model.cold_knot_c:
        regime = "cold_snap"
    elif temperature_c < model.mild_knot_c:
        regime = "mild_heating"
    elif temperature_c > model.cooling_knot_c:
        regime = "cooling"
    else:
        regime = "shoulder"

    return NonlinearDemandPrediction(
        gas_day=gas_day,
        predicted_demand_mwh=max(0.0, pred),
        interval_low_p05_mwh=max(0.0, pred + model.residual_p05_mwh),
        interval_high_p95_mwh=max(0.0, pred + model.residual_p95_mwh),
        active_regime=regime,
    )
