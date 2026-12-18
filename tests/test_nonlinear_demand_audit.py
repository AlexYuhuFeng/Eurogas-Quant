"""Residual power load is unknown, never the whole load, when wind or solar is missing."""

from datetime import date, timedelta

import pytest

from eurogas_quant.research.nonlinear_demand import (
    NonlinearDemandObservation,
    fit_nonlinear_demand_model,
    predict_nonlinear_demand,
)


def _obs(day: date, *, wind: float | None = 10.0, solar: float | None = 2.0):
    return NonlinearDemandObservation(
        gas_day=day,
        demand_mwh=1000.0,
        temperature_c=5.0,
        power_load_gw=50.0,
        wind_gw=wind,
        solar_gw=solar,
    )


def test_missing_wind_is_not_a_calm_day() -> None:
    day = date(2026, 1, 5)
    assert _obs(day).residual_load_gw == 38.0
    assert _obs(day, wind=None).residual_load_gw is None  # was 48.0
    assert _obs(day, solar=None).residual_load_gw is None  # was 40.0


def test_prediction_refuses_missing_renewables_for_a_residual_load_model() -> None:
    start = date(2025, 11, 1)
    observations = [
        NonlinearDemandObservation(
            gas_day=start + timedelta(days=i),
            demand_mwh=1000.0 + 20.0 * i % 300,
            temperature_c=10.0 - (i % 15),
            power_load_gw=50.0 + i % 7,
            wind_gw=5.0 + i % 11,
            solar_gw=1.0 + i % 3,
        )
        for i in range(40)
    ]
    model = fit_nonlinear_demand_model(observations)
    assert model.uses_residual_load
    with pytest.raises(ValueError, match="wind_gw"):
        predict_nonlinear_demand(
            model, gas_day=date(2026, 1, 5), temperature_c=0.0, power_load_gw=60.0
        )
