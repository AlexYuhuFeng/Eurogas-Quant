"""The nonlinear demand model on data it was not built for, scored out of sample.

``test_nonlinear_weather_demand_beats_linear_hdd_on_cold_snap_and_dunkelflaute`` draws its data
from the model's own hinge form (knots 18, 5 and 0 °C), so beating the linear baseline there is
guaranteed (desk review 2026-12-03, section 1.5 and test 10). Here the generator has another
form: heating starts at 15 °C, not 18, and the cold response steepens smoothly
(exponentially below 3 °C) instead of at the model's knots; temperatures carry autocorrelated
weather noise and demand carries Gaussian noise. A third case is the baseline's own form
(linear in HDD 18), where extra hinges can only overfit.

Each case fits on the first gas year (2024-10-01 to 2025-09-30) and is scored on the second,
which neither model saw. The baseline is the frozen linear-HDD design (HDD 18, CDD 22, annual
sine and cosine, weekend, holiday) fitted by unpenalised least squares on the same year: its
best case. The assertion is only "no worse": the nonlinear model's out-of-sample MAE and RMSE
are at most ``TOLERANCE`` (2 %) above the baseline's. Measured on 2026-12-03 with these seeds:
nonlinear/linear MAE ratio 0.73 to 0.79 on the exponential case, 0.88 to 0.89 on the linear
knot-15 case and 1.001 to 1.008 on the baseline's own form.

The shipped public series cannot be used for this offline: ``reference_data/nwe_hdd_eurostat.json``
holds monthly HDD sums (no daily temperature) and no ENTSOG demand series is in the repository.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pytest

from eurogas_quant.research.nonlinear_demand import (
    NonlinearDemandObservation,
    fit_nonlinear_demand_model,
    predict_nonlinear_demand,
)

#: The nonlinear model may be at most this much worse than the linear baseline (relative).
TOLERANCE = 0.02

_START = date(2024, 10, 1)
_TRAIN_DAYS = 365
_TEST_DAYS = 365


def _heating_mwh(kind: str, temperature_c: float) -> float:
    if kind == "baseline_form":
        return 6_000.0 * max(0.0, 18.0 - temperature_c)
    heating = 6_000.0 * max(0.0, 15.0 - temperature_c)
    if kind == "knot15_exponential_cold":
        heating += 4_000.0 * (math.exp(max(0.0, 3.0 - temperature_c) / 4.0) - 1.0)
    return heating


def _observations(kind: str, seed: int) -> list[NonlinearDemandObservation]:
    rng = np.random.default_rng(seed)
    weather = 0.0
    out = []
    for i in range(_TRAIN_DAYS + _TEST_DAYS):
        day = _START + timedelta(days=i)
        weather = 0.7 * weather + float(rng.normal(0.0, 2.5))  # AR(1) weather anomaly
        seasonal = 10.0 + 9.0 * math.cos(2.0 * math.pi * (i - 108) / 365.25)  # coldest mid-Jan
        temperature = float(np.clip(seasonal + weather, -20.0, 35.0))
        demand = (
            150_000.0
            + _heating_mwh(kind, temperature)
            - (12_000.0 if day.weekday() >= 5 else 0.0)
            + float(rng.normal(0.0, 4_000.0))
        )
        out.append(
            NonlinearDemandObservation(
                gas_day=day, demand_mwh=max(1_000.0, demand), temperature_c=temperature
            )
        )
    return out


def _linear_hdd_design(obs: NonlinearDemandObservation) -> list[float]:
    angle = 2.0 * math.pi * obs.gas_day.timetuple().tm_yday / 365.25
    return [
        1.0,
        max(0.0, 18.0 - obs.temperature_c),
        max(0.0, obs.temperature_c - 22.0),
        math.sin(angle),
        math.cos(angle),
        1.0 if obs.gas_day.weekday() >= 5 else 0.0,
        1.0 if obs.is_holiday else 0.0,
    ]


@pytest.mark.parametrize("seed", [0, 3, 6])
@pytest.mark.parametrize("kind", ["knot15_exponential_cold", "knot15_linear", "baseline_form"])
def test_nonlinear_demand_is_no_worse_than_linear_hdd_out_of_sample(kind: str, seed: int) -> None:
    observations = _observations(kind, seed)
    train, test = observations[:_TRAIN_DAYS], observations[_TRAIN_DAYS:]
    assert test[0].gas_day == date(2025, 10, 1)
    assert min(o.temperature_c for o in observations) < 0.0  # the cold tail is exercised

    model = fit_nonlinear_demand_model(train)
    nonlinear = np.asarray(
        [
            predict_nonlinear_demand(
                model, gas_day=o.gas_day, temperature_c=o.temperature_c
            ).predicted_demand_mwh
            for o in test
        ]
    )

    coef, *_ = np.linalg.lstsq(
        np.asarray([_linear_hdd_design(o) for o in train]),
        np.asarray([o.demand_mwh for o in train]),
        rcond=None,
    )
    linear = np.asarray([_linear_hdd_design(o) for o in test]) @ coef

    actual = np.asarray([o.demand_mwh for o in test])
    nonlinear_err, linear_err = actual - nonlinear, actual - linear
    nonlinear_mae, linear_mae = np.mean(np.abs(nonlinear_err)), np.mean(np.abs(linear_err))
    nonlinear_rmse = np.sqrt(np.mean(nonlinear_err**2))
    linear_rmse = np.sqrt(np.mean(linear_err**2))

    assert nonlinear_mae <= linear_mae * (1.0 + TOLERANCE), (nonlinear_mae, linear_mae)
    assert nonlinear_rmse <= linear_rmse * (1.0 + TOLERANCE), (nonlinear_rmse, linear_rmse)
