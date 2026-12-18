"""EUROGAS_NEXUS_NUMERIC_THREADS: one setting for BLAS, OpenMP and HiGHS threads.

Desk review 2026-12-03 (section 0, section 8 test 13): multithreaded NumPy BLAS stalled a risk
read under load on a 4-core PC and nothing capped it. The setting's parsing and the HiGHS
thread count live here (``eurogas_quant.core.numeric_threads``); the package-import cap is
tested in Eurogas Nexus, whose package init applies it.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from eurogas_quant.core.numeric_threads import (
    DEFAULT_NUMERIC_THREADS,
    LIBRARY_THREAD_VARIABLES,
    NUMERIC_THREADS_ENV,
    apply_numeric_thread_limits,
    numeric_threads,
    parse_numeric_threads,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("raw", "expected"), [(None, 1), ("", 1), ("  ", 1), ("1", 1), ("4", 4), (" 2 ", 2)]
)
def test_the_setting_parses_whole_numbers_and_defaults_to_one(
    raw: str | None, expected: int
) -> None:
    assert DEFAULT_NUMERIC_THREADS == 1
    assert parse_numeric_threads(raw) == expected


@pytest.mark.parametrize("raw", ["0", "-1", "abc", "1.5", "two", "1e2"])
def test_an_invalid_setting_is_refused_by_the_parser(raw: str) -> None:
    with pytest.raises(ValueError, match=NUMERIC_THREADS_ENV):
        parse_numeric_threads(raw)


def test_an_invalid_setting_falls_back_to_one_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # It never stops a process (it runs at package import); the warning names the value.
    with caplog.at_level(logging.WARNING, logger="eurogas_quant.core.numeric_threads"):
        assert numeric_threads({NUMERIC_THREADS_ENV: "zero-threads"}) == 1
    assert "zero-threads" in caplog.text


def test_the_setting_fills_every_library_variable_and_an_explicit_one_wins() -> None:
    environ = {NUMERIC_THREADS_ENV: "3", "OPENBLAS_NUM_THREADS": "2"}
    applied = apply_numeric_thread_limits(environ)

    assert environ["OPENBLAS_NUM_THREADS"] == "2"
    assert "OPENBLAS_NUM_THREADS" not in applied
    for name in LIBRARY_THREAD_VARIABLES:
        if name != "OPENBLAS_NUM_THREADS":
            assert environ[name] == "3" == applied[name], name
    assert set(LIBRARY_THREAD_VARIABLES) >= {
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    }


def test_a_blank_library_variable_counts_as_unset() -> None:
    """The env-file templates leave the library variables blank; a blank OPENBLAS_NUM_THREADS
    means one thread per core to OpenBLAS, so the setting must still fill it."""

    environ = {NUMERIC_THREADS_ENV: "2", "OPENBLAS_NUM_THREADS": "", "OMP_NUM_THREADS": "  "}
    applied = apply_numeric_thread_limits(environ)
    assert environ["OPENBLAS_NUM_THREADS"] == "2" == applied["OPENBLAS_NUM_THREADS"]
    assert environ["OMP_NUM_THREADS"] == "2" == applied["OMP_NUM_THREADS"]


def _clean_env(**extra: str) -> dict[str, str]:
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in LIBRARY_THREAD_VARIABLES and name != NUMERIC_THREADS_ENV
    }
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src")])
    env.update(extra)
    return env


def _run(code: str, **extra: str) -> dict:
    completed = subprocess.run(
        [sys.executable, "-c", code],
        env=_clean_env(**extra),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_highs_runs_on_the_configured_thread_count() -> None:
    report = _run(
        """
import json, highspy
from eurogas_quant.core.numeric_threads import highs_threads
threads = highs_threads()
statuses = []
for option in (threads, None):
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    if option is not None:
        h.setOptionValue("threads", option)
    h.addCols(1, [1.0], [0.0], [1.0], 0, [], [], [])
    statuses.append(str(h.run()))
print(json.dumps({"threads": threads, "statuses": statuses}))
""",
        **{NUMERIC_THREADS_ENV: "2"},
    )
    assert report == {"threads": 2, "statuses": ["HighsStatus.kOk", "HighsStatus.kOk"]}


def test_a_highs_model_started_without_the_option_does_not_break_capped_models() -> None:
    # HiGHS keeps one scheduler per process, sized by the first solve, and refuses (kError) a
    # later model asking for another non-zero count. A model that does not pass highs_threads()
    # (storage and network flow did not when this was written) solving first must not make the
    # LNG MILP, which passes it, report "no optimal solution".
    report = _run(
        """
import json, os, highspy
h = highspy.Highs()
h.setOptionValue("output_flag", False)
# Explicitly start a 2-thread scheduler when >=2 cores exist (HiGHS 1.16 defaults to 1
# thread on 2-core runners, which matches our cap and would not trigger a mismatch).
if (os.cpu_count() or 1) > 1:
    h.setOptionValue("threads", 2)
h.addCols(1, [1.0], [0.0], [1.0], 0, [], [], [])
h.run()

from eurogas_quant.core.numeric_threads import highs_threads
from eurogas_quant.lng.milp_optimizer import (
    LngCargoInput, LngTerminalInput, build_speed_voyage_options, optimize_lng_fleet_milp,
)
result = optimize_lng_fleet_milp(
    [LngCargoInput("CARGO-A", loaded_energy_mwh=900_000.0, daily_boil_off_rate=0.0012)],
    [
        LngTerminalInput(
            terminal_id="TERMINAL-A",
            hub="TTF",
            hub_price_eur_mwh=35.0,
            regas_tariff_eur_mwh=1.0,
            tank_capacity_mwh=2_000_000.0,
            initial_tank_mwh=100_000.0,
            max_sendout_mwh_per_day=200_000.0,
            berth_turnaround_days=2,
        )
    ],
    build_speed_voyage_options("CARGO-A", "TERMINAL-A", distance_nm=4_000),
    horizon_days=30,
)
print(json.dumps({"threads": highs_threads(), "feasible": result.feasible,
                  "status": result.status}))
"""
    )
    assert report["feasible"] is True, report
    # One thread per core was started first; on a one-core machine that is the configured 1.
    assert report["threads"] == (1 if (os.cpu_count() or 1) == 1 else 0)
