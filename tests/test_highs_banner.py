"""HiGHS's start-up banner never reaches stdout (ops worker JSON lines, 2026-12-18).

HiGHS prints ``Running HiGHS ...`` from C++ onto file descriptor 1 when a process makes its
first model, before any option can silence it. The market-events worker writes one JSON object
per line on stdout, and the banner of its first LNG re-optimisation broke the line a reader
parses (tests/integration/test_lng_cargo_change_postgres.py). Every model now comes from
``core.numeric_threads.new_highs``, whose first call makes the process's first model with
stdout pointed at stderr.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "eurogas_quant"


def test_a_process_whose_first_model_comes_from_new_highs_prints_no_banner_on_stdout() -> None:
    script = (
        "import json, highspy\n"
        "from eurogas_quant.core.numeric_threads import new_highs\n"
        "model = new_highs(highspy)\n"
        "model.addCols(1, [1.0], [0.0], [1.0], 0, [], [], [])\n"
        "model.run()\n"
        "print(json.dumps({'status': 'ok'}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True, timeout=60
    )
    assert result.stdout == '{"status": "ok"}\n'
    if _constructor_prints_a_banner():
        assert "Running HiGHS" in result.stderr


def _constructor_prints_a_banner() -> bool:
    """Whether this highspy prints its banner on stdout at the first ``Highs()`` (1.16.0 does;
    1.16.1 prints none there). The banner must then reach stderr, which stdout alone cannot show."""

    probe = subprocess.run(
        [sys.executable, "-c", "import highspy; highspy.Highs()"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return "Running HiGHS" in probe.stdout


def test_no_module_makes_a_highs_model_but_new_highs() -> None:
    direct = [
        f"{path.relative_to(ROOT)}:{number}"
        for path in sorted(SRC.rglob("*.py"))
        if path.name != "numeric_threads.py"
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if re.search(r"\bHighs\(\)", line)
    ]
    assert not direct, (
        "Make HiGHS models with core.numeric_threads.new_highs(highspy): it silences the "
        f"start-up banner and sets the process's thread count. Direct constructions: {direct}"
    )
