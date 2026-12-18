"""Machine-enforced code-health ratchets for Python (AGENTS.md Rule 2).

Ported from the Eurogas Nexus ratchet, measured the same way. Prevents monolith creep without a
big-bang rewrite (AGENTS.md Rule 6). Existing oversized files and functions are grandfathered at
their measured ceilings so they can only stay flat or shrink; new files and functions must stay
below the default thresholds.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_SRC = ROOT / "src" / "eurogas_quant"

PYTHON_FILE_LINE_LIMIT = 1500
PYTHON_FUNC_LINE_LIMIT = 300

#: Grandfathered Python source files above PYTHON_FILE_LINE_LIMIT (burn-down ceilings).
_PYTHON_FILE_CEILINGS: dict[str, int] = {}

#: Grandfathered Python functions/methods above PYTHON_FUNC_LINE_LIMIT (burn-down ceilings).
_PYTHON_FUNC_CEILINGS: dict[str, int] = {
    "src/eurogas_quant/lng/milp_optimizer.py::optimize_lng_fleet_milp": 362,
    "src/eurogas_quant/risk/curve_var.py::compute_full_curve_var": 448,
}


def test_python_file_size_ratchet() -> None:
    """No Python source file may cross 1,500 lines or grow above its burn-down ceiling."""

    violations: list[str] = []
    seen_over: set[str] = set()
    for path in sorted(PY_SRC.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        lines = len(path.read_text(encoding="utf-8").splitlines())
        limit = _PYTHON_FILE_CEILINGS.get(rel, PYTHON_FILE_LINE_LIMIT)
        if lines > PYTHON_FILE_LINE_LIMIT:
            seen_over.add(rel)
        if lines > limit:
            violations.append(f"{rel}: {lines} lines > ceiling {limit}")

    stale = sorted(set(_PYTHON_FILE_CEILINGS) - seen_over)
    assert violations == [], (
        "Python file size ratchet violated (AGENTS.md Rule 2). Extract cohesive modules "
        "instead of growing monoliths:\n" + "\n".join(violations)
    )
    assert stale == [], (
        "Grandfathered Python files dropped below the default 1,500-line limit; remove them "
        f"from _PYTHON_FILE_CEILINGS to lock in the improvement: {stale}"
    )


def test_python_function_length_ratchet() -> None:
    """No Python function/method may cross 300 lines or grow above its burn-down ceiling."""

    violations: list[str] = []
    seen_over: set[str] = set()
    for path in sorted(PY_SRC.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        longest_by_name: dict[str, int] = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno:
                length = node.end_lineno - node.lineno + 1
                key = f"{rel}::{node.name}"
                longest_by_name[key] = max(longest_by_name.get(key, 0), length)
        for key, length in longest_by_name.items():
            limit = _PYTHON_FUNC_CEILINGS.get(key, PYTHON_FUNC_LINE_LIMIT)
            if length > PYTHON_FUNC_LINE_LIMIT:
                seen_over.add(key)
            if length > limit:
                violations.append(f"{key}: {length} lines > ceiling {limit}")

    stale = sorted(set(_PYTHON_FUNC_CEILINGS) - seen_over)
    assert violations == [], (
        "Python function length ratchet violated (AGENTS.md Rule 2). Decompose long "
        "functions into focused helpers:\n" + "\n".join(violations)
    )
    assert stale == [], (
        "Grandfathered Python functions dropped below the default 300-line limit; remove "
        f"them from _PYTHON_FUNC_CEILINGS to lock in the improvement: {stale}"
    )
