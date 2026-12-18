"""CI tests the engines on the dependency versions Eurogas Nexus ships (``constraints.txt``)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _pins() -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in (ROOT / "constraints.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, version = line.split("==")
            pins[name.strip().lower()] = version.strip()
    return pins


def _version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def test_every_runtime_dependency_is_pinned_inside_its_declared_range() -> None:
    pins = _pins()
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "dependencies"
    ]
    for requirement in declared:
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)>=([0-9.]+),<([0-9.]+)", requirement)
        assert match, f"{requirement!r}: declare a dependency as 'name>=low,<high'"
        name, low, high = match.group(1).lower(), match.group(2), match.group(3)
        assert name in pins, (
            f"{name} is not pinned in constraints.txt: CI must test the version Eurogas Nexus ships"
        )
        pinned = _version_tuple(pins[name])
        assert _version_tuple(low) <= pinned < _version_tuple(high), (
            f"{name}=={pins[name]} is outside the declared range {requirement!r}"
        )


def test_ci_installs_with_the_constraints() -> None:
    workflows = ROOT / ".github" / "workflows"
    for name in ("ci.yml", "kernel.yml", "release.yml"):
        text = (workflows / name).read_text(encoding="utf-8")
        for line in text.splitlines():
            if "pip install" in line and "-e " in line:
                assert "-c constraints.txt" in line, (
                    f"{name}: install with '-c constraints.txt' so CI tests what Nexus ships: "
                    f"{line.strip()}"
                )
