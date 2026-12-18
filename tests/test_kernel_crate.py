"""The native kernel crate stays dependency-free (AGENTS.md Rule 7).

``crates/eurogas-compute`` has no dependencies, so ``cargo build --locked`` needs no registry
and the cargo advisory and licence checks of Eurogas Nexus, which do not run here, have nothing
to check. A dependency would change that; this test makes the change a deliberate one.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "crates" / "eurogas-compute"
RULE = "a crate dependency needs a licence and advisory review (AGENTS.md Rule 7)"


def test_cargo_lock_lists_only_the_crate_itself() -> None:
    lock = tomllib.loads((CRATE / "Cargo.lock").read_text(encoding="utf-8"))
    names = [package["name"] for package in lock.get("package", [])]
    assert names == ["eurogas-compute"], f"{RULE}; Cargo.lock lists {names}"
    assert "source" not in lock["package"][0], f"{RULE}; the crate comes from a registry"


def test_cargo_toml_declares_no_dependencies() -> None:
    manifest = tomllib.loads((CRATE / "Cargo.toml").read_text(encoding="utf-8"))
    declared = {
        key: manifest[key]
        for key in ("dependencies", "dev-dependencies", "build-dependencies", "target")
        if manifest.get(key)
    }
    assert not declared, f"{RULE}; Cargo.toml declares {sorted(declared)}"


def test_the_toolchain_is_pinned() -> None:
    pin = tomllib.loads((ROOT / "rust-toolchain.toml").read_text(encoding="utf-8"))
    channel = pin["toolchain"]["channel"]
    assert channel[0].isdigit(), f"pin an exact Rust release, not {channel!r}"
