"""One version: the package metadata and ``eurogas_quant.__version__`` agree (the release tag is
checked against the metadata in ``.github/workflows/release.yml``)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import eurogas_quant

ROOT = Path(__file__).resolve().parents[1]


def test_the_package_version_is_stated_once() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert eurogas_quant.__version__ == project["version"]
