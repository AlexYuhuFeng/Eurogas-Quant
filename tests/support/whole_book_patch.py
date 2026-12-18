"""Replace a name for a test in every whole-book module that holds it.

A function looks a global name up in the module it is defined in. The whole-book engine
(``optimization/whole_book*.py``) is split across several modules, each importing what it
calls, so replacing ``solve`` or ``_highs`` on one module leaves the copies the others hold
untouched. A test that means "the engine's ``_highs`` is this" replaces it in each module that
holds the name. (Eurogas Nexus's copy also covers its run modules, which stay there.)
"""

from __future__ import annotations

from types import ModuleType
from typing import Any

import pytest

from eurogas_quant.optimization import (
    whole_book,
    whole_book_arcs,
    whole_book_lp,
    whole_book_solution,
    whole_book_types,
)

ENGINE_MODULES: tuple[ModuleType, ...] = (
    whole_book,
    whole_book_arcs,
    whole_book_lp,
    whole_book_solution,
    whole_book_types,
)


def _replace(
    monkeypatch: pytest.MonkeyPatch, modules: tuple[ModuleType, ...], name: str, value: Any
) -> None:
    holders = [module for module in modules if name in vars(module)]
    if not holders:
        raise AttributeError(f"no whole-book module holds {name!r}")
    for module in holders:
        monkeypatch.setattr(module, name, value)


def replace_in_engine(monkeypatch: pytest.MonkeyPatch, name: str, value: Any) -> None:
    """Replace ``name`` in every engine module (``optimization/whole_book*``) holding it."""

    _replace(monkeypatch, ENGINE_MODULES, name, value)
