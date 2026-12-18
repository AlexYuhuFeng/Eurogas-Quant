"""The currency an optimisation run's money is in: a label, never a conversion.

Why this module exists
----------------------
The optimisation engines are currency-agnostic arithmetic: the money they return is in
whatever currency the request's prices were in. Their money fields were named ``*_gbp`` and
``*_gbp_mwh`` when the desk priced everything in sterling, so a TTF run priced in EUR/MWh
returned euros in fields named ``_gbp``, and a reader could not tell which currency a figure
was in. Renaming the fields would break every client and the SDK, so the names stay and keep
their meaning, "money in the run's currency", and every request that takes prices may state
that currency (``currency``), and every result says it (``currency``, ``currency_note``).

The rule (lead's decision, 2026-12-04)
--------------------------------------
* A stated ``currency`` is kept as stated, even when it differs from the registry currency of
  a hub the request names (a desk may price a hub in another currency); the note says so.
* With no stated currency, the currency is the hub registry's
  (:mod:`eurogas_nexus.domain.ontology.markets`) when every gas hub the request names quotes
  in one currency; the note says which hubs it came from.
* Otherwise the currency is ``None`` and the note says the figures are in the currency of the
  prices supplied.
* Nothing here converts money: no engine input or output number changes with the label.

A request "names a hub" through its node fields (a route's source and target, a sale option's
destination node, ...) when the text is exactly a hub code or alias in the registry (``TTF``,
``NBP``, ``VTP``); free text that only contains a hub name (``TTF entry``) names none. Only
natural-gas hubs count, so a node called after a power zone or an LNG marker sets nothing.

The allowed codes are the repository's ISO 4217 registry,
:data:`eurogas_nexus.domain.ontology.currency.CURRENCIES` (the FX code's vocabulary), spelt
exactly in capitals: ``GBp`` (pence) is a quote unit, not a currency, and must not be read
as ``GBP``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated

from pydantic import AfterValidator, Field

from eurogas_quant.ontology.currency import CURRENCIES
from eurogas_quant.ontology.markets import Commodity, find_market

#: The note of a result whose currency is not known: nothing stated, no single hub currency.
NO_CURRENCY_NOTE = (
    "No currency stated and no single hub currency in the request: the figures are in the "
    "currency of the prices supplied. Nothing is converted."
)

#: The runtime compositions translate every price into GBP before the engine runs.
RUNTIME_CURRENCY = "GBP"
RUNTIME_CURRENCY_NOTE = (
    "Runtime inputs are priced in GBP: the runtime composition translates every price quoted "
    "in another currency with the runtime store's as-of FX rates before the engine runs."
)


def _known_currency(code: str) -> str:
    if code not in CURRENCIES:
        raise ValueError(
            f"currency {code!r} is not one of the ISO 4217 codes the repository knows: "
            f"{', '.join(sorted(CURRENCIES))}"
        )
    return code


#: An ISO 4217 code from :data:`~eurogas_nexus.domain.ontology.currency.CURRENCIES`.
RunCurrency = Annotated[
    str,
    Field(
        min_length=3,
        max_length=3,
        pattern="^[A-Z]{3}$",
        description=(
            "ISO 4217 currency of the request's prices, and so of every money figure in the "
            "result (fields named *_gbp / *_gbp_mwh carry money in this currency; the suffix "
            "is historical). A label only: nothing is converted."
        ),
    ),
    AfterValidator(_known_currency),
]


@dataclass(frozen=True)
class CurrencyLabel:
    """The currency a run's money is in, and a note when it was not simply stated."""

    currency: str | None
    currency_note: str | None

    def as_dict(self) -> dict[str, str | None]:
        return {"currency": self.currency, "currency_note": self.currency_note}


def hub_currencies(names: Iterable[str | None]) -> dict[str, str]:
    """``{hub code: registry currency}`` for each name that is exactly a gas hub code or alias."""

    found: dict[str, str] = {}
    for name in names:
        market = find_market(name or "")
        if market is not None and market.commodity is Commodity.NATURAL_GAS:
            found[market.code] = market.currency
    return found


def label_run_currency(stated: str | None, hub_names: Iterable[str | None] = ()) -> CurrencyLabel:
    """The currency label of a run priced by its request (see the module docstring)."""

    named = hub_currencies(hub_names)
    registry = sorted(set(named.values()))
    if stated is not None:
        other = {hub: code for hub, code in named.items() if code != stated}
        if not other:
            return CurrencyLabel(stated, None)
        listed = ", ".join(f"{hub} quotes in {code}" for hub, code in sorted(other.items()))
        return CurrencyLabel(
            stated,
            f"Stated currency {stated} kept; in the hub registry {listed}. Nothing is converted.",
        )
    if len(registry) == 1:
        code = registry[0]
        hubs = ", ".join(sorted(named))
        return CurrencyLabel(
            code,
            f"No currency stated: {code}, the hub registry currency of {hubs}. State currency "
            "if the prices supplied are in another. Nothing is converted.",
        )
    return CurrencyLabel(None, NO_CURRENCY_NOTE)


def runtime_currency_label(stated: str | None) -> CurrencyLabel:
    """The label of a RUNTIME_DECISION run, whose composition prices everything in GBP.

    Raises:
        ValueError: When ``stated`` names another currency; the runtime run cannot label its
            GBP figures as another currency, and it converts nothing on request.
    """

    if stated is not None and stated != RUNTIME_CURRENCY:
        raise ValueError(
            f"RUNTIME_DECISION runs are priced in {RUNTIME_CURRENCY} by the runtime "
            f"composition; currency {stated} cannot label them. Omit currency or state "
            f"{RUNTIME_CURRENCY}."
        )
    if stated == RUNTIME_CURRENCY:
        return CurrencyLabel(RUNTIME_CURRENCY, None)
    return CurrencyLabel(RUNTIME_CURRENCY, RUNTIME_CURRENCY_NOTE)
