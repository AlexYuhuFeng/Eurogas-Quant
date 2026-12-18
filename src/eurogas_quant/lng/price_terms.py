"""A cargo price per MWh from the way a contract states it: one formula for every LNG tool.

A cargo price is stated as a fixed figure or as ``multiplier x index + constant``, each in its
currency per MWh, MMBtu or therm (pence per therm for NBP). Both the cargo study (``des_per_mwh``)
and the regas auction case price a cargo through these two functions, so the same offer gives
the same price per MWh in both, to the last decimal::

    per MWh   = per MMBtu x MMBtu per MWh       (3.412141633 from the ontology's unit table)
              = pence per therm / 100 x therms per MWh
    formula   = multiplier x index per MWh + constant per MWh   (index currency)

The factors are the unit authority's (``domain.market.units.price_per_mwh_factor``): this module
only names the energy unit a price is stated in and says the factor in words. A unit the
authority does not know is refused (``UnitConversionError``), never read as per MWh.

Pure and exact: Decimal in, Decimal out.

LNG 船货价格换算：固定价或"倍数 × 指数 + 常数"，统一按单位权威换算为每 MWh 价格。
"""

from __future__ import annotations

from decimal import Decimal

from eurogas_quant.market.units import (
    ENERGY_UNITS_PER_MWH,
    PRICE_UNITS,
    canonical_price_unit,
    price_per_mwh_factor,
)

#: Therms in one MWh, from the unit authority (the ontology's unit table).
THERM_PER_MWH = Decimal(str(ENERGY_UNITS_PER_MWH["therm"]))

#: The LNG tools' spellings of a price's energy unit without its currency (the cargo study's
#: ``per_mmbtu`` / ``p_th``, a formula constant's ``MMBtu``), as a quotation the authority knows.
#: Only the energy part is used: the currency is the price's own.
_ENERGY_ONLY = {
    "per_mwh": "EUR/MWh",
    "MWh": "EUR/MWh",
    "per_mmbtu": "USD/MMBtu",
    "MMBtu": "USD/MMBtu",
    "p_th": "GBp/th",
}


def _quotation(unit: str) -> str:
    """The authority's canonical quotation for ``unit``; raises for an unknown unit."""

    return canonical_price_unit(_ENERGY_ONLY.get(unit, unit))


def energy_unit(unit: str) -> str:
    """``MWh``, ``MMBtu``, ``p/th``, ``th``, ``GJ`` or ``kWh`` for ``USD/MMBtu``, ``p_th``,
    ``GBP/th`` (pounds per therm), ``EUR/GJ`` ...

    Raises:
        UnitConversionError: When the unit is not one the unit authority knows.
    """

    _currency, divisor, energy = PRICE_UNITS[_quotation(unit)]
    if energy == "therm":
        return "p/th" if divisor == 100 else "th"
    return energy


def price_per_mwh(value: Decimal, unit: str) -> tuple[Decimal, str]:
    """A price per MWh in its own currency, and the factor used, said in words.

    Raises:
        UnitConversionError: When the unit is not one the unit authority knows.
    """

    kind = energy_unit(unit)
    factor = price_per_mwh_factor(_quotation(unit))[1]
    if kind == "MWh":
        return value, ""
    if kind == "p/th":
        return value * factor, f"x {THERM_PER_MWH.quantize(Decimal('0.0001'))} th/MWh / 100 p"
    return value * factor, f"x {factor.quantize(Decimal('0.000001'))} {kind}/MWh"


def formula_per_mwh(
    multiplier: Decimal, index_per_mwh: Decimal, constant: Decimal, constant_unit: str = "MWh"
) -> Decimal:
    """``multiplier x index + constant`` per MWh, the constant converted from its unit."""

    return multiplier * index_per_mwh + price_per_mwh(constant, constant_unit)[0]


__all__ = ["THERM_PER_MWH", "energy_unit", "formula_per_mwh", "price_per_mwh"]
