"""Audit of the LNG cargo chain (domain/lng/cargo_economics.py, voyage.py): hand-checked numbers.

The hand calculation (one FOB cargo, fixed FOB price, no ports, canal or insurance):

* laden days = 4,896 nm / (17 kn x 24) = 12.0; ballast the same; two port days: 26 days;
* boil-off = 3,800,000 MMBtu x 0.1 %/day x 12.0 = 45,600 MMBtu, so 3,754,400 delivered
  (boil-off on the laden leg only, linear in the loaded quantity, as the design C.1 states);
* freight = 50,000 USD/day x 26 = 1,300,000 USD;
* cost at the ship's rail = (38,000,000 + 1,300,000) / 3,754,400 = 10.467718 USD/MMBtu;
* in EUR/MWh at 1.10 USD per EUR: 10.467718 x 3.412142 / 1.10 = 32.470305;
* margin at TTF 35.00 = 2.529695 EUR/MWh.
"""

from __future__ import annotations

from decimal import Decimal as D

from eurogas_quant.lng.cargo_economics import (
    CargoOffer,
    TerminalOption,
    Valued,
    evaluate_cargo,
)
from eurogas_quant.lng.voyage import Voyage
from eurogas_quant.valuation.quality import InputClass


def _v(value) -> Valued:
    return Valued(D(str(value)), InputClass.SOURCED, "test")


def _offer() -> CargoOffer:
    return CargoOffer(
        "c1",
        "c1",
        "FOB",
        _v(3_800_000),
        fob_price=_v(10),
        voyage=Voyage(D(4896), D(17), D(17)),
        hire_per_day=_v(50_000),
        boil_off_pct_per_day=_v("0.1"),
        ballast_fuel_mmbtu_per_day=_v(0),
        port_load=_v(0),
        port_discharge=_v(0),
        insurance_pct=_v(0),
    )


def _terminal(other_total: D = D(0)) -> TerminalOption:
    return TerminalOption(
        "t1",
        "T1",
        "TTF",
        "EUR",
        "2027-01",
        _v(35),
        _v(0),
        _v(0),
        _v(0),
        fx_usd_per_unit=_v("1.10"),
        other_total=other_total,
    )


def test_fob_chain_matches_the_hand_calculation() -> None:
    result = evaluate_cargo(_offer(), [_terminal()])
    assert result.days.laden == D("12.0") and result.days.total == D("26.0")
    assert result.q_del_mmbtu == D("3754400")
    assert round(result.cost_usd_mmbtu, 6) == D("10.467718")
    row = result.terminals[0]
    # USD/MMBtu -> EUR/MWh multiplies by MMBtu per MWh and divides by USD per EUR.
    assert round(row.cost_per_mwh, 6) == D("32.470305")
    assert round(row.margin_per_mwh, 6) == D("2.529695")
    assert row.margin_per_mwh > 0  # the hub pays more than the cargo costs: a positive margin


def test_other_total_reaches_the_steps_and_the_delivered_view() -> None:
    """``other_total`` lowered the netback but not its steps or the delivered view, so the
    steps no longer added up to the margin and the two views of design C.4 disagreed by it."""

    plain = evaluate_cargo(_offer(), [_terminal()]).terminals[0]
    row = evaluate_cargo(_offer(), [_terminal(D(100_000))]).terminals[0]
    q_del_mwh = row.margin_total / row.margin_per_mwh
    assert round(plain.margin_total - row.margin_total, 2) == D("100000.00")
    # The steps add up: hub + every delta = margin.
    deltas = sum(amount for _key, amount, kind in row.steps if kind == "delta")
    assert abs(row.steps[0][1] + deltas - row.margin_per_mwh) < D("1e-20")
    # Delivered view x volume sent out = netback view x volume delivered.
    assert abs(row.arb_per_mwh * row.sent_out_mwh - row.margin_per_mwh * q_del_mwh) < D("1e-15")
