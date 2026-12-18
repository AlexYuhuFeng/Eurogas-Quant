"""Who gets what from a regas slot under the contract the desk signed (regas contract layer).

The first version of the regas auction case (``regas_auction``) answers one question for one
arrangement: the desk buys the cargo, carries every cost and keeps the margin. Contracts differ:
the desk may buy the cargo delivered at the terminal (principal, DES), or act for the cargo owner
for a fee or a share of the profit (agency), or something in between. This module keeps the
first version's arithmetic for the gas, the market and each cost line, and adds what the
contract says on top of it, as data:

* **who carries each cost** (the desk, the owner, or both in a stated proportion; a cost the
  desk pays for the owner and recharges at cost stays the owner's);
* **who owns the gas sold** (the desk's percent of the hub revenue) and whether the desk buys
  the cargo under the price terms;
* **who pays the slot** (the desk, the owner, or shared);
* **the desk's remuneration** when it acts for the owner: fixed (per cargo, per MWh, per period),
  a share of a stated result above a base, with a floor and a cap, or both;
* **what the bid limit is measured against**: the desk's net or the owner's net, with the
  minimum that party keeps.

Two accounts follow from those terms, in the hub currency::

    desk  = desk % x gross - desk % of each cost - cargo bought - desk % of slot +/- remuneration
    owner = owner % x gross - owner % of each cost + cargo sold - owner % of slot -/+ remuneration
    desk + owner = revenue - every cost - slot          (cargo and remuneration are transfers)

The reference slot price is the one at which the measured party's account reaches its minimum:
the price at the desk's target margin when the desk is measured, the slot price limit under the
contract when the cargo owner's minimum is (a contractual term). The break-even slot price is
the one at which the desk nets zero.
The accounts are piecewise linear in the slot price (a profit share kinks where the profit
reaches zero, the floor or the cap), so the bid is solved exactly on the segment that holds
it, never by iteration. A contract that does not say what the limit is measured against gives
no bid (``bid_limit_undefined``): the desk is asked, nothing misleading is computed.

Nothing here names a template: a template is a starting point the desk edits, and the
calculation reads only the terms declared in the contract.

Pure, Decimal, deterministic: no I/O and no clock.

再气化合同层：按合同条款（成本承担方、收入归属、代理报酬、合同约定的档期价格上限口径）分配档期收益。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any

from eurogas_quant.lng.cargo_economics import Valued, missing
from eurogas_quant.lng.price_terms import formula_per_mwh, price_per_mwh
from eurogas_quant.lng.regas_auction import (
    BEARERS,
    FINANCING_ON,
    WHEN,
    Market,
    RegasAuctionError,
    SlotCase,
    _Core,
    _core,
    _holds,
    fixed_price_per_mwh,
    shifted,
)
from eurogas_quant.valuation.quality import InputClass

_HUNDRED = Decimal(100)

#: How a cost is measured, and the first version's basis it is computed with.
MEASURES: dict[str, str] = {
    "per_cargo": "per_slot",
    "per_mwh_unloaded": "per_mwh_unloaded",
    "per_mwh_sent_out": "per_mwh_sent_out",
    "per_day": "per_day",
    "percent_in_kind": "percent_of_energy",
    "capacity_x_tariff": "capacity_x_tariff",
    "hedge_spread": "hedge_spread",
    "financing": "financing",
}
#: Where a cost's figure comes from.
SOURCES = ("published", "register", "contract", "hand", "computed")
#: The terminal figure a published or register cost reads.
FIGURES = ("regas", "gas_in_kind", "entry", "terminal_other")
PARTIES = ("desk", "owner")
FEE_BASES = ("per_cargo", "per_mwh_sent_out", "per_mwh_unloaded", "per_period")
SHARE_OF = ("payer_net", "revenue")
LIMIT_BASES = ("total", "per_mwh_sent_out", "per_mwh_unloaded")
DELIVERY_TERMS = ("DES", "FOB", "")


#: How large a contract may be: a real one has a handful of each.
MAX_ELEMENTS = 40
MAX_FIXED_FEES = 8
MAX_NOTES = 20
MAX_KEY_LENGTH = 40
#: The most days a timing count (free days, days charged) or a fee period may hold.
MAX_DAYS = 366
#: The smallest share of a result a contract can pay (percent); below it a share is refused.
MIN_SHARE_PCT = Decimal("0.01")
#: Fields each section of the terms may carry.
_SECTION_FIELDS = {
    "delivery": {"term", "shipping_borne_by"},
    "cargo": {"purchase"},
    "revenue": {"desk_share_pct"},
    "slot": {"bearer", "desk_share_pct"},
    "remuneration": {"paid_by", "fixed", "share", "floor", "cap"},
    "share": {"pct", "of", "above_per_mwh", "include_slot"},
    "fixed": {"amount", "basis", "period_days"},
    "bid_limit": {"measured_against", "minimum", "basis"},
}


class ContractError(RegasAuctionError):
    """A contract the calculation cannot use, with what to change."""


# ----------------------------------------------------------------------------- the terms


@dataclass(frozen=True)
class Element:
    """One cost the contract declares: how it is measured, where its figure comes from, who
    carries it and when it applies."""

    key: str
    label: str
    measure: str
    source: str
    figure: str = ""
    published_by: str = ""
    bearer: str = "desk"
    desk_share_pct: Decimal = Decimal(100)
    pass_through: bool = False
    when: str = "always"
    free_days: int = 0
    days: int = 0
    capacity: Valued | None = None
    financing_on: str = "cargo_payment"
    #: The figure the contract states (``source = contract``), or None.
    value: Valued | None = None
    #: The desk's default when no figure is held (``source = hand`` or ``computed``).
    default: Decimal | None = None
    note: str = ""

    @property
    def basis(self) -> str:
        return MEASURES[self.measure]


@dataclass(frozen=True)
class FixedFee:
    amount: Valued
    basis: str = "per_cargo"
    period_days: int = 0


@dataclass(frozen=True)
class Share:
    """A percent of a result above a base (per MWh unloaded)."""

    pct: Valued
    of: str = "payer_net"
    above_per_mwh: Valued = field(
        default_factory=lambda: Valued(Decimal(0), InputClass.DERIVED, "no base")
    )
    include_slot: bool = True


@dataclass(frozen=True)
class Remuneration:
    paid_by: str = "owner"
    fixed: tuple[FixedFee, ...] = ()
    share: Share | None = None
    floor: Valued | None = None
    cap: Valued | None = None


@dataclass(frozen=True)
class BidLimit:
    #: desk | owner | "" (the contract does not say: the desk is asked).
    measured_against: str
    minimum: Valued = field(
        default_factory=lambda: Valued(Decimal(0), InputClass.DERIVED, "no minimum")
    )
    basis: str = "total"


@dataclass(frozen=True)
class Contract:
    name: str
    role: str
    bid_limit: BidLimit
    description: str = ""
    delivery_term: str = ""
    shipping_borne_by: str = ""
    purchase: bool = True
    revenue_desk_share_pct: Decimal = Decimal(100)
    slot_bearer: str = "desk"
    slot_desk_share_pct: Decimal = Decimal(100)
    elements: tuple[Element, ...] = ()
    remuneration: Remuneration | None = None
    notes: tuple[str, ...] = ()

    @property
    def slot_desk_fraction(self) -> Decimal:
        return _fraction(self.slot_bearer, self.slot_desk_share_pct)


def _fraction(bearer: str, pct: Decimal) -> Decimal:
    if bearer == "desk":
        return Decimal(1)
    if bearer == "owner":
        return Decimal(0)
    return pct / _HUNDRED


# ----------------------------------------------------------------------------- parsing


def _dec(raw: Any, where: str) -> Decimal:
    try:
        out = Decimal(str(raw))
    except Exception as exc:  # noqa: BLE001 - any unreadable figure says where it is
        raise ContractError(f"{where}: {raw!r} is not a number") from exc
    if not out.is_finite():
        raise ContractError(f"{where}: {raw!r} is not a number")
    return out


def term(raw: Any, label: str, origin: str) -> Valued:
    """A contract figure as held: a number, a stamped entry, or missing (set by the contract).

    ``raw`` is a number, or ``{"value": ..., "by": ..., "at": ...}`` for a figure a trader
    entered (marked as entered by hand), or ``{"value": ..., "from": ...}`` for a figure kept
    from the template it started from.
    """

    if isinstance(raw, Mapping):
        value = raw.get("value")
        if value in (None, ""):
            return missing(f"{label}: set by the contract")
        number = _dec(value, label)
        if raw.get("by"):
            when = str(raw.get("at") or "")[:10]
            return Valued(
                number, InputClass.ASSUMPTION, f"entered by hand by {raw['by']} on {when}: {label}"
            )
        return Valued(number, InputClass.ASSUMPTION, f"{raw.get('from') or origin}: {label}")
    if raw in (None, ""):
        return missing(f"{label}: set by the contract")
    return Valued(_dec(raw, label), InputClass.ASSUMPTION, f"{origin}: {label}")


def _word(raw: Any, where: str) -> str:
    key = str(raw or "").strip()
    if not key or not key.replace("_", "").isalnum() or not key.isascii():
        raise ContractError(f"{where}: key must be a word (letters, digits, _)")
    if len(key) > MAX_KEY_LENGTH:
        raise ContractError(f"{where}: key of at most {MAX_KEY_LENGTH} characters")
    return key


def _days(raw: Any, where: str, *, minimum: int = 0) -> int:
    """A whole number of days from ``minimum`` to :data:`MAX_DAYS`."""

    value = _dec(raw or 0, where)
    if value != value.to_integral_value() or not minimum <= value <= MAX_DAYS:
        raise ContractError(f"{where}: a whole number of days, {minimum} to {MAX_DAYS}")
    return int(value)


def _section(raw: Any, name: str) -> Mapping[str, Any]:
    """A section of the terms, with only the fields it may carry."""

    if raw in (None, ""):
        return {}
    if not isinstance(raw, Mapping):
        raise ContractError(f"{name}: a set of fields")
    extra = set(raw) - _SECTION_FIELDS[name]
    if extra:
        raise ContractError(f"{name}: unknown field(s) {', '.join(sorted(map(str, extra)))[:200]}")
    return raw


def _not_negative(value: Valued, where: str) -> Valued:
    if value.held and value.value < 0:
        raise ContractError(f"{where}: not below zero")
    return value


def _choice(raw: Any, allowed: Iterable[str], where: str, default: str) -> str:
    value = default if raw in (None, "") else str(raw)
    allowed = tuple(allowed)
    if value not in allowed:
        raise ContractError(f"{where}: one of {', '.join(a or '(none)' for a in allowed)}")
    return value


def _pct(raw: Any, where: str, default: Decimal) -> Decimal:
    value = default if raw in (None, "") else _dec(raw, where)
    if not 0 <= value <= 100:
        raise ContractError(f"{where}: 0 to 100 %")
    return value


_ELEMENT_FIELDS = {
    "key",
    "label",
    "measure",
    "source",
    "figure",
    "published_by",
    "bearer",
    "desk_share_pct",
    "pass_through",
    "when",
    "free_days",
    "days",
    "capacity",
    "financing_on",
    "value",
    "default",
    "note",
}


def parse_contract(data: Mapping[str, Any], *, origin: str = "the contract") -> Contract:
    """A contract from its declared terms (a desk template or a case's stored copy).

    Raises:
        ContractError: naming the term that cannot be used.
    """

    if not isinstance(data, Mapping):
        raise ContractError("the contract is a set of terms")
    known = {
        "name",
        "role",
        "description",
        "template",
        "delivery",
        "cargo",
        "revenue",
        "slot",
        "element",
        "elements",
        "remuneration",
        "bid_limit",
        "notes",
    }
    unknown = set(data) - known
    if unknown:
        raise ContractError(f"unknown term(s) {', '.join(sorted(map(str, unknown)))[:200]}")
    delivery = _section(data.get("delivery"), "delivery")
    cargo = _section(data.get("cargo"), "cargo")
    revenue = _section(data.get("revenue"), "revenue")
    slot = _section(data.get("slot"), "slot")
    raw_elements = data.get("element") or data.get("elements") or []
    if not isinstance(raw_elements, list):
        raise ContractError("element: a list of costs")
    if len(raw_elements) > MAX_ELEMENTS:
        raise ContractError(f"at most {MAX_ELEMENTS} cost elements")
    notes = data.get("notes") or ()
    if isinstance(notes, str) or len(notes) > MAX_NOTES:
        raise ContractError(f"notes: a list of at most {MAX_NOTES}")
    elements: list[Element] = []
    seen: set[str] = set()
    for index, item in enumerate(raw_elements, start=1):
        where = f"element {index}"
        if not isinstance(item, Mapping):
            raise ContractError(f"{where}: a set of fields")
        extra = set(item) - _ELEMENT_FIELDS
        if extra:
            raise ContractError(f"{where}: unknown field(s) {', '.join(sorted(extra))}")
        key = _word(item.get("key"), where)
        if key in seen:
            raise ContractError(f"{where}: key {key!r} is used twice")
        seen.add(key)
        where = f"element {key}"
        label = str(item.get("label") or key)[:120]
        measure = _choice(item.get("measure"), MEASURES, f"{where} measure", "")
        source = _choice(item.get("source"), SOURCES, f"{where} source", "hand")
        if measure in ("hedge_spread", "financing") and source != "computed":
            raise ContractError(f"{where}: a {measure} cost is computed")
        if source == "computed" and measure not in ("hedge_spread", "financing"):
            raise ContractError(f"{where}: only hedging and financing are computed")
        figure = str(item.get("figure") or "")
        if source in ("published", "register"):
            # No figure: nothing the firm holds carries it yet ("not held: published by ...").
            figure = _choice(figure, (*FIGURES, ""), f"{where} figure", "")
        elif figure:
            raise ContractError(f"{where}: a figure is read only for a published cost")
        if figure == "terminal_other" and measure != "per_cargo":
            raise ContractError(f"{where}: the terminal's other charges are per cargo")
        bearer = _choice(item.get("bearer"), BEARERS, f"{where} bearer", "desk")
        when = _choice(item.get("when"), WHEN, f"{where} when", "always")
        capacity = None
        if measure == "capacity_x_tariff":
            capacity = _not_negative(
                term(item.get("capacity"), f"{label} capacity (MWh/d)", origin), f"{where} capacity"
            )
        value = term(item.get("value"), label, origin) if source == "contract" else None
        if (
            value is not None
            and measure == "percent_in_kind"
            and value.held
            and not 0 <= value.value < _HUNDRED
        ):
            raise ContractError(f"{where}: gas in kind is 0 to under 100 %")
        elements.append(
            Element(
                key=key,
                label=label,
                measure=measure,
                source=source,
                figure=figure,
                published_by=str(item.get("published_by") or "")[:120],
                bearer=bearer,
                desk_share_pct=_pct(
                    item.get("desk_share_pct"),
                    f"{where} desk share",
                    Decimal(50) if bearer == "shared" else Decimal(100),
                ),
                pass_through=bool(item.get("pass_through", False)),
                when=when,
                free_days=_days(item.get("free_days"), f"{where} free days"),
                days=_days(item.get("days"), f"{where} days"),
                capacity=capacity,
                financing_on=_choice(
                    item.get("financing_on"), FINANCING_ON, f"{where} financing on", "cargo_payment"
                ),
                value=value,
                default=None
                if item.get("default") in (None, "")
                else _dec(item["default"], f"{where} default"),
                note=str(item.get("note") or "")[:300],
            )
        )
        if elements[-1].pass_through and bearer != "owner":
            raise ContractError(f"{where}: a cost recharged at cost is the owner's")
    if (
        sum(e.measure == "hedge_spread" for e in elements) > 1
        or sum(e.measure == "financing" for e in elements) > 1
    ):
        raise ContractError("at most one hedging cost and one financing cost")
    in_kind = sum(
        (
            e.value.value
            for e in elements
            if e.measure == "percent_in_kind" and e.value is not None and e.value.held
        ),
        Decimal(0),
    )
    if in_kind >= _HUNDRED:
        raise ContractError(f"gas in kind adds up to {in_kind} %: under 100 %")

    remuneration = None
    rem = _section(data.get("remuneration"), "remuneration")
    if rem:
        fixed = []
        raw_fixed = rem.get("fixed") or []
        if isinstance(raw_fixed, Mapping):
            raw_fixed = [raw_fixed]
        if not isinstance(raw_fixed, list) or len(raw_fixed) > MAX_FIXED_FEES:
            raise ContractError(f"remuneration: at most {MAX_FIXED_FEES} fixed fees")
        for index, fee in enumerate(raw_fixed, start=1):
            fee = _section(fee, "fixed")
            basis = _choice(fee.get("basis"), FEE_BASES, f"fixed fee {index} basis", "per_cargo")
            period = (
                _days(fee.get("period_days"), f"fixed fee {index} period", minimum=1)
                if basis == "per_period"
                else 0
            )
            fixed.append(
                FixedFee(term(fee.get("amount"), f"fixed fee {index}", origin), basis, period)
            )
        share = None
        raw_share = _section(rem.get("share"), "share")
        if raw_share:
            pct = term(raw_share.get("pct"), "profit share %", origin)
            if pct.held and pct.value != 0 and not MIN_SHARE_PCT <= pct.value <= _HUNDRED:
                raise ContractError(f"profit share: 0, or {MIN_SHARE_PCT} to 100 %")
            share = Share(
                pct=pct,
                of=_choice(raw_share.get("of"), SHARE_OF, "profit share of", "payer_net"),
                above_per_mwh=(
                    Valued(Decimal(0), InputClass.DERIVED, "no base")
                    if "above_per_mwh" not in raw_share
                    else term(raw_share.get("above_per_mwh"), "profit share base per MWh", origin)
                ),
                include_slot=bool(raw_share.get("include_slot", True)),
            )
        if not fixed and share is None:
            raise ContractError("remuneration: a fixed fee, a share, or both")
        floor = (
            _not_negative(term(rem["floor"], "remuneration floor", origin), "remuneration floor")
            if "floor" in rem
            else None
        )
        cap = (
            _not_negative(term(rem["cap"], "remuneration cap", origin), "remuneration cap")
            if "cap" in rem
            else None
        )
        if (
            floor is not None
            and cap is not None
            and floor.held
            and cap.held
            and cap.value < floor.value
        ):
            raise ContractError(
                f"remuneration: the cap ({cap.value}) is below the floor ({floor.value})"
            )
        remuneration = Remuneration(
            paid_by=_choice(rem.get("paid_by"), PARTIES, "remuneration paid by", "owner"),
            fixed=tuple(fixed),
            share=share,
            floor=floor,
            cap=cap,
        )

    limit = _section(data.get("bid_limit"), "bid_limit")
    against = _choice(
        limit.get("measured_against"), (*PARTIES, ""), "bid_limit measured against", ""
    )
    minimum = (
        _not_negative(
            term(limit.get("minimum"), "minimum the measured party keeps", origin),
            "bid_limit minimum",
        )
        if "minimum" in limit
        else Valued(Decimal(0), InputClass.DERIVED, "no minimum")
    )
    slot_bearer = _choice(slot.get("bearer"), BEARERS, "slot bearer", "desk")
    return Contract(
        name=str(data.get("name") or "Contract")[:120],
        role=str(data.get("role") or "")[:60],
        description=str(data.get("description") or "")[:600],
        delivery_term=_choice(delivery.get("term"), DELIVERY_TERMS, "delivery term", ""),
        shipping_borne_by=_choice(
            delivery.get("shipping_borne_by"), (*PARTIES, ""), "shipping borne by", ""
        ),
        purchase=bool(cargo.get("purchase", True)),
        revenue_desk_share_pct=_pct(
            revenue.get("desk_share_pct"), "revenue desk share", Decimal(100)
        ),
        slot_bearer=slot_bearer,
        slot_desk_share_pct=_pct(
            slot.get("desk_share_pct"),
            "slot desk share",
            Decimal(50) if slot_bearer == "shared" else Decimal(100),
        ),
        elements=tuple(elements),
        remuneration=remuneration,
        bid_limit=BidLimit(
            against, minimum, _choice(limit.get("basis"), LIMIT_BASES, "bid_limit basis", "total")
        ),
        notes=tuple(str(n)[:300] for n in notes),
    )


# ----------------------------------------------------------------------------- accounts


@dataclass(frozen=True)
class Entry:
    party: str
    key: str
    label: str
    amount: Decimal
    #: revenue | in_kind | cost | cargo | slot | remuneration | paid_for_owner | recharge
    kind: str
    bearer: str = ""


@dataclass(frozen=True)
class Accounts:
    slot_cost: Decimal
    entries: tuple[Entry, ...]
    remuneration: Decimal

    def total(self, party: str) -> Decimal:
        return sum((e.amount for e in self.entries if e.party == party), Decimal(0))

    def of(self, party: str) -> tuple[Entry, ...]:
        return tuple(e for e in self.entries if e.party == party)


def _qty(basis: str, core: _Core) -> Decimal:
    if basis == "per_mwh_sent_out":
        return core.e_out
    if basis == "per_mwh_unloaded":
        return core.e_unl
    return Decimal(1)


@dataclass(frozen=True)
class Settlement:
    """The contract applied to one case: needed terms, accounts, the bid limit, the waterfall."""

    contract: Contract

    @property
    def measured_against(self) -> str:
        return self.contract.bid_limit.measured_against

    def needed(self, case: SlotCase) -> list[tuple[str, Valued]]:
        out: list[tuple[str, Valued]] = []
        limit = self.contract.bid_limit
        if limit.measured_against:
            out.append(("contract:bid_limit_minimum", limit.minimum))
        rem = self.contract.remuneration
        if rem is not None:
            for index, fee in enumerate(rem.fixed, start=1):
                out.append((f"contract:fixed_fee_{index}", fee.amount))
            if rem.share is not None:
                out.append(("contract:share_pct", rem.share.pct))
                out.append(("contract:share_base", rem.share.above_per_mwh))
            if rem.floor is not None:
                out.append(("contract:remuneration_floor", rem.floor))
            if rem.cap is not None:
                out.append(("contract:remuneration_cap", rem.cap))
        return out

    # --- the two accounts at one slot price

    def _before_fee(self, case: SlotCase, core: _Core, slot_cost: Decimal) -> list[Entry]:
        c = self.contract
        lines = {line.key: line for line in case.cost_lines}
        s = c.revenue_desk_share_pct / _HUNDRED
        out: list[Entry] = []
        if s:
            out.append(
                Entry("desk", "gross", "Hub value of the gas sold", core.gross * s, "revenue")
            )
        if s != 1:
            out.append(
                Entry(
                    "owner", "gross", "Hub value of the gas sold", core.gross * (1 - s), "revenue"
                )
            )
        for key, amount in core.in_kind:
            line = lines[key]
            f = line.desk_fraction
            if f:
                out.append(Entry("desk", key, line.label, -amount * f, "in_kind", line.bearer))
            if f != 1:
                out.append(
                    Entry("owner", key, line.label, -amount * (1 - f), "in_kind", line.bearer)
                )
        for key, amount in core.lines:
            line = lines[key]
            if line.pass_through:
                out += [
                    Entry(
                        "desk",
                        key,
                        f"{line.label} (paid for the owner)",
                        -amount,
                        "paid_for_owner",
                        line.bearer,
                    ),
                    Entry(
                        "desk",
                        f"{key}:recharge",
                        f"{line.label} (recharged at cost)",
                        amount,
                        "recharge",
                        line.bearer,
                    ),
                    Entry("owner", key, line.label, -amount, "cost", line.bearer),
                ]
                continue
            f = line.desk_fraction
            if f:
                out.append(Entry("desk", key, line.label, -amount * f, "cost", line.bearer))
            if f != 1:
                out.append(Entry("owner", key, line.label, -amount * (1 - f), "cost", line.bearer))
        if case.cargo.kind != "none":
            out += [
                Entry("desk", "cargo", "Cargo bought from the owner", -core.cargo_cost, "cargo"),
                Entry("owner", "cargo", "Cargo sold to the desk", core.cargo_cost, "cargo"),
            ]
        f = c.slot_desk_fraction
        if f:
            out.append(Entry("desk", "slot", "Slot price", -slot_cost * f, "slot", c.slot_bearer))
        if f != 1:
            out.append(
                Entry("owner", "slot", "Slot price", -slot_cost * (1 - f), "slot", c.slot_bearer)
            )
        return out

    def _profit(self, entries: list[Entry], core: _Core) -> Decimal:
        share = self.contract.remuneration.share
        base = share.above_per_mwh.value * core.e_unl
        if share.of == "revenue":
            return core.revenue - base
        payer = self.contract.remuneration.paid_by
        net = sum(
            (
                e.amount
                for e in entries
                if e.party == payer and (share.include_slot or e.kind != "slot")
            ),
            Decimal(0),
        )
        return net - base

    def _remuneration(self, entries: list[Entry], core: _Core) -> Decimal:
        rem = self.contract.remuneration
        if rem is None:
            return Decimal(0)
        total = Decimal(0)
        for fee in rem.fixed:
            if fee.basis == "per_period":
                qty = Decimal(len(core.days)) / Decimal(fee.period_days)
            else:
                qty = _qty(fee.basis, core)
            total += fee.amount.value * qty
        if rem.share is not None:
            total += rem.share.pct.value / _HUNDRED * max(self._profit(entries, core), Decimal(0))
        if rem.floor is not None:
            total = max(total, rem.floor.value)
        if rem.cap is not None:
            total = min(total, rem.cap.value)
        return total

    def accounts(self, case: SlotCase, core: _Core, slot_cost: Decimal) -> Accounts:
        entries = self._before_fee(case, core, slot_cost)
        amount = self._remuneration(entries, core)
        rem = self.contract.remuneration
        if rem is not None:
            payer, payee = rem.paid_by, "owner" if rem.paid_by == "desk" else "desk"
            label = "Remuneration under the contract"
            entries += [
                Entry(payee, "remuneration", label, amount, "remuneration"),
                Entry(payer, "remuneration", label, -amount, "remuneration"),
            ]
        return Accounts(slot_cost, tuple(entries), amount)

    # --- the bid limit

    def target(self, core: _Core) -> Decimal:
        limit = self.contract.bid_limit
        return limit.minimum.value * _qty(limit.basis, core)

    def _breakpoints(self, case: SlotCase, core: _Core) -> list[Decimal]:
        rem = self.contract.remuneration
        if rem is None or rem.share is None or rem.share.pct.value == 0:
            return []
        p0 = self._profit(self._before_fee(case, core, Decimal(0)), core)
        p1 = self._profit(self._before_fee(case, core, Decimal(1)), core)
        k = p0 - p1
        if k == 0:
            return []
        points = [p0 / k]
        fixed = sum(
            (
                fee.amount.value
                * (
                    Decimal(len(core.days)) / Decimal(fee.period_days)
                    if fee.basis == "per_period"
                    else _qty(fee.basis, core)
                )
                for fee in rem.fixed
            ),
            Decimal(0),
        )
        pct = rem.share.pct.value / _HUNDRED
        for bound in (rem.floor, rem.cap):
            if bound is not None:
                points.append((p0 - (bound.value - fixed) / pct) / k)
        return points

    def solve(self, case: SlotCase, core: _Core) -> tuple[Decimal | None, str]:
        """The bid limit, or None and why: the contract is silent on what it is measured
        against (``""``), the slot price sets no limit, or the minimum is out of reach."""

        against = self.measured_against
        if not against:
            return None, ""
        target = self.target(core)

        def account(slot_cost: Decimal) -> Decimal:
            return self.accounts(case, core, slot_cost).total(against)

        return solve_limit(account, target, self._breakpoints(case, core))

    def limit(self, case: SlotCase, core: _Core) -> Decimal | None:
        return self.solve(case, core)[0]

    def break_even(self, case: SlotCase, core: _Core) -> Decimal | None:
        """The slot price at which the desk nets zero (its margin line, if any, added back);
        None when no slot price does, or the slot price does not move the desk."""

        def desk(slot_cost: Decimal) -> Decimal:
            entries = self.accounts(case, core, slot_cost).of("desk")
            return sum((e.amount for e in entries if e.key != "margin"), Decimal(0))

        return solve_limit(desk, Decimal(0), self._breakpoints(case, core))[0]

    def waterfall(self, case: SlotCase, core: _Core) -> list[tuple[str, str, Decimal]]:
        """The measured party's account at the reference slot price, adding up to it."""

        against = self.measured_against
        bid = core.max_bid
        rows: list[tuple[str, str, Decimal]] = []
        for e in self.accounts(case, core, bid).of(against):
            if e.kind == "slot":
                continue
            if e.kind == "revenue":
                rows.append(
                    (
                        "gross",
                        "Hub value of the slot's energy"
                        if self.contract.revenue_desk_share_pct == 100 and against == "desk"
                        else e.label,
                        e.amount,
                    )
                )
            elif e.kind == "cargo":
                rows.append(("cargo", "Cargo under the offer", e.amount))
            else:
                rows.append((e.key, e.label, e.amount))
        target = self.target(core)
        if target:
            rows.append(("minimum", f"Minimum the {against} keeps", -target))
        room = sum((amount for _, _, amount in rows), Decimal(0))
        if room != bid:
            rows.append(("slot_share", "The other party's share of the slot price", bid - room))
        rows.append(
            (
                "max_bid",
                "Price at target margin"
                if against == "desk"
                else "Slot price limit under the contract",
                bid,
            )
        )
        return rows


#: Why a bid limit has no number: the measured party keeps its minimum whatever the slot costs
#: (the slot price sets no limit), or at no slot price at all (stop: the minimum is out of reach).
NO_LIMIT = "no_limit"
UNREACHABLE = "minimum_unreachable"


def solve_limit(
    f: Callable[[Decimal], Decimal], target: Decimal, breakpoints: Iterable[Decimal]
) -> tuple[Decimal | None, str]:
    """The highest ``x`` where a continuous, non-increasing, piecewise-linear ``f`` is at least
    ``target``, or None with the reason (:data:`NO_LIMIT`, :data:`UNREACHABLE`).

    Between breakpoints ``f`` is a straight line, so two exact evaluations give the line and the
    root on the segment that holds it: no iteration, no tolerance. Where ``f`` is flat at the
    target the highest such ``x`` is the answer (the right end of the flat piece), because the
    party still nets its minimum there. The segments are walked from the right.
    """

    points = sorted(set(breakpoints)) or [Decimal(0)]

    def step(at: Decimal) -> Decimal:
        # A unit step, or one large enough to move a far breakpoint at the context's precision.
        return max(Decimal(1), abs(at))

    right = points[-1]
    f_right = f(right)
    tail = f(right + step(right)) - f_right
    if f_right >= target:
        if tail >= 0:
            return None, NO_LIMIT
        return right + (target - f_right) / (tail / step(right)), ""
    for a, b in reversed(list(zip(points, points[1:], strict=False))):
        fa = f(a)
        if fa >= target:
            fb = f(b)
            return a + (target - fa) * (b - a) / (fb - fa), ""
    left = points[0]
    head = f_right if len(points) == 1 else f(left)
    rise = f(left - step(left)) - head
    if rise <= 0:
        return None, UNREACHABLE
    return left - (target - head) / (rise / step(left)), ""


def solve_decreasing(
    f: Callable[[Decimal], Decimal], target: Decimal, breakpoints: Iterable[Decimal]
) -> Decimal | None:
    """:func:`solve_limit`'s number alone (None when there is none, for either reason)."""

    return solve_limit(f, target, breakpoints)[0]


# ----------------------------------------------------------------------------- around it


def risks(contract: Contract, case: SlotCase) -> list[dict[str, str]]:
    """What the desk is left carrying, derived from the terms (never typed in)."""

    out: list[dict[str, str]] = []
    s = contract.revenue_desk_share_pct
    if s:
        out.append(
            {
                "key": "hub_price",
                "text": f"The desk sells {s} % of the gas at {case.hub}: "
                "it carries that hub price until the hedges are done.",
            }
        )
    rem = contract.remuneration
    if rem is not None and rem.share is not None:
        out.append(
            {
                "key": "profit_share",
                "text": "The desk's remuneration moves with the "
                + ("hub revenue" if rem.share.of == "revenue" else f"{rem.paid_by}'s result")
                + ": hub prices and costs move it.",
            }
        )
    if contract.purchase and case.cargo.kind == "formula":
        out.append(
            {
                "key": "formula",
                "text": f"The cargo price follows {case.cargo.index_hub}: "
                "the formula offsets that part of the hub price risk.",
            }
        )
    if contract.purchase and case.cargo.kind != "none":
        out.append(
            {
                "key": "cargo_payment",
                "text": "The desk pays the owner for the cargo: "
                "credit and financing until the gas is sold.",
            }
        )
        currency = case.cargo.price_currency if case.cargo.kind == "fixed" else case.index_currency
        if currency and currency != case.currency:
            out.append(
                {
                    "key": "fx",
                    "text": f"The cargo is paid in {currency} and the gas is "
                    f"sold in {case.currency}: open exchange risk unless a hedge is "
                    "recorded.",
                }
            )
    if contract.slot_desk_fraction:
        out.append(
            {
                "key": "slot",
                "text": "The desk pays "
                + (
                    "the slot price"
                    if contract.slot_desk_fraction == 1
                    else f"{contract.slot_desk_share_pct} % of the slot price"
                )
                + ".",
            }
        )
    for e in contract.elements:
        if e.pass_through:
            out.append(
                {
                    "key": f"recharge:{e.key}",
                    "text": f"The desk pays {e.label} for the "
                    "owner and recovers it at cost: credit to the owner until then.",
                }
            )
        elif e.bearer != "owner" and e.when != "always":
            out.append(
                {
                    "key": f"timing:{e.key}",
                    "text": f"{e.label} if the ship is {e.when}"
                    + (f" by more than {e.free_days} days" if e.free_days else "")
                    + (
                        " (the desk pays)"
                        if e.bearer == "desk"
                        else f" (the desk pays {e.desk_share_pct} %)"
                    )
                    + ".",
                }
            )
        elif e.bearer != "owner" and e.measure == "per_mwh_sent_out" and e.source != "computed":
            out.append(
                {
                    "key": f"volume:{e.key}",
                    "text": f"{e.label} per MWh sent out falls on "
                    "the desk: less gas sent out moves it.",
                }
            )
    if contract.delivery_term == "FOB" and contract.shipping_borne_by == "desk":
        out.append(
            {
                "key": "shipping",
                "text": "FOB: the desk carries the voyage, boil-off and "
                "demurrage at the load port.",
            }
        )
    return out


def outside_window(case: SlotCase, offset: int) -> tuple[Any, ...]:
    """The send-out days an arrival ``offset`` days late (negative: early) moves outside the
    slot's own window (its first to last send-out day), in order.

    The arithmetic shifts the send-out with the ship; whether the terminal sends out on those
    days under this slot is for the terminal to agree, so every answer that moves days out of
    the window says so.
    """

    first, last = case.days[0], case.days[-1]
    return tuple(day for day in shifted(case.days, offset) if day < first or day > last)


def window_statement(case: SlotCase, offset: int) -> str:
    """In words, what an arrival ``offset`` days off the plan does to the slot's window ("" when
    every send-out day stays inside it)."""

    days = outside_window(case, offset)
    if not days:
        return ""
    late = offset > 0
    edge = case.days[-1] if late else case.days[0]
    return (
        f"A ship {abs(offset)} day{'s' if abs(offset) != 1 else ''} "
        f"{'late' if late else 'early'} moves {len(days)} send-out "
        f"day{'s' if len(days) != 1 else ''} {'past' if late else 'before'} the slot's "
        f"{'last' if late else 'first'} day ({edge.isoformat()}): the figures assume the "
        "terminal sends out on those days under this slot; it must agree, or that gas is "
        "not sent out under the slot."
    )


def timing(
    case: SlotCase, market: Market, offsets: Iterable[int], *, slot_cost: Decimal | None
) -> list[dict[str, Any]]:
    """The answer at each arrival offset (days against the planned date, negative = early).

    Each row: the reference slot price, and both parties' net with the slot paid at
    ``slot_cost`` (the reference price at the planned date, or the auction level). Prices move
    with the days; late and early costs apply as the contract declares them. A day whose prices
    or terms are not held says so instead of a number.
    """

    rows = []
    for offset in offsets:
        moved = replace(case, delay_days=offset)
        outside = len(outside_window(case, offset))
        if not _holds(moved, market):
            rows.append({"offset": offset, "computed": False, "outside_window_days": outside})
            continue
        core = _core(moved, market)
        row: dict[str, Any] = {
            "offset": offset,
            "computed": True,
            "first_day": core.days[0].isoformat(),
            "max_bid": core.max_bid,
            "outside_window_days": outside,
        }
        if moved.settlement is not None and slot_cost is not None:
            accounts = moved.settlement.accounts(moved, core, slot_cost)
            row["desk"] = accounts.total("desk")
            row["owner"] = accounts.total("owner")
        elif slot_cost is not None:
            row["desk"] = core.margin_before_slot - slot_cost
        rows.append(row)
    return rows


@dataclass(frozen=True)
class FxHedge:
    """An exchange hedge a trader recorded (or the firm's records hold): never placed here."""

    amount: Decimal  # in the cargo payment currency
    rate: Decimal  # hub currency per one unit of it
    source: str  # hand | records
    reference: str = ""
    entered_by: str = ""
    entered_at: str = ""


def cargo_payment_currency(case: SlotCase) -> str:
    if case.cargo.kind == "fixed":
        return case.cargo.price_currency
    if case.cargo.kind == "formula":
        return case.index_currency or case.currency
    return case.currency


def fx_schedule(case: SlotCase, core: _Core, hedges: Iterable[FxHedge]) -> dict[str, Any] | None:
    """The desk's exchange exposure on the cargo payment, by send-out day.

    The payment in its own currency is spread over the send-out days by the profile; each day
    is valued at the month's rate. Recorded hedges cover the payment pro rata; the rest is open.
    Exposure is shown, never hedged: nothing here places an exchange trade. None when the
    desk pays nothing in another currency.
    """

    currency = cargo_payment_currency(case)
    if case.cargo.kind == "none" or currency == case.currency:
        return None
    rate = (case.cargo_fx if case.cargo.kind == "fixed" else case.index_fx).value
    if case.cargo.kind == "fixed":
        foreign = core.e_unl * fixed_price_per_mwh(
            case.cargo.fixed_price.value, case.cargo.price_unit
        )
    else:
        foreign = core.e_unl * formula_per_mwh(
            case.cargo.slope.value,
            core.index_value,
            case.cargo.constant.value,
            case.cargo.constant_unit,
        )
    hedges = tuple(hedges)
    recorded = sum((h.amount for h in hedges), Decimal(0))
    covered = min(recorded, foreign) if foreign > 0 else Decimal(0)
    ratio = covered / foreign if foreign else Decimal(0)
    total_w = sum(case.weights)
    rows = []
    for (day, _, _), weight in zip(core.day_rows, case.weights, strict=True):
        amount = foreign * weight / total_w
        rows.append(
            {
                "day": day,
                "amount": amount,
                "value": amount * rate,
                "covered": amount * ratio,
                "open": amount * (1 - ratio),
            }
        )
    open_amount = foreign - covered
    locked = (
        sum((h.amount * h.rate for h in hedges), Decimal(0)) * (covered / recorded)
        if recorded
        else Decimal(0)
    )
    return {
        "currency": currency,
        "rate": rate,
        "rate_source": (case.cargo_fx if case.cargo.kind == "fixed" else case.index_fx).source,
        "payment": foreign,
        "payment_value": foreign * rate,
        "covered": covered,
        "covered_value_at_hedge_rates": locked,
        "open": open_amount,
        "open_value": open_amount * rate,
        "per_one_pct": open_amount * rate / _HUNDRED,
        "over_recorded": recorded - covered,
        "days": rows,
        "hedges": hedges,
        "statement": (
            "Open: the desk carries this exchange risk unless a hedge is recorded."
            if covered == 0
            else "Partly covered by the recorded hedges; the rest is open."
            if open_amount > 0
            else "Covered by the recorded hedges."
        ),
    }


def describe_price(case: SlotCase, core: _Core) -> dict[str, Any] | None:
    """The cargo price worked through: terms, conversion factors and the rate, as stated."""

    cargo = case.cargo
    if cargo.kind == "none":
        return None
    if cargo.kind == "fixed":
        per_mwh, factor = price_per_mwh(cargo.fixed_price.value, cargo.price_unit)
        rate = Decimal(1) if cargo.price_currency == case.currency else case.cargo_fx.value
        return {
            "kind": "fixed",
            "stated": f"{cargo.fixed_price.value} {cargo.price_unit}",
            "per_mwh": per_mwh,
            "currency": cargo.price_currency,
            "factor": factor,
            "rate": rate,
            "rate_source": case.cargo_fx.source,
            "in_hub_currency": core.cargo_price,
        }
    currency = case.index_currency or case.currency
    constant_per_mwh, factor = price_per_mwh(cargo.constant.value, cargo.constant_unit)
    per_mwh = formula_per_mwh(
        cargo.slope.value, core.index_value, cargo.constant.value, cargo.constant_unit
    )
    rate = case.index_fx.value if cargo.index_hub != case.hub else Decimal(1)
    return {
        "kind": "formula",
        "stated": f"{cargo.slope.value} x {cargo.index_hub} + {cargo.constant.value} "
        f"{currency}/{cargo.constant_unit}",
        "index": core.index_value,
        "index_unit": f"{currency}/MWh",
        "constant_per_mwh": constant_per_mwh,
        "factor": factor,
        "per_mwh": per_mwh,
        "currency": currency,
        "rate": rate,
        "rate_source": case.index_fx.source if rate != 1 else "same currency",
        "in_hub_currency": core.cargo_price,
    }


def profile_errors(
    mwh: list[Decimal],
    slot_mwh: Decimal,
    *,
    minimum: Decimal | None = None,
    maximum: Decimal | None = None,
) -> list[str]:
    """What is wrong with a per-day send-out profile, in words (empty when it is usable)."""

    errors = []
    if any(v < 0 for v in mwh):
        errors.append("a day's send-out is below zero")
    total = sum(mwh, Decimal(0))
    if abs(total - slot_mwh) > Decimal("0.001"):
        errors.append(f"the days add up to {total} MWh, the slot is {slot_mwh} MWh")
    for index, value in enumerate(mwh, start=1):
        if minimum is not None and value < minimum:
            errors.append(f"day {index}: {value} MWh is below the terminal's minimum {minimum}")
        if maximum is not None and value > maximum:
            errors.append(f"day {index}: {value} MWh is above the terminal's maximum {maximum}")
    return errors


__all__ = [
    "MEASURES",
    "NO_LIMIT",
    "UNREACHABLE",
    "SOURCES",
    "Accounts",
    "BidLimit",
    "Contract",
    "ContractError",
    "Element",
    "Entry",
    "FixedFee",
    "FxHedge",
    "Remuneration",
    "Settlement",
    "Share",
    "cargo_payment_currency",
    "describe_price",
    "fx_schedule",
    "parse_contract",
    "profile_errors",
    "risks",
    "solve_decreasing",
    "solve_limit",
    "term",
    "timing",
    "outside_window",
    "window_statement",
]
