"""Canonical consolidation adapters from legacy optimizers to ``optimization.whole_book``.

Bridges the legacy standalone circulation models (:mod:`optimization.joint` and
:mod:`optimization.resource_pool`) onto the canonical HiGHS Whole-Book engine
(:mod:`optimization.whole_book`) without breaking existing API or service contracts
(``AGENTS.md`` Rule 4 — no big-bang rewrite).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from eurogas_quant.economics.financing import simple_interest
from eurogas_quant.optimization.joint import JointRequest
from eurogas_quant.optimization.models import SaleOption, SupplyResource
from eurogas_quant.optimization.whole_book import (
    Book,
    Inflow,
    Link,
    Outflow,
    Result,
    Store,
    optimise,
)


def joint_request_to_whole_book(request: JointRequest) -> Book:
    """Translate a legacy :class:`JointRequest` into an equivalent :class:`whole_book.Book`.

    Preserves exact financing cost (:func:`simple_interest`), supply/sale lower and upper
    bounds, transport access gating, and storage operating/terminal bounds and valuation.
    """

    inflows: list[Inflow] = []
    for supply in request.supplies:
        financing = simple_interest(
            max(supply.cost_gbp_mwh, 0.0),
            supply.annual_financing_rate_pct,
            supply.funding_days,
            supply.day_count,
        )
        inflows.append(
            Inflow(
                inflow_id=supply.supply_id,
                kind="contract",
                node=supply.node,
                day=supply.day,
                minimum_mwh=supply.minimum_mwh,
                maximum_mwh=supply.maximum_mwh,
                cost_per_mwh=supply.cost_gbp_mwh + financing,
            )
        )

    outflows: list[Outflow] = [
        Outflow(
            outflow_id=sale.sale_id,
            kind="sale",
            node=sale.node,
            day=sale.day,
            maximum_mwh=sale.maximum_mwh,
            firm_mwh=sale.minimum_mwh,
            value_per_mwh=sale.value_gbp_mwh,
        )
        for sale in request.sales
    ]

    links: list[Link] = []
    for edge in request.transports:
        for day in request.days:
            cap = edge.capacity_by_day[day] if edge.access_confirmed else 0.0
            links.append(
                Link(
                    link_id=edge.edge_id,
                    source=edge.source,
                    target=edge.target,
                    day=day,
                    capacity_mwh=cap,
                    cost_per_mwh=edge.tariff_gbp_mwh,
                )
            )

    stores: list[Store] = [
        Store(
            store_id=st.storage_id,
            node=st.node,
            opening_mwh=st.initial_mwh,
            minimum_mwh=st.minimum_mwh,
            maximum_mwh=st.maximum_mwh,
            injection_limit_mwh=st.injection_limit_mwh,
            withdrawal_limit_mwh=st.withdrawal_limit_mwh,
            injection_cost_per_mwh=st.injection_cost_gbp_mwh,
            withdrawal_cost_per_mwh=st.withdrawal_cost_gbp_mwh,
            closing_minimum_mwh=st.terminal_minimum_mwh,
            closing_value_per_mwh=st.terminal_value_gbp_mwh,
            stock_limits=(
                ((request.days[-1], st.terminal_maximum_mwh),)
                if st.terminal_maximum_mwh < st.maximum_mwh
                else ()
            ),
        )
        for st in request.stores
    ]

    currency = request.currency or request.currency_label().code or "GBP"
    return Book(
        days=request.days,
        currency=currency,
        inflows=tuple(inflows),
        outflows=tuple(outflows),
        links=tuple(links),
        stores=tuple(stores),
    )


def joint_net_value_from_whole_book(request: JointRequest, result: Result) -> float:
    """Reconcile ``whole_book`` value (which marks closing stock) to ``joint`` net value."""

    opening_mark = sum(st.initial_mwh * st.initial_value_gbp_mwh for st in request.stores)
    return result.best.value - opening_mark


def solve_joint_via_whole_book(request: JointRequest) -> Result:
    """Solve a legacy :class:`JointRequest` through the canonical Whole-Book HiGHS LP."""

    return optimise(joint_request_to_whole_book(request))


def resource_pool_to_whole_book(
    resources: Sequence[SupplyResource],
    sale_options: Sequence[SaleOption],
    *,
    accessible_tsos: set[str] | None = None,
    gas_day: date = date(2026, 1, 1),
    currency: str = "GBP",
) -> Book:
    """Translate legacy :class:`SupplyResource` / :class:`SaleOption` lists into a ``Book``.

    Each resource is represented as an inflow at node ``res:<id>`` connected via zero-cost
    eligibility links to every TSO-accessible sale option node ``opt:<id>``.
    """

    inflows: list[Inflow] = []
    links: list[Link] = []
    for res in resources:
        res_node = f"res:{res.resource_id}"
        inflows.append(
            Inflow(
                inflow_id=res.resource_id,
                kind="contract",
                node=res_node,
                day=gas_day,
                minimum_mwh=res.minimum_take_mwh,
                maximum_mwh=res.effective_maximum_mwh,
                cost_per_mwh=res.unit_cost_gbp_mwh,
            )
        )
        for opt in sale_options:
            required = set(res.required_tso_access) | set(opt.required_tso_access)
            if accessible_tsos is not None and not required.issubset(accessible_tsos):
                continue
            links.append(
                Link(
                    link_id=f"pair:{res.resource_id}->{opt.option_id}",
                    source=res_node,
                    target=f"opt:{opt.option_id}",
                    day=gas_day,
                    capacity_mwh=min(res.effective_maximum_mwh, opt.capacity_mwh),
                    cost_per_mwh=0.0,
                )
            )

    outflows: list[Outflow] = [
        Outflow(
            outflow_id=opt.option_id,
            kind="sale",
            node=f"opt:{opt.option_id}",
            day=gas_day,
            maximum_mwh=opt.capacity_mwh,
            firm_mwh=0.0,
            value_per_mwh=opt.sale_price_gbp_mwh - opt.variable_cost_gbp_mwh,
        )
        for opt in sale_options
    ]

    return Book(
        days=(gas_day,),
        currency=currency,
        inflows=tuple(inflows),
        outflows=tuple(outflows),
        links=tuple(links),
    )


def solve_resource_pool_via_whole_book(
    resources: Sequence[SupplyResource],
    sale_options: Sequence[SaleOption],
    *,
    accessible_tsos: set[str] | None = None,
    gas_day: date = date(2026, 1, 1),
    currency: str = "GBP",
) -> Result:
    """Solve a legacy resource-pool problem through the canonical Whole-Book HiGHS LP."""

    book = resource_pool_to_whole_book(
        resources,
        sale_options,
        accessible_tsos=accessible_tsos,
        gas_day=gas_day,
        currency=currency,
    )
    return optimise(book)
