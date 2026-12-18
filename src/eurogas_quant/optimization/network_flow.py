"""Shared-capacity natural-gas network flow optimization."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ._validation import require_finite, validate_network_edges
from .models import NetworkEdge, OptimizationStatus

_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class FlowSupply:
    """One supply node in the shared-capacity flow model.

    Attributes:
        node: Node id.
        available_mwh: Available volume, MWh.
        unit_cost_gbp_mwh: Unit cost, GBP/MWh.
        supply_id: Optional stable business id; generated when absent so a
            caller can reconstruct per-supply usage after optimization.
    """

    node: str
    available_mwh: float
    unit_cost_gbp_mwh: float = 0.0
    supply_id: str | None = None


@dataclass(frozen=True, slots=True)
class FlowDemand:
    """One demand node in the shared-capacity flow model.

    Attributes:
        node: Node id.
        required_mwh: Required volume, MWh.
        value_gbp_mwh: Value per MWh (objective coefficient).
        demand_id: Optional stable business id; generated when absent so a
            caller can reconstruct per-demand service after optimization.
        optional: True when this demand is an upper bound rather than a
            mandatory requirement. Optional demand volume does not make the
            result ``feasible``/``infeasible`` when it is left unsold.
    """

    node: str
    required_mwh: float
    value_gbp_mwh: float = 0.0
    demand_id: str | None = None
    optional: bool = False


@dataclass(frozen=True, slots=True)
class EdgeFlow:
    """Flow quantity on one network edge.

    Attributes:
        edge_id: Edge id.
        quantity_mwh: Flow volume, MWh.
    """

    edge_id: str
    quantity_mwh: float


@dataclass(frozen=True, slots=True)
class SupplyUsage:
    """Final usage of one supply arc.

    Attributes:
        supply_id: Stable business id (or generated fallback).
        node: Node id.
        quantity_mwh: Volume sourced from this supply, MWh.
    """

    supply_id: str
    node: str
    quantity_mwh: float


@dataclass(frozen=True, slots=True)
class DemandService:
    """Final service of one demand arc.

    Attributes:
        demand_id: Stable business id (or generated fallback).
        node: Node id.
        quantity_mwh: Volume served to this demand, MWh.
    """

    demand_id: str
    node: str
    quantity_mwh: float


@dataclass(frozen=True, slots=True)
class NetworkFlowResult:
    """Shared-capacity flow optimization result.

    Attributes:
        status: Optimization status.
        served_demand_mwh: Served demand, MWh.
        unserved_demand_mwh: Unserved demand, MWh.
        total_network_cost_gbp: Total network cost.
        total_objective_gbp: Total objective value.
        edge_flows: Per-edge flows.
        supply_usage: Final per-supply usage (empty for callers that only
            inspect edge flows).
        demand_service: Final per-demand service.
        warnings: Aggregated warnings.
        human_review_required: Always True.
    """

    status: OptimizationStatus
    served_demand_mwh: float
    unserved_demand_mwh: float
    total_network_cost_gbp: float
    total_objective_gbp: float
    edge_flows: tuple[EdgeFlow, ...]
    supply_usage: tuple[SupplyUsage, ...] = ()
    demand_service: tuple[DemandService, ...] = ()
    warnings: tuple[str, ...] = ()
    human_review_required: bool = True
    #: Of the unserved required demand: what the network cannot deliver at any price, and
    #: what it could deliver but only at a loss (left unserved by the value-maximising plan).
    infeasible_demand_mwh: float = 0.0
    uneconomic_demand_mwh: float = 0.0
    solver_backend: str = "highs_lp"
    nodal_shadow_prices_gbp_mwh: tuple[tuple[str, float], ...] = ()


@dataclass(slots=True)
class _ResidualArc:
    target: int
    reverse_index: int
    capacity: float
    unit_cost: float


@dataclass(frozen=True, slots=True)
class _ArcReference:
    source: int
    arc_index: int
    initial_capacity: float


def optimize_network_flow(
    edges: list[NetworkEdge],
    supplies: list[FlowSupply],
    demands: list[FlowDemand],
    *,
    accessible_tsos: set[str] | None = None,
) -> NetworkFlowResult:
    """Maximize portfolio net value; unserved required demand is infeasible or uneconomic.

    The flow is the value-maximising one (:func:`_optimize`). When required demand is left
    unserved, a second solve that routes required demand at any cost tells the two causes
    apart: what even that cannot deliver is ``infeasible_demand_mwh`` (no capacity or
    supply); the rest is ``uneconomic_demand_mwh`` (deliverable, only at a loss). With none
    infeasible the status is ``uneconomic``, not ``infeasible`` (quant review 2026-11-26).
    """

    from dataclasses import replace

    result = _optimize(edges, supplies, demands, accessible_tsos=accessible_tsos)
    required = sum(0.0 if demand.optional else demand.required_mwh for demand in demands)
    tolerance = _scale_tolerance(required)
    if result.unserved_demand_mwh <= tolerance:
        return result
    forced = _optimize(
        edges, supplies, demands, accessible_tsos=accessible_tsos, force_required=True
    )
    infeasible = min(forced.unserved_demand_mwh, result.unserved_demand_mwh)
    uneconomic = max(result.unserved_demand_mwh - infeasible, 0.0)
    warnings = list(result.warnings)
    status: OptimizationStatus = result.status
    if infeasible > tolerance:
        warnings.append("REQUIRED_DEMAND_NOT_DELIVERABLE")
    else:
        status = "uneconomic"
    if uneconomic > tolerance:
        warnings.append("REQUIRED_DEMAND_UNECONOMIC")
    return replace(
        result,
        status=status,
        warnings=tuple(warnings),
        infeasible_demand_mwh=_clean_number(infeasible if infeasible > tolerance else 0.0),
        uneconomic_demand_mwh=_clean_number(uneconomic if uneconomic > tolerance else 0.0),
    )


def _optimize(
    edges: list[NetworkEdge],
    supplies: list[FlowSupply],
    demands: list[FlowDemand],
    *,
    accessible_tsos: set[str] | None = None,
    force_required: bool = False,
) -> NetworkFlowResult:
    """Maximize portfolio net value on a shared directed gas network.

    With ``force_required`` every required (not optional) demand arc carries a premium
    larger than any path's cost, so required demand is routed wherever the network can
    deliver it, whatever the margin (used only to tell infeasible from uneconomic).

    The model is a linear, single-natural-gas-commodity minimum-cost flow. A
    super-source arc carries each supply acquisition cost, each physical edge
    carries its tariff, and each demand-to-super-sink arc carries negative sale
    value. Successive shortest augmenting paths operate on a residual graph
    containing reverse arcs, so an earlier allocation can be cancelled and
    rerouted when that improves the portfolio result.

    Strictly negative-margin flow is optional and therefore not routed.
    Zero-margin flow is routed deterministically.
    """

    _validate_inputs(edges, supplies, demands)
    active_edges = sorted(
        (
            edge
            for edge in edges
            if edge.enabled
            and edge.available_capacity_mwh > _TOLERANCE
            and (accessible_tsos is None or edge.tso is None or edge.tso in accessible_tsos)
        ),
        key=lambda edge: (edge.edge_id, edge.source, edge.target, edge.tso or ""),
    )
    ordered_supplies = sorted(
        supplies,
        key=lambda item: (
            item.node,
            item.unit_cost_gbp_mwh,
            item.available_mwh,
            item.supply_id or "",
        ),
    )
    ordered_demands = sorted(
        demands,
        key=lambda item: (
            item.node,
            item.value_gbp_mwh,
            item.required_mwh,
            item.demand_id or "",
            item.optional,
        ),
    )

    node_names = sorted(
        {
            *(edge.source for edge in active_edges),
            *(edge.target for edge in active_edges),
            *(item.node for item in ordered_supplies),
            *(item.node for item in ordered_demands),
        }
    )

    if _highs_available():
        return _solve_flow_highs(
            active_edges,
            ordered_supplies,
            ordered_demands,
            node_names,
            force_required=force_required,
        )

    return _solve_flow_bellman_ford(
        active_edges,
        ordered_supplies,
        ordered_demands,
        node_names,
        force_required=force_required,
    )


def _highs_available() -> bool:
    try:
        import highspy  # noqa: F401

        return True
    except ImportError:
        return False


def _solve_flow_highs(
    active_edges: list[NetworkEdge],
    ordered_supplies: list[FlowSupply],
    ordered_demands: list[FlowDemand],
    node_names: list[str],
    *,
    force_required: bool = False,
) -> NetworkFlowResult:
    """Solve shared-capacity min-cost gas flow via HiGHS C++ LP (ADR Decision 42).

    Phase 1 maximizes portfolio net value (with ``force_required`` premium when diagnosing
    infeasible vs uneconomic demand). When unserved demand remains and zero-margin routes
    may exist, Phase 2 maximizes served demand subject to preserving the exact optimal
    Phase 1 objective, so zero-margin flow is routed deterministically while strictly
    negative-margin flow is never routed.
    """

    import highspy

    n_edges = len(active_edges)
    n_supplies = len(ordered_supplies)
    n_demands = len(ordered_demands)
    n_vars = n_edges + n_supplies + n_demands
    n_nodes = len(node_names)

    supply_ids = [
        supply.supply_id or f"supply:{supply.node}:{index}"
        for index, supply in enumerate(ordered_supplies)
    ]
    demand_ids = [
        demand.demand_id or f"demand:{demand.node}:{index}"
        for index, demand in enumerate(ordered_demands)
    ]

    if n_vars == 0 or n_nodes == 0:
        return _build_result(
            active_edges=active_edges,
            ordered_supplies=ordered_supplies,
            supply_ids=supply_ids,
            ordered_demands=ordered_demands,
            demand_ids=demand_ids,
            edge_flows={edge.edge_id: 0.0 for edge in active_edges},
            supply_values=[0.0] * n_supplies,
            demand_values=[0.0] * n_demands,
            nodal_shadow_prices=(),
            solver_backend="highs_lp",
        )

    premium = (
        1.0
        + sum(abs(edge.tariff_gbp_mwh) for edge in active_edges)
        + sum(abs(item.unit_cost_gbp_mwh) for item in ordered_supplies)
        + sum(abs(item.value_gbp_mwh) for item in ordered_demands)
    )

    col_costs: list[float] = []
    col_lower: list[float] = []
    col_upper: list[float] = []

    for edge in active_edges:
        col_costs.append(-edge.tariff_gbp_mwh)
        col_lower.append(0.0)
        col_upper.append(edge.available_capacity_mwh)
    for supply in ordered_supplies:
        col_costs.append(-supply.unit_cost_gbp_mwh)
        col_lower.append(0.0)
        col_upper.append(supply.available_mwh)
    for demand in ordered_demands:
        forced = force_required and not demand.optional
        col_costs.append(demand.value_gbp_mwh + (premium if forced else 0.0))
        col_lower.append(0.0)
        col_upper.append(demand.required_mwh)

    # Build sparse flow-conservation rows (one per node):
    #   sum_{s at v} s + sum_{e entering v} x_e - sum_{e leaving v} x_e - sum_{d at v} d = 0
    node_idx = {name: i for i, name in enumerate(node_names)}
    row_entries: list[list[tuple[int, float]]] = [[] for _ in range(n_nodes)]

    for idx, edge in enumerate(active_edges):
        row_entries[node_idx[edge.source]].append((idx, -1.0))
        row_entries[node_idx[edge.target]].append((idx, 1.0))
    for idx, supply in enumerate(ordered_supplies):
        row_entries[node_idx[supply.node]].append((n_edges + idx, 1.0))
    for idx, demand in enumerate(ordered_demands):
        row_entries[node_idx[demand.node]].append((n_edges + n_supplies + idx, -1.0))

    row_starts: list[int] = []
    row_indices: list[int] = []
    row_values: list[float] = []
    for entries in row_entries:
        row_starts.append(len(row_indices))
        for col, coeff in entries:
            row_indices.append(col)
            row_values.append(coeff)

    from eurogas_quant.core.numeric_threads import new_highs

    # Silent and on the one documented thread setting (core.numeric_threads).
    h = new_highs(highspy)
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)
    added_cols = h.addCols(n_vars, col_costs, col_lower, col_upper, 0, [], [], [])
    added_rows = h.addRows(
        n_nodes,
        [0.0] * n_nodes,
        [0.0] * n_nodes,
        len(row_indices),
        row_starts,
        row_indices,
        row_values,
    )
    # A refused column or row leaves a model without its bounds or mass balance that still
    # solves "optimal"; never read a flow from it.
    if highspy.HighsStatus.kError in (added_cols, added_rows):
        raise RuntimeError("HiGHS refused the network flow model (bounds or mass balance)")

    h.run()
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(f"HiGHS network flow LP failed: {h.getModelStatus()}")

    sol = h.getSolution()
    col_val = list(sol.col_value)
    col_dual = list(sol.col_dual)
    row_dual = list(sol.row_dual)

    # Phase 2: route any remaining zero-margin demand deterministically on the exact
    # Phase-1 optimal face. By strong duality (Ax = 0 => c^T x = r^T x), fixing every
    # variable with a strictly non-zero reduced cost r_j to its Phase-1 bound preserves
    # the exact Phase-1 objective without introducing tolerance slack onto negative-margin arcs.
    total_demand_cap = sum(d.required_mwh for d in ordered_demands)
    served_phase1 = sum(max(0.0, col_val[n_edges + n_supplies + i]) for i in range(n_demands))
    if not force_required and n_demands > 0 and total_demand_cap - served_phase1 > _TOLERANCE:
        dual_tol = 1e-7
        for i in range(n_vars):
            rc = float(col_dual[i])
            if rc < -dual_tol:
                h.changeColBounds(i, col_lower[i], col_lower[i])
            elif rc > dual_tol:
                h.changeColBounds(i, col_upper[i], col_upper[i])
            h.changeColCost(i, 1.0 if i >= n_edges + n_supplies else 0.0)
        h.run()
        if h.getModelStatus() == highspy.HighsModelStatus.kOptimal:
            col_val = list(h.getSolution().col_value)

    edge_flows = {
        edge.edge_id: _clean_number(max(0.0, col_val[idx])) for idx, edge in enumerate(active_edges)
    }
    supply_values = [_clean_number(max(0.0, col_val[n_edges + idx])) for idx in range(n_supplies)]
    demand_values = [
        _clean_number(max(0.0, col_val[n_edges + n_supplies + idx])) for idx in range(n_demands)
    ]
    shadows = tuple((name, round(float(-row_dual[idx]), 6)) for idx, name in enumerate(node_names))
    return _build_result(
        active_edges=active_edges,
        ordered_supplies=ordered_supplies,
        supply_ids=supply_ids,
        ordered_demands=ordered_demands,
        demand_ids=demand_ids,
        edge_flows=edge_flows,
        supply_values=supply_values,
        demand_values=demand_values,
        nodal_shadow_prices=shadows,
        solver_backend="highs_lp",
    )


def _solve_flow_bellman_ford(
    active_edges: list[NetworkEdge],
    ordered_supplies: list[FlowSupply],
    ordered_demands: list[FlowDemand],
    node_names: list[str],
    *,
    force_required: bool = False,
) -> NetworkFlowResult:
    """Pure-Python successive shortest augmenting paths fallback."""

    super_source = 0
    super_sink = 1
    node_index = {name: index + 2 for index, name in enumerate(node_names)}
    graph: list[list[_ResidualArc]] = [[] for _ in range(len(node_names) + 2)]

    edge_references: dict[str, tuple[NetworkEdge, _ArcReference]] = {}
    for edge in active_edges:
        source = node_index[edge.source]
        arc_index = _add_residual_arc(
            graph,
            source,
            node_index[edge.target],
            edge.available_capacity_mwh,
            edge.tariff_gbp_mwh,
        )
        edge_references[edge.edge_id] = (
            edge,
            _ArcReference(source, arc_index, edge.available_capacity_mwh),
        )

    supply_references: list[tuple[FlowSupply, str, _ArcReference]] = []
    for index, supply in enumerate(ordered_supplies):
        arc_index = _add_residual_arc(
            graph,
            super_source,
            node_index[supply.node],
            supply.available_mwh,
            supply.unit_cost_gbp_mwh,
        )
        supply_references.append(
            (
                supply,
                supply.supply_id or f"supply:{supply.node}:{index}",
                _ArcReference(super_source, arc_index, supply.available_mwh),
            )
        )

    premium = (
        1.0
        + sum(abs(edge.tariff_gbp_mwh) for edge in active_edges)
        + sum(abs(item.unit_cost_gbp_mwh) for item in ordered_supplies)
        + sum(abs(item.value_gbp_mwh) for item in ordered_demands)
    )
    demand_references: list[tuple[FlowDemand, str, _ArcReference]] = []
    for index, demand in enumerate(ordered_demands):
        source = node_index[demand.node]
        forced = force_required and not demand.optional
        arc_index = _add_residual_arc(
            graph,
            source,
            super_sink,
            demand.required_mwh,
            -demand.value_gbp_mwh - (premium if forced else 0.0),
        )
        demand_references.append(
            (
                demand,
                demand.demand_id or f"demand:{demand.node}:{index}",
                _ArcReference(source, arc_index, demand.required_mwh),
            )
        )

    while True:
        path = _shortest_residual_path(graph, super_source, super_sink)
        if path is None:
            break
        path_cost, predecessors = path
        if path_cost > _TOLERANCE:
            break
        quantity = _path_capacity(graph, predecessors, super_source, super_sink)
        if quantity <= _TOLERANCE:
            raise RuntimeError("Residual path has no augmentable capacity")
        _augment_path(graph, predecessors, super_source, super_sink, quantity)

    edge_flows = {
        edge_id: _flow_on_reference(graph, reference)
        for edge_id, (_, reference) in edge_references.items()
    }
    supply_values = [_flow_on_reference(graph, ref) for _, _, ref in supply_references]
    demand_values = [_flow_on_reference(graph, ref) for _, _, ref in demand_references]
    return _build_result(
        active_edges=active_edges,
        ordered_supplies=ordered_supplies,
        supply_ids=[sid for _, sid, _ in supply_references],
        ordered_demands=ordered_demands,
        demand_ids=[did for _, did, _ in demand_references],
        edge_flows=edge_flows,
        supply_values=supply_values,
        demand_values=demand_values,
        nodal_shadow_prices=(),
        solver_backend="bellman_ford",
    )


def _build_result(
    *,
    active_edges: list[NetworkEdge],
    ordered_supplies: list[FlowSupply],
    supply_ids: list[str],
    ordered_demands: list[FlowDemand],
    demand_ids: list[str],
    edge_flows: dict[str, float],
    supply_values: list[float],
    demand_values: list[float],
    nodal_shadow_prices: tuple[tuple[str, float], ...],
    solver_backend: str,
) -> NetworkFlowResult:
    supply_usage = list(zip(ordered_supplies, supply_values, strict=True))
    demand_service = list(zip(ordered_demands, demand_values, strict=True))
    _validate_final_flow(
        active_edges,
        edge_flows,
        supply_usage,
        demand_service,
    )

    served = sum(demand_values)
    required = sum(0.0 if demand.optional else demand.required_mwh for demand in ordered_demands)
    served_required = sum(quantity for demand, quantity in demand_service if not demand.optional)
    unserved = max(required - served_required, 0.0)
    supply_cost = sum(quantity * supply.unit_cost_gbp_mwh for supply, quantity in supply_usage)
    pipeline_cost = sum(edge_flows[edge.edge_id] * edge.tariff_gbp_mwh for edge in active_edges)
    total_cost = supply_cost + pipeline_cost
    total_value = sum(quantity * demand.value_gbp_mwh for demand, quantity in demand_service)

    tolerance = _scale_tolerance(required)
    status: OptimizationStatus
    if unserved <= tolerance:
        status = "optimal"
    elif served > tolerance:
        status = "feasible"
    else:
        status = "infeasible"
    warnings = () if unserved <= tolerance else ("UNSERVED_DEMAND_REMAINS",)

    return NetworkFlowResult(
        status=status,
        served_demand_mwh=_clean_number(served),
        unserved_demand_mwh=_clean_number(unserved),
        total_network_cost_gbp=_clean_number(total_cost),
        total_objective_gbp=_clean_number(total_value - total_cost),
        edge_flows=tuple(
            EdgeFlow(edge_id, _clean_number(quantity))
            for edge_id, quantity in sorted(edge_flows.items())
            if quantity > tolerance
        ),
        supply_usage=tuple(
            SupplyUsage(
                supply_id=supply_id,
                node=supply.node,
                quantity_mwh=_clean_number(quantity),
            )
            for supply, supply_id, quantity in zip(
                ordered_supplies, supply_ids, supply_values, strict=True
            )
            if quantity > tolerance
        ),
        demand_service=tuple(
            DemandService(
                demand_id=demand_id,
                node=demand.node,
                quantity_mwh=_clean_number(quantity),
            )
            for demand, demand_id, quantity in zip(
                ordered_demands, demand_ids, demand_values, strict=True
            )
            if quantity > tolerance
        ),
        warnings=warnings,
        solver_backend=solver_backend,
        nodal_shadow_prices_gbp_mwh=nodal_shadow_prices,
    )


def _validate_inputs(
    edges: list[NetworkEdge],
    supplies: list[FlowSupply],
    demands: list[FlowDemand],
) -> None:
    validate_network_edges(edges)
    for edge in edges:
        if edge.source == edge.target:
            # A self-loop moves no gas, and its two entries in one node's balance row made HiGHS
            # refuse every row, so the LP solved with no mass balance at all.
            raise ValueError(f"edge must join two different nodes: {edge.edge_id}")

    for supply in supplies:
        if not supply.node.strip():
            raise ValueError("supply node must not be empty")
        require_finite(supply.available_mwh, f"supply at {supply.node}")
        require_finite(supply.unit_cost_gbp_mwh, f"supply cost at {supply.node}")
        if supply.available_mwh < 0:
            raise ValueError(f"supply must be non-negative: {supply.node}")

    for demand in demands:
        if not demand.node.strip():
            raise ValueError("demand node must not be empty")
        require_finite(demand.required_mwh, f"demand at {demand.node}")
        require_finite(demand.value_gbp_mwh, f"demand value at {demand.node}")
        if demand.required_mwh < 0:
            raise ValueError(f"demand must be non-negative: {demand.node}")


def _add_residual_arc(
    graph: list[list[_ResidualArc]],
    source: int,
    target: int,
    capacity: float,
    unit_cost: float,
) -> int:
    forward_index = len(graph[source])
    reverse_index = len(graph[target])
    graph[source].append(
        _ResidualArc(
            target=target,
            reverse_index=reverse_index,
            capacity=capacity,
            unit_cost=unit_cost,
        )
    )
    graph[target].append(
        _ResidualArc(
            target=source,
            reverse_index=forward_index,
            capacity=0.0,
            unit_cost=-unit_cost,
        )
    )
    return forward_index


def _shortest_residual_path(
    graph: list[list[_ResidualArc]],
    source: int,
    target: int,
) -> tuple[float, list[tuple[int, int] | None]] | None:
    """Return a deterministic shortest path in a residual graph with negative arcs."""

    distances = [float("inf")] * len(graph)
    predecessors: list[tuple[int, int] | None] = [None] * len(graph)
    distances[source] = 0.0

    for _ in range(len(graph) - 1):
        changed = False
        for node, arcs in enumerate(graph):
            if math.isinf(distances[node]):
                continue
            for arc_index, arc in enumerate(arcs):
                if arc.capacity <= _TOLERANCE:
                    continue
                candidate = distances[node] + arc.unit_cost
                if candidate < distances[arc.target] - _TOLERANCE:
                    distances[arc.target] = candidate
                    predecessors[arc.target] = (node, arc_index)
                    changed = True
        if not changed:
            break

    for node, arcs in enumerate(graph):
        if math.isinf(distances[node]):
            continue
        for arc in arcs:
            if arc.capacity <= _TOLERANCE:
                continue
            if distances[node] + arc.unit_cost < distances[arc.target] - _TOLERANCE:
                raise RuntimeError("Negative residual cycle detected")

    if math.isinf(distances[target]):
        return None
    return distances[target], predecessors


def _path_capacity(
    graph: list[list[_ResidualArc]],
    predecessors: list[tuple[int, int] | None],
    source: int,
    target: int,
) -> float:
    capacity = float("inf")
    cursor = target
    visited: set[int] = set()
    while cursor != source:
        if cursor in visited:
            raise RuntimeError("Residual predecessor chain contains a cycle")
        visited.add(cursor)
        predecessor = predecessors[cursor]
        if predecessor is None:
            raise RuntimeError("Residual predecessor chain is incomplete")
        previous, arc_index = predecessor
        capacity = min(capacity, graph[previous][arc_index].capacity)
        cursor = previous
    return capacity


def _augment_path(
    graph: list[list[_ResidualArc]],
    predecessors: list[tuple[int, int] | None],
    source: int,
    target: int,
    quantity: float,
) -> None:
    cursor = target
    while cursor != source:
        predecessor = predecessors[cursor]
        if predecessor is None:
            raise RuntimeError("Residual predecessor chain is incomplete")
        previous, arc_index = predecessor
        arc = graph[previous][arc_index]
        reverse = graph[arc.target][arc.reverse_index]
        arc.capacity = max(arc.capacity - quantity, 0.0)
        reverse.capacity += quantity
        cursor = previous


def _flow_on_reference(
    graph: list[list[_ResidualArc]],
    reference: _ArcReference,
) -> float:
    residual_capacity = graph[reference.source][reference.arc_index].capacity
    return _clean_number(reference.initial_capacity - residual_capacity)


def _validate_final_flow(
    edges: list[NetworkEdge],
    edge_flows: dict[str, float],
    supply_usage: list[tuple[FlowSupply, float]],
    demand_service: list[tuple[FlowDemand, float]],
) -> None:
    total_volume = sum(quantity for _, quantity in supply_usage)
    tolerance = _scale_tolerance(total_volume)
    balance: dict[str, float] = {}

    for supply, quantity in supply_usage:
        if quantity < -tolerance or quantity > supply.available_mwh + tolerance:
            raise RuntimeError(f"Supply bound violated at {supply.node}")
        balance[supply.node] = balance.get(supply.node, 0.0) + quantity
    for demand, quantity in demand_service:
        if quantity < -tolerance or quantity > demand.required_mwh + tolerance:
            raise RuntimeError(f"Demand bound violated at {demand.node}")
        balance[demand.node] = balance.get(demand.node, 0.0) - quantity
    for edge in edges:
        quantity = edge_flows[edge.edge_id]
        if quantity < -tolerance or quantity > edge.available_capacity_mwh + tolerance:
            raise RuntimeError(f"Physical edge capacity violated: {edge.edge_id}")
        balance[edge.source] = balance.get(edge.source, 0.0) - quantity
        balance[edge.target] = balance.get(edge.target, 0.0) + quantity

    violations = {node: value for node, value in balance.items() if abs(value) > tolerance}
    if violations:
        detail = ", ".join(f"{node}={value:.12g}" for node, value in sorted(violations.items()))
        raise RuntimeError(f"Flow conservation failed: {detail}")


def _scale_tolerance(volume: float) -> float:
    return max(_TOLERANCE, abs(volume) * 1e-9)


def _clean_number(value: float) -> float:
    return 0.0 if abs(value) <= _TOLERANCE else float(value)
