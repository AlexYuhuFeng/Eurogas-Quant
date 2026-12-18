"""Network flow: model integrity, nodal prices and the infeasible/uneconomic split.

Invented two-node network: A --(2 GBP/MWh)--> B. Hand calculations beside each expectation.
"""

from __future__ import annotations

import pytest

from eurogas_quant.optimization.models import NetworkEdge
from eurogas_quant.optimization.network_flow import (
    FlowDemand,
    FlowSupply,
    optimize_network_flow,
)

AB = NetworkEdge("AB", "A", "B", 2.0, 100.0)


def test_a_self_loop_edge_is_refused_rather_than_solved_without_mass_balance() -> None:
    with pytest.raises(ValueError, match="two different nodes: AA"):
        optimize_network_flow(
            [AB, NetworkEdge("AA", "A", "A", 0.0, 10.0)],
            [FlowSupply("A", 200.0, 10.0)],
            [FlowDemand("B", 50.0, 30.0)],
        )


def test_nodal_shadow_prices_are_the_value_of_one_more_mwh_at_the_node() -> None:
    # Supply long: one more MWh at A saves buying one at 10; at B it saves 10 + 2 tariff.
    long = optimize_network_flow(
        [AB], [FlowSupply("A", 200.0, 10.0)], [FlowDemand("B", 50.0, 30.0)]
    )
    assert dict(long.nodal_shadow_prices_gbp_mwh) == {"A": 10.0, "B": 12.0}
    # 50 MWh x (30 - 10 - 2) = 900 GBP.
    assert long.total_objective_gbp == 900.0
    # Supply short (20 of 50 MWh): one more MWh at B serves demand worth 30; at A, 30 - 2 = 28.
    short = optimize_network_flow(
        [AB], [FlowSupply("A", 20.0, 10.0)], [FlowDemand("B", 50.0, 30.0)]
    )
    assert dict(short.nodal_shadow_prices_gbp_mwh) == {"A": 28.0, "B": 30.0}
    assert short.infeasible_demand_mwh == 30.0
    assert short.uneconomic_demand_mwh == 0.0


def test_unserved_demand_is_split_into_undeliverable_and_loss_making() -> None:
    # 50 MWh required at 5 GBP/MWh, delivered cost 10 + 2 = 12: every MWh loses 7, so the plan
    # serves none. The 30 MWh edge can carry 30 (uneconomic); the other 20 cannot be delivered.
    capped = NetworkEdge("AB", "A", "B", 2.0, 30.0)
    result = optimize_network_flow(
        [capped], [FlowSupply("A", 200.0, 10.0)], [FlowDemand("B", 50.0, 5.0)]
    )

    assert result.status == "infeasible"
    assert result.served_demand_mwh == 0.0
    assert result.infeasible_demand_mwh == 20.0
    assert result.uneconomic_demand_mwh == 30.0
