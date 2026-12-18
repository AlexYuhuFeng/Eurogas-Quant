"""Joint network: a request the circulation solver cannot take is refused when it is made.

Invented nodes and quantities.
"""

from __future__ import annotations

import random
from datetime import date, timedelta

import pytest
from pydantic import ValidationError

from eurogas_quant.optimization import joint
from eurogas_quant.optimization.circulation import MAX_ARCS, MAX_NODES
from eurogas_quant.optimization.joint import JointRequest

DAY0 = date(2026, 1, 5)


def _days(n: int) -> tuple[date, ...]:
    return tuple(DAY0 + timedelta(days=i) for i in range(n))


def _transport(i: int, days: tuple[date, ...], source: str, target: str) -> dict:
    return {
        "edge_id": f"e{i}",
        "source": source,
        "target": target,
        "capacity_by_day": {day: 10.0 for day in days},
        "tariff_gbp_mwh": 1.0,
        "access_confirmed": True,
    }


def _store(i: int, node: str) -> dict:
    return {
        "storage_id": f"s{i}",
        "node": node,
        "initial_mwh": 10.0,
        "minimum_mwh": 0.0,
        "maximum_mwh": 50.0,
        "injection_limit_mwh": 5.0,
        "withdrawal_limit_mwh": 5.0,
        "injection_cost_gbp_mwh": 0.1,
        "withdrawal_cost_gbp_mwh": 0.1,
        "terminal_minimum_mwh": 0.0,
        "terminal_maximum_mwh": 50.0,
        "terminal_value_gbp_mwh": 20.0,
        "initial_value_gbp_mwh": 20.0,
    }


def test_network_size_counts_exactly_the_arcs_and_nodes_the_solver_receives(monkeypatch) -> None:
    captured: dict[str, int] = {}

    def capture(arcs, checkpoint=lambda: None):
        captured["arcs"] = len(arcs)
        captured["nodes"] = len({node for arc in arcs for node in (arc.source, arc.target)})
        return {"status": "infeasible", "flows": {}, "cost": None}

    monkeypatch.setattr(joint, "solve_circulation", capture)
    rng = random.Random(3)
    nodes = ["A", "B", "C", "D"]
    for _ in range(25):
        days = _days(rng.randint(1, 5))
        request = JointRequest(
            days=days,
            supplies=tuple(
                {
                    "supply_id": f"p{i}",
                    "node": rng.choice(nodes),
                    "day": rng.choice(days),
                    "maximum_mwh": 10.0,
                    "cost_gbp_mwh": 5.0,
                    "annual_financing_rate_pct": 0.0,
                    "funding_days": 0,
                    "day_count": "ACT/365F",
                }
                for i in range(rng.randint(0, 4))
            ),
            sales=tuple(
                {
                    "sale_id": f"k{i}",
                    "node": rng.choice(nodes),
                    "day": rng.choice(days),
                    "maximum_mwh": 10.0,
                    "value_gbp_mwh": 9.0,
                }
                for i in range(rng.randint(0, 4))
            ),
            transports=tuple(
                _transport(i, days, *rng.sample(nodes, 2)) for i in range(rng.randint(0, 3))
            ),
            stores=tuple(_store(i, rng.choice(nodes)) for i in range(rng.randint(0, 2))),
        )
        joint.optimize_joint(request)
        assert request.network_size() == (captured["arcs"], captured["nodes"])


def test_a_request_larger_than_the_solver_takes_is_refused_at_submission() -> None:
    days = _days(31)
    # 32 edges between distinct node pairs over 31 days: 32 x 31 + 1 = 993 arcs, but
    # 64 nodes x 31 days + source + sink = 1,986 nodes, beyond the solver's 512.
    with pytest.raises(ValidationError, match=f"at most {MAX_ARCS} arcs and {MAX_NODES} nodes"):
        JointRequest(
            days=days,
            supplies=(),
            sales=(),
            transports=tuple(_transport(i, days, f"N{i}", f"M{i}") for i in range(32)),
        )
    # Seven days of the same network: 32 x 7 + 1 = 225 arcs, 64 x 7 + 2 = 450 nodes. Accepted.
    request = JointRequest(
        days=_days(7),
        supplies=(),
        sales=(),
        transports=tuple(_transport(i, _days(7), f"N{i}", f"M{i}") for i in range(32)),
    )
    assert request.network_size() == (225, 450)
