"""Explicit mathematical boundaries for the supported engines."""

from __future__ import annotations


def engine_catalog() -> list[dict[str, object]]:
    return [
        {
            "engine": "resource-pool-commercial",
            "scope": "single-day bipartite allocation",
            "constraints": ["per-contract financing", "sale capacity", "TSO access", "currency"],
            "solver": "residual minimum-cost flow",
            "shared_network": False,
        },
        {
            "engine": "resource-pool-phase-two",
            "scope": "single-day separable allocation",
            "constraints": ["minimum take", "resource maximum", "sale capacity", "TSO access"],
            "solver": "bounded-circulation/1",
            "shared_network": False,
        },
        {
            "engine": "joint-network-storage",
            "scope": "multi-day energy-conserving network",
            "constraints": [
                "minimum take/sales",
                "shared edges",
                "inventory continuity",
                "terminal inventory",
                "per-contract financing",
                "confirmed access",
            ],
            "solver": "bounded-circulation/1",
            "shared_network": True,
            "unsupported": [
                "multiplicative losses",
                "stochastic optimization",
                "integer commitments",
            ],
        },
        {
            "engine": "whole-book",
            "scope": "multi-day whole book: supplies, deliveries, hub trades, routes, stores",
            "constraints": [
                "must-take supply",
                "firm deliveries with or without a recorded penalty",
                "held and bookable route capacity",
                "hub trade limits",
                "inventory continuity",
                "restrictions (outage caps) applied and costed",
            ],
            "solver": "highs-lp (bounded-circulation/1 without HiGHS)",
            "shared_network": True,
            "returns": "ranked complete plans by level of new commitment",
            "unsupported": [
                "multiplicative losses",
                "stochastic optimization",
                "integer commitments",
                "financial hedge re-alignment",
            ],
        },
        {
            "engine": "storage-grid",
            "scope": "single-facility dispatch",
            "constraints": ["injection/withdrawal efficiency", "inventory", "terminal inventory"],
            "solver": "inventory-grid dynamic programming",
            "shared_network": False,
        },
    ]
