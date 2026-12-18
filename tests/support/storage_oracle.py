"""Independent storage-dispatch oracle for tests (a mode binary in every period).

Ported from the research branch's SciPy MILP (``research/highs-storage-oracle``, commit
009a0d0, ``scripts/research/compare_storage_highs.py``) to ``highspy``, which the product
already depends on; SciPy is not a dependency. It is written independently of
``optimization.storage``: every period carries the binary that forbids injecting and
withdrawing together, whatever the price, where the product adds it only where cycling
would pay. Agreement between the two is the check.

Variables per period ``t``: injection ``u``, withdrawal ``w``, end inventory ``I`` and mode
``m`` (1 = may inject, 0 = may withdraw). Inventory ``I_t = I_{t-1} + eta_inj u - w / eta_wd``.
Ratchet breakpoints cap ``u`` and ``w`` by beginning-of-period inventory, as the product does.
"""

from __future__ import annotations

from dataclasses import dataclass

from eurogas_quant.optimization.storage import StorageFacility, StoragePeriod


@dataclass(frozen=True)
class OracleResult:
    status: str  # "optimal", "infeasible" or another HiGHS model status name
    objective_gbp: float
    injection_mwh: tuple[float, ...]
    withdrawal_mwh: tuple[float, ...]
    inventory_mwh: tuple[float, ...]


def solve_storage_oracle(facility: StorageFacility, periods: list[StoragePeriod]) -> OracleResult:
    import highspy

    from eurogas_quant.core.numeric_threads import highs_threads

    n = len(periods)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    # HiGHS has one scheduler per process: every solve must ask for the same thread count.
    h.setOptionValue("threads", highs_threads())
    h.setOptionValue("time_limit", 10.0)
    h.setOptionValue("mip_rel_gap", 0.0)
    inf = highspy.kHighsInf

    def col(t: int, k: int) -> int:  # k: 0 u, 1 w, 2 I, 3 m
        return 4 * t + k

    for t, period in enumerate(periods):
        price = period.market_price_gbp_mwh
        terminal = t == n - 1 and facility.terminal_inventory_mwh is not None
        inv_low = facility.terminal_inventory_mwh if terminal else facility.minimum_inventory_mwh
        inv_high = facility.terminal_inventory_mwh if terminal else facility.maximum_inventory_mwh
        # Maximise cash: -(p + c_inj) u + (p - c_wd) w.
        h.addVar(0.0, facility.maximum_injection_mwh)
        h.changeColCost(col(t, 0), -(price + facility.injection_cost_gbp_mwh))
        h.addVar(0.0, facility.maximum_withdrawal_mwh)
        h.changeColCost(col(t, 1), price - facility.withdrawal_cost_gbp_mwh)
        h.addVar(float(inv_low), float(inv_high))
        h.addVar(0.0, 1.0)
        h.changeColIntegrality(col(t, 3), highspy.HighsVarType.kInteger)
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)

    for t in range(n):
        # Inventory balance.
        idx = [col(t, 2), col(t, 0), col(t, 1)]
        val = [1.0, -facility.injection_efficiency, 1.0 / facility.withdrawal_efficiency]
        rhs = facility.initial_inventory_mwh
        if t:
            idx.append(col(t - 1, 2))
            val.append(-1.0)
            rhs = 0.0
        h.addRow(rhs, rhs, len(idx), idx, val)
        # One direction per period.
        h.addRow(-inf, 0.0, 2, [col(t, 0), col(t, 3)], [1.0, -facility.maximum_injection_mwh])
        h.addRow(
            -inf,
            facility.maximum_withdrawal_mwh,
            2,
            [col(t, 1), col(t, 3)],
            [1.0, facility.maximum_withdrawal_mwh],
        )
        # Ratchets on beginning-of-period inventory.
        segments = facility.ratchet_segments
        for a, b in zip(segments, segments[1:], strict=False):
            span = b.inventory_mwh - a.inventory_mwh
            for k, rate_a, rate_b in (
                (0, a.max_injection_mwh, b.max_injection_mwh),
                (1, a.max_withdrawal_mwh, b.max_withdrawal_mwh),
            ):
                slope = (rate_b - rate_a) / span
                intercept = rate_a - slope * a.inventory_mwh
                if t == 0:
                    cap = max(0.0, intercept + slope * facility.initial_inventory_mwh)
                    h.addRow(-inf, cap, 1, [col(t, k)], [1.0])
                else:
                    h.addRow(-inf, intercept, 2, [col(t, k), col(t - 1, 2)], [1.0, -slope])

    h.run()
    status = h.getModelStatus()
    if status != highspy.HighsModelStatus.kOptimal:
        name = (
            "infeasible"
            if status
            in (
                highspy.HighsModelStatus.kInfeasible,
                highspy.HighsModelStatus.kUnboundedOrInfeasible,
            )
            else status.name
        )
        return OracleResult(name, 0.0, (), (), ())
    x = h.getSolution().col_value
    return OracleResult(
        "optimal",
        float(h.getInfo().objective_function_value),
        tuple(float(x[col(t, 0)]) for t in range(n)),
        tuple(float(x[col(t, 1)]) for t in range(n)),
        tuple(float(x[col(t, 2)]) for t in range(n)),
    )
