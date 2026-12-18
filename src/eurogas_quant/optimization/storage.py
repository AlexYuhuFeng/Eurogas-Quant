"""Multi-period gas storage dispatch optimizer (HiGHS C++ continuous LP + ratchet curves).

By default, :func:`optimize_storage_dispatch` formulates and solves the exact continuous
multi-period linear program in HiGHS (``highspy``, MIT, ADR Decision 42):

* eliminates inventory-grid discretization error;
* solves 365+ daily periods in single-digit milliseconds;
* supports optional inventory-dependent piecewise-linear **ratchet curves**
  (:class:`StorageRatchetSegment`) capping injection as the cavern fills and withdrawal as
  cushion gas is approached;
* returns per-period marginal inventory shadow prices (per MWh) from the LP duals.

Money (``*_gbp``, ``*_gbp_mwh``) is in the currency of the prices supplied; the suffix is
historical and the API states the currency beside the result (``optimization/run_currency.py``).

A bounded pure-Python grid dynamic-programming fallback (``solver="dp"``) is retained for
environments without ``highspy`` or explicit legacy comparisons.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from .models import OptimizationStatus

SolverBackend = Literal["auto", "highs", "dp"]


@dataclass(frozen=True, slots=True)
class StoragePeriod:
    """One dispatch period.

    Attributes:
        period_id: Stable period id.
        market_price_gbp_mwh: Market price in the period, GBP/MWh.
    """

    period_id: str
    market_price_gbp_mwh: float


@dataclass(frozen=True, slots=True)
class StorageRatchetSegment:
    """One breakpoint on an inventory-dependent injection/withdrawal ratchet curve.

    European salt caverns and depleted fields have lower maximum injection rates as
    inventory approaches working capacity and lower maximum withdrawal rates as inventory
    approaches cushion gas. Supplying breakpoints in ascending ``inventory_mwh`` order
    defines a piecewise-linear concave operating envelope enforced by the HiGHS LP solver.

    Attributes:
        inventory_mwh: Inventory level at this breakpoint, MWh.
        max_injection_mwh: Maximum injection rate per period at this inventory, MWh.
        max_withdrawal_mwh: Maximum withdrawal rate per period at this inventory, MWh.
    """

    inventory_mwh: float
    max_injection_mwh: float
    max_withdrawal_mwh: float


@dataclass(frozen=True, slots=True)
class StorageFacility:
    """Storage facility parameters for dispatch optimization.

    Attributes:
        initial_inventory_mwh: Inventory at period start.
        minimum_inventory_mwh: Inventory floor.
        maximum_inventory_mwh: Inventory ceiling.
        maximum_injection_mwh: Per-period injection cap.
        maximum_withdrawal_mwh: Per-period withdrawal cap.
        injection_efficiency / withdrawal_efficiency: Energy efficiency.
        injection_cost_gbp_mwh / withdrawal_cost_gbp_mwh: Unit costs.
        terminal_inventory_mwh: Required ending inventory, or None.
        ratchet_segments: Optional ascending inventory breakpoints defining concave
            piecewise-linear injection/withdrawal rate envelopes.
    """

    initial_inventory_mwh: float
    minimum_inventory_mwh: float
    maximum_inventory_mwh: float
    maximum_injection_mwh: float
    maximum_withdrawal_mwh: float
    injection_efficiency: float = 1.0
    withdrawal_efficiency: float = 1.0
    injection_cost_gbp_mwh: float = 0.0
    withdrawal_cost_gbp_mwh: float = 0.0
    terminal_inventory_mwh: float | None = None
    ratchet_segments: tuple[StorageRatchetSegment, ...] = ()


@dataclass(frozen=True, slots=True)
class StorageDecision:
    """One period's dispatch decision.

    Attributes:
        period_id: Period id.
        injection_mwh: Injected volume, MWh.
        withdrawal_mwh: Withdrawn volume, MWh.
        ending_inventory_mwh: Inventory at period end.
        cashflow_gbp: Period cashflow.
    """

    period_id: str
    injection_mwh: float
    withdrawal_mwh: float
    ending_inventory_mwh: float
    cashflow_gbp: float


@dataclass(frozen=True, slots=True)
class StorageDispatchResult:
    """Storage dispatch optimization result.

    Attributes:
        status: Optimization status: ``optimal``, ``infeasible`` (no plan meets the
            constraints) or ``time_limit_reached`` (the HiGHS solve stopped at
            :data:`STORAGE_TIME_LIMIT_SECONDS`; no plan returned).
        objective_value_gbp: Total objective value; ``None`` unless ``optimal``: a run with no
            usable dispatch (infeasible, stopped at the time limit) has no objective, and a
            placeholder 0 would read as a solved break-even (audit EN-13).
        decisions: Per-period decisions.
        terminal_inventory_mwh: Ending inventory; ``None`` unless ``optimal``.
        warnings: Aggregated warnings.
        human_review_required: Always True.
        solver_backend: Engine that produced the solution: ``highs_lp``, ``highs_milp`` (some
            periods priced low enough that a one-direction mode had to be enforced, see
            :func:`cycling_price_threshold`) or ``grid_dp``.
        shadow_prices_gbp_mwh: Per-period marginal inventory shadow prices (GBP/MWh) from
            the LP mass-balance duals when solved with HiGHS, else empty.
    """

    status: OptimizationStatus
    objective_value_gbp: float | None
    decisions: tuple[StorageDecision, ...]
    terminal_inventory_mwh: float | None
    warnings: tuple[str, ...] = ()
    human_review_required: bool = True
    solver_backend: str = "highs_lp"
    shadow_prices_gbp_mwh: tuple[float, ...] = ()


#: Inventory levels of the default legacy DP grid.
DEFAULT_INVENTORY_LEVELS = 200
#: The finest legacy DP grid accepted, in inventory levels.
MAX_INVENTORY_LEVELS = 1_000
#: The most periods one dispatch is computed over.
MAX_STORAGE_PERIODS = 400
#: Upper bound on legacy DP level-to-level transitions (periods x levels^2).
MAX_STORAGE_TRANSITIONS = 6_000_000

_CLEAN_EPS = 1e-11

#: Wall-clock bound on one HiGHS storage solve. A 400-period dispatch solves in milliseconds;
#: the bound keeps a pathological input from holding a request thread (review 2026-12-03).
STORAGE_TIME_LIMIT_SECONDS = 10.0
#: The status a solve stopped by :data:`STORAGE_TIME_LIMIT_SECONDS` reports (no plan returned),
#: the same word the LNG fleet MILP uses.
STORAGE_TIME_LIMIT_STATUS = "time_limit_reached"


def cycling_price_threshold(facility: StorageFacility) -> float | None:
    """The period price at or below which injecting and withdrawing at once earns money.

    Injecting ``u`` and withdrawing ``eta_inj * eta_wd * u`` in one period leaves inventory
    unchanged and returns ``u * (p * (eta - 1) - c_inj - c_wd * eta)`` with
    ``eta = eta_inj * eta_wd``: positive only when ``eta < 1`` and the price ``p`` is at or
    below ``-(c_inj + c_wd * eta) / (1 - eta)`` (zero or negative). The cash is not real: one
    facility cannot inject and withdraw in the same period, and the "profit" is gas burnt in
    the efficiency losses. ``None`` when no price makes the cycle pay (``eta == 1``).
    """

    eta = facility.injection_efficiency * facility.withdrawal_efficiency
    if eta >= 1.0 - _CLEAN_EPS:
        return None
    return -(facility.injection_cost_gbp_mwh + facility.withdrawal_cost_gbp_mwh * eta) / (1.0 - eta)


def default_inventory_step(facility: StorageFacility) -> float:
    """The legacy grid step scaled to the facility: its working range over the default levels."""

    working = facility.maximum_inventory_mwh - facility.minimum_inventory_mwh
    return max(working / DEFAULT_INVENTORY_LEVELS, 1e-6) if working > 0 else 1.0


def _highs_available() -> bool:
    try:
        import highspy  # noqa: F401

        return True
    except ImportError:
        return False


def optimize_storage_dispatch(
    facility: StorageFacility,
    periods: list[StoragePeriod],
    *,
    inventory_step_mwh: float | None = None,
    solver: SolverBackend = "auto",
) -> StorageDispatchResult:
    """Optimize inject/withdraw/hold decisions over ``periods``.

    Defaults to the exact continuous HiGHS LP solver (``highspy``, MIT). When an explicit
    ``inventory_step_mwh`` is supplied, its legacy grid bounds are still validated so API
    and contract callers receive deterministic refusals on absurd step sizes. Passing
    ``solver="dp"`` runs the legacy pure-Python inventory-grid dynamic program (which does
    not support ratchet curves).
    """

    _validate_facility(facility)
    _validate_periods(periods)
    if len(periods) > MAX_STORAGE_PERIODS:
        raise ValueError(
            f"{len(periods)} periods; at most {MAX_STORAGE_PERIODS} are computed in one dispatch"
        )
    if inventory_step_mwh is not None:
        if inventory_step_mwh <= 0:
            raise ValueError("inventory_step_mwh must be positive")
        if not math.isfinite(inventory_step_mwh):
            raise ValueError("inventory_step_mwh must be finite")
        # Preserve legacy grid-bound validation when a caller explicitly requests a step.
        levels = _inventory_levels(facility, inventory_step_mwh)
        grid = len(levels)
        if grid > MAX_INVENTORY_LEVELS:
            raise ValueError(
                f"inventory step {inventory_step_mwh:g} MWh gives {grid:,} inventory levels; "
                f"at most {MAX_INVENTORY_LEVELS:,}; use a coarser step"
            )
        if len(periods) * grid * grid > MAX_STORAGE_TRANSITIONS:
            raise ValueError(
                f"{len(periods)} periods on {grid:,} inventory levels is more than "
                f"{MAX_STORAGE_TRANSITIONS:,} transitions; use a coarser step or fewer periods"
            )

    if solver == "dp" or (solver == "auto" and not _highs_available()):
        if facility.ratchet_segments:
            raise ValueError("ratchet_segments require the HiGHS LP solver (highspy)")
        step = (
            default_inventory_step(facility) if inventory_step_mwh is None else inventory_step_mwh
        )
        return _solve_storage_dp(facility, periods, step)

    if not _highs_available():
        raise RuntimeError("HiGHS solver requested but highspy is not installed")
    return _solve_storage_highs(facility, periods)


def _solve_storage_highs(
    facility: StorageFacility,
    periods: list[StoragePeriod],
) -> StorageDispatchResult:
    """Solve the exact continuous storage dispatch LP (with optional ratchet curves) in HiGHS."""

    import highspy

    n = len(periods)
    if n == 0:
        target = facility.terminal_inventory_mwh
        if target is not None and abs(target - facility.initial_inventory_mwh) > 1e-9:
            return StorageDispatchResult(
                status="infeasible",
                objective_value_gbp=None,
                decisions=(),
                terminal_inventory_mwh=None,
                warnings=("TERMINAL_INVENTORY_UNREACHABLE",),
                solver_backend="highs_lp",
            )
        return StorageDispatchResult(
            status="optimal",
            objective_value_gbp=0.0,
            decisions=(),
            terminal_inventory_mwh=facility.initial_inventory_mwh,
            solver_backend="highs_lp",
        )

    from eurogas_quant.core.numeric_threads import new_highs

    h = new_highs(highspy)
    h.setOptionValue("time_limit", float(STORAGE_TIME_LIMIT_SECONDS))
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)

    inf = highspy.kHighsInf
    # Variables:
    #   [0 .. n-1]      u_t : injection (MWh) in period t
    #   [n .. 2n-1]     w_t : withdrawal (MWh) in period t
    #   [2n .. 3n-1]    I_t : ending inventory (MWh) after period t
    col_costs: list[float] = []
    col_lower: list[float] = []
    col_upper: list[float] = []

    for period in periods:
        col_costs.append(-(period.market_price_gbp_mwh + facility.injection_cost_gbp_mwh))
        col_lower.append(0.0)
        col_upper.append(facility.maximum_injection_mwh)

    for period in periods:
        col_costs.append(period.market_price_gbp_mwh - facility.withdrawal_cost_gbp_mwh)
        col_lower.append(0.0)
        col_upper.append(facility.maximum_withdrawal_mwh)

    for idx in range(n):
        col_costs.append(0.0)
        if idx == n - 1 and facility.terminal_inventory_mwh is not None:
            col_lower.append(facility.terminal_inventory_mwh)
            col_upper.append(facility.terminal_inventory_mwh)
        else:
            col_lower.append(facility.minimum_inventory_mwh)
            col_upper.append(facility.maximum_inventory_mwh)

    h.addCols(3 * n, col_costs, col_lower, col_upper, 0, [], [], [])

    # Mass-balance equality rows 0..n-1:
    #   I_t - I_{t-1} - eta_inj * u_t + (1 / eta_wd) * w_t = 0
    #   (for t=0: I_0 - eta_inj * u_0 + (1 / eta_wd) * w_0 = I_init)
    eta_inj = facility.injection_efficiency
    inv_eta_wd = 1.0 / facility.withdrawal_efficiency

    row_lower: list[float] = []
    row_upper: list[float] = []
    row_starts: list[int] = []
    row_indices: list[int] = []
    row_values: list[float] = []

    for t in range(n):
        row_starts.append(len(row_indices))
        u_idx = t
        w_idx = n + t
        i_idx = 2 * n + t
        row_indices.extend((u_idx, w_idx, i_idx))
        row_values.extend((-eta_inj, inv_eta_wd, 1.0))
        if t == 0:
            row_lower.append(facility.initial_inventory_mwh)
            row_upper.append(facility.initial_inventory_mwh)
        else:
            row_indices.append(2 * n + t - 1)
            row_values.append(-1.0)
            row_lower.append(0.0)
            row_upper.append(0.0)

    # Optional piecewise-linear concave ratchet-curve constraints on u_t and w_t
    # as functions of beginning-of-period inventory I_{t-1}:
    #   u_t - slope_u * I_{t-1} <= intercept_u
    #   w_t - slope_w * I_{t-1} <= intercept_w
    if len(facility.ratchet_segments) >= 2:
        segs = facility.ratchet_segments
        for seg_idx in range(len(segs) - 1):
            a, b = segs[seg_idx], segs[seg_idx + 1]
            span = b.inventory_mwh - a.inventory_mwh
            slope_u = (b.max_injection_mwh - a.max_injection_mwh) / span
            intercept_u = a.max_injection_mwh - slope_u * a.inventory_mwh
            slope_w = (b.max_withdrawal_mwh - a.max_withdrawal_mwh) / span
            intercept_w = a.max_withdrawal_mwh - slope_w * a.inventory_mwh
            for t in range(n):
                u_idx = t
                w_idx = n + t
                if t == 0:
                    cap_u = intercept_u + slope_u * facility.initial_inventory_mwh
                    cap_w = intercept_w + slope_w * facility.initial_inventory_mwh
                    row_starts.append(len(row_indices))
                    row_indices.append(u_idx)
                    row_values.append(1.0)
                    row_lower.append(-inf)
                    row_upper.append(max(0.0, cap_u))

                    row_starts.append(len(row_indices))
                    row_indices.append(w_idx)
                    row_values.append(1.0)
                    row_lower.append(-inf)
                    row_upper.append(max(0.0, cap_w))
                else:
                    prev_i = 2 * n + t - 1
                    row_starts.append(len(row_indices))
                    row_indices.extend((u_idx, prev_i))
                    row_values.extend((1.0, -slope_u))
                    row_lower.append(-inf)
                    row_upper.append(intercept_u)

                    row_starts.append(len(row_indices))
                    row_indices.extend((w_idx, prev_i))
                    row_values.extend((1.0, -slope_w))
                    row_lower.append(-inf)
                    row_upper.append(intercept_w)

    # One direction per period (review 2026-12-03, finding 1). The grid DP this LP replaced
    # moves inventory once per period, so it can only inject or withdraw. With efficiencies
    # below one and a price at or below ``cycling_price_threshold`` the LP would do both at
    # once and report the gas burnt in the losses as income. Only in those periods a binary
    # mode ``m_t`` (1 = may inject, 0 = may withdraw) forbids it:
    #   u_t - U_max * m_t <= 0  and  w_t + W_max * m_t <= W_max.
    # Elsewhere doing both never pays, so the model stays a pure LP with its duals.
    threshold = cycling_price_threshold(facility)
    mode_periods = (
        []
        if threshold is None
        else [t for t, p in enumerate(periods) if p.market_price_gbp_mwh <= threshold + 1e-9]
    )
    mode_cols = list(range(3 * n, 3 * n + len(mode_periods)))
    if mode_periods:
        count = len(mode_periods)
        h.addCols(count, [0.0] * count, [0.0] * count, [1.0] * count, 0, [], [], [])
        for col, t in zip(mode_cols, mode_periods, strict=True):
            row_starts.append(len(row_indices))
            row_indices.extend((t, col))
            row_values.extend((1.0, -facility.maximum_injection_mwh))
            row_lower.append(-inf)
            row_upper.append(0.0)
            row_starts.append(len(row_indices))
            row_indices.extend((n + t, col))
            row_values.extend((1.0, facility.maximum_withdrawal_mwh))
            row_lower.append(-inf)
            row_upper.append(facility.maximum_withdrawal_mwh)
        h.changeColsIntegrality(count, mode_cols, [highspy.HighsVarType.kInteger] * count)

    h.addRows(
        len(row_lower),
        row_lower,
        row_upper,
        len(row_indices),
        row_starts,
        row_indices,
        row_values,
    )

    h.run()
    model_status = h.getModelStatus()
    if model_status == highspy.HighsModelStatus.kOptimal and mode_periods:
        # Shadow prices come from the LP with each period's direction fixed as the MILP chose
        # it (fixed-integer duals): the marginal value of inventory given that schedule.
        modes = h.getSolution().col_value
        fixed = [float(round(modes[col])) for col in mode_cols]
        h.changeColsBounds(len(mode_cols), mode_cols, fixed, fixed)
        h.changeColsIntegrality(
            len(mode_cols), mode_cols, [highspy.HighsVarType.kContinuous] * len(mode_cols)
        )
        h.run()
        model_status = h.getModelStatus()
    backend = "highs_milp" if mode_periods else "highs_lp"
    if model_status != highspy.HighsModelStatus.kOptimal:
        status: OptimizationStatus = "infeasible"
        if model_status == highspy.HighsModelStatus.kTimeLimit:
            # Not solved in time: no plan is returned, and that is not "no plan exists".
            status = STORAGE_TIME_LIMIT_STATUS
            warning = "SOLVER_TIME_LIMIT_REACHED"
        elif model_status in (
            highspy.HighsModelStatus.kInfeasible,
            highspy.HighsModelStatus.kUnboundedOrInfeasible,
        ):
            warning = (
                "TERMINAL_INVENTORY_UNREACHABLE"
                if facility.terminal_inventory_mwh is not None
                else "NO_FEASIBLE_STORAGE_PATH"
            )
        else:
            warning = f"SOLVER_STATUS_{model_status.name.removeprefix('k').upper()}"
        return StorageDispatchResult(
            status=status,
            objective_value_gbp=None,
            decisions=(),
            terminal_inventory_mwh=None,
            warnings=(warning,),
            solver_backend=backend,
        )

    sol = h.getSolution()
    col_val = sol.col_value
    row_dual = sol.row_dual

    decisions: list[StorageDecision] = []
    total_cashflow = 0.0
    prev_inventory = facility.initial_inventory_mwh
    for t, period in enumerate(periods):
        inj = max(0.0, float(col_val[t]))
        wd = max(0.0, float(col_val[n + t]))
        ending = float(col_val[2 * n + t])
        if inj < _CLEAN_EPS:
            inj = 0.0
        if wd < _CLEAN_EPS:
            wd = 0.0
        # Eliminate degenerate simultaneous inject/withdraw at zero cost & unit efficiency.
        if (
            inj > 0.0
            and wd > 0.0
            and abs(eta_inj - 1.0) <= _CLEAN_EPS
            and abs(facility.withdrawal_efficiency - 1.0) <= _CLEAN_EPS
            and facility.injection_cost_gbp_mwh == 0.0
            and facility.withdrawal_cost_gbp_mwh == 0.0
        ):
            net = inj - wd
            inj = max(net, 0.0)
            wd = max(-net, 0.0)
        if abs(ending - prev_inventory) <= _CLEAN_EPS and inj == 0.0 and wd == 0.0:
            ending = prev_inventory
        elif abs(ending) <= _CLEAN_EPS and facility.minimum_inventory_mwh == 0.0:
            ending = 0.0
        cashflow = wd * (period.market_price_gbp_mwh - facility.withdrawal_cost_gbp_mwh) - inj * (
            period.market_price_gbp_mwh + facility.injection_cost_gbp_mwh
        )
        total_cashflow += cashflow
        decisions.append(
            StorageDecision(
                period_id=period.period_id,
                injection_mwh=inj,
                withdrawal_mwh=wd,
                ending_inventory_mwh=ending,
                cashflow_gbp=cashflow,
            )
        )
        prev_inventory = ending

    terminal = (
        facility.terminal_inventory_mwh
        if facility.terminal_inventory_mwh is not None
        and abs(prev_inventory - facility.terminal_inventory_mwh) <= 1e-7
        else prev_inventory
    )
    shadows = tuple(round(float(row_dual[t]), 6) for t in range(n))
    return StorageDispatchResult(
        status="optimal",
        objective_value_gbp=total_cashflow,
        decisions=tuple(decisions),
        terminal_inventory_mwh=terminal,
        solver_backend=backend,
        shadow_prices_gbp_mwh=shadows,
    )


def _solve_storage_dp(
    facility: StorageFacility,
    periods: list[StoragePeriod],
    inventory_step_mwh: float,
) -> StorageDispatchResult:
    """Legacy pure-Python inventory-grid dynamic programming fallback."""

    levels = _inventory_levels(facility, inventory_step_mwh)
    grid = len(levels)
    if grid > MAX_INVENTORY_LEVELS:
        raise ValueError(
            f"inventory step {inventory_step_mwh:g} MWh gives {grid:,} inventory levels; at most "
            f"{MAX_INVENTORY_LEVELS:,}; use a coarser step"
        )
    if len(periods) * grid * grid > MAX_STORAGE_TRANSITIONS:
        raise ValueError(
            f"{len(periods)} periods on {grid:,} inventory levels is more than "
            f"{MAX_STORAGE_TRANSITIONS:,} transitions; use a coarser step or fewer periods"
        )
    initial = facility.initial_inventory_mwh
    states: dict[float, tuple[float, tuple[StorageDecision, ...]]] = {initial: (0.0, ())}

    for period in periods:
        next_states: dict[float, tuple[float, tuple[StorageDecision, ...]]] = {}
        for inventory, (value, decisions) in states.items():
            for next_inventory in levels:
                delta = next_inventory - inventory
                injection = max(delta / facility.injection_efficiency, 0.0)
                withdrawal = max(-delta * facility.withdrawal_efficiency, 0.0)
                if injection > facility.maximum_injection_mwh + 1e-9:
                    continue
                if withdrawal > facility.maximum_withdrawal_mwh + 1e-9:
                    continue
                cashflow = withdrawal * (
                    period.market_price_gbp_mwh - facility.withdrawal_cost_gbp_mwh
                ) - injection * (period.market_price_gbp_mwh + facility.injection_cost_gbp_mwh)
                candidate_value = value + cashflow
                existing = next_states.get(next_inventory)
                decision = StorageDecision(
                    period_id=period.period_id,
                    injection_mwh=injection,
                    withdrawal_mwh=withdrawal,
                    ending_inventory_mwh=next_inventory,
                    cashflow_gbp=cashflow,
                )
                if existing is None or candidate_value > existing[0]:
                    next_states[next_inventory] = (candidate_value, (*decisions, decision))
        states = next_states

    if not states:
        return StorageDispatchResult(
            status="infeasible",
            objective_value_gbp=None,
            decisions=(),
            terminal_inventory_mwh=None,
            warnings=("NO_FEASIBLE_STORAGE_PATH",),
            solver_backend="grid_dp",
        )

    target = facility.terminal_inventory_mwh
    if target is not None:
        if target not in states:
            return StorageDispatchResult(
                status="infeasible",
                objective_value_gbp=None,
                decisions=(),
                terminal_inventory_mwh=None,
                warnings=("TERMINAL_INVENTORY_UNREACHABLE",),
                solver_backend="grid_dp",
            )
        value, decisions = states[target]
        chosen_inventory = target
    else:
        chosen_inventory, (value, decisions) = max(states.items(), key=lambda item: item[1][0])

    return StorageDispatchResult(
        status="optimal",
        objective_value_gbp=value,
        decisions=decisions,
        terminal_inventory_mwh=chosen_inventory,
        solver_backend="grid_dp",
    )


def _validate_facility(facility: StorageFacility) -> None:
    numeric_fields = {
        "initial_inventory_mwh": facility.initial_inventory_mwh,
        "minimum_inventory_mwh": facility.minimum_inventory_mwh,
        "maximum_inventory_mwh": facility.maximum_inventory_mwh,
        "maximum_injection_mwh": facility.maximum_injection_mwh,
        "maximum_withdrawal_mwh": facility.maximum_withdrawal_mwh,
        "injection_efficiency": facility.injection_efficiency,
        "withdrawal_efficiency": facility.withdrawal_efficiency,
        "injection_cost_gbp_mwh": facility.injection_cost_gbp_mwh,
        "withdrawal_cost_gbp_mwh": facility.withdrawal_cost_gbp_mwh,
    }
    if facility.terminal_inventory_mwh is not None:
        numeric_fields["terminal_inventory_mwh"] = facility.terminal_inventory_mwh
    for name, value in numeric_fields.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")

    if facility.minimum_inventory_mwh < 0:
        raise ValueError("minimum_inventory_mwh must be non-negative")
    if facility.maximum_inventory_mwh < facility.minimum_inventory_mwh:
        raise ValueError("maximum_inventory_mwh must not be below minimum inventory")
    if not (
        facility.minimum_inventory_mwh
        <= facility.initial_inventory_mwh
        <= facility.maximum_inventory_mwh
    ):
        raise ValueError("initial_inventory_mwh must be within inventory bounds")
    if facility.maximum_injection_mwh < 0 or facility.maximum_withdrawal_mwh < 0:
        raise ValueError("injection and withdrawal limits must be non-negative")
    if not 0 < facility.injection_efficiency <= 1:
        raise ValueError("injection_efficiency must be in (0, 1]")
    if not 0 < facility.withdrawal_efficiency <= 1:
        raise ValueError("withdrawal_efficiency must be in (0, 1]")
    if facility.injection_cost_gbp_mwh < 0 or facility.withdrawal_cost_gbp_mwh < 0:
        raise ValueError("storage variable costs must be non-negative")
    terminal = facility.terminal_inventory_mwh
    if terminal is not None and not (
        facility.minimum_inventory_mwh <= terminal <= facility.maximum_inventory_mwh
    ):
        raise ValueError("terminal_inventory_mwh must be within inventory bounds")

    if facility.ratchet_segments:
        if len(facility.ratchet_segments) < 2:
            raise ValueError("ratchet_segments requires at least 2 breakpoints")
        prev_inv: float | None = None
        for seg in facility.ratchet_segments:
            if not (
                math.isfinite(seg.inventory_mwh)
                and math.isfinite(seg.max_injection_mwh)
                and math.isfinite(seg.max_withdrawal_mwh)
            ):
                raise ValueError("ratchet_segments values must be finite")
            if seg.max_injection_mwh < 0 or seg.max_withdrawal_mwh < 0:
                raise ValueError("ratchet_segments rates must be non-negative")
            if prev_inv is not None and seg.inventory_mwh <= prev_inv:
                raise ValueError("ratchet_segments must have strictly ascending inventory_mwh")
            prev_inv = seg.inventory_mwh
        # The LP caps each rate by the lowest of every segment's line, which is the curve only
        # when the curve is concave (slopes never rise); LSMC interpolates the curve itself. A
        # non-concave curve would be read two ways, so it is refused (PR #90 review, item 6).
        for name, rate in (
            ("max_injection_mwh", lambda seg: seg.max_injection_mwh),
            ("max_withdrawal_mwh", lambda seg: seg.max_withdrawal_mwh),
        ):
            segs = facility.ratchet_segments
            slopes = [
                (rate(b) - rate(a)) / (b.inventory_mwh - a.inventory_mwh)
                for a, b in zip(segs, segs[1:], strict=False)
            ]
            for index, (left, right) in enumerate(zip(slopes, slopes[1:], strict=False)):
                if right > left + 1e-9 * max(1.0, abs(left), abs(right)):
                    at = segs[index + 1].inventory_mwh
                    raise ValueError(
                        f"ratchet_segments {name} must be concave in inventory (its slope may "
                        f"only fall as inventory rises); it bends upward at {at:g} MWh"
                    )


def _validate_periods(periods: list[StoragePeriod]) -> None:
    period_ids: set[str] = set()
    for period in periods:
        if not period.period_id.strip():
            raise ValueError("period_id must not be empty")
        if period.period_id in period_ids:
            raise ValueError(f"duplicate period_id: {period.period_id}")
        period_ids.add(period.period_id)
        if not math.isfinite(period.market_price_gbp_mwh):
            raise ValueError(f"market price must be finite: {period.period_id}")


def _inventory_levels(facility: StorageFacility, step: float) -> tuple[float, ...]:
    minimum = facility.minimum_inventory_mwh
    maximum = facility.maximum_inventory_mwh
    intervals = (maximum - minimum) / step
    if not math.isfinite(intervals):
        raise ValueError("inventory step is too small for the working range; use a coarser step")
    whole_intervals = math.floor(intervals)
    if whole_intervals >= MAX_INVENTORY_LEVELS:
        raise ValueError(
            f"inventory step {step:g} MWh gives at least {whole_intervals + 1:,} "
            f"inventory levels; at most {MAX_INVENTORY_LEVELS:,}; use a coarser step"
        )
    levels = {minimum, maximum, facility.initial_inventory_mwh}
    if facility.terminal_inventory_mwh is not None:
        levels.add(facility.terminal_inventory_mwh)
    for index in range(1, whole_intervals + 1):
        level = minimum + index * step
        if level < maximum:
            levels.add(level)
    return tuple(sorted(levels))
