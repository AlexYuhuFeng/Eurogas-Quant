r"""HiGHS MILP LNG multi-cargo optimizer, boil-off mass balance, and Switching Price frontier.

Replaces brute-force Cartesian scenario enumeration (capped at 256 combinations) with an
exact Mixed-Integer Linear Program (MILP) solved by HiGHS (``highspy``):

* **Exact Boil-Off Energy Mass Conservation**: boil-off burned during voyage transit and
  anchorage wait is physically subtracted from delivered tank volume and send-out rather
  than treated as a price-only deduction.
* **Discrete Vessel Speed / ETA Trade-Off**: models ``eco``, ``normal``, and ``fast``
  steaming modes (cubic propulsion fuel law :math:`F \\propto v^3 \\cdot t`) jointly with
  berth arrival timing and demurrage past laytime.
* **Hard Multi-Cargo Berth Exclusivity & Shared Daily Tank/Send-Out Balance**: enforces
  turnaround exclusion windows per terminal and exact daily tank mass balance across all
  cargoes simultaneously.
* **Real-Time Switching Price Frontier**: computes for each cargo the exact break-even
  hub price (EUR/MWh and USD/MMBtu) and spread at which diverting to an alternative
  terminal (e.g., Zeebrugge/Gate TTF vs Isle of Grain NBP vs JKM Asia) becomes optimal.

Pure domain analytics: no DB, no HTTP. Advisory only — never nominates or books berths.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import highspy

from eurogas_quant.core.numeric_threads import new_highs
from eurogas_quant.ontology.quantity import UNITS

#: Single units-authority conversion (1 MMBtu -> MWh, International Table BTU).
MWH_PER_MMBTU = UNITS["MMBtu"].in_base
MMBTU_PER_MWH = 1.0 / MWH_PER_MMBTU
#: Wall-clock bound on one HiGHS solve, in seconds. The API accepts up to 30 cargoes, 20
#: terminals, 500 voyage options and a 120-day horizon with 30 days' wait (about 15,500
#: binaries); without a bound a hard instance of that size ran for minutes in the request.
#: A solve stopped by it returns ``status="time_limit_reached"``, ``feasible=False`` and no
#: schedule: an unproven incumbent is not reported as the plan.
MILP_TIME_LIMIT_SECONDS = 10.0
#: The status a solve stopped by :data:`MILP_TIME_LIMIT_SECONDS` reports.
TIME_LIMIT_STATUS = "time_limit_reached"
#: The status when no schedule meets every constraint (berths, tanks, must-deliver).
INFEASIBLE_STATUS = "infeasible"


@dataclass(frozen=True)
class LngCargoInput:
    """One LNG cargo in the multi-cargo fleet optimization."""

    cargo_id: str
    loaded_energy_mwh: float
    daily_boil_off_rate: float = 0.0012  # 0.12% / day (modern TFDE/ME-GI carrier)
    demurrage_eur_per_day: float = 85_000.0
    laytime_days: int = 2
    divertible: bool = True
    current_terminal_id: str | None = None
    fob_cost_eur_mwh: float = 0.0

    def __post_init__(self) -> None:
        if not self.cargo_id:
            raise ValueError("cargo_id must be non-empty")
        if self.loaded_energy_mwh <= 0.0:
            raise ValueError("loaded_energy_mwh must be positive")
        if not (0.0 <= self.daily_boil_off_rate < 0.05):
            raise ValueError("daily_boil_off_rate must be in [0, 0.05)")
        if self.demurrage_eur_per_day < 0.0:
            raise ValueError("demurrage_eur_per_day must be non-negative")
        if self.laytime_days < 0:
            raise ValueError("laytime_days must be non-negative")


@dataclass(frozen=True)
class LngTerminalInput:
    """One receiving terminal with berth turnaround, tank bounds, and send-out rights."""

    terminal_id: str
    hub: str
    hub_price_eur_mwh: float
    regas_tariff_eur_mwh: float
    tank_capacity_mwh: float
    initial_tank_mwh: float
    max_sendout_mwh_per_day: float
    berth_turnaround_days: int = 2
    heel_min_mwh: float = 0.0
    available_arrival_days: tuple[int, ...] | None = None
    sendout_price_by_day: Mapping[int, float] | None = None

    def __post_init__(self) -> None:
        if not self.terminal_id or not self.hub:
            raise ValueError("terminal_id and hub must be non-empty")
        if self.tank_capacity_mwh <= 0.0:
            raise ValueError("tank_capacity_mwh must be positive")
        if self.heel_min_mwh < 0.0 or self.heel_min_mwh > self.tank_capacity_mwh:
            raise ValueError("heel_min_mwh must be within [0, tank_capacity_mwh]")
        if not (self.heel_min_mwh - 1e-9 <= self.initial_tank_mwh <= self.tank_capacity_mwh + 1e-9):
            raise ValueError("initial_tank_mwh must be within [heel_min_mwh, tank_capacity_mwh]")
        if self.max_sendout_mwh_per_day <= 0.0:
            raise ValueError("max_sendout_mwh_per_day must be positive")
        if self.berth_turnaround_days < 1:
            raise ValueError("berth_turnaround_days must be >= 1")


@dataclass(frozen=True)
class VoyageSpeedOption:
    """One candidate cargo-to-terminal voyage at a discrete steaming speed mode."""

    cargo_id: str
    terminal_id: str
    speed_mode: str  # "eco", "normal", "fast"
    voyage_days: int
    voyage_cost_eur: float
    speed_knots: float | None = None
    extra_boil_off_rate_per_day: float = 0.0
    carbon_cost_eur: float = 0.0

    def __post_init__(self) -> None:
        if self.voyage_days < 0:
            raise ValueError("voyage_days must be non-negative")
        if self.voyage_cost_eur < 0.0:
            raise ValueError("voyage_cost_eur must be non-negative")
        if self.extra_boil_off_rate_per_day < 0.0:
            raise ValueError("extra_boil_off_rate_per_day must be non-negative")
        if self.carbon_cost_eur < 0.0:
            raise ValueError("carbon_cost_eur must be non-negative")


def compute_maritime_carbon_cost_eur(
    *,
    fuel_burned_mwh: float,
    eua_price_eur_per_tco2: float,
    emission_factor_tco2_per_mwh: float = 0.202,
    eu_ets_scope_share: float = 0.5,
    eu_ets_phase_in: float = 1.0,
    fueleu_penalty_eur: float = 0.0,
) -> float:
    """Compute EU ETS Maritime + FuelEU Maritime compliance cost for one LNG voyage.

    EU ETS Maritime covers 50% of emissions on extra-EU legs (``eu_ets_scope_share=0.5``)
    and 100% on intra-EU legs (``1.0``), at 100% phase-in from 2026 onward. Default LNG
    tank-to-wake emission factor is 0.202 tCO2/MWh (natural gas / BOG combustion).
    """

    if fuel_burned_mwh < 0.0 or eua_price_eur_per_tco2 < 0.0 or emission_factor_tco2_per_mwh < 0.0:
        raise ValueError("fuel, carbon price, and emission factor must be non-negative")
    if not (0.0 <= eu_ets_scope_share <= 1.0) or not (0.0 <= eu_ets_phase_in <= 1.0):
        raise ValueError("eu_ets_scope_share and eu_ets_phase_in must lie in [0, 1]")
    if fueleu_penalty_eur < 0.0:
        raise ValueError("fueleu_penalty_eur must be non-negative")
    co2_tonnes = fuel_burned_mwh * emission_factor_tco2_per_mwh
    ets_cost = co2_tonnes * eu_ets_scope_share * eu_ets_phase_in * eua_price_eur_per_tco2
    return round(ets_cost + fueleu_penalty_eur, 2)


def build_speed_voyage_options(
    cargo_id: str,
    terminal_id: str,
    *,
    distance_nm: float,
    base_speed_knots: float = 17.0,
    base_bunker_eur_per_day: float = 42_000.0,
    charter_eur_per_day: float = 75_000.0,
    canal_and_port_eur: float = 180_000.0,
    modes: Sequence[tuple[str, float, float]] = (
        ("eco", 14.5, 0.0),
        ("normal", 17.0, 0.0),
        ("fast", 19.5, 0.0002),
    ),
    base_fuel_mwh_per_day: float = 0.0,
    eua_price_eur_per_tco2: float = 0.0,
    eu_ets_scope_share: float = 0.5,
    fueleu_penalty_eur: float = 0.0,
) -> tuple[VoyageSpeedOption, ...]:
    """Generate eco/normal/fast voyage options using cubic propulsion fuel physics.

    Propulsion fuel burn per day scales with the cube of speed :math:`(v / v_0)^3`,
    while transit duration scales inversely :math:`d / (24 v)`. When ``base_fuel_mwh_per_day``
    and ``eua_price_eur_per_tco2`` are provided, EU ETS / FuelEU Maritime carbon cost scales
    with cubic voyage fuel burn too.
    """

    if distance_nm < 0.0 or base_speed_knots <= 0.0:
        raise ValueError("distance_nm must be >= 0 and base_speed_knots > 0")
    out: list[VoyageSpeedOption] = []
    for mode_name, knots, extra_bor in modes:
        if knots <= 0.0:
            raise ValueError("speed knots must be positive")
        days = max(1, int(math.ceil(distance_nm / (24.0 * knots)))) if distance_nm > 0 else 0
        speed_ratio = knots / base_speed_knots
        bunker_per_day = base_bunker_eur_per_day * (speed_ratio**3)
        voyage_cost = canal_and_port_eur + days * (charter_eur_per_day + bunker_per_day)
        carbon_cost = 0.0
        if (base_fuel_mwh_per_day > 0.0 and eua_price_eur_per_tco2 > 0.0) or (
            fueleu_penalty_eur > 0.0
        ):
            fuel_burned = days * base_fuel_mwh_per_day * (speed_ratio**3)
            carbon_cost = compute_maritime_carbon_cost_eur(
                fuel_burned_mwh=fuel_burned,
                eua_price_eur_per_tco2=eua_price_eur_per_tco2,
                eu_ets_scope_share=eu_ets_scope_share,
                fueleu_penalty_eur=fueleu_penalty_eur,
            )
        out.append(
            VoyageSpeedOption(
                cargo_id=cargo_id,
                terminal_id=terminal_id,
                speed_mode=mode_name,
                voyage_days=days,
                voyage_cost_eur=round(voyage_cost, 2),
                speed_knots=knots,
                extra_boil_off_rate_per_day=extra_bor,
                carbon_cost_eur=carbon_cost,
            )
        )
    return tuple(out)


def _require_finite_boil_off_rates(daily_rate: float, extra_voyage_rate: float) -> None:
    if not (math.isfinite(daily_rate) and math.isfinite(extra_voyage_rate)):
        raise ValueError(
            "a boil-off rate must be a finite number, got daily "
            f"{daily_rate!r} and extra voyage {extra_voyage_rate!r}"
        )


def delivered_energy_after_boil_off(
    loaded_energy_mwh: float,
    daily_boil_off_rate: float,
    voyage_days: int,
    wait_days: int,
    *,
    extra_voyage_boil_off_rate: float = 0.0,
) -> tuple[float, float]:
    """Exact compounded boil-off mass conservation: returns ``(delivered_mwh, lost_mwh)``.

    A rate that is not a finite number is refused: an unknown boil-off is not zero boil-off.
    """

    _require_finite_boil_off_rates(daily_boil_off_rate, extra_voyage_boil_off_rate)
    voy_rate = min(0.99, max(0.0, daily_boil_off_rate + extra_voyage_boil_off_rate))
    wait_rate = min(0.99, max(0.0, daily_boil_off_rate))
    retained = ((1.0 - voy_rate) ** max(0, voyage_days)) * ((1.0 - wait_rate) ** max(0, wait_days))
    delivered = loaded_energy_mwh * retained
    return delivered, loaded_energy_mwh - delivered


@dataclass(frozen=True)
class CargoAssignment:
    """Optimal MILP assignment of one cargo to a terminal, speed mode, and berth day."""

    cargo_id: str
    terminal_id: str
    hub: str
    speed_mode: str
    voyage_days: int
    berth_day: int
    anchorage_wait_days: int
    loaded_energy_mwh: float
    delivered_energy_mwh: float
    boil_off_lost_mwh: float
    voyage_cost_eur: float
    demurrage_cost_eur: float
    regas_cost_eur: float
    gross_revenue_eur: float
    net_margin_eur: float
    netback_eur_mwh: float
    carbon_cost_eur: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "cargo_id": self.cargo_id,
            "terminal_id": self.terminal_id,
            "hub": self.hub,
            "speed_mode": self.speed_mode,
            "voyage_days": self.voyage_days,
            "berth_day": self.berth_day,
            "anchorage_wait_days": self.anchorage_wait_days,
            "loaded_energy_mwh": round(self.loaded_energy_mwh, 2),
            "delivered_energy_mwh": round(self.delivered_energy_mwh, 2),
            "boil_off_lost_mwh": round(self.boil_off_lost_mwh, 2),
            "voyage_cost_eur": round(self.voyage_cost_eur, 2),
            "demurrage_cost_eur": round(self.demurrage_cost_eur, 2),
            "regas_cost_eur": round(self.regas_cost_eur, 2),
            "gross_revenue_eur": round(self.gross_revenue_eur, 2),
            "net_margin_eur": round(self.net_margin_eur, 2),
            "netback_eur_mwh": round(self.netback_eur_mwh, 4),
            "carbon_cost_eur": round(self.carbon_cost_eur, 2),
        }


@dataclass(frozen=True)
class SwitchingPricePoint:
    """Break-even hub price & spread at which a cargo switches to an alternative terminal."""

    cargo_id: str
    base_terminal_id: str
    base_hub: str
    base_hub_price_eur_mwh: float
    alternative_terminal_id: str
    alternative_hub: str
    alternative_hub_price_eur_mwh: float
    alternative_speed_mode: str
    switching_price_eur_mwh: float
    switching_price_usd_mmbtu: float
    switching_spread_eur_mwh: float
    distance_to_switch_eur_mwh: float
    delivered_energy_alt_mwh: float
    boil_off_delta_mwh: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "cargo_id": self.cargo_id,
            "base_terminal_id": self.base_terminal_id,
            "base_hub": self.base_hub,
            "base_hub_price_eur_mwh": round(self.base_hub_price_eur_mwh, 4),
            "alternative_terminal_id": self.alternative_terminal_id,
            "alternative_hub": self.alternative_hub,
            "alternative_hub_price_eur_mwh": round(self.alternative_hub_price_eur_mwh, 4),
            "alternative_speed_mode": self.alternative_speed_mode,
            "switching_price_eur_mwh": round(self.switching_price_eur_mwh, 4),
            "switching_price_usd_mmbtu": round(self.switching_price_usd_mmbtu, 4),
            "switching_spread_eur_mwh": round(self.switching_spread_eur_mwh, 4),
            "distance_to_switch_eur_mwh": round(self.distance_to_switch_eur_mwh, 4),
            "delivered_energy_alt_mwh": round(self.delivered_energy_alt_mwh, 2),
            "boil_off_delta_mwh": round(self.boil_off_delta_mwh, 2),
        }


@dataclass(frozen=True)
class TerminalDailySchedule:
    """Mass-conserved daily send-out and tank inventory trajectory for one terminal."""

    terminal_id: str
    hub: str
    daily_unload_mwh: tuple[float, ...]
    daily_sendout_mwh: tuple[float, ...]
    daily_ending_tank_mwh: tuple[float, ...]
    peak_tank_utilization_pct: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "terminal_id": self.terminal_id,
            "hub": self.hub,
            "daily_unload_mwh": [round(v, 2) for v in self.daily_unload_mwh],
            "daily_sendout_mwh": [round(v, 2) for v in self.daily_sendout_mwh],
            "daily_ending_tank_mwh": [round(v, 2) for v in self.daily_ending_tank_mwh],
            "peak_tank_utilization_pct": round(self.peak_tank_utilization_pct, 2),
        }


@dataclass(frozen=True)
class LngMilpResult:
    """Complete HiGHS MILP fleet schedule, mass-conserved boil-off, and switching frontier."""

    feasible: bool
    status: str
    total_portfolio_margin_eur: float
    total_loaded_mwh: float
    total_delivered_mwh: float
    total_boil_off_lost_mwh: float
    assignments: tuple[CargoAssignment, ...]
    terminal_schedules: tuple[TerminalDailySchedule, ...]
    switching_prices: tuple[SwitchingPricePoint, ...]
    solve_ms: float
    solver_backend: str = "highs_milp"
    best_bound_eur: float | None = None
    mip_gap: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "status": self.status,
            "total_portfolio_margin_eur": round(self.total_portfolio_margin_eur, 2),
            "total_loaded_mwh": round(self.total_loaded_mwh, 2),
            "total_delivered_mwh": round(self.total_delivered_mwh, 2),
            "total_boil_off_lost_mwh": round(self.total_boil_off_lost_mwh, 2),
            "assignments": [item.as_dict() for item in self.assignments],
            "terminal_schedules": [item.as_dict() for item in self.terminal_schedules],
            "switching_prices": [item.as_dict() for item in self.switching_prices],
            "solve_ms": round(self.solve_ms, 2),
            "solver_backend": self.solver_backend,
            "best_bound_eur": (
                None if self.best_bound_eur is None else round(self.best_bound_eur, 2)
            ),
            "mip_gap": None if self.mip_gap is None else round(self.mip_gap, 6),
        }


def compute_switching_prices(
    assignments: Sequence[CargoAssignment],
    cargoes: Mapping[str, LngCargoInput],
    terminals: Mapping[str, LngTerminalInput],
    voyage_options: Sequence[VoyageSpeedOption],
    *,
    eur_usd_fx: float = 1.08,
) -> tuple[SwitchingPricePoint, ...]:
    """Compute exact break-even hub switching prices for each assigned cargo.

    For each cargo assigned to terminal ``base`` and each alternative terminal ``alt``
    with at least one voyage option, selects the lowest-cost feasible speed mode at
    ``alt`` and computes the exact hub price ``P_switch`` at which::

        E_del(alt) * (P_switch - regas_alt) - voyage_cost_alt == net_value(base)
    """

    opts_by_cargo_term: dict[tuple[str, str], list[VoyageSpeedOption]] = {}
    for opt in voyage_options:
        opts_by_cargo_term.setdefault((opt.cargo_id, opt.terminal_id), []).append(opt)

    points: list[SwitchingPricePoint] = []
    for asgn in sorted(assignments, key=lambda a: a.cargo_id):
        cargo = cargoes[asgn.cargo_id]
        if not cargo.divertible:
            continue
        base_term = terminals[asgn.terminal_id]
        # Net contribution above FOB at the chosen base terminal.
        base_net_before_fob = (
            asgn.gross_revenue_eur
            - asgn.regas_cost_eur
            - asgn.voyage_cost_eur
            - asgn.demurrage_cost_eur
            - asgn.carbon_cost_eur
        )

        alt_ids = sorted(
            tid
            for (cid, tid) in opts_by_cargo_term
            if cid == asgn.cargo_id and tid != asgn.terminal_id
        )
        for alt_tid in alt_ids:
            alt_term = terminals[alt_tid]
            best_switch: tuple[float, VoyageSpeedOption, float, float] | None = None
            from eurogas_quant.compute_kernel import boil_off_delivered_fast

            for opt in opts_by_cargo_term[(asgn.cargo_id, alt_tid)]:
                deliv_alt, lost_alt = boil_off_delivered_fast(
                    cargo.loaded_energy_mwh,
                    cargo.daily_boil_off_rate,
                    opt.voyage_days,
                    0,
                    extra_voy_bor=opt.extra_boil_off_rate_per_day,
                )
                if deliv_alt <= 1e-6:
                    continue
                p_switch = (
                    alt_term.regas_tariff_eur_mwh
                    + (base_net_before_fob + opt.voyage_cost_eur + opt.carbon_cost_eur) / deliv_alt
                )
                if best_switch is None or p_switch < best_switch[0]:
                    best_switch = (p_switch, opt, deliv_alt, lost_alt)

            if best_switch is None:
                continue
            p_switch, best_opt, deliv_alt, lost_alt = best_switch
            p_switch_usd_mmbtu = p_switch * eur_usd_fx * MWH_PER_MMBTU
            points.append(
                SwitchingPricePoint(
                    cargo_id=asgn.cargo_id,
                    base_terminal_id=base_term.terminal_id,
                    base_hub=base_term.hub,
                    base_hub_price_eur_mwh=base_term.hub_price_eur_mwh,
                    alternative_terminal_id=alt_term.terminal_id,
                    alternative_hub=alt_term.hub,
                    alternative_hub_price_eur_mwh=alt_term.hub_price_eur_mwh,
                    alternative_speed_mode=best_opt.speed_mode,
                    switching_price_eur_mwh=p_switch,
                    switching_price_usd_mmbtu=p_switch_usd_mmbtu,
                    switching_spread_eur_mwh=p_switch - base_term.hub_price_eur_mwh,
                    distance_to_switch_eur_mwh=p_switch - alt_term.hub_price_eur_mwh,
                    delivered_energy_alt_mwh=deliv_alt,
                    boil_off_delta_mwh=lost_alt - asgn.boil_off_lost_mwh,
                )
            )
    return tuple(points)


def _prune_berth_cliques(cliques: Sequence[tuple[int, ...]]) -> list[tuple[int, ...]]:
    """Keep only maximal berth-exclusivity cliques (exact; drops duplicate/subsumed rows)."""

    unique: list[frozenset[int]] = []
    seen: set[frozenset[int]] = set()
    for clique in cliques:
        fs = frozenset(clique)
        if len(fs) > 1 and fs not in seen:
            seen.add(fs)
            unique.append(fs)
    # Sort largest first so subsumption check only scans already-kept larger cliques.
    unique.sort(key=len, reverse=True)
    maximal: list[frozenset[int]] = []
    for fs in unique:
        if any(fs <= kept for kept in maximal):
            continue
        maximal.append(fs)
    return [tuple(sorted(fs)) for fs in maximal]


def optimize_lng_fleet_milp(
    cargoes: Sequence[LngCargoInput],
    terminals: Sequence[LngTerminalInput],
    voyage_options: Sequence[VoyageSpeedOption],
    *,
    horizon_days: int = 30,
    max_anchorage_wait_days: int = 7,
    must_deliver_all: bool = True,
    eur_usd_fx: float = 1.08,
    mip_rel_gap: float | None = None,
) -> LngMilpResult:
    """Solve joint multi-cargo LNG routing, speed, berth, and tank send-out MILP via HiGHS."""

    t0 = time.perf_counter()
    if horizon_days < 1 or horizon_days > 366:
        raise ValueError("horizon_days must be in [1, 366]")
    if max_anchorage_wait_days < 0 or max_anchorage_wait_days > 60:
        raise ValueError("max_anchorage_wait_days must be in [0, 60]")
    if not cargoes or not terminals:
        raise ValueError("cargoes and terminals must be non-empty")
    if mip_rel_gap is not None and (not math.isfinite(mip_rel_gap) or mip_rel_gap < 0.0):
        raise ValueError("mip_rel_gap must be finite and non-negative")

    from eurogas_quant.compute_kernel import boil_off_delivered_fast

    cargo_map = {c.cargo_id: c for c in cargoes}
    term_map = {t.terminal_id: t for t in terminals}
    ordered_cargoes = sorted(cargoes, key=lambda c: c.cargo_id)
    ordered_terminals = sorted(terminals, key=lambda t: t.terminal_id)
    term_idx = {t.terminal_id: idx for idx, t in enumerate(ordered_terminals)}

    # Build candidate binary arrival decisions with exact infeasibility & cost-dominance pruning:
    # 1) Drop arrivals whose delivered energy exceeds the maximum single-day tank+sendout headroom.
    # 2) For the same (cargo_id, terminal_id, berth_day, delivered_mwh), keep only the lowest-cost
    #    voyage/wait combination (identical footprint in every row, strictly dominated objective).
    raw_best_by_key: dict[
        tuple[str, str, int, int],
        tuple[LngCargoInput, VoyageSpeedOption, int, int, float, float, float, float],
    ] = {}
    pruned_for_tank_cap: set[str] = set()
    for opt in sorted(
        voyage_options, key=lambda o: (o.cargo_id, o.terminal_id, o.speed_mode, o.voyage_days)
    ):
        cargo = cargo_map.get(opt.cargo_id)
        term = term_map.get(opt.terminal_id)
        if cargo is None or term is None:
            continue
        if (
            not cargo.divertible
            and cargo.current_terminal_id
            and opt.terminal_id != cargo.current_terminal_id
        ):
            continue
        allowed_days = (
            set(term.available_arrival_days)
            if term.available_arrival_days is not None
            else set(range(horizon_days))
        )
        max_single_day_unload = (
            (term.tank_capacity_mwh - term.heel_min_mwh) + term.max_sendout_mwh_per_day + 1e-6
        )
        for wait in range(max_anchorage_wait_days + 1):
            berth_day = opt.voyage_days + wait
            if berth_day >= horizon_days or berth_day not in allowed_days:
                continue
            deliv, lost = boil_off_delivered_fast(
                cargo.loaded_energy_mwh,
                cargo.daily_boil_off_rate,
                opt.voyage_days,
                wait,
                extra_voy_bor=opt.extra_boil_off_rate_per_day,
            )
            if deliv > max_single_day_unload:
                pruned_for_tank_cap.add(cargo.cargo_id)
                continue
            billable_wait = max(0, wait - cargo.laytime_days)
            demurrage = billable_wait * cargo.demurrage_eur_per_day
            regas = deliv * term.regas_tariff_eur_mwh
            fob = cargo.loaded_energy_mwh * cargo.fob_cost_eur_mwh
            direct_cost = opt.voyage_cost_eur + opt.carbon_cost_eur + demurrage + regas + fob
            dom_key = (cargo.cargo_id, term.terminal_id, berth_day, round(deliv * 1000.0))
            cand = (cargo, opt, berth_day, wait, deliv, lost, demurrage, direct_cost)
            prev = raw_best_by_key.get(dom_key)
            if prev is None or direct_cost < prev[7] - 1e-9:
                raw_best_by_key[dom_key] = cand

    candidates = sorted(
        raw_best_by_key.values(),
        key=lambda c: (c[0].cargo_id, c[1].terminal_id, c[1].speed_mode, c[1].voyage_days, c[3]),
    )

    n_bin = len(candidates)
    n_terms = len(ordered_terminals)
    n_send = n_terms * horizon_days
    n_inv = n_terms * horizon_days
    n_vars = n_bin + n_send + n_inv

    def send_col(t_i: int, d: int) -> int:
        return n_bin + t_i * horizon_days + d

    def inv_col(t_i: int, d: int) -> int:
        return n_bin + n_send + t_i * horizon_days + d

    col_costs = [0.0] * n_vars
    col_lower = [0.0] * n_vars
    col_upper = [0.0] * n_vars
    integrality = [highspy.HighsVarType.kContinuous] * n_vars

    for idx, cand in enumerate(candidates):
        col_costs[idx] = -cand[7]
        col_lower[idx] = 0.0
        col_upper[idx] = 1.0
        integrality[idx] = highspy.HighsVarType.kInteger

    for t_i, term in enumerate(ordered_terminals):
        for d in range(horizon_days):
            s_c = send_col(t_i, d)
            day_price = (
                float(term.sendout_price_by_day[d])
                if term.sendout_price_by_day and d in term.sendout_price_by_day
                else term.hub_price_eur_mwh
            )
            col_costs[s_c] = day_price
            col_lower[s_c] = 0.0
            col_upper[s_c] = term.max_sendout_mwh_per_day

            i_c = inv_col(t_i, d)
            # Value residual terminal inventory at horizon end at terminal hub price so
            # late arrivals aren't artificially penalized for remaining tank gas.
            col_costs[i_c] = term.hub_price_eur_mwh if d == horizon_days - 1 else 0.0
            col_lower[i_c] = term.heel_min_mwh
            col_upper[i_c] = term.tank_capacity_mwh

    row_lower: list[float] = []
    row_upper: list[float] = []
    row_starts: list[int] = []
    row_indices: list[int] = []
    row_values: list[float] = []

    def add_row(lb: float, ub: float, entries: Sequence[tuple[int, float]]) -> None:
        row_lower.append(lb)
        row_upper.append(ub)
        row_starts.append(len(row_indices))
        for col, coeff in entries:
            row_indices.append(col)
            row_values.append(coeff)

    # 1. Cargo assignment: each cargo assigned once (== 1 if must_deliver_all else <= 1).
    cand_by_cargo: dict[str, list[int]] = {c.cargo_id: [] for c in ordered_cargoes}
    cand_by_term_day: dict[tuple[int, int], list[int]] = {}
    for idx, (cargo, opt, bday, *_rest) in enumerate(candidates):
        cand_by_cargo[cargo.cargo_id].append(idx)
        cand_by_term_day.setdefault((term_idx[opt.terminal_id], bday), []).append(idx)

    for cargo in ordered_cargoes:
        cols = cand_by_cargo[cargo.cargo_id]
        if not cols:
            if must_deliver_all:
                return LngMilpResult(
                    feasible=False,
                    status=(
                        INFEASIBLE_STATUS
                        if cargo.cargo_id in pruned_for_tank_cap
                        else f"no_candidate_arrival_for_{cargo.cargo_id}"
                    ),
                    total_portfolio_margin_eur=0.0,
                    total_loaded_mwh=sum(c.loaded_energy_mwh for c in ordered_cargoes),
                    total_delivered_mwh=0.0,
                    total_boil_off_lost_mwh=0.0,
                    assignments=(),
                    terminal_schedules=(),
                    switching_prices=(),
                    solve_ms=(time.perf_counter() - t0) * 1000.0,
                )
            continue
        lb = 1.0 if must_deliver_all else 0.0
        add_row(lb, 1.0, [(c_idx, 1.0) for c_idx in cols])

    # 2. Hard berth exclusivity: at most 1 cargo berthing in any rolling turnaround window.
    #    Keep only maximal cliques per terminal to avoid redundant rows in HiGHS presolve.
    for t_i, term in enumerate(ordered_terminals):
        window = term.berth_turnaround_days
        raw_cliques: list[tuple[int, ...]] = []
        for tau in range(horizon_days):
            cols_in_window: list[int] = []
            start_d = max(0, tau - window + 1)
            for d in range(start_d, tau + 1):
                cols_in_window.extend(cand_by_term_day.get((t_i, d), ()))
            if len(cols_in_window) > 1:
                raw_cliques.append(tuple(cols_in_window))
        for clique in _prune_berth_cliques(raw_cliques):
            add_row(0.0, 1.0, [(c_idx, 1.0) for c_idx in clique])

    # 3. Daily tank mass balance (with exact boil-off-adjusted delivered energy):
    #    I_{t, d} - I_{t, d-1} + s_{t, d} - sum_{c -> (t, d)} E_delivered * y = 0
    for t_i, term in enumerate(ordered_terminals):
        for d in range(horizon_days):
            entries = [(inv_col(t_i, d), 1.0), (send_col(t_i, d), 1.0)]
            if d > 0:
                entries.append((inv_col(t_i, d - 1), -1.0))
                rhs = 0.0
            else:
                rhs = term.initial_tank_mwh
            for c_idx in cand_by_term_day.get((t_i, d), ()):
                deliv = candidates[c_idx][4]
                entries.append((c_idx, -deliv))
            add_row(rhs, rhs, entries)

    h = new_highs(highspy)
    h.setOptionValue("time_limit", float(MILP_TIME_LIMIT_SECONDS))
    if mip_rel_gap is not None:
        h.setOptionValue("mip_rel_gap", float(mip_rel_gap))
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)
    built = [h.addCols(n_vars, col_costs, col_lower, col_upper, 0, [], [], [])]
    if n_bin > 0:
        built.append(
            h.changeColsIntegrality(
                n_bin,
                list(range(n_bin)),
                integrality[:n_bin],
            )
        )
    if row_lower:
        built.append(
            h.addRows(
                len(row_lower),
                row_lower,
                row_upper,
                len(row_indices),
                row_starts,
                row_indices,
                row_values,
            )
        )
    # A refused block leaves a model without its berth, tank or assignment rows (or with
    # fractional "binaries") that still solves; never report a schedule from it.
    if highspy.HighsStatus.kError in built:
        raise RuntimeError("HiGHS refused the LNG fleet model (bounds, integrality or rows)")

    h.run()
    status = h.getModelStatus()
    initial_tank_value = sum(t.initial_tank_mwh * t.hub_price_eur_mwh for t in ordered_terminals)
    info = h.getInfo()
    raw_dual_bound = getattr(info, "mip_dual_bound", None)
    best_bound_eur = (
        float(raw_dual_bound) - initial_tank_value
        if raw_dual_bound is not None and math.isfinite(float(raw_dual_bound))
        else None
    )
    raw_mip_gap = getattr(info, "mip_gap", None)
    mip_gap = (
        float(raw_mip_gap)
        if raw_mip_gap is not None and math.isfinite(float(raw_mip_gap))
        else None
    )
    if status != highspy.HighsModelStatus.kOptimal:
        return LngMilpResult(
            feasible=False,
            status=(
                TIME_LIMIT_STATUS
                if status == highspy.HighsModelStatus.kTimeLimit
                else INFEASIBLE_STATUS
                if status == highspy.HighsModelStatus.kInfeasible
                else str(status)
            ),
            total_portfolio_margin_eur=0.0,
            total_loaded_mwh=sum(c.loaded_energy_mwh for c in ordered_cargoes),
            total_delivered_mwh=0.0,
            total_boil_off_lost_mwh=0.0,
            assignments=(),
            terminal_schedules=(),
            switching_prices=(),
            solve_ms=(time.perf_counter() - t0) * 1000.0,
            best_bound_eur=best_bound_eur,
            mip_gap=mip_gap,
        )

    col_val = list(h.getSolution().col_value)
    # Subtract initial tank gas value so margin reflects incremental cargo value.
    total_margin = float(h.getObjectiveValue()) - initial_tank_value

    assignments: list[CargoAssignment] = []
    unload_grid: dict[int, list[float]] = {t_i: [0.0] * horizon_days for t_i in range(n_terms)}
    for idx, cand in enumerate(candidates):
        cargo, opt, bday, wait, deliv, lost, demurrage, _direct_cost = cand
        if col_val[idx] > 0.5:
            term = term_map[opt.terminal_id]
            t_i = term_idx[opt.terminal_id]
            unload_grid[t_i][bday] += deliv
            gross_rev = deliv * term.hub_price_eur_mwh
            regas = deliv * term.regas_tariff_eur_mwh
            fob = cargo.loaded_energy_mwh * cargo.fob_cost_eur_mwh
            net_margin = (
                gross_rev - regas - opt.voyage_cost_eur - opt.carbon_cost_eur - demurrage - fob
            )
            netback = (
                gross_rev - regas - opt.voyage_cost_eur - opt.carbon_cost_eur - demurrage
            ) / cargo.loaded_energy_mwh
            assignments.append(
                CargoAssignment(
                    cargo_id=cargo.cargo_id,
                    terminal_id=term.terminal_id,
                    hub=term.hub,
                    speed_mode=opt.speed_mode,
                    voyage_days=opt.voyage_days,
                    berth_day=bday,
                    anchorage_wait_days=wait,
                    loaded_energy_mwh=cargo.loaded_energy_mwh,
                    delivered_energy_mwh=deliv,
                    boil_off_lost_mwh=lost,
                    voyage_cost_eur=opt.voyage_cost_eur,
                    demurrage_cost_eur=demurrage,
                    regas_cost_eur=regas,
                    gross_revenue_eur=gross_rev,
                    net_margin_eur=net_margin,
                    netback_eur_mwh=netback,
                    carbon_cost_eur=opt.carbon_cost_eur,
                )
            )

    schedules: list[TerminalDailySchedule] = []
    for t_i, term in enumerate(ordered_terminals):
        sendouts = tuple(max(0.0, float(col_val[send_col(t_i, d)])) for d in range(horizon_days))
        tanks = tuple(max(0.0, float(col_val[inv_col(t_i, d)])) for d in range(horizon_days))
        peak_pct = 100.0 * max(tanks) / term.tank_capacity_mwh if tanks else 0.0
        schedules.append(
            TerminalDailySchedule(
                terminal_id=term.terminal_id,
                hub=term.hub,
                daily_unload_mwh=tuple(unload_grid[t_i]),
                daily_sendout_mwh=sendouts,
                daily_ending_tank_mwh=tanks,
                peak_tank_utilization_pct=peak_pct,
            )
        )

    switching = compute_switching_prices(
        assignments,
        cargo_map,
        term_map,
        voyage_options,
        eur_usd_fx=eur_usd_fx,
    )

    total_loaded = sum(a.loaded_energy_mwh for a in assignments)
    total_delivered = sum(a.delivered_energy_mwh for a in assignments)
    total_lost = sum(a.boil_off_lost_mwh for a in assignments)

    return LngMilpResult(
        feasible=True,
        status="optimal",
        total_portfolio_margin_eur=total_margin,
        total_loaded_mwh=total_loaded,
        total_delivered_mwh=total_delivered,
        total_boil_off_lost_mwh=total_lost,
        assignments=tuple(sorted(assignments, key=lambda a: (a.berth_day, a.cargo_id))),
        terminal_schedules=tuple(schedules),
        switching_prices=switching,
        solve_ms=(time.perf_counter() - t0) * 1000.0,
        best_bound_eur=best_bound_eur,
        mip_gap=mip_gap,
    )
