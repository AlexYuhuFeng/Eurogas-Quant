"""LNG split-discharge optimization, stochastic diversion optionality, and regas slot synergy.

Extends :mod:`milp_optimizer` and :mod:`regas_contract` with three institutional LNG desk
capabilities (comparable to Lacima LNG Shipping Optimiser and KYOS KyLNG):

1. **Partial / Split-Cargo Discharge** (:func:`optimize_split_discharge`): jointly solves
   whether a full-size carrier should discharge 100% at one terminal or split across two
   receiving terminals (accounting for inter-terminal sailing days, extra boil-off, second
   port call fee, minimum parcel size, and terminal tank headroom).
2. **Stochastic ETA & Hub-Spread Diversion Option Value**
   (:func:`value_stochastic_diversion_option`): values a divertible cargo's flexibility across
   as ``Diversion Option Value = E[Recourse] - E[Static Here-and-Now]``.
3. **Regas Slot Auction Portfolio Synergy** (:func:`evaluate_regas_slot_synergy`): combines
   a slot's standalone reference bid ceiling with Whole-Book incremental network value and
   stochastic diversion optionality.

Pure domain analytics: no DB, no HTTP, no clock. Advisory only (``AGENTS.md`` Rule 8).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from eurogas_quant.compute_kernel import boil_off_delivered_fast
from eurogas_quant.lng.milp_optimizer import (
    LngCargoInput,
    LngTerminalInput,
    VoyageSpeedOption,
    optimize_lng_fleet_milp,
)
from eurogas_quant.optimization.whole_book import Book, optimise


@dataclass(frozen=True, slots=True)
class SplitDischargeLeg:
    """One inter-terminal sailing leg enabling partial discharge at two terminals."""

    first_terminal_id: str
    second_terminal_id: str
    inter_terminal_days: int
    second_port_and_transit_eur: float
    min_parcel_fraction: float = 0.25

    def __post_init__(self) -> None:
        if self.first_terminal_id == self.second_terminal_id:
            raise ValueError("split discharge requires two distinct terminals")
        if self.inter_terminal_days < 1:
            raise ValueError("inter_terminal_days must be >= 1")
        if self.second_port_and_transit_eur < 0.0:
            raise ValueError("second_port_and_transit_eur must be non-negative")
        if not (0.05 <= self.min_parcel_fraction <= 0.5):
            raise ValueError("min_parcel_fraction must lie in [0.05, 0.5]")


@dataclass(frozen=True, slots=True)
class SplitDischargePlan:
    """Optimal single-port vs. two-port split discharge evaluation for one LNG cargo."""

    cargo_id: str
    is_split: bool
    first_terminal_id: str
    second_terminal_id: str | None
    first_parcel_mwh: float
    second_parcel_mwh: float
    total_delivered_mwh: float
    total_boil_off_lost_mwh: float
    net_margin_eur: float
    best_single_terminal_id: str | None
    best_single_margin_eur: float | None
    split_uplift_eur: float
    human_review_required: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "cargo_id": self.cargo_id,
            "is_split": self.is_split,
            "first_terminal_id": self.first_terminal_id,
            "second_terminal_id": self.second_terminal_id,
            "first_parcel_mwh": round(self.first_parcel_mwh, 2),
            "second_parcel_mwh": round(self.second_parcel_mwh, 2),
            "total_delivered_mwh": round(self.total_delivered_mwh, 2),
            "total_boil_off_lost_mwh": round(self.total_boil_off_lost_mwh, 2),
            "net_margin_eur": round(self.net_margin_eur, 2),
            "best_single_terminal_id": self.best_single_terminal_id,
            "best_single_margin_eur": (
                None
                if self.best_single_margin_eur is None
                else round(self.best_single_margin_eur, 2)
            ),
            "split_uplift_eur": round(self.split_uplift_eur, 2),
            "human_review_required": self.human_review_required,
        }


def optimize_split_discharge(
    cargo: LngCargoInput,
    terminals: Sequence[LngTerminalInput],
    voyage_options: Sequence[VoyageSpeedOption],
    split_legs: Sequence[SplitDischargeLeg],
) -> SplitDischargePlan:
    """Compare single-terminal discharge against all candidate two-terminal split discharges.

    Accounts for available tank headroom ``(tank_capacity - initial_tank + max_sendout)`` at
    each terminal, inter-terminal boil-off on the remaining onboard volume, regas tariffs,
    voyage + carbon costs, and the second port call fee.
    """

    term_map = {t.terminal_id: t for t in terminals}
    fob_cost = cargo.loaded_energy_mwh * cargo.fob_cost_eur_mwh

    # 1. Best feasible single-terminal option.
    best_single: tuple[float, str, float, float] | None = None
    opts_by_term: dict[str, list[VoyageSpeedOption]] = {}
    for opt in voyage_options:
        if opt.cargo_id != cargo.cargo_id or opt.terminal_id not in term_map:
            continue
        opts_by_term.setdefault(opt.terminal_id, []).append(opt)
        term = term_map[opt.terminal_id]
        deliv, lost = boil_off_delivered_fast(
            cargo.loaded_energy_mwh,
            cargo.daily_boil_off_rate,
            opt.voyage_days,
            0,
            extra_voy_bor=opt.extra_boil_off_rate_per_day,
        )
        headroom = (term.tank_capacity_mwh - term.initial_tank_mwh) + term.max_sendout_mwh_per_day
        if deliv > headroom + 1e-6:
            continue
        margin = (
            deliv * (term.hub_price_eur_mwh - term.regas_tariff_eur_mwh)
            - opt.voyage_cost_eur
            - opt.carbon_cost_eur
            - fob_cost
        )
        if best_single is None or margin > best_single[0]:
            best_single = (margin, term.terminal_id, deliv, lost)

    # 2. Best feasible two-terminal split discharge across split_legs.
    best_split: tuple[float, str, str, float, float, float, float] | None = None
    for leg in split_legs:
        t1 = term_map.get(leg.first_terminal_id)
        t2 = term_map.get(leg.second_terminal_id)
        if t1 is None or t2 is None:
            continue
        headroom1 = (t1.tank_capacity_mwh - t1.initial_tank_mwh) + t1.max_sendout_mwh_per_day
        headroom2 = (t2.tank_capacity_mwh - t2.initial_tank_mwh) + t2.max_sendout_mwh_per_day
        net1 = t1.hub_price_eur_mwh - t1.regas_tariff_eur_mwh
        net2 = t2.hub_price_eur_mwh - t2.regas_tariff_eur_mwh
        inter_retain = (1.0 - cargo.daily_boil_off_rate) ** leg.inter_terminal_days

        for opt in opts_by_term.get(t1.terminal_id, ()):
            arrived1, lost_leg1 = boil_off_delivered_fast(
                cargo.loaded_energy_mwh,
                cargo.daily_boil_off_rate,
                opt.voyage_days,
                0,
                extra_voy_bor=opt.extra_boil_off_rate_per_day,
            )
            min_p1 = leg.min_parcel_fraction * arrived1
            max_p1_by_min2 = (1.0 - leg.min_parcel_fraction) * arrived1
            # Upper bound on parcel 1: cannot exceed terminal 1 headroom or violate min parcel 2.
            ub_p1 = min(headroom1, max_p1_by_min2)
            # Lower bound on parcel 1: remaining onboard energy after inter-terminal boil-off
            # must fit inside terminal 2 headroom.
            min_p1_for_t2 = (
                arrived1 - (headroom2 / inter_retain) if inter_retain > 1e-9 else arrived1
            )
            lb_p1 = max(min_p1, min_p1_for_t2)
            if lb_p1 > ub_p1 + 1e-6:
                continue
            # Objective is linear in parcel 1: slope = net1 - inter_retain * net2.
            q1 = ub_p1 if net1 >= inter_retain * net2 else lb_p1
            remaining_onboard = max(0.0, arrived1 - q1)
            q2 = remaining_onboard * inter_retain
            lost_leg2 = remaining_onboard - q2
            total_deliv = q1 + q2
            total_lost = lost_leg1 + lost_leg2
            margin = (
                q1 * net1
                + q2 * net2
                - opt.voyage_cost_eur
                - opt.carbon_cost_eur
                - leg.second_port_and_transit_eur
                - fob_cost
            )
            if best_split is None or margin > best_split[0]:
                best_split = (
                    margin,
                    t1.terminal_id,
                    t2.terminal_id,
                    q1,
                    q2,
                    total_deliv,
                    total_lost,
                )

    if best_single is None and best_split is None:
        raise ValueError(f"cargo {cargo.cargo_id}: no feasible single or split discharge found")

    if best_split is not None and (best_single is None or best_split[0] > best_single[0] + 1e-6):
        s_margin, tid1, tid2, q1, q2, tot_d, tot_l = best_split
        uplift = s_margin - best_single[0] if best_single is not None else 0.0
        return SplitDischargePlan(
            cargo_id=cargo.cargo_id,
            is_split=True,
            first_terminal_id=tid1,
            second_terminal_id=tid2,
            first_parcel_mwh=q1,
            second_parcel_mwh=q2,
            total_delivered_mwh=tot_d,
            total_boil_off_lost_mwh=tot_l,
            net_margin_eur=s_margin,
            best_single_terminal_id=None if best_single is None else best_single[1],
            best_single_margin_eur=None if best_single is None else best_single[0],
            split_uplift_eur=uplift,
        )

    assert best_single is not None
    margin, tid, deliv, lost = best_single
    return SplitDischargePlan(
        cargo_id=cargo.cargo_id,
        is_split=False,
        first_terminal_id=tid,
        second_terminal_id=None,
        first_parcel_mwh=deliv,
        second_parcel_mwh=0.0,
        total_delivered_mwh=deliv,
        total_boil_off_lost_mwh=lost,
        net_margin_eur=margin,
        best_single_terminal_id=tid,
        best_single_margin_eur=margin,
        split_uplift_eur=0.0,
    )


@dataclass(frozen=True, slots=True)
class DiversionScenario:
    """One weighted future price & ETA-delay scenario for diversion option valuation."""

    scenario_id: str
    probability: float
    hub_price_overrides: Mapping[str, float] = ()  # type: ignore[assignment]
    eta_delay_days_by_terminal: Mapping[str, int] = ()  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if not self.scenario_id:
            raise ValueError("scenario_id must be non-empty")
        if not math.isfinite(self.probability) or self.probability <= 0.0:
            raise ValueError("probability must be finite and positive")


@dataclass(frozen=True, slots=True)
class StochasticDiversionResult:
    """Two-stage stochastic diversion option value (Recourse minus Here-and-Now Static)."""

    cargo_id: str
    static_terminal_id: str
    static_expected_margin_eur: float
    recourse_expected_margin_eur: float
    diversion_option_value_eur: float
    diversion_option_value_eur_per_mwh: float
    scenario_winners: tuple[tuple[str, str, float], ...]
    human_review_required: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "cargo_id": self.cargo_id,
            "static_terminal_id": self.static_terminal_id,
            "static_expected_margin_eur": round(self.static_expected_margin_eur, 2),
            "recourse_expected_margin_eur": round(self.recourse_expected_margin_eur, 2),
            "diversion_option_value_eur": round(self.diversion_option_value_eur, 2),
            "diversion_option_value_eur_per_mwh": round(self.diversion_option_value_eur_per_mwh, 4),
            "scenario_winners": [
                {"scenario_id": sid, "terminal_id": tid, "margin_eur": round(m, 2)}
                for sid, tid, m in self.scenario_winners
            ],
            "human_review_required": self.human_review_required,
        }


def value_stochastic_diversion_option(
    cargo: LngCargoInput,
    terminals: Sequence[LngTerminalInput],
    voyage_options: Sequence[VoyageSpeedOption],
    scenarios: Sequence[DiversionScenario],
    *,
    horizon_days: int = 45,
    max_anchorage_wait_days: int = 7,
) -> StochasticDiversionResult:
    """Compute exact two-stage stochastic LNG diversion option value across scenarios."""

    if not scenarios:
        raise ValueError("scenarios must be non-empty")
    total_prob = sum(s.probability for s in scenarios)
    if abs(total_prob - 1.0) > 1e-4:
        raise ValueError(f"scenario probabilities must sum to 1.0, got {total_prob:.6f}")

    candidate_terms = sorted(
        {opt.terminal_id for opt in voyage_options if opt.cargo_id == cargo.cargo_id}
    )
    if not candidate_terms:
        raise ValueError(f"no voyage options for cargo {cargo.cargo_id}")

    recourse_ev = 0.0
    static_ev_by_term: dict[str, float] = {tid: 0.0 for tid in candidate_terms}
    feasible_by_term: dict[str, bool] = {tid: True for tid in candidate_terms}
    scenario_winners: list[tuple[str, str, float]] = []

    for scen in scenarios:
        prob = scen.probability / total_prob
        price_ov = dict(scen.hub_price_overrides or {})
        delay_ov = dict(scen.eta_delay_days_by_terminal or {})

        scen_terms = [
            replace(
                t,
                hub_price_eur_mwh=float(price_ov.get(t.hub, t.hub_price_eur_mwh)),
            )
            for t in terminals
        ]
        scen_opts = [
            replace(
                o,
                voyage_days=max(0, o.voyage_days + int(delay_ov.get(o.terminal_id, 0))),
            )
            for o in voyage_options
            if o.cargo_id == cargo.cargo_id
        ]

        # Recourse optimum: can divert freely to the best terminal in this scenario.
        rec = optimize_lng_fleet_milp(
            [cargo],
            scen_terms,
            scen_opts,
            horizon_days=horizon_days,
            max_anchorage_wait_days=max_anchorage_wait_days,
        )
        if not rec.feasible or not rec.assignments:
            raise ValueError(
                f"scenario {scen.scenario_id} is infeasible for cargo {cargo.cargo_id}"
            )
        rec_margin = rec.total_portfolio_margin_eur
        recourse_ev += prob * rec_margin
        scenario_winners.append((scen.scenario_id, rec.assignments[0].terminal_id, rec_margin))

        # Static here-and-now value for each candidate terminal locked before uncertainty resolves.
        for tid in candidate_terms:
            if not feasible_by_term[tid]:
                continue
            locked_opts = [o for o in scen_opts if o.terminal_id == tid]
            res_t = optimize_lng_fleet_milp(
                [cargo],
                scen_terms,
                locked_opts,
                horizon_days=horizon_days,
                max_anchorage_wait_days=max_anchorage_wait_days,
            )
            if not res_t.feasible:
                feasible_by_term[tid] = False
            else:
                static_ev_by_term[tid] += prob * res_t.total_portfolio_margin_eur

    feasible_static = [(ev, tid) for tid, ev in static_ev_by_term.items() if feasible_by_term[tid]]
    if not feasible_static:
        raise ValueError("no single terminal is feasible across all scenarios")
    best_static_ev, best_static_tid = max(feasible_static, key=lambda x: x[0])
    opt_val = max(0.0, recourse_ev - best_static_ev)
    return StochasticDiversionResult(
        cargo_id=cargo.cargo_id,
        static_terminal_id=best_static_tid,
        static_expected_margin_eur=best_static_ev,
        recourse_expected_margin_eur=recourse_ev,
        diversion_option_value_eur=opt_val,
        diversion_option_value_eur_per_mwh=opt_val / cargo.loaded_energy_mwh,
        scenario_winners=tuple(scenario_winners),
    )


@dataclass(frozen=True, slots=True)
class RegasSlotSynergyValuation:
    """Standalone regas slot ceiling enhanced with Whole-Book synergy & diversion optionality."""

    slot_energy_mwh: float
    standalone_bid_limit_eur_mwh: float
    whole_book_baseline_eur: float
    whole_book_with_slot_eur: float
    whole_book_synergy_eur: float
    whole_book_synergy_eur_mwh: float
    diversion_option_value_eur: float
    diversion_option_eur_mwh: float
    synergy_adjusted_bid_limit_eur_mwh: float
    human_review_required: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "slot_energy_mwh": round(self.slot_energy_mwh, 2),
            "standalone_bid_limit_eur_mwh": round(self.standalone_bid_limit_eur_mwh, 4),
            "whole_book_baseline_eur": round(self.whole_book_baseline_eur, 2),
            "whole_book_with_slot_eur": round(self.whole_book_with_slot_eur, 2),
            "whole_book_synergy_eur": round(self.whole_book_synergy_eur, 2),
            "whole_book_synergy_eur_mwh": round(self.whole_book_synergy_eur_mwh, 4),
            "diversion_option_value_eur": round(self.diversion_option_value_eur, 2),
            "diversion_option_eur_mwh": round(self.diversion_option_eur_mwh, 4),
            "synergy_adjusted_bid_limit_eur_mwh": round(self.synergy_adjusted_bid_limit_eur_mwh, 4),
            "human_review_required": self.human_review_required,
        }


def evaluate_regas_slot_synergy(
    *,
    baseline_book: Book,
    book_with_slot: Book,
    standalone_bid_limit_eur_mwh: float,
    slot_energy_mwh: float,
    diversion_option_value_eur: float = 0.0,
) -> RegasSlotSynergyValuation:
    """Compute portfolio-synergy and diversion-option adjustments to a regas slot bid ceiling."""

    if slot_energy_mwh <= 0.0:
        raise ValueError("slot_energy_mwh must be positive")
    if diversion_option_value_eur < 0.0:
        raise ValueError("diversion_option_value_eur must be non-negative")

    base_res = optimise(baseline_book)
    slot_res = optimise(book_with_slot)
    synergy_eur = slot_res.best.value - base_res.best.value
    synergy_per_mwh = synergy_eur / slot_energy_mwh
    div_per_mwh = diversion_option_value_eur / slot_energy_mwh
    adjusted = standalone_bid_limit_eur_mwh + synergy_per_mwh + div_per_mwh
    return RegasSlotSynergyValuation(
        slot_energy_mwh=slot_energy_mwh,
        standalone_bid_limit_eur_mwh=standalone_bid_limit_eur_mwh,
        whole_book_baseline_eur=base_res.best.value,
        whole_book_with_slot_eur=slot_res.best.value,
        whole_book_synergy_eur=synergy_eur,
        whole_book_synergy_eur_mwh=synergy_per_mwh,
        diversion_option_value_eur=diversion_option_value_eur,
        diversion_option_eur_mwh=div_per_mwh,
        synergy_adjusted_bid_limit_eur_mwh=adjusted,
    )
