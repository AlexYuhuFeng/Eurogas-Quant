"""Multi-year European gas Swing Contract HiGHS LP optimizer with Make-Up & Carry-Forward.

Models institutional long-term pipeline / LNG supply swing contracts (comparable to KYOS KySwing
and Lacima Swing):

* Daily delivery flexibility between ``min_dcq_mwh`` and ``max_dcq_mwh``.
* Contract-year Annual Contract Quantity (ACQ) Take-or-Pay (``acq_min_mwh``) and ceiling
  (``acq_max_mwh``).
* **Make-Up Gas Bank**: if the buyer takes below ``acq_min_mwh`` in year ``y``, the shortfall is
  paid at the Take-or-Pay price and banked as Make-Up Gas that can be recovered in subsequent
  years (above that year's ``acq_min_mwh``, up to ``acq_max_mwh``) at a small recovery fee.
* **Carry-Forward Credit Bank**: volumes lifted above ``acq_min_mwh`` in year ``y`` earn
  Carry-Forward credits (capped at ``carry_forward_cap_mwh``) that reduce subsequent years'
  mandatory Take-or-Pay threshold.

Pure domain optimization (HiGHS LP): no DB, no HTTP, no clock. Advisory only (Rule 8).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import highspy

from eurogas_quant.core.numeric_threads import new_highs

SWING_TIME_LIMIT_SECONDS = 10.0


@dataclass(frozen=True, slots=True)
class SwingPeriod:
    """One delivery period (day or month) belonging to a contract year."""

    period_id: str
    contract_year: int
    market_price_eur_mwh: float
    contract_price_eur_mwh: float
    min_dcq_mwh: float
    max_dcq_mwh: float

    def __post_init__(self) -> None:
        if self.min_dcq_mwh < 0.0 or self.max_dcq_mwh < self.min_dcq_mwh:
            raise ValueError(f"period {self.period_id}: invalid DCQ bounds")


@dataclass(frozen=True, slots=True)
class SwingYearTerms:
    """Annual ACQ, Take-or-Pay, Make-Up, and Carry-Forward terms for one contract year."""

    contract_year: int
    acq_min_mwh: float
    acq_max_mwh: float
    top_price_eur_mwh: float
    allow_makeup: bool = True
    makeup_recovery_fee_eur_mwh: float = 0.0
    carry_forward_cap_mwh: float = 0.0

    def __post_init__(self) -> None:
        if self.acq_min_mwh < 0.0 or self.acq_max_mwh < self.acq_min_mwh:
            raise ValueError(f"year {self.contract_year}: invalid ACQ bounds")
        if self.carry_forward_cap_mwh < 0.0:
            raise ValueError(f"year {self.contract_year}: carry_forward_cap_mwh must be >= 0")


@dataclass(frozen=True, slots=True)
class SwingYearSummary:
    """Optimal annual take, Make-Up accrual/recovery, and Carry-Forward balance."""

    contract_year: int
    base_take_mwh: float
    makeup_accrued_mwh: float
    makeup_recovered_mwh: float
    makeup_ending_bank_mwh: float
    carry_forward_used_mwh: float
    carry_forward_ending_bank_mwh: float
    annual_margin_eur: float


@dataclass(frozen=True, slots=True)
class SwingContractResult:
    """Complete HiGHS LP solution for a multi-year Swing Contract."""

    status: str
    total_margin_eur: float | None
    period_takes_mwh: tuple[tuple[str, float], ...]
    year_summaries: tuple[SwingYearSummary, ...]
    human_review_required: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "total_margin_eur": (
                None if self.total_margin_eur is None else round(self.total_margin_eur, 2)
            ),
            "period_takes_mwh": [
                {"period_id": pid, "take_mwh": round(val, 3)} for pid, val in self.period_takes_mwh
            ],
            "year_summaries": [
                {
                    "contract_year": ys.contract_year,
                    "base_take_mwh": round(ys.base_take_mwh, 2),
                    "makeup_accrued_mwh": round(ys.makeup_accrued_mwh, 2),
                    "makeup_recovered_mwh": round(ys.makeup_recovered_mwh, 2),
                    "makeup_ending_bank_mwh": round(ys.makeup_ending_bank_mwh, 2),
                    "carry_forward_used_mwh": round(ys.carry_forward_used_mwh, 2),
                    "carry_forward_ending_bank_mwh": round(ys.carry_forward_ending_bank_mwh, 2),
                    "annual_margin_eur": round(ys.annual_margin_eur, 2),
                }
                for ys in self.year_summaries
            ],
            "human_review_required": self.human_review_required,
        }


def optimize_swing_contract(
    periods: Sequence[SwingPeriod],
    year_terms: Sequence[SwingYearTerms],
    *,
    initial_makeup_bank_mwh: float = 0.0,
    initial_carry_forward_bank_mwh: float = 0.0,
) -> SwingContractResult:
    """Solve multi-year swing dispatch with Make-Up and Carry-Forward banks via HiGHS LP."""

    if not periods or not year_terms:
        raise ValueError("periods and year_terms must be non-empty")
    if initial_makeup_bank_mwh < 0.0 or initial_carry_forward_bank_mwh < 0.0:
        raise ValueError("initial banks must be non-negative")

    ordered_years = sorted(year_terms, key=lambda y: y.contract_year)
    year_idx = {y.contract_year: idx for idx, y in enumerate(ordered_years)}
    n_p = len(periods)
    n_y = len(ordered_years)

    periods_by_year: list[list[int]] = [[] for _ in range(n_y)]
    for p_i, p in enumerate(periods):
        if p.contract_year not in year_idx:
            raise ValueError(f"period {p.period_id}: unknown contract_year {p.contract_year}")
        periods_by_year[year_idx[p.contract_year]].append(p_i)

    # Columns:
    #   0 .. n_p - 1               : q_t (base contract take in period t)
    #   n_p .. 2*n_p - 1           : mu_rec_t (Make-Up recovery lifted in period t)
    #   Per year y (6 vars each):
    #     short_y  (ToP shortfall paid at top_price & banked into Make-Up if allow_makeup)
    #     mu_bank_y (ending Make-Up bank at end of year y)
    #     cf_earn_y (Carry-Forward credit earned from over-taking above acq_min in year y)
    #     cf_use_y  (Carry-Forward credit applied to reduce year y's ToP requirement)
    #     cf_bank_y (ending Carry-Forward bank at end of year y)
    inf = highspy.kHighsInf
    base_y = 2 * n_p

    def col_q(p_i: int) -> int:
        return p_i

    def col_mu_rec(p_i: int) -> int:
        return n_p + p_i

    def col_short(y_i: int) -> int:
        return base_y + 5 * y_i

    def col_mu_bank(y_i: int) -> int:
        return base_y + 5 * y_i + 1

    def col_cf_earn(y_i: int) -> int:
        return base_y + 5 * y_i + 2

    def col_cf_use(y_i: int) -> int:
        return base_y + 5 * y_i + 3

    def col_cf_bank(y_i: int) -> int:
        return base_y + 5 * y_i + 4

    n_vars = base_y + 5 * n_y
    costs = [0.0] * n_vars
    lowers = [0.0] * n_vars
    uppers = [inf] * n_vars

    for p_i, p in enumerate(periods):
        yt = ordered_years[year_idx[p.contract_year]]
        # Base take earns (market_price - contract_price) per MWh.
        costs[col_q(p_i)] = p.market_price_eur_mwh - p.contract_price_eur_mwh
        lowers[col_q(p_i)] = 0.0
        uppers[col_q(p_i)] = p.max_dcq_mwh

        # Make-Up gas was already paid when accrued; recovery earns (market_price - recovery_fee).
        costs[col_mu_rec(p_i)] = p.market_price_eur_mwh - yt.makeup_recovery_fee_eur_mwh
        lowers[col_mu_rec(p_i)] = 0.0
        uppers[col_mu_rec(p_i)] = p.max_dcq_mwh if yt.allow_makeup else 0.0

    for y_i, yt in enumerate(ordered_years):
        # Paying ToP shortfall costs top_price_eur_mwh per MWh.
        costs[col_short(y_i)] = -yt.top_price_eur_mwh
        uppers[col_short(y_i)] = yt.acq_min_mwh if yt.allow_makeup else 0.0
        uppers[col_cf_earn(y_i)] = yt.carry_forward_cap_mwh
        uppers[col_cf_bank(y_i)] = yt.carry_forward_cap_mwh if yt.carry_forward_cap_mwh > 0 else inf

    row_lower: list[float] = []
    row_upper: list[float] = []
    row_starts: list[int] = []
    row_indices: list[int] = []
    row_values: list[float] = []

    def add_row(lb: float, ub: float, entries: Sequence[tuple[int, float]]) -> None:
        row_lower.append(lb)
        row_upper.append(ub)
        row_starts.append(len(row_indices))
        for c, v in entries:
            row_indices.append(c)
            row_values.append(v)

    # 1. Per-period DCQ bounds: min_dcq <= q_t + mu_rec_t <= max_dcq
    for p_i, p in enumerate(periods):
        add_row(p.min_dcq_mwh, p.max_dcq_mwh, [(col_q(p_i), 1.0), (col_mu_rec(p_i), 1.0)])

    # 2. Per-year ACQ, ToP, Make-Up bank, and Carry-Forward bank conservation.
    for y_i, yt in enumerate(ordered_years):
        p_indices = periods_by_year[y_i]
        # Total physical lift <= acq_max: sum(q_t + mu_rec_t) <= acq_max
        add_row(
            0.0,
            yt.acq_max_mwh,
            [(col_q(p_i), 1.0) for p_i in p_indices]
            + [(col_mu_rec(p_i), 1.0) for p_i in p_indices],
        )
        # Exact ToP balance: sum(q_t) + short_y + cf_use_y - cf_earn_y >= acq_min.
        # Because short_y costs top_price > 0 and cf_use_y consumes banked credits, the LP
        # only sets cf_earn_y > 0 when sum(q_t) > acq_min (over-lifting above ToP).
        add_row(
            yt.acq_min_mwh,
            inf,
            [(col_q(p_i), 1.0) for p_i in p_indices]
            + [(col_short(y_i), 1.0), (col_cf_use(y_i), 1.0), (col_cf_earn(y_i), -1.0)],
        )
        # Also guarantee sum(q_t) + short_y + cf_use_y >= acq_min (redundant when cf_earn >= 0,
        # kept explicit for clarity).
        # Tiny cost on cf_earn prevents fabricating carry-forward via paid ToP shortfall.
        costs[col_cf_earn(y_i)] = -1e-6
        # Make-Up recovery in year y cannot exceed opening Make-Up bank from prior years:
        #   sum(mu_rec_t) <= prev_mu_bank
        if y_i == 0:
            add_row(
                0.0,
                initial_makeup_bank_mwh,
                [(col_mu_rec(p_i), 1.0) for p_i in p_indices],
            )
            # mu_bank_0 = initial_makeup + short_0 - sum(mu_rec_t)
            add_row(
                initial_makeup_bank_mwh,
                initial_makeup_bank_mwh,
                [(col_mu_bank(0), 1.0), (col_short(0), -1.0)]
                + [(col_mu_rec(p_i), 1.0) for p_i in p_indices],
            )
            # cf_use_0 <= initial_cf_bank
            add_row(0.0, initial_carry_forward_bank_mwh, [(col_cf_use(0), 1.0)])
            # cf_bank_0 = initial_cf + cf_earn_0 - cf_use_0
            add_row(
                initial_carry_forward_bank_mwh,
                initial_carry_forward_bank_mwh,
                [(col_cf_bank(0), 1.0), (col_cf_earn(0), -1.0), (col_cf_use(0), 1.0)],
            )
        else:
            # sum(mu_rec_t) - mu_bank_{y-1} <= 0
            add_row(
                -inf,
                0.0,
                [(col_mu_rec(p_i), 1.0) for p_i in p_indices] + [(col_mu_bank(y_i - 1), -1.0)],
            )
            # mu_bank_y - mu_bank_{y-1} - short_y + sum(mu_rec_t) = 0
            add_row(
                0.0,
                0.0,
                [(col_mu_bank(y_i), 1.0), (col_mu_bank(y_i - 1), -1.0), (col_short(y_i), -1.0)]
                + [(col_mu_rec(p_i), 1.0) for p_i in p_indices],
            )
            # cf_use_y - cf_bank_{y-1} <= 0
            add_row(-inf, 0.0, [(col_cf_use(y_i), 1.0), (col_cf_bank(y_i - 1), -1.0)])
            # cf_bank_y - cf_bank_{y-1} - cf_earn_y + cf_use_y = 0
            add_row(
                0.0,
                0.0,
                [
                    (col_cf_bank(y_i), 1.0),
                    (col_cf_bank(y_i - 1), -1.0),
                    (col_cf_earn(y_i), -1.0),
                    (col_cf_use(y_i), 1.0),
                ],
            )

    h = new_highs(highspy)
    h.setOptionValue("time_limit", float(SWING_TIME_LIMIT_SECONDS))
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)
    h.addCols(n_vars, costs, lowers, uppers, 0, [], [], [])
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
    status = h.getModelStatus()
    if status != highspy.HighsModelStatus.kOptimal:
        label = (
            "time_limit_reached" if status == highspy.HighsModelStatus.kTimeLimit else "infeasible"
        )
        return SwingContractResult(
            status=label,
            total_margin_eur=None,
            period_takes_mwh=(),
            year_summaries=(),
        )

    sol = list(h.getSolution().col_value)
    period_takes = tuple(
        (periods[p_i].period_id, max(0.0, float(sol[col_q(p_i)] + sol[col_mu_rec(p_i)])))
        for p_i in range(n_p)
    )
    summaries: list[SwingYearSummary] = []
    for y_i, yt in enumerate(ordered_years):
        p_indices = periods_by_year[y_i]
        base_take = sum(max(0.0, float(sol[col_q(p_i)])) for p_i in p_indices)
        mu_rec = sum(max(0.0, float(sol[col_mu_rec(p_i)])) for p_i in p_indices)
        short = max(0.0, float(sol[col_short(y_i)]))
        mu_bank = max(0.0, float(sol[col_mu_bank(y_i)]))
        cf_use = max(0.0, float(sol[col_cf_use(y_i)]))
        cf_bank = max(0.0, float(sol[col_cf_bank(y_i)]))
        annual_margin = (
            sum(
                float(sol[col_q(p_i)]) * costs[col_q(p_i)]
                + float(sol[col_mu_rec(p_i)]) * costs[col_mu_rec(p_i)]
                for p_i in p_indices
            )
            - short * yt.top_price_eur_mwh
        )
        summaries.append(
            SwingYearSummary(
                contract_year=yt.contract_year,
                base_take_mwh=base_take,
                makeup_accrued_mwh=short,
                makeup_recovered_mwh=mu_rec,
                makeup_ending_bank_mwh=mu_bank,
                carry_forward_used_mwh=cf_use,
                carry_forward_ending_bank_mwh=cf_bank,
                annual_margin_eur=annual_margin,
            )
        )

    obj = float(h.getObjectiveValue())
    return SwingContractResult(
        status="optimal",
        total_margin_eur=obj if math.isfinite(obj) else None,
        period_takes_mwh=period_takes,
        year_summaries=tuple(summaries),
    )
