"""Solving a whole-book level: the HiGHS linear programme warm-started across gas days,
the circulation fallback, labels for forced and chosen gas, and the run deadline (see
``whole_book``)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date
from time import monotonic as _monotonic
from typing import Any

from .circulation import MAX_ARCS, MAX_NODES, Arc, solve_circulation
from .circulation import VERSION as _KERNEL
from .whole_book_solution import (
    _STORE_BOUNDS,
)
from .whole_book_types import (
    _ABOVE,
    _COMMITMENT_BIAS,
    _LOST,
    LP_SOLVER,
    MAX_LP_ARCS,
    DayPlan,
)

TIME_LIMIT_SECONDS = 10.0


#: The instant (``time.monotonic``) by which every solve of the caller's run must end, when the
#: caller set one (:func:`deadline`): each linear programme then runs for at most what is left
#: of it, never more than :data:`TIME_LIMIT_SECONDS`.
_DEADLINE: ContextVar[float | None] = ContextVar("whole_book_deadline", default=None)


@dataclass(slots=True)
class _DayLists:
    takes: list = field(default_factory=list)
    deliveries: list = field(default_factory=list)
    flows: list = field(default_factory=list)
    buys: list = field(default_factory=list)
    sells: list = field(default_factory=list)
    injections: list = field(default_factory=list)
    withdrawals: list = field(default_factory=list)
    stock: list = field(default_factory=list)
    unplaced: list = field(default_factory=list)
    imbalance: list = field(default_factory=list)

    def freeze(self, day: date) -> DayPlan:
        return DayPlan(
            day,
            tuple(self.takes),
            tuple(self.deliveries),
            tuple(self.flows),
            tuple(self.buys),
            tuple(self.sells),
            tuple(self.injections),
            tuple(self.withdrawals),
            tuple(self.stock),
            tuple(self.unplaced),
            tuple(self.imbalance),
        )


class NotSolved(RuntimeError):
    """The solver did not return a plan (out of time, or it stopped): there is no result,
    which is not the same as there being no plan."""


class BudgetSpent(NotSolved):
    """The caller's time for the whole run (:func:`deadline`) was spent before this solve
    ended: not computed in time, which is not the same as no answer."""


@contextmanager
def deadline(seconds: float | None, *, start: float | None = None) -> Iterator[float | None]:
    """Every solve in the block ends by ``start + seconds`` (``time.monotonic``; ``start``
    defaults to now), or raises :class:`BudgetSpent`. ``None``: no overall limit, each
    linear programme keeps :data:`TIME_LIMIT_SECONDS`. A solve that ends in time is the
    same solve: only the solver's time limit is lowered. Yields the deadline instant."""

    at = None if seconds is None else (_monotonic() if start is None else start) + seconds
    token = _DEADLINE.set(at)
    try:
        yield at
    finally:
        _DEADLINE.reset(token)


def time_left() -> float | None:
    """Seconds left of the caller's :func:`deadline` (``None``: none set)."""

    at = _DEADLINE.get()
    return None if at is None else at - _monotonic()


def _time_limit() -> float:
    """The time one linear programme may run: what is left of the deadline, at most the
    per-programme limit. Raises :class:`BudgetSpent` when nothing is left."""

    left = time_left()
    if left is None:
        return TIME_LIMIT_SECONDS
    if left <= 0:
        raise BudgetSpent("the time budget was spent before this solve")
    return min(TIME_LIMIT_SECONDS, left)


def _highs() -> Any | None:
    try:
        import highspy
    except ImportError:  # pragma: no cover - HiGHS is a core dependency
        return None
    return highspy


#: The kinds of gas the labels tell apart (``_Run._labels``).
_CHOSEN, _FORCED, _CASHABLE = "chosen", "forced", "cashable"


@dataclass(frozen=True, slots=True)
class _Labels:
    """Which gas each arc may carry (``_Run._labels``): ``priced`` hub nodes have a long
    price that gas day; ``kept`` maps a store's gas-day node to whether its node has one;
    ``forced`` is the forced gas on each arc out of the source."""

    priced: frozenset[str] | set[str]
    kept: Mapping[str, bool]
    forced: Mapping[str, float]

    @staticmethod
    def pooled(node: str) -> bool:
        # The source, the sink and a limit's account are money, not gas at a place.
        return node in ("source", "sink") or node.startswith("account:")

    def arriving(self, kind: str, node: str) -> str | None:
        """What gas of ``kind`` is once it reaches ``node``."""

        if self.pooled(node):
            return None
        if node in self.kept:
            # Kept in a store: forced gas stays forced only where its node could not have
            # left it long that gas day; gas that could have been is now gas kept by choice.
            return _FORCED if kind == _FORCED and not self.kept[node] else _CHOSEN
        if node in self.priced and kind != _CHOSEN:
            return _CASHABLE
        return kind

    def columns(self, arc: Arc) -> list[tuple[str | None, str | None, float]]:
        """Per kind of gas the arc may carry: what it is where it leaves, where it arrives,
        and the most of it."""

        if self.pooled(arc.source):
            if self.pooled(arc.target):
                return [(None, None, arc.upper)]
            kinds = [(_CHOSEN, arc.upper)]
            forced = self.forced.get(arc.arc_id, 0.0) if arc.source == "source" else 0.0
            if forced > 0:
                kinds.append((_FORCED, forced))
            return [(None, self.arriving(kind, arc.target), most) for kind, most in kinds]
        if arc.arc_id.startswith("cashlong:"):
            leaving: tuple[str, ...] = (_CASHABLE,)
        elif arc.source in self.priced:
            leaving = (_CHOSEN, _CASHABLE)
        else:
            leaving = (_CHOSEN, _FORCED, _CASHABLE)
        return [(kind, self.arriving(kind, arc.target), arc.upper) for kind in leaving]


class _WarmLp:
    """Persistent HiGHS LP instance reusing simplex basis across bound/cost mutations."""

    __slots__ = (
        "model",
        "highspy",
        "owner",
        "all_cols",
        "together_arcs",
        "together_rows",
        "unplaced",
        "lossy",
        "lost_by_col",
        "unplaced_row",
        "rows",
        "last_row_dual",
    )

    def __init__(
        self,
        arcs: list[Arc],
        lost: Mapping[str, float],
        labels: _Labels | None,
        highspy: Any,
        *,
        ratchets: Sequence[tuple[str, str, date, float, float, float]] = (),
    ) -> None:
        model, owner, rows, together_pairs = _build_model(arcs, lost, labels, highspy)
        self.model = model
        self.highspy = highspy
        self.owner = owner
        self.all_cols = list(range(len(owner)))
        self.together_arcs = [arc_pos for arc_pos, _row_idx in together_pairs]
        self.together_rows = [row_idx for _arc_pos, row_idx in together_pairs]
        self.unplaced = [
            col for col, pos in enumerate(owner) if arcs[pos].arc_id.startswith("unplaced:")
        ]
        self.lossy = [col for col, pos in enumerate(owner) if arcs[pos].arc_id in lost]
        self.lost_by_col = [lost[arcs[owner[col]].arc_id] for col in self.lossy]
        self.rows = rows
        self.last_row_dual: list[float] = []
        next_row = len(rows)
        if ratchets:
            cols_by_arc: dict[str, list[int]] = {}
            for col, pos in enumerate(owner):
                cols_by_arc.setdefault(arcs[pos].arc_id, []).append(col)
            for direction, store_id, day, slope, intercept, scale in ratchets:
                base_id = f"{direction}:{day}:{store_id}"
                move_cols = cols_by_arc.get(base_id, []) + cols_by_arc.get(base_id + _ABOVE, [])
                held_cols = cols_by_arc.get(f"held:{day}:{store_id}", [])
                if not move_cols or not held_cols:
                    continue
                r_cols = move_cols + held_cols
                r_vals = [scale] * len(move_cols) + [-slope] * len(held_cols)
                model.addRow(-highspy.kHighsInf, intercept, len(r_cols), r_cols, r_vals)
                next_row += 1
        self.unplaced_row: int | None = None
        if self.unplaced:
            self.unplaced_row = next_row
            model.addRow(
                -highspy.kHighsInf,
                highspy.kHighsInf,
                len(self.unplaced),
                self.unplaced,
                [1.0] * len(self.unplaced),
            )

    def solve(
        self,
        arcs: list[Arc],
        labels: _Labels | None,
        *,
        update_bounds: bool,
    ) -> dict[str, float]:
        model = self.model
        highspy = self.highspy
        if update_bounds:
            costs: list[float] = []
            lowers: list[float] = []
            uppers: list[float] = []
            for arc in arcs:
                if labels is None:
                    costs.append(arc.cost)
                    lowers.append(arc.lower)
                    uppers.append(arc.upper)
                else:
                    cols = [
                        most
                        for _leaving, _arriving, most in labels.columns(arc)
                        if most > 0 or arc.upper <= 0
                    ]
                    multi = len(cols) > 1
                    for most in cols:
                        costs.append(arc.cost)
                        if not multi:
                            lowers.append(arc.lower)
                            uppers.append(arc.upper)
                        else:
                            lowers.append(0.0)
                            uppers.append(min(most, arc.upper))
            model.changeColsCost(len(self.all_cols), self.all_cols, costs)
            model.changeColsBounds(len(self.all_cols), self.all_cols, lowers, uppers)
            if self.together_rows:
                tog_lowers = [arcs[pos].lower for pos in self.together_arcs]
                tog_uppers = [arcs[pos].upper for pos in self.together_arcs]
                model.changeRowsBounds(
                    len(self.together_rows), self.together_rows, tog_lowers, tog_uppers
                )
            if self.unplaced_row is not None:
                model.changeRowBounds(self.unplaced_row, -highspy.kHighsInf, highspy.kHighsInf)

        if self.unplaced and self.lossy:
            weight = max(arcs[self.owner[col]].cost for col in self.unplaced)
            model.changeColsCost(
                len(self.lossy),
                self.lossy,
                [
                    arcs[self.owner[col]].cost + _LOST * weight * share
                    for col, share in zip(self.lossy, self.lost_by_col, strict=True)
                ],
            )
        try:
            _run_model(model, highspy)
            if self.unplaced and self.unplaced_row is not None:
                # Placing gas comes first: the least this level must leave unplaced is found with
                # unplaced gas weighed above any price, then the plan is solved again for its value
                # with no more left unplaced than that, each MWh of it weighed as a new commitment.
                solution = model.getSolution().col_value
                least = sum(solution[col] for col in self.unplaced)
                if self.lossy:
                    model.changeColsCost(
                        len(self.lossy),
                        self.lossy,
                        [arcs[self.owner[col]].cost for col in self.lossy],
                    )
                model.changeColsCost(
                    len(self.unplaced),
                    self.unplaced,
                    [_COMMITMENT_BIAS] * len(self.unplaced),
                )
                model.changeRowBounds(
                    self.unplaced_row,
                    -highspy.kHighsInf,
                    least + 1e-7 + 1e-9 * least,
                )
                _run_model(model, highspy)
        except Exception:
            model.clearSolver()
            raise

        sol = model.getSolution()
        solution = sol.col_value
        self.last_row_dual = [float(v) for v in sol.row_dual]
        flows = {arc.arc_id: 0.0 for arc in arcs}
        for col, pos in enumerate(self.owner):
            flows[arcs[pos].arc_id] += float(solution[col])
        return flows


def _structure_key(
    arcs: list[Arc],
    lost: Mapping[str, float],
    labels: _Labels | None,
    ratchets: Sequence[tuple[str, str, date, float, float, float]] = (),
) -> tuple:
    """Canonical LP matrix topology key for safe basis reuse across bound/cost mutations."""

    if labels is None:
        arc_sig = tuple(
            (arc.arc_id, arc.source, arc.target, lost.get(arc.arc_id, 0.0)) for arc in arcs
        )
    else:
        arc_sig = tuple(
            (
                arc.arc_id,
                arc.source,
                arc.target,
                lost.get(arc.arc_id, 0.0),
                tuple(
                    (leaving, arriving)
                    for leaving, arriving, most in labels.columns(arc)
                    if most > 0 or arc.upper <= 0
                ),
            )
            for arc in arcs
        )
    return (arc_sig, tuple(ratchets)) if ratchets else arc_sig


def _solve(
    arcs: list[Arc],
    losses: Mapping[str, float] | None = None,
    labels: _Labels | None = None,
    *,
    ratchets: Sequence[tuple[str, str, date, float, float, float]] = (),
    warm_cache: dict[tuple[int, tuple], _WarmLp] | None = None,
    warm_group: int = 0,
) -> tuple[dict[str, float], str]:
    """The cheapest flow over ``arcs`` that keeps every node in balance, and the solver.

    ``losses`` names, per arc id, the share of its flow that does not reach the arc's target
    (a store's injection or withdrawal loss): that share leaves the network. ``labels``
    splits each arc's flow by the kind of gas it carries, each kind in balance at every
    node, the kinds together inside the arc's bounds.
    """

    arcs = sorted(arcs, key=lambda arc: arc.arc_id)
    if not arcs:
        return {}, LP_SOLVER
    lost = {arc.arc_id: losses[arc.arc_id] for arc in arcs if losses and arc.arc_id in losses}
    highspy = _highs()
    if highspy is None:
        if lost:
            raise ValueError("a store that loses gas on the way needs the HiGHS solver")
        if labels is not None:
            raise ValueError("gas left long at cash-out needs the HiGHS solver")
        if ratchets:
            raise ValueError("a store with ratchet curves needs the HiGHS solver")
        nodes = {node for arc in arcs for node in (arc.source, arc.target)}
        if len(arcs) > MAX_ARCS or len(nodes) > MAX_NODES:
            raise ValueError(
                f"whole-book network has {len(arcs)} arcs and {len(nodes)} nodes; without "
                f"HiGHS the solver takes at most {MAX_ARCS} arcs and {MAX_NODES} nodes"
            )
        solved = solve_circulation(arcs)
        if solved["status"] != "optimal":
            raise ValueError(_STORE_BOUNDS)
        return solved["flows"], _KERNEL
    if len(arcs) > MAX_LP_ARCS:
        raise ValueError(
            f"whole-book network has {len(arcs)} arcs; the solver takes at most {MAX_LP_ARCS}"
        )

    if warm_cache is not None:
        cache_key = (warm_group, _structure_key(arcs, lost, labels, ratchets))
        warm = warm_cache.get(cache_key)
        if warm is None:
            warm = _WarmLp(arcs, lost, labels, highspy, ratchets=ratchets)
            warm_cache[cache_key] = warm
            return warm.solve(arcs, labels, update_bounds=False), LP_SOLVER
        return warm.solve(arcs, labels, update_bounds=True), LP_SOLVER

    warm = _WarmLp(arcs, lost, labels, highspy, ratchets=ratchets)
    return warm.solve(arcs, labels, update_bounds=False), LP_SOLVER


def _build_model(
    arcs: list[Arc], lost: Mapping[str, float], labels: _Labels | None, highspy: Any
) -> tuple[Any, list[int], dict[tuple[str, str | None], int], list[tuple[int, int]]]:
    """``arcs`` as a HiGHS linear programme, with column owners, row map and together rows."""

    rows: dict[tuple[str, str | None], int] = {}
    row_lower: list[float] = []
    row_upper: list[float] = []

    def row(key: tuple[str, str | None], low: float = 0.0, high: float = 0.0) -> int:
        if key not in rows:
            rows[key] = len(rows)
            row_lower.append(low)
            row_upper.append(high)
        return rows[key]

    starts, indices, values = [], [], []
    costs, lowers, uppers = [], [], []
    owner: list[int] = []
    together_pairs: list[tuple[int, int]] = []
    for position, arc in enumerate(arcs):
        columns = (
            [(None, None, arc.upper)]
            if labels is None
            else [
                (leaving, arriving, most)
                for leaving, arriving, most in labels.columns(arc)
                if most > 0 or arc.upper <= 0
            ]
        )
        together = row(("\0arc", arc.arc_id), arc.lower, arc.upper) if len(columns) > 1 else None
        if together is not None:
            together_pairs.append((position, together))
        share = lost.get(arc.arc_id, 0.0)
        for leaving, arriving, most in columns:
            starts.append(len(indices))
            owner.append(position)
            costs.append(arc.cost)
            if together is None:
                lowers.append(arc.lower)
                uppers.append(arc.upper)
            else:
                lowers.append(0.0)
                uppers.append(min(most, arc.upper))
            indices.extend((row((arc.source, leaving)), row((arc.target, arriving))))
            values.extend((-1.0, 1.0 - share))
            if share:
                # What is lost leaves the network, so the whole stays in balance.
                indices.append(row(("sink", None)))
                values.append(share)
            if together is not None:
                indices.append(together)
                values.append(1.0)
    from eurogas_quant.core.numeric_threads import new_highs

    model = new_highs(highspy)
    model.setOptionValue("time_limit", _time_limit())
    # The biases that order plans of the same value are far below a price step; the
    # solver's own tolerance has to be below them for the order to hold gas day by gas day.
    model.setOptionValue("dual_feasibility_tolerance", 1e-9)
    model.addRows(len(rows), row_lower, row_upper, 0, [], [], [])
    model.addCols(len(costs), costs, lowers, uppers, len(indices), starts, indices, values)
    return model, owner, rows, together_pairs


def _model(
    arcs: list[Arc], lost: Mapping[str, float], labels: _Labels | None, highspy: Any
) -> tuple[Any, list[int]]:
    """``arcs`` as a HiGHS linear programme, and per column the arc it belongs to."""

    model, owner, _rows, _together = _build_model(arcs, lost, labels, highspy)
    return model, owner


def _run_model(model: Any, highspy: Any) -> None:
    model.setOptionValue("time_limit", _time_limit())
    model.run()
    status = model.getModelStatus()
    if status in (
        highspy.HighsModelStatus.kInfeasible,
        highspy.HighsModelStatus.kUnboundedOrInfeasible,
    ):
        raise ValueError(_STORE_BOUNDS)
    if status != highspy.HighsModelStatus.kOptimal:
        left = time_left()
        if left is not None and left <= 0:
            raise BudgetSpent(
                f"the time budget ran out in a solve ({status.name.removeprefix('k')})"
            )
        raise NotSolved(f"whole-book run not solved: {status.name.removeprefix('k')}")
