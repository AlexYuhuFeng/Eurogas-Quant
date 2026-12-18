"""Bilateral cross-border ITP flow reconciliation, H/L-gas corridors, and MAD telemetry checks.

Pure-domain physical gas flow data engineering addressing four European ENTSOG TP realities:

1. **Bilateral Cross-Border TSO Reconciliation**: every cross-border interconnection point
   (ITP) is reported by both the upstream exit TSO and downstream entry TSO. Summing both
   sides double-counts border flows; taking one arbitrarily hides reporting discrepancies.
   Each corridor edge declares an explicit :class:`ReconciliationStrategy`
   (``take_primary``, ``mean``, ``min``, ``max``, ``sum``) and computes the bilateral
   discrepancy percentage, failing closed on unclassified raw points when ``strict=True``.
2. **H-Gas vs L-Gas Network Partitioning & Supply Origin Corridors**: separates high-calorific
   (``H_GAS``) and low-calorific (``L_GAS``) networks (which cannot physically mix without
   conversion) and rolls up EU border inflows by supply origin corridor (Norway, UK
   interconnectors, North Africa, Azerbaijan/TAP, TurkStream/East, LNG send-out).
3. **Point-in-Time Step-Function Periodization**: converts variable-duration ENTSOG intervals
   (multi-day capacity blocks, DST 23h/25h gas days, late TSO revisions) into uniform gas-day
   series honoring an explicit ``as_of_utc`` cutoff so future revisions never leak.
4. **Non-Destructive Rolling MAD Anomaly Flagging**: detects TSO telemetry glitches (such as
   1000x kWh-vs-MWh unit slips) via rolling Median Absolute Deviation (modified Z-score) and
   emits diagnostic flags rather than silently deleting genuine winter demand spikes or
   coercing missing values to zero.

Pure domain module: no database, no HTTP, no clock. Advisory analytics only.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from enum import StrEnum
from typing import Any

import numpy as np

from eurogas_quant.market.gas_day import gas_day_start_for_date

#: Winter gas-day start hour in UTC (06:00 CET). Kept for callers that pass a fixed hour on
#: purpose; it is no longer the default, because a fixed hour is wrong during summer time
#: (06:00 CEST is 04:00 UTC). With no hour given, :func:`periodize_intervals` takes each gas
#: day's boundaries from :mod:`eurogas_nexus.domain.market.gas_day` (``EU-CAM-UTC-2025``).
DEFAULT_GAS_DAY_START_HOUR_UTC = 5
#: Consistency constant for normal-distribution MAD scaling: 1 / Phi^-1(0.75) ~= 1.4826,
#: inverse 0.67448975.
_MAD_NORMAL_FACTOR = 0.6744897501960817


class GasQualityClass(StrEnum):
    """Physical calorific network partition (H-gas and L-gas cannot mix without conversion)."""

    H_GAS = "H_GAS"
    L_GAS = "L_GAS"


class SupplyOriginCorridor(StrEnum):
    """Macro European supply origin corridor for balance-sheet inflow aggregation."""

    NORWAY = "NORWAY"
    UK_INTERCONNECTORS = "UK_INTERCONNECTORS"
    NORTH_AFRICA = "NORTH_AFRICA"
    AZERBAIJAN_TAP = "AZERBAIJAN_TAP"
    TURKSTREAM_EAST = "TURKSTREAM_EAST"
    LNG_SENDOUT = "LNG_SENDOUT"
    INTRA_EU = "INTRA_EU"


class ReconciliationStrategy(StrEnum):
    """Explicit bilateral reconciliation rule for one border/corridor edge."""

    TAKE_PRIMARY = "take_primary"
    MEAN = "mean"
    MIN = "min"
    MAX = "max"
    SUM = "sum"


class UnclassifiedPointError(ValueError):
    """Raised when strict reconciliation encounters a raw TSO point not mapped to any edge."""


@dataclass(frozen=True)
class PointOperatorKey:
    """Unique ENTSOG physical telemetry channel: (point_key, operator_key, direction_key)."""

    point_key: str
    operator_key: str
    direction_key: str  # "entry" or "exit"

    def normalized(self) -> PointOperatorKey:
        return PointOperatorKey(
            point_key=self.point_key.strip().upper(),
            operator_key=self.operator_key.strip().upper(),
            direction_key=self.direction_key.strip().lower(),
        )


@dataclass(frozen=True)
class EdgeSpec:
    """Topology and reconciliation rule for one cross-border or landing edge."""

    edge_id: str
    display_name: str
    from_zone: str
    to_zone: str
    gas_quality: GasQualityClass
    corridor: SupplyOriginCorridor
    strategy: ReconciliationStrategy
    channels: tuple[PointOperatorKey, ...]
    primary_channel: PointOperatorKey | None = None
    max_discrepancy_pct: float = 5.0

    def __post_init__(self) -> None:
        if not self.edge_id or not self.channels:
            raise ValueError("edge_id and channels must be non-empty")
        if self.strategy == ReconciliationStrategy.TAKE_PRIMARY and self.primary_channel is None:
            raise ValueError(f"edge {self.edge_id!r} with take_primary requires primary_channel")
        if self.max_discrepancy_pct < 0.0:
            raise ValueError("max_discrepancy_pct must be non-negative")


@dataclass(frozen=True)
class RawFlowInterval:
    """One raw ENTSOG-style step-function flow/capacity interval with revision timestamp."""

    channel: PointOperatorKey
    period_from_utc: datetime
    period_to_utc: datetime
    value_gwh_d: float | None  # None = missing/unavailable; never silently coerced to 0
    last_update_utc: datetime

    def __post_init__(self) -> None:
        if self.period_to_utc <= self.period_from_utc:
            raise ValueError("period_to_utc must be strictly after period_from_utc")
        if self.value_gwh_d is not None and not math.isfinite(self.value_gwh_d):
            raise ValueError("value_gwh_d must be finite or None")


@dataclass(frozen=True)
class ReconciledEdgeDay:
    """Reconciled gas-day physical flow on one border edge with bilateral discrepancy audit."""

    gas_day: date
    edge_id: str
    display_name: str
    gas_quality: GasQualityClass
    corridor: SupplyOriginCorridor
    strategy: ReconciliationStrategy
    reconciled_gwh_d: float | None
    reporting_channels: int
    expected_channels: int
    channel_values: tuple[tuple[str, float], ...]
    bilateral_discrepancy_pct: float | None
    discrepancy_alert: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "gas_day": self.gas_day.isoformat(),
            "edge_id": self.edge_id,
            "display_name": self.display_name,
            "gas_quality": self.gas_quality.value,
            "corridor": self.corridor.value,
            "strategy": self.strategy.value,
            "reconciled_gwh_d": (
                None if self.reconciled_gwh_d is None else round(self.reconciled_gwh_d, 3)
            ),
            "reporting_channels": self.reporting_channels,
            "expected_channels": self.expected_channels,
            "channel_values": {k: round(v, 3) for k, v in self.channel_values},
            "bilateral_discrepancy_pct": (
                None
                if self.bilateral_discrepancy_pct is None
                else round(self.bilateral_discrepancy_pct, 2)
            ),
            "discrepancy_alert": self.discrepancy_alert,
        }


@dataclass(frozen=True)
class FlowAnomalyFlag:
    """Non-destructive diagnostic flag for a suspect TSO telemetry glitch."""

    gas_day: date
    value_gwh_d: float
    rolling_median_gwh_d: float
    rolling_mad_gwh_d: float
    modified_z_score: float
    severity: str  # "warning" or "critical"
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "gas_day": self.gas_day.isoformat(),
            "value_gwh_d": round(self.value_gwh_d, 3),
            "rolling_median_gwh_d": round(self.rolling_median_gwh_d, 3),
            "rolling_mad_gwh_d": round(self.rolling_mad_gwh_d, 3),
            "modified_z_score": round(self.modified_z_score, 2),
            "severity": self.severity,
            "reason": self.reason,
        }


def periodize_intervals(
    intervals: Iterable[RawFlowInterval],
    *,
    start_day: date,
    end_day: date,
    as_of_utc: datetime | None = None,
    gas_day_start_hour_utc: int | None = None,
) -> dict[PointOperatorKey, dict[date, float]]:
    """Expand step-function ENTSOG intervals into point-in-time gas-day series.

    * Gas day ``D`` runs from 06:00 Central European local time on ``D`` to the same time on
      ``D + 1`` (05:00 UTC in winter, 04:00 UTC in summer; 23 or 25 hours on the change days),
      as :func:`eurogas_nexus.domain.market.gas_day.gas_day_start_for_date` defines it. A
      caller that passes ``gas_day_start_hour_utc`` gets a fixed 24-hour day starting at that
      UTC hour instead. Naive timestamps are read as UTC.

    * Honors ``as_of_utc`` strictly: revisions with ``last_update_utc > as_of_utc`` are ignored.
    * Missing observations (``value_gwh_d is None``) are omitted rather than coerced to zero.
    * The intervals are a step function of a GWh/d rate. At each instant of the gas day the
      latest revision covering it applies (latest ``last_update_utc``, then the later
      ``period_from_utc``), and the gas day's value is the time-weighted mean of that step
      function over the part of the day some interval covers. A revision that covers the
      whole day therefore replaces the day; one that covers part of it replaces that part.

      Before, the latest revision touching the day won the *whole* day however little of it
      it covered: a row stamped one hour off the gas-day boundary (05:00 UTC in summer) and
      revised later took over the next day from a single hour of overlap, and twelve hourly
      rates at 240 then twelve at 0 gave 240 instead of 120.
    """

    if end_day < start_day:
        raise ValueError("end_day must be >= start_day")

    # (channel, gas_day) -> (day start, day end, [(from, to, last_update, period_from, value)])
    pieces: dict[
        tuple[PointOperatorKey, date],
        tuple[datetime, datetime, list[tuple[datetime, datetime, datetime, datetime, float]]],
    ] = {}

    for iv in intervals:
        if iv.value_gwh_d is None:
            continue
        if as_of_utc is not None and iv.last_update_utc > as_of_utc:
            continue
        chan = iv.channel.normalized()
        tz = iv.period_from_utc.tzinfo
        # Enumerate gas days overlapped by [period_from_utc, period_to_utc).
        first_candidate = max(start_day, (iv.period_from_utc - timedelta(days=1)).date())
        last_candidate = min(end_day, iv.period_to_utc.date())
        day = first_candidate
        while day <= last_candidate:
            if gas_day_start_hour_utc is None:
                gd_start = gas_day_start_for_date(day)
                gd_end = gas_day_start_for_date(day + timedelta(days=1))
                if tz is None:
                    gd_start = gd_start.replace(tzinfo=None)
                    gd_end = gd_end.replace(tzinfo=None)
            else:
                gd_start = datetime.combine(day, time(gas_day_start_hour_utc, 0), tzinfo=tz)
                gd_end = gd_start + timedelta(days=1)
            # Interval overlaps this gas day if period_from < gd_end and period_to > gd_start.
            if iv.period_from_utc < gd_end and iv.period_to_utc > gd_start:
                entry = pieces.setdefault((chan, day), (gd_start, gd_end, []))
                entry[2].append(
                    (
                        max(iv.period_from_utc, gd_start),
                        min(iv.period_to_utc, gd_end),
                        iv.last_update_utc,
                        iv.period_from_utc,
                        float(iv.value_gwh_d),
                    )
                )
            day += timedelta(days=1)

    out: dict[PointOperatorKey, dict[date, float]] = defaultdict(dict)
    for (chan, day), (_start, _end, clipped) in sorted(pieces.items(), key=lambda x: x[0][1]):
        value = _time_weighted_latest(clipped)
        if value is not None:
            out[chan][day] = value
    return dict(out)


def _time_weighted_latest(
    clipped: list[tuple[datetime, datetime, datetime, datetime, float]],
) -> float | None:
    """Time-weighted mean of the latest-revision step function over the covered seconds."""

    bounds = sorted({point for piece in clipped for point in (piece[0], piece[1])})
    weighted = 0.0
    covered = 0.0
    for left, right in zip(bounds, bounds[1:], strict=False):
        live = [piece for piece in clipped if piece[0] <= left and piece[1] >= right]
        if not live:
            continue
        winner = max(live, key=lambda piece: (piece[2], piece[3]))
        seconds = (right - left).total_seconds()
        weighted += winner[4] * seconds
        covered += seconds
    return weighted / covered if covered > 0 else None


def reconcile_edge_flows(
    channel_series: Mapping[PointOperatorKey, Mapping[date, float]],
    edge_specs: Sequence[EdgeSpec],
    *,
    start_day: date,
    end_day: date,
    strict: bool = True,
) -> list[ReconciledEdgeDay]:
    """Reconcile bilateral TSO channel series onto corridor edges without double-counting."""

    if end_day < start_day:
        raise ValueError("end_day must be >= start_day")

    normalized_series: dict[PointOperatorKey, Mapping[date, float]] = {
        k.normalized(): v for k, v in channel_series.items()
    }
    known_channels: set[PointOperatorKey] = set()
    for spec in edge_specs:
        for ch in spec.channels:
            known_channels.add(ch.normalized())

    if strict:
        unclassified = sorted(
            f"{ch.point_key}/{ch.operator_key}/{ch.direction_key}"
            for ch in normalized_series
            if ch not in known_channels
        )
        if unclassified:
            raise UnclassifiedPointError(
                "Unclassified ENTSOG channels cannot be reconciled silently: "
                + ", ".join(unclassified[:10])
            )

    results: list[ReconciledEdgeDay] = []
    day = start_day
    while day <= end_day:
        for spec in edge_specs:
            observed: list[tuple[PointOperatorKey, float]] = []
            for ch in spec.channels:
                nch = ch.normalized()
                day_map = normalized_series.get(nch)
                if day_map is not None and day in day_map:
                    observed.append((nch, float(day_map[day])))

            if not observed:
                reconciled: float | None = None
                discrepancy: float | None = None
                alert = False
            else:
                vals = [v for _, v in observed]
                if spec.strategy == ReconciliationStrategy.TAKE_PRIMARY:
                    prim = spec.primary_channel.normalized() if spec.primary_channel else None
                    prim_val = next((v for ch, v in observed if ch == prim), None)
                    # Fallback to first reporting TSO if primary is delayed (flagged via count).
                    reconciled = prim_val if prim_val is not None else vals[0]
                elif spec.strategy == ReconciliationStrategy.MEAN:
                    reconciled = sum(vals) / len(vals)
                elif spec.strategy == ReconciliationStrategy.MIN:
                    reconciled = min(vals)
                elif spec.strategy == ReconciliationStrategy.MAX:
                    reconciled = max(vals)
                elif spec.strategy == ReconciliationStrategy.SUM:
                    reconciled = sum(vals)
                else:
                    raise ValueError(f"Unsupported strategy: {spec.strategy}")

                # Bilateral discrepancy is defined when >= 2 opposing/parallel TSOs report on a
                # non-SUM reconciliation edge.
                if len(vals) >= 2 and spec.strategy != ReconciliationStrategy.SUM:
                    denom = max(abs(max(vals)), abs(min(vals)), 1e-9)
                    discrepancy = 100.0 * (max(vals) - min(vals)) / denom
                    alert = discrepancy > spec.max_discrepancy_pct
                else:
                    discrepancy = 0.0 if len(vals) == 1 else None
                    alert = False

            results.append(
                ReconciledEdgeDay(
                    gas_day=day,
                    edge_id=spec.edge_id,
                    display_name=spec.display_name,
                    gas_quality=spec.gas_quality,
                    corridor=spec.corridor,
                    strategy=spec.strategy,
                    reconciled_gwh_d=reconciled,
                    reporting_channels=len(observed),
                    expected_channels=len(spec.channels),
                    channel_values=tuple(
                        (f"{ch.operator_key}:{ch.direction_key}", v) for ch, v in observed
                    ),
                    bilateral_discrepancy_pct=discrepancy,
                    discrepancy_alert=alert,
                )
            )
        day += timedelta(days=1)
    return results


def rollup_by_corridor(
    reconciled_rows: Iterable[ReconciledEdgeDay],
    *,
    gas_quality: GasQualityClass | None = None,
) -> dict[SupplyOriginCorridor, dict[date, float]]:
    """Aggregate reconciled daily border inflows by supply origin corridor (H/L optional)."""

    totals: dict[SupplyOriginCorridor, dict[date, float]] = defaultdict(lambda: defaultdict(float))
    for row in reconciled_rows:
        if row.reconciled_gwh_d is None:
            continue
        if gas_quality is not None and row.gas_quality != gas_quality:
            continue
        totals[row.corridor][row.gas_day] += row.reconciled_gwh_d
    return {corridor: dict(sorted(days.items())) for corridor, days in totals.items()}


def detect_flow_anomalies(
    daily_series: Mapping[date, float],
    *,
    window_days: int = 30,
    warning_z: float = 5.0,
    critical_z: float = 10.0,
) -> list[FlowAnomalyFlag]:
    """Flag suspect TSO telemetry glitches using rolling Modified Z-Score (MAD).

    Unlike naive full-sample Z-score deletion, rolling MAD:
    * Uses only trailing history (``[t - window_days, t - 1]``) so real-time checks have
      zero lookahead bias.
    * Is immune to extreme outliers inflating the denominator (breakpoint 50%).
    * Returns diagnostic flags without mutating or deleting underlying physical records.
    """

    if window_days < 7:
        raise ValueError("window_days must be at least 7")
    ordered = sorted(daily_series.items())
    if len(ordered) <= window_days:
        return []

    flags: list[FlowAnomalyFlag] = []
    values = np.asarray([v for _, v in ordered], dtype=np.float64)
    days = [d for d, _ in ordered]

    for idx in range(window_days, len(ordered)):
        hist = values[idx - window_days : idx]
        med = float(np.median(hist))
        mad = float(np.median(np.abs(hist - med)))
        val = float(values[idx])
        if mad <= 1e-9:
            # Flat baseline: flag only large relative jumps (>50% and >10 GWh/d).
            if abs(val - med) > max(10.0, abs(med) * 0.5):
                mod_z = critical_z + 1.0
            else:
                continue
        else:
            mod_z = _MAD_NORMAL_FACTOR * abs(val - med) / mad

        if mod_z >= warning_z:
            sev = "critical" if mod_z >= critical_z else "warning"
            ratio = val / med if abs(med) > 1e-6 else 0.0
            reason = (
                f"Suspect unit-scale telemetry spike ({ratio:.1f}x trailing median)"
                if ratio >= 50.0 or (0.0 < ratio <= 0.02)
                else f"Rolling MAD modified z-score {mod_z:.1f} exceeds {sev} threshold"
            )
            flags.append(
                FlowAnomalyFlag(
                    gas_day=days[idx],
                    value_gwh_d=val,
                    rolling_median_gwh_d=med,
                    rolling_mad_gwh_d=mad,
                    modified_z_score=mod_z,
                    severity=sev,
                    reason=reason,
                )
            )
    return flags
