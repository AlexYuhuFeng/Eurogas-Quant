"""LNG quality (Wobbe Index spec compliance) and NOR/Laycan demurrage & despatch clock.

Pure domain module (zero DB/HTTP dependencies):
- Evaluates LNG cargo Wobbe Index against regasification terminal entry specs,
  flagging ``IN_SPEC``, ``RICH_NEEDS_BALLASTING``, or ``LEAN_NEEDS_ENRICHMENT``
  with exact ballasting/blending remediation cost in EUR.
- Computes NOR / Laycan arrival status (``EARLY``, ``IN_LAYCAN``, ``LATE``),
  billable laytime hours, and demurrage / despatch settlement in EUR.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any


def _require_finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return num


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


@dataclass(frozen=True)
class LngQualityAssessment:
    """Wobbe Index specification check and remediation fee breakdown for an LNG cargo."""

    status: str
    in_spec: bool
    cargo_wobbe_mj_m3: float
    terminal_min_wobbe: float
    terminal_max_wobbe: float
    deviation_mj_m3: float
    delivered_mwh: float
    remediation_action: str
    applicable_fee_eur_mwh: float
    total_adjustment_cost_eur: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "in_spec": self.in_spec,
            "cargo_wobbe_mj_m3": self.cargo_wobbe_mj_m3,
            "terminal_min_wobbe": self.terminal_min_wobbe,
            "terminal_max_wobbe": self.terminal_max_wobbe,
            "deviation_mj_m3": self.deviation_mj_m3,
            "delivered_mwh": self.delivered_mwh,
            "remediation_action": self.remediation_action,
            "applicable_fee_eur_mwh": self.applicable_fee_eur_mwh,
            "total_adjustment_cost_eur": self.total_adjustment_cost_eur,
        }


def evaluate_lng_quality_adjustment(
    cargo_wobbe_mj_m3: float,
    terminal_min_wobbe: float,
    terminal_max_wobbe: float,
    delivered_mwh: float,
    *,
    ballasting_fee_eur_mwh: float = 0.0,
    blending_fee_eur_mwh: float = 0.0,
) -> LngQualityAssessment:
    """Evaluate LNG cargo Wobbe Index compliance against terminal send-out limits.

    Returns ``IN_SPEC``, ``RICH_NEEDS_BALLASTING`` (cargo Wobbe > terminal max,
    charged ``ballasting_fee_eur_mwh``), or ``LEAN_NEEDS_ENRICHMENT`` (cargo
    Wobbe < terminal min, charged ``blending_fee_eur_mwh``).
    """

    wobbe = _require_finite("cargo_wobbe_mj_m3", cargo_wobbe_mj_m3)
    w_min = _require_finite("terminal_min_wobbe", terminal_min_wobbe)
    w_max = _require_finite("terminal_max_wobbe", terminal_max_wobbe)
    volume = _require_finite("delivered_mwh", delivered_mwh)
    ballast_fee = _require_finite("ballasting_fee_eur_mwh", ballasting_fee_eur_mwh)
    blend_fee = _require_finite("blending_fee_eur_mwh", blending_fee_eur_mwh)

    if wobbe <= 0.0 or w_min <= 0.0 or w_max <= 0.0:
        raise ValueError("Wobbe Index values must be strictly positive (MJ/m3)")
    if w_max < w_min:
        raise ValueError(f"terminal_max_wobbe ({w_max}) must be >= terminal_min_wobbe ({w_min})")
    if volume < 0.0:
        raise ValueError(f"delivered_mwh must be non-negative, got {volume}")
    if ballast_fee < 0.0 or blend_fee < 0.0:
        raise ValueError("ballasting_fee_eur_mwh and blending_fee_eur_mwh must be non-negative")

    if wobbe > w_max:
        status = "RICH_NEEDS_BALLASTING"
        in_spec = False
        deviation = wobbe - w_max
        action = "nitrogen_ballasting"
        fee = ballast_fee
    elif wobbe < w_min:
        status = "LEAN_NEEDS_ENRICHMENT"
        in_spec = False
        deviation = w_min - wobbe
        action = "enrichment_blending"
        fee = blend_fee
    else:
        status = "IN_SPEC"
        in_spec = True
        deviation = 0.0
        action = "none"
        fee = 0.0

    return LngQualityAssessment(
        status=status,
        in_spec=in_spec,
        cargo_wobbe_mj_m3=wobbe,
        terminal_min_wobbe=w_min,
        terminal_max_wobbe=w_max,
        deviation_mj_m3=deviation,
        delivered_mwh=volume,
        remediation_action=action,
        applicable_fee_eur_mwh=fee,
        total_adjustment_cost_eur=volume * fee,
    )


@dataclass(frozen=True)
class LaytimeDemurrageResult:
    """NOR / Laycan arrival status, billable laytime hours, and demurrage/despatch EUR."""

    arrival_status: str
    laycan_start_utc: datetime
    laycan_end_utc: datetime
    nor_tendered_utc: datetime
    laytime_commenced_utc: datetime
    discharge_completed_utc: datetime
    waiting_before_laycan_hours: float
    allowed_laytime_hours: float
    billable_laytime_hours: float
    demurrage_hours: float
    despatch_hours: float
    demurrage_eur: float
    despatch_eur: float
    net_cost_eur: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "arrival_status": self.arrival_status,
            "laycan_start_utc": self.laycan_start_utc.isoformat(),
            "laycan_end_utc": self.laycan_end_utc.isoformat(),
            "nor_tendered_utc": self.nor_tendered_utc.isoformat(),
            "laytime_commenced_utc": self.laytime_commenced_utc.isoformat(),
            "discharge_completed_utc": self.discharge_completed_utc.isoformat(),
            "waiting_before_laycan_hours": self.waiting_before_laycan_hours,
            "allowed_laytime_hours": self.allowed_laytime_hours,
            "billable_laytime_hours": self.billable_laytime_hours,
            "demurrage_hours": self.demurrage_hours,
            "despatch_hours": self.despatch_hours,
            "demurrage_eur": self.demurrage_eur,
            "despatch_eur": self.despatch_eur,
            "net_cost_eur": self.net_cost_eur,
        }


def compute_laytime_demurrage(
    *,
    laycan_start_utc: datetime,
    laycan_end_utc: datetime,
    nor_tendered_utc: datetime,
    discharge_completed_utc: datetime,
    allowed_laytime_hours: float,
    demurrage_rate_eur_per_day: float,
    despatch_rate_eur_per_day: float = 0.0,
    early_arrival_counts_from_laycan: bool = True,
) -> LaytimeDemurrageResult:
    """Compute exact billable laytime, demurrage/despatch EUR, and arrival status.

    Arrival classification:
    - ``EARLY``: ``nor_tendered_utc < laycan_start_utc``
    - ``IN_LAYCAN``: ``laycan_start_utc <= nor_tendered_utc <= laycan_end_utc``
    - ``LATE``: ``nor_tendered_utc > laycan_end_utc``

    When ``early_arrival_counts_from_laycan=True`` and the vessel tenders NOR
    early, billable laytime starts at ``laycan_start_utc`` (clamped at zero if
    discharge finishes before laycan opens).
    """

    laycan_start = _as_utc(laycan_start_utc)
    laycan_end = _as_utc(laycan_end_utc)
    nor = _as_utc(nor_tendered_utc)
    completed = _as_utc(discharge_completed_utc)

    if laycan_end < laycan_start:
        raise ValueError("laycan_end_utc must be >= laycan_start_utc")
    if completed < nor:
        raise ValueError("discharge_completed_utc must be >= nor_tendered_utc")

    allowed = _require_finite("allowed_laytime_hours", allowed_laytime_hours)
    demurrage_rate = _require_finite("demurrage_rate_eur_per_day", demurrage_rate_eur_per_day)
    despatch_rate = _require_finite("despatch_rate_eur_per_day", despatch_rate_eur_per_day)
    if allowed < 0.0 or demurrage_rate < 0.0 or despatch_rate < 0.0:
        raise ValueError("allowed_laytime_hours and daily rates must be non-negative")

    if nor < laycan_start:
        arrival_status = "EARLY"
    elif nor <= laycan_end:
        arrival_status = "IN_LAYCAN"
    else:
        arrival_status = "LATE"

    waiting_before_laycan = max(0.0, (laycan_start - nor).total_seconds() / 3600.0)
    if arrival_status == "EARLY" and early_arrival_counts_from_laycan:
        commenced = laycan_start
    else:
        commenced = nor

    billable_hours = max(0.0, (completed - commenced).total_seconds() / 3600.0)
    delta_hours = billable_hours - allowed

    if delta_hours > 0.0:
        demurrage_hours = delta_hours
        despatch_hours = 0.0
    else:
        demurrage_hours = 0.0
        despatch_hours = -delta_hours

    demurrage_eur = (demurrage_hours / 24.0) * demurrage_rate
    despatch_eur = (despatch_hours / 24.0) * despatch_rate
    net_cost_eur = demurrage_eur - despatch_eur

    return LaytimeDemurrageResult(
        arrival_status=arrival_status,
        laycan_start_utc=laycan_start,
        laycan_end_utc=laycan_end,
        nor_tendered_utc=nor,
        laytime_commenced_utc=commenced,
        discharge_completed_utc=completed,
        waiting_before_laycan_hours=waiting_before_laycan,
        allowed_laytime_hours=allowed,
        billable_laytime_hours=billable_hours,
        demurrage_hours=demurrage_hours,
        despatch_hours=despatch_hours,
        demurrage_eur=demurrage_eur,
        despatch_eur=despatch_eur,
        net_cost_eur=net_cost_eur,
    )


__all__ = [
    "LaytimeDemurrageResult",
    "LngQualityAssessment",
    "compute_laytime_demurrage",
    "evaluate_lng_quality_adjustment",
]
