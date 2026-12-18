"""The storage-extrinsic request, shared by the live route and the background run.

Why this module exists
----------------------
``POST /api/optimization/storage-extrinsic`` values a storage contract in the request thread,
so its rolling-intrinsic work is bounded to :data:`MAX_ROLLING_INTRINSIC_SOLVES` (a few
seconds, PR #92). A larger valuation runs as a functional run of kind ``STORAGE_EXTRINSIC``
(``application/functional_runs.py``), queued and executed by the existing run system, with a
larger budget, :data:`MAX_BACKGROUND_ROLLING_INTRINSIC_SOLVES`.

Both take the same request and call the engine through :func:`value_storage_extrinsic_request`,
so the same input gives the same numbers in either place. The models live here rather than in
the route module because the run system (``application``) may not import the API layer
(``tests/contract/test_architecture_v2_fitness.py``, FF7); the route module re-exports them
under their old names. Advisory valuation only: nothing here books, hedges or nominates.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from eurogas_quant.optimization.run_currency import RunCurrency, label_run_currency
from eurogas_quant.optimization.storage_extrinsic import (
    MAX_BACKGROUND_ROLLING_INTRINSIC_SOLVES,
    MAX_ROLLING_INTRINSIC_SOLVES,
    StorageExtrinsicResult,
    rolling_intrinsic_solves,
)

DecisionContext = Literal["SANDBOX_SCENARIO", "RUNTIME_DECISION"]

#: Where a request too large for the live route is sent (named in the live route's 422).
BACKGROUND_RUN_PATH = "/api/optimization/storage-extrinsic/runs"


class StoragePeriodRequest(BaseModel):
    """One storage dispatch period with a market price.

    Attributes:
        period_id: Stable period id.
        market_price_gbp_mwh: Market price for the period per MWh, in the request's
            ``currency`` (the ``_gbp`` suffix is historical; ``optimization/run_currency.py``).
    """

    period_id: str = Field(min_length=1, max_length=128)
    market_price_gbp_mwh: float


class StorageRatchetSegmentRequest(BaseModel):
    """One breakpoint on an inventory-dependent injection/withdrawal ratchet curve."""

    inventory_mwh: float = Field(ge=0)
    max_injection_mwh: float = Field(ge=0)
    max_withdrawal_mwh: float = Field(ge=0)


class StorageFacilityRequest(BaseModel):
    """Storage facility parameters for multi-period dispatch assessment."""

    initial_inventory_mwh: float = Field(ge=0)
    minimum_inventory_mwh: float = Field(ge=0)
    maximum_inventory_mwh: float = Field(ge=0)
    maximum_injection_mwh: float = Field(ge=0)
    maximum_withdrawal_mwh: float = Field(ge=0)
    injection_efficiency: float = Field(default=1.0, gt=0, le=1)
    withdrawal_efficiency: float = Field(default=1.0, gt=0, le=1)
    injection_cost_gbp_mwh: float = Field(default=0, ge=0)
    withdrawal_cost_gbp_mwh: float = Field(default=0, ge=0)
    terminal_inventory_mwh: float | None = Field(default=None, ge=0)
    ratchet_segments: list[StorageRatchetSegmentRequest] = Field(default_factory=list)


class TwoFactorCurveParamsRequest(BaseModel):
    """Two-factor seasonal forward curve volatility parameters."""

    model_config = ConfigDict(extra="forbid")

    short_vol: float = Field(default=0.55, ge=0.0, le=3.0)
    long_vol: float = Field(default=0.22, ge=0.0, le=2.0)
    mean_reversion: float = Field(default=3.5, ge=0.0, le=50.0)
    correlation: float = Field(default=0.45, ge=-1.0, le=1.0)
    dt_years: float = Field(default=1.0 / 12.0, gt=0.0, le=1.0)
    discount_rate: float = Field(default=0.0, ge=-0.1, le=0.5)


class StorageExtrinsicRequest(BaseModel):
    """Advisory storage extrinsic valuation request (Rolling Intrinsic + LSMC).

    ``ROLLING_INTRINSIC_BUDGET`` is the most rolling-intrinsic dispatch solves one valuation of
    this model may make: the live route's :data:`MAX_ROLLING_INTRINSIC_SOLVES` here, the
    background run's larger budget in :class:`StorageExtrinsicRunInputs`.

    ``currency`` is the ISO 4217 currency of the period prices and facility costs, and so of
    every ``*_gbp`` figure of the result; ``None`` when not stated (the result then says
    ``currency: null`` with a note, as the request names no hub). A label: it never reaches
    the engine.
    """

    model_config = ConfigDict(extra="forbid")

    ROLLING_INTRINSIC_BUDGET: ClassVar[int] = MAX_ROLLING_INTRINSIC_SOLVES

    facility: StorageFacilityRequest
    periods: list[StoragePeriodRequest] = Field(min_length=2, max_length=60)
    curve_params: TwoFactorCurveParamsRequest = Field(default_factory=TwoFactorCurveParamsRequest)
    lsmc_paths: int = Field(default=512, ge=16, le=4096)
    rolling_intrinsic_paths: int = Field(default=64, ge=2, le=256)
    inventory_grid_points: int = Field(default=15, ge=5, le=51)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    decision_context: DecisionContext = "SANDBOX_SCENARIO"
    currency: RunCurrency | None = None

    @model_validator(mode="after")
    def _bound_rolling_intrinsic_work(self) -> StorageExtrinsicRequest:
        solves = rolling_intrinsic_solves(len(self.periods), self.rolling_intrinsic_paths)
        if solves > self.ROLLING_INTRINSIC_BUDGET:
            raise ValueError(self._over_budget_message(solves))
        return self

    @classmethod
    def _over_budget_message(cls, solves: int) -> str:
        return (
            f"rolling_intrinsic_paths x (periods - 1) is {solves} dispatch solves; at most "
            f"{cls.ROLLING_INTRINSIC_BUDGET} are run in one request. Use fewer paths or "
            "fewer periods, or submit it as a background run "
            f"(POST {BACKGROUND_RUN_PATH}, at most {MAX_BACKGROUND_ROLLING_INTRINSIC_SOLVES} "
            "solves)"
        )


class StorageExtrinsicRunInputs(StorageExtrinsicRequest):
    """The inputs of a ``STORAGE_EXTRINSIC`` functional run: the live request, larger budget.

    Same fields, names and limits as :class:`StorageExtrinsicRequest`; only the work budget
    differs (:data:`MAX_BACKGROUND_ROLLING_INTRINSIC_SOLVES`), and only sandbox inputs are
    taken, as on the live route (no RUNTIME_DECISION implementation exists).
    """

    ROLLING_INTRINSIC_BUDGET: ClassVar[int] = MAX_BACKGROUND_ROLLING_INTRINSIC_SOLVES

    @model_validator(mode="after")
    def _sandbox_only(self) -> StorageExtrinsicRunInputs:
        if self.decision_context != "SANDBOX_SCENARIO":
            raise ValueError(
                "a storage-extrinsic run does not implement RUNTIME_DECISION yet; "
                "use SANDBOX_SCENARIO"
            )
        return self

    @classmethod
    def _over_budget_message(cls, solves: int) -> str:
        return (
            f"rolling_intrinsic_paths x (periods - 1) is {solves} dispatch solves; at most "
            f"{cls.ROLLING_INTRINSIC_BUDGET} are run in one background run. Use fewer paths "
            "or fewer periods"
        )


def value_storage_extrinsic_request(
    body: StorageExtrinsicRequest, checkpoint: Callable[[], None] | None = None
) -> StorageExtrinsicResult:
    """Run the engine on a validated request (the live route and the background run alike).

    ``checkpoint`` is called between units of work (see
    :func:`~eurogas_nexus.optimization.storage_extrinsic.value_storage_extrinsic`); the run
    system uses it to stop a run at its deadline or when it is cancelled.
    """

    from eurogas_quant.optimization.storage import (
        StorageFacility,
        StoragePeriod,
        StorageRatchetSegment,
    )
    from eurogas_quant.optimization.storage_extrinsic import (
        TwoFactorCurveParams,
        value_storage_extrinsic,
    )

    facility_payload: dict[str, Any] = body.facility.model_dump()
    facility_payload["ratchet_segments"] = tuple(
        StorageRatchetSegment(**seg) for seg in facility_payload.get("ratchet_segments") or ()
    )
    return value_storage_extrinsic(
        StorageFacility(**facility_payload),
        [StoragePeriod(**period.model_dump()) for period in body.periods],
        curve_params=TwoFactorCurveParams(**body.curve_params.model_dump()),
        lsmc_paths=body.lsmc_paths,
        rolling_intrinsic_paths=body.rolling_intrinsic_paths,
        inventory_grid_points=body.inventory_grid_points,
        seed=body.seed,
        checkpoint=checkpoint,
    )


def storage_extrinsic_result_dict(
    body: StorageExtrinsicRequest, result: StorageExtrinsicResult
) -> dict[str, Any]:
    """The result as the live route and the background run return it: the engine's
    ``as_dict()`` plus ``currency`` and ``currency_note`` (``optimization/run_currency.py``).

    One function for both, so the same input gives the same label in either place and on
    replay. The request names no hub, so an unstated currency is ``None`` with the note.
    """

    return {**result.as_dict(), **label_run_currency(body.currency).as_dict()}


def run_storage_extrinsic_request(
    body: StorageExtrinsicRequest, checkpoint: Callable[[], None] | None = None
) -> dict[str, Any]:
    """Value the request and return :func:`storage_extrinsic_result_dict` (live and run)."""

    return storage_extrinsic_result_dict(body, value_storage_extrinsic_request(body, checkpoint))


def storage_extrinsic_warnings(result: dict[str, Any] | None) -> tuple[str, ...]:
    """The envelope warnings of a valuation result (``as_dict()``), live or from a run.

    ``LSMC_NOT_CONVERGED``: the LSMC cross-check did not settle within its tolerance, so its leg
    is not a value to read (the headline is rolling intrinsic either way).
    """

    if result is None or result.get("lsmc_converged", True):
        return ()
    return ("LSMC_NOT_CONVERGED",)
