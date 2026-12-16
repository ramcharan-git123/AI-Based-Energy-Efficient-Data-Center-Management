"""FastAPI Router for Phase 2 Calibrated Forecasting and Anomaly Detection APIs."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse

from backend.app.core.exceptions import (
    CapacityExceededError,
    ConfigurationError,
    DatasetCorruptionError,
    DatasetNotFoundError,
    HostStateTransitionError,
    InvariantViolationError,
)
from backend.app.schemas.phase2 import (
    Phase2AnomalyRequest,
    Phase2AnomalyResponse,
    Phase2ForecastRequest,
    Phase2ForecastResponse,
    Phase2MigrateRequest,
    Phase2MigrateResponse,
    Phase2OptimizeRequest,
    Phase2OptimizeResponse,
    Phase2SLARequest,
    Phase2SLAResponse,
    Phase2StatusResponse,
)
from backend.app.services.phase2_service import (
    Phase2Service,
    get_phase2_service,
    get_phase2_status_service,
)

router = APIRouter(prefix="/phase2", tags=["Phase 2 Research"])


def _resolve_status_service(request: Request) -> Phase2Service:
    """Resolve Phase2Service for /status, honoring test overrides on either getter."""
    status_override = request.app.dependency_overrides.get(get_phase2_status_service)
    if status_override is not None:
        return status_override()
    svc_override = request.app.dependency_overrides.get(get_phase2_service)
    if svc_override is not None:
        return svc_override()
    return get_phase2_status_service()


Phase2ServiceDep = Annotated[Phase2Service, Depends(get_phase2_service)]
Phase2StatusServiceDep = Annotated[Phase2Service, Depends(_resolve_status_service)]


@router.get(
    "/status",
    response_model=Phase2StatusResponse,
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": Phase2StatusResponse,
            "description": "One or more required Phase 2 forecasting bundles or reference datasets are missing or invalid.",
        }
    },
)
async def get_phase2_status(
    service: Phase2StatusServiceDep,
) -> Phase2StatusResponse | JSONResponse:
    """Report real Phase 2 artifact availability, horizons, and detector readiness."""
    payload = Phase2StatusResponse(**service.get_api_status())
    if not payload.models_ready:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(),
        )
    return payload


@router.post("/forecast", response_model=Phase2ForecastResponse)
async def predict_phase2_forecast(
    request: Phase2ForecastRequest,
    service: Phase2ServiceDep,
) -> Phase2ForecastResponse:
    """Run calibrated multi-horizon Phase 2 CPU workload forecasting with conformal intervals."""
    try:
        result = service.predict_forecast(
            horizon_steps=request.horizon_steps,
            features=request.features.model_dump(),
        )
        return Phase2ForecastResponse(**result)
    except ConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DatasetCorruptionError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@router.post("/anomaly", response_model=Phase2AnomalyResponse)
async def detect_phase2_anomaly(
    request: Phase2AnomalyRequest,
    service: Phase2ServiceDep,
) -> Phase2AnomalyResponse:
    """Score a Phase 2 feature vector using the reference-fitted IsolationForestDetector."""
    try:
        result = service.detect_anomaly(
            features=request.features.model_dump(),
            vm_id=request.vm_id,
            timestamp=request.timestamp,
            step_index=request.step_index,
        )
        return Phase2AnomalyResponse(**result)
    except ConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DatasetCorruptionError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@router.post("/optimize", response_model=Phase2OptimizeResponse)
async def run_phase2_optimization_endpoint(
    request: Phase2OptimizeRequest,
    service: Phase2ServiceDep,
) -> Phase2OptimizeResponse:
    """Run Task 8-10 consolidation optimization with Task 9 capacity & safety checks."""
    try:
        payload = request.model_dump()
        if any(vm.forecast_signal is not None for vm in request.vms):
            raise ConfigurationError(
                "Caller forecast overrides are simulation-only; "
                "use /api/v1/phase2/simulate/optimize."
            )
        payload["_simulation_mode"] = False
        result = service.run_optimization(payload)
        return Phase2OptimizeResponse(**result)
    except (CapacityExceededError, InvariantViolationError, HostStateTransitionError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except ConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DatasetCorruptionError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@router.post("/migrate", response_model=Phase2MigrateResponse)
async def execute_phase2_migration_endpoint(
    request: Phase2MigrateRequest,
    service: Phase2ServiceDep,
) -> Phase2MigrateResponse:
    """Execute proposed VM migrations & host lifecycle actions through Task 9 safety guards."""
    try:
        payload = request.model_dump()
        payload["_simulation_mode"] = False
        result = service.execute_safe_migration(payload)
        return Phase2MigrateResponse(**result)
    except (CapacityExceededError, InvariantViolationError, HostStateTransitionError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except ConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/sla", response_model=Phase2SLAResponse)
async def evaluate_phase2_sla_endpoint(
    request: Phase2SLARequest,
    service: Phase2ServiceDep,
) -> Phase2SLAResponse:
    """Evaluate realized step telemetry using Task 10A.2 SLAMetricsTracker."""
    try:
        if request.hypothetical:
            raise ConfigurationError(
                "Hypothetical SLA migration claims are simulation-only; "
                "use /api/v1/phase2/simulate/sla."
            )
        result = service.evaluate_sla_metrics(request.model_dump())
        return Phase2SLAResponse(**result)
    except (CapacityExceededError, InvariantViolationError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except ConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/simulate/optimize", response_model=Phase2OptimizeResponse)
async def run_phase2_simulation_optimization_endpoint(
    request: Phase2OptimizeRequest,
    service: Phase2ServiceDep,
) -> Phase2OptimizeResponse:
    """Run explicitly simulation-only optimization, including experimental forecast overrides."""
    payload = request.model_dump()
    payload["_simulation_mode"] = True
    try:
        result = service.run_optimization(payload)
        return Phase2OptimizeResponse(**result)
    except (CapacityExceededError, InvariantViolationError, HostStateTransitionError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except ConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DatasetCorruptionError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@router.post("/simulate/migrate", response_model=Phase2MigrateResponse)
async def execute_phase2_simulation_migration_endpoint(
    request: Phase2MigrateRequest,
    service: Phase2ServiceDep,
) -> Phase2MigrateResponse:
    """Run explicitly simulation-only migration with experimental policy inputs."""
    payload = request.model_dump()
    payload["_simulation_mode"] = True
    try:
        result = service.execute_safe_migration(payload)
        return Phase2MigrateResponse(**result)
    except (CapacityExceededError, InvariantViolationError, HostStateTransitionError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except ConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/simulate/sla", response_model=Phase2SLAResponse)
async def evaluate_phase2_simulation_sla_endpoint(
    request: Phase2SLARequest,
    service: Phase2ServiceDep,
) -> Phase2SLAResponse:
    """Evaluate hypothetical SLA migration claims for research simulation only."""
    payload = request.model_dump()
    payload["hypothetical"] = True
    try:
        result = service.evaluate_sla_metrics(payload)
        return Phase2SLAResponse(**result)
    except (CapacityExceededError, InvariantViolationError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except ConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
