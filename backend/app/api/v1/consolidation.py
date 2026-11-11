"""FastAPI Router for Unified AI-Based Server Consolidation."""

from fastapi import APIRouter, HTTPException, Query

from backend.app.core.exceptions import (
    CapacityExceededError,
    ConfigurationError,
    DatasetCorruptionError,
    DatasetNotFoundError,
    InvariantViolationError,
)
from backend.app.schemas.consolidation import (
    AzurePreviewResponse,
    ConsolidationMetadataResponse,
    ConsolidationRunRequest,
    ConsolidationRunResponse,
)
from backend.app.services.consolidation_service import ConsolidationService

router = APIRouter(prefix="/consolidation", tags=["Server Consolidation"])


def _get_service() -> ConsolidationService:
    return ConsolidationService()


@router.get("/metadata", response_model=ConsolidationMetadataResponse)
async def get_consolidation_metadata() -> dict:
    """Return curated SPECpower hardware profiles, Azure partitions, and ML artifact status."""
    try:
        return _get_service().get_metadata()
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/azure-preview", response_model=AzurePreviewResponse)
async def preview_azure_workload(
    partition_file: str | None = Query(default=None),
    vm_count: int = Query(default=12, ge=1, le=60),
    min_steps: int = Query(default=20, ge=8, le=100),
    cpu_cores_per_server: float = Query(default=56.0, gt=0.0, le=512.0),
    ram_gb_per_server: float = Query(default=256.0, gt=0.0, le=8192.0),
) -> dict:
    """Stream bounded Azure 2019 CPU trace preview with optional Azure 2020 shape suggestions."""
    try:
        return _get_service().preview_azure(
            partition_file=partition_file,
            vm_count=vm_count,
            min_steps=min_steps,
            cpu_cores_per_server=cpu_cores_per_server,
            ram_gb_per_server=ram_gb_per_server,
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/run", response_model=ConsolidationRunResponse)
async def run_server_consolidation(request: ConsolidationRunRequest) -> dict:
    """Run INPUT -> AI PREDICTION -> CONSOLIDATION -> ENERGY CALCULATION -> RESULTS."""
    try:
        return _get_service().run(request)
    except CapacityExceededError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (DatasetCorruptionError, InvariantViolationError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
