"""API routes for reproducible benchmark experiments."""

from uuid import UUID

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from backend.app.schemas.experiments import (
    DatasetListResponse,
    ExperimentHistoryResponse,
    ExperimentRunRequest,
    ExperimentRunResponse,
    ResearchBaselineResponse,
)
from backend.app.services.experiment_service import ExperimentService

router = APIRouter(prefix="/experiments", tags=["Benchmark Experiments"])
service = ExperimentService()


@router.get("/datasets", response_model=DatasetListResponse)
async def list_datasets() -> dict:
    return service.list_datasets()


@router.post("/run", response_model=ExperimentRunResponse)
async def run_experiment(request: ExperimentRunRequest) -> ExperimentRunResponse:
    return service.run(request)


@router.get("/history", response_model=ExperimentHistoryResponse)
async def experiment_history() -> ExperimentHistoryResponse:
    return service.history()


@router.get("/{experiment_id}", response_model=ExperimentRunResponse)
async def get_experiment(experiment_id: UUID) -> ExperimentRunResponse:
    try:
        return service.get(str(experiment_id))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{experiment_id}/report")
async def get_experiment_report(experiment_id: UUID) -> JSONResponse:
    try:
        report = service.report(str(experiment_id))
        return JSONResponse(content=report)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/research/baselines", response_model=ResearchBaselineResponse)
async def get_research_baselines() -> dict:
    return service.research_baselines()
