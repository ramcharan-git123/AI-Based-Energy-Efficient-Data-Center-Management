"""Dashboard API Router (v1).

Exposes RESTful endpoints for dashboard summary KPIs, forecasting evaluations,
empirical SPECpower profiles, comparative optimization benchmarks, simulation state,
and dataset inventory.
"""

from typing import Annotated

from fastapi import APIRouter, Depends

from backend.app.schemas.dashboard import (
    DashboardSummaryResponse,
    DatasetMetadataResponse,
    EnergyProfileResponse,
    ForecastingResponse,
    OptimizationResponse,
    SimulationStateResponse,
)
from backend.app.services.dashboard_service import DashboardService

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


def get_dashboard_service() -> DashboardService:
    """Dependency injector for DashboardService."""
    return DashboardService()


DashboardServiceDep = Annotated[DashboardService, Depends(get_dashboard_service)]


@router.get("/summary", response_model=DashboardSummaryResponse)
async def get_dashboard_summary(
    service: DashboardServiceDep,
) -> DashboardSummaryResponse:
    """Retrieve executive overview KPIs and system status."""
    return service.get_summary()


@router.get("/forecasting", response_model=ForecastingResponse)
async def get_forecasting_data(
    service: DashboardServiceDep,
) -> ForecastingResponse:
    """Retrieve multi-horizon forecasting metrics, prediction bands, and test-set traces."""
    return service.get_forecasting()


@router.get("/energy", response_model=EnergyProfileResponse)
async def get_energy_analysis(
    service: DashboardServiceDep,
) -> EnergyProfileResponse:
    """Retrieve SPECpower benchmark curves, server power breakdowns, and timeline power draws."""
    return service.get_energy()


@router.get("/optimization", response_model=OptimizationResponse)
async def get_optimization_comparison(
    service: DashboardServiceDep,
) -> OptimizationResponse:
    """Retrieve comparative benchmarks across all five allocation and consolidation algorithms."""
    return service.get_optimization()


@router.get("/simulation", response_model=SimulationStateResponse)
async def get_simulation_state(
    service: DashboardServiceDep,
) -> SimulationStateResponse:
    """Retrieve virtual data center cluster state, host topologies, and VM allocations."""
    return service.get_simulation()


@router.get("/datasets", response_model=DatasetMetadataResponse)
async def get_dataset_metadata(
    service: DashboardServiceDep,
) -> DatasetMetadataResponse:
    """Retrieve dataset inventories, validation statuses, and physical simulation disclaimers."""
    return service.get_datasets()
