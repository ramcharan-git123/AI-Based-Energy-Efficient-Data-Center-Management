"""API for simulation-only Phase 1 versus Phase 2 comparison runs."""

from fastapi import APIRouter

from backend.app.schemas.comparison import ComparisonRunRequest, ComparisonRunResponse
from backend.app.services.comparison_service import ComparisonService

router = APIRouter(prefix="/comparison", tags=["Comparative Simulation"])


@router.post("/run", response_model=ComparisonRunResponse)
async def run_comparison(request: ComparisonRunRequest) -> ComparisonRunResponse:
    """Run both methods against one immutable workload scenario without physical operations."""
    return ComparisonService().run(request)
