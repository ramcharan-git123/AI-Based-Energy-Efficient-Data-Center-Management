"""FastAPI Application Entry Point."""

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.core.config import settings
from backend.app.core.exceptions import DataCenterException, DatasetNotFoundError
from backend.app.core.logging import get_logger

logger = get_logger("api")

app = FastAPI(
    title="AI-Based Energy-Efficient Data Center Management API",
    description="Backend API for research simulation, energy-efficient VM allocation, and benchmarking (Phase 1).",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Configure CORS for local development and modular frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(DatasetNotFoundError)
async def dataset_not_found_handler(request: Request, exc: DatasetNotFoundError) -> JSONResponse:
    logger.error("Dataset not found: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_404_NOT_FOUND,
        content={"error": "DATASET_NOT_FOUND", "message": exc.message, "details": exc.details},
    )


@app.exception_handler(DataCenterException)
async def datacenter_exception_handler(request: Request, exc: DataCenterException) -> JSONResponse:
    logger.error("Domain exception: %s", exc.message)
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"error": exc.__class__.__name__, "message": exc.message, "details": exc.details},
    )


@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, str]:
    """Basic health check endpoint."""
    return {"status": "healthy", "version": "0.1.0"}


@app.get("/api/v1/status", tags=["System"])
async def system_status() -> dict[str, object]:
    """Retrieve environment and dataset accessibility status."""
    dataset_dir_accessible = settings.dataset_dir.exists()
    return {
        "status": "operational",
        "phase": "Phase 1 Foundation",
        "environment": settings.environment,
        "debug": settings.debug,
        "dataset_directory": str(settings.dataset_dir),
        "dataset_dir_accessible": dataset_dir_accessible,
        "simulation_time_step_sec": settings.simulation.time_step_seconds,
    }
