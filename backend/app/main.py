"""FastAPI Application Entry Point."""

import math
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api.v1.consolidation import router as consolidation_router
from backend.app.api.v1.dashboard import router as dashboard_router
from backend.app.api.v1.phase2 import router as phase2_router
from backend.app.core.config import settings
from backend.app.core.exceptions import DataCenterException, DatasetNotFoundError
from backend.app.core.logging import get_logger

logger = get_logger("api")

app = FastAPI(
    title="AI-Based Energy-Efficient Data Center Management API",
    description="Unified AI-Based Physical Server Consolidation and Energy Optimization API.",
    version="0.2.0",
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

# Mount API Routers
app.include_router(consolidation_router, prefix="/api/v1")
app.include_router(dashboard_router, prefix="/api/v1")
app.include_router(phase2_router, prefix="/api/v1")

# Mount Static UI Distribution if built
frontend_dist = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if frontend_dist.exists() and (frontend_dist / "index.html").exists():
    app.mount("/assets", StaticFiles(directory=str(frontend_dist / "assets")), name="frontend_assets")

    @app.get("/", include_in_schema=False)
    async def serve_root_dashboard() -> FileResponse:
        """Serve built React dashboard SPA at root path."""
        return FileResponse(frontend_dist / "index.html")


def _sanitize_non_finite_json(value: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf) to strings for RFC-8259 JSON errors."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize_non_finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_non_finite_json(item) for item in value]
    return value


@app.exception_handler(RequestValidationError)
async def request_validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return 422 validation errors safely even when requests include raw NaN/Inf floats."""
    encoded = jsonable_encoder(
        exc.errors(),
        custom_encoder={float: lambda v: str(v) if not math.isfinite(v) else v},
    )
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={"detail": _sanitize_non_finite_json(encoded)},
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
