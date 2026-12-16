"""FastAPI Application Entry Point."""

import math
import os
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api.v1.comparison import router as comparison_router
from backend.app.api.v1.consolidation import router as consolidation_router
from backend.app.api.v1.dashboard import router as dashboard_router
from backend.app.api.v1.experiments import router as experiments_router
from backend.app.api.v1.phase2 import router as phase2_router
from backend.app.core.config import settings
from backend.app.core.deployment import (
    initialize_deployment_validation,
    install_operational_phase2_middleware,
    mark_operational_phase2_validated,
    reset_operational_phase2_validation,
)
from backend.app.core.exceptions import DataCenterException, DatasetNotFoundError
from backend.app.core.logging import get_logger

logger = get_logger("api")


def validate_phase2_single_worker_deployment() -> None:
    """Validate the canonical single-worker deployment for process-local migration state."""
    worker_env_values: list[tuple[str, int]] = []
    for variable in ("WEB_CONCURRENCY", "UVICORN_WORKERS", "PHASE2_WORKERS"):
        raw_value = os.getenv(variable)
        if raw_value is None:
            continue
        try:
            worker_count = int(raw_value)
        except ValueError:
            raise RuntimeError(
                f"Unable to verify worker count from {variable}; refusing unsafe startup."
            ) from None
        worker_env_values.append((variable, worker_count))
        if worker_count > 1:
            raise RuntimeError(
                "Operational Phase 2 migration requires one application worker. "
                "The current migration ledger is process-local; cross-worker durable "
                "storage is not implemented."
            )
        if worker_count < 1:
            raise RuntimeError(
                f"{variable} must declare exactly one worker."
            )

    if len({count for _variable, count in worker_env_values}) > 1:
        raise RuntimeError(
            "Contradictory worker environment variables; refusing unsafe startup."
        )

    argv = sys.argv
    recognized_uvicorn_workers: int | None = None
    for index, argument in enumerate(argv):
        if argument in ("-w", "--config", "-c") or argument.startswith("--config="):
            raise RuntimeError(
                "Only the canonical Uvicorn single-worker startup is supported."
            )
        if argument == "--workers":
            if index + 1 < len(argv):
                try:
                    worker_count = int(argv[index + 1])
                    if worker_count != 1:
                        raise RuntimeError(
                            "Operational Phase 2 migration requires one application worker."
                        )
                    recognized_uvicorn_workers = 1
                except ValueError:
                    raise RuntimeError(
                        "Unable to verify the Phase 2 worker count; refusing unsafe startup."
                    ) from None
        if argument.startswith("--workers="):
            try:
                worker_count = int(argument.split("=", 1)[1])
                if worker_count != 1:
                    raise RuntimeError(
                        "Operational Phase 2 migration requires one application worker."
                    )
                recognized_uvicorn_workers = 1
            except ValueError:
                raise RuntimeError(
                    "Unable to verify the Phase 2 worker count; refusing unsafe startup."
                ) from None

    if recognized_uvicorn_workers != 1:
        raise RuntimeError(
            "Operational startup must explicitly declare one Uvicorn worker."
        )

    if settings.phase2_deployment_profile != "single-worker":
        raise RuntimeError(
            "Operational Phase 2 migration requires "
            "PHASE2_DEPLOYMENT_PROFILE=single-worker."
        )
    if not settings.phase2_single_worker_confirmed:
        raise RuntimeError(
            "Operational Phase 2 migration requires explicit single-worker deployment "
            "confirmation via PHASE2_SINGLE_WORKER=true."
        )

app = FastAPI(
    title="AI-Based Energy-Efficient Data Center Management API",
    description="Unified AI-Based Physical Server Consolidation and Energy Optimization API.",
    version="0.2.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

initialize_deployment_validation(app)
install_operational_phase2_middleware(app)

@app.on_event("startup")
async def validate_phase2_worker_configuration() -> None:
    reset_operational_phase2_validation(app)
    try:
        validate_phase2_single_worker_deployment()
    except BaseException:
        reset_operational_phase2_validation(app)
        raise
    mark_operational_phase2_validated(app)


@app.on_event("shutdown")
async def reset_phase2_worker_configuration() -> None:
    reset_operational_phase2_validation(app)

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
app.include_router(comparison_router, prefix="/api/v1")
app.include_router(dashboard_router, prefix="/api/v1")
app.include_router(phase2_router, prefix="/api/v1")
app.include_router(experiments_router, prefix="/api/v1")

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
