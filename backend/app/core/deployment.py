"""Application-instance deployment validation state for operational Phase 2 APIs."""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI

DEPLOYMENT_VALIDATED_ATTR = "phase2_operational_deployment_validated"
OPERATIONAL_PHASE2_PATHS = frozenset(
    {
        "/api/v1/phase2/optimize",
        "/api/v1/phase2/migrate",
        "/api/v1/phase2/sla",
    }
)


def initialize_deployment_validation(app: FastAPI) -> None:
    """Initialize an application instance with operational deployment disabled."""
    setattr(app.state, DEPLOYMENT_VALIDATED_ATTR, False)


def reset_operational_phase2_validation(app: FastAPI) -> None:
    """Disable operational APIs for a specific application instance."""
    setattr(app.state, DEPLOYMENT_VALIDATED_ATTR, False)


def mark_operational_phase2_validated(app: FastAPI) -> None:
    """Enable operational APIs only for a specific application instance."""
    setattr(app.state, DEPLOYMENT_VALIDATED_ATTR, True)


def is_operational_phase2_validated(app: FastAPI) -> bool:
    """Read deployment validation state from a specific application instance."""
    return bool(getattr(app.state, DEPLOYMENT_VALIDATED_ATTR, False))


class OperationalPhase2Middleware:
    """Reject operational Phase 2 actions without relying on replaceable dependencies."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            if (
                scope.get("method") == "POST"
                and scope.get("path") in OPERATIONAL_PHASE2_PATHS
            ):
                application = scope.get("app")
                validated = (
                    bool(
                        getattr(
                            getattr(application, "state", None),
                            DEPLOYMENT_VALIDATED_ATTR,
                            False,
                        )
                    )
                    if application is not None
                    else False
                )
                if not validated:
                    body = json.dumps(
                        {
                            "detail": (
                                "Operational Phase 2 APIs are unavailable until successful "
                                "single-worker deployment validation."
                            )
                        }
                    ).encode("utf-8")
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 503,
                            "headers": [
                                (b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode("ascii")),
                            ],
                        }
                    )
                    await send(
                        {
                            "type": "http.response.body",
                            "body": body,
                        }
                    )
                    return
        await self.app(scope, receive, send)


def install_operational_phase2_middleware(app: FastAPI) -> None:
    """Initialize and install application-instance operational-route protection."""
    initialize_deployment_validation(app)
    app.add_middleware(OperationalPhase2Middleware)
