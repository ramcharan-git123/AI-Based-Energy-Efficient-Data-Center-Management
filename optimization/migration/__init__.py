"""Modular VM Consolidation, Safe Migration & Host Lifecycle Integration Package (Phase 2 Task 9)."""

from optimization.migration.forecast_guard import ForecastContextBuilder, ValidatedForecastContext
from optimization.migration.lifecycle import HostLifecycleManager
from optimization.migration.manager import SafeMigrationManager
from optimization.migration.models import (
    ConsolidationOrchestratorConfig,
    ForecastAuditEvent,
    HostLifecycleEvent,
    MigrationEvent,
    StepOrchestrationRecord,
)
from optimization.migration.orchestrator import ConsolidationOrchestrator

__all__ = [
    "ConsolidationOrchestrator",
    "ConsolidationOrchestratorConfig",
    "ForecastAuditEvent",
    "ForecastContextBuilder",
    "HostLifecycleEvent",
    "HostLifecycleManager",
    "MigrationEvent",
    "SafeMigrationManager",
    "StepOrchestrationRecord",
    "ValidatedForecastContext",
]
