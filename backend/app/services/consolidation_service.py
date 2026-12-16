"""Service Layer for Unified AI-Based Server Consolidation API."""

from functools import lru_cache
from typing import Any

from backend.app.schemas.consolidation import ConsolidationRunRequest
from optimization.consolidation_engine import (
    ConsolidationConfig,
    ConsolidationEngine,
    VMWorkloadSpec,
)


@lru_cache(maxsize=1)
def get_consolidation_engine() -> ConsolidationEngine:
    """Provide singleton ConsolidationEngine instance caching SPECpower & ML models."""
    return ConsolidationEngine()


class ConsolidationService:
    """Connects FastAPI controllers to ConsolidationEngine."""

    def __init__(self, engine: ConsolidationEngine | None = None) -> None:
        self.engine = engine or get_consolidation_engine()

    def get_metadata(self) -> dict[str, Any]:
        profiles = self.engine.list_specpower_catalog(limit=50)
        partitions = self.engine.list_azure_2019_partitions()
        model_status = self.engine.get_model_status()
        default_profile = profiles[0]
        return {
            "specpower_profiles": profiles,
            "azure_2019_partitions": partitions,
            "model_status": model_status,
            "defaults": {
                "num_servers": 8,
                "cpu_cores_per_server": default_profile["total_cores"],
                "ram_gb_per_server": 256.0,
                "specpower_profile_id": default_profile["profile_id"],
                "p_idle_watts": default_profile["active_idle_watts"],
                "p_max_watts": default_profile["max_watts"],
                "horizon_steps": 1,
                "simulation_steps": 12,
                "time_step_seconds": 300,
                "max_cpu_utilization": 0.85,
                "max_memory_utilization": 0.90,
                "p90_safety_margin_pct": 10.0,
                "sla_max_violation_pct": 1.0,
                "allow_migration": True,
                "max_migrations_per_step": 20,
                "shutdown_empty_servers": True,
            },
        }

    def preview_azure(
        self,
        partition_file: str | None = None,
        vm_count: int = 12,
        min_steps: int = 20,
        cpu_cores_per_server: float = 56.0,
        ram_gb_per_server: float = 256.0,
    ) -> dict[str, Any]:
        return self.engine.preview_azure_workload(
            partition_file=partition_file,
            vm_count=vm_count,
            min_steps=min_steps,
            cpu_cores_per_server=cpu_cores_per_server,
            ram_gb_per_server=ram_gb_per_server,
        )

    def run(self, req: ConsolidationRunRequest) -> dict[str, Any]:
        return self.engine.run_consolidation(self.to_config(req))

    @staticmethod
    def to_config(req: ConsolidationRunRequest) -> ConsolidationConfig:
        vm_specs = [
            VMWorkloadSpec(
                vm_id=v.vm_id,
                vcpu=v.vcpu,
                ram_gb=v.ram_gb,
                current_cpu_pct=v.current_cpu_pct,
                current_mem_pct=v.current_mem_pct,
                historical_cpu_pct=list(v.historical_cpu_pct),
            )
            for v in req.vms
        ]
        return ConsolidationConfig(
            num_servers=req.num_servers,
            cpu_cores_per_server=req.cpu_cores_per_server,
            ram_gb_per_server=req.ram_gb_per_server,
            specpower_profile_id=req.specpower_profile_id,
            p_idle_watts=req.p_idle_watts,
            p_max_watts=req.p_max_watts,
            workload_mode=req.workload_mode,
            vms=vm_specs,
            azure_partition_file=req.azure_partition_file,
            azure_vm_count=req.azure_vm_count,
            horizon_steps=req.horizon_steps,
            simulation_steps=req.simulation_steps,
            time_step_seconds=req.time_step_seconds,
            max_cpu_utilization=req.max_cpu_utilization,
            max_memory_utilization=req.max_memory_utilization,
            p90_safety_margin_pct=req.p90_safety_margin_pct,
            sla_max_violation_pct=req.sla_max_violation_pct,
            allow_migration=req.allow_migration,
            max_migrations_per_step=req.max_migrations_per_step,
            shutdown_empty_servers=req.shutdown_empty_servers,
        )
