"""Central Configuration Management.

Loads settings from YAML files, environment variables (.env), and defaults.
Guarantees that raw dataset paths are verified and never hardcoded throughout
the application.
"""

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from backend.app.core.exceptions import ConfigurationError, DatasetNotFoundError

# Load .env if present in workspace root
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent.parent
load_dotenv(WORKSPACE_ROOT / ".env")


class DatasetFilesConfig(BaseModel):
    azure_2020_sqlite: str = "packing_trace_zone_a_v1.sqlite"
    azure_2019_schema: str = "schema.csv"
    azure_2019_vmtable: str = "trace_data_vmtable_vmtable.csv.gz"
    azure_2019_subscriptions: str = "trace_data_subscriptions_subscriptions.csv.gz"
    azure_2019_deployments: str = "trace_data_deployments_deployments.csv.gz"
    azure_2019_cpu_file_pattern: str = "trace_data_vm_cpu_readings_vm_cpu_readings-file-*.csv.gz"
    specpower_results: str = "power_ssj2008-results-20261110-051230.csv"


class PowerModelConfig(BaseModel):
    type: str = "specpower_empirical"
    # MEASURED from SPECpower_ssj2008 CSV row 181
    reference_hardware: str = "Dell Inc. PowerEdge R640 (Intel Xeon Platinum 8180 2.50 GHz)"
    p_idle_watts: float = Field(default=55.0, ge=0.0)
    p_max_watts: float = Field(default=469.0, ge=0.0)
    # SIMULATION ASSUMPTIONS (not measured by SPECpower_ssj2008; configurable)
    p_standby_watts: float = Field(default=9.5, ge=0.0)
    p_low_watts: float = Field(default=12.0, ge=0.0)
    migration_energy_kwh: float = Field(default=0.0005, ge=0.0)

    def model_post_init(self, __context: Any) -> None:
        if self.p_idle_watts > self.p_max_watts:
            raise ConfigurationError(
                f"Idle power ({self.p_idle_watts}W) cannot exceed max power ({self.p_max_watts}W)."
            )
        if self.p_standby_watts > self.p_idle_watts:
            raise ConfigurationError(
                f"Standby power ({self.p_standby_watts}W) cannot exceed idle power ({self.p_idle_watts}W)."
            )


class TransitionConfig(BaseModel):
    active_to_standby_latency_sec: float = Field(default=5.0, ge=0.0)
    active_to_standby_energy_joules: float = Field(default=275.0, ge=0.0)
    standby_to_active_latency_sec: float = Field(default=60.0, ge=0.0)
    standby_to_active_energy_joules: float = Field(default=28140.0, ge=0.0)


class SLAConfig(BaseModel):
    max_utilization_threshold: float = Field(default=1.0, gt=0.0)
    cpu_overcommit_ratio: float = Field(default=1.5, ge=1.0)
    memory_overcommit_ratio: float = Field(default=1.0, ge=1.0, le=1.0)
    oversubscription_penalty_weight: float = Field(default=1.0, ge=0.0)


class SimulationConfig(BaseModel):
    time_step_seconds: int = Field(default=300, gt=0)
    default_cluster_size: int = Field(default=50, gt=0)
    power_model: PowerModelConfig = Field(default_factory=PowerModelConfig)
    transitions: TransitionConfig = Field(default_factory=TransitionConfig)
    sla: SLAConfig = Field(default_factory=SLAConfig)


class LoggingConfig(BaseModel):
    level: str = "INFO"
    format: str = "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d - %(message)s"
    file_logging: bool = True
    log_dir: str = "logs"


class AppSettings(BaseModel):
    environment: str = "development"
    debug: bool = True
    random_seed: int = 42
    phase2_cluster_id: str = "single-user-default"
    phase2_single_worker_confirmed: bool = False
    phase2_deployment_profile: str = "unsupported"
    base_dir: Path = Field(default=WORKSPACE_ROOT)
    data_dir: Path = Field(default=WORKSPACE_ROOT / "data")
    dataset_dir: Path = Field(default=Path(r"D:\Main el datasets"))
    dataset_files: DatasetFilesConfig = Field(default_factory=DatasetFilesConfig)
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    def get_dataset_file(self, file_key: str, must_exist: bool = True) -> Path:
        """Resolve and verify an exact raw dataset file path."""
        filename = getattr(self.dataset_files, file_key, None)
        if not filename:
            raise ConfigurationError(f"Unknown dataset file key: '{file_key}'")

        file_path = self.dataset_dir / filename
        if must_exist and not file_path.exists():
            raise DatasetNotFoundError(
                f"Dataset file '{filename}' was not found in '{self.dataset_dir}'.",
                details={"expected_path": str(file_path), "key": file_key},
            )
        return file_path


def load_settings(config_yaml_path: Path | None = None) -> AppSettings:
    """Load settings from YAML configuration and environment variables."""
    yaml_path = config_yaml_path or (WORKSPACE_ROOT / "configs" / "base.yaml")
    raw_cfg: dict[str, Any] = {}

    if yaml_path.exists():
        with open(yaml_path, encoding="utf-8") as f:
            raw_cfg = yaml.safe_load(f) or {}

    dataset_raw = raw_cfg.get("dataset", {})
    files_raw = dataset_raw.get("files", {})

    # Check environment variable overrides
    env_dataset_dir = os.getenv("DATASET_DIR")
    dataset_dir_val = (
        Path(env_dataset_dir)
        if env_dataset_dir
        else Path(dataset_raw.get("dir", r"D:\Main el datasets"))
    )

    env_log_level = os.getenv("LOG_LEVEL")
    log_level = env_log_level or raw_cfg.get("logging", {}).get("level", "INFO")

    env_debug = os.getenv("DEBUG")
    debug_val = (env_debug.lower() in ("true", "1")) if env_debug else raw_cfg.get("debug", True)

    env_seed = os.getenv("RANDOM_SEED")
    seed_val = int(env_seed) if env_seed else raw_cfg.get("random_seed", 42)
    env_phase2_cluster_id = os.getenv(
        "PHASE2_CLUSTER_ID",
        raw_cfg.get("phase2_cluster_id", "single-user-default"),
    )
    env_single_worker = os.getenv("PHASE2_SINGLE_WORKER")
    env_deployment_profile = os.getenv("PHASE2_DEPLOYMENT_PROFILE")
    single_worker_confirmed = (
        env_single_worker.lower() in ("true", "1")
        if env_single_worker
        else bool(raw_cfg.get("phase2_single_worker_confirmed", False))
    )
    deployment_profile = str(
        env_deployment_profile
        or raw_cfg.get("phase2_deployment_profile", "unsupported")
    ).strip().lower()

    return AppSettings(
        environment=os.getenv("ENV", raw_cfg.get("environment", "development")),
        debug=debug_val,
        random_seed=seed_val,
        phase2_cluster_id=str(env_phase2_cluster_id),
        phase2_single_worker_confirmed=single_worker_confirmed,
        phase2_deployment_profile=deployment_profile,
        dataset_dir=dataset_dir_val,
        dataset_files=DatasetFilesConfig(**files_raw),
        simulation=SimulationConfig(**raw_cfg.get("simulation", {})),
        logging=LoggingConfig(
            level=log_level, **{k: v for k, v in raw_cfg.get("logging", {}).items() if k != "level"}
        ),
    )


# Global settings singleton
settings = load_settings()
