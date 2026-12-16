"""Schemas for reproducible multi-algorithm benchmark experiments."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

ExperimentAlgorithm = Literal[
    "StaticAllocation",
    "First Fit Decreasing (FFD)",
    "Best Fit Decreasing (BFD)",
    "Threshold-Based Consolidation",
    "Predictive Energy-Aware (Original)",
    "Predictive Energy-Aware (Proposed)",
    "Predictive Energy-Aware (Legacy)",
]


class ExperimentManualVM(BaseModel):
    vm_id: str = Field(..., min_length=1, max_length=64)
    vcpu: float = Field(..., gt=0.0, le=512.0)
    ram_gb: float = Field(..., gt=0.0, le=4096.0)
    current_cpu_pct: float = Field(default=25.0, ge=0.0, le=100.0)
    historical_cpu_pct: list[float] = Field(default_factory=list, max_length=500)


class ExperimentRunRequest(BaseModel):
    dataset_name: Literal[
        "azure_2019_processed",
        "azure_2019_expanded_cohort_a",
        "azure_2019_expanded_cohort_b",
        "azure_2020_available",
        "google_borg",
        "synthetic",
    ] = "azure_2019_processed"
    dataset_version: str = "workspace-processed-v1"
    scenario_label: str | None = Field(default=None, min_length=1, max_length=80)
    cluster_size: int = Field(default=20, ge=1, le=500)
    vm_count: int = Field(default=50, ge=1, le=500)
    simulation_steps: int = Field(default=30, ge=1, le=500)
    random_seed: int = Field(default=42, ge=0, le=2147483647)
    evaluation_split: Literal["validation", "test"] = "test"
    time_step_seconds: int = Field(default=300, ge=1, le=3600)
    host_cpu_capacity: float | None = Field(default=None, gt=0.0, le=10000.0)
    host_memory_capacity: float | None = Field(default=None, gt=0.0, le=100000.0)
    sla_target_headroom: float = Field(default=0.85, gt=0.0, le=1.0)
    workload_regime: Literal["nominal", "low", "high", "bursty", "volatile"] = "nominal"
    migration_penalty_factor: float = Field(default=2.5, gt=0.0, le=10.0)
    algorithms: list[ExperimentAlgorithm] = Field(
        default=[
            "StaticAllocation",
            "First Fit Decreasing (FFD)",
            "Best Fit Decreasing (BFD)",
            "Threshold-Based Consolidation",
            "Predictive Energy-Aware (Original)",
            "Predictive Energy-Aware (Proposed)",
            "Predictive Energy-Aware (Legacy)",
        ],
        min_length=1,
    )
    runs: int = Field(default=5, ge=1, le=20)
    manual_vms: list[ExperimentManualVM] | None = Field(default=None, min_length=1, max_length=500)

    @model_validator(mode="after")
    def validate_experiment_inputs(self) -> "ExperimentRunRequest":
        if self.manual_vms and self.dataset_name != "synthetic":
            raise ValueError("Manual VM inputs are valid only when dataset_name is 'synthetic'.")
        if self.evaluation_split == "validation" and self.dataset_name not in {
            "azure_2019_processed",
            "azure_2019_expanded_cohort_a",
            "azure_2019_expanded_cohort_b",
        }:
            raise ValueError("Validation split evaluation is supported only for Azure 2019 telemetry.")
        if self.manual_vms:
            ids = [vm.vm_id for vm in self.manual_vms]
            if len(ids) != len(set(ids)):
                raise ValueError("Manual VM identifiers must be unique.")
        if self.random_seed + self.runs - 1 > 2147483647:
            raise ValueError("random_seed plus runs exceeds the supported seed range.")
        return self


class DatasetAvailability(BaseModel):
    name: str
    kind: Literal["real", "synthetic", "unavailable"]
    available: bool
    supported: bool = True
    path: str | None = None
    description: str
    preprocessing_status: str
    missing_reason: str | None = None


class DatasetListResponse(BaseModel):
    datasets: list[DatasetAvailability]


class ExperimentRunResponse(BaseModel):
    experiment_id: str
    status: Literal["completed", "partial_failure", "failed"]
    started_at: str
    completed_at: str
    dataset: dict
    configuration: dict
    algorithms: dict
    aggregate_statistics: dict = Field(default_factory=dict)
    step_timeseries: dict
    metadata: dict
    run_results: list[dict] = Field(default_factory=list)
    insights: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ExperimentSummary(BaseModel):
    experiment_id: str
    status: str
    dataset_name: str
    dataset_version: str
    scenario_label: str | None = None
    started_at: str
    completed_at: str
    algorithm_count: int
    seed: int


class ExperimentHistoryResponse(BaseModel):
    experiments: list[ExperimentSummary]


class ResearchBaseline(BaseModel):
    name: str
    title: str | None = None
    baseline_type: Literal["traditional", "simplified-research-inspired", "published-reference"]
    method: str
    provenance: str
    dataset: str
    locally_reproduced: bool
    comparability: str
    authors: str | None = None
    year: int | None = None
    doi: str | None = None
    publication_url: str | None = None
    implementation_available: bool = False
    metrics: list[str] = Field(default_factory=list)


class ResearchBaselineResponse(BaseModel):
    baselines: list[ResearchBaseline]
