"""Phase 2 Optimization, Safe Migration/Lifecycle, and SLA Operations (Task 13.3).

Coordinates existing Phase 2 Task 7-10 implementations directly without duplicating
algorithms, weakening Task 9 safety checks, or fabricating simulation telemetry.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from backend.app.core.exceptions import (
    CapacityExceededError,
    ConfigurationError,
    HostStateTransitionError,
    InvariantViolationError,
)
from ml.data.specpower_loader import ServerPowerProfile, get_reference_r640_profile
from ml.forecasting.integration import UnifiedPredictionRecord
from optimization.algorithms import (
    BFDOptimizer,
    FFDOptimizer,
    IQRMMTOptimizer,
    LRMMTOptimizer,
    MADMMTOptimizer,
    PredictiveEnergyAwareOptimizer,
    StaticAllocationOptimizer,
    ThresholdConsolidationOptimizer,
)
from optimization.algorithms.base import BaseOptimizer
from optimization.algorithms.uncertainty_anomaly import (
    UncertaintyAnomalyConfig,
    UncertaintyAnomalyOptimizer,
)
from optimization.metrics.sla_metrics import PDMAssumptions, SLAMetricsTracker
from optimization.migration import HostLifecycleManager, SafeMigrationManager
from optimization.models import (
    HostTransitionAction,
    MigrationAction,
    MultiObjectiveWeights,
)
from optimization.multi_objective import MultiObjectiveEvaluator, NormalizationReferences
from optimization.phase2_benchmark import (
    _count_host_startups_and_shutdowns,
    build_predictive_baseline_context,
)
from optimization.phase2_task10_validation import (
    HostTierSpec,
    analyze_workload_feasibility,
    get_dell_r760_profile,
    get_supermicro_1029u_tr4_profile,
)
from simulation.core import DataCenterSimulator
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.host import HostServer
from simulation.models.vm import VirtualMachine

if TYPE_CHECKING:
    from backend.app.services.phase2_service import Phase2Service

logger = logging.getLogger("phase2_operations")

SUPPORTED_OPTIMIZER_METHODS: tuple[str, ...] = (
    "static",
    "ffd",
    "bfd",
    "threshold",
    "iqr_mmt",
    "mad_mmt",
    "lr_mmt",
    "predictive",
    "proposed",
)

SUPPORTED_HARDWARE_PROFILES: dict[str, str] = {
    "dell_r640": "Dell Inc. PowerEdge R640 (SPECpower row 181: 55.0W idle / 469.0W peak)",
    "supermicro_tr4": "Supermicro SYS-1029U-TR4 (SPECpower line 1122: 61.8W idle / 426.0W peak)",
    "dell_r760": "Dell Inc. PowerEdge R760 (SPECpower line 208: 251.0W idle / 748.0W peak)",
}


def resolve_hardware_profile(profile_key: str) -> ServerPowerProfile:
    """Return verified SPECpower server profile without altering reference specifications."""
    key = str(profile_key).strip().lower()
    if key == "dell_r640":
        return get_reference_r640_profile(None)
    if key == "supermicro_tr4":
        return get_supermicro_1029u_tr4_profile()
    if key == "dell_r760":
        return get_dell_r760_profile()
    raise ConfigurationError(
        f"Unsupported hardware_profile '{profile_key}'; expected one of {sorted(SUPPORTED_HARDWARE_PROFILES)}."
    )


def _normalize_optimizer_method(method: str) -> str:
    m = str(method).strip().lower()
    if m == "uncertainty_anomaly":
        return "proposed"
    if m not in SUPPORTED_OPTIMIZER_METHODS:
        raise ConfigurationError(
            f"Unsupported optimizer method '{method}'; expected one of {list(SUPPORTED_OPTIMIZER_METHODS)}."
        )
    return m


def _build_cluster_hosts_and_tiers(
    host_specs: list[dict[str, Any]] | None,
    cluster_cfg: dict[str, Any] | None,
) -> tuple[DataCenterCluster, list[HostTierSpec]]:
    """Build DataCenterCluster and matching HostTierSpec list from explicit or homogeneous specs."""
    if host_specs:
        seen_ids: set[str] = set()
        hosts: dict[str, HostServer] = {}
        tiers: list[HostTierSpec] = []
        for raw in host_specs:
            hid = str(raw["host_id"])
            if hid in seen_ids:
                raise ConfigurationError(f"Duplicate host_id '{hid}' in hosts specification.")
            seen_ids.add(hid)
            profile_key = str(raw.get("hardware_profile", "dell_r640"))
            profile = resolve_hardware_profile(profile_key)
            state_str = str(raw.get("state", "ACTIVE")).upper()
            try:
                power_state = HostPowerState(state_str)
            except ValueError as exc:
                raise ConfigurationError(f"Unsupported host state '{state_str}'.") from exc

            cpu_cap = float(raw.get("cpu_capacity_cores", 56.0))
            ram_cap = float(raw.get("ram_capacity_gb", 192.0))
            overcommit = float(raw.get("cpu_overcommit_ratio", 1.5))
            hosts[hid] = HostServer(
                host_id=hid,
                cpu_capacity=cpu_cap,
                memory_capacity=ram_cap,
                power_profile=profile,
                state=power_state,
                p_standby_watts=float(raw.get("assumed_standby_watts", 9.5)),
                p_low_watts=float(raw.get("assumed_low_power_watts", 12.0)),
                cpu_overcommit_ratio=overcommit,
            )
            tiers.append(
                HostTierSpec(
                    tier_name=f"{profile_key}_{hid}",
                    count=1,
                    cpu_cores=cpu_cap,
                    ram_gb=ram_cap,
                    power_profile=profile,
                    cpu_overcommit_ratio=overcommit,
                    is_measured_hardware_config=False,
                    provenance_note=SUPPORTED_HARDWARE_PROFILES[profile_key],
                )
            )
        return DataCenterCluster(hosts=hosts), tiers

    cfg = cluster_cfg or {}
    num_hosts = int(cfg.get("num_hosts", 4))
    cpu_cores = float(cfg.get("cpu_cores_per_host", 56.0))
    ram_gb = float(cfg.get("ram_gb_per_host", 192.0))
    overcommit = float(cfg.get("cpu_overcommit_ratio", 1.5))
    profile_key = str(cfg.get("hardware_profile", "dell_r640"))
    profile = resolve_hardware_profile(profile_key)
    p_standby = float(cfg.get("assumed_standby_watts", 9.5))
    p_low = float(cfg.get("assumed_low_power_watts", 12.0))

    cluster = DataCenterCluster.create(
        size=num_hosts,
        cpu_capacity=cpu_cores,
        memory_capacity=ram_gb,
        power_profile=profile,
        initial_state=HostPowerState.ACTIVE,
        cpu_overcommit_ratio=overcommit,
    )
    for host in cluster.hosts.values():
        host.p_standby_watts = p_standby
        host.p_low_watts = p_low

    tier = HostTierSpec(
        tier_name=profile_key,
        count=num_hosts,
        cpu_cores=cpu_cores,
        ram_gb=ram_gb,
        power_profile=profile,
        cpu_overcommit_ratio=overcommit,
        is_measured_hardware_config=False,
        provenance_note=SUPPORTED_HARDWARE_PROFILES[profile_key],
    )
    return cluster, [tier]


def _place_initial_vms(
    simulator: DataCenterSimulator,
    vm_inputs: list[dict[str, Any]],
    require_explicit_hosts: bool = False,
) -> dict[str, VirtualMachine]:
    """Validate uniqueness and capacity limits while placing caller VMs onto ACTIVE hosts."""
    vms: dict[str, VirtualMachine] = {}
    seen_vms: set[str] = set()
    active_host_ids = sorted(
        hid for hid, h in simulator.cluster.hosts.items() if h.state == HostPowerState.ACTIVE
    )
    if not active_host_ids:
        raise CapacityExceededError(
            "Cannot place VMs: cluster has zero ACTIVE hosts.",
            details={"total_hosts": simulator.cluster.total_hosts},
        )

    for idx, spec in enumerate(vm_inputs):
        vm_id = str(spec["vm_id"])
        if vm_id in seen_vms:
            raise ConfigurationError(f"Duplicate vm_id '{vm_id}' in request.")
        seen_vms.add(vm_id)

        vm = VirtualMachine(
            vm_id=vm_id,
            requested_cpu=float(spec["requested_cpu"]),
            requested_memory=float(spec["requested_memory"]),
            current_cpu_utilization=float(spec.get("current_cpu_utilization", 0.25)),
            current_memory_utilization=1.0,
        )

        target_hid = spec.get("assigned_host_id")
        if require_explicit_hosts and not target_hid:
            raise ConfigurationError(
                f"VM '{vm_id}' must specify 'assigned_host_id' for migration/lifecycle operations."
            )

        if target_hid is not None:
            if target_hid not in simulator.cluster.hosts:
                raise ConfigurationError(
                    f"VM '{vm_id}' references unknown assigned_host_id '{target_hid}'."
                )
            host = simulator.cluster.get_host(target_hid)
            if not host.can_allocate(vm):
                raise CapacityExceededError(
                    f"Cannot place VM '{vm_id}' on host '{target_hid}': host state is '{host.state.value}' "
                    "or CPU/RAM capacity would be exceeded.",
                    details={
                        "vm_id": vm_id,
                        "host_id": target_hid,
                        "host_state": host.state.value,
                        "requested_cpu": vm.requested_cpu,
                        "requested_memory": vm.requested_memory,
                    },
                )
            simulator.allocate_vm(vm, target_host_id=target_hid, reason="api_explicit_placement")
        else:
            # Deterministic round-robin with first-fit ACTIVE fallback matching Task 9/10 fairness
            preferred = active_host_ids[idx % len(active_host_ids)]
            placed = simulator.allocate_vm(vm, target_host_id=preferred, reason="api_round_robin")
            if not placed:
                placed = simulator.allocate_vm(vm, target_host_id=None, reason="api_first_fit")
            if not placed:
                raise CapacityExceededError(
                    f"Infeasible cluster capacity: cannot place VM '{vm_id}' "
                    f"(cpu={vm.requested_cpu}, ram_gb={vm.requested_memory} GB) on any ACTIVE host.",
                    details={
                        "vm_id": vm_id,
                        "requested_cpu": vm.requested_cpu,
                        "requested_memory": vm.requested_memory,
                        "active_hosts": len(active_host_ids),
                    },
                )

        vms[vm_id] = vm

    expected_ids = set(vms.keys())
    expected_cpu = sum(v.requested_cpu for v in vms.values())
    expected_ram = sum(v.requested_memory for v in vms.values())
    simulator.verify_vm_conservation(
        expected_vm_ids=expected_ids,
        expected_total_cpu_requested=expected_cpu,
        expected_total_memory_requested=expected_ram,
    )
    return vms


def _serialize_cluster_state(
    cluster: DataCenterCluster,
    vms: dict[str, VirtualMachine],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    hosts_out: list[dict[str, Any]] = []
    for hid in sorted(cluster.hosts.keys()):
        h = cluster.hosts[hid]
        hosts_out.append(
            {
                "host_id": hid,
                "state": h.state.value,
                "vm_count": len(h.allocated_vms),
                "allocated_vm_ids": sorted(h.allocated_vms.keys()),
                "cpu_capacity_cores": round(float(h.cpu_capacity), 4),
                "cpu_overcommit_ratio": round(float(h.cpu_overcommit_ratio), 4),
                "cpu_allocated_vcpu": round(float(h.get_cpu_allocated()), 4),
                "cpu_used_cores": round(
                    float(sum(vm.effective_cpu_demand for vm in h.allocated_vms.values())), 4
                ),
                "cpu_utilization_ratio": round(float(h.get_current_cpu_utilization()), 6),
                "ram_capacity_gb": round(float(h.memory_capacity), 4),
                "ram_used_gb": round(float(h.get_memory_allocated()), 4),
                "ram_utilization_ratio": round(float(h.get_current_memory_utilization()), 6),
                "power_watts": round(float(h.calculate_instantaneous_power()), 4),
            }
        )

    vms_out: list[dict[str, Any]] = []
    for vid in sorted(vms.keys()):
        v = vms[vid]
        assigned = v.assigned_host_id
        host_state = cluster.get_host(assigned).state.value if assigned in cluster.hosts else "UNPLACED"
        vms_out.append(
            {
                "vm_id": vid,
                "host_id": assigned,
                "host_state": host_state,
                "requested_cpu": round(float(v.requested_cpu), 4),
                "requested_memory_gb": round(float(v.requested_memory), 4),
                "current_cpu_utilization": round(float(v.current_cpu_utilization), 6),
                "effective_cpu_demand_cores": round(float(v.effective_cpu_demand), 4),
            }
        )
    return hosts_out, vms_out


def _build_optimizer(
    method: str,
    params: dict[str, Any],
    evaluator: MultiObjectiveEvaluator,
) -> BaseOptimizer:
    upper_thr = float(params.get("upper_threshold", 0.80))
    lower_thr = float(params.get("lower_threshold", 0.20))
    safety_margin = float(params.get("cpu_safety_margin", 0.85))
    safety_param = params.get("safety_parameter")

    if method == "static":
        return StaticAllocationOptimizer()
    if method == "ffd":
        return FFDOptimizer()
    if method == "bfd":
        return BFDOptimizer()
    if method == "threshold":
        return ThresholdConsolidationOptimizer(
            upper_threshold=upper_thr,
            lower_threshold=lower_thr,
        )
    if method == "iqr_mmt":
        return IQRMMTOptimizer(
            safety_parameter=float(safety_param) if safety_param is not None else 1.5,
            lower_threshold=lower_thr,
            evaluator=evaluator,
        )
    if method == "mad_mmt":
        return MADMMTOptimizer(
            safety_parameter=float(safety_param) if safety_param is not None else 2.5,
            lower_threshold=lower_thr,
            evaluator=evaluator,
        )
    if method == "lr_mmt":
        return LRMMTOptimizer(
            safety_parameter=float(safety_param) if safety_param is not None else 1.2,
            lower_threshold=lower_thr,
            evaluator=evaluator,
        )
    if method == "predictive":
        return PredictiveEnergyAwareOptimizer(
            evaluator=evaluator,
            sla_target_headroom=safety_margin,
        )
    if method == "proposed":
        cfg = UncertaintyAnomalyConfig(
            interval_strategy=str(params.get("interval_strategy", "hybrid_anomaly_cqr")),
            cpu_safety_margin=safety_margin,
        )
        return UncertaintyAnomalyOptimizer(config=cfg, evaluator=evaluator)
    raise ConfigurationError(f"Unsupported optimizer method '{method}'.")


def _build_vm_prediction_context(
    service: Phase2Service,
    vm_inputs: list[dict[str, Any]],
    vms: dict[str, VirtualMachine],
    step_index: int,
    use_live_phase2_signals: bool,
) -> tuple[dict[str, Any], dict[str, bool], dict[str, Any]]:
    """Build workload_context using Phase 2 forecast/anomaly models, caller overrides, or fallback."""
    mh_primary: dict[int, dict[str, UnifiedPredictionRecord]] = {1: {}, 3: {}, 6: {}}
    mh_cqr: dict[int, dict[str, UnifiedPredictionRecord]] = {1: {}, 3: {}, 6: {}}
    anom_flags: dict[str, bool] = {}

    live_fc_count = 0
    live_anom_count = 0
    caller_override_count = 0
    fallback_count = 0
    anomaly_detector_note: str | None = None

    for spec in vm_inputs:
        vid = str(spec["vm_id"])
        vm = vms[vid]
        features = spec.get("features")
        override = spec.get("forecast_signal")

        if override is not None:
            caller_override_count += 1
            pred_u = float(override["predicted_cpu_pct"])
            lo_u = (
                float(override["lower_bound_pct"])
                if override.get("lower_bound_pct") is not None
                else pred_u
            )
            hi_u = float(override["upper_bound_pct"])
            lo_u = min(lo_u, hi_u)
            sev = float(override.get("anomaly_severity", 0.0))
            aflag = bool(override.get("anomaly_flag", False))
            adir = str(override.get("anomaly_direction", "normal"))
            anom_flags[vid] = aflag

            for h in (1, 3, 6):
                rec = UnifiedPredictionRecord(
                    cohort_id="api_caller_override",
                    vm_id=vid,
                    timestamp=step_index * 300,
                    step_index=step_index,
                    horizon_steps=h,
                    horizon_minutes=h * 5,
                    predicted_cpu=pred_u,
                    lower_bound=lo_u,
                    upper_bound=hi_u,
                    uncertainty_width=max(0.0, hi_u - lo_u),
                    nominal_coverage=0.90,
                    selected_model="caller_override",
                    calibration_method="caller_override",
                    iforest_score=0.0,
                    rolling_mad_score=0.0,
                    forecast_residual_score=0.0,
                    combined_anomaly_severity=sev,
                    anomaly_flag=aflag,
                    anomaly_direction=adir,
                )
                mh_primary[h][vid] = rec
                mh_cqr[h][vid] = rec
        elif use_live_phase2_signals and features is not None:
            live_fc_count += 1
            anom_sev = 0.0
            anom_flag = False
            anom_dir = "normal"
            iforest_score = 0.0
            try:
                anom_res = service.detect_anomaly(features=features)
                live_anom_count += 1
                anom_sev = float(anom_res["anomaly_severity"])
                anom_flag = bool(anom_res["is_anomaly"])
                anom_dir = str(anom_res["direction"])
                if anom_res["anomaly_score"] is not None:
                    iforest_score = float(anom_res["anomaly_score"])
            except Exception as exc:
                anomaly_detector_note = f"Anomaly detector unavailable during optimize call: {exc}"
            anom_flags[vid] = anom_flag

            for h in (1, 3, 6):
                fc = service.predict_forecast(horizon_steps=h, features=features)
                sc90 = fc["intervals"]["split_conformal_90"]
                cqr90 = fc["intervals"]["cqr_90"]
                sel_name = str(fc["model_info"]["selected_point_model_name"])
                mh_primary[h][vid] = UnifiedPredictionRecord(
                    cohort_id="phase2_live_api",
                    vm_id=vid,
                    timestamp=step_index * 300,
                    step_index=step_index,
                    horizon_steps=h,
                    horizon_minutes=h * 5,
                    predicted_cpu=float(fc["point_forecast_cpu_pct"]),
                    lower_bound=float(sc90["lower_cpu_pct"]),
                    upper_bound=float(sc90["upper_cpu_pct"]),
                    uncertainty_width=float(sc90["width_cpu_pct"]),
                    nominal_coverage=0.90,
                    selected_model=sel_name,
                    calibration_method="split_conformal",
                    iforest_score=iforest_score,
                    rolling_mad_score=float("nan"),
                    forecast_residual_score=float("nan"),
                    combined_anomaly_severity=anom_sev,
                    anomaly_flag=anom_flag,
                    anomaly_direction=anom_dir,
                )
                mh_cqr[h][vid] = UnifiedPredictionRecord(
                    cohort_id="phase2_live_api",
                    vm_id=vid,
                    timestamp=step_index * 300,
                    step_index=step_index,
                    horizon_steps=h,
                    horizon_minutes=h * 5,
                    predicted_cpu=float(cqr90["point_cpu_pct"]),
                    lower_bound=float(cqr90["lower_cpu_pct"]),
                    upper_bound=float(cqr90["upper_cpu_pct"]),
                    uncertainty_width=float(cqr90["width_cpu_pct"]),
                    nominal_coverage=0.90,
                    selected_model=sel_name,
                    calibration_method="cqr",
                    iforest_score=iforest_score,
                    rolling_mad_score=float("nan"),
                    forecast_residual_score=float("nan"),
                    combined_anomaly_severity=anom_sev,
                    anomaly_flag=anom_flag,
                    anomaly_direction=anom_dir,
                )
        else:
            fallback_count += 1
            anom_flags[vid] = False
            # Observe-only VMs are not fabricated into UnifiedPredictionRecord unless signals exist;
            # UncertaintyAnomalyOptimizer uses its built-in observed-CPU + fallback buffer path.
            _ = vm

    workload_context: dict[str, Any] = {}
    if any(mh_primary[h] for h in (1, 3, 6)):
        workload_context["multi_horizon_predictions"] = mh_primary
        workload_context["multi_horizon_cqr_predictions"] = mh_cqr

    sources: list[str] = []
    if live_fc_count:
        sources.append("live_phase2_calibrated_forecasters")
    if caller_override_count:
        sources.append("caller_supplied_forecast_signal")
    if fallback_count:
        sources.append("observed_utilization_fallback")

    ctx_meta: dict[str, Any] = {
        "signal_sources": sources,
        "vms_with_live_phase2_forecasts": live_fc_count,
        "vms_with_live_iforest_anomaly": live_anom_count,
        "vms_with_caller_signal": caller_override_count,
        "vms_using_observed_fallback": fallback_count,
        "anomaly_flagged_vm_count": sum(1 for flag in anom_flags.values() if flag),
    }
    if anomaly_detector_note is not None:
        ctx_meta["anomaly_detector_note"] = anomaly_detector_note

    return workload_context, anom_flags, ctx_meta


def run_phase2_optimization(
    service: Phase2Service,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Execute Phase 2 consolidation optimization using existing Task 8-10 modules & Task 9 safety."""
    method = _normalize_optimizer_method(str(payload.get("method", "proposed")))
    step_index = int(payload.get("step_index", 0))
    time_step_seconds = int(payload.get("time_step_seconds", 300))
    vm_inputs = list(payload["vms"])
    workload_steps: list[dict[str, float]] | None = payload.get("workload_steps")
    use_live = bool(payload.get("use_live_phase2_signals", True))

    cluster, tiers = _build_cluster_hosts_and_tiers(
        host_specs=payload.get("hosts"),
        cluster_cfg=payload.get("cluster"),
    )
    idle_target = HostPowerState(str(payload.get("idle_target_state", "STANDBY")).upper())

    sim = DataCenterSimulator(
        cluster=cluster,
        time_step_seconds=time_step_seconds,
        power_profile=tiers[0].power_profile if len(tiers) == 1 else None,
        cpu_overcommit_ratio=tiers[0].cpu_overcommit_ratio,
        random_seed=42,
    )
    vms = _place_initial_vms(sim, vm_inputs, require_explicit_hosts=False)

    # Validate optional multi-step trajectory IDs before simulating
    if workload_steps is not None:
        for s_idx, step_map in enumerate(workload_steps):
            unknown = sorted(set(step_map.keys()) - set(vms.keys()))
            if unknown:
                raise ConfigurationError(
                    f"workload_steps[{s_idx}] contains unknown VM IDs: {unknown}."
                )

    eval_steps = [step_index] if workload_steps is None else [step_index + i for i in range(len(workload_steps))]
    step_cpu_map = (
        {step_index: {vid: v.current_cpu_utilization for vid, v in vms.items()}}
        if workload_steps is None
        else {step_index + i: {vid: float(workload_steps[i].get(vid, vms[vid].current_cpu_utilization)) for vid in vms} for i in range(len(workload_steps))}
    )
    feasibility = analyze_workload_feasibility(
        window_data={
            "vm_specs": [
                {
                    "vm_id": v.vm_id,
                    "requested_cpu": v.requested_cpu,
                    "requested_memory": v.requested_memory,
                    "initial_cpu_util": v.current_cpu_utilization,
                }
                for v in vms.values()
            ],
            "step_cpu_map": step_cpu_map,
            "eval_steps": eval_steps,
        },
        tiers=tiers,
    )

    cluster_size = cluster.total_hosts
    static_ref_e = max(
        0.01,
        sum(
            h.calculate_instantaneous_power()
            for h in cluster.hosts.values()
            if h.state == HostPowerState.ACTIVE
        )
        * max(1, len(eval_steps))
        * (time_step_seconds / 3600.0)
        / 1000.0,
    )
    evaluator = MultiObjectiveEvaluator(
        weights=MultiObjectiveWeights(),
        references=NormalizationReferences(
            e_ref_kwh=static_ref_e,
            sla_ref_magnitude=1.0,
            migrations_ref=float(max(50, len(vms))),
            transitions_ref=float(max(20, 2 * cluster_size)),
        ),
    )
    optimizer = _build_optimizer(method=method, params=payload, evaluator=evaluator)
    if hasattr(optimizer, "reset_state"):
        optimizer.reset_state()

    safety_margin = float(payload.get("cpu_safety_margin", 0.85))
    mig_mgr = SafeMigrationManager(
        cpu_safety_margin=safety_margin,
        cooldown_steps=2,
        horizon_hours=0.50,
        migration_energy_kwh=sim.migration_energy_kwh,
        enforce_safe_headroom=(method in ("proposed", "predictive")),
        enforce_benefit_gate=(method == "proposed"),
    )
    life_mgr = HostLifecycleManager(
        idle_target_state=idle_target,
        horizon_hours=0.50,
        enforce_benefit_gate=True,
    )

    workload_context, anom_flags, ctx_meta = _build_vm_prediction_context(
        service=service,
        vm_inputs=vm_inputs,
        vms=vms,
        step_index=step_index,
        use_live_phase2_signals=use_live,
    )

    safe_demands: dict[str, float] | None = None
    risk_meta: dict[str, dict[str, Any]] | None = None
    if isinstance(optimizer, UncertaintyAnomalyOptimizer):
        _, safe_demands, risk_meta = optimizer._compute_vm_demands_and_risk(vms, workload_context)

    pred_mode = str(payload.get("predictive_upper_bound_mode", "calibrated_upper"))
    expected_ids = set(vms.keys())
    expected_cpu = sum(v.requested_cpu for v in vms.values())
    expected_ram = sum(v.requested_memory for v in vms.values())

    all_planned_migs: list[dict[str, Any]] = []
    all_planned_trans: list[dict[str, Any]] = []
    exec_times_ms: list[float] = []
    predicted_savings_kwh = 0.0
    sla_tracker: SLAMetricsTracker | None = (
        SLAMetricsTracker(assumptions=PDMAssumptions(time_step_seconds=float(time_step_seconds)))
        if workload_steps is not None
        else None
    )

    for idx_step, cur_step in enumerate(eval_steps):
        if workload_steps is not None:
            sim.update_vm_loads(step_cpu_map[cur_step])

        step_ctx = dict(workload_context)
        if isinstance(optimizer, PredictiveEnergyAwareOptimizer):
            h1_recs = step_ctx.get("multi_horizon_predictions", {}).get(1, {})
            if h1_recs:
                pb_ctx = build_predictive_baseline_context(
                    h1_records=h1_recs,
                    vms=vms,
                    upper_bound_mode=pred_mode,
                    expected_step_index=step_index if idx_step == 0 else None,
                )
                step_ctx.update(pb_ctx)
                ctx_meta["predictive_baseline_calibrated"] = pb_ctx["predictive_baseline_calibrated"]
                ctx_meta["predictive_upper_bound_mode"] = pb_ctx["predictive_upper_bound_mode"]
            else:
                ctx_meta["predictive_baseline_calibrated"] = False

        plan = optimizer.optimize_step(
            cluster=sim.cluster,
            step_index=cur_step,
            vms=vms,
            workload_context=step_ctx,
        )
        exec_times_ms.append(float(plan.execution_time_ms))
        predicted_savings_kwh += float(plan.predicted_energy_savings_kwh)

        for m in plan.migrations:
            all_planned_migs.append(
                {
                    "step_index": cur_step,
                    "vm_id": m.vm_id,
                    "source_host_id": m.source_host_id,
                    "target_host_id": m.target_host_id,
                    "reason": m.reason,
                }
            )
        for t in plan.transitions:
            all_planned_trans.append(
                {
                    "step_index": cur_step,
                    "host_id": t.host_id,
                    "target_state": t.target_state.value,
                    "reason": t.reason,
                }
            )

        prev_non_empty = {
            h.host_id
            for h in sim.cluster.hosts.values()
            if h.state == HostPowerState.ACTIVE and len(h.allocated_vms) > 0
        }
        life_mgr.execute_wakeups(sim, list(plan.transitions), cur_step)
        mig_events = mig_mgr.execute_plan_migrations(
            simulator=sim,
            migrations=list(plan.migrations),
            step_index=cur_step,
            safe_demands=safe_demands if isinstance(optimizer, UncertaintyAnomalyOptimizer) else None,
            risk_meta=risk_meta if isinstance(optimizer, UncertaintyAnomalyOptimizer) else None,
            expected_vm_ids=expected_ids,
            expected_total_cpu=expected_cpu,
            expected_total_ram=expected_ram,
            predicted_plan_savings_kwh=(
                plan.predicted_energy_savings_kwh
                if isinstance(optimizer, UncertaintyAnomalyOptimizer)
                else None
            ),
        )
        evacuated = {
            hid for hid in prev_non_empty if len(sim.cluster.get_host(hid).allocated_vms) == 0
        }
        life_mgr.execute_powerdowns(sim, list(plan.transitions), cur_step, evacuated_host_ids=evacuated)
        sim.verify_vm_conservation(
            expected_vm_ids=expected_ids,
            expected_total_cpu_requested=expected_cpu,
            expected_total_memory_requested=expected_ram,
        )

        if sla_tracker is not None:
            active_now = {
                h.host_id
                for h in sim.cluster.hosts.values()
                if h.state == HostPowerState.ACTIVE
            }
            host_anom = {
                hid: any(anom_flags.get(vid, False) for vid in sim.cluster.get_host(hid).allocated_vms)
                for hid in active_now
            }
            realized_next = (
                step_cpu_map[eval_steps[idx_step + 1]]
                if idx_step + 1 < len(eval_steps)
                else step_cpu_map[cur_step]
            )
            sim.step(vm_load_updates=realized_next)
            sla_tracker.record_step(
                cluster=sim.cluster,
                vms=vms,
                migrated_vm_ids=[e.vm_id for e in mig_events if e.status == "executed"],
                host_anomaly_flags=host_anom,
                active_host_ids_for_step=active_now,
            )

    hosts_out, vms_out = _serialize_cluster_state(sim.cluster, vms)
    active_count = sum(1 for h in sim.cluster.hosts.values() if h.state == HostPowerState.ACTIVE)
    inactive_count = sum(
        1 for h in sim.cluster.hosts.values() if h.state != HostPowerState.ACTIVE
    )
    inst_watts = sum(h.calculate_instantaneous_power() for h in sim.cluster.hosts.values())
    startups, shutdowns = _count_host_startups_and_shutdowns(sim.cluster)

    metrics: dict[str, Any] = {
        "evaluation_mode": "multi_step_simulation" if workload_steps is not None else "single_step_plan",
        "steps_evaluated": len(eval_steps),
        "total_hosts": sim.cluster.total_hosts,
        "active_hosts_after": active_count,
        "inactive_or_transitioning_hosts_after": inactive_count,
        "instantaneous_power_watts_after": round(float(inst_watts), 4),
        "cumulative_energy_kwh": round(float(sim.cumulative_energy_kwh), 6),
        "running_energy_kwh": round(float(sim.cumulative_running_energy_kwh), 6),
        "migration_energy_kwh": round(float(sim.cumulative_migration_energy_kwh), 6),
        "transition_energy_kwh": round(float(sim.cumulative_transition_energy_kwh), 6),
        "predicted_energy_savings_kwh": round(float(predicted_savings_kwh), 6),
        "successful_migrations": mig_mgr.executed_count,
        "rejected_migrations": mig_mgr.rejected_count,
        "host_startups": startups,
        "host_shutdowns": shutdowns,
        "mean_execution_time_ms": round(float(np.mean(exec_times_ms)), 4) if exec_times_ms else 0.0,
        "invariants": {
            "vm_conservation_verified": True,
            "zero_vms_on_inactive_hosts": all(
                not (h.state != HostPowerState.ACTIVE and h.allocated_vms)
                for h in sim.cluster.hosts.values()
            ),
            "cpu_capacity_respected": all(
                h.get_cpu_allocated() <= h.cpu_capacity * max(1.0, h.cpu_overcommit_ratio) + 1e-6
                for h in sim.cluster.hosts.values()
            ),
            "ram_capacity_respected": all(
                h.get_memory_allocated() <= h.memory_capacity + 1e-6
                for h in sim.cluster.hosts.values()
            ),
        },
    }
    if workload_steps is not None and len(sim.history) > 0:
        df_hist = sim.get_metrics_dataframe()
        total_e = float(sim.cumulative_energy_kwh)
        metrics["scalarized_fitness"] = round(
            float(
                evaluator.calculate_scalarized_fitness(
                    total_energy_kwh=total_e,
                    sla_violation_magnitude=float(
                        df_hist["cpu_sla_violation_magnitude"].sum()
                        + df_hist["ram_sla_violation_magnitude"].sum()
                    ),
                    migration_count=mig_mgr.executed_count,
                    transition_count=int(sim.total_transitions_count),
                    active_hosts=float(df_hist["active_hosts"].mean()),
                    total_hosts=sim.cluster.total_hosts,
                )
            ),
            6,
        )

    sla_result = (
        sla_tracker.compute(total_energy_kwh=float(sim.cumulative_energy_kwh))
        if sla_tracker is not None
        else None
    )

    return {
        "method": method,
        "optimizer_name": optimizer.name,
        "simulation_only": True,
        "physical_servers_modified": False,
        "is_modeled_estimate": True,
        "is_measured_energy": False,
        "feasibility_summary": feasibility,
        "recommendations": {
            "planned_migrations": all_planned_migs,
            "planned_transitions": all_planned_trans,
            "migration_events": [e.to_dict() for e in mig_mgr.events],
            "lifecycle_events": [e.to_dict() for e in life_mgr.events],
        },
        "cluster_state": {
            "hosts": hosts_out,
            "vm_placements": vms_out,
        },
        "metrics": metrics,
        "sla_metrics": sla_result,
        "forecast_and_anomaly_context": ctx_meta,
        "disclaimers": {
            "energy_disclaimer": (
                "All power (W) and energy (kWh) figures are modeled estimates derived from "
                "SPECpower_ssj2008 profiles and configurable simulation assumptions, not measured "
                "physical data-center energy consumption."
            ),
            "comparative_disclaimer": (
                "No optimizer is universally superior across all hardware regimes, constraints, or "
                "workload objectives; results reflect simulated behavior under the configured inputs."
            ),
        },
    }


def execute_phase2_safe_migration(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute proposed VM migrations and host power-state transitions through Task 9 safety guards."""
    step_index = int(payload.get("step_index", 10))
    time_step_seconds = int(payload.get("time_step_seconds", 300))
    idle_target = HostPowerState(str(payload.get("idle_target_state", "STANDBY")).upper())
    safety_margin = float(payload.get("cpu_safety_margin", 0.85))
    cooldown_steps = int(payload.get("cooldown_steps", 2))

    cluster, tiers = _build_cluster_hosts_and_tiers(
        host_specs=payload["hosts"],
        cluster_cfg=None,
    )
    sim = DataCenterSimulator(
        cluster=cluster,
        time_step_seconds=time_step_seconds,
        power_profile=tiers[0].power_profile if len(tiers) == 1 else None,
        cpu_overcommit_ratio=tiers[0].cpu_overcommit_ratio,
        random_seed=42,
    )
    vms = _place_initial_vms(sim, list(payload["vms"]), require_explicit_hosts=True)

    last_mig_step_raw = payload.get("last_migrated_step", {})
    for vid, st in last_mig_step_raw.items():
        if isinstance(st, bool) or int(st) > step_index:
            raise ConfigurationError(
                f"Invalid last_migrated_step[{vid!r}]={st} for current step_index={step_index}."
            )

    safe_demands_raw = payload.get("safe_demands")
    safe_demands: dict[str, float] | None = None
    if safe_demands_raw is not None:
        safe_demands = {}
        for vid, val in safe_demands_raw.items():
            fval = float(val)
            if isinstance(val, bool) or not math.isfinite(fval) or fval < 0.0:
                raise ConfigurationError(f"safe_demands[{vid!r}] must be finite >= 0, got {val!r}.")
            safe_demands[str(vid)] = fval

    invalid_forecast_vms = {str(v) for v in payload.get("invalid_forecast_vms", [])}

    # Task 9 safety managers run unconditionally with strict gates enabled (no bypass)
    mig_mgr = SafeMigrationManager(
        cpu_safety_margin=safety_margin,
        cooldown_steps=cooldown_steps,
        horizon_hours=0.50,
        migration_energy_kwh=sim.migration_energy_kwh,
        enforce_safe_headroom=True,
        enforce_benefit_gate=True,
    )
    for vid, st in last_mig_step_raw.items():
        mig_mgr._last_migrated_step[str(vid)] = int(st)

    life_mgr = HostLifecycleManager(
        idle_target_state=idle_target,
        horizon_hours=0.50,
        enforce_benefit_gate=True,
    )

    migrations = [
        MigrationAction(
            vm_id=str(m["vm_id"]),
            source_host_id=str(m["source_host_id"]),
            target_host_id=str(m["target_host_id"]),
            reason=str(m.get("reason", "consolidation")),
        )
        for m in payload.get("migrations", [])
    ]
    transitions = [
        HostTransitionAction(
            host_id=str(t["host_id"]),
            target_state=HostPowerState(str(t["target_state"]).upper()),
            reason=str(t.get("reason", "lifecycle_transition")),
        )
        for t in payload.get("transitions", [])
    ]

    expected_ids = set(vms.keys())
    expected_cpu = sum(v.requested_cpu for v in vms.values())
    expected_ram = sum(v.requested_memory for v in vms.values())
    previously_non_empty = {
        h.host_id
        for h in sim.cluster.hosts.values()
        if h.state == HostPowerState.ACTIVE and len(h.allocated_vms) > 0
    }

    wake_events = life_mgr.execute_wakeups(sim, transitions, step_index)
    mig_events = mig_mgr.execute_plan_migrations(
        simulator=sim,
        migrations=migrations,
        step_index=step_index,
        safe_demands=safe_demands,
        invalid_forecast_vms=invalid_forecast_vms,
        expected_vm_ids=expected_ids,
        expected_total_cpu=expected_cpu,
        expected_total_ram=expected_ram,
        predicted_plan_savings_kwh=None,
    )
    evacuated = {
        hid for hid in previously_non_empty if len(sim.cluster.get_host(hid).allocated_vms) == 0
    }
    down_events = life_mgr.execute_powerdowns(
        sim, transitions, step_index, evacuated_host_ids=evacuated
    )

    sim.verify_vm_conservation(
        expected_vm_ids=expected_ids,
        expected_total_cpu_requested=expected_cpu,
        expected_total_memory_requested=expected_ram,
    )
    hosts_out, vms_out = _serialize_cluster_state(sim.cluster, vms)

    return {
        "simulation_only": True,
        "physical_servers_modified": False,
        "execution_notice": (
            "All migration validations, rollback checks, and host power-state transitions ran "
            "inside DataCenterSimulator only; no physical servers or live hypervisor VMs were moved or shut down."
        ),
        "step_index": step_index,
        "safety_mechanisms_enforced": [
            "source_and_target_host_state_verification",
            "cpu_and_ram_hard_capacity_constraints",
            "safe_headroom_margin",
            "anti_ping_pong_cooldown",
            "invalid_forecast_rejection",
            "per_migration_energy_benefit_gate",
            "atomic_rollback_and_vm_conservation",
            "empty_host_only_powerdown_and_transition_benefit_gate",
        ],
        "migration_statistics": mig_mgr.get_statistics(),
        "lifecycle_statistics": life_mgr.get_statistics(),
        "migration_events": [e.to_dict() for e in mig_events],
        "lifecycle_events": [e.to_dict() for e in (wake_events + down_events)],
        "energy_accounting": {
            "migration_energy_kwh": round(float(sim.cumulative_migration_energy_kwh), 6),
            "transition_energy_kwh": round(float(sim.cumulative_transition_energy_kwh), 6),
            "total_overhead_kwh": round(
                float(sim.cumulative_migration_energy_kwh + sim.cumulative_transition_energy_kwh), 6
            ),
            "is_measured_energy": False,
        },
        "invariants": {
            "vm_conservation_verified": True,
            "zero_vms_on_inactive_hosts": all(
                not (h.state != HostPowerState.ACTIVE and h.allocated_vms)
                for h in sim.cluster.hosts.values()
            ),
            "cpu_capacity_respected": all(
                h.get_cpu_allocated() <= h.cpu_capacity * max(1.0, h.cpu_overcommit_ratio) + 1e-6
                for h in sim.cluster.hosts.values()
            ),
            "ram_capacity_respected": all(
                h.get_memory_allocated() <= h.memory_capacity + 1e-6
                for h in sim.cluster.hosts.values()
            ),
        },
        "hosts": hosts_out,
        "vm_placements": vms_out,
    }


def evaluate_phase2_sla_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    """Evaluate realized multi-step telemetry strictly using SLAMetricsTracker."""
    try:
        assumptions = PDMAssumptions(
            beta_mig=float(payload.get("beta_mig", 0.10)),
            migration_duration_sec=float(payload.get("migration_duration_sec", 30.0)),
            time_step_seconds=float(payload.get("time_step_seconds", 300.0)),
            beta_mig_sensitivity_grid=tuple(
                float(b) for b in payload.get("beta_mig_sensitivity_grid", [0.05, 0.10, 0.15])
            ),
        )
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc
    tracker = SLAMetricsTracker(assumptions=assumptions)

    for step_idx, step in enumerate(payload["steps"]):
        cluster, _ = _build_cluster_hosts_and_tiers(host_specs=step["hosts"], cluster_cfg=None)
        vms: dict[str, VirtualMachine] = {}
        seen_vms: set[str] = set()
        for vspec in step["vms"]:
            vid = str(vspec["vm_id"])
            if vid in seen_vms:
                raise ConfigurationError(f"Duplicate vm_id '{vid}' in SLA step {step_idx}.")
            seen_vms.add(vid)
            hid = str(vspec["host_id"])
            if hid not in cluster.hosts:
                raise ConfigurationError(
                    f"SLA step {step_idx}: VM '{vid}' references unknown host_id '{hid}'."
                )
            vm = VirtualMachine(
                vm_id=vid,
                requested_cpu=float(vspec["requested_cpu"]),
                requested_memory=float(vspec["requested_memory"]),
                current_cpu_utilization=float(vspec["realized_cpu_utilization"]),
                current_memory_utilization=1.0,
            )
            host = cluster.get_host(hid)
            if host.state != HostPowerState.ACTIVE:
                raise InvariantViolationError(
                    f"SLA step {step_idx}: VM '{vid}' placed on inactive host '{hid}' ({host.state.value})."
                )
            host.allocate_vm(vm)
            vms[vid] = vm

        migrated_ids = [str(m) for m in step.get("migrated_vm_ids", [])]
        unknown_mig = sorted(set(migrated_ids) - set(vms.keys()))
        if unknown_mig:
            raise ConfigurationError(
                f"SLA step {step_idx}: migrated_vm_ids references unknown VMs {unknown_mig}."
            )
        anom_flags = {str(k): bool(v) for k, v in step.get("host_anomaly_flags", {}).items()}
        active_ids = {
            hid for hid, h in cluster.hosts.items() if h.state == HostPowerState.ACTIVE
        }
        tracker.record_step(
            cluster=cluster,
            vms=vms,
            migrated_vm_ids=migrated_ids,
            host_anomaly_flags=anom_flags,
            active_host_ids_for_step=active_ids,
        )

    computed = tracker.compute(total_energy_kwh=float(payload["total_energy_kwh"]))
    return {
        "is_simulation_evaluation": True,
        "formulation": computed["provenance"]["formulation"],
        "steps_recorded": computed["steps_recorded"],
        "measured_simulation_outcomes": {
            "slatah_ratio": computed["slatah_ratio"],
            "slatah_pct": computed["slatah_pct"],
            "cpu_overload_duration_sec": computed["cpu_overload_duration_sec"],
            "total_active_host_seconds": computed["total_active_host_seconds"],
            "active_host_time_overloaded_pct": computed["active_host_time_overloaded_pct"],
            "active_hosts_evaluated": computed["active_hosts_evaluated"],
            "overload_host_steps": computed["overload_host_steps"],
            "p95_host_cpu_utilization_pct": computed["p95_host_cpu_utilization_pct"],
            "p99_host_cpu_utilization_pct": computed["p99_host_cpu_utilization_pct"],
            "p95_positive_cpu_overload_excess_pct": computed["p95_positive_cpu_overload_excess_pct"],
            "p99_positive_cpu_overload_excess_pct": computed["p99_positive_cpu_overload_excess_pct"],
            "normal_vs_anomaly": computed["normal_vs_anomaly"],
        },
        "assumption_dependent_and_derived_metrics": {
            "pdm_ratio": computed["pdm_ratio"],
            "pdm_pct": computed["pdm_pct"],
            "slav_ratio": computed["slav_ratio"],
            "slav_pct": computed["slav_pct"],
            "esv_kwh": computed["esv_kwh"],
            "pdm_sensitivity": computed["pdm_sensitivity"],
            "migrations_recorded_for_pdm": computed["migrations_recorded_for_pdm"],
            "vms_with_positive_demand": computed["vms_with_positive_demand"],
        },
        "assumptions": computed["assumptions"],
        "provenance": computed["provenance"],
    }


def _raise_if_host_transition_error(exc: Exception) -> None:
    if isinstance(exc, HostStateTransitionError):
        raise ConfigurationError(str(exc), details=exc.details) from exc
    raise exc
