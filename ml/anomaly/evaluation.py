"""Evaluation, Cross-Detector Consistency & Isolated Synthetic Sensitivity Harness.

Scientific integrity principles:
- Azure 2019 CPU traces do NOT contain verified ground-truth anomaly labels.
- Real-world evaluation therefore NEVER fabricates labels or reports fake accuracy,
  precision, recall, or F1; instead it measures score distributions, detection rates
  vs nominal calibration tail rates, temporal burst dynamics, surge/drop ratios,
  cross-detector agreement (Jaccard & Spearman), and runtime efficiency.
- Controlled synthetic perturbation sensitivity tests operate strictly on isolated
  in-memory copies without altering raw or processed datasets, and are explicitly
  segregated as `synthetic_sensitivity_validation`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ml.anomaly.base import BaseAnomalyDetector
from ml.preprocessing.azure_2019_features import extract_azure_2019_features


def summarize_detector_split(
    scored_df: pd.DataFrame,
    split_name: str,
    target_tail_rate: float = 0.05,
) -> dict[str, Any]:
    """Compute unlabeled real-world anomaly score statistics & temporal dynamics for one split."""
    sub = scored_df[scored_df["split"] == split_name]
    total_rows = int(len(sub))
    if total_rows == 0:
        return {"split": split_name, "total_rows": 0}

    scores = sub["anomaly_score"].to_numpy(dtype=np.float64)
    finite_mask = np.isfinite(scores)
    valid = sub.loc[finite_mask]
    valid_scores = scores[finite_mask]
    n_valid = int(len(valid_scores))

    if n_valid == 0:
        return {
            "split": split_name,
            "total_rows": total_rows,
            "valid_scored_rows": 0,
            "insufficient_history_rows": total_rows,
        }

    flagged = valid["is_anomaly"].to_numpy(dtype=bool)
    n_flagged = int(flagged.sum())
    det_rate_pct = 100.0 * n_flagged / n_valid
    nominal_pct = 100.0 * target_tail_rate

    # Surge vs drop breakdown among flagged anomalies
    flagged_df = valid[valid["is_anomaly"]]
    surge_cnt = int((flagged_df["direction"] == "surge").sum())
    drop_cnt = int((flagged_df["direction"] == "drop").sum())

    # Per-timestamp anomaly rate timeline
    ts_group = valid.groupby("step_index").agg(
        timestamp=("timestamp", "first"),
        n_vms=("vm_id", "count"),
        n_anomalies=("is_anomaly", "sum"),
        mean_score=("anomaly_score", "mean"),
        mean_severity=("anomaly_severity", "mean"),
        mean_cpu=("avg_cpu", "mean"),
    )
    ts_group["anomaly_rate_pct"] = 100.0 * ts_group["n_anomalies"] / ts_group["n_vms"].clip(lower=1)
    peak_idx = int(ts_group["anomaly_rate_pct"].idxmax())
    peak_row = ts_group.loc[peak_idx]

    # Per-VM anomaly burden (how concentrated vs spread anomalies are across VMs)
    vm_flags = valid.groupby("vm_id")["is_anomaly"].sum()
    vms_with_ge_1 = int((vm_flags >= 1).sum())
    total_vms = int(valid["vm_id"].nunique())

    # Histogram bins (20 quantile-clipped bins up to p99.5 for clean visualization)
    upper_hist = float(np.percentile(valid_scores, 99.5))
    lower_hist = float(np.min(valid_scores))
    if upper_hist <= lower_hist:
        upper_hist = lower_hist + 1.0
    hist_counts, hist_edges = np.histogram(
        np.clip(valid_scores, lower_hist, upper_hist), bins=20, range=(lower_hist, upper_hist)
    )

    return {
        "split": split_name,
        "total_rows": total_rows,
        "valid_scored_rows": n_valid,
        "insufficient_history_rows": total_rows - n_valid,
        "scored_coverage_pct": round(100.0 * n_valid / total_rows, 2),
        "threshold": float(valid["threshold"].iloc[0]),
        "flagged_count": n_flagged,
        "detection_rate_pct": round(det_rate_pct, 3),
        "nominal_tail_rate_pct": round(nominal_pct, 3),
        "rate_drift_vs_nominal_pct": round(det_rate_pct - nominal_pct, 3),
        "flagged_surge_count": surge_cnt,
        "flagged_drop_count": drop_cnt,
        "flagged_surge_share_pct": round(100.0 * surge_cnt / max(n_flagged, 1), 2),
        "unique_vms_scored": total_vms,
        "vms_with_at_least_one_anomaly": vms_with_ge_1,
        "pct_vms_affected": round(100.0 * vms_with_ge_1 / max(total_vms, 1), 2),
        "score_distribution": {
            "mean": round(float(np.mean(valid_scores)), 6),
            "std": round(float(np.std(valid_scores)), 6),
            "min": round(float(np.min(valid_scores)), 6),
            "median": round(float(np.median(valid_scores)), 6),
            "p75": round(float(np.percentile(valid_scores, 75)), 6),
            "p90": round(float(np.percentile(valid_scores, 90)), 6),
            "p95": round(float(np.percentile(valid_scores, 95)), 6),
            "p99": round(float(np.percentile(valid_scores, 99)), 6),
            "max": round(float(np.max(valid_scores)), 6),
        },
        "severity_distribution": {
            "mean": round(float(valid["anomaly_severity"].mean()), 6),
            "p95": round(float(valid["anomaly_severity"].quantile(0.95)), 6),
            "mean_when_flagged": round(float(flagged_df["anomaly_severity"].mean()), 6)
            if n_flagged > 0
            else 0.0,
        },
        "temporal_behavior": {
            "distinct_timestamps": int(len(ts_group)),
            "per_ts_rate_mean_pct": round(float(ts_group["anomaly_rate_pct"].mean()), 3),
            "per_ts_rate_std_pct": round(float(ts_group["anomaly_rate_pct"].std(ddof=0)), 3),
            "per_ts_rate_max_pct": round(float(peak_row["anomaly_rate_pct"]), 3),
            "peak_step_index": peak_idx,
            "peak_timestamp_sec": int(peak_row["timestamp"]),
        },
        "score_histogram": {
            "bin_edges": [round(float(x), 6) for x in hist_edges],
            "counts": [int(c) for c in hist_counts],
        },
        "timeline_records": [
            {
                "step_index": int(step_i),
                "timestamp": int(r.timestamp),
                "n_vms": int(r.n_vms),
                "n_anomalies": int(r.n_anomalies),
                "anomaly_rate_pct": round(float(r.anomaly_rate_pct), 3),
                "mean_score": round(float(r.mean_score), 5),
                "mean_severity": round(float(r.mean_severity), 5),
                "mean_cpu": round(float(r.mean_cpu), 3),
            }
            for step_i, r in ts_group.iterrows()
        ],
    }


def compute_cross_detector_agreement(
    scored_by_detector: dict[str, pd.DataFrame],
    split_name: str = "test",
) -> dict[str, Any]:
    """Compute pairwise Jaccard flag overlap, Spearman rank correlation, and consensus rates."""
    names = sorted(scored_by_detector.keys())
    if len(names) < 2:
        return {"detectors": names, "pairwise": {}, "consensus": {}}

    merged: pd.DataFrame | None = None
    for name in names:
        sub = scored_by_detector[name]
        sub = sub[sub["split"] == split_name][
            ["vm_id", "step_index", "anomaly_score", "is_anomaly"]
        ].rename(
            columns={
                "anomaly_score": f"score_{name}",
                "is_anomaly": f"flag_{name}",
            }
        )
        merged = sub if merged is None else merged.merge(sub, on=["vm_id", "step_index"], how="inner")

    assert merged is not None
    # Restrict to rows where all detectors produced finite scores for fair agreement comparison
    finite_all = np.ones(len(merged), dtype=bool)
    for name in names:
        finite_all &= np.isfinite(merged[f"score_{name}"].to_numpy(dtype=np.float64))
    common = merged.loc[finite_all].reset_index(drop=True)

    pairwise: dict[str, dict[str, Any]] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            n1, n2 = names[i], names[j]
            f1 = common[f"flag_{n1}"].to_numpy(dtype=bool)
            f2 = common[f"flag_{n2}"].to_numpy(dtype=bool)
            inter = int(np.sum(f1 & f2))
            union = int(np.sum(f1 | f2))
            jacc = inter / union if union > 0 else 0.0
            rho_res = spearmanr(common[f"score_{n1}"], common[f"score_{n2}"])
            rho = float(rho_res.statistic) if np.isfinite(rho_res.statistic) else 0.0
            pairwise[f"{n1}__vs__{n2}"] = {
                "common_rows": int(len(common)),
                "both_flagged": inter,
                "either_flagged": union,
                "jaccard_overlap": round(jacc, 4),
                "spearman_score_corr": round(rho, 4),
            }

    vote_sum = sum(common[f"flag_{n}"].astype(int) for n in names)
    n_common = max(len(common), 1)
    consensus = {
        "common_scored_rows": int(len(common)),
        "ge_1_detector_flagged_count": int((vote_sum >= 1).sum()),
        "ge_1_detector_flagged_pct": round(100.0 * float((vote_sum >= 1).mean()), 3),
        "ge_2_detectors_consensus_count": int((vote_sum >= 2).sum()),
        "ge_2_detectors_consensus_pct": round(100.0 * float((vote_sum >= 2).mean()), 3),
        "all_3_detectors_unanimous_count": int((vote_sum >= len(names)).sum()),
        "all_3_detectors_unanimous_pct": round(
            100.0 * float((vote_sum >= len(names)).sum()) / n_common, 3
        ),
    }
    return {"split": split_name, "detectors": names, "pairwise": pairwise, "consensus": consensus}


def run_synthetic_perturbation_sensitivity(
    base_df: pd.DataFrame,
    detectors: dict[str, BaseAnomalyDetector],
    eval_step_min: int,
    eval_step_max: int,
    random_seed: int = 42,
    events_per_archetype: int = 40,
) -> dict[str, Any]:
    """Run controlled synthetic perturbation sensitivity tests strictly on an in-memory copy.

    NEVER modifies raw or processed datasets and NEVER refits detectors on perturbed data.
    Clearly segregated from real-world unlabeled evaluation.
    """
    rng = np.random.RandomState(random_seed)
    # Keep a lookback buffer of 20 steps before eval_step_min so causal rolling/lag features work cleanly
    buf_min = max(0, eval_step_min - 20)
    work_raw = base_df[
        (base_df["step_index"] >= buf_min) & (base_df["step_index"] <= eval_step_max)
    ][["timestamp", "vm_id", "min_cpu", "max_cpu", "avg_cpu", "step_index"]].copy()
    work_raw = work_raw.sort_values(["vm_id", "step_index"]).reset_index(drop=True)

    # Identify eligible clean anchor rows strictly inside [eval_step_min + 2, eval_step_max - 4]
    inner_mask = (work_raw["step_index"] >= eval_step_min + 2) & (
        work_raw["step_index"] <= eval_step_max - 4
    )
    inner_indices = work_raw.index[inner_mask].to_numpy()
    if len(inner_indices) < 20:
        raise ValueError("Insufficient rows in evaluation slice for synthetic sensitivity harness.")

    # Baseline clean scores (using strictly untouched in-memory copy)
    clean_featured = extract_azure_2019_features(work_raw)
    clean_eval = clean_featured[
        (clean_featured["step_index"] >= eval_step_min)
        & (clean_featured["step_index"] <= eval_step_max)
    ]

    archetypes = {
        "point_spike_plus25": {"delta": +25.0, "duration": 1, "min_base_cpu": 0.0, "max_base_cpu": 70.0},
        "point_spike_plus50": {"delta": +50.0, "duration": 1, "min_base_cpu": 0.0, "max_base_cpu": 48.0},
        "sustained_shift_plus30_4steps": {
            "delta": +30.0,
            "duration": 4,
            "min_base_cpu": 0.0,
            "max_base_cpu": 65.0,
        },
        "sudden_drop_minus35": {"delta": -35.0, "duration": 1, "min_base_cpu": 40.0, "max_base_cpu": 100.0},
    }

    results: dict[str, Any] = {
        "disclaimer": (
            "SYNTHETIC PERTURBATION SENSITIVITY HARNESS ONLY — injected into an isolated in-memory "
            "copy without altering original datasets. Measures detector sensitivity to controlled "
            "spikes/shifts/drops; NOT real-world ground-truth Azure anomaly accuracy."
        ),
        "eval_step_range": [int(eval_step_min), int(eval_step_max)],
        "archetypes": {},
    }

    for arch_name, spec in archetypes.items():
        perturbed = work_raw.copy()
        cand_mask = (
            inner_mask
            & (work_raw["avg_cpu"] >= spec["min_base_cpu"])
            & (work_raw["avg_cpu"] <= spec["max_base_cpu"])
        )
        cand_rows = work_raw.loc[cand_mask]
        # Pick distinct VMs where possible so perturbations do not interfere with each other
        unique_cand_vms = sorted(cand_rows["vm_id"].unique().tolist())
        n_pick = min(events_per_archetype, len(unique_cand_vms))
        if n_pick == 0:
            results["archetypes"][arch_name] = {"injected_events": 0, "skipped_reason": "no_eligible_vms"}
            continue

        chosen_vms = rng.choice(unique_cand_vms, size=n_pick, replace=False)
        injected_keys: set[tuple[str, int]] = set()
        onset_keys: set[tuple[str, int]] = set()

        for vm in chosen_vms:
            vm_cands = cand_rows[cand_rows["vm_id"] == vm]["step_index"].to_numpy()
            if len(vm_cands) == 0:
                continue
            start_step = int(rng.choice(vm_cands))
            onset_keys.add((str(vm), start_step))
            for offset in range(int(spec["duration"])):
                s_target = start_step + offset
                m_row = (perturbed["vm_id"] == vm) & (perturbed["step_index"] == s_target)
                if m_row.any():
                    new_avg = np.clip(perturbed.loc[m_row, "avg_cpu"] + spec["delta"], 0.0, 100.0)
                    new_min = np.clip(perturbed.loc[m_row, "min_cpu"] + spec["delta"], 0.0, new_avg)
                    new_max = np.clip(perturbed.loc[m_row, "max_cpu"] + spec["delta"], new_avg, 100.0)
                    perturbed.loc[m_row, "avg_cpu"] = new_avg
                    perturbed.loc[m_row, "min_cpu"] = new_min
                    perturbed.loc[m_row, "max_cpu"] = new_max
                    injected_keys.add((str(vm), s_target))

        # Recompute strictly causal features on the perturbed in-memory copy
        pert_featured = extract_azure_2019_features(perturbed)
        pert_eval = pert_featured[
            (pert_featured["step_index"] >= eval_step_min)
            & (pert_featured["step_index"] <= eval_step_max)
        ]

        det_metrics: dict[str, Any] = {}
        for det_name, det in detectors.items():
            # Score full perturbed slice (including lookback buffer) so rolling/residual causal history is valid
            scored_clean_full = det.score_dataframe(clean_featured)
            scored_pert_full = det.score_dataframe(pert_featured)

            sc_clean = scored_clean_full[
                (scored_clean_full["step_index"] >= eval_step_min)
                & (scored_clean_full["step_index"] <= eval_step_max)
            ]
            sc_pert = scored_pert_full[
                (scored_pert_full["step_index"] >= eval_step_min)
                & (scored_pert_full["step_index"] <= eval_step_max)
            ]

            key_series = list(zip(sc_pert["vm_id"].astype(str), sc_pert["step_index"].astype(int), strict=True))
            is_onset = np.array([k in onset_keys for k in key_series], dtype=bool)
            is_any_inj = np.array([k in injected_keys for k in key_series], dtype=bool)

            onset_sub = sc_pert.loc[is_onset]
            onset_valid = onset_sub[np.isfinite(onset_sub["anomaly_score"])]
            all_inj_sub = sc_pert.loc[is_any_inj]
            all_inj_valid = all_inj_sub[np.isfinite(all_inj_sub["anomaly_score"])]

            clean_valid_scores = sc_clean.loc[np.isfinite(sc_clean["anomaly_score"]), "anomaly_score"]
            baseline_mean = float(clean_valid_scores.mean()) if len(clean_valid_scores) > 0 else 1e-6
            baseline_std = float(clean_valid_scores.std(ddof=0)) if len(clean_valid_scores) > 1 else 1e-6

            onset_det_rate = (
                100.0 * float(onset_valid["is_anomaly"].mean()) if len(onset_valid) > 0 else 0.0
            )
            all_step_det_rate = (
                100.0 * float(all_inj_valid["is_anomaly"].mean()) if len(all_inj_valid) > 0 else 0.0
            )
            onset_mean_score = float(onset_valid["anomaly_score"].mean()) if len(onset_valid) > 0 else 0.0
            score_lift = onset_mean_score / max(abs(baseline_mean), 1e-6)
            effect_size_z = (onset_mean_score - baseline_mean) / max(baseline_std, 1e-6)

            det_metrics[det_name] = {
                "onset_events_evaluated": int(len(onset_valid)),
                "onset_detection_sensitivity_pct": round(onset_det_rate, 2),
                "all_perturbed_steps_evaluated": int(len(all_inj_valid)),
                "all_perturbed_steps_detection_pct": round(all_step_det_rate, 2),
                "onset_mean_score": round(onset_mean_score, 4),
                "clean_baseline_mean_score": round(baseline_mean, 4),
                "score_lift_ratio": round(score_lift, 2),
                "standardized_effect_z": round(effect_size_z, 2),
                "onset_mean_severity": round(float(onset_valid["anomaly_severity"].mean()), 4)
                if len(onset_valid) > 0
                else 0.0,
            }

        results["archetypes"][arch_name] = {
            "delta_cpu_pct": spec["delta"],
            "duration_steps": spec["duration"],
            "injected_onset_events": len(onset_keys),
            "injected_total_vm_steps": len(injected_keys),
            "clean_eval_rows": int(len(clean_eval)),
            "perturbed_eval_rows": int(len(pert_eval)),
            "detectors": det_metrics,
        }

    return results
