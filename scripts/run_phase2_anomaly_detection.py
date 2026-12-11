"""Phase 2 Task 6: Leakage-Safe Anomaly Detection Evaluation & Output Generation.

Evaluates three complementary anomaly detection models independently on the expanded
10-partition Azure 2019 Cohort A (Representative) and Cohort B (High-CPU & Bursty):
  1. IsolationForestDetector (multivariate tree isolation on 17 backward CPU features)
  2. RollingMADDetector (causal per-VM rolling median & MAD within contiguous segments)
  3. ForecastResidualDetector (causal 1-step-ahead h=1 forecast residual detector)

Enforces strict 4-way purged chronological splitting aligned with Task 5's Cohort B
selection cutoff (steps <= 244):
  - Train:       steps 3..244
  - Purge Gap 1: steps 245..250 (6 steps)
  - Validation:  steps 251..308 (parameter & forecaster selection)
  - Purge Gap 2: steps 309..314 (6 steps)
  - Calibration: steps 315..372 (conformal threshold & severity calibration)
  - Purge Gap 3: steps 373..378 (6 steps)
  - Test:        steps 379..445 (untouched final evaluation)

Saves outputs strictly under:
  - data/processed/phase2/anomaly_detection/
  - reports/phase2/anomaly_detection_summary.json
  - reports/phase2/anomaly_detection_report.md

Never modifies raw datasets or Phase 1 / Task 2 / Task 3 / Task 5 outputs.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.anomaly.base import (  # noqa: E402
    ANOMALY_OUTPUT_COLUMNS,
    BaseAnomalyDetector,
    compute_expanded_10part_split_boundaries,
    label_split_column,
)
from ml.anomaly.detectors import (  # noqa: E402
    ANOMALY_FEATURE_COLS,
    ForecastResidualDetector,
    IsolationForestDetector,
    RollingMADDetector,
)
from ml.anomaly.evaluation import (  # noqa: E402
    compute_cross_detector_agreement,
    run_synthetic_perturbation_sensitivity,
    summarize_detector_split,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("run_phase2_anomaly_detection")

RANDOM_SEED = 42
TARGET_TAIL_RATE = 0.05  # Nominal 5% upper-tail calibration rate (95th finite-sample percentile)
COHORT_B_CUTOFF_STEP = 244
PURGE_GAP_STEPS = 6


def _get_git_commit_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return "unknown"


def evaluate_cohort(
    cohort_key: str,
    cohort_label: str,
    parquet_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Run full fit -> validate -> calibrate -> test + isolated synthetic sensitivity on one cohort."""
    logger.info("Loading %s from %s ...", cohort_label, parquet_path.name)
    df = pd.read_parquet(parquet_path)
    df = df.sort_values(["timestamp", "vm_id"]).reset_index(drop=True)

    boundaries = compute_expanded_10part_split_boundaries(
        df,
        cohort_b_cutoff_step=COHORT_B_CUTOFF_STEP,
        purge_gap_steps=PURGE_GAP_STEPS,
        time_col="step_index",
    )
    split_labels = label_split_column(df, boundaries, time_col="step_index")

    train_df = df[split_labels == "train"].copy()
    val_df = df[split_labels == "val"].copy()
    # Strictly pre-test slice (<= cal_step_max) gives causal rolling/residual detectors warm history
    # at cal_step_min while NEVER seeing any step > cal_step_max (zero test leakage).
    pre_test_df = df[df["step_index"] <= boundaries.cal_step_max].copy()
    cal_eval_mask = (pre_test_df["step_index"] >= boundaries.cal_step_min).to_numpy()
    test_df = df[split_labels == "test"].copy()

    # Strict anti-leakage assertions
    assert int(train_df["step_index"].max()) <= COHORT_B_CUTOFF_STEP
    assert int(pre_test_df["step_index"].max()) + PURGE_GAP_STEPS < int(test_df["step_index"].min())

    detectors: dict[str, BaseAnomalyDetector] = {
        "isolation_forest": IsolationForestDetector(
            feature_cols=ANOMALY_FEATURE_COLS,
            n_estimators=200,
            random_seed=RANDOM_SEED,
            n_jobs=1,
        ),
        "rolling_mad": RollingMADDetector(
            window_steps=12,
            min_periods=6,
            random_seed=RANDOM_SEED,
        ),
        "forecast_residual": ForecastResidualDetector(
            feature_cols=ANOMALY_FEATURE_COLS,
            random_seed=RANDOM_SEED,
        ),
    }

    scored_by_detector: dict[str, pd.DataFrame] = {}
    detector_summaries: dict[str, Any] = {}
    viz_payload: dict[str, Any] = {
        "cohort": cohort_key,
        "cohort_label": cohort_label,
        "split_boundaries": boundaries.to_dict(),
        "target_tail_rate": TARGET_TAIL_RATE,
        "detectors": {},
    }

    for det_name, det in detectors.items():
        logger.info("  [%s] Fitting %s on train (%d rows) + val (%d rows) ...", cohort_key, det_name, len(train_df), len(val_df))
        t_fit0 = time.perf_counter()
        det.fit(train_df, val_df=val_df)
        fit_ms = (time.perf_counter() - t_fit0) * 1000.0

        t_cal0 = time.perf_counter()
        cal_params = det.calibrate_threshold(
            pre_test_df,
            target_tail_rate=TARGET_TAIL_RATE,
            time_col="step_index",
            eval_mask=cal_eval_mask,
        )
        cal_ms = (time.perf_counter() - t_cal0) * 1000.0

        t_score0 = time.perf_counter()
        scored_full = det.score_dataframe(df, split_labels=split_labels)
        score_ms = (time.perf_counter() - t_score0) * 1000.0
        ms_per_1k = score_ms / max(len(df) / 1000.0, 1e-6)

        scored_by_detector[det_name] = scored_full

        val_stats = summarize_detector_split(scored_full, "val", target_tail_rate=TARGET_TAIL_RATE)
        cal_stats = summarize_detector_split(scored_full, "cal", target_tail_rate=TARGET_TAIL_RATE)
        test_stats = summarize_detector_split(scored_full, "test", target_tail_rate=TARGET_TAIL_RATE)

        # Store full histograms & timelines in viz JSON; keep summary JSON compact
        viz_payload["detectors"][det_name] = {
            "threshold": cal_params.threshold,
            "val_histogram": val_stats.get("score_histogram"),
            "cal_histogram": cal_stats.get("score_histogram"),
            "test_histogram": test_stats.get("score_histogram"),
            "test_timeline": test_stats.get("timeline_records", []),
            "cal_timeline": cal_stats.get("timeline_records", []),
        }

        def _strip_heavy(d: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in d.items() if k not in ("timeline_records", "score_histogram")}

        detector_summaries[det_name] = {
            "selected_params": getattr(det, "selected_params_", {}),
            "calibration_params": cal_params.to_dict(),
            "runtime_ms": {
                "fit_ms": round(fit_ms, 2),
                "calibrate_ms": round(cal_ms, 2),
                "score_full_cohort_ms": round(score_ms, 2),
                "inference_ms_per_1k_rows": round(ms_per_1k, 3),
            },
            "splits": {
                "val": _strip_heavy(val_stats),
                "cal": _strip_heavy(cal_stats),
                "test": _strip_heavy(test_stats),
            },
        }
        logger.info(
            "  [%s] %s -> threshold=%.4f | cal_rate=%.2f%% | test_rate=%.2f%% (surge=%.1f%%) | score=%.1fms",
            cohort_key,
            det_name,
            cal_params.threshold,
            cal_stats["detection_rate_pct"],
            test_stats["detection_rate_pct"],
            test_stats["flagged_surge_share_pct"],
            score_ms,
        )

    agreement_test = compute_cross_detector_agreement(scored_by_detector, split_name="test")
    agreement_cal = compute_cross_detector_agreement(scored_by_detector, split_name="cal")

    # Controlled synthetic perturbation sensitivity harness on isolated in-memory test copy
    logger.info("  [%s] Running isolated synthetic perturbation sensitivity harness ...", cohort_key)
    synthetic_sensitivity = run_synthetic_perturbation_sensitivity(
        base_df=df,
        detectors=detectors,
        eval_step_min=boundaries.test_step_min,
        eval_step_max=boundaries.test_step_max,
        random_seed=RANDOM_SEED,
        events_per_archetype=40,
    )

    # Combine all 3 detectors' machine-readable outputs into one sorted Parquet file per cohort
    combined_scored = pd.concat(list(scored_by_detector.values()), ignore_index=True)
    combined_scored = combined_scored[ANOMALY_OUTPUT_COLUMNS].sort_values(
        ["detector_name", "timestamp", "vm_id"]
    ).reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    scores_parquet = output_dir / f"{cohort_key}_anomaly_scores.parquet"
    combined_scored.to_parquet(scores_parquet, index=False)

    viz_json = output_dir / f"{cohort_key}_viz_data.json"
    viz_json.write_text(json.dumps(viz_payload, indent=2), encoding="utf-8")

    return {
        "cohort_key": cohort_key,
        "cohort_label": cohort_label,
        "source_parquet": str(parquet_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "output_scores_parquet": str(scores_parquet.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "output_scores_size_mb": round(scores_parquet.stat().st_size / (1024**2), 2),
        "output_scores_rows": int(len(combined_scored)),
        "output_viz_json": str(viz_json.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "dataset_stats": {
            "total_rows": int(len(df)),
            "unique_vms": int(df["vm_id"].nunique()),
            "unique_timestamps": int(df["step_index"].nunique()),
            "mean_avg_cpu": round(float(df["avg_cpu"].mean()), 4),
            "p95_avg_cpu": round(float(df["avg_cpu"].quantile(0.95)), 4),
            "split_row_counts": {
                sp: int((split_labels == sp).sum())
                for sp in ("warmup", "train", "val", "cal", "test", "purge")
            },
            "split_timestamp_counts": {
                sp: int(df.loc[split_labels == sp, "step_index"].nunique())
                for sp in ("train", "val", "cal", "test")
            },
        },
        "split_boundaries": boundaries.to_dict(),
        "detectors": detector_summaries,
        "cross_detector_agreement_test": agreement_test,
        "cross_detector_agreement_cal": agreement_cal,
        "synthetic_sensitivity_validation": synthetic_sensitivity,
    }


def _render_markdown_report(summary: dict[str, Any]) -> str:
    prov = summary["provenance"]
    ca = summary["cohorts"]["cohort_a"]
    cb = summary["cohorts"]["cohort_b"]
    b = ca["split_boundaries"]

    lines = [
        "# Phase 2 – Task 6: Workload Anomaly Detection Evaluation Report",
        "",
        "## 1. Provenance & Methodology Overview",
        f"- **Execution Timestamp (UTC):** `{prov['execution_timestamp_utc']}`",
        f"- **Source Script:** `{prov['source_script']}`",
        f"- **Git Commit Hash:** `{prov['git_commit_hash']}`",
        f"- **Random Seed:** `{summary['random_seed']}`",
        f"- **Target Calibration Tail Rate (`alpha`):** `{summary['target_tail_rate']}` (nominal `{100.0 * summary['target_tail_rate']:.1f}%` upper-tail flagging rate calibrated via finite-sample conformal quantile strictly on `Calibration`)",
        f"- **Feature Set (`IsolationForest` & `ForecastResidual`):** `{len(summary['feature_cols'])}` backward-looking CPU features (`ANOMALY_FEATURE_COLS`, zero future targets, zero hour-of-day extrapolation)",
        "- **Scientific Honesty Note:** Azure 2019 CPU traces do **not** provide verified ground-truth anomaly labels. Real-world evaluation therefore reports unlabeled score distributions, empirical detection rates vs. nominal tail rates, temporal dynamics, surge/drop ratios, and cross-detector consistency — **never** fabricated real-world precision/recall/F1. Controlled synthetic perturbation sensitivity tests are executed strictly on isolated in-memory copies and reported in a dedicated section below.",
        "",
        "## 2. Implemented Anomaly Detection Models",
        "1. **Isolation Forest (`isolation_forest`):** Multivariate tree-isolation detector (`StandardScaler` + `IsolationForest`, `n_estimators=200`) fitted strictly on `Train`; `max_samples` selected on `Validation` by minimizing train-to-validation quantile shift. Uses textbook Liu et al. (2008) positive anomaly score `-score_samples(X) ∈ (0, 1]` (higher = more anomalous). Rows with missing backward features receive `NaN` scores without imputation.",
        "2. **Rolling Statistical MAD (`rolling_mad`):** Strictly causal per-VM rolling median & Median Absolute Deviation detector over contiguous past window `[t - W .. t - 1]` (never bridging across missing timestamp gaps). Minimum MAD floor fitted strictly on `Train`; window `W ∈ {6, 12, 18}` selected on `Validation`. Score: `|cpu(t) - median| / max(1.4826 * MAD, floor)`.",
        "3. **Forecast-Residual Anomaly Detector (`forecast_residual`):** Causal 1-step-ahead (`h=1`) forecaster (`Ridge` / `XGBoost` candidates fitted strictly on `Train` pairs with target step `<= train_step_max`, winner selected by `Validation` RMSE). Observation `(vm, t)` is scored strictly by `|avg_cpu(t) - y_hat(t | t-1)|` using contiguous prior step `t-1`.",
        "",
        "## 3. Purged 4-Way Chronological Split Alignment (`purge_gap_steps = 6`)",
        "",
        "| Split | Step Range | Distinct Timestamps | Cohort A Rows | Cohort B Rows | Role |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
        f"| **Train** | `{b['train_step_min']}..{b['train_step_max']}` | {ca['dataset_stats']['split_timestamp_counts']['train']} | {ca['dataset_stats']['split_row_counts']['train']:,} | {cb['dataset_stats']['split_row_counts']['train']:,} | Fit scalers, Isolation Forest, MAD floor, h=1 forecasters (aligned with Cohort B cutoff `<= 244`) |",
        f"| Purge Gap 1 | `{b['train_step_max'] + 1}..{b['val_step_min'] - 1}` | {b['purge_gap_steps']} | — | — | Eliminates leakage into validation |",
        f"| **Validation** | `{b['val_step_min']}..{b['val_step_max']}` | {ca['dataset_stats']['split_timestamp_counts']['val']} | {ca['dataset_stats']['split_row_counts']['val']:,} | {cb['dataset_stats']['split_row_counts']['val']:,} | Model & hyperparameter selection only |",
        f"| Purge Gap 2 | `{b['val_step_max'] + 1}..{b['cal_step_min'] - 1}` | {b['purge_gap_steps']} | — | — | Eliminates leakage into calibration |",
        f"| **Calibration** | `{b['cal_step_min']}..{b['cal_step_max']}` | {ca['dataset_stats']['split_timestamp_counts']['cal']} | {ca['dataset_stats']['split_row_counts']['cal']:,} | {cb['dataset_stats']['split_row_counts']['cal']:,} | Conformal threshold `tau` & `[0, 1]` severity scale calibration only |",
        f"| Purge Gap 3 | `{b['cal_step_max'] + 1}..{b['test_step_min'] - 1}` | {b['purge_gap_steps']} | — | — | Eliminates leakage into test |",
        f"| **Test (Untouched)** | `{b['test_step_min']}..{b['test_step_max']}` | {ca['dataset_stats']['split_timestamp_counts']['test']} | {ca['dataset_stats']['split_row_counts']['test']:,} | {cb['dataset_stats']['split_row_counts']['test']:,} | Final out-of-sample unlabeled evaluation |",
        "",
        f"## 4. Real-World Unlabeled Evaluation on Test Split (`steps {b['test_step_min']}..{b['test_step_max']}`)",
        "",
    ]

    for c_data in (ca, cb):
        lines.extend(
            [
                f"### {c_data['cohort_label']} (`{c_data['dataset_stats']['unique_vms']}` VMs, Mean CPU `{c_data['dataset_stats']['mean_avg_cpu']:.2f}%`, P95 `{c_data['dataset_stats']['p95_avg_cpu']:.2f}%`)",
                "",
                "| Detector | Selected Config | Cal. Threshold (`tau`) | Cal. Rate (%) | Test Rate (%) | Drift vs 5% | Test Scored Cov. (%) | Surge Share (%) | Score Median / P95 / Max | Per-TS Rate (Mean ± SD / Max) | Fit / Score (ms) |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for det_name in ("isolation_forest", "rolling_mad", "forecast_residual"):
            d = c_data["detectors"][det_name]
            sp = d["selected_params"]
            if det_name == "isolation_forest":
                cfg_str = f"trees={sp['n_estimators']}, max_s={sp['max_samples']}"
            elif det_name == "rolling_mad":
                cfg_str = f"W={sp['window_steps']}, floor={sp['mad_floor']:.3f}"
            else:
                cfg_str = f"{sp['selected_forecaster']} (val_rmse={sp['validation_rmse']:.3f})"
            cs = d["splits"]["cal"]
            ts = d["splits"]["test"]
            sd = ts["score_distribution"]
            tb = ts["temporal_behavior"]
            rt = d["runtime_ms"]
            lines.append(
                f"| `{det_name}` | {cfg_str} | `{ts['threshold']:.4f}` | {cs['detection_rate_pct']:.2f}% | "
                f"**{ts['detection_rate_pct']:.2f}%** | {ts['rate_drift_vs_nominal_pct']:+.2f}% | "
                f"{ts['scored_coverage_pct']:.2f}% | {ts['flagged_surge_share_pct']:.1f}% | "
                f"{sd['median']:.3f} / {sd['p95']:.3f} / {sd['max']:.2f} | "
                f"{tb['per_ts_rate_mean_pct']:.2f}% ± {tb['per_ts_rate_std_pct']:.2f}% / {tb['per_ts_rate_max_pct']:.2f}% | "
                f"{rt['fit_ms']:.0f} / {rt['score_full_cohort_ms']:.0f} |"
            )

        ag = c_data["cross_detector_agreement_test"]
        cons = ag["consensus"]
        lines.extend(
            [
                "",
                f"**Cross-Detector Consistency on Test (`{cons['common_scored_rows']:,}` common scored rows):**",
                f"- At least 1 detector flagged: `{cons['ge_1_detector_flagged_count']:,}` (`{cons['ge_1_detector_flagged_pct']:.2f}%`)",
                f"- Consensus ≥ 2 detectors: `{cons['ge_2_detectors_consensus_count']:,}` (`{cons['ge_2_detectors_consensus_pct']:.2f}%`)",
                f"- Unanimous (all 3 detectors): `{cons['all_3_detectors_unanimous_count']:,}` (`{cons['all_3_detectors_unanimous_pct']:.2f}%`)",
                "",
                "| Detector Pair | Both Flagged | Jaccard Overlap | Spearman Score Corr (`rho`) |",
                "| :--- | :---: | :---: | :---: |",
            ]
        )
        for pair_k, pv in ag["pairwise"].items():
            lines.append(
                f"| `{pair_k.replace('__vs__', ' vs ')}` | {pv['both_flagged']:,} | {pv['jaccard_overlap']:.4f} | {pv['spearman_score_corr']:.4f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 5. Controlled Synthetic Perturbation Sensitivity Validation (Isolated In-Memory Copy)",
            "",
            "> **Strictly Segregated from Real-World Evaluation:** Perturbations were injected exclusively into an isolated in-memory copy of the test window without altering original datasets or refitting detectors. Values measure controlled perturbation sensitivity, **not** real-world Azure ground-truth accuracy.",
            "",
        ]
    )
    for c_data in (ca, cb):
        syn = c_data["synthetic_sensitivity_validation"]
        lines.extend(
            [
                f"### {c_data['cohort_label']} — Synthetic Sensitivity",
                "",
                "| Archetype | Injected Onsets | IsolationForest Onset Sens. (Lift / Sev.) | RollingMAD Onset Sens. (Lift / Sev.) | ForecastResidual Onset Sens. (Lift / Sev.) |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for arch_name, av in syn["archetypes"].items():
            if av.get("injected_onset_events", 0) == 0:
                lines.append(f"| `{arch_name}` | 0 (skipped) | — | — | — |")
                continue
            d_if = av["detectors"]["isolation_forest"]
            d_rm = av["detectors"]["rolling_mad"]
            d_fr = av["detectors"]["forecast_residual"]
            lines.append(
                f"| `{arch_name}` | {av['injected_onset_events']} | "
                f"**{d_if['onset_detection_sensitivity_pct']:.1f}%** ({d_if['score_lift_ratio']:.2f}x / {d_if['onset_mean_severity']:.2f}) | "
                f"**{d_rm['onset_detection_sensitivity_pct']:.1f}%** ({d_rm['score_lift_ratio']:.2f}x / {d_rm['onset_mean_severity']:.2f}) | "
                f"**{d_fr['onset_detection_sensitivity_pct']:.1f}%** ({d_fr['score_lift_ratio']:.2f}x / {d_fr['onset_mean_severity']:.2f}) |"
            )
        lines.append("")

    lines.extend(
        [
            "## 6. Optimization Integration Contract",
            "- Downstream multi-objective consolidation consumes standardized `AnomalySignal` records (`vm_id`, `timestamp`, `anomaly_score`, `anomaly_severity ∈ [0, 1]`, `is_anomaly`, `direction`) from `ml/anomaly/base.py` or the saved Parquet tables in `data/processed/phase2/anomaly_detection/`.",
            "- Anomaly detectors are strictly read-only advisors and never trigger host shutdowns or VM migrations directly.",
            "",
            "## 7. Known Limitations",
            "- **No Ground-Truth Anomaly Labels:** Azure 2019 does not publish verified incident/anomaly labels; threshold `tau` controls nominal calibration-period tail flagging rate (`5%`), not true anomaly prevalence.",
            "- **Temporal Span (37.08 hours / 10 of 195 partitions):** Captures >1.5 diurnal cycles, so time-of-day shifts across Train (`0..20.3h`), Val (`20.9..25.7h`), Cal (`26.3..31.0h`), and Test (`31.6..37.1h`) can induce mild non-stationarity in empirical test flagging rates relative to the nominal 5% calibration target.",
            "- **CPU-Only Dynamics:** Anomaly detection operates on dynamic CPU telemetry only; RAM capacity metadata from `vmtable.csv.gz` is static.",
            "- **Cross-VM Temporal Dependence:** Like Task 3 conformal intervals, multiple VMs at the same timestamp share cluster shocks; finite-sample quantiles across VM-timestamp calibration pairs provide empirical calibration rather than an i.i.d. coverage theorem.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    t0 = time.perf_counter()
    expanded_dir = PROJECT_ROOT / "data" / "processed" / "phase2" / "expanded_10part"
    output_dir = PROJECT_ROOT / "data" / "processed" / "phase2" / "anomaly_detection"
    reports_dir = PROJECT_ROOT / "reports" / "phase2"

    cohort_a_path = expanded_dir / "cohort_a_representative.parquet"
    cohort_b_path = expanded_dir / "cohort_b_high_cpu_bursty.parquet"
    if not cohort_a_path.exists() or not cohort_b_path.exists():
        raise FileNotFoundError(
            f"Expanded 10-partition cohort Parquets not found in '{expanded_dir}'. Run Task 5 first."
        )

    cohort_a_res = evaluate_cohort(
        cohort_key="cohort_a",
        cohort_label="Cohort A — Representative Production Workloads",
        parquet_path=cohort_a_path,
        output_dir=output_dir,
    )
    cohort_b_res = evaluate_cohort(
        cohort_key="cohort_b",
        cohort_label="Cohort B — Naturally High-CPU & Bursty Workloads",
        parquet_path=cohort_b_path,
        output_dir=output_dir,
    )

    provenance = {
        "execution_timestamp_utc": datetime.now(UTC).isoformat(),
        "source_script": "scripts/run_phase2_anomaly_detection.py",
        "git_commit_hash": _get_git_commit_hash(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    summary = {
        "provenance": provenance,
        "random_seed": RANDOM_SEED,
        "target_tail_rate": TARGET_TAIL_RATE,
        "cohort_b_selection_cutoff_step": COHORT_B_CUTOFF_STEP,
        "purge_gap_steps": PURGE_GAP_STEPS,
        "feature_cols": ANOMALY_FEATURE_COLS,
        "output_schema": ANOMALY_OUTPUT_COLUMNS,
        "cohorts": {
            "cohort_a": cohort_a_res,
            "cohort_b": cohort_b_res,
        },
    }

    # Save manifest inside data/processed/phase2/anomaly_detection/
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "provenance": provenance,
                "random_seed": RANDOM_SEED,
                "target_tail_rate": TARGET_TAIL_RATE,
                "output_schema": ANOMALY_OUTPUT_COLUMNS,
                "files": {
                    "cohort_a_scores": cohort_a_res["output_scores_parquet"],
                    "cohort_b_scores": cohort_b_res["output_scores_parquet"],
                    "cohort_a_viz_data": cohort_a_res["output_viz_json"],
                    "cohort_b_viz_data": cohort_b_res["output_viz_json"],
                },
                "split_boundaries": cohort_a_res["split_boundaries"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_path = reports_dir / "anomaly_detection_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_path = reports_dir / "anomaly_detection_report.md"
    report_path.write_text(_render_markdown_report(summary), encoding="utf-8")

    logger.info(
        "Task 6 anomaly detection complete in %.2fs -> %s & %s",
        provenance["elapsed_seconds"],
        summary_path,
        report_path,
    )


if __name__ == "__main__":
    main()
