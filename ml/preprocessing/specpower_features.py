"""Feature Extraction and Vectorization for SPECpower Benchmark Profiles.

Converts structured ServerPowerProfile objects into tabular feature DataFrames,
calculating derived energy efficiency metrics, dynamic ranges, and power curve
convexity/nonlinearity indices.
"""

from collections.abc import Sequence

import pandas as pd

from ml.data.specpower_loader import ServerPowerProfile


def vectorize_specpower_profiles(profiles: Sequence[ServerPowerProfile]) -> pd.DataFrame:
    """Transform a list of ServerPowerProfile objects into an analytical feature DataFrame.

    Derived metrics:
    - dynamic_power_range_watts: P_100 - P_idle (scale of power variability)
    - idle_to_peak_ratio: P_idle / P_100 (fraction of power consumed doing 0% work)
    - power_per_core_idle: P_idle / total_cores
    - power_per_core_peak: P_100 / total_cores
    - peak_ops_per_watt: ssj_ops_100 / P_100 (pure computational efficiency)
    - curve_convexity_ratio: P_50 / ((P_idle + P_100) / 2) (sublinear < 1.0 vs superlinear > 1.0)
    """
    rows = []
    for p in profiles:
        p_idle = p.active_idle_watts
        p_100 = p.load_watts.get(100, p_idle)
        p_50 = p.load_watts.get(50, (p_idle + p_100) / 2.0)
        cores = max(1, p.total_cores)

        dynamic_range = max(0.0, p_100 - p_idle)
        idle_ratio = (p_idle / p_100) if p_100 > 0 else 0.0
        power_core_idle = p_idle / cores
        power_core_peak = p_100 / cores

        ops_100 = p.ssj_ops.get(100, 0.0)
        ops_per_watt = (ops_100 / p_100) if p_100 > 0 else 0.0

        linear_midpoint = (p_idle + p_100) / 2.0
        convexity = (p_50 / linear_midpoint) if linear_midpoint > 0 else 1.0

        row = {
            "vendor": p.vendor,
            "system_name": p.system_name,
            "processor_name": p.processor_name,
            "processor_mhz": p.processor_mhz,
            "total_cores": p.total_cores,
            "total_chips": p.total_chips,
            "threads_per_core": p.threads_per_core,
            "active_idle_watts": p_idle,
            "watts_10": p.load_watts.get(10, p_idle),
            "watts_20": p.load_watts.get(20, p_idle),
            "watts_30": p.load_watts.get(30, p_idle),
            "watts_40": p.load_watts.get(40, p_idle),
            "watts_50": p_50,
            "watts_60": p.load_watts.get(60, p_idle),
            "watts_70": p.load_watts.get(70, p_idle),
            "watts_80": p.load_watts.get(80, p_idle),
            "watts_90": p.load_watts.get(90, p_idle),
            "watts_100": p_100,
            "dynamic_power_range_watts": round(dynamic_range, 2),
            "idle_to_peak_ratio": round(idle_ratio, 4),
            "power_per_core_idle_watts": round(power_core_idle, 2),
            "power_per_core_peak_watts": round(power_core_peak, 2),
            "peak_ssj_ops": ops_100,
            "peak_ops_per_watt": round(ops_per_watt, 2),
            "curve_convexity_ratio": round(convexity, 4),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    return df
