"""SPECpower_ssj2008 Benchmark Results Loader.

Parses official, verified server benchmark measurements from SPEC.
Extracts empirical power profiles across discrete target load points (Active Idle,
10%, 20%, ..., 100% of target load), eliminating the need to guess or invent
server power parameters.
"""

import csv
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from backend.app.core.exceptions import DatasetCorruptionError, DatasetNotFoundError

logger = logging.getLogger(__name__)

# Single source of truth: Verified SPECpower_ssj2008 CSV row 181
# Dell Inc. PowerEdge R640 (Intel Xeon Platinum 8180 2.50 GHz, 56 cores, 2 chips, 192 GB RAM)
VERIFIED_R640_ACTIVE_IDLE_WATTS: float = 55.0
VERIFIED_R640_PEAK_WATTS: float = 469.0
VERIFIED_R640_LOAD_WATTS: dict[int, float] = {
    10: 125.0,
    20: 151.0,
    30: 176.0,
    40: 202.0,
    50: 232.0,
    60: 261.0,
    70: 301.0,
    80: 357.0,
    90: 421.0,
    100: 469.0,
}
VERIFIED_R640_SSJ_OPS: dict[int, float] = {
    10: 576228.0,
    20: 1152194.0,
    30: 1726819.0,
    40: 2306128.0,
    50: 2880104.0,
    60: 3457215.0,
    70: 4030117.0,
    80: 4606024.0,
    90: 5185496.0,
    100: 5759890.0,
}

_DECIMAL_COMMA_RE = re.compile(r"^-?\d+,\d{1,2}$")


@dataclass(frozen=True)
class ServerPowerProfile:
    """Empirical server power profile from SPECpower_ssj2008 benchmark."""

    vendor: str
    system_name: str
    benchmark_result: str
    processor_name: str
    processor_mhz: float
    total_cores: int
    total_chips: int
    threads_per_core: int
    active_idle_watts: float
    # Maps integer load percentage {10, 20, ..., 100} to measured average Watts
    load_watts: dict[int, float]
    # Maps integer load percentage to measured ssj_ops
    ssj_ops: dict[int, float]

    def get_power_at_load(self, cpu_utilization: float) -> float:
        """Calculate power for arbitrary CPU load u in [0.0, 1.0] via piecewise interpolation.

        Interpolates strictly between the 11 verified SPEC benchmark measurements:
        (0% -> active_idle, 10% -> watts_10, ..., 100% -> watts_100).
        """
        if not (0.0 <= cpu_utilization <= 1.0):
            raise ValueError(f"CPU load must be in [0.0, 1.0], got {cpu_utilization}")

        load_pct = cpu_utilization * 100.0
        if load_pct <= 0.0:
            return self.active_idle_watts
        if load_pct >= 100.0:
            return self.load_watts[100]

        # Points: 0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100
        lower_pct = int(load_pct // 10) * 10
        upper_pct = lower_pct + 10

        p_lower = self.active_idle_watts if lower_pct == 0 else self.load_watts[lower_pct]
        p_upper = self.load_watts[upper_pct]

        fraction = (load_pct - lower_pct) / 10.0
        return p_lower + fraction * (p_upper - p_lower)


def _safe_float(val: str, default: float = 0.0) -> float:
    """Parse numeric strings handling both thousands commas ('1,234.5') and decimal commas ('83,2')."""
    try:
        clean = val.strip()
        if not clean:
            return default
        if _DECIMAL_COMMA_RE.match(clean):
            clean = clean.replace(",", ".")
        else:
            clean = clean.replace(",", "")
        return float(clean)
    except (ValueError, TypeError):
        return default


def _safe_int(val: str, default: int = 0) -> int:
    try:
        clean = val.replace(",", "").strip()
        return int(clean) if clean else default
    except (ValueError, TypeError):
        return default


def load_all_specpower_profiles(csv_path: Path) -> list[ServerPowerProfile]:
    """Parse all verified server profiles from the SPECpower results CSV."""
    if not csv_path.exists():
        raise DatasetNotFoundError(
            f"SPECpower CSV file not found at '{csv_path}'",
            details={"path": str(csv_path)},
        )

    profiles: list[ServerPowerProfile] = []
    try:
        with open(csv_path, encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            header = None
            for row in reader:
                if row and any("Hardware Vendor" in cell for cell in row):
                    header = [c.strip() for c in row]
                    break

            if not header:
                raise DatasetCorruptionError(f"Could not locate header row in '{csv_path}'")

            # Resolve key column indices
            col_map = {col: i for i, col in enumerate(header)}

            def get_col(r: list[str], name: str, default: str = "") -> str:
                idx = col_map.get(name)
                return r[idx].strip() if idx is not None and idx < len(r) else default

            for row in reader:
                if not row or len(row) < 10:
                    continue

                vendor = get_col(row, "Hardware Vendor")
                system = get_col(row, "System")
                if not vendor or not system:
                    continue

                active_idle = _safe_float(get_col(row, "Average watts @ active idle"))
                p100 = _safe_float(get_col(row, "Average watts @ 100% of target load"))

                # Physical validity invariant: positive idle/peak and peak must exceed idle
                # (rejects corrupted raw CSV entries such as DEPO Race X340H: 832W idle > 131W peak)
                if active_idle <= 0.0 or p100 <= 0.0 or active_idle >= p100:
                    logger.warning(
                        "Skipping physically invalid SPECpower row: vendor=%s system=%s idle=%s p100=%s",
                        vendor,
                        system,
                        active_idle,
                        p100,
                    )
                    continue

                load_watts = {}
                ssj_ops = {}
                for pct in range(10, 110, 10):
                    load_col = f"Average watts @ {pct}% of target load"
                    if pct == 10 and load_col not in col_map:
                        load_col = "Average watts@10% of target load"  # SPEC formatting variation

                    load_watts[pct] = _safe_float(get_col(row, load_col), default=active_idle)
                    ops_col = f"ssj_ops @ {pct}% of target load"
                    ssj_ops[pct] = _safe_float(get_col(row, ops_col), default=0.0)

                cores = _safe_int(get_col(row, "# Cores"))
                chips = _safe_int(get_col(row, "# Chips"))
                threads = _safe_int(get_col(row, "# Threads Per Core"), default=1)
                proc_mhz = _safe_float(get_col(row, "Processor MHz"))
                proc_name = get_col(row, "Processor")

                profile = ServerPowerProfile(
                    vendor=vendor,
                    system_name=system,
                    benchmark_result=get_col(row, "Result"),
                    processor_name=proc_name,
                    processor_mhz=proc_mhz,
                    total_cores=cores,
                    total_chips=chips,
                    threads_per_core=threads,
                    active_idle_watts=active_idle,
                    load_watts=load_watts,
                    ssj_ops=ssj_ops,
                )
                profiles.append(profile)

        return profiles
    except Exception as e:
        if isinstance(e, DatasetNotFoundError):
            raise
        raise DatasetCorruptionError(
            f"Error parsing SPECpower CSV from '{csv_path}': {e}",
            details={"path": str(csv_path), "error": str(e)},
        ) from e


def get_server_power_profile(csv_path: Path, system_substring: str) -> ServerPowerProfile:
    """Find the first matching verified server power profile by system name or vendor."""
    profiles = load_all_specpower_profiles(csv_path)
    lower_query = system_substring.lower()

    for p in profiles:
        if (
            lower_query in p.system_name.lower()
            or lower_query in f"{p.vendor} {p.system_name}".lower()
        ):
            return p

    raise DatasetNotFoundError(
        f"No SPECpower server profile matched substring: '{system_substring}'",
        details={
            "query": system_substring,
            "total_profiles_available": len(profiles),
        },
    )


def get_reference_r640_profile(csv_path: Path | None = None) -> ServerPowerProfile:
    """Return the single canonical Dell PowerEdge R640 SPECpower profile (55W idle / 469W peak).

    Loads directly from the verified SPECpower CSV when available; falls back to the
    exact same CSV row-181 measurements only if the raw dataset file is unavailable
    (e.g., isolated unit test environments).
    """
    if csv_path is not None and csv_path.exists():
        profile = get_server_power_profile(csv_path, "PowerEdge R640")
        return profile

    return ServerPowerProfile(
        vendor="Dell Inc.",
        system_name="PowerEdge R640",
        benchmark_result="11542",
        processor_name="Intel Xeon Platinum 8180 2.50 GHz",
        processor_mhz=2500.0,
        total_cores=56,
        total_chips=2,
        threads_per_core=2,
        active_idle_watts=VERIFIED_R640_ACTIVE_IDLE_WATTS,
        load_watts=dict(VERIFIED_R640_LOAD_WATTS),
        ssj_ops=dict(VERIFIED_R640_SSJ_OPS),
    )
