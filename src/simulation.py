"""Bed-availability simulation: what if discharge delays shrink by X%?"""
from __future__ import annotations

import pandas as pd

from .db import SQL_DIR, query

# whitelisted SQL predicates (never interpolate user text)
SCOPES = {
    "All discharges": "TRUE",
    "SNF & Rehab placement delays only": "discharge_location IN ('SNF', 'Rehab')",
    "Weekend discharge-ready only": "dayofweek(ready_time) IN (0, 6)",
}
_TEMPLATE = (SQL_DIR / "daily_census.sql").read_text()
BURN_IN_DAYS = 21  # trim ramp-up / ramp-down at the edges of the observation window


def analysis_window(con) -> tuple[str, str]:
    r = query(con, f"""SELECT CAST(min(admittime) AS DATE) + {BURN_IN_DAYS} AS d0,
                              CAST(max(admittime) AS DATE) - {BURN_IN_DAYS} AS d1 FROM admissions""").iloc[0]
    return str(pd.Timestamp(r["d0"]).date()), str(pd.Timestamp(r["d1"]).date())


def daily_census(con, reduction: float, scope: str = "All discharges") -> pd.DataFrame:
    if not 0 <= reduction <= 1:
        raise ValueError("reduction must be between 0 and 1")
    d0, d1 = analysis_window(con)
    sql = _TEMPLATE.format(scope=SCOPES[scope], pct=float(reduction), d0=d0, d1=d1)
    return query(con, sql)


def compare(base: pd.DataFrame, scen: pd.DataFrame, capacity: int, avg_los: float,
            threshold: float = 0.95, value_per_bed_day: float = 0.0) -> dict:
    b, s = base["census"].to_numpy(), scen["census"].to_numpy()
    freed_per_day = (b - s).mean()
    annual_bed_days = freed_per_day * 365
    return dict(
        avg_census_base=b.mean(), avg_census_scen=s.mean(),
        occ_base=b.mean() / capacity, occ_scen=s.mean() / capacity,
        peak_base=b.max(), peak_scen=s.max(),
        days_over_base=int((b / capacity >= threshold).sum()),
        days_over_scen=int((s / capacity >= threshold).sum()),
        n_days=len(b),
        avg_beds_freed=freed_per_day,
        annual_bed_days_freed=annual_bed_days,
        extra_admissions_per_year=annual_bed_days / avg_los if avg_los else 0.0,
        annual_value=annual_bed_days * value_per_bed_day,
    )


def sweep(con, capacity: int, avg_los: float, scope: str, threshold: float,
          points=(0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50)) -> pd.DataFrame:
    base = daily_census(con, 0.0, scope)
    rows = []
    for p in points:
        scen = base if p == 0 else daily_census(con, p, scope)
        c = compare(base, scen, capacity, avg_los, threshold)
        rows.append(dict(reduction_pct=p * 100, avg_beds_freed=c["avg_beds_freed"],
                         days_over_threshold=c["days_over_scen"], occupancy=c["occ_scen"] * 100))
    return pd.DataFrame(rows)
