"""Analysis queries. Each returns a DataFrame; SQL strings are exposed for display in the app."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .db import query

# label -> column in the index_stays view
DIMENSIONS = {
    "Age band": "age_band",
    "Gender": "gender",
    "Ethnicity": "ethnicity",
    "Insurance": "insurance",
    "Admission type": "admission_type",
    "Primary diagnosis": "primary_dx_group",
    "Discharge destination": "discharge_location",
    "Length of stay": "los_bucket",
    "Discharge delay": "delay_bucket",
    "Prior admissions (12 mo)": "prior_admits_bucket",
    "Comorbidity count": "comorbidity_bucket",
    "ICU stay": "icu_flag",
}
ORDINAL_ORDER = {
    "age_band": ["18-39", "40-54", "55-64", "65-74", "75-84", "85+"],
    "los_bucket": ["<2 days", "2-3 days", "4-6 days", "7-10 days", "11+ days"],
    "delay_bucket": ["<6 hrs", "6-24 hrs", "1-2 days", "2+ days"],
    "prior_admits_bucket": ["0", "1", "2", "3+"],
    "comorbidity_bucket": ["0-1", "2-3", "4+", "Unknown"],
}

RATE_BY_SQL = """
SELECT {col} AS grp, COUNT(*) AS n, SUM(readmit_30d) AS readmits, AVG(readmit_30d) AS rate
FROM index_stays
GROUP BY 1
ORDER BY 1
"""

KPI_SQL = """
SELECT
  (SELECT COUNT(*)                  FROM admissions)                      AS admissions,
  (SELECT COUNT(DISTINCT subject_id) FROM admissions)                     AS patients,
  (SELECT AVG(los_days)    FROM stays WHERE hospital_expire_flag = 0)     AS avg_los,
  (SELECT AVG(delay_hours) FROM stays WHERE hospital_expire_flag = 0)     AS avg_delay_hrs,
  (SELECT SUM(delay_hours) / 24.0 FROM stays)                             AS total_delay_bed_days,
  COUNT(*)                                                                AS index_stays,
  AVG(readmit_30d)                                                        AS readmit_rate
FROM index_stays
"""

MONTHLY_SQL = """
SELECT disch_month AS month, COUNT(*) AS discharges, AVG(readmit_30d) AS readmit_rate
FROM index_stays GROUP BY 1 ORDER BY 1
"""

DELAY_BY_DISPOSITION_SQL = """
SELECT discharge_location,
       COUNT(*)                                  AS discharges,
       AVG(delay_hours)                          AS avg_delay_hrs,
       quantile_cont(delay_hours, 0.5)           AS median_delay_hrs,
       quantile_cont(delay_hours, 0.9)           AS p90_delay_hrs,
       SUM(delay_hours) / 24.0                   AS bed_days_lost
FROM stays
WHERE hospital_expire_flag = 0
GROUP BY 1
ORDER BY bed_days_lost DESC
"""

DELAY_BY_DOW_SQL = """
SELECT dayofweek(ready_time) AS dow_num,
       dayname(ready_time)   AS day_ready,
       COUNT(*)              AS discharges,
       AVG(delay_hours)      AS avg_delay_hrs,
       SUM(delay_hours) / 24.0 AS bed_days_lost
FROM stays
WHERE hospital_expire_flag = 0
GROUP BY 1, 2
ORDER BY 1
"""

DISCHARGE_HOUR_SQL = """
SELECT hour(dischtime) AS hour_of_day, COUNT(*) AS discharges
FROM stays WHERE hospital_expire_flag = 0
GROUP BY 1 ORDER BY 1
"""

HEATMAP_SQL = """
SELECT primary_dx_group AS dx, discharge_location AS dispo,
       COUNT(*) AS n, AVG(readmit_30d) AS rate
FROM index_stays
GROUP BY 1, 2
HAVING COUNT(*) >= 30
"""


def wilson_ci(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def readmit_by(con, dim_label: str) -> pd.DataFrame:
    col = DIMENSIONS[dim_label]  # whitelist lookup -> safe to interpolate
    df = query(con, RATE_BY_SQL.format(col=col))
    df["lo"], df["hi"] = wilson_ci(df["readmits"], df["n"])
    if col in ORDINAL_ORDER:
        order = {g: i for i, g in enumerate(ORDINAL_ORDER[col])}
        df = df.assign(_o=df["grp"].map(order)).sort_values("_o").drop(columns="_o")
    else:
        df = df.sort_values("rate", ascending=False)
    return df.reset_index(drop=True)


def driver_ranking(con, min_n: int = 100) -> pd.DataFrame:
    """For every dimension: spread between highest- and lowest-risk subgroup (groups with n >= min_n)."""
    overall = query(con, "SELECT AVG(readmit_30d) AS r FROM index_stays")["r"].iloc[0]
    rows = []
    for label in DIMENSIONS:
        df = readmit_by(con, label)
        df = df[(df["n"] >= min_n) & (df["grp"] != "Unknown")]
        if len(df) < 2:
            continue
        hi, lo = df.loc[df["rate"].idxmax()], df.loc[df["rate"].idxmin()]
        rows.append(dict(
            factor=label, highest_group=hi["grp"], highest_rate=hi["rate"],
            lowest_group=lo["grp"], lowest_rate=lo["rate"],
            spread_pts=(hi["rate"] - lo["rate"]) * 100,
            relative_risk_vs_overall=hi["rate"] / overall,
        ))
    return pd.DataFrame(rows).sort_values("spread_pts", ascending=False).reset_index(drop=True)
