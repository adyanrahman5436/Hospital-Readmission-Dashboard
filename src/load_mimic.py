"""Adapter: MIMIC-III (or MIMIC-III demo) CSVs -> the app's schema.

Setup
-----
1. Get the demo (no credentialing needed):  https://physionet.org/content/mimiciii-demo/
2. Copy ADMISSIONS.csv and PATIENTS.csv (optionally ICUSTAYS.csv) into  data/mimic/
3. Restart the app - it automatically prefers data/mimic/ over the synthetic data.

Assumptions (read these before presenting results!)
---------------------------------------------------
* MIMIC has NO "ready for discharge" timestamp, so discharge delay cannot be measured.
  We ASSUME a typical delay per destination (DELAY_ASSUMPTION_H below).  The bottleneck
  and simulation tabs are therefore illustrative with real MIMIC data; the readmission
  analysis is fully real.
* Comorbidity count is not in ADMISSIONS; it is left empty and dropped from analysis.
* Ages > 89 are masked by MIMIC (shifted to ~300); we cap them at 90.
* Free-text DIAGNOSIS is mapped to diagnosis groups with simple keyword rules.
* The demo has ~100 patients: expect very wide confidence intervals.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

DELAY_ASSUMPTION_H = {"Home": 2.0, "Home Health": 9.0, "SNF": 30.0, "Rehab": 24.0,
                      "AMA": 0.0, "Expired": 0.0, "Other": 6.0}

DX_RULES = [
    ("Heart Failure", r"HEART FAILURE|CHF|CONGESTIVE"),
    ("COPD", r"COPD|CHRONIC OBSTRUCTIVE|EMPHYSEMA"),
    ("Pneumonia", r"PNEUMONIA"),
    ("Sepsis", r"SEPSIS|SEPTIC|BACTEREMIA"),
    ("Acute MI", r"MYOCARDIAL|STEMI|\bMI\b|CORONARY"),
    ("Stroke", r"STROKE|CVA|CEREBRAL|INTRACRANIAL|SUBARACHNOID|SUBDURAL"),
    ("Diabetes Complications", r"DIABET|DKA"),
    ("Hip/Knee Replacement", r"HIP|KNEE|ARTHROPLASTY|JOINT REPLACEMENT"),
    ("GI / Abdominal", r"GI BLEED|ABDOMINAL|PANCREAT|CHOLECYST|BOWEL|COLITIS|HEPAT|CIRRHOSIS"),
]


def _map_dispo(x: str) -> str:
    x = str(x).upper()
    if "DEAD" in x or "EXPIRED" in x: return "Expired"
    if "AGAINST" in x: return "AMA"
    if "HOME HEALTH" in x: return "Home Health"
    if x.startswith("HOME") or "HOSPICE-HOME" in x: return "Home"
    if "SNF" in x or "SKILLED" in x or "LONG TERM" in x: return "SNF"
    if "REHAB" in x: return "Rehab"
    return "Other"


def _map_dx(x: str) -> str:
    x = str(x).upper()
    for name, pat in DX_RULES:
        if re.search(pat, x):
            return name
    return "Other"


def _map_ins(x: str) -> str:
    x = str(x)
    return {"Medicare": "Medicare", "Medicaid": "Medicaid", "Private": "Private", "Self Pay": "Self-pay"}.get(x, "Private" if x == "Government" else x)


def load_mimic(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    path = Path(path)
    adm = pd.read_csv(path / "ADMISSIONS.csv")
    pat = pd.read_csv(path / "PATIENTS.csv")
    adm.columns, pat.columns = adm.columns.str.lower(), pat.columns.str.lower()
    for c in ("admittime", "dischtime"):
        adm[c] = pd.to_datetime(adm[c], errors="coerce")
    pat["dob"] = pd.to_datetime(pat["dob"], errors="coerce")

    adm = adm[(adm["admission_type"] != "NEWBORN")].dropna(subset=["admittime", "dischtime"]).copy()
    adm = adm.merge(pat[["subject_id", "dob"]], on="subject_id", how="left")
    # year-difference avoids timedelta overflow on MIMIC's masked (shifted ~300y) birth dates
    adm["age"] = (adm["admittime"].dt.year - adm["dob"].dt.year).clip(upper=90).astype(float)

    adm["discharge_location"] = adm["discharge_location"].map(_map_dispo)
    adm["primary_dx_group"] = adm["diagnosis"].map(_map_dx)
    adm["insurance"] = adm["insurance"].map(_map_ins)
    adm["hospital_expire_flag"] = adm["hospital_expire_flag"].astype(int)
    adm["ready_time"] = adm["dischtime"] - pd.to_timedelta(adm["discharge_location"].map(DELAY_ASSUMPTION_H), unit="h")
    adm["ready_time"] = adm[["ready_time", "admittime"]].max(axis=1)
    adm["comorbidity_count"] = np.nan

    icu_file = path / "ICUSTAYS.csv"
    if icu_file.exists():
        icu = pd.read_csv(icu_file); icu.columns = icu.columns.str.lower()
        adm["icu_stay"] = adm["hadm_id"].isin(icu["hadm_id"]).astype(float)
    else:
        adm["icu_stay"] = np.nan

    adm = adm.sort_values(["subject_id", "admittime"]).reset_index(drop=True)
    adm["prior_admits_12m"] = 0
    for _, g in adm.groupby("subject_id"):
        t = g["admittime"].to_numpy()
        adm.loc[g.index, "prior_admits_12m"] = [int(((t[i] - t[:i]) <= np.timedelta64(365, "D")).sum()) for i in range(len(t))]

    adm = adm.sort_values("admittime").reset_index(drop=True)
    cols = ["hadm_id", "subject_id", "admittime", "dischtime", "ready_time", "admission_type", "insurance",
            "discharge_location", "primary_dx_group", "age", "comorbidity_count", "icu_stay",
            "prior_admits_12m", "hospital_expire_flag"]
    patients = pd.DataFrame({
        "subject_id": pat["subject_id"],
        "gender": pat["gender"].map({"F": "F", "M": "M"}).fillna("Unknown"),
    })
    eth = adm.drop_duplicates("subject_id").set_index("subject_id")["ethnicity"] if "ethnicity" in adm else None
    patients["ethnicity"] = patients["subject_id"].map(eth).map(_map_eth) if eth is not None else "Unknown"
    patients["birth_year"] = pat["dob"].dt.year
    patients = patients[patients["subject_id"].isin(adm["subject_id"])].reset_index(drop=True)

    meta = {"source": "mimic", "delay_source": "assumed",
            "note": "Real MIMIC-III admissions. Discharge delay is an ASSUMPTION (see src/load_mimic.py)."}
    return patients, adm[cols], meta


def _map_eth(x) -> str:
    x = str(x).upper()
    if "HISPANIC" in x or "LATINO" in x: return "Hispanic"
    if "BLACK" in x: return "Black"
    if "ASIAN" in x: return "Asian"
    if "WHITE" in x: return "White"
    return "Other"
