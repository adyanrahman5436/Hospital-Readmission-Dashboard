"""Multivariable logistic regression: which factors matter once you adjust for the others?"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

from .db import query

CATEGORICAL = {
    "gender": "Gender", "ethnicity": "Ethnicity", "insurance": "Insurance",
    "admission_type": "Admission type", "primary_dx_group": "Diagnosis",
    "discharge_location": "Discharge to", "icu_flag": "ICU",
}
NUMERIC = {  # column -> (label, scaling divisor, unit)
    "age": ("Age", 10, "per 10 years"),
    "los_days": ("Length of stay", 1, "per extra day"),
    "prior_admits_12m": ("Prior admissions", 1, "per prior admission"),
    "comorbidity_count": ("Comorbidities", 1, "per condition"),
    "delay_hours": ("Discharge delay", 24, "per extra day of delay"),
}


def _design(df: pd.DataFrame) -> pd.DataFrame:
    parts = {}
    for col, (label, div, unit) in NUMERIC.items():
        if df[col].notna().all() and df[col].nunique() > 1:
            parts[f"{label} ({unit})"] = df[col] / div
    for col, label in CATEGORICAL.items():
        s = df[col]
        if s.nunique() < 2 or (s == "Unknown").all():
            continue
        ref = s.value_counts().idxmax()
        for lvl in sorted(s.unique()):
            if lvl == ref:
                continue
            parts[f"{label}: {lvl} (vs {ref})"] = (s == lvl).astype(float)
    X = pd.DataFrame(parts)
    return X.loc[:, X.std() > 0]


def fit_odds_ratios(con, seed: int = 7) -> tuple[pd.DataFrame, float, int]:
    """Returns (odds-ratio table, held-out AUC, n rows). Hold-out split is by patient to avoid leakage."""
    df = query(con, "SELECT * FROM index_stays").reset_index(drop=True)
    y = df["readmit_30d"].astype(float)
    X = sm.add_constant(_design(df))

    rng = np.random.default_rng(seed)
    subjects = df["subject_id"].unique()
    test_subj = set(rng.choice(subjects, size=int(len(subjects) * 0.25), replace=False))
    test = df["subject_id"].isin(test_subj).to_numpy()
    auc = float("nan")
    if y[test].nunique() > 1 and y[~test].nunique() > 1:
        m = sm.Logit(y[~test], X[~test]).fit(disp=0, maxiter=200)
        auc = roc_auc_score(y[test], m.predict(X[test]))

    full = sm.Logit(y, X).fit(disp=0, maxiter=200)
    ci = full.conf_int()
    out = pd.DataFrame({
        "term": full.params.index, "odds_ratio": np.exp(full.params.values),
        "ci_low": np.exp(ci[0].values), "ci_high": np.exp(ci[1].values), "p_value": full.pvalues.values,
    })
    out = out[out["term"] != "const"].reset_index(drop=True)
    out["significant"] = out["p_value"] < 0.05
    return out, auc, len(df)
