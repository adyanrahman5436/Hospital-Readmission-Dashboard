"""Synthetic hospital data generator (MIMIC-III-style schema).

Why synthetic?  The MIMIC-III *demo* has only ~100 patients / ~130 admissions, far too
few to say anything statistically meaningful about readmissions, and CMS public files are
hospital-level aggregates (no patient rows).  This generator produces ~20k admissions
with realistic structure so the full SQL -> pandas -> Streamlit pipeline can be exercised.

IMPORTANT: every relationship in this data (e.g. "CHF patients readmit more") is put there
by construction.  Findings on synthetic data demonstrate the *method*, not clinical truth.
Swap in real data with ``src/load_mimic.py``.

Run:  python -m src.generate_data
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW_START = pd.Timestamp("2023-01-01")
WINDOW_END = pd.Timestamp("2024-12-31")

# name: (share of admissions, readmission logit shift, mean clinical LOS in days)
DX = {
    "Heart Failure": (0.14, 0.55, 5.2),
    "COPD": (0.10, 0.40, 4.6),
    "Pneumonia": (0.11, 0.15, 4.8),
    "Sepsis": (0.08, 0.35, 7.5),
    "Acute MI": (0.07, -0.05, 4.0),
    "Stroke": (0.06, 0.00, 5.8),
    "Diabetes Complications": (0.06, 0.20, 4.1),
    "Hip/Knee Replacement": (0.08, -0.80, 3.0),
    "GI / Abdominal": (0.10, 0.00, 3.9),
    "Other": (0.20, -0.10, 3.8),
}
DX_NAMES = list(DX)
DX_P = np.array([v[0] for v in DX.values()])
DX_P = DX_P / DX_P.sum()

ADM_TYPE_SHIFT = {"EMERGENCY": 0.35, "URGENT": 0.15, "ELECTIVE": -0.40}
DISPO_SHIFT = {"Home": 0.0, "Home Health": 0.15, "SNF": 0.35, "Rehab": 0.10, "AMA": 0.70, "Expired": 0.0}
INS_SHIFT = {"Medicare": 0.10, "Medicaid": 0.30, "Private": 0.0, "Self-pay": 0.15}

# median hours between "clinically ready" and physically leaving, by destination
DELAY_MEDIAN_H = {"Home": 2.0, "Home Health": 9.0, "SNF": 30.0, "Rehab": 24.0, "AMA": 0.0, "Expired": 0.0}

INTERCEPT = -3.7  # tuned so overall 30-day readmission lands around 15-17%


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def _lognormal_with_mean(rng, mean: float, sigma: float) -> float:
    return float(rng.lognormal(np.log(mean) - sigma**2 / 2, sigma))


def _pick(rng, weights: dict[str, float]) -> str:
    keys = list(weights)
    p = np.array([weights[k] for k in keys], dtype=float)
    return keys[rng.choice(len(keys), p=p / p.sum())]


def generate(n_patients: int = 18000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n_days = (WINDOW_END - WINDOW_START).days

    # Seasonal (winter peak) + weekday arrival pattern for each patient's first admission
    days = np.arange(n_days)
    dow = (WINDOW_START + pd.to_timedelta(days, unit="D")).dayofweek.to_numpy()
    w = (1 + 0.18 * np.cos(2 * np.pi * (days - 15) / 365)) * np.where(dow >= 5, 0.85, 1.0)
    w = w / w.sum()

    age0 = np.clip(rng.gamma(8, 7, n_patients) + 8, 18, 95)
    gender = rng.choice(["F", "M"], n_patients, p=[0.52, 0.48])
    ethnicity = rng.choice(
        ["White", "Hispanic", "Black", "Asian", "Other"], n_patients, p=[0.40, 0.30, 0.20, 0.07, 0.03]
    )
    comorb = rng.poisson(0.5 + 0.04 * np.clip(age0 - 30, 0, None))
    frailty = rng.normal(0, 0.45, n_patients)
    first_day = rng.choice(n_days, n_patients, p=w)

    ins_by_patient = []
    for a in age0:
        if a >= 65:
            ins_by_patient.append(_pick(rng, {"Medicare": 0.82, "Medicaid": 0.06, "Private": 0.10, "Self-pay": 0.02}))
        else:
            ins_by_patient.append(_pick(rng, {"Medicare": 0.06, "Medicaid": 0.26, "Private": 0.52, "Self-pay": 0.16}))

    rows = []
    for i in range(n_patients):
        t = WINDOW_START + pd.Timedelta(days=int(first_day[i]), hours=int(np.clip(rng.normal(14, 5), 0, 23)))
        first_time = t
        history: list[pd.Timestamp] = []
        hidden_prior = int(rng.poisson(0.2 + 0.12 * comorb[i]))
        force_unplanned, last_dx = False, None
        ins = ins_by_patient[i]

        while t < WINDOW_END:
            dx = last_dx if (force_unplanned and last_dx and rng.random() < 0.5) else DX_NAMES[rng.choice(len(DX_NAMES), p=DX_P)]
            if dx == "Hip/Knee Replacement":
                tw = {"ELECTIVE": 0.85, "URGENT": 0.05, "EMERGENCY": 0.10}
            else:
                tw = {"EMERGENCY": 0.78, "URGENT": 0.15, "ELECTIVE": 0.07}
            if force_unplanned:
                tw.pop("ELECTIVE")
            adm_type = _pick(rng, tw)

            age = age0[i] + (t - first_time).days / 365.25
            icu_p = 0.05 + 0.02 * comorb[i] + {"Sepsis": 0.30, "Acute MI": 0.12, "Heart Failure": 0.06}.get(dx, 0)
            icu = int(rng.random() < min(icu_p, 0.7))

            mean_los = DX[dx][2] * (1 + 0.04 * comorb[i]) * (1.25 if icu else 1.0) * (1.1 if adm_type == "EMERGENCY" else 1.0)
            clin_los = float(np.clip(_lognormal_with_mean(rng, mean_los, 0.55), 0.5, 40))
            ready = t + pd.Timedelta(hours=clin_los * 24)

            dw = {"Home": 0.64, "Home Health": 0.14, "SNF": 0.10, "Rehab": 0.04, "AMA": 0.015, "Expired": 0.012}
            if age >= 75:
                dw["SNF"] *= 2.0; dw["Home Health"] *= 1.3
            elif age < 50:
                dw["SNF"] *= 0.3; dw["Home"] *= 1.1
            if dx == "Hip/Knee Replacement":
                dw["Rehab"] *= 6; dw["SNF"] *= 2; dw["Expired"] *= 0.1
            elif dx == "Stroke":
                dw["Rehab"] *= 5; dw["SNF"] *= 2.5
            elif dx == "Sepsis":
                dw["Expired"] *= 4; dw["SNF"] *= 1.6
            elif dx == "Acute MI":
                dw["Expired"] *= 2
            if icu:
                dw["Expired"] *= 2.5
            dispo = _pick(rng, dw)

            # Discharge delay: SNF/Rehab placement is slow, weekends are slow, Medicaid/self-pay placement is slower
            med = DELAY_MEDIAN_H[dispo]
            if dispo in ("SNF", "Rehab") and ins in ("Medicaid", "Self-pay"):
                med *= 1.4
            if ready.dayofweek >= 5:
                med *= 1.35
            delay_h = 0.0 if med == 0 else float(np.clip(rng.lognormal(np.log(med), 0.75), 0.25, 168))
            disch = ready + pd.Timedelta(hours=delay_h)

            prior = sum(1 for h in history if (t - h).days <= 365)
            if (t - first_time).days < 365:
                prior += hidden_prior

            rows.append(dict(
                subject_id=10000 + i, admittime=t, dischtime=disch, ready_time=ready,
                admission_type=adm_type, insurance=ins, discharge_location=dispo,
                primary_dx_group=dx, age=round(age, 1), comorbidity_count=int(comorb[i]),
                icu_stay=icu, prior_admits_12m=prior, hospital_expire_flag=int(dispo == "Expired"),
            ))
            history.append(t)

            if dispo == "Expired":
                break

            logit = (
                INTERCEPT + frailty[i] + 0.018 * (age - 65) + 0.22 * comorb[i] + 0.30 * min(prior, 5)
                + DX[dx][1] + ADM_TYPE_SHIFT[adm_type] + DISPO_SHIFT[dispo] + INS_SHIFT[ins]
                + 0.04 * min(clin_los, 15) + 0.20 * icu
            )
            if rng.random() < _sigmoid(logit):
                gap = min(30.0, 0.5 + rng.exponential(9))
                t = disch + pd.Timedelta(days=gap)
                force_unplanned, last_dx = True, dx
            elif rng.random() < 0.30 + 0.05 * min(comorb[i], 4):
                t = disch + pd.Timedelta(days=31 + rng.exponential(110))
                force_unplanned, last_dx = False, None
            else:
                break

    adm = pd.DataFrame(rows).sort_values("admittime").reset_index(drop=True)
    for c in ("admittime", "dischtime", "ready_time"):
        adm[c] = adm[c].dt.floor("min")
    adm.insert(0, "hadm_id", 200000 + np.arange(len(adm)))

    patients = pd.DataFrame({
        "subject_id": 10000 + np.arange(n_patients),
        "gender": gender,
        "ethnicity": ethnicity,
        "birth_year": (WINDOW_START.year + first_day / 365.25 - age0).round().astype(int),
    })
    used = adm["subject_id"].unique()
    patients = patients[patients["subject_id"].isin(used)].reset_index(drop=True)
    return patients, adm


def main(out_dir: str | Path = "data", **kwargs) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    patients, adm = generate(**kwargs)
    patients.to_csv(out / "patients.csv", index=False)
    adm.to_csv(out / "admissions.csv", index=False)
    (out / "meta.json").write_text(json.dumps({
        "source": "synthetic",
        "delay_source": "simulated",
        "note": "Synthetic data in MIMIC-III-like schema. All relationships are generated by construction.",
    }, indent=2))
    print(f"Wrote {len(adm):,} admissions for {len(patients):,} patients to {out}/")


if __name__ == "__main__":
    main()
