# 🏥 Hospital Readmission & Bed Bottleneck Dashboard

An interactive Streamlit app that answers two operational questions a hospital COO or quality director actually asks:

1. **Who comes back within 30 days?** Which demographics, admission types, diagnoses, and length-of-stay patterns are most associated with unplanned readmission?
2. **What is a discharge delay worth?** If we cut the gap between "clinically ready" and "actually left" by X%, how many beds do we free and how many over-capacity days do we avoid?

**Live demo:** `<add your Streamlit Community Cloud link here>`

## Stack
| Layer | Tool |
|---|---|
| Storage / SQL | **DuckDB** (in-process; window functions for readmission logic, range-join for bed census) |
| Wrangling | **pandas** |
| Statistics | **statsmodels** (logistic regression, odds ratios, CIs), **scikit-learn** (AUC) |
| App | **Streamlit** + **Plotly** |
| Quality | **pytest** (SQL logic verified on hand-built patients + headless app test) |

## What's inside
```
app.py                  Streamlit dashboard (5 tabs)
sql/views.sql           stays + index_stays views: LEAD() window fn, readmission flag, cohort exclusions
sql/daily_census.sql    bed-hours census with a what-if discharge-delay parameter
src/generate_data.py    synthetic MIMIC-style data generator (≈30k admissions)
src/load_mimic.py       adapter for real MIMIC-III / MIMIC-III demo CSVs
src/queries.py          readmission-by-factor queries, Wilson CIs, driver ranking
src/modeling.py         multivariable logistic regression (patient-level hold-out AUC)
src/simulation.py       scenario engine + sensitivity sweep
tests/                  pytest suite
```

## Run it
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py        # data is generated automatically on first launch (~5 s)
pytest -q                   # optional
```
Deploy free on [Streamlit Community Cloud](https://streamlit.io/cloud): push to GitHub → "New app" → pick `app.py`.

## Methodology 
- **Readmission definition** (CMS-style): next admission ≤ 30 days after discharge and *non-elective*. Index stays exclude in-hospital deaths, AMA discharges, and discharges in the last 30 days of data (right-censoring).
- **Driver analysis:** (a) univariate rate gaps with 95% Wilson CIs; (b) multivariable logistic regression to separate correlated factors (e.g. age vs. comorbidities). AUC is measured on a **patient-level** hold-out to avoid leakage across repeat admissions.
- **Simulation:** each stay's discharge is moved earlier by `X% × (discharge − ready time)`. Daily census = Σ bed-hours occupied ÷ 24. Outputs: beds freed, occupancy, days above an occupancy threshold, extra admissions supportable, and $ value under a user-set assumption. Scope toggles let you target SNF/Rehab placements or weekends only.
- **Limits:** demand is held constant; associations are not causal; discharge delay is not modeled as a readmission cause.

## ⚠️ About the data 
The CMS public files are hospital-level aggregates (no patient rows), and the MIMIC-III *demo* has only ~100 patients, too few for stable statistics. So the deployed app uses **synthetic data in the MIMIC-III schema**, and every pattern in it (e.g. heart failure → higher readmission) is built into the generator. It demonstrates the pipeline and method, **not clinical findings**. The app displays a banner saying so.

To run on real data: download the [MIMIC-III demo](https://physionet.org/content/mimiciii-demo/) (no credentialing needed), drop `ADMISSIONS.csv` + `PATIENTS.csv` (+ optional `ICUSTAYS.csv`) into `data/mimic/`, and restart. The app auto-detects it. With real MIMIC, discharge-ready time doesn't exist, so delay is an **assumed** per-destination value (documented in `src/load_mimic.py`); the readmission analysis is fully real. With full MIMIC-III/IV (credentialed access) the same code scales to tens of thousands of admissions.

## Ideas for possible growth
- Add real HRRP excess-readmission ratios from CMS Hospital Compare for benchmarking by Texas hospital.
- Predict readmission risk per patient (gradient boosting + SHAP) with a "who to target" worklist.
- Model demand surges (winter peak) with Monte Carlo and compare against staffed-bed scenarios.
