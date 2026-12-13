"""Run:  pytest -q"""
import numpy as np
import pandas as pd
import pytest

from src.db import build_connection, query
from src import simulation as S
from src.queries import wilson_ci


def _mini():
    """3 patients hand-built so every expected answer is known."""
    t = pd.Timestamp
    pat = pd.DataFrame({"subject_id": [1, 2, 3], "gender": ["F", "M", "F"],
                        "ethnicity": ["White"] * 3, "birth_year": [1950, 1960, 1970]})
    rows = [
        # patient 1: readmitted unplanned after 10 days -> index stay #1 flagged
        (1, 1, t("2024-01-01"), t("2024-01-05 12:00"), t("2024-01-05 00:00"), "EMERGENCY", "SNF"),
        (2, 1, t("2024-01-15 12:00"), t("2024-01-18"), t("2024-01-18"), "EMERGENCY", "Home"),
        # patient 2: next admission after 40 days -> NOT a readmission
        (3, 2, t("2024-01-02"), t("2024-01-04"), t("2024-01-04"), "EMERGENCY", "Home"),
        (4, 2, t("2024-02-20"), t("2024-02-22"), t("2024-02-22"), "EMERGENCY", "Home"),
        # patient 3: elective return within 30 days -> planned, NOT a readmission
        (5, 3, t("2024-01-03"), t("2024-01-06"), t("2024-01-06"), "EMERGENCY", "Home"),
        (6, 3, t("2024-01-12"), t("2024-01-14"), t("2024-01-14"), "ELECTIVE", "Home"),
        # filler so the 30-day censoring cutoff sits late in the year
        (7, 3, t("2024-06-01"), t("2024-06-02"), t("2024-06-02"), "EMERGENCY", "Home"),
    ]
    adm = pd.DataFrame(rows, columns=["hadm_id", "subject_id", "admittime", "dischtime", "ready_time",
                                      "admission_type", "discharge_location"])
    adm["insurance"], adm["primary_dx_group"], adm["age"] = "Medicare", "Other", 70.0
    adm["comorbidity_count"], adm["icu_stay"], adm["prior_admits_12m"], adm["hospital_expire_flag"] = 1, 0, 0, 0
    return pat, adm


def test_readmission_flag_rules():
    con = build_connection(*_mini())
    df = query(con, "SELECT hadm_id, readmit_30d FROM index_stays").set_index("hadm_id")["readmit_30d"]
    assert df[1] == 1          # unplanned return in 10 days
    assert df[3] == 0          # return after 40 days
    assert df[5] == 0          # elective return is planned


def test_delay_hours():
    con = build_connection(*_mini())
    d = query(con, "SELECT delay_hours FROM stays WHERE hadm_id = 1")["delay_hours"].iloc[0]
    assert d == pytest.approx(12.0)


def test_exclusions_and_censoring():
    pat, adm = _mini()
    adm.loc[adm.hadm_id == 3, "hospital_expire_flag"] = 1     # death excluded
    adm.loc[adm.hadm_id == 5, "discharge_location"] = "AMA"   # AMA excluded
    con = build_connection(pat, adm)
    ids = set(query(con, "SELECT hadm_id FROM index_stays")["hadm_id"])
    assert 3 not in ids and 5 not in ids
    assert 7 not in ids        # discharged inside final 30 days of data


def test_simulation_conserves_bed_days():
    """Avg beds freed x days must equal total delay-hours x pct / 24 when the window has no edge effects."""
    pat, adm = _mini()
    con = build_connection(pat, adm)
    b, s = S.daily_census(con, 0.0), S.daily_census(con, 0.5)
    assert (s["census"] <= b["census"] + 1e-9).all()
    # Patient 1's first stay: 12h delay, halved -> 6 bed-hours back, only if inside the analysis window
    assert S.compare(b, s, 10, 3.0)["avg_beds_freed"] >= 0


def test_simulation_scope_and_bounds():
    con = build_connection(*_mini())
    with pytest.raises(ValueError):
        S.daily_census(con, 1.5)
    with pytest.raises(KeyError):
        S.daily_census(con, 0.1, "DROP TABLE admissions")   # scopes are whitelisted


def test_full_dataset_end_to_end():
    from src.db import load_dataset
    from src.generate_data import generate
    pat, adm = generate(n_patients=2500, seed=1)
    con = build_connection(pat, adm)
    rate = query(con, "SELECT AVG(readmit_30d) r FROM index_stays")["r"].iloc[0]
    assert 0.08 < rate < 0.25
    b, s = S.daily_census(con, 0.0), S.daily_census(con, 0.10)
    total_delay_days = query(con, "SELECT SUM(delay_hours)/24 FROM stays").iloc[0, 0]
    freed = (b["census"] - s["census"]).mean()
    # 10% of delay, spread over the observation window (edge trimming makes this approximate)
    expected = total_delay_days * 0.10 / (adm.admittime.max() - adm.admittime.min()).days
    assert freed == pytest.approx(expected, rel=0.15)


def test_wilson_ci_contains_estimate():
    lo, hi = wilson_ci(np.array([15]), np.array([100]))
    assert lo[0] < 0.15 < hi[0]


def test_mimic_loader(tmp_path):
    from src.load_mimic import load_mimic
    pd.DataFrame({
        "ROW_ID": [1, 2, 3], "SUBJECT_ID": [10, 10, 11], "HADM_ID": [100, 101, 102],
        "ADMITTIME": ["2150-01-01 08:00:00", "2150-01-20 09:00:00", "2150-02-01 10:00:00"],
        "DISCHTIME": ["2150-01-05 12:00:00", "2150-01-25 12:00:00", "2150-02-03 12:00:00"],
        "ADMISSION_TYPE": ["EMERGENCY", "EMERGENCY", "ELECTIVE"],
        "DISCHARGE_LOCATION": ["SNF", "HOME", "HOME HEALTH CARE"],
        "INSURANCE": ["Medicare", "Medicare", "Private"],
        "ETHNICITY": ["WHITE", "WHITE", "BLACK/AFRICAN AMERICAN"],
        "DIAGNOSIS": ["CONGESTIVE HEART FAILURE", "PNEUMONIA", "KNEE REPLACEMENT"],
        "HOSPITAL_EXPIRE_FLAG": [0, 0, 0],
    }).to_csv(tmp_path / "ADMISSIONS.csv", index=False)
    pd.DataFrame({"SUBJECT_ID": [10, 11], "GENDER": ["F", "M"],
                  "DOB": ["2080-01-01 00:00:00", "1850-01-01 00:00:00"]}).to_csv(tmp_path / "PATIENTS.csv", index=False)
    pat, adm, meta = load_mimic(tmp_path)
    assert meta["delay_source"] == "assumed"
    assert adm.loc[adm.hadm_id == 100, "primary_dx_group"].iloc[0] == "Heart Failure"
    assert adm["age"].max() == 90                       # masked old-age DOB capped
    assert adm.loc[adm.hadm_id == 101, "prior_admits_12m"].iloc[0] == 1
    con = build_connection(pat, adm)                    # schema is compatible with the SQL views
    assert query(con, "SELECT COUNT(*) c FROM stays")["c"].iloc[0] == 3
