"""DuckDB connection + dataset loading."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SQL_DIR = ROOT / "sql"
DATA_DIR = ROOT / "data"


def load_dataset(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (patients, admissions, meta).  Priority: real MIMIC files > cached CSVs > generate."""
    data_dir = Path(data_dir)
    mimic_dir = data_dir / "mimic"
    if (mimic_dir / "ADMISSIONS.csv").exists():
        from .load_mimic import load_mimic
        return load_mimic(mimic_dir)

    if not (data_dir / "admissions.csv").exists():
        from .generate_data import main as generate_main
        generate_main(data_dir)

    time_cols = ["admittime", "dischtime", "ready_time"]
    patients = pd.read_csv(data_dir / "patients.csv")
    admissions = pd.read_csv(data_dir / "admissions.csv", parse_dates=time_cols)
    meta = json.loads((data_dir / "meta.json").read_text())
    return patients, admissions, meta


def build_connection(patients: pd.DataFrame, admissions: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.register("_patients", patients)
    con.register("_admissions", admissions)
    con.execute("CREATE TABLE patients AS SELECT * FROM _patients")
    con.execute("CREATE TABLE admissions AS SELECT * FROM _admissions")
    con.execute((SQL_DIR / "views.sql").read_text())
    return con


def query(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> pd.DataFrame:
    """Run SQL on a fresh cursor (safe to call from Streamlit's worker threads)."""
    return con.cursor().execute(sql, params or []).df()
