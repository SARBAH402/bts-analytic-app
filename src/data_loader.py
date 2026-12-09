import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import duckdb
import joblib
import pandas as pd
import pyarrow.parquet as pq
import streamlit as st
from huggingface_hub import hf_hub_download

HF_REPO_ID = "LESSONED/bts-models"

BI_PARQUET_FILENAME = "marts_bi.parquet"
CLASS_MODEL_FILE = "bts_class_logreg.joblib.gz"
CLASS_RESULTS_FILE = "bts_class_test_results.parquet"
TS_MODEL_FILE = "bts_ts_lgbm.joblib.gz"
TS_RESULTS_FILE = "bts_ts_test_results.parquet"
CLUST_MODEL_FILE = "bts_clust_kmeans.joblib.gz"
CLUST_RESULTS_FILE = "bts_clust_results.parquet"

REQUIRED_BI_COLUMNS = {
    "flight_date",
    "flight_year",
    "flight_month",
    "airline",
    "origin",
    "dest",
    "route",
    "haul_type",
    "total_flights",
    "total_cancelled",
    "total_diverted",
    "operated_flights",
    "total_dep_delay_15",
    "total_arr_delay_15",
    "total_carrier_delay_mins",
    "total_late_aircraft_delay_mins",
    "total_nas_delay_mins",
    "total_weather_delay_mins",
    "total_security_delay_mins",
    "total_delay_mins",
}


def get_hf_token() -> str:
    """Read HF_TOKEN from Streamlit Secrets first, then environment variables (Docker)."""
    token = None
    try:
        token = st.secrets.get("HF_TOKEN")
    except Exception:
        token = None

    if not token:
        token = os.getenv("HF_TOKEN")

    if not token or str(token).strip().startswith("hf_paste_"):
        raise RuntimeError(
            "Missing or placeholder HF_TOKEN. Set HF_TOKEN in .streamlit/secrets.toml "
            "(local / Streamlit Cloud) or pass -e HF_TOKEN=... (Docker)."
        )

    return str(token).strip()


def _validate_parquet(local_path: str, required_cols: set[str] | None = None) -> None:
    """Verify the downloaded Parquet is non-empty and matches any required schema."""
    metadata = pq.read_metadata(local_path)
    if metadata.num_rows == 0:
        raise ValueError(f"{Path(local_path).name} contains 0 rows.")

    if required_cols:
        actual_cols = set(pq.read_schema(local_path).names)
        missing = required_cols - actual_cols
        if missing:
            raise ValueError(
                f"{Path(local_path).name} is missing required columns: {sorted(missing)}"
            )


@st.cache_resource(show_spinner="Syncing dashboard mart from Hugging Face...")
def get_bi_parquet_path() -> str:
    """Download marts_bi.parquet once into cache, validate schema, and return POSIX path."""
    local_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=BI_PARQUET_FILENAME,
        repo_type="model",
        token=get_hf_token(),
    )
    _validate_parquet(local_path, REQUIRED_BI_COLUMNS)
    return Path(local_path).as_posix()


@st.cache_resource(show_spinner="Syncing evaluation artifact from Hugging Face...")
def get_artifact_parquet_path(filename: str) -> str:
    """Download and validate a cached Parquet artifact from LESSONED/bts-models."""
    local_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=filename,
        repo_type="model",
        token=get_hf_token(),
    )
    _validate_parquet(local_path)
    return Path(local_path).as_posix()


def _load_model_bundle(filename: str, required_keys: set[str]) -> dict[str, Any]:
    local_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=filename,
        repo_type="model",
        token=get_hf_token(),
    )
    bundle = joblib.load(local_path)
    if not isinstance(bundle, dict):
        raise TypeError(f"Expected dict bundle in {filename}, got {type(bundle).__name__}")
    missing = required_keys - set(bundle.keys())
    if missing:
        raise ValueError(f"{filename} is missing keys: {sorted(missing)}")
    return bundle


@st.cache_resource(show_spinner="Loading classification model...")
def load_class_bundle() -> dict[str, Any]:
    return _load_model_bundle(CLASS_MODEL_FILE, {"model", "feature_cols", "metrics"})


@st.cache_resource(show_spinner="Loading time-series forecasting model...")
def load_ts_bundle() -> dict[str, Any]:
    return _load_model_bundle(
        TS_MODEL_FILE, {"model", "feature_cols", "cat_categories", "metrics"}
    )


@st.cache_resource(show_spinner="Loading route clustering model...")
def load_clust_bundle() -> dict[str, Any]:
    return _load_model_bundle(
        CLUST_MODEL_FILE, {"model", "feature_cols", "n_clusters", "silhouette_score"}
    )


def query_parquet(sql: str, params: list[Any] | None = None) -> pd.DataFrame:
    """Execute a parameterized DuckDB query and close the connection immediately."""
    with duckdb.connect(database=":memory:") as con:
        if params:
            return con.execute(sql, params).df()
        return con.execute(sql).df()


@st.cache_data(show_spinner=False)
def get_filter_options(parquet_path: str) -> dict[str, list[Any]]:
    """Fetch sorted slicer values once from the cached dashboard Parquet."""
    with duckdb.connect(database=":memory:") as con:
        years = [
            int(r[0])
            for r in con.execute(
                "SELECT DISTINCT flight_year FROM read_parquet(?) ORDER BY flight_year",
                [parquet_path],
            ).fetchall()
        ]
        months = [
            int(r[0])
            for r in con.execute(
                "SELECT DISTINCT flight_month FROM read_parquet(?) ORDER BY flight_month",
                [parquet_path],
            ).fetchall()
        ]
        airlines = [
            str(r[0])
            for r in con.execute(
                "SELECT DISTINCT airline FROM read_parquet(?) WHERE airline IS NOT NULL ORDER BY airline",
                [parquet_path],
            ).fetchall()
        ]
        origins = [
            str(r[0])
            for r in con.execute(
                "SELECT DISTINCT origin FROM read_parquet(?) WHERE origin IS NOT NULL ORDER BY origin",
                [parquet_path],
            ).fetchall()
        ]
        dests = [
            str(r[0])
            for r in con.execute(
                "SELECT DISTINCT dest FROM read_parquet(?) WHERE dest IS NOT NULL ORDER BY dest",
                [parquet_path],
            ).fetchall()
        ]

    return {
        "years": years,
        "months": months,
        "airlines": airlines,
        "origins": origins,
        "dests": dests,
    }