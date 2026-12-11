import calendar
import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import (
    CLASS_RESULTS_FILE,
    CLUST_RESULTS_FILE,
    TS_RESULTS_FILE,
    get_artifact_parquet_path,
    load_class_bundle,
    load_clust_bundle,
    load_ts_bundle,
    query_parquet,
)

MONTH_NAMES = {i: calendar.month_name[i] for i in range(1, 13)}
DOW_OPTIONS = [
    (1, "Monday"),
    (2, "Tuesday"),
    (3, "Wednesday"),
    (4, "Thursday"),
    (5, "Friday"),
    (6, "Saturday"),
    (7, "Sunday"),
]

WINDOW_DEFAULTS = {
    "Morning (05:00–11:49)": ("pct_morning", 850.0),
    "Afternoon (11:50–16:50)": ("pct_afternoon", 1415.0),
    "Evening (16:51–21:49)": ("pct_evening", 1915.0),
    "Red-Eye (21:50–04:59)": ("pct_red_eye", 2245.0),
}

CLUSTER_META = {
    0: {
        "name": "High-Severity Carrier & Weather Corridors",
        "tag": "Low Frequency · Deep Disruption",
        "color": "#EA580C",
        "summary": (
            "Lower overall delay rate (14.3% avg), but disruptions average 89.1 mins "
            "and are concentrated in Carrier (53.7%) and Weather (10.8%) causes."
        ),
    },
    1: {
        "name": "Airspace-Congested Hub Corridors",
        "tag": "NAS & Cancellation Risk",
        "color": "#2563EB",
        "summary": (
            "Elevated cancellation exposure (2.9% avg) with 38.3% of delay minutes "
            "driven by National Airspace System (NAS) congestion and flow control."
        ),
    },
    2: {
        "name": "High-Frequency Cascading Corridors",
        "tag": "Late-Aircraft Ripple Risk",
        "color": "#B91C1C",
        "summary": (
            "Highest delay incidence (20.9% avg) across high-volume routes, driven "
            "primarily by inbound Late Aircraft knock-on delays (48.2% share)."
        ),
    },
    3: {
        "name": "Extreme Cancellation & Volatile Corridors",
        "tag": "Severe Cancellation Outlier",
        "color": "#7C3AED",
        "summary": (
            "Outlier operational corridors exhibiting elevated cancellation rates "
            "and acute schedule disruption requiring targeted contingency buffers."
        ),
    },
}


def _get_cluster_meta(cluster_id: int) -> dict[str, str]:
    """Return metadata for any predicted cluster ID without raising KeyError."""
    return CLUSTER_META.get(
        int(cluster_id),
        {
            "name": f"Cluster {cluster_id} Corridors",
            "tag": f"Segment {cluster_id}",
            "color": "#64748B",
            "summary": "Operational segment profile derived from K-Means route clustering.",
        },
    )

# Exact right-column vertical budget: 116px KPI row + 28px gap = 144px
RIGHT_OFFSET = 144


def _get_time_block(hhmm: int) -> str:
    if 500 <= hhmm <= 1149:
        return "Morning"
    if 1150 <= hhmm <= 1650:
        return "Afternoon"
    if 1651 <= hhmm <= 2149:
        return "Evening"
    return "Red-Eye"


def _hhmm_to_rounded_hour(hhmm: int) -> int:
    hh = hhmm // 100
    mm = hhmm % 100
    return int(round(hh + mm / 60.0)) % 24


def _render_card_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="chart-title">{title}</div>
        <div class="chart-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_pair(
    left_card: tuple[str, str, str, str],
    right_card: tuple[str, str, str, str],
) -> None:
    """Render two equal-height KPI cards in one CSS grid."""
    l_title, l_val, l_sub, l_accent = left_card
    r_title, r_val, r_sub, r_accent = right_card
    st.markdown(
        f"""
        <div class="pred-kpi-wrap">
            <div class="pred-kpi-grid">
                <div class="pred-kpi-card" style="border-top: 3px solid {l_accent};">
                    <div class="pred-kpi-title">{l_title}</div>
                    <div class="pred-kpi-value" style="color: {l_accent};">{l_val}</div>
                    <div class="pred-kpi-sub">{l_sub}</div>
                </div>
                <div class="pred-kpi-card" style="border-top: 3px solid {r_accent};">
                    <div class="pred-kpi-title">{r_title}</div>
                    <div class="pred-kpi-value" style="color: {r_accent};">{r_val}</div>
                    <div class="pred-kpi-sub">{r_sub}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_context_footer(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div style="
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.6rem 0.8rem;
            font-size: 0.77rem;
            color: #475569;
            line-height: 1.4;
        ">
            <strong style="color: #1E293B;">{title}:</strong> {body}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# DuckDB Reference Lookups (keeps memory footprint small)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _get_class_reference(parquet_path: str) -> dict[str, Any]:
    airlines = query_parquet(
        """
        SELECT airline, AVG(airline_delay_rate_last_30) AS avg_rate
        FROM read_parquet(?)
        WHERE airline IS NOT NULL
        GROUP BY airline
        ORDER BY airline
        """,
        [parquet_path],
    )
    origins = query_parquet(
        """
        SELECT origin, AVG(origin_delay_rate_last_30) AS avg_rate
        FROM read_parquet(?)
        WHERE origin IS NOT NULL
        GROUP BY origin
        ORDER BY origin
        """,
        [parquet_path],
    )
    dests = query_parquet(
        """
        SELECT DISTINCT dest
        FROM read_parquet(?)
        WHERE dest IS NOT NULL
        ORDER BY dest
        """,
        [parquet_path],
    )
    routes = query_parquet(
        """
        SELECT route, MEDIAN(distance_miles) AS med_dist
        FROM read_parquet(?)
        WHERE route IS NOT NULL
        GROUP BY route
        """,
        [parquet_path],
    )
    return {
        "airlines": airlines["airline"].tolist(),
        "airline_rate_map": dict(zip(airlines["airline"], airlines["avg_rate"])),
        "origins": origins["origin"].tolist(),
        "origin_rate_map": dict(zip(origins["origin"], origins["avg_rate"])),
        "dests": dests["dest"].tolist(),
        "route_dist_map": dict(zip(routes["route"], routes["med_dist"])),
    }


@st.cache_data(show_spinner=False)
def _get_ts_airline_baseline(
    parquet_path: str, airline: str, window_col: str
) -> dict[str, float]:
    sql_airline = f"""
        SELECT
            MEDIAN(total_origin) AS total_origin,
            MEDIAN(total_dest) AS total_dest,
            MEDIAN(total_route) AS total_route,
            MEDIAN(avg_miles) AS avg_miles,
            MEDIAN(avg_dep_time) AS avg_dep_time,
            AVG(lag_day) AS lag_day,
            AVG(lag_7days) AS lag_7days,
            AVG(lag_30days) AS lag_30days,
            AVG(avg_7day_rolling) AS avg_7day_rolling,
            AVG(std_7day_rolling) AS std_7day_rolling,
            AVG(avg_30day_rolling) AS avg_30day_rolling,
            AVG(std_30day_rolling) AS std_30day_rolling,
            AVG(avg_90day_rolling) AS avg_90day_rolling,
            AVG(std_90day_rolling) AS std_90day_rolling,
            COUNT(*) AS n_rows
        FROM read_parquet(?)
        WHERE CAST(airline AS VARCHAR) = ? AND {window_col} >= 0.5
    """
    df = query_parquet(sql_airline, [parquet_path, airline])

    if df.empty or int(df.iloc[0]["n_rows"] or 0) == 0:
        sql_fallback = f"""
            SELECT
                MEDIAN(total_origin) AS total_origin,
                MEDIAN(total_dest) AS total_dest,
                MEDIAN(total_route) AS total_route,
                MEDIAN(avg_miles) AS avg_miles,
                MEDIAN(avg_dep_time) AS avg_dep_time,
                AVG(lag_day) AS lag_day,
                AVG(lag_7days) AS lag_7days,
                AVG(lag_30days) AS lag_30days,
                AVG(avg_7day_rolling) AS avg_7day_rolling,
                AVG(std_7day_rolling) AS std_7day_rolling,
                AVG(avg_30day_rolling) AS avg_30day_rolling,
                AVG(std_30day_rolling) AS std_30day_rolling,
                AVG(avg_90day_rolling) AS avg_90day_rolling,
                AVG(std_90day_rolling) AS std_90day_rolling,
                COUNT(*) AS n_rows
            FROM read_parquet(?)
            WHERE {window_col} >= 0.5
        """
        df = query_parquet(sql_fallback, [parquet_path])

    row = df.iloc[0]
    return {
        "total_origin": float(row["total_origin"] or 25.0),
        "total_dest": float(row["total_dest"] or 25.0),
        "total_route": float(row["total_route"] or 25.0),
        "avg_miles": float(row["avg_miles"] or 850.0),
        "avg_dep_time": float(row["avg_dep_time"] or 1300.0),
        "lag_day": float(row["lag_day"] or 0.18),
        "lag_7days": float(row["lag_7days"] or 0.18),
        "lag_30days": float(row["lag_30days"] or 0.18),
        "avg_7day_rolling": float(row["avg_7day_rolling"] or 0.18),
        "std_7day_rolling": float(row["std_7day_rolling"] or 0.14),
        "avg_30day_rolling": float(row["avg_30day_rolling"] or 0.18),
        "std_30day_rolling": float(row["std_30day_rolling"] or 0.14),
        "avg_90day_rolling": float(row["avg_90day_rolling"] or 0.18),
        "std_90day_rolling": float(row["std_90day_rolling"] or 0.14),
        "used_fallback": int(row["n_rows"] or 0) == 0,
    }


@st.cache_data(show_spinner=False)
def _get_clust_airlines(parquet_path: str) -> list[str]:
    df = query_parquet(
        "SELECT DISTINCT airline FROM read_parquet(?) WHERE airline IS NOT NULL ORDER BY airline",
        [parquet_path],
    )
    return df["airline"].tolist()


@st.cache_data(show_spinner=False)
def _get_clust_routes_for_airline(parquet_path: str, airline: str) -> pd.DataFrame:
    return query_parquet(
        """
        SELECT *
        FROM read_parquet(?)
        WHERE airline = ?
        ORDER BY total_flights DESC
        """,
        [parquet_path, airline],
    )


# ---------------------------------------------------------------------------
# Simulator 1: Flight Delay Risk (Logistic Regression)
# ---------------------------------------------------------------------------
def _render_classification_simulator() -> None:
    bundle = load_class_bundle()
    parquet_path = get_artifact_parquet_path(CLASS_RESULTS_FILE)
    ref = _get_class_reference(parquet_path)
    metrics = bundle["metrics"]
    threshold = float(metrics.get("default_threshold", 0.5))

    st.caption(
        f"Balanced Logistic Regression pipeline (TargetEncoder + StandardScaler) · "
        f"Holdout ROC-AUC: {metrics.get('test_roc_auc', 0):.4f} · F1: {metrics.get('test_f1', 0):.4f}"
    )

    left_height = 550
    chart_card_height = left_height - RIGHT_OFFSET
    left, right = st.columns([1.0, 1.15], gap="medium")

    with left:
        with st.container(border=True, height=left_height):
            _render_card_header(
                "Flight Scenario Inputs",
                "Select carrier, corridor, departure slot, and recent hub stress",
            )

            c1, c2, c3 = st.columns(3)
            with c1:
                airline = st.selectbox(
                    "Airline",
                    ref["airlines"],
                    index=ref["airlines"].index("UA") if "UA" in ref["airlines"] else 0,
                    key="cls_airline",
                )
            with c2:
                origin = st.selectbox(
                    "Origin",
                    ref["origins"],
                    index=ref["origins"].index("ORD") if "ORD" in ref["origins"] else 0,
                    key="cls_origin",
                )
            with c3:
                dest_default = ref["dests"].index("AUS") if "AUS" in ref["dests"] else 0
                dest = st.selectbox("Destination", ref["dests"], index=dest_default, key="cls_dest")

            route = f"{origin}-{dest}"
            default_dist = float(ref["route_dist_map"].get(route, 850.0))

            c4, c5 = st.columns(2)
            with c4:
                month_num = st.selectbox(
                    "Flight Month",
                    list(MONTH_NAMES.keys()),
                    index=6,
                    format_func=lambda m: MONTH_NAMES[m],
                    key="cls_month",
                )
            with c5:
                dow_num = st.selectbox(
                    "Day of Week",
                    [d[0] for d in DOW_OPTIONS],
                    index=4,
                    format_func=lambda d: dict(DOW_OPTIONS)[d],
                    key="cls_dow",
                )

            c6, c7, c8 = st.columns([1.2, 0.8, 1.0])
            with c6:
                dep_hour = st.slider("Hour (24h)", 0, 23, 18, key="cls_hour")
            with c7:
                dep_min = st.selectbox("Min", [0, 15, 30, 45], index=0, key="cls_min")
            with c8:
                distance_miles = st.number_input(
                    "Distance (mi)",
                    min_value=50.0,
                    max_value=5500.0,
                    value=min(max(default_dist, 50.0), 5500.0),
                    step=25.0,
                    key=f"cls_dist_{route}",
                )

            scheduled_dep_time = dep_hour * 100 + dep_min
            if scheduled_dep_time == 0:
                scheduled_dep_time = 1
            time_block = _get_time_block(scheduled_dep_time)

            default_orig_rate = float(ref["origin_rate_map"].get(origin, 0.18))
            default_air_rate = float(ref["airline_rate_map"].get(airline, 0.18))

            s1, s2 = st.columns(2)
            with s1:
                orig_rate_pct = st.slider(
                    f"{origin} Recent Delay (%)",
                    min_value=0.0,
                    max_value=80.0,
                    value=round(min(max(default_orig_rate * 100.0, 0.0), 80.0), 1),
                    step=0.5,
                    key=f"cls_orig_rate_{origin}",
                )
            with s2:
                air_rate_pct = st.slider(
                    f"{airline} Recent Delay (%)",
                    min_value=0.0,
                    max_value=80.0,
                    value=round(min(max(default_air_rate * 100.0, 0.0), 80.0), 1),
                    step=0.5,
                    key=f"cls_air_rate_{airline}",
                )

            _render_context_footer(
                "Model Contract",
                f"Block: {time_block} ({scheduled_dep_time:04d} local) · Route: {route}. "
                "Trained with class_weight='balanced', so scores center on the 50% threshold "
                "rather than raw 18.36% historical frequency.",
            )

    # Exact feature contract
    rounded_hour = _hhmm_to_rounded_hour(scheduled_dep_time)
    row = {
        "airline": airline,
        "origin": origin,
        "dest": dest,
        "distance_miles": float(distance_miles),
        "scheduled_dep_time": int(scheduled_dep_time),
        "route": route,
        "time_block": time_block,
        "month_sin": math.sin(2.0 * math.pi * month_num / 12.0),
        "month_cos": math.cos(2.0 * math.pi * month_num / 12.0),
        "dow_sin": math.sin(2.0 * math.pi * dow_num / 7.0),
        "dow_cos": math.cos(2.0 * math.pi * dow_num / 7.0),
        "hour_sin": math.sin(2.0 * math.pi * rounded_hour / 24.0),
        "hour_cos": math.cos(2.0 * math.pi * rounded_hour / 24.0),
        "origin_delay_rate_last_30": orig_rate_pct / 100.0,
        "airline_delay_rate_last_30": air_rate_pct / 100.0,
    }
    X = pd.DataFrame([row])[bundle["feature_cols"]]
    prob = float(bundle["model"].predict_proba(X)[0, 1])

    if prob >= 0.65:
        verdict, accent = "High Risk", "#B91C1C"
    elif prob >= threshold:
        verdict, accent = "Elevated Risk", "#EA580C"
    else:
        verdict, accent = "Low Risk", "#15803D"

    with right:
        _render_kpi_pair(
            ("Delay Risk Score", f"{prob * 100:.1f}%", f"Threshold: {threshold * 100:.0f}% (balanced)", accent),
            ("Operational Tier", verdict, f"{airline} · {route} · {time_block}", accent),
        )

        with st.container(border=True, height=chart_card_height):
            _render_card_header(
                "Departure-Hour Sensitivity Curve",
                "Delay risk across all 24 departure hours for this exact route",
            )

            hours = list(range(5, 24)) + [0, 1, 2, 3, 4]
            sweep_rows = []
            for h_val in hours:
                hhmm = h_val * 100 + dep_min
                if hhmm == 0:
                    hhmm = 1
                rh = _hhmm_to_rounded_hour(hhmm)
                r_copy = dict(row)
                r_copy["scheduled_dep_time"] = hhmm
                r_copy["time_block"] = _get_time_block(hhmm)
                r_copy["hour_sin"] = math.sin(2.0 * math.pi * rh / 24.0)
                r_copy["hour_cos"] = math.cos(2.0 * math.pi * rh / 24.0)
                sweep_rows.append(r_copy)

            X_sweep = pd.DataFrame(sweep_rows)[bundle["feature_cols"]]
            sweep_probs = bundle["model"].predict_proba(X_sweep)[:, 1] * 100.0
            hour_labels = [f"{h:02d}:00" for h in hours]

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=hour_labels,
                    y=sweep_probs,
                    mode="lines+markers",
                    name="Risk Score",
                    line=dict(color="#1E293B", width=2.2),
                    marker=dict(
                        size=[10 if h == dep_hour else 5 for h in hours],
                        color=[accent if h == dep_hour else "#64748B" for h in hours],
                    ),
                    hovertemplate="<b>%{x}</b><br>Delay Risk Score: %{y:.1f}%<extra></extra>",
                )
            )
            fig.add_hline(
                y=threshold * 100.0,
                line_dash="dot",
                line_color="#B91C1C",
                annotation_text="50% Threshold",
                annotation_position="top right",
            )
            fig.update_layout(
                height=285,
                margin=dict(l=45, r=20, t=15, b=30),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(showgrid=False, zeroline=False, tickangle=-45, automargin=True),
                yaxis=dict(
                    title="Risk Score (%)",
                    range=[0, 100],
                    ticksuffix="%",
                    showgrid=False,
                    zeroline=False,
                    automargin=True,
                ),
                font=dict(color="#1E293B"),
                showlegend=False,
            )
            st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# Simulator 2: Airline Delay Rate Forecast (LightGBM)
# ---------------------------------------------------------------------------
def _render_ts_simulator() -> None:
    bundle = load_ts_bundle()
    parquet_path = get_artifact_parquet_path(TS_RESULTS_FILE)
    metrics = bundle["metrics"]
    airlines = list(bundle["cat_categories"]["airline"])

    st.caption(
        f"LightGBM sub-day departure-block forecaster · "
        f"Holdout RMSE: {metrics.get('test_rmse', 0):.4f} · MAE: {metrics.get('test_mae', 0):.4f}"
    )

    left_height = 620
    chart_card_height = left_height - RIGHT_OFFSET
    left, right = st.columns([1.0, 1.15], gap="medium")

    with left:
        with st.container(border=True, height=left_height):
            _render_card_header(
                "Operating Window & Momentum Inputs",
                "Baseline lags auto-fill from the airline's recent holdout profile",
            )

            c1, c2 = st.columns(2)
            with c1:
                airline = st.selectbox(
                    "Airline",
                    airlines,
                    index=airlines.index("DL") if "DL" in airlines else 0,
                    key="ts_airline",
                )
            with c2:
                window_label = st.selectbox(
                    "Departure Window",
                    list(WINDOW_DEFAULTS.keys()),
                    index=2,
                    key="ts_window",
                )

            window_col, default_dep_hhmm = WINDOW_DEFAULTS[window_label]
            base = _get_ts_airline_baseline(parquet_path, airline, window_col)

            c3, c4 = st.columns(2)
            with c3:
                flight_month = st.selectbox(
                    "Month",
                    list(MONTH_NAMES.keys()),
                    index=6,
                    format_func=lambda m: MONTH_NAMES[m],
                    key="ts_month",
                )
            with c4:
                day_of_week = st.selectbox(
                    "Day of Week",
                    [d[0] for d in DOW_OPTIONS],
                    index=4,
                    format_func=lambda d: dict(DOW_OPTIONS)[d],
                    key="ts_dow",
                )

            preset_key = f"{airline}_{window_col}"

            c5, c6 = st.columns(2)
            with c5:
                active_routes = st.number_input(
                    "Active Routes in Window",
                    min_value=1,
                    max_value=500,
                    value=max(1, int(round(base["total_route"]))),
                    step=5,
                    key=f"ts_routes_{preset_key}",
                )
            with c6:
                avg_miles = st.number_input(
                    "Avg Stage Length (mi)",
                    min_value=100.0,
                    max_value=3500.0,
                    value=round(min(max(base["avg_miles"], 100.0), 3500.0), 0),
                    step=50.0,
                    key=f"ts_miles_{preset_key}",
                )

            l1, l2 = st.columns(2)
            with l1:
                lag_day_pct = st.slider(
                    "Prev Block Delay (%)",
                    0.0,
                    80.0,
                    value=round(min(max(base["lag_day"] * 100.0, 0.0), 80.0), 1),
                    step=0.5,
                    key=f"ts_lag1_{preset_key}",
                )
            with l2:
                lag_7_pct = st.slider(
                    "7-Day Lag Delay (%)",
                    0.0,
                    80.0,
                    value=round(min(max(base["lag_7days"] * 100.0, 0.0), 80.0), 1),
                    step=0.5,
                    key=f"ts_lag7_{preset_key}",
                )

            r1, r2 = st.columns(2)
            with r1:
                roll_7_pct = st.slider(
                    "7-Day Rolling Avg (%)",
                    0.0,
                    80.0,
                    value=round(min(max(base["avg_7day_rolling"] * 100.0, 0.0), 80.0), 1),
                    step=0.5,
                    key=f"ts_roll7_{preset_key}",
                )
            with r2:
                roll_30_pct = st.slider(
                    "30-Day Rolling Avg (%)",
                    0.0,
                    80.0,
                    value=round(min(max(base["avg_30day_rolling"] * 100.0, 0.0), 80.0), 1),
                    step=0.5,
                    key=f"ts_roll30_{preset_key}",
                )

            fallback_note = (
                " (network fallback used for inactive carrier)" if base["used_fallback"] else ""
            )
            _render_context_footer(
                "Rolling Volatility Anchors",
                f"30-day lag: {base['lag_30days'] * 100:.1f}% · "
                f"90-day avg: {base['avg_90day_rolling'] * 100:.1f}% · "
                f"30-day std: {base['std_30day_rolling'] * 100:.1f} pts{fallback_note}.",
            )

    avg_dep_time = base["avg_dep_time"] if base["avg_dep_time"] > 0 else default_dep_hhmm
    row = {
        "airline": airline,
        "flight_month": int(flight_month),
        "day_of_week": int(day_of_week),
        "total_origin": int(active_routes),
        "total_dest": int(active_routes),
        "total_route": int(active_routes),
        "avg_miles": float(avg_miles),
        "total_miles": float(active_routes) * float(avg_miles),
        "total_dep_time": float(active_routes) * float(avg_dep_time),
        "avg_dep_time": float(avg_dep_time),
        "pct_morning": 1.0 if window_col == "pct_morning" else 0.0,
        "pct_afternoon": 1.0 if window_col == "pct_afternoon" else 0.0,
        "pct_evening": 1.0 if window_col == "pct_evening" else 0.0,
        "pct_red_eye": 1.0 if window_col == "pct_red_eye" else 0.0,
        "lag_day": lag_day_pct / 100.0,
        "lag_7days": lag_7_pct / 100.0,
        "lag_30days": float(base["lag_30days"]),
        "avg_7day_rolling": roll_7_pct / 100.0,
        "std_7day_rolling": float(base["std_7day_rolling"]),
        "avg_30day_rolling": roll_30_pct / 100.0,
        "std_30day_rolling": float(base["std_30day_rolling"]),
        "avg_90day_rolling": float(base["avg_90day_rolling"]),
        "std_90day_rolling": float(base["std_90day_rolling"]),
    }

    X = pd.DataFrame([row])[bundle["feature_cols"]]
    X["airline"] = pd.Categorical(X["airline"], categories=airlines)
    pred_rate = float(np.clip(bundle["model"].predict(X)[0], 0.0, 1.0)) * 100.0
    delta_vs_30d = pred_rate - roll_30_pct

    accent = "#B91C1C" if pred_rate >= 25.0 else ("#EA580C" if pred_rate >= 18.0 else "#15803D")
    sign = "+" if delta_vs_30d >= 0 else ""
    d_color = "#B91C1C" if delta_vs_30d > 1.0 else ("#15803D" if delta_vs_30d < -1.0 else "#475569")

    with right:
        _render_kpi_pair(
            ("Forecast Delay Rate", f"{pred_rate:.1f}%", f"{airline} · {window_label.split(' ')[0]} · {MONTH_NAMES[flight_month]}", accent),
            ("vs 30-Day Baseline", f"{sign}{delta_vs_30d:.1f} pts", f"30-Day Avg: {roll_30_pct:.1f}%", d_color),
        )

        with st.container(border=True, height=chart_card_height):
            _render_card_header(
                "Forecast vs Recent Momentum Benchmarks",
                "Comparing LightGBM prediction against lagged and rolling delay rates",
            )

            labels = ["30-Day Avg", "7-Day Avg", "7-Day Lag", "Prev Block", "LGBM Forecast"]
            vals = [roll_30_pct, roll_7_pct, lag_7_pct, lag_day_pct, pred_rate]
            colors = ["#94A3B8", "#64748B", "#64748B", "#475569", accent]

            fig = go.Figure(
                go.Bar(
                    x=labels,
                    y=vals,
                    marker_color=colors,
                    text=[f"{v:.1f}%" for v in vals],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>Delay Rate: %{y:.2f}%<extra></extra>",
                )
            )
            fig.update_layout(
                height=355,
                margin=dict(l=45, r=20, t=20, b=25),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(showgrid=False, zeroline=False, automargin=True),
                yaxis=dict(
                    title="Delay Rate (%)",
                    range=[0, max(max(vals) * 1.25, 25.0)],
                    ticksuffix="%",
                    showgrid=False,
                    zeroline=False,
                    automargin=True,
                ),
                font=dict(color="#1E293B"),
                showlegend=False,
            )
            st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# Simulator 3: Route Risk Archetype (K-Means Clustering)
# ---------------------------------------------------------------------------
def _render_clustering_simulator() -> None:
    bundle = load_clust_bundle()
    parquet_path = get_artifact_parquet_path(CLUST_RESULTS_FILE)
    airlines = _get_clust_airlines(parquet_path)

    st.caption(
        f"StandardScaler + K-Means ({bundle['n_clusters']} clusters) · "
        f"15,635 airline-route profiles · Silhouette Score: {float(bundle['silhouette_score']):.4f}"
    )

    left_height = 595
    chart_card_height = left_height - RIGHT_OFFSET
    left, right = st.columns([1.0, 1.15], gap="medium")

    with left:
        with st.container(border=True, height=left_height):
            _render_card_header(
                "Route Profile & What-If Sliders",
                "Load a real airline-route profile, then tweak drivers to test cluster shifts",
            )

            p1, p2 = st.columns(2)
            with p1:
                airline = st.selectbox(
                    "Preset Airline",
                    airlines,
                    index=airlines.index("OO") if "OO" in airlines else 0,
                    key="cl_airline",
                )
            route_df = _get_clust_routes_for_airline(parquet_path, airline)
            route_list = route_df["route"].tolist()
            with p2:
                selected_route = st.selectbox("Preset Route", route_list, index=0, key=f"cl_route_{airline}")

            preset = route_df[route_df["route"] == selected_route].iloc[0]
            pkey = f"{airline}_{selected_route}"

            v1, v2 = st.columns(2)
            with v1:
                total_flights = st.number_input(
                    "Total Flights",
                    min_value=10,
                    max_value=100000,
                    value=int(preset["total_flights"]),
                    step=100,
                    key=f"cl_flt_{pkey}",
                )
            with v2:
                avg_depth = st.slider(
                    "Avg Delay Depth (mins)",
                    min_value=20.0,
                    max_value=250.0,
                    value=round(min(max(float(preset["avg_delay_depth"]), 20.0), 250.0), 1),
                    step=2.5,
                    key=f"cl_depth_{pkey}",
                )

            v3, v4 = st.columns(2)
            with v3:
                delay_rate_pct = st.slider(
                    "Delay Rate (%)",
                    min_value=0.0,
                    max_value=60.0,
                    value=round(min(max(float(preset["delay_rate"]) * 100.0, 0.0), 60.0), 1),
                    step=0.5,
                    key=f"cl_dr_{pkey}",
                )
            with v4:
                cancel_rate_pct = st.slider(
                    "Cancel Rate (%)",
                    min_value=0.0,
                    max_value=25.0,
                    value=round(min(max(float(preset["cancellation_rate"]) * 100.0, 0.0), 25.0), 2),
                    step=0.1,
                    key=f"cl_cr_{pkey}",
                )

            st.markdown(
                "<div style='font-size: 0.8rem; font-weight: 600; color: #475569;'>"
                "Delay Cause Mix (auto-normalized to 100%)</div>",
                unsafe_allow_html=True,
            )
            w1, w2 = st.columns(2)
            with w1:
                raw_carrier = st.slider(
                    "Carrier Weight",
                    0.0,
                    100.0,
                    value=round(float(preset["pct_carrier"]) * 100.0, 1),
                    step=1.0,
                    key=f"cl_car_{pkey}",
                )
            with w2:
                raw_late = st.slider(
                    "Late Aircraft Weight",
                    0.0,
                    100.0,
                    value=round(float(preset["pct_late_aicraft"]) * 100.0, 1),
                    step=1.0,
                    key=f"cl_late_{pkey}",
                )

            w3, w4 = st.columns(2)
            with w3:
                raw_nas = st.slider(
                    "NAS Weight",
                    0.0,
                    100.0,
                    value=round(float(preset["pct_nas"]) * 100.0, 1),
                    step=1.0,
                    key=f"cl_nas_{pkey}",
                )
            with w4:
                raw_weather = st.slider(
                    "Weather Weight",
                    0.0,
                    100.0,
                    value=round(float(preset["pct_weather"]) * 100.0, 1),
                    step=1.0,
                    key=f"cl_wea_{pkey}",
                )
            raw_sec = max(float(preset["pct_security"]) * 100.0, 0.0)

    total_w = raw_carrier + raw_late + raw_nas + raw_weather + raw_sec
    if total_w <= 0:
        pct_carrier, pct_late, pct_nas, pct_weather, pct_sec = 0.25, 0.25, 0.25, 0.25, 0.0
    else:
        pct_carrier = raw_carrier / total_w
        pct_late = raw_late / total_w
        pct_nas = raw_nas / total_w
        pct_weather = raw_weather / total_w
        pct_sec = raw_sec / total_w

    # Exact feature contract (preserves trained 'pct_late_aicraft' & 'severe_late_aicraft' keys)
    row = {
        "total_flights": float(total_flights),
        "cancellation_rate": cancel_rate_pct / 100.0,
        "delay_rate": delay_rate_pct / 100.0,
        "avg_delay_depth": float(avg_depth),
        "pct_weather": pct_weather,
        "pct_carrier": pct_carrier,
        "pct_nas": pct_nas,
        "pct_late_aicraft": pct_late,
        "pct_security": pct_sec,
        "severe_weather": avg_depth * pct_weather,
        "severe_carrier": avg_depth * pct_carrier,
        "severe_nas": avg_depth * pct_nas,
        "severe_late_aicraft": avg_depth * pct_late,
        "severe_security": avg_depth * pct_sec,
    }
    X = pd.DataFrame([row])[bundle["feature_cols"]]
    pred_cluster = int(bundle["model"].predict(X)[0])
    distances = bundle["model"].transform(X)[0]
    meta = _get_cluster_meta(pred_cluster)

    historical_cluster = int(preset["cluster"])
    status = (
        "Matches Historical"
        if pred_cluster == historical_cluster
        else f"Shifted from Cluster {historical_cluster}"
    )

    with right:
        _render_kpi_pair(
            ("Assigned Archetype", f"Cluster {pred_cluster}", meta["tag"], meta["color"]),
            ("Centroid Distance", f"{float(distances[pred_cluster]):.2f}", f"{airline} {selected_route} · {status}", meta["color"]),
        )

        with st.container(border=True, height=chart_card_height):
            _render_card_header(meta["name"], meta["summary"])

            inv_d = 1.0 / np.maximum(distances, 1e-6)
            prox_pct = 100.0 * inv_d / inv_d.sum()

            c_labels = [
                f"Cluster {i}: {_get_cluster_meta(i)['tag']}" for i in range(len(distances))
            ]
            c_colors = [
                _get_cluster_meta(i)["color"] if i == pred_cluster else "#CBD5E1"
                for i in range(len(distances))
            ]

            fig = go.Figure(
                go.Bar(
                    y=c_labels,
                    x=prox_pct,
                    orientation="h",
                    marker_color=c_colors,
                    text=[f"{p:.1f}% (d={d:.2f})" for p, d in zip(prox_pct, distances)],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Relative Proximity: %{x:.1f}%<extra></extra>",
                )
            )
            fig.update_layout(
                height=315,
                margin=dict(l=10, r=70, t=15, b=20),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(
                    title="Relative Centroid Proximity (%)",
                    range=[0, max(float(prox_pct.max()) * 1.35, 50.0)],
                    ticksuffix="%",
                    showgrid=False,
                    zeroline=False,
                    automargin=True,
                ),
                yaxis=dict(autorange="reversed", showgrid=False, zeroline=False, automargin=True),
                font=dict(color="#1E293B"),
                showlegend=False,
            )
            st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# Tab Entry Point
# ---------------------------------------------------------------------------
def render_predictor() -> None:
    mode = st.radio(
        "Select Predictive Model",
        [
            "Flight Delay Risk (Logistic Regression)",
            "Airline Window Forecast (LightGBM)",
            "Route Risk Archetype (K-Means)",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )

    st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)

    if mode.startswith("Flight Delay Risk"):
        _render_classification_simulator()
    elif mode.startswith("Airline Window Forecast"):
        _render_ts_simulator()
    else:
        _render_clustering_simulator()