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

FEATURE_LABELS = {
    "total_flights": "Total Flights",
    "cancellation_rate": "Cancel Rate",
    "delay_rate": "Delay Rate",
    "avg_delay_depth": "Avg Depth (m)",
    "pct_weather": "Weather %",
    "pct_carrier": "Carrier %",
    "pct_nas": "NAS %",
    "pct_late_aicraft": "Late Aircraft %",
    "pct_security": "Security %",
    "severe_weather": "Weather Sev.",
    "severe_carrier": "Carrier Sev.",
    "severe_nas": "NAS Sev.",
    "severe_late_aicraft": "Late Aircraft Sev.",
    "severe_security": "Security Sev.",
}

CLUSTER_NAMES = {
    0: "Cluster 0 · Carrier & Weather",
    1: "Cluster 1 · Airspace Hubs",
    2: "Cluster 2 · Security Outliers",
    3: "Cluster 3 · Cascading Routes",
}


def _render_card_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="chart-title">{title}</div>
        <div class="chart-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True,
    )


def _render_audit_kpi(title: str, value: str, subtitle: str, accent: str = "#1E293B") -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="
            border-top: 3px solid {accent};
            height: 112px;
            padding: 0.7rem 0.85rem;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            gap: 3px;
            box-sizing: border-box;
        ">
            <div class="kpi-title" style="margin-bottom: 0; font-size: 0.8rem;">{title}</div>
            <div style="color: {accent}; font-size: 1.55rem; font-weight: 700; line-height: 1.2;">{value}</div>
            <div style="font-size: 0.73rem; color: #64748B; line-height: 1.2;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_governance_note(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div style="
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #1E293B;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin-top: 0.5rem;
            font-size: 0.82rem;
            color: #334155;
            line-height: 1.48;
        ">
            <strong style="color: #1E293B;">{title}:</strong> {body}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# DuckDB Queries: Classification Audit
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _fetch_class_confusion(parquet_path: str, threshold: float) -> dict[str, int]:
    df = query_parquet(
        """
        SELECT
            SUM(CASE WHEN actual_delay = 1 AND delay_probability >= ? THEN 1 ELSE 0 END) AS tp,
            SUM(CASE WHEN actual_delay = 0 AND delay_probability >= ? THEN 1 ELSE 0 END) AS fp,
            SUM(CASE WHEN actual_delay = 1 AND delay_probability < ? THEN 1 ELSE 0 END) AS fn,
            SUM(CASE WHEN actual_delay = 0 AND delay_probability < ? THEN 1 ELSE 0 END) AS tn,
            COUNT(*) AS n_rows
        FROM read_parquet(?)
        """,
        [threshold, threshold, threshold, threshold, parquet_path],
    )
    row = df.iloc[0]
    return {
        "tp": int(row["tp"] or 0),
        "fp": int(row["fp"] or 0),
        "fn": int(row["fn"] or 0),
        "tn": int(row["tn"] or 0),
        "n_rows": int(row["n_rows"] or 0),
    }


@st.cache_data(show_spinner=False)
def _fetch_class_deciles(parquet_path: str) -> pd.DataFrame:
    return query_parquet(
        """
        WITH ranked AS (
            SELECT
                actual_delay,
                delay_probability,
                NTILE(10) OVER (ORDER BY delay_probability) AS decile
            FROM read_parquet(?)
        )
        SELECT
            decile,
            COUNT(*) AS flights,
            AVG(delay_probability) * 100.0 AS avg_risk_score,
            AVG(actual_delay) * 100.0 AS actual_delay_rate
        FROM ranked
        GROUP BY decile
        ORDER BY decile
        """,
        [parquet_path],
    )


@st.cache_data(show_spinner=False)
def _fetch_class_by_block(parquet_path: str, threshold: float) -> pd.DataFrame:
    return query_parquet(
        """
        SELECT
            time_block,
            COUNT(*) AS flights,
            ROUND(AVG(actual_delay) * 100.0, 2) AS actual_delay_pct,
            ROUND(AVG(delay_probability) * 100.0, 2) AS avg_risk_score_pct,
            ROUND(
                100.0 * SUM(CASE WHEN actual_delay = 1 AND delay_probability >= ? THEN 1 ELSE 0 END)
                / NULLIF(SUM(CASE WHEN actual_delay = 1 THEN 1 ELSE 0 END), 0),
                1
            ) AS recall_pct,
            ROUND(
                100.0 * SUM(CASE WHEN actual_delay = 1 AND delay_probability >= ? THEN 1 ELSE 0 END)
                / NULLIF(SUM(CASE WHEN delay_probability >= ? THEN 1 ELSE 0 END), 0),
                1
            ) AS precision_pct
        FROM read_parquet(?)
        GROUP BY time_block
        ORDER BY actual_delay_pct DESC
        """,
        [threshold, threshold, threshold, parquet_path],
    )


# ---------------------------------------------------------------------------
# DuckDB Queries: Time-Series Audit
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _get_ts_audit_airlines(parquet_path: str) -> list[str]:
    df = query_parquet(
        """
        SELECT DISTINCT CAST(airline AS VARCHAR) AS airline
        FROM read_parquet(?)
        WHERE airline IS NOT NULL
        ORDER BY airline
        """,
        [parquet_path],
    )
    return df["airline"].tolist()


@st.cache_data(show_spinner=False)
def _fetch_ts_summary(parquet_path: str, airline: str | None) -> dict[str, float]:
    where_sql = "WHERE CAST(airline AS VARCHAR) = ?" if airline else ""
    params: list[Any] = [parquet_path, airline] if airline else [parquet_path]
    df = query_parquet(
        f"""
        SELECT
            COUNT(*) AS n_windows,
            SQRT(AVG(POWER(actual_delay_rate - predicted_delay_rate, 2))) AS rmse,
            AVG(ABS(actual_delay_rate - predicted_delay_rate)) AS mae,
            AVG(predicted_delay_rate - actual_delay_rate) * 100.0 AS bias_pts,
            AVG(actual_delay_rate) * 100.0 AS actual_avg_pct
        FROM read_parquet(?)
        {where_sql}
        """,
        params,
    )
    row = df.iloc[0]
    return {
        "n_windows": int(row["n_windows"] or 0),
        "rmse": float(row["rmse"] or 0.0),
        "mae": float(row["mae"] or 0.0),
        "bias_pts": float(row["bias_pts"] or 0.0),
        "actual_avg_pct": float(row["actual_avg_pct"] or 0.0),
    }


@st.cache_data(show_spinner=False)
def _fetch_ts_weekly(parquet_path: str, airline: str | None) -> pd.DataFrame:
    where_sql = "WHERE CAST(airline AS VARCHAR) = ?" if airline else ""
    params: list[Any] = [parquet_path, airline] if airline else [parquet_path]
    return query_parquet(
        f"""
        SELECT
            DATE_TRUNC('week', spine_date) AS week_start,
            AVG(actual_delay_rate) * 100.0 AS actual_pct,
            AVG(predicted_delay_rate) * 100.0 AS predicted_pct,
            COUNT(*) AS windows
        FROM read_parquet(?)
        {where_sql}
        GROUP BY week_start
        ORDER BY week_start
        """,
        params,
    )


@st.cache_data(show_spinner=False)
def _fetch_ts_residual_hist(parquet_path: str, airline: str | None) -> pd.DataFrame:
    where_sql = "WHERE CAST(airline AS VARCHAR) = ?" if airline else ""
    params: list[Any] = [parquet_path, airline] if airline else [parquet_path]
    return query_parquet(
        f"""
        SELECT
            FLOOR(
                GREATEST(-40.0, LEAST(39.9, (actual_delay_rate - predicted_delay_rate) * 100.0)) / 4.0
            ) * 4.0 + 2.0 AS bin_center,
            COUNT(*) AS windows
        FROM read_parquet(?)
        {where_sql}
        GROUP BY bin_center
        ORDER BY bin_center
        """,
        params,
    )


@st.cache_data(show_spinner=False)
def _fetch_ts_by_airline(parquet_path: str) -> pd.DataFrame:
    return query_parquet(
        """
        SELECT
            CAST(airline AS VARCHAR) AS airline,
            COUNT(*) AS windows,
            ROUND(AVG(actual_delay_rate) * 100.0, 2) AS actual_avg_pct,
            ROUND(AVG(predicted_delay_rate) * 100.0, 2) AS pred_avg_pct,
            ROUND(SQRT(AVG(POWER(actual_delay_rate - predicted_delay_rate, 2))), 4) AS rmse,
            ROUND(AVG(ABS(actual_delay_rate - predicted_delay_rate)), 4) AS mae,
            ROUND(AVG(predicted_delay_rate - actual_delay_rate) * 100.0, 2) AS bias_pts
        FROM read_parquet(?)
        GROUP BY CAST(airline AS VARCHAR)
        ORDER BY mae ASC
        """,
        [parquet_path],
    )


# ---------------------------------------------------------------------------
# DuckDB Queries: Clustering Audit
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _fetch_clust_audit_summary(parquet_path: str) -> pd.DataFrame:
    return query_parquet(
        """
        SELECT
            cluster,
            COUNT(*) AS routes,
            SUM(total_flights) AS flights,
            ROUND(AVG(delay_rate) * 100.0, 2) AS avg_delay_pct,
            ROUND(AVG(cancellation_rate) * 100.0, 2) AS avg_cancel_pct,
            ROUND(AVG(avg_delay_depth), 1) AS avg_depth_mins,
            ROUND(AVG(pct_late_aicraft) * 100.0, 1) AS late_aircraft_pct,
            ROUND(AVG(pct_carrier) * 100.0, 1) AS carrier_pct,
            ROUND(AVG(pct_nas) * 100.0, 1) AS nas_pct,
            ROUND(AVG(pct_weather) * 100.0, 1) AS weather_pct
        FROM read_parquet(?)
        GROUP BY cluster
        ORDER BY cluster
        """,
        [parquet_path],
    )


# ---------------------------------------------------------------------------
# Audit Section 1: Classification
# ---------------------------------------------------------------------------
def _render_classification_audit() -> None:
    bundle = load_class_bundle()
    parquet_path = get_artifact_parquet_path(CLASS_RESULTS_FILE)
    metrics = bundle["metrics"]
    default_thr = float(metrics.get("default_threshold", 0.5))

    ctrl_col, _ = st.columns([1.1, 1.4])
    with ctrl_col:
        threshold = st.slider(
            "Evaluation Decision Threshold",
            min_value=0.20,
            max_value=0.80,
            value=default_thr,
            step=0.05,
            key="aud_cls_thr",
        )

    cm = _fetch_class_confusion(parquet_path, threshold)
    tp, fp, fn, tn, total = cm["tp"], cm["fp"], cm["fn"], cm["tn"], cm["n_rows"]

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_live = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        _render_audit_kpi(
            "Holdout ROC-AUC",
            f"{float(metrics.get('test_roc_auc', 0.0)):.4f}",
            f"{total:,} holdout flights",
            accent="#1E293B",
        )
    with k2:
        _render_audit_kpi(
            f"F1 Score (@ {threshold:.2f})",
            f"{f1_live:.4f}",
            f"Default @ 0.50: {float(metrics.get('test_f1', 0.0)):.4f}",
            accent="#2563EB",
        )
    with k3:
        _render_audit_kpi(
            "Delay Recall",
            f"{recall * 100:.1f}%",
            f"{tp:,} of {tp + fn:,} delays caught",
            accent="#0D9488",
        )
    with k4:
        _render_audit_kpi(
            "Alert Precision",
            f"{precision * 100:.1f}%",
            f"{fp:,} false alarms flagged",
            accent="#EA580C",
        )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    left, right = st.columns([1.0, 1.2], gap="medium")

    with left:
        with st.container(border=True):
            _render_card_header(
                "Confusion Matrix (Holdout)",
                f"Actual vs. predicted delay status at threshold {threshold:.2f}",
            )

            z = [[tn, fp], [fn, tp]]
            row_totals = [max(tn + fp, 1), max(fn + tp, 1)]
            text_cells = [
                [
                    f"<b>TN</b><br>{tn:,}<br>({100.0 * tn / row_totals[0]:.1f}%)",
                    f"<b>FP</b><br>{fp:,}<br>({100.0 * fp / row_totals[0]:.1f}%)",
                ],
                [
                    f"<b>FN</b><br>{fn:,}<br>({100.0 * fn / row_totals[1]:.1f}%)",
                    f"<b>TP</b><br>{tp:,}<br>({100.0 * tp / row_totals[1]:.1f}%)",
                ],
            ]

            fig_cm = go.Figure(
                go.Heatmap(
                    z=z,
                    x=["Predicted On-Time", "Predicted Delayed"],
                    y=["Actual On-Time", "Actual Delayed"],
                    text=text_cells,
                    texttemplate="%{text}",
                    textfont=dict(size=12),
                    colorscale=[[0.0, "#F1F5F9"], [0.5, "#93C5FD"], [1.0, "#1E3A8A"]],
                    showscale=False,
                    hoverinfo="skip",
                )
            )
            fig_cm.update_layout(
                height=340,
                margin=dict(l=20, r=20, t=15, b=20),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(side="bottom", showgrid=False, zeroline=False, automargin=True),
                yaxis=dict(autorange="reversed", showgrid=False, zeroline=False, automargin=True),
                font=dict(color="#1E293B"),
            )
            st.plotly_chart(fig_cm, width="stretch")

    with right:
        with st.container(border=True):
            _render_card_header(
                "Risk Score Decile Lift",
                "Actual delay incidence rises monotonically across predicted risk deciles",
            )

            dec_df = _fetch_class_deciles(parquet_path)
            dec_labels = [f"D{int(d)}" for d in dec_df["decile"]]
            base_rate = float(dec_df["actual_delay_rate"].mean())

            fig_dec = go.Figure()
            fig_dec.add_trace(
                go.Bar(
                    x=dec_labels,
                    y=dec_df["actual_delay_rate"],
                    name="Actual Delay Rate",
                    marker_color=[
                        "#CBD5E1" if i < 6 else ("#EA580C" if i < 8 else "#B91C1C")
                        for i in range(len(dec_labels))
                    ],
                    text=[f"{v:.1f}%" for v in dec_df["actual_delay_rate"]],
                    textposition="outside",
                    customdata=dec_df[["avg_risk_score", "flights"]].values,
                    hovertemplate=(
                        "<b>Decile %{x}</b><br>"
                        "Actual Delay Rate: %{y:.2f}%<br>"
                        "Avg Balanced Score: %{customdata[0]:.1f}%<br>"
                        "Flights: %{customdata[1]:,.0f}"
                        "<extra></extra>"
                    ),
                )
            )
            fig_dec.add_hline(
                y=base_rate,
                line_dash="dot",
                line_color="#475569",
                annotation_text=f"Holdout Avg ({base_rate:.1f}%)",
                annotation_position="top left",
            )
            fig_dec.update_layout(
                height=340,
                margin=dict(l=45, r=20, t=20, b=25),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(title="Predicted Risk Decile (Lowest → Highest)", showgrid=False, zeroline=False),
                yaxis=dict(
                    title="Actual Delay Rate (%)",
                    range=[0, max(float(dec_df["actual_delay_rate"].max()) * 1.25, 45.0)],
                    ticksuffix="%",
                    showgrid=False,
                    zeroline=False,
                    automargin=True,
                ),
                font=dict(color="#1E293B"),
                showlegend=False,
            )
            st.plotly_chart(fig_dec, width="stretch")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        _render_card_header(
            "Holdout Performance by Departure Block",
            f"Recall and precision across operating windows at threshold {threshold:.2f}",
        )
        block_df = _fetch_class_by_block(parquet_path, threshold)
        st.dataframe(
            block_df,
            hide_index=True,
            width="stretch",
            column_config={
                "time_block": st.column_config.TextColumn("Departure Block"),
                "flights": st.column_config.NumberColumn("Holdout Flights", format="%,d"),
                "actual_delay_pct": st.column_config.NumberColumn("Actual Delay %", format="%.2f%%"),
                "avg_risk_score_pct": st.column_config.NumberColumn("Avg Risk Score", format="%.2f%%"),
                "recall_pct": st.column_config.NumberColumn("Recall", format="%.1f%%"),
                "precision_pct": st.column_config.NumberColumn("Precision", format="%.1f%%"),
            },
        )

    _render_governance_note(
        "Calibration & Threshold Note",
        "Because Logistic Regression used class_weight='balanced' to handle the ~18% minority class, "
        "raw predicted probabilities are centered near 0.50 rather than calibrated to historical incidence. "
        "Use the decile lift chart to verify ranking power, and raise the threshold above 0.50 when "
        "operations want fewer false-positive disruption alerts.",
    )


# ---------------------------------------------------------------------------
# Audit Section 2: Time-Series Forecasting
# ---------------------------------------------------------------------------
def _render_ts_audit() -> None:
    bundle = load_ts_bundle()
    parquet_path = get_artifact_parquet_path(TS_RESULTS_FILE)
    airlines = _get_ts_audit_airlines(parquet_path)

    f1, _ = st.columns([1.0, 1.5])
    with f1:
        airline_sel = st.selectbox(
            "Filter Holdout Carrier",
            ["All Airlines"] + airlines,
            index=0,
            key="aud_ts_airline",
        )
    airline_val = None if airline_sel == "All Airlines" else str(airline_sel)

    summary = _fetch_ts_summary(parquet_path, airline_val)
    bias_sign = "+" if summary["bias_pts"] >= 0 else ""

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        _render_audit_kpi(
            "Holdout RMSE",
            f"{summary['rmse']:.4f}",
            f"Model benchmark: {float(bundle['metrics'].get('test_rmse', 0.0)):.4f}",
            accent="#1E293B",
        )
    with k2:
        _render_audit_kpi(
            "Holdout MAE",
            f"{summary['mae']:.4f}",
            f"Avg abs error: {summary['mae'] * 100:.2f} pts",
            accent="#2563EB",
        )
    with k3:
        bias_color = "#15803D" if abs(summary["bias_pts"]) <= 1.0 else "#EA580C"
        _render_audit_kpi(
            "Mean Forecast Bias",
            f"{bias_sign}{summary['bias_pts']:.2f} pts",
            "Predicted minus actual rate",
            accent=bias_color,
        )
    with k4:
        _render_audit_kpi(
            "Evaluated Windows",
            f"{summary['n_windows']:,}",
            "Sep 2022 – Dec 2023 holdout",
            accent="#475569",
        )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    left, right = st.columns([1.3, 1.0], gap="medium")

    with left:
        with st.container(border=True):
            _render_card_header(
                "Weekly Actual vs. Predicted Delay Rate",
                "Tracking LightGBM sub-day predictions aggregated weekly across holdout",
            )

            weekly_df = _fetch_ts_weekly(parquet_path, airline_val)
            weekly_df["week_start"] = pd.to_datetime(weekly_df["week_start"])

            fig_wk = go.Figure()
            fig_wk.add_trace(
                go.Scatter(
                    x=weekly_df["week_start"],
                    y=weekly_df["actual_pct"],
                    mode="lines",
                    name="Actual Delay Rate",
                    line=dict(color="#1E293B", width=2.2),
                    hovertemplate="<b>Week of %{x|%b %d, %Y}</b><br>Actual: %{y:.2f}%<extra></extra>",
                )
            )
            fig_wk.add_trace(
                go.Scatter(
                    x=weekly_df["week_start"],
                    y=weekly_df["predicted_pct"],
                    mode="lines",
                    name="LightGBM Predicted",
                    line=dict(color="#B91C1C", width=2.0, dash="dot"),
                    hovertemplate="<b>Week of %{x|%b %d, %Y}</b><br>Predicted: %{y:.2f}%<extra></extra>",
                )
            )
            fig_wk.update_layout(
                height=345,
                margin=dict(l=45, r=20, t=35, b=25),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.03,
                    xanchor="center",
                    x=0.5,
                    font=dict(size=11),
                ),
                hovermode="x unified",
                xaxis=dict(showgrid=False, zeroline=False, automargin=True),
                yaxis=dict(
                    title="Delay Rate (%)",
                    ticksuffix="%",
                    showgrid=False,
                    zeroline=False,
                    automargin=True,
                ),
                font=dict(color="#1E293B"),
            )
            st.plotly_chart(fig_wk, width="stretch")

    with right:
        with st.container(border=True):
            _render_card_header(
                "Residual Error Distribution",
                "Actual minus Predicted delay rate (percentage points, clipped ±40 pts)",
            )

            hist_df = _fetch_ts_residual_hist(parquet_path, airline_val)
            fig_res = go.Figure(
                go.Bar(
                    x=hist_df["bin_center"],
                    y=hist_df["windows"],
                    marker_color=[
                        "#2563EB" if abs(b) <= 10.0 else "#94A3B8"
                        for b in hist_df["bin_center"]
                    ],
                    hovertemplate="<b>Error Bin: %{x:+.0f} pts</b><br>Windows: %{y:,}<extra></extra>",
                )
            )
            fig_res.add_vline(x=0, line_dash="dot", line_color="#B91C1C")
            fig_res.update_layout(
                height=345,
                margin=dict(l=45, r=20, t=25, b=25),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(
                    title="Residual (Actual − Predicted, pts)",
                    showgrid=False,
                    zeroline=False,
                    automargin=True,
                ),
                yaxis=dict(
                    title="Operating Windows",
                    showgrid=False,
                    zeroline=False,
                    automargin=True,
                ),
                font=dict(color="#1E293B"),
                showlegend=False,
            )
            st.plotly_chart(fig_res, width="stretch")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        _render_card_header(
            "Carrier Holdout Scorecard",
            "Ranked from lowest to highest Mean Absolute Error (MAE)",
        )
        carrier_df = _fetch_ts_by_airline(parquet_path)
        st.dataframe(
            carrier_df,
            hide_index=True,
            width="stretch",
            column_config={
                "airline": st.column_config.TextColumn("Airline"),
                "windows": st.column_config.NumberColumn("Windows", format="%,d"),
                "actual_avg_pct": st.column_config.NumberColumn("Actual Avg %", format="%.2f%%"),
                "pred_avg_pct": st.column_config.NumberColumn("Predicted Avg %", format="%.2f%%"),
                "rmse": st.column_config.NumberColumn("RMSE", format="%.4f"),
                "mae": st.column_config.NumberColumn("MAE", format="%.4f"),
                "bias_pts": st.column_config.NumberColumn("Bias (pts)", format="%+.2f"),
            },
        )


# ---------------------------------------------------------------------------
# Audit Section 3: Clustering
# ---------------------------------------------------------------------------
def _render_clustering_audit() -> None:
    bundle = load_clust_bundle()
    parquet_path = get_artifact_parquet_path(CLUST_RESULTS_FILE)
    summary_df = _fetch_clust_audit_summary(parquet_path)

    total_routes = int(summary_df["routes"].sum())
    total_flights = float(summary_df["flights"].sum())
    sil_score = float(bundle["silhouette_score"])
    n_clusters = int(bundle["n_clusters"])

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        _render_audit_kpi(
            "Silhouette Score",
            f"{sil_score:.4f}",
            "Cosine/Euclidean separation",
            accent="#1E293B",
        )
    with k2:
        _render_audit_kpi(
            "Active Clusters",
            f"k = {n_clusters}",
            "StandardScaler + KMeans",
            accent="#2563EB",
        )
    with k3:
        _render_audit_kpi(
            "Clustered Corridors",
            f"{total_routes:,}",
            "Unique airline-route pairs",
            accent="#0D9488",
        )
    with k4:
        _render_audit_kpi(
            "Flights Covered",
            f"{total_flights / 1_000_000:.2f}M",
            "Across 2018–2023 history",
            accent="#EA580C",
        )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    left, right = st.columns([1.0, 1.3], gap="medium")

    with left:
        with st.container(border=True):
            _render_card_header(
                "Cluster Balance: Routes vs. Flights",
                "Comparing corridor count share against total flight volume share",
            )

            c_labels = [f"Cluster {int(c)}" for c in summary_df["cluster"]]
            route_shares = 100.0 * summary_df["routes"] / max(total_routes, 1)
            flight_shares = 100.0 * summary_df["flights"] / max(total_flights, 1.0)

            fig_bal = go.Figure()
            fig_bal.add_trace(
                go.Bar(
                    name="% of Routes",
                    x=c_labels,
                    y=route_shares,
                    marker_color="#64748B",
                    text=[f"{v:.1f}%" for v in route_shares],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>Share of Routes: %{y:.1f}%<extra></extra>",
                )
            )
            fig_bal.add_trace(
                go.Bar(
                    name="% of Flights",
                    x=c_labels,
                    y=flight_shares,
                    marker_color="#B91C1C",
                    text=[f"{v:.1f}%" for v in flight_shares],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>Share of Flights: %{y:.1f}%<extra></extra>",
                )
            )
            fig_bal.update_layout(
                barmode="group",
                height=370,
                margin=dict(l=45, r=20, t=35, b=25),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.03,
                    xanchor="center",
                    x=0.5,
                    font=dict(size=11),
                ),
                xaxis=dict(showgrid=False, zeroline=False),
                yaxis=dict(
                    title="Network Share (%)",
                    range=[0, max(float(max(route_shares.max(), flight_shares.max())) * 1.25, 65.0)],
                    ticksuffix="%",
                    showgrid=False,
                    zeroline=False,
                    automargin=True,
                ),
                font=dict(color="#1E293B"),
            )
            st.plotly_chart(fig_bal, width="stretch")

    with right:
        with st.container(border=True):
            _render_card_header(
                "Standardized Centroid Fingerprint (Z-Scores)",
                "Which features pull each cluster above (+) or below (−) the network mean",
            )

            kmeans_step = bundle["model"].named_steps["model"]
            centers = np.asarray(kmeans_step.cluster_centers_, dtype=float)
            feat_cols = list(bundle["feature_cols"])
            pretty_cols = [FEATURE_LABELS.get(c, c) for c in feat_cols]
            y_labels = [CLUSTER_NAMES.get(i, f"Cluster {i}") for i in range(centers.shape[0])]

            fig_hm = go.Figure(
                go.Heatmap(
                    z=np.round(centers, 2),
                    x=pretty_cols,
                    y=y_labels,
                    colorscale="RdBu_r",
                    zmid=0.0,
                    text=np.round(centers, 2),
                    texttemplate="%{text:+.1f}",
                    textfont=dict(size=10),
                    colorbar=dict(title="Z-Score", thickness=12),
                    hovertemplate="<b>%{y}</b><br>%{x}: %{z:+.2f} σ<extra></extra>",
                )
            )
            fig_hm.update_layout(
                height=370,
                margin=dict(l=15, r=15, t=15, b=55),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(tickangle=-40, showgrid=False, zeroline=False, automargin=True),
                yaxis=dict(autorange="reversed", showgrid=False, zeroline=False, automargin=True),
                font=dict(color="#1E293B"),
            )
            st.plotly_chart(fig_hm, width="stretch")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        _render_card_header(
            "Cluster Centroid Table (Original Units)",
            "Mean corridor metrics across the 15,635 clustered airline-route profiles",
        )
        disp = summary_df.copy()
        disp["archetype"] = disp["cluster"].map(lambda c: CLUSTER_NAMES.get(int(c), f"Cluster {c}"))
        disp = disp[
            [
                "archetype",
                "routes",
                "flights",
                "avg_delay_pct",
                "avg_cancel_pct",
                "avg_depth_mins",
                "late_aircraft_pct",
                "carrier_pct",
                "nas_pct",
                "weather_pct",
            ]
        ]
        st.dataframe(
            disp,
            hide_index=True,
            width="stretch",
            column_config={
                "archetype": st.column_config.TextColumn("Archetype"),
                "routes": st.column_config.NumberColumn("Routes", format="%,d"),
                "flights": st.column_config.NumberColumn("Total Flights", format="%,d"),
                "avg_delay_pct": st.column_config.NumberColumn("Delay %", format="%.2f%%"),
                "avg_cancel_pct": st.column_config.NumberColumn("Cancel %", format="%.2f%%"),
                "avg_depth_mins": st.column_config.NumberColumn("Avg Depth", format="%.1f m"),
                "late_aircraft_pct": st.column_config.NumberColumn("Late Aircraft", format="%.1f%%"),
                "carrier_pct": st.column_config.NumberColumn("Carrier", format="%.1f%%"),
                "nas_pct": st.column_config.NumberColumn("NAS", format="%.1f%%"),
                "weather_pct": st.column_config.NumberColumn("Weather", format="%.1f%%"),
            },
        )

    _render_governance_note(
        "Interpreting Silhouette = 0.1804",
        "Real-world airline route profiles sit on a continuous operational spectrum rather than "
        "isolated geometric spheres, so moderate silhouette scores are typical in network segmentation. "
        "The Z-score heatmap confirms clear managerial separation: Cluster 0 isolates high-severity "
        "Carrier/Weather corridors, Cluster 1 isolates NAS-congested hubs, and Cluster 2 isolates "
        "high-frequency Late-Aircraft cascading routes.",
    )


# ---------------------------------------------------------------------------
# Tab Entry Point
# ---------------------------------------------------------------------------
def render_audit() -> None:
    model_choice = st.radio(
        "Select Model to Audit",
        [
            "Classification (Logistic Regression)",
            "Time-Series Forecasting (LightGBM)",
            "Route Segmentation (K-Means)",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="audit_model_choice",
    )

    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

    if model_choice.startswith("Classification"):
        _render_classification_audit()
    elif model_choice.startswith("Time-Series"):
        _render_ts_audit()
    else:
        _render_clustering_audit()