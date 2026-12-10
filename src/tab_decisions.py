from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import CLUST_RESULTS_FILE, get_artifact_parquet_path, query_parquet

PLAYBOOKS = {
    0: {
        "name": "Carrier & Weather Corridors",
        "short_tag": "Cluster 0 · Deep Disruption",
        "color": "#EA580C",
        "driver": "Carrier (54%) & Weather (11%)",
        "action": "Pre-stage maintenance spares, crew reserves, and severe-weather contingency blocks on high-severity corridors.",
    },
    1: {
        "name": "Airspace-Congested Hubs",
        "short_tag": "Cluster 1 · NAS & Cancel Risk",
        "color": "#2563EB",
        "driver": "NAS Congestion (38%) & Cancellations (3%)",
        "action": "De-peak hub arrival banks, coordinate ATC ground-delay slots, and buffer tight hub connections.",
    },
    2: {
        "name": "Security-Outlier Routes",
        "short_tag": "Cluster 2 · Security Anomaly",
        "color": "#64748B",
        "driver": "Security (30%) & Late Aircraft (38%)",
        "action": "Audit terminal screening bottlenecks, coordinate peak-hour TSA staffing, and isolate rare security-driven disruptions.",
    },
    3: {
        "name": "Cascading High-Frequency Routes",
        "short_tag": "Cluster 3 · Late-Aircraft Ripple",
        "color": "#B91C1C",
        "driver": "Late Aircraft Knock-On (48%) & Carrier (31%)",
        "action": "Pad afternoon turnaround buffers, deploy tail-swap recovery plans, and protect morning origin departures.",
    },
}

CAUSE_BARS = [
    ("Late Aircraft", "avg_late", "#B91C1C"),
    ("Carrier", "avg_carrier", "#EA580C"),
    ("NAS", "avg_nas", "#2563EB"),
    ("Weather", "avg_weather", "#0D9488"),
]


def _build_where(
    airline: str | None,
    cluster_id: int | None,
    min_flights: int,
) -> tuple[str, list[Any]]:
    clauses = ["total_flights >= ?"]
    params: list[Any] = [int(min_flights)]

    if airline is not None:
        clauses.append("airline = ?")
        params.append(airline)
    if cluster_id is not None:
        clauses.append("cluster = ?")
        params.append(int(cluster_id))

    return f"WHERE {' AND '.join(clauses)}", params


@st.cache_data(show_spinner=False)
def _get_decision_airlines(parquet_path: str) -> list[str]:
    df = query_parquet(
        "SELECT DISTINCT airline FROM read_parquet(?) WHERE airline IS NOT NULL ORDER BY airline",
        [parquet_path],
    )
    return df["airline"].tolist()


@st.cache_data(show_spinner=False)
def _fetch_cluster_summary(
    parquet_path: str,
    airline: str | None,
    min_flights: int,
) -> pd.DataFrame:
    where_sql, params = _build_where(airline, None, min_flights)
    sql = f"""
        SELECT
            cluster,
            COUNT(*) AS route_count,
            SUM(total_flights) AS flights_exposed,
            AVG(delay_rate) * 100.0 AS avg_delay_rate,
            AVG(cancellation_rate) * 100.0 AS avg_cancel_rate,
            AVG(avg_delay_depth) AS avg_depth_mins,
            AVG(pct_late_aicraft) * 100.0 AS avg_late,
            AVG(pct_carrier) * 100.0 AS avg_carrier,
            AVG(pct_nas) * 100.0 AS avg_nas,
            AVG(pct_weather) * 100.0 AS avg_weather
        FROM read_parquet(?)
        {where_sql}
        GROUP BY cluster
        ORDER BY cluster
    """
    return query_parquet(sql, [parquet_path, *params])


@st.cache_data(show_spinner=False)
def _fetch_scatter_routes(
    parquet_path: str,
    airline: str | None,
    cluster_id: int | None,
    min_flights: int,
) -> pd.DataFrame:
    where_sql, params = _build_where(airline, cluster_id, min_flights)
    sql = f"""
        SELECT
            airline,
            route,
            cluster,
            total_flights,
            delay_rate * 100.0 AS delay_rate_pct,
            cancellation_rate * 100.0 AS cancel_rate_pct,
            avg_delay_depth,
            pct_carrier * 100.0 AS pct_carrier,
            pct_late_aicraft * 100.0 AS pct_late_aircraft,
            pct_nas * 100.0 AS pct_nas,
            pct_weather * 100.0 AS pct_weather,
            (total_flights * delay_rate * avg_delay_depth) / 60.0 AS est_delay_hours
        FROM read_parquet(?)
        {where_sql}
        ORDER BY total_flights DESC
        LIMIT 400
    """
    return query_parquet(sql, [parquet_path, *params])


@st.cache_data(show_spinner=False)
def _fetch_priority_queue(
    parquet_path: str,
    airline: str | None,
    cluster_id: int | None,
    min_flights: int,
) -> pd.DataFrame:
    where_sql, params = _build_where(airline, cluster_id, min_flights)
    sql = f"""
        SELECT
            airline,
            route,
            cluster,
            total_flights,
            ROUND(delay_rate * 100.0, 1) AS delay_rate_pct,
            ROUND(cancellation_rate * 100.0, 2) AS cancel_rate_pct,
            ROUND(avg_delay_depth, 1) AS avg_depth_mins,
            ROUND((total_flights * delay_rate * avg_delay_depth) / 60.0, 0) AS est_delay_hours
        FROM read_parquet(?)
        {where_sql}
        ORDER BY est_delay_hours DESC
        LIMIT 25
    """
    return query_parquet(sql, [parquet_path, *params])


def _format_compact(n: float) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return f"{int(round(n)):,}"


def render_decisions() -> None:
    parquet_path = get_artifact_parquet_path(CLUST_RESULTS_FILE)
    airlines = _get_decision_airlines(parquet_path)

    # Tab-local controls (keeps Overview sidebar clean)
    f1, f2, f3 = st.columns([1.2, 1.4, 1.0])
    with f1:
        airline_sel = st.selectbox("Filter Airline", ["All"] + airlines, index=0, key="dec_airline")
    with f2:
        cluster_options = {
            "All Archetypes": None,
            "Cluster 0 — Carrier & Weather": 0,
            "Cluster 1 — Airspace-Congested Hubs": 1,
            "Cluster 2 — Cascading High-Frequency": 2,
        }
        cluster_label = st.selectbox(
            "Focus Archetype", list(cluster_options.keys()), index=0, key="dec_cluster"
        )
    with f3:
        min_flights = st.selectbox(
            "Min Route Volume",
            [100, 500, 1000, 2500, 5000],
            index=2,
            format_func=lambda x: f"Min {x:,} flights",
            key="dec_min_flights",
        )

    airline_val = None if airline_sel == "All" else str(airline_sel)
    cluster_val = cluster_options[cluster_label]

    summary_df = _fetch_cluster_summary(parquet_path, airline_val, min_flights)
    if summary_df.empty:
        st.warning("No clustered routes meet this airline and minimum-volume filter.")
        return

    summary_map = {int(r["cluster"]): r for _, r in summary_df.iterrows()}

    # 4 Prescriptive Playbook Cards
    c_cols = st.columns(4, gap="medium")
    for idx, col in enumerate(c_cols):
        meta = PLAYBOOKS[idx]
        stats = summary_map.get(idx)
        is_dimmed = cluster_val is not None and cluster_val != idx
        opacity = "0.45" if is_dimmed else "1.0"

        if stats is not None:
            metric_line = (
                f"{int(stats['route_count']):,} routes · "
                f"{_format_compact(float(stats['flights_exposed']))} flights"
            )
            kpi_line = (
                f"Delay {float(stats['avg_delay_rate']):.1f}% · "
                f"Depth {float(stats['avg_depth_mins']):.0f}m · "
                f"Cancel {float(stats['avg_cancel_rate']):.2f}%"
            )
        else:
            metric_line = "0 routes in current slice"
            kpi_line = "No matching corridors"

        with col:
            st.markdown(
                f"""
                <div class="playbook-card" style="border-top: 3px solid {meta['color']}; opacity: {opacity};">
                    <div class="playbook-tag" style="color: {meta['color']};">{meta['short_tag']}</div>
                    <div class="playbook-title">{meta['name']}</div>
                    <div class="playbook-stats">{metric_line}</div>
                    <div class="playbook-kpis">{kpi_line}</div>
                    <div class="playbook-action"><strong>Playbook:</strong> {meta['action']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # 2-Column Visual Analysis
    left_col, right_col = st.columns([1.25, 1.0], gap="medium")

    with left_col:
        with st.container(border=True):
            st.markdown(
                '<div class="chart-title">Route Exposure Map: Frequency vs. Severity</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="chart-subtitle">Top 400 routes by volume · Bubble size reflects total flights</div>',
                unsafe_allow_html=True,
            )

            scatter_df = _fetch_scatter_routes(parquet_path, airline_val, cluster_val, min_flights)
            if scatter_df.empty:
                st.info("No routes available for the selected archetype and volume threshold.")
            else:
                fig_scat = go.Figure()
                max_flights = max(float(scatter_df["total_flights"].max()), 1.0)

                for cid in [0, 1, 2]:
                    sub = scatter_df[scatter_df["cluster"] == cid]
                    if sub.empty:
                        continue
                    sizes = 7.0 + 22.0 * (sub["total_flights"] / max_flights).pow(0.5)
                    fig_scat.add_trace(
                        go.Scatter(
                            x=sub["delay_rate_pct"],
                            y=sub["avg_delay_depth"],
                            mode="markers",
                            name=f"Cluster {cid}: {PLAYBOOKS[cid]['name']}",
                            marker=dict(
                                size=sizes,
                                color=PLAYBOOKS[cid]["color"],
                                opacity=0.72,
                                line=dict(width=0.6, color="#FFFFFF"),
                            ),
                            customdata=sub[
                                [
                                    "airline",
                                    "route",
                                    "total_flights",
                                    "cancel_rate_pct",
                                    "est_delay_hours",
                                ]
                            ].values,
                            hovertemplate=(
                                "<b>%{customdata[0]} · %{customdata[1]}</b><br>"
                                "Delay Rate: %{x:.1f}%<br>"
                                "Avg Delay Depth: %{y:.1f} mins<br>"
                                "Total Flights: %{customdata[2]:,.0f}<br>"
                                "Cancel Rate: %{customdata[3]:.2f}%<br>"
                                "Est. Delay Exposure: %{customdata[4]:,.0f} hrs"
                                "<extra></extra>"
                            ),
                        )
                    )

                fig_scat.update_layout(
                    height=390,
                    margin=dict(l=50, r=20, t=35, b=35),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.03,
                        xanchor="center",
                        x=0.5,
                        font=dict(size=10.5),
                    ),
                    xaxis=dict(
                        title="Delay Rate (%)",
                        ticksuffix="%",
                        showgrid=False,
                        zeroline=False,
                        automargin=True,
                    ),
                    yaxis=dict(
                        title="Avg Delay Depth (mins)",
                        showgrid=False,
                        zeroline=False,
                        automargin=True,
                    ),
                    font=dict(color="#1E293B"),
                )
                st.plotly_chart(fig_scat, width="stretch")

    with right_col:
        with st.container(border=True):
            st.markdown(
                '<div class="chart-title">Driver Fingerprint by Archetype</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="chart-subtitle">Average FAA cause share (%) across routes in each cluster</div>',
                unsafe_allow_html=True,
            )

            cluster_labels = [f"Cluster {int(c)}" for c in summary_df["cluster"]]
            fig_fp = go.Figure()

            for label, col_name, color in CAUSE_BARS:
                vals = summary_df[col_name].fillna(0.0)
                fig_fp.add_trace(
                    go.Bar(
                        name=label,
                        y=cluster_labels,
                        x=vals,
                        orientation="h",
                        marker_color=color,
                        text=[f"{v:.0f}%" if v >= 7.0 else "" for v in vals],
                        textposition="inside",
                        insidetextanchor="middle",
                        textfont=dict(color="#FFFFFF", size=11),
                        hovertemplate=f"<b>{label}</b><br>%{{y}}: %{{x:.1f}}%<extra></extra>",
                    )
                )

            fig_fp.update_layout(
                barmode="stack",
                height=390,
                margin=dict(l=15, r=15, t=35, b=35),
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
                xaxis=dict(
                    title="Average Cause Share (%)",
                    range=[0, 102],
                    ticksuffix="%",
                    showgrid=False,
                    zeroline=False,
                    automargin=True,
                ),
                yaxis=dict(
                    autorange="reversed",
                    showgrid=False,
                    zeroline=False,
                    automargin=True,
                    tickfont=dict(size=12, color="#1E293B"),
                ),
                font=dict(color="#1E293B"),
            )
            st.plotly_chart(fig_fp, width="stretch")

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # Priority Intervention Queue Table
    with st.container(border=True):
        st.markdown(
            '<div class="chart-title">Priority Intervention Queue (Top 25 Corridors)</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="chart-subtitle">Ranked by estimated total delay hours absorbed (volume × delay rate × avg depth)</div>',
            unsafe_allow_html=True,
        )

        queue_df = _fetch_priority_queue(parquet_path, airline_val, cluster_val, min_flights)
        if queue_df.empty:
            st.info("No corridors match this filter.")
        else:
            display_df = queue_df.copy()
            display_df["Archetype"] = display_df["cluster"].map(
                lambda c: f"C{int(c)} · {PLAYBOOKS[int(c)]['name']}"
            )
            display_df["Recommended Action"] = display_df["cluster"].map(
                lambda c: PLAYBOOKS[int(c)]["action"]
            )
            display_df = display_df[
                [
                    "airline",
                    "route",
                    "Archetype",
                    "total_flights",
                    "delay_rate_pct",
                    "avg_depth_mins",
                    "cancel_rate_pct",
                    "est_delay_hours",
                    "Recommended Action",
                ]
            ]

            st.dataframe(
                display_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "airline": st.column_config.TextColumn("Airline", width="small"),
                    "route": st.column_config.TextColumn("Route", width="small"),
                    "Archetype": st.column_config.TextColumn("Archetype", width="medium"),
                    "total_flights": st.column_config.NumberColumn("Flights", format="%d"),
                    "delay_rate_pct": st.column_config.NumberColumn("Delay Rate", format="%.1f%%"),
                    "avg_depth_mins": st.column_config.NumberColumn("Avg Depth", format="%.1f m"),
                    "cancel_rate_pct": st.column_config.NumberColumn("Cancel Rate", format="%.2f%%"),
                    "est_delay_hours": st.column_config.NumberColumn("Est. Delay Hrs", format="%,.0f"),
                    "Recommended Action": st.column_config.TextColumn("Recommended Action", width="large"),
                },
            )

            csv_bytes = display_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Priority Queue (CSV)",
                data=csv_bytes,
                file_name="bts_priority_intervention_queue.csv",
                mime="text/csv",
            )