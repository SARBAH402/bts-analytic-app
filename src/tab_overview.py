import calendar
from datetime import date
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.data_loader import get_filter_options, query_parquet

MONTH_NAMES = {i: calendar.month_name[i] for i in range(1, 13)}
MONTH_ABBR = {i: calendar.month_abbr[i] for i in range(1, 13)}

HAUL_ORDER = [
    "Short (< 600 mi)",
    "Medium (600-1,500 mi)",
    "Long (> 1,500 mi)",
]

CAUSE_CONFIG = [
    ("Late Aircraft", "late_aircraft_mins", "#B91C1C"),
    ("Carrier", "carrier_mins", "#EA580C"),
    ("NAS", "nas_mins", "#2563EB"),
    ("Weather", "weather_mins", "#0D9488"),
    ("Security", "security_mins", "#64748B"),
]


def _build_where(
    year: int | None = None,
    month: int | None = None,
    airline: str | None = None,
    origin: str | None = None,
    dest: str | None = None,
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []

    if year is not None:
        clauses.append("flight_year = ?")
        params.append(int(year))
    if month is not None:
        clauses.append("flight_month = ?")
        params.append(int(month))
    if airline is not None:
        clauses.append("airline = ?")
        params.append(airline)
    if origin is not None:
        clauses.append("origin = ?")
        params.append(origin)
    if dest is not None:
        clauses.append("dest = ?")
        params.append(dest)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where_sql, params


def _prev_year_month(y: int, m: int) -> tuple[int, int]:
    return (y - 1, 12) if m == 1 else (y, m - 1)


@st.cache_data(show_spinner=False)
def _fetch_kpi_slice(
    parquet_path: str,
    year: int | None,
    month: int | None,
    airline: str | None,
    origin: str | None,
    dest: str | None,
) -> dict[str, Any]:
    where_sql, params = _build_where(year, month, airline, origin, dest)
    sql = f"""
        SELECT
            COALESCE(SUM(total_flights), 0) AS total_flights,
            COALESCE(SUM(operated_flights), 0) AS operated_flights,
            COALESCE(SUM(total_cancelled), 0) AS total_cancelled,
            COALESCE(SUM(total_arr_delay_15), 0) AS total_arr_delay_15,
            COALESCE(SUM(total_delay_mins), 0) AS total_delay_mins,
            MAX(flight_date) AS max_date
        FROM read_parquet(?)
        {where_sql}
    """
    df = query_parquet(sql, [parquet_path, *params])
    row = df.iloc[0]

    flights = float(row["total_flights"] or 0)
    operated = float(row["operated_flights"] or 0)
    cancelled = float(row["total_cancelled"] or 0)
    delayed = float(row["total_arr_delay_15"] or 0)
    delay_mins = float(row["total_delay_mins"] or 0)

    max_dt_raw = row["max_date"]
    max_date = pd.to_datetime(max_dt_raw).date() if pd.notna(max_dt_raw) else None

    return {
        "total_flights": flights,
        "delay_rate": (100.0 * delayed / operated) if operated > 0 else None,
        "cancel_rate": (100.0 * cancelled / flights) if flights > 0 else None,
        "severity": (delay_mins / delayed) if delayed > 0 else None,
        "max_date": max_date,
    }


@st.cache_data(show_spinner=False)
def _fetch_kpis_with_deltas(
    parquet_path: str,
    year: int | None,
    month: int | None,
    airline: str | None,
    origin: str | None,
    dest: str | None,
) -> dict[str, Any]:
    headline = _fetch_kpi_slice(parquet_path, year, month, airline, origin, dest)
    max_date: date | None = headline["max_date"]

    if headline["total_flights"] == 0 or max_date is None:
        return {
            "headline": headline,
            "mom_curr": None,
            "mom_prev": None,
            "mom_label": "No Data",
            "yoy_curr": None,
            "yoy_prev": None,
            "yoy_label": "No Data",
        }

    ref_y, ref_m = max_date.year, max_date.month
    prev_y, prev_m = _prev_year_month(ref_y, ref_m)

    if year is None and month is None:
        mom_curr = _fetch_kpi_slice(parquet_path, ref_y, ref_m, airline, origin, dest)
        mom_prev = _fetch_kpi_slice(parquet_path, prev_y, prev_m, airline, origin, dest)
        mom_label = f"{MONTH_ABBR[ref_m]} '{str(ref_y)[2:]} vs {MONTH_ABBR[prev_m]}"

        yoy_curr = _fetch_kpi_slice(parquet_path, ref_y, None, airline, origin, dest)
        yoy_prev = _fetch_kpi_slice(parquet_path, ref_y - 1, None, airline, origin, dest)
        yoy_label = f"{ref_y} vs {ref_y - 1}"
    elif year is not None and month is None:
        mom_curr = _fetch_kpi_slice(parquet_path, ref_y, ref_m, airline, origin, dest)
        mom_prev = _fetch_kpi_slice(parquet_path, prev_y, prev_m, airline, origin, dest)
        mom_label = f"{MONTH_ABBR[ref_m]} vs {MONTH_ABBR[prev_m]}"

        yoy_curr = headline
        yoy_prev = _fetch_kpi_slice(parquet_path, year - 1, None, airline, origin, dest)
        yoy_label = f"{year} vs {year - 1}"
    elif year is None and month is not None:
        prev_only_m = 12 if month == 1 else month - 1
        mom_curr = headline
        mom_prev = _fetch_kpi_slice(parquet_path, None, prev_only_m, airline, origin, dest)
        mom_label = f"{MONTH_ABBR[month]} vs {MONTH_ABBR[prev_only_m]}"

        yoy_curr = _fetch_kpi_slice(parquet_path, ref_y, month, airline, origin, dest)
        yoy_prev = _fetch_kpi_slice(parquet_path, ref_y - 1, month, airline, origin, dest)
        yoy_label = f"{MONTH_ABBR[month]} '{str(ref_y)[2:]} vs '{str(ref_y - 1)[2:]}"
    else:
        mom_curr = headline
        mom_prev = _fetch_kpi_slice(parquet_path, prev_y, prev_m, airline, origin, dest)
        mom_label = f"{MONTH_ABBR[ref_m]} vs {MONTH_ABBR[prev_m]}"

        yoy_curr = headline
        yoy_prev = _fetch_kpi_slice(parquet_path, year - 1, month, airline, origin, dest)
        yoy_label = f"{MONTH_ABBR[month]} '{str(year)[2:]} vs '{str(year - 1)[2:]}"

    return {
        "headline": headline,
        "mom_curr": mom_curr,
        "mom_prev": mom_prev,
        "mom_label": mom_label,
        "yoy_curr": yoy_curr,
        "yoy_prev": yoy_prev,
        "yoy_label": yoy_label,
    }


@st.cache_data(show_spinner=False)
def _fetch_route_rankings(
    parquet_path: str,
    year: int | None,
    month: int | None,
    airline: str | None,
    origin: str | None,
    dest: str | None,
    ranking_mode: str,
    min_flights: int,
) -> pd.DataFrame:
    where_sql, params = _build_where(year, month, airline, origin, dest)
    order_dir = "DESC" if ranking_mode == "Highest Delays" else "ASC"
    sql = f"""
        SELECT
            route,
            SUM(operated_flights) AS operated_flights,
            SUM(total_arr_delay_15) AS delayed_flights,
            ROUND(100.0 * SUM(total_arr_delay_15) / NULLIF(SUM(operated_flights), 0), 2) AS delay_rate_pct,
            ROUND(SUM(total_delay_mins) / NULLIF(SUM(total_arr_delay_15), 0), 1) AS avg_severity_mins
        FROM read_parquet(?)
        {where_sql}
        GROUP BY route
        HAVING SUM(operated_flights) >= ?
        ORDER BY delay_rate_pct {order_dir}, operated_flights DESC
        LIMIT 10
    """
    return query_parquet(sql, [parquet_path, *params, int(min_flights)])


@st.cache_data(show_spinner=False)
def _fetch_haul_causes(
    parquet_path: str,
    year: int | None,
    month: int | None,
    airline: str | None,
    origin: str | None,
    dest: str | None,
) -> pd.DataFrame:
    where_sql, params = _build_where(year, month, airline, origin, dest)
    sql = f"""
        SELECT
            haul_type,
            SUM(total_late_aircraft_delay_mins) AS late_aircraft_mins,
            SUM(total_carrier_delay_mins) AS carrier_mins,
            SUM(total_nas_delay_mins) AS nas_mins,
            SUM(total_weather_delay_mins) AS weather_mins,
            SUM(total_security_delay_mins) AS security_mins,
            SUM(total_delay_mins) AS total_delay_mins
        FROM read_parquet(?)
        {where_sql}
        GROUP BY haul_type
    """
    df = query_parquet(sql, [parquet_path, *params])
    if df.empty:
        return df

    df = df[df["haul_type"].isin(HAUL_ORDER)].copy()
    df["haul_type"] = pd.Categorical(df["haul_type"], categories=HAUL_ORDER, ordered=True)
    return df.sort_values("haul_type").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def _fetch_monthly_trend(
    parquet_path: str,
    year: int | None,
    month: int | None,
    airline: str | None,
    origin: str | None,
    dest: str | None,
) -> pd.DataFrame:
    where_sql, params = _build_where(year, month, airline, origin, dest)
    sql = f"""
        SELECT
            flight_date,
            SUM(total_flights) AS total_flights,
            SUM(operated_flights) AS operated_flights,
            SUM(total_cancelled) AS total_cancelled,
            ROUND(100.0 * SUM(total_arr_delay_15) / NULLIF(SUM(operated_flights), 0), 2) AS delay_rate_pct,
            ROUND(100.0 * SUM(total_cancelled) / NULLIF(SUM(total_flights), 0), 2) AS cancel_rate_pct
        FROM read_parquet(?)
        {where_sql}
        GROUP BY flight_date
        ORDER BY flight_date
    """
    return query_parquet(sql, [parquet_path, *params])


def _format_flights(n: float) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return f"{int(round(n)):,}"


def _format_delta(
    curr: float | None,
    prev: float | None,
    mode: str,
    higher_is_good: bool,
) -> tuple[str, str]:
    """Return (formatted_delta_text, css_color)."""
    if curr is None or prev is None:
        return "—", "#64748B"

    if mode == "pct_change":
        if prev == 0:
            return "—", "#64748B"
        diff = 100.0 * (curr - prev) / prev
        suffix = "%"
        decimals = 1
    elif mode == "pts":
        diff = curr - prev
        suffix = " pts"
        decimals = 2
    else:
        diff = curr - prev
        suffix = "m"
        decimals = 1

    if abs(diff) < 0.05:
        return f"▸ 0.0{suffix}", "#64748B"

    arrow = "▲" if diff > 0 else "▼"
    is_good = (diff > 0) if higher_is_good else (diff < 0)
    color = "#15803D" if is_good else "#B91C1C"
    return f"{arrow} {abs(diff):.{decimals}f}{suffix}", color


def _render_kpi_card(
    title: str,
    value_str: str,
    mom_text: str,
    mom_color: str,
    mom_label: str,
    yoy_text: str,
    yoy_color: str,
    yoy_label: str,
) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-title">{title}</div>
            <div class="kpi-value">{value_str}</div>
            <div class="kpi-deltas">
                <div class="kpi-delta-col">
                    <span class="kpi-delta-val" style="color:{mom_color};">{mom_text}</span>
                    <span class="kpi-delta-lbl">{mom_label}</span>
                </div>
                <div class="kpi-delta-col kpi-delta-right">
                    <span class="kpi-delta-val" style="color:{yoy_color};">{yoy_text}</span>
                    <span class="kpi-delta-lbl">{yoy_label}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview(parquet_path: str) -> None:
    opts = get_filter_options(parquet_path)

    # Sidebar Slicers (matches Comtrade layout)
    with st.sidebar:
        st.markdown("### Overview Filters")
        year_sel = st.selectbox("Year", ["All"] + opts["years"], index=0)
        month_options = ["All"] + [MONTH_NAMES[m] for m in opts["months"]]
        month_sel = st.selectbox("Month", month_options, index=0)
        origin_sel = st.selectbox("Origin", ["All"] + opts["origins"], index=0)
        dest_sel = st.selectbox("Destination", ["All"] + opts["dests"], index=0)
        airline_sel = st.selectbox("Airline", ["All"] + opts["airlines"], index=0)

    year_val = None if year_sel == "All" else int(year_sel)
    month_val = None if month_sel == "All" else list(MONTH_NAMES.values()).index(month_sel) + 1
    origin_val = None if origin_sel == "All" else str(origin_sel)
    dest_val = None if dest_sel == "All" else str(dest_sel)
    airline_val = None if airline_sel == "All" else str(airline_sel)

    # KPI Row
    kpi_bundle = _fetch_kpis_with_deltas(
        parquet_path, year_val, month_val, airline_val, origin_val, dest_val
    )
    h = kpi_bundle["headline"]
    mc, mp = kpi_bundle["mom_curr"], kpi_bundle["mom_prev"]
    yc, yp = kpi_bundle["yoy_curr"], kpi_bundle["yoy_prev"]

    if h["total_flights"] == 0:
        st.warning("No flights match the current filter combination. Try widening Origin, Destination, or Airline.")
        return

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        mom_t, mom_c = _format_delta(
            mc["total_flights"] if mc else None,
            mp["total_flights"] if mp else None,
            "pct_change",
            higher_is_good=True,
        )
        yoy_t, yoy_c = _format_delta(
            yc["total_flights"] if yc else None,
            yp["total_flights"] if yp else None,
            "pct_change",
            higher_is_good=True,
        )
        _render_kpi_card(
            "Total Flights",
            _format_flights(h["total_flights"]),
            mom_t,
            mom_c,
            kpi_bundle["mom_label"],
            yoy_t,
            yoy_c,
            kpi_bundle["yoy_label"],
        )

    with k2:
        val_str = f"{h['delay_rate']:.2f}%" if h["delay_rate"] is not None else "—"
        mom_t, mom_c = _format_delta(
            mc["delay_rate"] if mc else None,
            mp["delay_rate"] if mp else None,
            "pts",
            higher_is_good=False,
        )
        yoy_t, yoy_c = _format_delta(
            yc["delay_rate"] if yc else None,
            yp["delay_rate"] if yp else None,
            "pts",
            higher_is_good=False,
        )
        _render_kpi_card(
            "Arrival Delay Rate",
            val_str,
            mom_t,
            mom_c,
            kpi_bundle["mom_label"],
            yoy_t,
            yoy_c,
            kpi_bundle["yoy_label"],
        )

    with k3:
        val_str = f"{h['cancel_rate']:.2f}%" if h["cancel_rate"] is not None else "—"
        mom_t, mom_c = _format_delta(
            mc["cancel_rate"] if mc else None,
            mp["cancel_rate"] if mp else None,
            "pts",
            higher_is_good=False,
        )
        yoy_t, yoy_c = _format_delta(
            yc["cancel_rate"] if yc else None,
            yp["cancel_rate"] if yp else None,
            "pts",
            higher_is_good=False,
        )
        _render_kpi_card(
            "Cancellation Rate",
            val_str,
            mom_t,
            mom_c,
            kpi_bundle["mom_label"],
            yoy_t,
            yoy_c,
            kpi_bundle["yoy_label"],
        )

    with k4:
        val_str = f"{h['severity']:.1f} mins" if h["severity"] is not None else "—"
        mom_t, mom_c = _format_delta(
            mc["severity"] if mc else None,
            mp["severity"] if mp else None,
            "mins",
            higher_is_good=False,
        )
        yoy_t, yoy_c = _format_delta(
            yc["severity"] if yc else None,
            yp["severity"] if yp else None,
            "mins",
            higher_is_good=False,
        )
        _render_kpi_card(
            "Avg Delay Severity",
            val_str,
            mom_t,
            mom_c,
            kpi_bundle["mom_label"],
            yoy_t,
            yoy_c,
            kpi_bundle["yoy_label"],
        )

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # Main 2-Column Visual Grid
    left_col, right_col = st.columns([1.0, 1.25], gap="medium")

    with left_col:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Route Reliability Ranking</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="chart-subtitle">Top 10 routes by arrival delay rate (15+ mins)</div>',
                unsafe_allow_html=True,
            )

            ctrl1, ctrl2 = st.columns([1.45, 1.0])
            with ctrl1:
                ranking_mode = st.radio(
                    "Ranking Mode",
                    ["Highest Delays", "Lowest Delays"],
                    horizontal=True,
                    label_visibility="collapsed",
                )
            with ctrl2:
                min_flights = st.selectbox(
                    "Min Operated Flights",
                    [30, 100, 500, 1000, 2500],
                    index=2,
                    label_visibility="collapsed",
                    format_func=lambda x: f"Min {x:,} flights",
                )

            routes_df = _fetch_route_rankings(
                parquet_path,
                year_val,
                month_val,
                airline_val,
                origin_val,
                dest_val,
                ranking_mode,
                min_flights,
            )

            if routes_df.empty:
                st.info(
                    f"No routes have at least {min_flights:,} operated flights under this filter. "
                    "Lower the minimum flight threshold above to inspect smaller routes."
                )
            else:
                bar_color = "#B91C1C" if ranking_mode == "Highest Delays" else "#0F766E"
                max_rate = float(routes_df["delay_rate_pct"].max() or 0)
                fig_routes = go.Figure(
                    go.Bar(
                        x=routes_df["delay_rate_pct"],
                        y=routes_df["route"],
                        orientation="h",
                        marker_color=bar_color,
                        text=[f"{v:.1f}%" for v in routes_df["delay_rate_pct"]],
                        textposition="outside",
                        customdata=routes_df[
                            ["operated_flights", "delayed_flights", "avg_severity_mins"]
                        ].values,
                        hovertemplate=(
                            "<b>%{y}</b><br>"
                            "Arrival Delay Rate: %{x:.2f}%<br>"
                            "Operated Flights: %{customdata[0]:,.0f}<br>"
                            "Delayed Flights: %{customdata[1]:,.0f}<br>"
                            "Avg Delay Severity: %{customdata[2]:.1f} mins"
                            "<extra></extra>"
                        ),
                    )
                )
                fig_routes.update_layout(
                    height=525,
                    margin=dict(l=10, r=25, t=10, b=30),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(
                        title="Arrival Delay Rate (%)",
                        range=[0, max(max_rate * 1.24, 10)],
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
                st.plotly_chart(fig_routes, width="stretch")

    with right_col:
        # Top Right: Delay Cause Share by Haul Type
        with st.container(border=True):
            st.markdown('<div class="chart-title">Delay Cause Share by Haul Type</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="chart-subtitle">Share of total FAA arrival delay minutes across distance bands</div>',
                unsafe_allow_html=True,
            )

            haul_df = _fetch_haul_causes(
                parquet_path, year_val, month_val, airline_val, origin_val, dest_val
            )

            if haul_df.empty or float(haul_df["total_delay_mins"].sum() or 0) == 0:
                st.info("No attributed arrival delay minutes available for this filter.")
            else:
                fig_haul = go.Figure()
                for label, col_name, color in CAUSE_CONFIG:
                    shares = (
                        100.0 * haul_df[col_name] / haul_df["total_delay_mins"].replace(0, pd.NA)
                    ).fillna(0.0)
                    hours = haul_df[col_name] / 60.0
                    text_vals = [f"{s:.0f}%" if s >= 5.0 else "" for s in shares]

                    fig_haul.add_trace(
                        go.Bar(
                            name=label,
                            y=haul_df["haul_type"],
                            x=shares,
                            orientation="h",
                            marker_color=color,
                            text=text_vals,
                            textposition="inside",
                            insidetextanchor="middle",
                            textfont=dict(color="#FFFFFF", size=11),
                            customdata=hours,
                            hovertemplate=(
                                f"<b>{label}</b><br>"
                                "Haul Band: %{y}<br>"
                                "Share of Delay Mins: %{x:.1f}%<br>"
                                "Total Delay Hours: %{customdata:,.0f} hrs"
                                "<extra></extra>"
                            ),
                        )
                    )

                fig_haul.update_layout(
                    barmode="stack",
                    height=220,
                    margin=dict(l=10, r=15, t=35, b=20),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.05,
                        xanchor="center",
                        x=0.5,
                        font=dict(size=11),
                    ),
                    xaxis=dict(
                        range=[0, 100],
                        ticksuffix="%",
                        showgrid=False,
                        zeroline=False,
                        automargin=True,
                    ),
                    yaxis=dict(
                        showgrid=False,
                        zeroline=False,
                        automargin=True,
                        tickfont=dict(size=11, color="#1E293B"),
                    ),
                    font=dict(color="#1E293B"),
                )
                st.plotly_chart(fig_haul, width="stretch")

        # Bottom Right: Monthly Reliability Trend
        with st.container(border=True):
            st.markdown('<div class="chart-title">Monthly Reliability Trend</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="chart-subtitle">Cancelled volume vs. arrival delay rate over time</div>',
                unsafe_allow_html=True,
            )

            trend_df = _fetch_monthly_trend(
                parquet_path, year_val, month_val, airline_val, origin_val, dest_val
            )

            if trend_df.empty:
                st.info("No monthly trend data available for this selection.")
            else:
                trend_df["flight_date"] = pd.to_datetime(trend_df["flight_date"])
                fig_trend = make_subplots(specs=[[{"secondary_y": True}]])

                fig_trend.add_trace(
                    go.Bar(
                        x=trend_df["flight_date"],
                        y=trend_df["total_cancelled"],
                        name="Total Cancelled",
                        marker_color="#CBD5E1",
                        customdata=trend_df[["total_flights", "cancel_rate_pct"]].values,
                        hovertemplate=(
                            "<b>%{x|%b %Y}</b><br>"
                            "Cancelled Flights: %{y:,.0f}<br>"
                            "Total Flights: %{customdata[0]:,.0f}<br>"
                            "Cancellation Rate: %{customdata[1]:.2f}%"
                            "<extra></extra>"
                        ),
                    ),
                    secondary_y=False,
                )

                fig_trend.add_trace(
                    go.Scatter(
                        x=trend_df["flight_date"],
                        y=trend_df["delay_rate_pct"],
                        name="Arrival Delay Rate",
                        mode="lines+markers",
                        line=dict(color="#B91C1C", width=2.2),
                        marker=dict(size=4, color="#B91C1C"),
                        hovertemplate=(
                            "<b>%{x|%b %Y}</b><br>"
                            "Arrival Delay Rate: %{y:.2f}%"
                            "<extra></extra>"
                        ),
                    ),
                    secondary_y=True,
                )

                fig_trend.update_layout(
                    height=250,
                    margin=dict(l=55, r=55, t=35, b=25),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.05,
                        xanchor="center",
                        x=0.5,
                        font=dict(size=11),
                    ),
                    hovermode="x unified",
                    font=dict(color="#1E293B"),
                )
                fig_trend.update_xaxes(showgrid=False, zeroline=False, automargin=True)
                fig_trend.update_yaxes(
                    title_text="Cancelled",
                    showgrid=False,
                    zeroline=False,
                    automargin=True,
                    secondary_y=False,
                )
                fig_trend.update_yaxes(
                    title_text="Delay Rate",
                    ticksuffix="%",
                    showgrid=False,
                    zeroline=False,
                    automargin=True,
                    secondary_y=True,
                )
                st.plotly_chart(fig_trend, width="stretch")