# BTS Flight Operations & Reliability Analytics

An interactive aviation analytics and machine learning application built on **38.3 million U.S. domestic flights (2018–2023)** from the Bureau of Transportation Statistics (BTS). The app unifies descriptive BI reporting, live ML inference, prescriptive route playbooks, and holdout model diagnostics on a lightweight **~26.2 MB** Hugging Face artifact footprint.

> **Live App:** *(Add your Streamlit Community Cloud URL here after deployment)*  
> **Upstream Data Pipeline:** Built with dbt Core, DuckDB, and MotherDuck; artifacts hosted on Hugging Face (`LESSONED/bts-models`).

---

## Architecture & Engineering Highlights

* **Zero-Disk / Low-RAM Query Pattern:** Rather than loading 38.3M raw rows or full Pandas tables into memory on startup, `src/data_loader.py` caches the 663,670-row `marts_bi.parquet` mart (~9.2 MB) and evaluation Parquets from Hugging Face once and executes parameterized in-memory **DuckDB** SQL queries directly over Parquet (`read_parquet`).
* **FAA-Compliant Delay Attribution:** Delay cause breakdowns track the 5 official FAA arrival-delay minute categories (`Late Aircraft`, `Carrier`, `NAS`, `Weather`, `Security`) with zero `Unattributed` slice, paired with explicit `MoM` and `YoY` comparison periods.
* **Strict Inference Contracts:** All three `.joblib.gz` model bundles enforce exact training column ordering, cyclical feature encodings, categorical levels, and schema validation before inference.
* **Dual Secret Resolution:** Reads `HF_TOKEN` from `.streamlit/secrets.toml` (local / Streamlit Community Cloud) with automatic fallback to environment variables (`-e HF_TOKEN=...` for Docker).

---

## Baseline Network Metrics (2018–2023)

| Metric | Value | Definition |
| :--- | :---: | :--- |
| **Total Flights** | `38.33M` | 38,325,228 scheduled domestic flights across 19 carriers and 382 origin airports |
| **Arrival Delay Rate** | `18.36%` | Operated flights arriving 15+ minutes late (`total_arr_delay_15 / operated_flights`) |
| **Cancellation Rate** | `2.36%` | Cancelled share of total scheduled flights |
| **Avg Delay Severity** | `67.05 mins` | Mean delay duration across 15+ minute arrival-delayed flights |

---

## Application Modules

### 1. Overview (Descriptive BI)
* Sidebar slicers for **Year**, **Month**, **Origin**, **Destination**, and **Airline**.
* Four executive KPI cards with explicit `MoM` and `YoY` period deltas and inverted reliability color semantics.
* **Route Reliability Ranking** (`Highest Delays` / `Lowest Delays`) with an adjustable minimum operated-flight threshold to prevent low-volume seasonal routes from distorting Top 10 rankings.
* **Delay Cause Share by Haul Type** (100% stacked FAA delay-minute share across Short, Medium, and Long haul bands) and **Monthly Reliability Trend** (cancelled volume vs. arrival delay rate).

### 2. Predictor (Live ML Simulators)
* **Flight Delay Risk (`Logistic Regression`):** Computes cyclical time encodings (`month`, `day_of_week`, `hour`), derives the 4 schedule `time_block` windows, auto-fills route distance and recent 30-flight origin/airline delay rates, and plots a 24-hour departure sensitivity curve.
* **Airline Window Forecast (`LightGBM`):** Pre-seeds operational volume, stage length, and rolling delay-rate lags from each carrier's recent holdout baseline to forecast sub-day departure-block delay rates.
* **Route Risk Archetype (`K-Means`):** Loads real airline-route profiles and lets users adjust delay rate, severity, cancellations, and cause shares to test cluster transitions and standardized centroid proximity.

### 3. Decisions (Prescriptive Playbooks)
* Operationalizes **15,635 clustered airline-route corridors** into three targeted intervention playbooks:
  * **Cluster 0 — Carrier & Weather Corridors (`3,775` routes):** Low delay frequency (`14.3%`), deep disruption (`89.1m` avg), driven by Carrier (`53.7%`) and Weather (`10.8%`).
  * **Cluster 1 — Airspace-Congested Hubs (`3,518` routes):** Elevated cancellation risk (`2.9%`), driven by NAS flow control (`38.3%`).
  * **Cluster 2 — Cascading High-Frequency Routes (`8,342` routes):** Highest delay rate (`20.9%`), dominated by Late Aircraft knock-on delays (`48.2%`).
* Includes a **Frequency vs. Severity Exposure Map**, **Driver Fingerprint**, and a downloadable **Top 25 Priority Intervention Queue** ranked by estimated total delay hours absorbed.

### 4. Audit (Model Governance & Holdout Diagnostics)
* **Classification:** Interactive decision-threshold slider (`0.20–0.80`), live Confusion Matrix, Risk-Score Decile Lift chart, and recall/precision breakdown by departure block.
* **Time-Series:** Carrier-filterable Weekly Actual vs. Predicted delay rate trend (`Sep 2022 – Dec 2023`), residual distribution, and carrier MAE/RMSE/Bias scorecard.
* **Clustering:** Route vs. flight volume balance, standardized centroid Z-score heatmap, and original-unit centroid table.

---

## Model Registry & Holdout Performance

| Task | Model | Features | Holdout Scope | Key Metrics | Engineering Notes |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Flight Delay Risk** | Logistic Regression (`TargetEncoder` + `StandardScaler`) | 15 | 74,593 flights | ROC-AUC `0.7301` · F1 `0.4562` | Trained with `class_weight='balanced'`; scores center on `0.50` rather than raw `18.36%` incidence. |
| **Window Delay Forecast** | LightGBM Regressor | 23 | 142,839 sub-day windows | RMSE `0.1370` · MAE `0.0854` | Uses 1d/7d/30d lags, 7d/30d/90d rolling stats, and strict 19-carrier categorical schema. |
| **Route Segmentation** | K-Means (`k=3`, `StandardScaler`) | 14 | 15,635 airline-route pairs | Silhouette `0.1804` | Continuous operational spectrum; Z-score heatmap confirms clear separation by primary delay driver. |

---

## Repository Structure

```text
bts-analytic-app/
├── .streamlit/
│   └── config.toml          # Off-white & deep-slate theme
├── src/
│   ├── __init__.py
│   ├── data_loader.py       # HF artifact caching, schema validation, DuckDB runner
│   ├── tab_overview.py      # Descriptive BI dashboard
│   ├── tab_predictor.py     # Live inference simulators (LogReg, LightGBM, K-Means)
│   ├── tab_decisions.py     # Prescriptive playbooks & priority queue
│   └── tab_audit.py         # Holdout diagnostics & governance checks
├── app.py                   # Application entry point & custom CSS
├── Dockerfile               # Production container build
├── .dockerignore
├── requirements.txt
└── README.md