# BTS Flight Operations & Reliability Analytics

An interactive aviation analytics and machine learning application built on **38.89 million U.S. domestic flights across 72 complete months (2018–2023)** from the Bureau of Transportation Statistics (BTS). The app unifies descriptive BI reporting, live ML inference, prescriptive route playbooks, and holdout model diagnostics on a lightweight Hugging Face artifact footprint.

> **Live App:** **[Launch BTS Analytics App](https://bts-analytic-app-amhqn2hd5sulwyh8o2rkzs.streamlit.app/)**  
> **Upstream Data Pipeline:** Built with dbt Core, DuckDB, and MotherDuck; artifacts hosted on Hugging Face (`LESSONED/bts-models`).

---

## Architecture & Engineering Highlights

* **Zero-Disk / Low-RAM Query Pattern:** Rather than loading 38.89M raw rows or full Pandas tables into memory on startup, `src/data_loader.py` caches the pre-aggregated `marts_bi.parquet` mart and evaluation Parquets from Hugging Face once and executes parameterized in-memory **DuckDB** SQL queries directly over Parquet (`read_parquet`).
* **FAA-Compliant Delay Attribution:** Delay cause breakdowns track the 5 official FAA arrival-delay minute categories (Late Aircraft, Carrier, NAS, Weather, Security) with zero unattributed slice, paired with explicit MoM and YoY comparison periods.
* **Strict Inference Contracts:** All three `.joblib.gz` model bundles enforce exact training column ordering, cyclical feature encodings, categorical levels, and schema validation before inference.
* **Dual Secret Resolution:** Reads `HF_TOKEN` from `.streamlit/secrets.toml` (local / Streamlit Community Cloud) with automatic fallback to environment variables (`-e HF_TOKEN=...` for Docker).

---

## Baseline Network Metrics (2018–2023)

| Metric | Value | Definition |
| :--- | :---: | :--- |
| **Total Flights** | 38.89M | Scheduled U.S. domestic flights across 72 complete months (2018–2023) |
| **Arrival Delay Rate** | 18.29% | Operated flights arriving 15+ minutes late (`total_arr_delay_15 / operated_flights`) |
| **Cancellation Rate** | 2.33% | Cancelled share of total scheduled flights |
| **Avg Delay Severity** | 67.0 mins | Mean delay duration across 15+ minute arrival-delayed flights |

---

## Application Modules

### 1. Overview (Descriptive BI)
* Sidebar slicers for **Year**, **Month**, **Origin**, **Destination**, and **Airline**.
* Four executive KPI cards with explicit MoM and YoY period deltas and inverted reliability color semantics.
* **Route Reliability Ranking** (Highest Delays / Lowest Delays) with an adjustable minimum operated-flight threshold to prevent low-volume seasonal routes from distorting Top 10 rankings.
* **Delay Cause Share by Haul Type** (100% stacked FAA delay-minute share across Short, Medium, and Long haul bands) and **Monthly Reliability Trend** (cancelled volume vs. arrival delay rate).

### 2. Predictor (Live ML Simulators)
* **Flight Delay Risk (`Logistic Regression`):** Computes cyclical time encodings (`month`, `day_of_week`, `hour`), derives the 4 schedule `time_block` windows, auto-fills route distance and recent 30-flight origin/airline delay rates, and plots a 24-hour departure sensitivity curve.
* **Airline Window Forecast (`LightGBM`):** Pre-seeds operational volume, stage length, and rolling delay-rate lags from each carrier's recent holdout baseline to forecast sub-day departure-block delay rates.
* **Route Risk Archetype (`K-Means`, `k = 4`):** Loads real airline-route profiles and lets users adjust delay rate, severity, cancellations, and cause shares to test transitions across the 4 operational archetypes and inspect standardized centroid proximity.

### 3. Decisions (Prescriptive Route Playbooks)
* Segments **15,676 airline-route corridors** into 4 actionable operational playbooks:
  * **Cluster 0 — Carrier & Weather Corridors (`3,789` routes):** Driven by Carrier (`54%`) and Weather (`11%`) minutes with the deepest average delay severity (`89.05 mins`). Focuses on maintenance spares, crew reserves, and severe-weather contingency blocks.
  * **Cluster 1 — Airspace-Congested Hubs (`3,519` routes):** Driven by NAS congestion (`38%`) and elevated cancellation risk (`3%`). Focuses on de-peaking arrival banks, ATC ground-delay coordination, and hub connection buffers.
  * **Cluster 2 — Security-Outlier Routes (`10` routes):** Captures extreme security-driven anomaly corridors (`30%` security share, `26%` delay rate). Focuses on terminal screening audits and peak-hour TSA staffing coordination.
  * **Cluster 3 — Cascading High-Frequency Routes (`8,358` routes):** Highest average traffic (`2,824` flights/route) dominated by Late Aircraft knock-on effects (`48%`). Focuses on afternoon turnaround buffers, tail-swap recovery, and protecting morning departures.
* Includes a route exposure scatter plot (delay depth vs. frequency), cause-fingerprint breakdown, and a downloadable priority intervention queue.

### 4. Audit (Model Governance & Holdout Diagnostics)
* **Classification Audit:** Interactive decision-threshold slider updating the confusion matrix, risk-score decile lift chart, and departure-block performance breakdown on the `75,876`-flight chronological holdout.
* **Time-Series Audit:** Weekly actual-vs.-predicted delay rate trend line, residual error histogram, and carrier-level MAE/RMSE scorecard pulled dynamically from the exported holdout Parquet.
* **Clustering Audit:** Route-vs.-flight volume balance, standardized centroid Z-score heatmap across all 4 clusters, and mean corridor metric table.

---

## Champion Model Benchmarks (Chronological Holdout)

| Task | Champion Model | Key Holdout Metrics | Notes |
| :--- | :--- | :--- | :--- |
| **Flight Delay Classification** | Logistic Regression (`L2`, `C=1.0`, `liblinear`) | **F1:** `0.45` (CV: `0.4194`) · **Precision:** `0.34` · **Recall:** `0.69` · **Accuracy:** `66%` | Outperformed tuned LightGBM and XGBoost on CV F1, accuracy, and false-positive rate (`n = 75,876`) |
| **Airline Window Forecasting** | LightGBM Regressor | **RMSE:** `0.1365` · **MAE:** `0.0849` (CV MAE: `0.0768`) | Trained on 80% chronological split; evaluated out-of-sample on the final 20% |
| **Route Risk Segmentation** | K-Means (`k = 4`) | **Silhouette Score:** `0.1831` | Segments `15,676` airline-route corridors into 4 distinct operational archetypes |

---

## Repository Structure

```text
bts-analytic-app/
├── .streamlit/          # Theme and local secrets configuration
├── src/
│   ├── data_loader.py   # Cached Hugging Face artifact loader & DuckDB helpers
│   ├── tab_overview.py  # Descriptive BI dashboard module
│   ├── tab_predictor.py # Live ML inference simulators
│   ├── tab_decisions.py # 4-cluster prescriptive playbooks & intervention queue
│   └── tab_audit.py     # Model governance & holdout diagnostics
├── app.py               # Main Streamlit entry point & layout styling
├── Dockerfile           # Containerized deployment configuration
├── requirements.txt     # Python dependencies
└── README.md
```

---

## Running Locally

### Local Python
```bash
pip install -r requirements.txt
# Add HF_TOKEN="your_huggingface_token" to .streamlit/secrets.toml
streamlit run app.py
```

### Docker
```bash
docker build -t bts-analytic-app .
docker run -p 8501:8501 -e HF_TOKEN="your_huggingface_token" bts-analytic-app
```