# CENACE PML Analytics & Forecasting — Monclova Load Zone

An end-to-end data science pipeline for **Day-Ahead Market (MDA) electricity price forecasting** and **retrospective anomaly screening** across all 9 transmission nodes in Mexico's Monclova Load Zone (SIN, January 2024 – June 2025).

The repository covers reproducible CENACE API ingestion, exploratory time-series analysis, leak-free day-ahead forecasting (persistence baselines, SARIMAX, and Global Multi-Node XGBoost), held-out out-of-sample evaluation, and consensus-based retrospective anomaly screening. See the full executive slide deck in [`docs/Presentacion.pdf`](docs/Presentacion.pdf).

---

## Key Highlights

- **Reproducible API Extraction:** Automated ingestion from CENACE's public SW-PML service across 547 days and 9 nodes (Jan 1, 2024 – Jun 30, 2025), yielding **118,152 hourly records** with **zero nulls**. Multi-node batching (9 nodes per 7-day window) cut API calls by **88.9%** (79 requests vs. 711 single-node calls).
- **Leak-Free Day-Ahead Chronological Split:** Respects the **10:00 AM MDA bid cutoff** on operating day `D` so no realized `D+1` prices enter as features. Partitioned strictly into **Train (2024)**, **Validation (Q1 2025)**, and **Held-Out Test (Q2 2025)**.
- **Global Multi-Node XGBoost Outperforms All Baselines & SARIMAX:** In held-out **Test (Q2 2025)**, a single shared XGBoost model reduced **MAE by 16.8%** (`139.95` vs. `168.19 MXN/MWh`, `rMAE = 0.832`) and **RMSE by 15.1%** (`241.85` vs. `284.73 MXN/MWh`), beating daily persistence across **all 9 nodes** (`rMAE: 0.827–0.836`).
- **Retrospective Consensus Anomaly Screening:** Combines XGBoost forecast residuals (`P98.5 = 1,474.61 MXN/MWh`) with a 4D Isolation Forest on price components (`[PML, ENE, PER, CNG]`, `contamination=0.015`), surfacing **1,037 consensus flags** (`0.89%` of 116,640 analyzed node-hours, `Jaccard = 0.421`) and covering **92.0%** of extreme high-price observations (`PML > 10,000 MXN/MWh`).

---

## Model Evaluation & Forecasting Results

All metrics are averaged across the 9 Monclova nodes in **MXN/MWh**. Relative MAE is defined against the operational Daily Persistence baseline (`rMAE = MAE / MAE_daily`; values `< 1.000` indicate improvement). MAPE is intentionally excluded because observed prices include zero and negative values (min `-53.87 MXN/MWh` across the dataset).

### Validation Set (Q1 2025: Jan 1 – Mar 31, 2025 | 19,440 node-hours)

| Model | MAE (MXN/MWh) | RMSE (MXN/MWh) | rMAE (vs. Daily) |
|---|---:|---:|---:|
| Daily Persistence (`t - 24h`) | 212.85 | 314.97 | 1.000 |
| Weekly Persistence (`t - 168h`) | 279.50 | 387.60 | 1.313 |
| SARIMAX `(1,0,1)x(1,1,0)_24` + Exog | 231.36 | 313.12 | 1.087 |
| **Global Multi-Node XGBoost** | **197.44** | **289.53** | **0.928** |

Global XGBoost was selected on validation after achieving the lowest MAE (`-7.2%` vs. daily persistence) and RMSE (`-8.1%`) on all 9 nodes.

![Validation Comparison: SARIMAX vs. Global XGBoost vs. Actual PML](docs/images/val_model_comparison.png)
*Illustrative validation weeks on reference node `06MON-115`: Global XGBoost cuts error nearly in half during typical winter conditions (Feb 3–9: MAE `100.28` vs. `184.72 MXN/MWh`) and avoids SARIMAX's negative-price dip during the Sunday regime shift (Jan 13–19).*

### Held-Out Test Set (Q2 2025: Apr 1 – Jun 30, 2025 | 19,656 node-hours)

| Model | MAE (MXN/MWh) | RMSE (MXN/MWh) | rMAE (vs. Daily) | Improvement vs. Daily |
|---|---:|---:|---:|---|
| Daily Persistence (`t - 24h`) | 168.19 | 284.73 | 1.000 | Baseline |
| **Global Multi-Node XGBoost** | **139.95** | **241.85** | **0.832** | **-16.8% MAE / -15.1% RMSE** |

Improvement held uniformly across all 9 nodes (`MAE` reduction of `28.24 MXN/MWh`, per-node `rMAE` between `0.827` and `0.836`).

![Held-Out Test Forecast: Actual vs. Global XGBoost (May 12–18, 2025)](docs/images/test_forecast_may2025.png)
*Held-out Q2 test week on `06MON-115` (May 12–18, 2025; week MAE `188.61 MXN/MWh`). The model tracks diurnal structure and multi-day shifts while conservatively smoothing abrupt intraday peaks.*

---

## Retrospective Anomaly Screening

Analyzed over **116,640 node-hour observations** (Jan 8, 2024 – Jun 30, 2025, post-168h lag warmup) to prioritize unusual price intervals for analyst review once MDA prices are published:

| Detector / Layer | Calibration | Flagged Node-Hours | Share of Dataset | Coverage of `PML > 10,000` (n=402) |
|---|---|---:|---:|---:|
| XGBoost Forecast Residuals | `P98.5 = 1,474.61 MXN/MWh` | 1,750 | 1.50% | 92.0% |
| Multivariate Isolation Forest (`PML, ENE, PER, CNG`) | `contamination = 0.015` | 1,749 | 1.50% | 100.0% |
| **Consensus Flags (Intersection)** | **Joint Agreement (`Jaccard = 0.421`)** | **1,037** | **0.89%** | **92.0%** |

![Retrospective Anomaly Screening: Consensus Flags (May 20–26, 2024)](docs/images/anomaly_consensus_may2024.png)
*Retrospective consensus flags during the May 20–26, 2024 extreme-price week on `06MON-115` (`n = 24` flagged hours), capturing the reference node's historical peak of `26,094.06 MXN/MWh` on May 24 at 19:00.*

---

## Key Methodological Decisions & Limitations

- **Zero-leakage feature engineering (`lag_24` cutoff):** All autoregressive lags (`pml_lag_24`, `pml_lag_48`, `pml_lag_168`) and 24-hour rolling statistics (`pml_roll_mean_24`, `pml_roll_std_24` computed strictly on `pml_lag_24`) depend exclusively on prices already published before the **10:00 AM MDA cutoff on day `D`**, ensuring full causal validity for all 24 forecast hours of day `D+1`.
- **Why SARIMAX was discarded after validation (`rMAE = 1.087`):** Estimated via Gaussian maximum likelihood on 2024 with fixed additive day-of-week dummies (including a Sunday coefficient of `-308.84 MXN/MWh`), SARIMAX marginally reduced validation RMSE (`313.12` vs. `314.97`) but increased MAE by 8.7% over daily persistence and severely underpredicted Sunday regime shifts.
- **Why XGBoost underpredicts extreme price spikes:** Training with L1 loss (`objective='reg:absoluteerror'`) optimizes median/MAE accuracy rather than tail excursions, and relying solely on endogenous price history and calendar variables—without exogenous weather, load forecasts, fuel prices, or outage data—limits anticipation of abrupt scarcity spikes.
- **Retrospective anomaly screening caveat:** Both the residual threshold (`P98.5`) and Isolation Forest are calibrated on the analyzed 18-month history (where 2024 residuals are in-sample and 2025 residuals are out-of-sample), so results are descriptive and do not constitute an out-of-sample prospective evaluation. Inter-method Jaccard (`0.421`) measures agreement between two price-derived detectors rather than accuracy against labeled contingencies; physical causes require operational grid telemetry.

---

## Quick Start — Docker

> **Dataset Included:** The consolidated and audited dataset is already bundled at `data/interim/pml_mda.parquet` (118,152 hourly records). Re-downloading historical data via `python scripts/run_extraction.py` is **optional**—you can launch JupyterLab and run the notebooks immediately.

**Requirement:** Docker Desktop (Windows/macOS) or Docker Engine (Linux).

Run from the project root using PowerShell, CMD, or a Linux/macOS terminal:

```bash
docker build -t cenace-analytics .
docker run --rm -p 127.0.0.1:8888:8888 cenace-analytics
```

Open the JupyterLab URL displayed in the terminal. Docker provides a consistent Python 3.10 environment with all required dependencies.

**Note:** Changes made inside the container are not preserved after it is removed unless persistent storage is configured.

---

## Local Setup (Without Docker)

**Requirement:** Python 3.10.

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

**Windows (PowerShell):**

```powershell
.\venv\Scripts\Activate.ps1
```

**Windows (CMD):**

```cmd
venv\Scripts\activate.bat
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

Install dependencies and launch JupyterLab:

```bash
pip install -r requirements.txt
jupyter lab
```

---

## Notebooks

Notebooks are located in `notebooks/`.

> **Workflow Tip:** Because the audited dataset is already bundled (`data/interim/pml_mda.parquet`), you can run Notebook `01` to inspect API integration and schema validation in seconds, or proceed directly to Notebook `02` for exploratory analysis. Full historical re-extraction is handled separately via `python scripts/run_extraction.py`.

| Notebook | Description |
|---|---|
| `01_test_extraction.ipynb` | CENACE API integration test, response parsing inspection, and schema validation |
| `02_exploratory_data_analysis.ipynb` | Training-data exploration, diurnal/weekly cycles (ACF), and cross-node coupling |
| `03_sarimax_forecasting.ipynb` | Seasonal forecasting with SARIMAX `(1,0,1)x(1,1,0)_24` and rolling Kalman updates |
| `04_xgboost_forecasting.ipynb` | Leak-free feature engineering and Global Multi-Node XGBoost training |
| `05_model_comparison_and_test.ipynb` | Validation benchmark (Q1 2025), held-out test evaluation (Q2 2025), and 9-node grids |
| `06_anomaly_detection.ipynb` | Retrospective anomaly screening via forecast residuals, Isolation Forest, and consensus flags |

---

## Project Structure

```text
cenace-pml-analytics/
├── config.yaml                          # CENACE API settings, date range, and 9 Monclova nodes
├── Dockerfile                           # Reproducible Python 3.10 + JupyterLab container
├── requirements.txt                     # Pinned minimum dependency versions
├── data/
│   └── interim/
│       └── pml_mda.parquet              # Consolidated & audited dataset (118,152 rows, 0 nulls)
├── docs/
│   ├── Presentacion.pdf                 # Executive slide deck (architecture, results, production plan)
│   └── images/                          # High-resolution charts embedded in this README
├── notebooks/
│   ├── 01_test_extraction.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_sarimax_forecasting.ipynb
│   ├── 04_xgboost_forecasting.ipynb
│   ├── 05_model_comparison_and_test.ipynb
│   └── 06_anomaly_detection.ipynb
├── scripts/
│   └── run_extraction.py                # CLI pipeline for full 79-window CENACE extraction
└── src/
    ├── extract/
    │   ├── client.py                    # Resilient HTTP client (retries, backoff, rate limit, JSON cache)
    │   ├── parse.py                     # Raw CENACE JSON parser to structured hourly DataFrame
    │   └── windows.py                   # 7-day request windowing generator
    └── models/
        ├── metrics.py                   # MAE, RMSE, and per-node evaluation helpers
        ├── sarimax.py                   # SARIMAX feature prep, MLE fit, and rolling day-ahead forecast
        └── xgboost.py                   # Leak-free lag/rolling features and Global XGBoost train/predict
```

---

## Data and Presentation

- **Source:** CENACE's public SW-PML service.
- **System and market:** Sistema Interconectado Nacional (SIN), Mercado del Día en Adelanto (MDA).
- **Coverage:** January 1, 2024 – June 30, 2025 (547 days).
- **Dataset:** `data/interim/pml_mda.parquet` contains 118,152 hourly node-price records across the 9 nodes.
- **Units:** Prices and price components (`pml`, `pml_ene`, `pml_per`, `pml_cng`) are expressed in MXN/MWh.
- **Presentation:** See [`docs/Presentacion.pdf`](docs/Presentacion.pdf) for architecture, results, illustrative economic scale, and the proposed daily productionization plan.

### Monclova Load Zone Nodes (9)

`06AEO-115`, `06AHM-400`, `06FRO-115`, `06GRA-115`, `06MON-115`, `06MON-230`, `06RGS-115`, `06TKS-115`, and `06XOC-115`.

### Regenerating the Dataset (Optional)

```bash
python scripts/run_extraction.py
```

The pipeline downloads raw JSON responses from the CENACE API, converts them into a structured hourly table, and saves the consolidated Parquet dataset. This step is optional since `data/interim/pml_mda.parquet` is already bundled.
