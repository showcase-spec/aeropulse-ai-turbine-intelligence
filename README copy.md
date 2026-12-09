# AeroPulse AI — Wind Turbine Failure, Forecasting & Prescriptive Intelligence

An enterprise-grade wind turbine reliability, energy forecasting, and prescriptive maintenance platform built with **Python**, **Pandas/NumPy**, **Scikit-Learn**, **Plotly**, **Multi-Agent Orchestration**, and **Gradio**. It takes multi-sheet turbine operational and breakdown workbooks and progresses systematically from **descriptive diagnostics** to **predictive forecasting**, **cost-aware prescriptive actions**, and **GenAI / multi-agent operational briefings**.

---

## Table of Contents

1. [Tool Overview & Architecture](#1-tool-overview--architecture)
2. [Expected Input Data, File Format & Required Columns](#2-expected-input-data-file-format--required-columns)
3. [UI Controls, Runtime Parameters & Step-by-Step Usage](#3-ui-controls-runtime-parameters--step-by-step-usage)
4. [Techniques Used & Why This Approach Is Better](#4-techniques-used--why-this-approach-is-better)
5. [Important Points to Remember](#5-important-points-to-remember)
6. [Free Cloud Deployment & Local Setup](#6-free-cloud-deployment--local-setup)

---

## 1. Tool Overview & Architecture

Wind energy assets lose generation due to three broad operational regimes: **insufficient wind / weather conditions**, **turbine component or control failures**, and **grid or substation disruptions**. Simple spreadsheet summaries or reactive fault logs often hide recurring risk patterns until a major outage occurs.

AeroPulse AI is structured into five decoupled layers:

* **Data Ingestion & Feature Engineering (`src/data_pipeline.py`):** Reads all sheets in the Excel workbook, audits sheet dimensions, normalizes timestamps and numeric columns, reconciles daily generation/downtime hours with granular breakdown logs, and computes leakage-safe rolling features and 7-day forward targets.
* **Descriptive & Predictive ML Engine (`src/analytics_models.py`):** Computes fleet and per-turbine KPIs (`MWh` generated, estimated capacity-gap energy loss, `%PLF`, machine availability, downtime hours), forecasts multi-day daily generation with an 80% uncertainty band, and trains regression + classification models for next-7-day breakdown risk.
* **Prescriptive Optimization Engine (`src/prescriptive_engine.py`):** Combines 7-day breakdown risk probability, predicted downtime hours, historical fault remarks/codes, energy tariff (`$ / kWh`), and intervention cost (`$`) to prioritize actions (`P1 - Urgent (48h)`, `P2 - High (7d)`, `P3 - Routine`) by expected recoverable value and net benefit.
* **Multi-Agent & GenAI Orchestrator (`src/agentic_workflow.py`):** Runs specialized internal agents—**Telemetry Agent**, **Forecast & Risk Agent**, and **Prescriptive & RCA Agent**—and optionally synthesizes an executive narrative via an OpenAI-compatible LLM API while defaulting to a deterministic domain synthesis engine when no API key is provided.
* **Interactive Command UI (`app.py`):** Provides KPI cards, interactive Plotly charts, a prioritized prescriptive action queue, multi-agent reports, and a workbook sheet audit tab.

---

## 2. Expected Input Data, File Format & Required Columns

### File Format & Discovery
* **Supported File Format:** Microsoft Excel **`.xlsx`** workbook (parsed via `openpyxl`).
* **How the App Locates Your File:**
  1. First uses any `.xlsx` file uploaded directly into the **Workbook (.xlsx)** control in the UI.
  2. Otherwise searches common local paths for `Turbine_failure_data.xlsx` or `turbine_failure_data.xlsx` (current working directory, `./data`, the project directory containing `app.py`, and its parent folder).

### Sheet & Column Requirements

The workbook is designed around multi-sheet turbine logs (`Generation Data`, `BreakDown Data`, `Break_down_ML`, `dataset_dictionary`, `Use Cases`, `Description`, and `BD Summary`). Below are the expected columns and how the pipeline handles them:

#### A. `Generation Data` *(Mandatory Sheet)*
Must be present and non-empty.

| Column Name | Type | Requirement | Role in Pipeline |
| :--- | :--- | :--- | :--- |
| `Gen. Date` | Date / Datetime | **Mandatory** | Chronological timeline per turbine; invalid/missing dates are dropped. |
| `Loc. No.` | String / ID | **Mandatory** | Turbine identifier (e.g., `K410`, `P30`); used for grouping, filtering, lags, and joins. |
| `Gen. (kwh) DAY` | Numeric | **Mandatory** (defaults to `0.0` if missing) | Daily energy output in kWh; drives generation KPIs, rolling load features, and generation forecasts. |
| `MW` | Numeric | Recommended (defaults per turbine median or `1.0` MW) | Rated turbine capacity in MW; used to calculate theoretical daily energy ($24 \times \text{MW} \times 1000\text{ kWh}$) and estimated energy gap. |
| `%PLF DAY` | Numeric | Optional | Daily Plant Load Factor (%); used in descriptive KPIs and rolling PLF features if present. |
| `M/C Avail.%` | Numeric | Optional | Machine availability percentage; summarized in descriptive KPIs if present. |
| `GF`, `FM`, `S`, `U`, `NOR` | Numeric | Optional | Downtime hours by formula/cause code (e.g., grid failure, force majeure, scheduled, unplanned, normal/other); summed into `sheet_downtime_hrs`. |

#### B. `BreakDown Data` *(Optional / Recommended Sheet)*
Enriches daily telemetry with granular fault events and root-cause context. If absent or empty, the pipeline still runs using `Generation Data` downtime columns.

| Column Name | Type | Requirement | Role in Pipeline |
| :--- | :--- | :--- | :--- |
| `Gen. Date` | Date / Datetime | Required if sheet is present | Matched with `Loc. No.` to aggregate daily breakdown events and logged hours. |
| `Loc. No.` | String / ID | Required if sheet is present | Joins breakdown logs to specific turbines (`Loc. No.`). |
| `Breakdown Hrs.` | Numeric | Required if sheet is present (defaults to `0.0`) | Logged event downtime hours; reconciled with sheet downtime hours (`np.maximum`). |
| `Breakdown Remark` | String | Recommended | Specific fault description (e.g., pitch, encoder/CAN, voltage/grid, generator speed); drives Pareto chart and prescriptive action mapping. |
| `Formula Parameter` | String | Recommended | Categorizes event code (`GF`, `FM`, `U`, `S`, `NOR`, `RNA`, etc.) for RCA and action routing. |

#### C. Supporting / Reference Sheets *(Optional)*
* `Break_down_ML`, `dataset_dictionary`, `Use Cases`, `Description`, `BD Summary`: Audited and reported in the **Workbook Sheet Audit** tab (row and column counts) so workbook completeness is visible at a glance.

### Particular Data Expectations & Quality Rules
* **Consistent Turbine IDs:** Use exact, consistent `Loc. No.` strings across `Generation Data` and `BreakDown Data` so daily events join cleanly.
* **Chronological Coverage:** Multiple days per turbine are needed to compute rolling windows (`5d`, `7d`, `14d`, `30d`), `days_since_event`, and `next_7d_downtime_hrs`. Very short histories automatically fall back to rule/rolling estimates when training thresholds are not met.
* **Non-Negative Numeric Values:** Generation (`kWh`), `MW`, and downtime hours should be non-negative numeric values; non-numeric strings in numeric fields are coerced safely where possible.

---

## 3. UI Controls, Runtime Parameters & Step-by-Step Usage

### Input & Runtime Parameters

| Parameter / Control | Type | Default | Description & Impact |
| :--- | :--- | :--- | :--- |
| **Workbook (.xlsx)** | File Upload | Auto-detected `.xlsx` | Overrides default workbook lookup with a user-uploaded Excel file. |
| **Turbine (Loc. No.)** | Dropdown | `"ALL"` | Filters KPIs, forecast chart, Pareto chart, prescriptive queue, and agent brief to `"ALL"` turbines or a single `Loc. No.`. |
| **Horizon (Days)** | Slider (`7`–`30`, step `1`) | `14` | Sets how many future days of fleet daily generation are forecasted. |
| **Agentic AI Objective** | Textbox | `"Identify highest-risk turbines, key breakdown drivers, and optimal 7-day actions."` | Guides the focus of the multi-agent operational brief. |
| **Energy Tariff ($ / kWh)** | Number | `0.08` | Used in the prescriptive engine to value estimated 7-day recoverable energy (`MW * 1000 * pred_dt * 0.55 * tariff`). |
| **Action Cost ($)** | Number | `450.0` | Subtracted from expected 7-day value to compute `Net Action Value ($)` for each turbine action. |
| **LLM API Key (Optional)** | Password Textbox | Blank (`OPENAI_API_KEY` env) | If provided (or set via environment variable), calls an OpenAI-compatible `/chat/completions` endpoint; otherwise runs deterministic multi-agent synthesis. |

### Step-by-Step Guide to Using the UI

1. **Prepare or Upload Data:** Ensure `Turbine_failure_data.xlsx` is available locally or upload an `.xlsx` file in **Workbook (.xlsx)**.
2. **Select Scope & Horizon:** Choose `"ALL"` or a specific **Turbine (Loc. No.)**, and set **Horizon (Days)** (e.g., `14` days).
3. **Configure Economics & Copilot (Optional):** Expand **Economic & LLM Settings (Optional)** to enter site-specific **Energy Tariff ($ / kWh)**, **Action Cost ($)**, or an optional **LLM API Key**.
4. **Execute Pipeline:** Click **Run Pipeline** (the pipeline also runs automatically on initial page load).
5. **Analyze Results Across Sections:**
   * **KPI Cards:** Inspect analyzed turbine count, date window, total generated `MWh`, estimated energy gap (`MWh`), average `%PLF`, average availability, and 7-day risk model validation metrics (`AUC` and `MAE`).
   * **Forecasting & Diagnostics Tab:** Compare historical daily generation (`MWh`) against multi-day forecasts and the 80% band on the left chart, and inspect top breakdown drivers by downtime hours on the right chart.
   * **Prescriptive Action Queue Tab:** Review ranked turbine recommendations with `Priority`, `7d Risk Prob`, `Pred 7d Downtime (h)`, `Est 7d Value ($)`, `Net Action Value ($)`, `30d Loss (MWh)`, `Primary Fault / Code`, `Prescriptive Action`, and `Owner`.
   * **GenAI & Multi-Agent Brief Tab:** Read the synthesized operational summary and individual outputs from the Telemetry, Forecast & Risk, and Prescriptive/RCA agents.
   * **Workbook Sheet Audit Tab:** Verify every sheet detected in the workbook along with its row and column counts.

---

## 4. Techniques Used & Why This Approach Is Better

### Techniques Implemented
1. **Multi-Source Telemetry & Event Reconciliation:** Merges continuous daily generation logs with granular event-level breakdown logs on `(Loc. No., Gen. Date)` and reconciles downtime hours across sources.
2. **Leakage-Safe Temporal Feature Engineering:** Computes trailing rolling load (`past_5d_gen_kwh`, `past_7d_gen_kwh`), rolling downtime (`past_14d_downtime_hrs`), rolling energy gap (`past_30d_loss_kwh`), and elapsed time since prior event (`days_since_event`) strictly from past observations, while constructing forward 7-day targets (`next_7d_downtime_hrs` and `high_risk_next_7d` at $\ge 6.0\text{ hours}$) exclusively from future rows within each turbine's timeline.
3. **Time-Ordered Supervised Learning (`GradientBoostingRegressor` & `GradientBoostingClassifier`):**
   * **Generation Forecasting:** Uses day-of-week, month, lag features (`lag_1`, `lag_7`), rolling generation means (`roll_7_mean`, `roll_14_mean`), and recent downtime intensity (`dt_roll_7`) with an 80/20 chronological train/test split and `MAE` evaluation, producing an 80% forecast band.
   * **7-Day Breakdown Risk Modeling:** Trains a regression model for expected 7-day downtime hours (`MAE` in hours) and a classification model for high-risk 7-day downtime (`ROC-AUC`), with automatic fallback logic when historical training rows or class variation are limited.
4. **Value-at-Risk Prescriptive Scoring & Fault-Aware Routing:** Translates probabilistic risk and fault signatures (pitch/CAN/encoder vs. grid/voltage/line vs. mechanical/speed vs. general PM) into prioritized action tiers (`P1`, `P2`, `P3`) and net economic benefit (`Expected 7d Value - Action Cost`).
5. **Modular Multi-Agent Workflow with Resilient Fallback:** Separates data inspection, forecasting/risk evaluation, and prescriptive/RCA logic into distinct agent steps before optional LLM narrative synthesis.

### Why This Is Better Than Basic Approaches
* **Beyond Static Dashboards:** Static charts show what already happened; combining multi-day generation forecasts with 7-day breakdown risk scores highlights *upcoming* exposure before downtime accumulates.
* **Beyond Unranked Fault Logs:** Raw breakdown logs treat a routine/low-impact event or external grid issue the same as a high-probability, high-value turbine intervention; cost-aware ranking surfaces where maintenance effort yields the highest net value.
* **Prevents Data Leakage & Silent Failures:** Chronological per-turbine feature construction avoids future-to-past leakage, while graceful fallbacks for missing optional sheets, small sample sizes, or absent LLM API keys keep the workflow reliable in production.

---

## 5. Important Points to Remember

* **No Data Leakage Guarantee:** Keep historical sorting by `(Loc. No., Gen. Date)` intact when extending feature logic so future observations never leak into training features.
* **Model & Economic Assumptions:**
  * Theoretical daily energy is modeled as $\text{MW} \times 1000 \times 24\text{ kWh}$ and estimated energy gap clips capacity-minus-actual generation at zero; wind availability is not separately modeled when external wind-speed data is absent.
  * Recoverable 7-day energy uses a planning factor (`0.55`) multiplied by turbine capacity, predicted downtime hours, and your configured tariff (`$ / kWh`), minus intervention cost (`$`). Calibrate these inputs to your plant's actual PPA/tariff and O&M cost structure.
* **Engineering & Safety Sign-Off:** Treat model scores, prescriptive tags, and AI agent summaries as decision-support aids—always verify field actions against OEM maintenance manuals, SCADA telemetry, and site lock-out/tag-out (LOTO) safety protocols.
* **API Key Security:** Never hardcode API keys in source files or commit secrets to Git; pass `OPENAI_API_KEY` via environment variables or the runtime password field.

---

## 6. Free Cloud Deployment & Local Setup

### Local Setup
```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
python app.py