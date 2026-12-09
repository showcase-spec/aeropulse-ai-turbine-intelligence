from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd


def load_workbook_sheets(excel_path: str | Path) -> Dict[str, pd.DataFrame]:
    """Load all non-empty sheets from the turbine Excel workbook."""
    path = Path(excel_path)
    if not path.exists():
        raise FileNotFoundError(f"Workbook not found at: {path}")

    xl = pd.ExcelFile(path, engine="openpyxl")
    sheets: Dict[str, pd.DataFrame] = {}
    for name in xl.sheet_names:
        df = xl.parse(name)
        df = df.dropna(how="all").dropna(axis=1, how="all")
        sheets[name] = df
    return sheets


def build_master_turbine_dataset(sheets: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Clean and merge Generation Data and BreakDown Data into an analytical table
    with rolling telemetry, days since last breakdown/maintenance, and 7-day forward target.
    """
    gen_raw = sheets.get("Generation Data", pd.DataFrame()).copy()
    bd_raw = sheets.get("BreakDown Data", pd.DataFrame()).copy()

    if gen_raw.empty:
        raise ValueError("'Generation Data' sheet is empty or missing.")

    gen_raw.columns = [str(c).strip() for c in gen_raw.columns]
    gen_raw["Gen. Date"] = pd.to_datetime(gen_raw["Gen. Date"], errors="coerce")
    gen_raw = gen_raw.dropna(subset=["Gen. Date", "Loc. No."]).copy()
    gen_raw["Loc. No."] = gen_raw["Loc. No."].astype(str).str.strip()

    numeric_cols = [
        "MW",
        "Gen. (kwh) DAY",
        "Gen. (kwh) MTD",
        "Gen. (kwh) YTD",
        "%PLF DAY",
        "%PLF MTD",
        "%PLF YTD",
        "M/C Avail.%",
        "GF",
        "FM",
        "S",
        "U",
        "NOR",
    ]
    for col in numeric_cols:
        if col in gen_raw.columns:
            gen_raw[col] = pd.to_numeric(gen_raw[col], errors="coerce")

    code_cols = [c for c in ["GF", "FM", "S", "U", "NOR"] if c in gen_raw.columns]
    gen_raw["sheet_downtime_hrs"] = gen_raw[code_cols].fillna(0.0).sum(axis=1) if code_cols else 0.0

    # Aggregate breakdown events by turbine and date
    if not bd_raw.empty:
        bd_raw.columns = [str(c).strip() for c in bd_raw.columns]
        bd_raw["Gen. Date"] = pd.to_datetime(bd_raw["Gen. Date"], errors="coerce")
        bd_raw = bd_raw.dropna(subset=["Gen. Date", "Loc. No."]).copy()
        bd_raw["Loc. No."] = bd_raw["Loc. No."].astype(str).str.strip()
        bd_raw["Breakdown Hrs."] = pd.to_numeric(bd_raw.get("Breakdown Hrs.", 0.0), errors="coerce").fillna(0.0)
        bd_raw["Breakdown Remark"] = bd_raw.get("Breakdown Remark", "Unspecified").fillna("Unspecified").astype(str).str.strip()
        bd_raw["Formula Parameter"] = bd_raw.get("Formula Parameter", "UNK").fillna("UNK").astype(str).str.strip()

        bd_daily = (
            bd_raw.groupby(["Loc. No.", "Gen. Date"], as_index=False)
            .agg(
                bd_event_count=("Breakdown Hrs.", "count"),
                bd_logged_hrs=("Breakdown Hrs.", "sum"),
                top_remark=("Breakdown Remark", lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]),
                top_param=("Formula Parameter", lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]),
            )
        )
    else:
        bd_daily = pd.DataFrame(
            columns=["Loc. No.", "Gen. Date", "bd_event_count", "bd_logged_hrs", "top_remark", "top_param"]
        )

    df = pd.merge(gen_raw, bd_daily, on=["Loc. No.", "Gen. Date"], how="left")
    df["bd_event_count"] = df["bd_event_count"].fillna(0.0)
    df["bd_logged_hrs"] = df["bd_logged_hrs"].fillna(0.0)
    df["total_downtime_hrs"] = np.maximum(df["sheet_downtime_hrs"], df["bd_logged_hrs"])

    # Theoretical daily energy at 100% PLF: MW * 1000 kW * 24 h
    df["MW"] = df["MW"].fillna(df.groupby("Loc. No.")["MW"].transform("median")).fillna(1.0)
    df["theoretical_kwh_day"] = df["MW"] * 1000.0 * 24.0
    df["Gen. (kwh) DAY"] = df["Gen. (kwh) DAY"].fillna(0.0)
    df["estimated_loss_kwh"] = np.clip(df["theoretical_kwh_day"] - df["Gen. (kwh) DAY"], 0.0, None)

    df = df.sort_values(["Loc. No.", "Gen. Date"]).reset_index(drop=True)

    # Feature engineering per turbine without data leakage
    grp = df.groupby("Loc. No.", group_keys=False)
    df["past_5d_gen_kwh"] = grp["Gen. (kwh) DAY"].transform(lambda s: s.rolling(5, min_periods=1).sum())
    df["past_7d_gen_kwh"] = grp["Gen. (kwh) DAY"].transform(lambda s: s.rolling(7, min_periods=1).sum())
    df["past_14d_downtime_hrs"] = grp["total_downtime_hrs"].transform(lambda s: s.rolling(14, min_periods=1).sum())
    df["past_30d_loss_kwh"] = grp["estimated_loss_kwh"].transform(lambda s: s.rolling(30, min_periods=1).sum())
    df["plf_7d_mean"] = grp["%PLF DAY"].transform(lambda s: s.rolling(7, min_periods=1).mean()) if "%PLF DAY" in df.columns else 0.0

    # Days since last significant downtime / breakdown event (t_since_M style feature)
    def _days_since_event(sub: pd.DataFrame) -> pd.Series:
        out = []
        last_dt = None
        event_flag = (sub["total_downtime_hrs"] >= 1.0) | (sub["bd_event_count"] > 0)
        for dt, is_ev in zip(sub["Gen. Date"], event_flag):
            if last_dt is None:
                out.append(30.0)
            else:
                out.append(float(max((dt - last_dt).days, 0)))
            if is_ev:
                last_dt = dt
        return pd.Series(out, index=sub.index)

    df["days_since_event"] = grp.apply(_days_since_event, include_groups=False).reset_index(level=0, drop=True)

    # Next 7-day forward observed downtime target (aligned with Break_down_ML concept)
    def _next_7d_downtime(sub: pd.DataFrame) -> pd.Series:
        vals = sub["total_downtime_hrs"].to_numpy(dtype=float)
        fwd = np.zeros(len(vals), dtype=float)
        for i in range(len(vals)):
            end_idx = min(len(vals), i + 8)
            fwd[i] = np.sum(vals[i + 1 : end_idx]) if i + 1 < end_idx else np.nan
        return pd.Series(fwd, index=sub.index)

    df["next_7d_downtime_hrs"] = grp.apply(_next_7d_downtime, include_groups=False).reset_index(level=0, drop=True)
    df.loc[df["next_7d_downtime_hrs"].isna(), "high_risk_next_7d"] = np.nan

    return df, gen_raw, bd_raw