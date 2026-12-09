from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, roc_auc_score


def compute_descriptive_kpis(df: pd.DataFrame, bd_raw: pd.DataFrame) -> Dict[str, float | int | str]:
    total_gen_mwh = float(df["Gen. (kwh) DAY"].sum() / 1000.0)
    total_loss_mwh = float(df["estimated_loss_kwh"].sum() / 1000.0)
    avg_plf = float(df["%PLF DAY"].mean()) if "%PLF DAY" in df.columns else 0.0
    avg_avail = float(df["M/C Avail.%"].mean()) if "M/C Avail.%" in df.columns else 0.0
    total_bd_hrs = float(df["total_downtime_hrs"].sum())
    n_turbines = int(df["Loc. No."].nunique())
    date_min = df["Gen. Date"].min().strftime("%Y-%m-%d")
    date_max = df["Gen. Date"].max().strftime("%Y-%m-%d")

    top_fault = "N/A"
    if not bd_raw.empty and "Breakdown Remark" in bd_raw.columns:
        top_fault = str(bd_raw["Breakdown Remark"].value_counts().index[0])

    return {
        "turbines": n_turbines,
        "date_range": f"{date_min} to {date_max}",
        "total_gen_mwh": round(total_gen_mwh, 2),
        "est_loss_mwh": round(total_loss_mwh, 2),
        "avg_plf_pct": round(avg_plf, 2),
        "avg_avail_pct": round(avg_avail, 2),
        "total_downtime_hrs": round(total_bd_hrs, 1),
        "top_fault_remark": top_fault,
    }


def forecast_fleet_generation(df: pd.DataFrame, horizon_days: int = 14) -> Tuple[pd.DataFrame, float]:
    """
    Forecast daily fleet generation (kWh) over the next `horizon_days` using
    calendar + lag/rolling features with time-based validation.
    """
    daily = (
        df.groupby("Gen. Date", as_index=False)
        .agg(
            gen_kwh=("Gen. (kwh) DAY", "sum"),
            downtime_hrs=("total_downtime_hrs", "sum"),
            loss_kwh=("estimated_loss_kwh", "sum"),
        )
        .sort_values("Gen. Date")
        .reset_index(drop=True)
    )

    daily["dow"] = daily["Gen. Date"].dt.dayofweek
    daily["month"] = daily["Gen. Date"].dt.month
    daily["lag_1"] = daily["gen_kwh"].shift(1)
    daily["lag_7"] = daily["gen_kwh"].shift(7)
    daily["roll_7_mean"] = daily["gen_kwh"].shift(1).rolling(7, min_periods=1).mean()
    daily["roll_14_mean"] = daily["gen_kwh"].shift(1).rolling(14, min_periods=1).mean()
    daily["dt_roll_7"] = daily["downtime_hrs"].shift(1).rolling(7, min_periods=1).mean()

    features = ["dow", "month", "lag_1", "lag_7", "roll_7_mean", "roll_14_mean", "dt_roll_7"]
    valid = daily.dropna(subset=["lag_1", "lag_7"]).copy()

    mae = 0.0
    if len(valid) >= 40:
        split_idx = int(len(valid) * 0.8)
        train_df, test_df = valid.iloc[:split_idx], valid.iloc[split_idx:]
        model = GradientBoostingRegressor(random_state=42, max_depth=3, n_estimators=120)
        model.fit(train_df[features], train_df["gen_kwh"])
        preds_test = model.predict(test_df[features])
        mae = float(mean_absolute_error(test_df["gen_kwh"], preds_test))
        model.fit(valid[features], valid["gen_kwh"])
    else:
        model = None

    last_row = daily.iloc[-1].copy()
    history_kwh = list(daily["gen_kwh"].astype(float))
    history_dt = list(daily["downtime_hrs"].astype(float))
    future_rows: List[Dict] = []

    for step in range(1, horizon_days + 1):
        next_dt = last_row["Gen. Date"] + pd.Timedelta(days=step)
        lag_1 = history_kwh[-1]
        lag_7 = history_kwh[-7] if len(history_kwh) >= 7 else lag_1
        roll_7 = float(np.mean(history_kwh[-7:]))
        roll_14 = float(np.mean(history_kwh[-14:]))
        dt_roll_7 = float(np.mean(history_dt[-7:]))

        if model is not None:
            x_next = pd.DataFrame(
                [[next_dt.dayofweek, next_dt.month, lag_1, lag_7, roll_7, roll_14, dt_roll_7]],
                columns=features,
            )
            pred_kwh = float(max(model.predict(x_next)[0], 0.0))
        else:
            pred_kwh = float(max(roll_7, 0.0))

        future_rows.append(
            {
                "Gen. Date": next_dt,
                "forecast_gen_kwh": round(pred_kwh, 1),
                "lower_80_kwh": round(max(pred_kwh * 0.82, 0.0), 1),
                "upper_80_kwh": round(pred_kwh * 1.18, 1),
            }
        )
        history_kwh.append(pred_kwh)
        history_dt.append(dt_roll_7)

    hist_out = daily[["Gen. Date", "gen_kwh", "downtime_hrs", "loss_kwh"]].copy()
    hist_out["forecast_gen_kwh"] = np.nan
    hist_out["lower_80_kwh"] = np.nan
    hist_out["upper_80_kwh"] = np.nan

    fut_out = pd.DataFrame(future_rows)
    fut_out["gen_kwh"] = np.nan
    fut_out["downtime_hrs"] = np.nan
    fut_out["loss_kwh"] = np.nan

    combined = pd.concat([hist_out, fut_out], ignore_index=True)
    return combined, round(mae, 1)


def train_downtime_risk_models(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Predicts 7-day forward downtime hours (regression) and high-risk breakdown flag (classification)
    per turbine, returning latest turbine risk scores and validation metrics.
    """
    feature_cols = [
        "MW",
        "Gen. (kwh) DAY",
        "past_5d_gen_kwh",
        "past_7d_gen_kwh",
        "past_14d_downtime_hrs",
        "past_30d_loss_kwh",
        "days_since_event",
        "total_downtime_hrs",
    ]
    for c in feature_cols:
        if c not in df.columns:
            df[c] = 0.0

    train_df = df.dropna(subset=["next_7d_downtime_hrs", "high_risk_next_7d"]).copy()
    metrics = {"reg_mae_hrs": 0.0, "clf_roc_auc": 0.5}

    reg_model = GradientBoostingRegressor(random_state=42, max_depth=3, n_estimators=100)
    clf_model = GradientBoostingClassifier(random_state=42, max_depth=3, n_estimators=100)

    if len(train_df) >= 50 and train_df["high_risk_next_7d"].nunique() > 1:
        split = int(len(train_df) * 0.8)
        tr, te = train_df.iloc[:split], train_df.iloc[split:]
        reg_model.fit(tr[feature_cols], tr["next_7d_downtime_hrs"])
        clf_model.fit(tr[feature_cols], tr["high_risk_next_7d"].astype(int))

        reg_preds = np.clip(reg_model.predict(te[feature_cols]), 0.0, None)
        metrics["reg_mae_hrs"] = round(float(mean_absolute_error(te["next_7d_downtime_hrs"], reg_preds)), 2)

        if te["high_risk_next_7d"].nunique() > 1:
            probs = clf_model.predict_proba(te[feature_cols])[:, 1]
            metrics["clf_roc_auc"] = round(float(roc_auc_score(te["high_risk_next_7d"].astype(int), probs)), 3)

        reg_model.fit(train_df[feature_cols], train_df["next_7d_downtime_hrs"])
        clf_model.fit(train_df[feature_cols], train_df["high_risk_next_7d"].astype(int))
        use_ml = True
    else:
        use_ml = False

    latest = df.sort_values("Gen. Date").groupby("Loc. No.", as_index=False).last()
    if use_ml:
        latest["pred_next_7d_downtime_hrs"] = np.round(np.clip(reg_model.predict(latest[feature_cols]), 0.0, None), 2)
        latest["risk_prob_7d"] = np.round(clf_model.predict_proba(latest[feature_cols])[:, 1], 3)
    else:
        latest["pred_next_7d_downtime_hrs"] = np.round(latest["past_14d_downtime_hrs"] * 0.5, 2)
        latest["risk_prob_7d"] = np.round(np.clip(latest["past_14d_downtime_hrs"] / 24.0, 0.05, 0.95), 3)

    return latest, metrics