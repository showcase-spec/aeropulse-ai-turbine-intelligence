from __future__ import annotations

import pandas as pd


def generate_prescriptive_actions(
    latest_turbine_df: pd.DataFrame,
    bd_raw: pd.DataFrame,
    tariff_per_kwh: float = 0.08,
    intervention_cost_usd: float = 450.0,
) -> pd.DataFrame:
    """
    Translates risk scores, recent generation losses, and historical fault remarks
    into prioritized, cost-aware prescriptive maintenance & operations actions.
    """
    fault_lookup = {}
    if not bd_raw.empty and "Loc. No." in bd_raw.columns:
        for loc, grp in bd_raw.groupby("Loc. No."):
            top_rem = grp["Breakdown Remark"].value_counts().index[0] if "Breakdown Remark" in grp.columns and not grp.empty else "General Inspection"
            top_fp = grp["Formula Parameter"].value_counts().index[0] if "Formula Parameter" in grp.columns and not grp.empty else "U"
            fault_lookup[str(loc)] = (str(top_rem), str(top_fp))

    rows = []
    for _, r in latest_turbine_df.iterrows():
        loc = str(r["Loc. No."])
        mw = float(r.get("MW", 1.0))
        risk_prob = float(r.get("risk_prob_7d", 0.0))
        pred_dt = float(r.get("pred_next_7d_downtime_hrs", 0.0))
        loss_30d_kwh = float(r.get("past_30d_loss_kwh", 0.0))
        days_since = float(r.get("days_since_event", 30.0))

        recoverable_kwh_7d = mw * 1000.0 * pred_dt * 0.55
        expected_value_7d = recoverable_kwh_7d * tariff_per_kwh
        net_benefit = expected_value_7d - intervention_cost_usd

        remark, param = fault_lookup.get(loc, ("Scheduled PM & Sensor Audit", "U"))
        rem_lower = remark.lower()

        if "pitch" in rem_lower or "can" in rem_lower or "encoder" in rem_lower:
            action = "Inspect pitch system, CAN bus cabling & resolver/encoder calibration"
            owner = "Field Mechanical/Controls Team"
        elif "grid" in rem_lower or "voltage" in rem_lower or "line" in rem_lower or param == "GF":
            action = "Coordinate substation/grid protection & voltage asymmetry check with utility"
            owner = "Grid & Electrical Ops"
        elif "speed" in rem_lower or "mech" in rem_lower or param == "U":
            action = "Perform drivetrain/generator overspeed & vibration health check"
            owner = "Reliability Engineering"
        else:
            action = "Execute preventive inspection & verify SCADA availability counters"
            owner = "Site O&M Lead"

        if risk_prob >= 0.65 or pred_dt >= 8.0:
            priority = "P1 - Urgent (48h)"
        elif risk_prob >= 0.35 or pred_dt >= 3.0 or days_since <= 7.0:
            priority = "P2 - High (7d)"
        else:
            priority = "P3 - Routine"

        rows.append(
            {
                "Loc. No.": loc,
                "MW": round(mw, 2),
                "Priority": priority,
                "7d Risk Prob": round(risk_prob, 2),
                "Pred 7d Downtime (h)": round(pred_dt, 1),
                "Est 7d Value ($)": round(expected_value_7d, 0),
                "Net Action Value ($)": round(net_benefit, 0),
                "30d Loss (MWh)": round(loss_30d_kwh / 1000.0, 1),
                "Primary Fault / Code": f"{remark} [{param}]",
                "Prescriptive Action": action,
                "Owner": owner,
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["7d Risk Prob", "Net Action Value ($)"], ascending=[False, False]).reset_index(drop=True)