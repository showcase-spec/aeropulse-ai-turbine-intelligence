from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv
import gradio as gr
import pandas as pd
import plotly.graph_objects as go

# Load environment variables from .env before reading os.getenv()
load_dotenv()

from src.data_pipeline import load_workbook_sheets, build_master_turbine_dataset
from src.analytics_models import compute_descriptive_kpis, forecast_fleet_generation, train_downtime_risk_models
from src.prescriptive_engine import generate_prescriptive_actions
from src.rag_engine import TurbineRAGStore
from src.agentic_workflow import TurbineAgentOrchestrator

CANDIDATE_FILENAMES = ["Turbine_failure_data.xlsx", "turbine_failure_data.xlsx"]

DEFAULT_TARIFF = float(os.getenv("ENERGY_TARIFF_USD_KWH", "0.08"))
DEFAULT_COST = float(os.getenv("ACTION_COST_USD", "450.0"))
DEFAULT_HORIZON = int(os.getenv("DEFAULT_FORECAST_HORIZON", "14"))
DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
ENV_GROQ_KEY_SET = bool(os.getenv("GROQ_API_KEY", "").strip())


def _resolve_workbook_path(uploaded_file: Optional[str]) -> Optional[Path]:
    if uploaded_file:
        p = Path(uploaded_file)
        if p.exists():
            return p

    search_roots = [
        Path.cwd(),
        Path.cwd() / "data",
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parent / "data",
        Path(__file__).resolve().parent.parent,
    ]
    for root in search_roots:
        for fname in CANDIDATE_FILENAMES:
            candidate = root / fname
            if candidate.exists():
                return candidate
    return None


def _empty_figure(title: str, subtitle: str = "Place or upload Turbine_failure_data.xlsx to render telemetry") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=f"<b>{title}</b><br><span style='font-size:13px;color:#94A3B8'>{subtitle}</span>",
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=16, color="#E2E8F0"),
    )
    fig.update_layout(
        paper_bgcolor="rgba(15, 23, 42, 0.72)",
        plot_bgcolor="rgba(15, 23, 42, 0.40)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        margin=dict(l=24, r=24, t=36, b=24),
        height=430,
    )
    return fig


def _build_forecast_chart(forecast_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    hist = forecast_df.dropna(subset=["gen_kwh"])
    fut = forecast_df.dropna(subset=["forecast_gen_kwh"])

    fig.add_trace(
        go.Scatter(
            x=hist["Gen. Date"],
            y=hist["gen_kwh"] / 1000.0,
            mode="lines",
            name="Actual Gen (MWh)",
            line=dict(color="#38BDF8", width=2.2),
        )
    )
    if not fut.empty:
        fig.add_trace(
            go.Scatter(
                x=fut["Gen. Date"],
                y=fut["forecast_gen_kwh"] / 1000.0,
                mode="lines+markers",
                name="Forecast Gen (MWh)",
                line=dict(color="#FBBF24", width=2.5, dash="dash"),
                marker=dict(size=6, color="#FBBF24"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=list(fut["Gen. Date"]) + list(fut["Gen. Date"])[::-1],
                y=list(fut["upper_80_kwh"] / 1000.0) + list(fut["lower_80_kwh"] / 1000.0)[::-1],
                fill="toself",
                fillcolor="rgba(251, 191, 36, 0.16)",
                line=dict(color="rgba(255,255,255,0)"),
                name="80% Band",
            )
        )

    fig.update_layout(
        title=dict(text="Fleet Daily Generation & Forecast (MWh)", font=dict(size=15, color="#F8FAFC"), x=0.02),
        xaxis=dict(title="Date", gridcolor="rgba(148,163,184,0.14)", color="#CBD5E1"),
        yaxis=dict(title="Energy (MWh)", gridcolor="rgba(148,163,184,0.14)", color="#CBD5E1"),
        paper_bgcolor="rgba(15, 23, 42, 0.72)",
        plot_bgcolor="rgba(15, 23, 42, 0.40)",
        font=dict(color="#E2E8F0", size=12),
        height=430,
        margin=dict(l=55, r=24, t=48, b=85),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5, font=dict(size=11)),
    )
    return fig


def _build_pareto_chart(bd_raw: pd.DataFrame) -> go.Figure:
    if bd_raw.empty or "Breakdown Remark" not in bd_raw.columns:
        return _empty_figure("No Breakdown Events", "No breakdown rows match the active turbine filter.")

    agg = (
        bd_raw.groupby("Breakdown Remark", as_index=False)
        .agg(events=("Breakdown Hrs.", "count"), total_hrs=("Breakdown Hrs.", "sum"))
        .sort_values("total_hrs", ascending=False)
        .head(8)
    )
    short_labels = [lbl if len(lbl) <= 22 else lbl[:20] + "…" for lbl in agg["Breakdown Remark"]]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=short_labels,
            y=agg["total_hrs"],
            name="Downtime Hours",
            marker=dict(
                color=agg["total_hrs"],
                colorscale=[[0, "#0284C7"], [0.5, "#38BDF8"], [1, "#F97316"]],
                line=dict(width=0),
            ),
            hovertext=agg["Breakdown Remark"],
            hovertemplate="<b>%{hovertext}</b><br>Total Downtime: %{y:.1f} hrs<br>Events: %{customdata}<extra></extra>",
            customdata=agg["events"],
        )
    )

    fig.update_layout(
        title=dict(text="Top Breakdown Drivers by Downtime (Hours)", font=dict(size=15, color="#F8FAFC"), x=0.02),
        xaxis=dict(title="Breakdown Mode", tickangle=-28, gridcolor="rgba(148,163,184,0.12)", color="#CBD5E1"),
        yaxis=dict(title="Downtime (Hours)", gridcolor="rgba(148,163,184,0.14)", color="#CBD5E1"),
        paper_bgcolor="rgba(15, 23, 42, 0.72)",
        plot_bgcolor="rgba(15, 23, 42, 0.40)",
        font=dict(color="#E2E8F0", size=12),
        height=430,
        margin=dict(l=55, r=24, t=48, b=95),
    )
    return fig


def _render_kpi_cards(kpis: dict, risk_metrics: dict, source_label: str) -> str:
    groq_badge = "Groq Active" if ENV_GROQ_KEY_SET else "Deterministic / Runtime Key"
    cards = [
        ("Turbines Analyzed", f"{kpis['turbines']}", source_label),
        ("Total Generation", f"{kpis['total_gen_mwh']:,} MWh", f"Range: {kpis['date_range']}"),
        ("Est. Energy Gap", f"{kpis['est_loss_mwh']:,} MWh", f"Avg PLF: {kpis['avg_plf_pct']}%"),
        ("Machine Availability", f"{kpis['avg_avail_pct']}%", f"Downtime: {kpis['total_downtime_hrs']:,} hrs"),
        ("7d Risk / LLM Mode", f"AUC {risk_metrics['clf_roc_auc']}", f"{groq_badge} • MAE {risk_metrics['reg_mae_hrs']}h"),
    ]
    html_cards = "".join(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{val}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """
        for label, val, sub in cards
    )
    return f'<div class="kpi-grid">{html_cards}</div>'


def run_full_pipeline(
    excel_file: Optional[str],
    turbine_filter: str,
    horizon_days: int,
    tariff_usd: float,
    intervention_cost: float,
    agent_query: str,
    api_key_input: str,
    model_input: str,
):
    resolved_path = _resolve_workbook_path(excel_file)
    if resolved_path is None:
        empty_kpis = {
            "turbines": 0,
            "date_range": "Awaiting workbook",
            "total_gen_mwh": 0.0,
            "est_loss_mwh": 0.0,
            "avg_plf_pct": 0.0,
            "avg_avail_pct": 0.0,
            "total_downtime_hrs": 0.0,
        }
        empty_actions = pd.DataFrame(
            columns=["Loc. No.", "Priority", "7d Risk Prob", "Pred 7d Downtime (h)", "Net Action Value ($)", "Prescriptive Action"]
        )
        empty_sheets = pd.DataFrame(columns=["Sheet Name", "Rows", "Columns"])
        notice = (
            "### Workbook Not Found Yet\n"
            "Place **`Turbine_failure_data.xlsx`** inside your project folder or upload it via **Workbook (.xlsx)** above, then click **Run Pipeline**."
        )
        empty_state = {"rag_store": None, "kpis": empty_kpis}
        return (
            _render_kpi_cards(empty_kpis, {"reg_mae_hrs": 0.0, "clf_roc_auc": 0.5}, "No workbook attached"),
            _empty_figure("Generation Forecast"),
            _empty_figure("Breakdown Pareto"),
            empty_actions,
            notice,
            empty_sheets,
            gr.update(choices=["ALL"], value="ALL"),
            empty_state,
        )

    sheets = load_workbook_sheets(resolved_path)
    df, _, bd_raw = build_master_turbine_dataset(sheets)

    all_turbines = ["ALL"] + sorted(df["Loc. No."].unique().tolist())
    active_filter = turbine_filter if turbine_filter in all_turbines else "ALL"

    filtered_df = df if active_filter == "ALL" else df[df["Loc. No."] == active_filter].copy()
    filtered_bd = bd_raw if (active_filter == "ALL" or bd_raw.empty) else bd_raw[bd_raw["Loc. No."] == active_filter].copy()

    kpis = compute_descriptive_kpis(filtered_df, filtered_bd)
    forecast_df, forecast_mae = forecast_fleet_generation(filtered_df, horizon_days=int(horizon_days))
    latest_risk, risk_metrics = train_downtime_risk_models(df)
    latest_risk_view = latest_risk if active_filter == "ALL" else latest_risk[latest_risk["Loc. No."] == active_filter].copy()

    actions_df = generate_prescriptive_actions(
        latest_risk_view,
        filtered_bd,
        tariff_per_kwh=float(tariff_usd if tariff_usd is not None else DEFAULT_TARIFF),
        intervention_cost_usd=float(intervention_cost if intervention_cost is not None else DEFAULT_COST),
    )

    rag_store = TurbineRAGStore()
    rag_store.build_index(sheets=sheets, df=filtered_df, bd_raw=filtered_bd, actions_df=actions_df, kpis=kpis)

    orchestrator = TurbineAgentOrchestrator()
    agent_report = orchestrator.run_executive_brief(
        kpis=kpis,
        df=filtered_df,
        bd_raw=filtered_bd,
        forecast_df=forecast_df,
        forecast_mae=forecast_mae,
        risk_metrics=risk_metrics,
        actions_df=actions_df,
        user_query=agent_query or "Summarize fleet health, forecast risks, and top actions.",
        rag_store=rag_store,
        override_key=api_key_input,
        override_model=model_input,
    )

    sheet_overview = pd.DataFrame(
        [{"Sheet Name": name, "Rows": len(s_df), "Columns": len(s_df.columns)} for name, s_df in sheets.items()]
    )

    session_state: Dict[str, Any] = {"rag_store": rag_store, "kpis": kpis}

    return (
        _render_kpi_cards(kpis, risk_metrics, f"{resolved_path.name} • {active_filter}"),
        _build_forecast_chart(forecast_df),
        _build_pareto_chart(filtered_bd),
        actions_df,
        agent_report,
        sheet_overview,
        gr.update(choices=all_turbines, value=active_filter),
        session_state,
    )


def handle_chat_turn(
    user_message: str,
    chat_history: List[Dict[str, str]],
    session_state: Dict[str, Any],
    api_key_input: str,
    model_input: str,
):
    msg = (user_message or "").strip()
    if not msg:
        return chat_history or [], "", "Enter a question about turbine failures, forecasts, or prescriptive actions."

    history = list(chat_history or [])
    rag_store: Optional[TurbineRAGStore] = (session_state or {}).get("rag_store")
    kpis: Dict[str, Any] = (session_state or {}).get("kpis", {})

    if rag_store is None:
        reply = "Please run the **Intelligence Pipeline** first so the RAG index is built from your workbook."
        sources_md = "*RAG index not initialized yet.*"
    else:
        orchestrator = TurbineAgentOrchestrator()
        reply, sources_md = orchestrator.answer_rag_chatbot(
            message=msg,
            history=history,
            rag_store=rag_store,
            kpis=kpis,
            override_key=api_key_input,
            override_model=model_input,
        )

    history.append({"role": "user", "content": msg})
    history.append({"role": "assistant", "content": reply})
    return history, "", sources_md


CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, .gradio-container, .app, .main {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 !important;
    padding-left: 16px !important;
    padding-right: 16px !important;
    box-sizing: border-box !important;
}

.hero-shell {
    background: linear-gradient(120deg, #090D16 0%, #0F2942 55%, #075985 100%);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 14px;
    padding: 18px 24px;
    margin-bottom: 14px;
}

.hero-badge {
    display: inline-block;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #38BDF8;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.3);
    padding: 3px 10px;
    border-radius: 999px;
    margin-bottom: 6px;
}

.hero-title {
    font-size: 24px;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0 0 4px 0;
}

.hero-sub {
    font-size: 13px;
    color: #CBD5E1;
    margin: 0;
}

.control-bar {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    padding: 12px 14px;
    margin-bottom: 12px;
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 12px;
    margin: 10px 0 14px 0;
}

@media (max-width: 1100px) {
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

.kpi-card {
    background: rgba(15, 23, 42, 0.82);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-top: 3px solid #38BDF8;
    border-radius: 12px;
    padding: 14px 16px;
    min-width: 0;
}

.kpi-label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94A3B8;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.kpi-value {
    font-size: 22px;
    font-weight: 700;
    color: #F8FAFC;
    margin: 4px 0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.kpi-sub {
    font-size: 12px;
    color: #94A3B8;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.panel-card {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    padding: 16px;
}

#run-pipeline-btn {
    background: linear-gradient(135deg, #0284C7 0%, #0EA5E9 100%) !important;
    border: none !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
    min-height: 44px !important;
}
"""

with gr.Blocks(title="AeroPulse AI — Wind Turbine Intelligence") as demo:
    session_state = gr.State({"rag_store": None, "kpis": {}})

    gr.HTML(
        """
        <div class="hero-shell">
            <div class="hero-badge">Tier-1 Wind Reliability &amp; Energy Command • Groq RAG &amp; Agentic AI</div>
            <h1 class="hero-title">Turbine Failure, Forecasting &amp; Prescriptive Intelligence</h1>
            <p class="hero-sub">Full-width telemetry diagnostics, multi-day generation &amp; 7-day failure risk ML, cost-aware prescriptive actions, RAG chatbot, and multi-agent copilot.</p>
        </div>
        """
    )

    with gr.Row(elem_classes=["control-bar"], equal_height=True):
        file_input = gr.File(label="Workbook (.xlsx)", file_types=[".xlsx"], height=64, scale=2)
        turbine_dd = gr.Dropdown(label="Turbine (Loc. No.)", choices=["ALL"], value="ALL", scale=1)
        horizon_sl = gr.Slider(label="Horizon (Days)", minimum=7, maximum=30, step=1, value=DEFAULT_HORIZON, scale=2)
        query_box = gr.Textbox(
            label="Agentic AI Objective",
            lines=1,
            value="Identify highest-risk turbines, key breakdown drivers, and optimal 7-day actions.",
            scale=3,
        )
        run_btn = gr.Button("Run Pipeline", elem_id="run-pipeline-btn", scale=1)

    with gr.Accordion("Groq LLM & Economic Settings (Loaded from .env / os.getenv)", open=False):
        with gr.Row():
            model_input = gr.Textbox(label="Groq Model (GROQ_MODEL)", value=DEFAULT_GROQ_MODEL)
            api_key_input = gr.Textbox(
                label="Groq API Key Override (GROQ_API_KEY)",
                type="password",
                placeholder="Loaded automatically from .env / Render env if blank",
            )
            tariff_num = gr.Number(label="Energy Tariff ($ / kWh)", value=DEFAULT_TARIFF)
            cost_num = gr.Number(label="Action Cost ($)", value=DEFAULT_COST)

    kpi_bar = gr.HTML(
        _render_kpi_cards(
            {"turbines": 0, "date_range": "—", "total_gen_mwh": 0.0, "est_loss_mwh": 0.0, "avg_plf_pct": 0.0, "avg_avail_pct": 0.0, "total_downtime_hrs": 0.0},
            {"reg_mae_hrs": 0.0, "clf_roc_auc": 0.5},
            "Initializing...",
        )
    )

    with gr.Tabs():
        with gr.Tab("Forecasting & Diagnostics"):
            with gr.Row():
                with gr.Column(scale=6):
                    forecast_plot = gr.Plot()
                with gr.Column(scale=6):
                    pareto_plot = gr.Plot()

        with gr.Tab("Prescriptive Action Queue"):
            actions_table = gr.Dataframe(interactive=False, wrap=True)

        with gr.Tab("RAG Chatbot & Copilot"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=8, elem_classes=["panel-card"]):
                    chatbot_ui = gr.Chatbot(
                        label="Turbine RAG Assistant (Grounded in Workbook & Analytics)",
                        type="messages",
                        height=400,
                    )
                    with gr.Row():
                        chat_input = gr.Textbox(
                            label="Ask about faults, turbines, forecasts, or maintenance priority",
                            placeholder="e.g., Which turbine has the highest 7-day risk and what fault code drives it?",
                            scale=5,
                        )
                        chat_send_btn = gr.Button("Send", variant="primary", scale=1)
                    gr.Examples(
                        examples=[
                            "Which turbine has the highest 7-day breakdown risk and recommended action?",
                            "Summarize the top breakdown remarks and their downtime hours.",
                            "How is generation loss and 7-day downtime modeled in this dataset?",
                        ],
                        inputs=chat_input,
                    )
                with gr.Column(scale=4, elem_classes=["panel-card"]):
                    gr.Markdown("### Retrieved RAG Sources")
                    rag_sources_md = gr.Markdown("*Ask a question to inspect retrieved context chunks.*")

        with gr.Tab("GenAI & Multi-Agent Brief"):
            with gr.Column(elem_classes=["panel-card"]):
                agent_md = gr.Markdown("Run pipeline to generate multi-agent operational briefing.")

        with gr.Tab("Workbook Sheet Audit"):
            sheets_table = gr.Dataframe(interactive=False)

    pipeline_inputs = [
        file_input,
        turbine_dd,
        horizon_sl,
        tariff_num,
        cost_num,
        query_box,
        api_key_input,
        model_input,
    ]
    pipeline_outputs = [
        kpi_bar,
        forecast_plot,
        pareto_plot,
        actions_table,
        agent_md,
        sheets_table,
        turbine_dd,
        session_state,
    ]

    run_btn.click(fn=run_full_pipeline, inputs=pipeline_inputs, outputs=pipeline_outputs)
    demo.load(fn=run_full_pipeline, inputs=pipeline_inputs, outputs=pipeline_outputs)

    chat_send_btn.click(
        fn=handle_chat_turn,
        inputs=[chat_input, chatbot_ui, session_state, api_key_input, model_input],
        outputs=[chatbot_ui, chat_input, rag_sources_md],
    )
    chat_input.submit(
        fn=handle_chat_turn,
        inputs=[chat_input, chatbot_ui, session_state, api_key_input, model_input],
        outputs=[chatbot_ui, chat_input, rag_sources_md],
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        theme=gr.themes.Soft(primary_hue="sky", secondary_hue="slate", neutral_hue="slate"),
        css=CUSTOM_CSS,
    )