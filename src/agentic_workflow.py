from __future__ import annotations

import json
import os
from typing import Dict, Any, List, Optional
import requests
import pandas as pd

from src.rag_engine import TurbineRAGStore


class TurbineAgentOrchestrator:
    """
    Enterprise LLM & Multi-Agent Orchestrator backed by Groq (OpenAI-compatible API)
    using environment variables via os.getenv(), with RAG context retrieval and
    deterministic fallback so demos and production runs never fail.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.getenv("GROQ_API_KEY", "")).strip()
        self.base_url = (
            base_url if base_url is not None else os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        ).rstrip("/")
        self.model = (
            model if model is not None else os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        ).strip()
        self.temperature = float(
            temperature if temperature is not None else os.getenv("GROQ_TEMPERATURE", "0.2")
        )
        self.max_tokens = int(
            max_tokens if max_tokens is not None else os.getenv("GROQ_MAX_TOKENS", "1500")
        )

    def is_llm_configured(self) -> bool:
        return bool(self.api_key)

    def call_groq_chat(
        self,
        messages: List[Dict[str, str]],
        override_key: Optional[str] = None,
        override_model: Optional[str] = None,
    ) -> tuple[Optional[str], Optional[str]]:
        key = (override_key or "").strip() or self.api_key
        mdl = (override_model or "").strip() or self.model
        if not key:
            return None, "GROQ_API_KEY not set; using deterministic analytical engine."

        endpoint = f"{self.base_url}/chat/completions"
        payload = {
            "model": mdl,
            "messages": messages,
            "temperature": self.temperature,
            "max_completion_tokens": self.max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        try:
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"].strip()
            return content, None
        except Exception as exc:
            return None, f"Groq API call fallback ({exc}); deterministic response provided."

    def _telemetry_agent(self, kpis: Dict[str, Any], df: pd.DataFrame) -> str:
        by_loc = (
            df.groupby("Loc. No.", as_index=False)
            .agg(
                gen_mwh=("Gen. (kwh) DAY", lambda s: s.sum() / 1000.0),
                loss_mwh=("estimated_loss_kwh", lambda s: s.sum() / 1000.0),
                dt_hrs=("total_downtime_hrs", "sum"),
            )
            .sort_values("loss_mwh", ascending=False)
            .head(5)
        )
        top_lines = [
            f"- **{r['Loc. No.']}**: {r['gen_mwh']:.1f} MWh generated | {r['loss_mwh']:.1f} MWh est. gap | {r['dt_hrs']:.1f}h downtime"
            for _, r in by_loc.iterrows()
        ]
        return (
            f"**[Telemetry Agent]** {kpis['turbines']} turbines ({kpis['date_range']}) | "
            f"Generated: `{kpis['total_gen_mwh']:,} MWh` | Est. Gap: `{kpis['est_loss_mwh']:,} MWh` | "
            f"PLF: `{kpis['avg_plf_pct']}%` | Avail: `{kpis['avg_avail_pct']}%`.\n"
            + "\n".join(top_lines)
        )

    def _forecast_risk_agent(self, forecast_df: pd.DataFrame, forecast_mae: float, risk_metrics: Dict[str, float]) -> str:
        fut = forecast_df.dropna(subset=["forecast_gen_kwh"])
        avg_fut_mwh = float(fut["forecast_gen_kwh"].mean() / 1000.0) if not fut.empty else 0.0
        return (
            f"**[Forecast & Risk Agent]** Projected daily generation averages `{avg_fut_mwh:.2f} MWh/day` "
            f"(backtest MAE: `{forecast_mae:.0f} kWh/day`). 7-day risk model: `ROC-AUC {risk_metrics.get('clf_roc_auc', 0.5)}`, "
            f"`MAE {risk_metrics.get('reg_mae_hrs', 0.0)}h`."
        )

    def _prescriptive_agent(self, actions_df: pd.DataFrame, bd_raw: pd.DataFrame) -> str:
        top_remarks = []
        if not bd_raw.empty and "Breakdown Remark" in bd_raw.columns:
            top_remarks = [f"{k} ({v})" for k, v in bd_raw["Breakdown Remark"].value_counts().head(4).items()]

        p1 = actions_df[actions_df["Priority"].str.startswith("P1")] if not actions_df.empty else pd.DataFrame()
        p1_summary = (
            ", ".join(f"{r['Loc. No.']} [{r['Prescriptive Action']}]" for _, r in p1.head(3).iterrows())
            if not p1.empty
            else "No immediate P1 breaches; execute P2/P3 reliability checks."
        )
        return (
            f"**[Prescriptive & RCA Agent]** Top fault remarks: {', '.join(top_remarks) if top_remarks else 'N/A'}.\n"
            f"Priority Queue: {p1_summary}"
        )

    def run_executive_brief(
        self,
        kpis: Dict[str, Any],
        df: pd.DataFrame,
        bd_raw: pd.DataFrame,
        forecast_df: pd.DataFrame,
        forecast_mae: float,
        risk_metrics: Dict[str, float],
        actions_df: pd.DataFrame,
        user_query: str,
        rag_store: Optional[TurbineRAGStore] = None,
        override_key: Optional[str] = None,
        override_model: Optional[str] = None,
    ) -> str:
        t_out = self._telemetry_agent(kpis, df)
        f_out = self._forecast_risk_agent(forecast_df, forecast_mae, risk_metrics)
        p_out = self._prescriptive_agent(actions_df, bd_raw)
        trace = f"{t_out}\n\n{f_out}\n\n{p_out}"

        rag_context = ""
        if rag_store is not None:
            retrieved = rag_store.retrieve(user_query, top_k=5)
            if retrieved:
                rag_context = "\n".join(f"[{r['source']}] {r['text']}" for r in retrieved)

        llm_reply, err = self.call_groq_chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a Principal Wind Energy Reliability & Prescriptive AI Copilot for Tier-1 utility executives. "
                        "Ground your answer strictly in the provided telemetry, forecast, prescriptive table, and RAG context. "
                        "Be concise, structured, and action-oriented."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Objective: {user_query}\n\n"
                        f"Multi-Agent Findings:\n{trace}\n\n"
                        f"Top Prescriptive Rows:\n{json.dumps(actions_df.head(6).to_dict(orient='records'), default=str)}\n\n"
                        f"Retrieved RAG Context:\n{rag_context}"
                    ),
                },
            ],
            override_key=override_key,
            override_model=override_model,
        )

        active_model = (override_model or "").strip() or self.model
        if llm_reply:
            return (
                f"### Groq Executive Synthesis (`{active_model}`)\n{llm_reply}\n\n"
                f"---\n### Multi-Agent Execution Trace\n{trace}"
            )

        status_note = f" *({err})*" if err else ""
        return (
            f"### Executive Operational Brief (Deterministic Fallback){status_note}\n"
            f"- **Objective:** {user_query}\n"
            f"- **Action Focus:** Prioritize high-probability 7-day breakdown turbines with positive net action value and separate grid/external (`GF`/`FM`) events from component/control (`U`/pitch/drivetrain) work orders.\n\n"
            f"---\n### Multi-Agent Execution Trace\n{trace}"
        )

    def answer_rag_chatbot(
        self,
        message: str,
        history: List[Dict[str, str]],
        rag_store: TurbineRAGStore,
        kpis: Dict[str, Any],
        override_key: Optional[str] = None,
        override_model: Optional[str] = None,
    ) -> tuple[str, str]:
        """
        Multi-turn RAG chatbot handler. Returns (assistant_response, sources_markdown).
        """
        retrieved = rag_store.retrieve(message, top_k=6)
        sources_md = (
            "\n".join(f"- **`{r['source']}`** *(relevance: {r['score']})* — {r['text']}" for r in retrieved)
            if retrieved
            else "*No matching workbook chunks retrieved; run the pipeline first or broaden your query.*"
        )

        context_block = "\n".join(f"Source [{r['source']}]: {r['text']}" for r in retrieved)
        system_prompt = (
            "You are AeroPulse RAG Assistant, a specialized wind turbine failure & energy analytics assistant. "
            "Answer using the retrieved workbook & analytics context below. Cite source tags like [Turbine:K410] or [FaultLog:...] when referencing facts. "
            "If data is missing from context, state that clearly without fabricating numbers.\n\n"
            f"Fleet Snapshot: {json.dumps(kpis, default=str)}\n\n"
            f"Retrieved Context:\n{context_block}"
        )

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in history[-8:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": message})

        llm_reply, err = self.call_groq_chat(
            messages=messages,
            override_key=override_key,
            override_model=override_model,
        )
        if llm_reply:
            return llm_reply, sources_md

        # Deterministic RAG fallback
        bullets = "\n".join(f"- **[{r['source']}]**: {r['text']}" for r in retrieved[:4])
        fallback = (
            f"Based on the retrieved turbine records for **\"{message}\"**:\n\n"
            f"{bullets if bullets else '- No relevant records found in current dataset.'}\n\n"
            f"*Note: {err or 'Set GROQ_API_KEY in .env or sidebar for full generative synthesis.'}*"
        )
        return fallback, sources_md