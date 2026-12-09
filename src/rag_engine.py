from __future__ import annotations

from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TurbineRAGStore:
    """
    Lightweight, fast in-memory Retrieval-Augmented Generation (RAG) index
    over workbook schemas, business use cases, turbine telemetry/risk profiles,
    prescriptive actions, and historical breakdown logs.
    """

    def __init__(self) -> None:
        self.chunks: List[Dict[str, str]] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None

    def build_index(
        self,
        sheets: Dict[str, pd.DataFrame],
        df: pd.DataFrame,
        bd_raw: pd.DataFrame,
        actions_df: pd.DataFrame,
        kpis: Dict[str, Any],
    ) -> None:
        docs: List[Dict[str, str]] = []

        # 1. Fleet summary chunk
        docs.append(
            {
                "source": "Fleet KPI Summary",
                "text": (
                    f"Fleet covers {kpis.get('turbines', 0)} turbines across {kpis.get('date_range', 'N/A')}. "
                    f"Total generated energy: {kpis.get('total_gen_mwh', 0)} MWh. "
                    f"Estimated energy gap/loss: {kpis.get('est_loss_mwh', 0)} MWh. "
                    f"Average PLF: {kpis.get('avg_plf_pct', 0)}%. Average Machine Availability: {kpis.get('avg_avail_pct', 0)}%. "
                    f"Total downtime: {kpis.get('total_downtime_hrs', 0)} hours. Top breakdown remark: {kpis.get('top_fault_remark', 'N/A')}."
                ),
            }
        )

        # 2. Data dictionary & workbook metadata chunks
        for sheet_name in ["dataset_dictionary", "Use Cases", "Description"]:
            sdf = sheets.get(sheet_name, pd.DataFrame())
            if not sdf.empty:
                for idx, row in sdf.head(40).iterrows():
                    row_str = " | ".join(f"{col}: {val}" for col, val in row.items() if pd.notna(val))
                    if row_str.strip():
                        docs.append({"source": f"Sheet:{sheet_name}#{idx + 1}", "text": row_str})

        # 3. Per-turbine operational & risk summary chunks
        if not df.empty and "Loc. No." in df.columns:
            turb_summary = (
                df.groupby("Loc. No.", as_index=False)
                .agg(
                    mw=("MW", "median"),
                    gen_mwh=("Gen. (kwh) DAY", lambda s: s.sum() / 1000.0),
                    loss_mwh=("estimated_loss_kwh", lambda s: s.sum() / 1000.0),
                    dt_hrs=("total_downtime_hrs", "sum"),
                    avg_plf=(" %PLF DAY" if " %PLF DAY" in df.columns else "%PLF DAY", "mean")
                    if "%PLF DAY" in df.columns
                    else ("Gen. (kwh) DAY", "count"),
                    last_date=("Gen. Date", "max"),
                )
            )
            for _, r in turb_summary.iterrows():
                loc = str(r["Loc. No."])
                docs.append(
                    {
                        "source": f"Turbine:{loc}",
                        "text": (
                            f"Turbine {loc} ({r['mw']:.2f} MW) through {pd.to_datetime(r['last_date']).strftime('%Y-%m-%d')}: "
                            f"generated {r['gen_mwh']:.1f} MWh, estimated loss {r['loss_mwh']:.1f} MWh, "
                            f"total downtime {r['dt_hrs']:.1f} hours."
                        ),
                    }
                )

        # 4. Prescriptive action chunks
        if actions_df is not None and not actions_df.empty:
            for _, r in actions_df.iterrows():
                loc = str(r.get("Loc. No.", "Unknown"))
                docs.append(
                    {
                        "source": f"Prescriptive:{loc}",
                        "text": (
                            f"Turbine {loc} | Priority: {r.get('Priority', 'N/A')} | "
                            f"7d Risk Prob: {r.get('7d Risk Prob', 'N/A')} | "
                            f"Pred 7d Downtime: {r.get('Pred 7d Downtime (h)', 'N/A')}h | "
                            f"Est 7d Value: ${r.get('Est 7d Value ($)', 0)} | "
                            f"Net Action Value: ${r.get('Net Action Value ($)', 0)} | "
                            f"Primary Fault/Code: {r.get('Primary Fault / Code', 'N/A')} | "
                            f"Recommended Action: {r.get('Prescriptive Action', 'N/A')} | "
                            f"Owner: {r.get('Owner', 'N/A')}."
                        ),
                    }
                )

        # 5. Breakdown remark & formula parameter aggregation chunks
        if bd_raw is not None and not bd_raw.empty and "Breakdown Remark" in bd_raw.columns:
            rem_agg = (
                bd_raw.groupby(["Breakdown Remark", "Formula Parameter"], as_index=False)
                .agg(
                    events=("Breakdown Hrs.", "count"),
                    total_hrs=("Breakdown Hrs.", "sum"),
                    turbines=("Loc. No.", lambda s: ", ".join(sorted(s.astype(str).unique()))),
                )
                .sort_values("total_hrs", ascending=False)
                .head(35)
            )
            for _, r in rem_agg.iterrows():
                docs.append(
                    {
                        "source": f"FaultLog:{r['Breakdown Remark']}",
                        "text": (
                            f"Breakdown Remark '{r['Breakdown Remark']}' (Formula Parameter: {r['Formula Parameter']}): "
                            f"{int(r['events'])} events, {r['total_hrs']:.1f} total downtime hours across turbines [{r['turbines']}]."
                        ),
                    }
                )

        self.chunks = docs
        if not self.chunks:
            self.vectorizer = None
            self.matrix = None
            return

        corpus = [c["text"] for c in self.chunks]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(self, query: str, top_k: int = 6) -> List[Dict[str, str]]:
        if not self.chunks or self.vectorizer is None or self.matrix is None or not query.strip():
            return []

        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]

        results: List[Dict[str, str]] = []
        for idx in top_indices:
            score = float(scores[idx])
            if score > 0.0:
                item = dict(self.chunks[int(idx)])
                item["score"] = f"{score:.3f}"
                results.append(item)
        return results[:top_k]