"""
src/leakage_test.py
LEAKAGE DIAGNOSTIC (Un-Gated Retrieval Ablation vs. Production Time-Gated RAG).

TA Rule 3 Clarification:
- `TimeGatedGreenBookRAG.retrieve_context()` (our core production pipeline) enforces strict
  temporal gating (`public_release_date < query_date` AND `outcome_end_date < query_date`)
  and therefore achieves **0% look-ahead leakage** across every query.
- `retrieve_context_ungated_leakage_diagnostic()` intentionally removes time-gating as an
  ablation ("Leakage Diagnostic") to prove WHY temporal gating is mandatory when indexing
  Federal Reserve Greenbooks with a 5-year public release lag.
"""

import pandas as pd
from tabulate import tabulate
from src.rag_pipeline import TimeGatedGreenBookRAG
from src.data_ingestion import OUTPUT_CSV_PATH, run_ingestion


def check_leakage_flags(results_df: pd.DataFrame, query_date: str) -> pd.DataFrame:
    """Annotates a retrieved DataFrame with release-date and outcome-window leakage flags."""
    q_dt = pd.to_datetime(query_date)
    annotated = results_df.copy()
    pub_dt = pd.to_datetime(annotated["public_release_date"])
    out_dt = pd.to_datetime(annotated["outcome_end_date"])
    annotated["leaks_release_date"] = pub_dt >= q_dt
    annotated["leaks_outcome_window"] = out_dt >= q_dt
    annotated["is_leaked"] = annotated["leaks_release_date"] | annotated["leaks_outcome_window"]
    return annotated


def retrieve_context_ungated_leakage_diagnostic(
    rag_engine: TimeGatedGreenBookRAG, query_date: str, query_text: str, k: int = 3
) -> pd.DataFrame:
    """
    LEAKAGE DIAGNOSTIC ONLY — DO NOT USE FOR CORE TIME-GATED EXPERIMENT.
    Searches the entire FAISS master_index WITHOUT filtering by public_release_date or outcome_end_date.
    Flags exact look-ahead violations relative to query_date.
    """
    query_vec = rag_engine._encode_texts([query_text])
    top_k = min(k, len(rag_engine.gb_df))
    distances, indices = rag_engine.master_index.search(query_vec, top_k)

    results = rag_engine.gb_df.iloc[indices[0]].copy().reset_index(drop=True)
    results["l2_distance"] = distances[0].tolist()
    return check_leakage_flags(results, query_date=query_date)


def run_leakage_diagnostic(dataset_path: str = OUTPUT_CSV_PATH, k: int = 3) -> None:
    """
    Compares Production Time-Gated Retrieval (0% leakage verified) against the
    Un-Gated Leakage Diagnostic Ablation across all Beige Book queries.
    """
    try:
        df = pd.read_csv(dataset_path)
    except FileNotFoundError:
        df = run_ingestion(try_live_scrape=True)

    rag_engine = TimeGatedGreenBookRAG(df)
    beige_books = df[df["source"] == "BeigeBook"].copy().reset_index(drop=True)

    print("=" * 108)
    print("LEAKAGE DIAGNOSTIC REPORT: PRODUCTION TIME-GATED RAG (0% LEAKAGE) vs. UN-GATED ABLATION (TA RULE 3)")
    print("=" * 108)

    summary_rows = []
    total_gated_slots = 0
    total_gated_leaked = 0
    total_ungated_slots = 0
    total_ungated_leaked = 0

    for _, bb in beige_books.iterrows():
        q_date = str(bb["public_release_date"])
        q_text = str(bb["text"])

        gated_res = check_leakage_flags(
            rag_engine.retrieve_context(query_date=q_date, query_text=q_text, k=k),
            query_date=q_date,
        )
        ungated_res = retrieve_context_ungated_leakage_diagnostic(
            rag_engine=rag_engine, query_date=q_date, query_text=q_text, k=k
        )

        gated_leaked_count = int(gated_res["is_leaked"].sum())
        ungated_leaked_count = int(ungated_res["is_leaked"].sum())

        total_gated_slots += len(gated_res)
        total_gated_leaked += gated_leaked_count
        total_ungated_slots += len(ungated_res)
        total_ungated_leaked += ungated_leaked_count

        leaked_ids = ungated_res.loc[ungated_res["is_leaked"], "doc_id"].tolist()
        gated_ids = gated_res["doc_id"].tolist()

        summary_rows.append(
            {
                "Beige Book ID": bb["doc_id"],
                "Query Date": q_date,
                "Time-Gated Top-k": ", ".join(gated_ids),
                "Time-Gated Leaks": f"{gated_leaked_count}/{len(gated_res)}",
                "Un-Gated Ablation Leaks": f"{ungated_leaked_count}/{len(ungated_res)}",
                "Blocked Future Docs (Ablation)": ", ".join(leaked_ids) if leaked_ids else "None",
            }
        )

    assert total_gated_leaked == 0, "FATAL: Production Time-Gated RAG leaked future information!"

    print(tabulate(summary_rows, headers="keys", tablefmt="github"))
    ungated_rate = (total_ungated_leaked / total_ungated_slots * 100.0) if total_ungated_slots else 0.0
    gated_rate = (total_gated_leaked / total_gated_slots * 100.0) if total_gated_slots else 0.0
    print("-" * 108)
    print(
        f"[ABLATION FINDING] Un-gated vector search would have leaked future Greenbooks/outcomes in "
        f"{total_ungated_leaked}/{total_ungated_slots} retrieved slots ({ungated_rate:.1f}% contamination rate)."
    )
    print(
        f"[PRODUCTION VERIFIED] TimeGatedGreenBookRAG blocked 100% of future leaks -> "
        f"{total_gated_leaked}/{total_gated_slots} leaked slots ({gated_rate:.1f}% leakage — ZERO LOOK-AHEAD BIAS)."
    )
    print("=" * 108)


if __name__ == "__main__":
    run_leakage_diagnostic()
