"""
src/leakage_test.py
LEAKAGE DIAGNOSTIC (Un-Gated Retrieval Ablation) for GreenBook-FinRAG.

TA Rule 3: Explicitly labels the no-time-gating condition as a "Leakage Diagnostic".
Removes public_release_date and outcome_end_date filters to quantify look-ahead contamination.
"""

import pandas as pd
from tabulate import tabulate
from src.rag_pipeline import TimeGatedGreenBookRAG
from src.data_ingestion import OUTPUT_CSV_PATH, run_ingestion


def retrieve_context_ungated_leakage_diagnostic(
    rag_engine: TimeGatedGreenBookRAG, query_date: str, query_text: str, k: int = 3
) -> pd.DataFrame:
    """
    LEAKAGE DIAGNOSTIC ONLY — DO NOT USE FOR CORE TIME-GATED EXPERIMENT.
    Searches the entire FAISS master_index WITHOUT filtering by public_release_date or outcome_end_date.
    Flags exact look-ahead violations relative to query_date.
    """
    q_dt = pd.to_datetime(query_date)
    query_vec = rag_engine._encode_texts([query_text])
    top_k = min(k, len(rag_engine.gb_df))
    distances, indices = rag_engine.master_index.search(query_vec, top_k)

    results = rag_engine.gb_df.iloc[indices[0]].copy().reset_index(drop=True)
    results["l2_distance"] = distances[0].tolist()

    # Flag whether each retrieved document violates release gating or outcome gating
    results["leaks_release_date"] = results["public_release_date_dt"] >= q_dt
    results["leaks_outcome_window"] = results["outcome_end_date_dt"] >= q_dt
    results["is_leaked"] = results["leaks_release_date"] | results["leaks_outcome_window"]
    return results


def run_leakage_diagnostic(dataset_path: str = OUTPUT_CSV_PATH, k: int = 3) -> None:
    """
    Compares Time-Gated Retrieval against the Leakage Diagnostic across all Beige Book queries.
    """
    try:
        df = pd.read_csv(dataset_path)
    except FileNotFoundError:
        df = run_ingestion(try_live_scrape=False)

    rag_engine = TimeGatedGreenBookRAG(df)
    beige_books = df[df["source"] == "BeigeBook"].copy().reset_index(drop=True)

    print("=" * 88)
    print("LEAKAGE DIAGNOSTIC REPORT (UN-GATED RETRIEVAL ABLATION vs. TIME-GATED RAG)")
    print("=" * 88)

    summary_rows = []
    total_retrieved = 0
    total_leaked = 0

    for _, bb in beige_books.iterrows():
        q_date = bb["public_release_date"]
        q_text = bb["text"]

        gated_res = rag_engine.retrieve_context(query_date=q_date, query_text=q_text, k=k)
        ungated_res = retrieve_context_ungated_leakage_diagnostic(
            rag_engine=rag_engine, query_date=q_date, query_text=q_text, k=k
        )

        leaked_count = int(ungated_res["is_leaked"].sum())
        total_retrieved += len(ungated_res)
        total_leaked += leaked_count

        leaked_ids = ungated_res.loc[ungated_res["is_leaked"], "doc_id"].tolist()
        gated_ids = gated_res["doc_id"].tolist()
        ungated_ids = ungated_res["doc_id"].tolist()

        summary_rows.append(
            {
                "Beige Book ID": bb["doc_id"],
                "Query Date": q_date,
                "Time-Gated Top-k": ", ".join(gated_ids),
                "Leakage Diagnostic Top-k": ", ".join(ungated_ids),
                "Leaked Docs Count": f"{leaked_count}/{len(ungated_res)}",
                "Leaked Doc IDs": ", ".join(leaked_ids) if leaked_ids else "None",
            }
        )

    print(tabulate(summary_rows, headers="keys", tablefmt="github"))
    leak_rate = (total_leaked / total_retrieved * 100.0) if total_retrieved else 0.0
    print("-" * 88)
    print(
        f"[DIAGNOSTIC SUMMARY] Un-gated retrieval leaked future information in "
        f"{total_leaked}/{total_retrieved} retrieved slots ({leak_rate:.1f}% contamination rate)."
    )
    print("=" * 88)


if __name__ == "__main__":
    run_leakage_diagnostic()
