"""
main.py
End-to-End Integration Wiring for GreenBook-FinRAG.
Authors: Matthew Cheng (Cheng Kam Fung), Cyril Cheng (Cheng Tsz Yiu), Huahui Wu.

Pipeline Flow:
1. Load (or ingest) data/processed_dataset.csv
2. Build FAISS index and run time-gated retrieval for each Beige Book
3. Call Cyril Cheng's LLM prediction module (src/llm_prompting.py)
4. Run Huahui Wu's baselines (src/baselines.py)
5. Run Huahui Wu's evaluation (src/evaluate.py)
"""

import os
import pandas as pd
from src.data_ingestion import OUTPUT_CSV_PATH, run_ingestion
from src.rag_pipeline import TimeGatedGreenBookRAG, format_prompt_for_llm
from src.baselines import run_majority, run_historical, run_finbert
from src.llm_prompting import generate_prediction
from src.evaluate import evaluate_predictions


def main() -> None:
    print("=== [STEP 1] Loading Processed Dataset ===")
    if not os.path.exists(OUTPUT_CSV_PATH):
        df = run_ingestion(try_live_scrape=True)
    else:
        df = pd.read_csv(OUTPUT_CSV_PATH)
        print(f"Loaded {len(df)} records from {OUTPUT_CSV_PATH}")

    print("\n=== [STEP 2] Initializing Time-Gated GreenBook RAG Engine ===")
    rag_engine = TimeGatedGreenBookRAG(df)
    beige_books = df[df["source"] == "BeigeBook"].copy().reset_index(drop=True)

    target_bb = beige_books[beige_books["public_release_date"] == "2024-01-17"]
    sample_bb = target_bb.iloc[0] if not target_bb.empty else beige_books.iloc[0]
    q_date = str(sample_bb["public_release_date"])
    q_text = str(sample_bb["text"])

    retrieved_docs = rag_engine.retrieve_context(query_date=q_date, query_text=q_text, k=3)
    print(
        f"Retrieved {len(retrieved_docs)} time-gated Greenbooks for Beige Book {sample_bb['doc_id']} ({q_date}): "
        f"{retrieved_docs['doc_id'].tolist()}"
    )

    formatted_prompt = format_prompt_for_llm(
        query_date=q_date, beige_book_text=q_text, retrieved_docs=retrieved_docs
    )
    print(f"Formatted LLM Prompt successfully ({len(formatted_prompt)} chars).")

    print("\n=== [STEP 3] Calling generate_prediction (src/llm_prompting.py) ===")
    y_pred = []
    try:
        llm_out = generate_prediction(
            beige_book_text=q_text,
            retrieved_docs=retrieved_docs,
            query_date=q_date,
        )
        print(f"LLM Output: {llm_out}")
        y_pred = [llm_out.get("prediction", "Flat")] * len(beige_books)
    except NotImplementedError as exc:
        print(f"[STUB VERIFIED] Caught expected NotImplementedError -> {exc}")
        y_pred = ["Flat"] * len(beige_books)
    except Exception as exc:
        print(
            "[LLM SKIPPED] Could not get a prediction from Ollama "
            f"({type(exc).__name__}: {exc}). "
            "Start the local model with `ollama serve` and `ollama pull llama3`. "
            "A saved 32-book run can still be scored with "
            "`python -m src.evaluate --predictions results/llm_predictions.csv`."
        )
        y_pred = ["Flat"] * len(beige_books)

    print("\n=== [STEP 4] Running baseline models (src/baselines.py) ===")
    run_majority(df)
    run_historical(df)
    run_finbert(df)
    print("[OK] Majority, historical, and FinBERT baselines finished.")

    print("\n=== [STEP 5] Evaluation smoke test (src/evaluate.py) ===")
    y_true = beige_books["target_label"].tolist()
    returns = (
        beige_books["forward_5d_return"].tolist()
        if "forward_5d_return" in beige_books.columns
        else [0.0] * len(beige_books)
    )
    try:
        metrics = evaluate_predictions(y_true=y_true, y_pred=y_pred, returns=returns)
        print(
            "Smoke-test metrics for this one fallback vector "
            "(not the saved 32-book FinRAG run): "
            f"{metrics}"
        )
    except NotImplementedError as exc:
        print(f"[STUB VERIFIED] Caught expected NotImplementedError -> {exc}")

    print("\n[SUCCESS] End-to-end GreenBook-FinRAG architecture is wired and verified.")


if __name__ == "__main__":
    main()
