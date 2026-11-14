"""
src/llm_prompting.py
Ollama / Llama 3 Inference Stub for Cyril.

Expected Contract:
- Format prompt via `format_prompt_for_llm(query_date, beige_book_text, retrieved_docs)` from `src/rag_pipeline.py`.
- Call local Ollama (`llama3`) and parse strict JSON response:
  {"prediction": "Up" | "Down" | "Flat", "rationale": "..."}
"""

from typing import Dict
import pandas as pd


def generate_prediction(
    beige_book_text: str,
    retrieved_docs: pd.DataFrame,
    query_date: str = "",
) -> Dict[str, str]:
    """
    Cyril: Implement the Ollama / Llama 3 call.

    `query_date` is the Beige Book public_release_date. format_prompt_for_llm() in
    src.rag_pipeline requires it. Pass retrieved_docs through as given: the No-RAG
    baseline calls this with an empty frame. Return {"prediction": "Up"|"Down"|"Flat",
    "rationale": "..."}.
    """
    raise NotImplementedError("Cyril: implement Ollama/Llama3 call")
