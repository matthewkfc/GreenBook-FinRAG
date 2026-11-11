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


def generate_prediction(beige_book_text: str, retrieved_docs: pd.DataFrame) -> Dict[str, str]:
    """
    Cyril: Implement Ollama / Llama 3 call using PROMPT_TEMPLATE from src.rag_pipeline
    and return parsed JSON dict with keys 'prediction' and 'rationale'.
    """
    raise NotImplementedError("Cyril: implement Ollama/Llama3 call")
