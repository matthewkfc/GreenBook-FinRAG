"""Prompt construction and local Ollama inference for the GreenBook demo."""

import json
import logging
import os
from datetime import date
from typing import Dict, Optional

import pandas as pd

PREDICTIONS = {"Up", "Down", "Flat"}
DEFAULT_OLLAMA_MODEL = "llama3:latest"
LOGGER = logging.getLogger(__name__)


def generate_prediction(
    beige_book_text: str,
    retrieved_docs: pd.DataFrame,
    query_date: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, str]:
    """
    Generate a structured prediction with the locally running Ollama model.

    ``query_date`` is optional for compatibility with the existing integration
    script. The Gradio app supplies the Beige Book release date explicitly.
    """
    if not isinstance(beige_book_text, str) or not beige_book_text.strip():
        raise ValueError("beige_book_text must be a non-empty string.")
    if not isinstance(retrieved_docs, pd.DataFrame):
        raise TypeError("retrieved_docs must be a pandas DataFrame.")

    from src.rag_pipeline import format_prompt_for_llm

    prompt = format_prompt_for_llm(
        query_date=query_date or date.today().isoformat(),
        beige_book_text=beige_book_text.strip(),
        retrieved_docs=retrieved_docs,
    )

    import ollama

    response = ollama.chat(
        model=model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0, "seed": 42, "num_ctx": 8192},
    )
    prompt_eval_count = response.get("prompt_eval_count")
    if prompt_eval_count is None:
        LOGGER.warning("Ollama response did not include prompt_eval_count.")
    elif prompt_eval_count < max(1, len(prompt) // 8):
        LOGGER.warning(
            "Ollama prompt_eval_count=%s is unexpectedly low for a %s-character prompt; "
            "the prompt may have been truncated.",
            prompt_eval_count,
            len(prompt),
        )
    content = response["message"]["content"]
    try:
        result = json.loads(content)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Ollama returned invalid JSON.") from exc

    if not isinstance(result, dict):
        raise ValueError("Ollama response must be a JSON object.")
    prediction = result.get("prediction")
    rationale = result.get("rationale")
    if prediction not in PREDICTIONS:
        raise ValueError("Ollama prediction must be exactly Up, Down, or Flat.")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("Ollama response must include a non-empty rationale.")

    return {"prediction": prediction, "rationale": rationale.strip()}
