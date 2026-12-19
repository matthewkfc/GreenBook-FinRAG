"""Prompt construction and local Ollama inference for GreenBook-FinRAG (Cyril Cheng).

Reproducibility note: the saved 64-call run in results/llm_predictions.csv was generated
with Ollama model tag ``llama3:latest`` (``temperature=0``, ``seed=42``, ``num_ctx=8192``)
on a local CPU. Future runs can pin an explicit tag or digest via the ``OLLAMA_MODEL``
environment variable (e.g., ``llama3:8b-instruct-q4_0`` or ``llama3@sha256:...``) and
inspect ``get_ollama_model_info()`` to record the exact local model digest.
"""

import json
import logging
import os
from datetime import date
from typing import Any, Dict, Optional

import pandas as pd

from src.runtime import get_run_env, resolve_llm_backend

PREDICTIONS = {"Up", "Down", "Flat"}
DEFAULT_OLLAMA_MODEL = "llama3:latest"
OLLAMA_OPTIONS: Dict[str, Any] = {"temperature": 0, "seed": 42, "num_ctx": 8192}
LOGGER = logging.getLogger(__name__)


def get_ollama_model_info(model: Optional[str] = None) -> Dict[str, Any]:
    """Query local Ollama (RUN_ENV=local only) for the exact model digest and metadata."""
    env = get_run_env()
    target = model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    info: Dict[str, Any] = {
        "run_env": env,
        "requested_model": target,
        "options": dict(OLLAMA_OPTIONS),
        "digest": None,
        "status": "local_only_disabled_in_cloud" if env == "cloud" else "unavailable",
    }
    if env == "cloud":
        return info
    try:
        import ollama  # local-only runtime

        listed = ollama.list()
        models = listed.get("models", []) if isinstance(listed, dict) else getattr(listed, "models", [])
        for entry in models:
            name = entry.get("model") if isinstance(entry, dict) else getattr(entry, "model", None)
            if name == target:
                digest = entry.get("digest") if isinstance(entry, dict) else getattr(entry, "digest", None)
                info["digest"] = digest
                info["status"] = "resolved"
                break
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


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

    env = get_run_env()
    if env == "cloud":
        import requests

        backend = resolve_llm_backend("cloud")
        api_base = backend["api_base"].rstrip("/")
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv("LLM_API_KEY", "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        resp = requests.post(
            f"{api_base}/chat/completions",
            headers=headers,
            json={
                "model": model or backend["model"],
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "seed": 42,
                "response_format": {"type": "json_object"},
            },
            timeout=180,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
    else:
        import ollama  # local-only runtime

        response = ollama.chat(
            model=model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options=dict(OLLAMA_OPTIONS),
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
