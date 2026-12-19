"""
src/runtime.py
Unified Compute Environment & Device Resolver for GreenBook-FinRAG.

Supports two explicit execution modes controlled via the `RUN_ENV` environment variable:
  - RUN_ENV=cloud (default on Linux/container/GCP):
      * PyTorch device: `cuda` if NVIDIA CUDA GPU is available, else `cpu` (never uses MPS).
      * LLM backend: OpenAI-compatible Vertex AI / vLLM inference endpoint configured via
        `LLM_API_BASE` and Secret Manager / `LLM_API_KEY` (no local Ollama).
      * Storage: Deterministic GCS URIs defined in `cloud/gcs_paths.yaml`.
  - RUN_ENV=local (local workstation / developer verification only):
      * PyTorch device: `cuda` -> `mps` (if available) -> `cpu`.
      * LLM backend: local Ollama (`OLLAMA_HOST`, strictly local-only development mode).
"""

import os
import platform
from typing import Any, Dict, Optional

import torch


def get_run_env(explicit: Optional[str] = None) -> str:
    """Resolve execution mode ('cloud' or 'local'). Defaults to 'cloud' unless RUN_ENV=local."""
    raw = (explicit or os.getenv("RUN_ENV", "cloud")).strip().lower()
    if raw not in ("cloud", "local"):
        raise ValueError(f"Unsupported RUN_ENV={raw!r}; expected 'cloud' or 'local'.")
    return raw


def resolve_device(run_env: Optional[str] = None, force_device: Optional[str] = None) -> str:
    """
    Cloud-safe PyTorch device resolver:
      - Cloud mode (`RUN_ENV=cloud`): strictly `cuda` if available else `cpu`.
      - Local mode (`RUN_ENV=local`): `cuda` -> `mps` -> `cpu`.
    """
    if force_device:
        return force_device
    env = get_run_env(run_env)
    if torch.cuda.is_available():
        return "cuda"
    if env == "local" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_llm_backend(run_env: Optional[str] = None) -> Dict[str, Any]:
    """Return structured LLM backend settings without reading or logging secret values."""
    env = get_run_env(run_env)
    if env == "cloud":
        return {
            "run_env": "cloud",
            "provider": os.getenv("LLM_PROVIDER", "vllm_openai_compatible"),
            "api_base": os.getenv("LLM_API_BASE", "http://127.0.0.1:8000/v1"),
            "model": os.getenv("CLOUD_LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
            "api_key_present": bool(os.getenv("LLM_API_KEY")),
            "local_only": False,
        }
    return {
        "run_env": "local",
        "provider": "ollama_local_only",
        "ollama_host": os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434"),
        "model": os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
        "local_only": True,
    }


def runtime_metadata(run_env: Optional[str] = None) -> Dict[str, Any]:
    """Collect non-secret hardware & PyTorch runtime telemetry for reproducibility manifests."""
    env = get_run_env(run_env)
    device = resolve_device(env)
    gpu_name = None
    cuda_version = None
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        cuda_version = torch.version.cuda
    elif device == "mps":
        gpu_name = "local_workstation_accelerator (RUN_ENV=local)"
    return {
        "run_env": env,
        "resolved_device": device,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": cuda_version,
        "gpu_name": gpu_name,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "pytorch_version": torch.__version__,
        "llm_backend": resolve_llm_backend(env),
    }
