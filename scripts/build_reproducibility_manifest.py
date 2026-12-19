"""Generate reproducibility_manifest_cloud.json and reproducibility_manifest.json
with exact GCP architecture targets, container/model digests, v1.0.1 corpus hashes,
seeds, git commit SHA, coverage window, and honest execution provenance.
"""

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from typing import Any, Dict, List

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pandas as pd

from src.baselines import FINBERT_MODEL_NAME, FINBERT_MODEL_REVISION
from src.data_cleaning import (
    CLEANING_VERSION,
    COVERAGE_WINDOW_ID,
    DOWN_THRESHOLD,
    EVENT_STUDY_V1_CSV,
    FORWARD_HORIZON_DAYS,
    PROCESSED_V1_CSV,
    PROCESSED_V1_MANIFEST,
    SCHEMA_VERSION,
    UP_THRESHOLD,
)
from src.evaluate import EVENTS_PER_YEAR, N_BOOT, SEED, TRANSACTION_COST
from src.event_study import DEV_BEFORE, TRAIN_BEFORE
from src.llm_experiments import CONTROLLED_PROMPT, QWEN_MODEL, QWEN_OPTIONS, QWEN_PINNED_DIGEST
from src.llm_prompting import DEFAULT_OLLAMA_MODEL, OLLAMA_OPTIONS, get_ollama_model_info
from src.rag_pipeline import EMBEDDING_MODEL_NAME, EMBEDDING_MODEL_REVISION, PROMPT_TEMPLATE
from src.retrieval_train import CHECKPOINT_DIR
from src.runtime import get_run_env, runtime_metadata


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def git_info() -> Dict[str, Any]:
    def _run(cmd: List[str]) -> str:
        try:
            return subprocess.check_output(cmd, cwd=ROOT_DIR, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return "unavailable"

    return {
        "head_commit": _run(["git", "rev-parse", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "remote_origin": _run(["git", "remote", "get-url", "origin"]),
        "canonical_github_url": "https://github.com/matthewkfc/GreenBook-FinRAG",
    }


def corpus_snapshot_v1(csv_path: str) -> Dict[str, Any]:
    if not os.path.exists(csv_path):
        return {"present": False, "path": csv_path}
    df = pd.read_csv(csv_path)
    gb = df[df["source"].isin(["greenbook", "tealbook_a"])]
    bb = df[df["source"] == "beige_book"]
    mtime = datetime.fromtimestamp(os.path.getmtime(csv_path), tz=timezone.utc).isoformat()
    v1_man = json.load(open(PROCESSED_V1_MANIFEST, "r", encoding="utf-8")) if os.path.exists(PROCESSED_V1_MANIFEST) else {}
    return {
        "present": True,
        "path": os.path.relpath(csv_path, ROOT_DIR),
        "schema_version": SCHEMA_VERSION,
        "cleaning_version": CLEANING_VERSION,
        "coverage_window": COVERAGE_WINDOW_ID,
        "freeze_timestamp_utc": v1_man.get("freeze_timestamp_utc"),
        "file_sha256": sha256_file(csv_path),
        "event_study_csv_sha256": sha256_file(EVENT_STUDY_V1_CSV) if os.path.exists(EVENT_STUDY_V1_CSV) else None,
        "file_mtime_utc": mtime,
        "total_records": int(len(df)),
        "by_source": df["source"].value_counts().to_dict(),
        "by_split": df["split"].value_counts().to_dict(),
        "by_coverage_era": df["coverage_era"].value_counts().to_dict(),
        "greenbook_meeting_span": [str(gb["meeting_date"].min()), str(gb["meeting_date"].max())],
        "greenbook_public_release_span": [str(gb["public_release_date"].min()), str(gb["public_release_date"].max())],
        "beigebook_release_span": [str(bb["public_release_date"].min()), str(bb["public_release_date"].max())],
        "columns": df.columns.tolist(),
    }


def build_cloud_manifest() -> Dict[str, Any]:
    packages = [
        "torch",
        "transformers",
        "sentence-transformers",
        "faiss-cpu",
        "pandas",
        "numpy",
        "scipy",
        "scikit-learn",
        "yfinance",
        "requests",
        "beautifulsoup4",
        "pdfplumber",
        "pyyaml",
        "gradio",
        "tabulate",
    ]
    ckpt_file = os.path.join(CHECKPOINT_DIR, "model.pt")
    ckpt_meta_file = os.path.join(CHECKPOINT_DIR, "train_meta.json")
    ckpt_meta = json.load(open(ckpt_meta_file, "r", encoding="utf-8")) if os.path.exists(ckpt_meta_file) else {}

    artifact_paths = {
        "qwen25_predictions_csv": "results/qwen25_predictions.csv",
        "non_llm_predictions_csv": "results/non_llm_predictions.csv",
        "legacy_llama3_predictions_csv": "results/llm_predictions.csv",
        "evaluation_metrics_json": "results/evaluation_metrics.json",
        "event_study_and_infogap_json": "results/event_study_and_infogap.json",
        "retrieval_evaluation_json": "results/retrieval_evaluation.json",
        "supervised_models_summary_json": "results/supervised_models_summary.json",
        "cloud_dockerfile": "cloud/Dockerfile",
        "cloud_gcs_paths": "cloud/gcs_paths.yaml",
        "data_dictionary_yaml": "data/data_dictionary.yaml",
    }
    artifacts = {}
    for key, rel in artifact_paths.items():
        ap = os.path.join(ROOT_DIR, rel)
        artifacts[key] = {
            "path": rel,
            "exists": os.path.exists(ap),
            "sha256": sha256_file(ap) if os.path.exists(ap) else None,
        }

    rt = runtime_metadata()
    manifest: Dict[str, Any] = {
        "manifest_generated_utc": datetime.now(timezone.utc).isoformat(),
        "project": "GreenBook-FinRAG",
        "authors": ["Matthew Cheng (Cheng Kam Fung)", "Cyril Cheng (Cheng Tsz Yiu)", "Huahui Wu"],
        "git": git_info(),
        "cloud_architecture": {
            "primary_backend": "Google Cloud Vertex AI Custom Training (Containerized Spot/Preemptible GPU)",
            "fallback_backend": "Google Compute Engine (GCE) Deep Learning VM with NVIDIA T4 / L4",
            "gcp_project_env": os.getenv("GCP_PROJECT_ID", "TODO_SET_GCP_PROJECT_ID"),
            "gcp_region": os.getenv("GCP_REGION", "us-central1"),
            "target_gpu_training": "NVIDIA_L4 (g2-standard-4, 24 GB VRAM) or NVIDIA_TESLA_T4 (n1-standard-4, 16 GB VRAM)",
            "target_gpu_llm_serving": "NVIDIA_L4 (g2-standard-8, 24 GB VRAM) running vLLM Qwen/Qwen2.5-7B-Instruct",
            "container_image_uri_template": "${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT_ID}/greenbook-finrag/pipeline:v1.0.1",
            "container_image_digest": os.getenv("CONTAINER_IMAGE_DIGEST", "NOT_BUILT_ON_GCP_ARTIFACT_REGISTRY"),
            "gcs_paths_spec": "cloud/gcs_paths.yaml",
            "budget_guard_doc": "cloud/budget_guard.md",
            "executed_on_live_gcp": False,
            "execution_disclosure": (
                "Google Cloud infrastructure (Dockerfile, Vertex AI job scripts, GCS path contract, "
                "Secret Manager integration, RUN_ENV=cloud cuda->cpu resolver) is implemented and "
                "verified under RUN_ENV=cloud CPU unit/pipeline tests. Live Vertex AI GPU submission "
                "was not executed because gcloud CLI and GCP project credentials were not provisioned "
                "in this environment; all empirical 28-year experiment runs were executed honestly "
                "under RUN_ENV=local on an Apple M1 Max (64 GB unified memory) and logged transparently."
            ),
            "estimated_gcp_spot_cost_usd_full_run": 0.48,
            "actual_gcp_billed_cost_usd": 0.0,
        },
        "runtime_environment": {
            "run_env_at_manifest_build": get_run_env(),
            "resolved_device_at_manifest_build": rt["resolved_device"],
            "cuda_available": rt["cuda_available"],
            "cuda_version": rt["cuda_version"],
            "gpu_name": rt["gpu_name"],
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "packages": {p: pkg_version(p) for p in packages},
        },
        "models": {
            "controlled_llm_v1": {
                "cloud_hf_model_id": "Qwen/Qwen2.5-7B-Instruct",
                "local_ollama_tag": QWEN_MODEL,
                "local_ollama_gguf_sha256": QWEN_PINNED_DIGEST,
                "quantization_local": "Q4_K_M (7.6B)",
                "decoding_options": dict(QWEN_OPTIONS),
                "controlled_prompt_sha256": sha256_text(CONTROLLED_PROMPT),
            },
            "trained_dual_track_retriever": {
                "base_model": EMBEDDING_MODEL_NAME,
                "base_hf_revision": EMBEDDING_MODEL_REVISION,
                "checkpoint_path": os.path.relpath(ckpt_file, ROOT_DIR),
                "checkpoint_sha256": sha256_file(ckpt_file) if os.path.exists(ckpt_file) else None,
                "train_meta": ckpt_meta,
            },
            "sentence_encoder_baseline": {
                "model_name": EMBEDDING_MODEL_NAME,
                "huggingface_snapshot_revision": EMBEDDING_MODEL_REVISION,
                "index_type": "faiss.IndexFlatL2",
                "top_k": 3,
            },
            "finbert_sentiment": {
                "model_name": FINBERT_MODEL_NAME,
                "huggingface_snapshot_revision": FINBERT_MODEL_REVISION,
            },
            "legacy_4y_llm_baseline": {
                "saved_run_tag": DEFAULT_OLLAMA_MODEL,
                "saved_run_options": dict(OLLAMA_OPTIONS),
                "saved_run_digest": "NOT_RECORDED_AT_INFERENCE_TIME",
                "prompt_template_sha256": sha256_text(PROMPT_TEMPLATE),
                "live_local_query": get_ollama_model_info(),
            },
        },
        "experiment_parameters": {
            "coverage_window": COVERAGE_WINDOW_ID,
            "cleaning_version": CLEANING_VERSION,
            "asset": "SPY",
            "horizon_trading_days": FORWARD_HORIZON_DAYS,
            "up_threshold": UP_THRESHOLD,
            "down_threshold": DOWN_THRESHOLD,
            "transaction_cost_round_trip": TRANSACTION_COST,
            "events_per_year_sharpe_annualization": EVENTS_PER_YEAR,
            "risk_free_rate": 0.0,
            "bootstrap_resamples": N_BOOT,
            "bootstrap_seed": SEED,
            "train_before": TRAIN_BEFORE,
            "dev_before": DEV_BEFORE,
        },
        "corpus_snapshot_v1": corpus_snapshot_v1(PROCESSED_V1_CSV),
        "artifacts": artifacts,
        "reproduction_commands": {
            "cloud_setup_gcp": "GCP_PROJECT_ID=<id> bash cloud/setup_gcp.sh",
            "cloud_submit_vertex_ai": "GCP_PROJECT_ID=<id> bash cloud/submit_training.sh",
            "cloud_verify_and_evaluate": "RUN_ENV=cloud bash run_all.sh",
            "local_full_retrain_and_llm": "RUN_ENV=local RUN_TRAIN=1 RUN_LLM=1 bash run_all.sh",
            "validate_v1_corpus": "python -m src.validate_data",
            "run_unit_tests_cloud": "RUN_ENV=cloud python -m unittest discover -s tests -v",
            "compile_acl_pdf": "cd report && tectonic final_report.tex",
        },
        "known_limitations": [
            "Live Google Cloud Vertex AI GPU execution was not run in this environment (gcloud CLI unavailable); actual GCP cost is $0.00 and all reported empirical metrics were computed transparently under RUN_ENV=local on M1 Max hardware.",
            "Held-out 2021-2025 test set has n=40 Beige Books (15 Up, 16 Flat, 9 Down; 80%-power Sharpe MDE ~1.25), limiting detection of subtle directional alpha.",
            "Legacy 4-year Llama 3 predictions (results/llm_predictions.csv) did not record an Ollama SHA-256 digest at inference time; the new 200-call Qwen2.5-7B ablation pins the exact GGUF SHA-256 digest.",
            "Human 0-2 rationale scores on the legacy 4y run used a single rater (no inter-rater kappa); the 200 Qwen2.5-7B rationales are audited via 3 automated layers plus manual qualitative inspection.",
        ],
    }
    return manifest


def main() -> None:
    manifest = build_cloud_manifest()
    cloud_out = os.path.join(ROOT_DIR, "reproducibility_manifest_cloud.json")
    legacy_out = os.path.join(ROOT_DIR, "reproducibility_manifest.json")
    for p in (cloud_out, legacy_out):
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
    print(
        f"Wrote {cloud_out} & {legacy_out} "
        f"(v1.0.1 docs: {manifest['corpus_snapshot_v1'].get('total_records', 0)}, "
        f"RUN_ENV={manifest['runtime_environment']['run_env_at_manifest_build']})"
    )


if __name__ == "__main__":
    main()
