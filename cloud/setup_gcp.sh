#!/usr/bin/env bash
set -euo pipefail

# One-time Google Cloud Platform bootstrap for GreenBook-FinRAG.
# Requires authenticated `gcloud` CLI and env vars GCP_PROJECT_ID and GCS_BUCKET.
# Never hardcodes credentials; uses Secret Manager for optional tokens.

: "${GCP_PROJECT_ID:?Set GCP_PROJECT_ID before running setup_gcp.sh}"
: "${GCS_BUCKET:?Set GCS_BUCKET (without gs:// prefix) before running setup_gcp.sh}"
GCP_REGION="${GCP_REGION:-us-central1}"
AR_REPO="${AR_REPO:-greenbook-finrag}"
IMAGE_TAG="${IMAGE_TAG:-v1-$(git rev-parse --short HEAD 2>/dev/null || echo manual)}"
IMAGE_URI="${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT_ID}/${AR_REPO}/greenbook-finrag-cloud:${IMAGE_TAG}"

echo "=== [1/5] Configuring GCP project ${GCP_PROJECT_ID} (${GCP_REGION}) ==="
gcloud config set project "${GCP_PROJECT_ID}"
gcloud config set compute/region "${GCP_REGION}"

echo "=== [2/5] Enabling required GCP APIs ==="
gcloud services enable \
  aiplatform.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  compute.googleapis.com \
  secretmanager.googleapis.com \
  storage.googleapis.com

echo "=== [3/5] Creating GCS bucket and Artifact Registry repository (idempotent) ==="
if ! gcloud storage buckets describe "gs://${GCS_BUCKET}" >/dev/null 2>&1; then
  gcloud storage buckets create "gs://${GCS_BUCKET}" \
    --location="${GCP_REGION}" \
    --uniform-bucket-level-access
fi

if ! gcloud artifacts repositories describe "${AR_REPO}" --location="${GCP_REGION}" >/dev/null 2>&1; then
  gcloud artifacts repositories create "${AR_REPO}" \
    --repository-format=docker \
    --location="${GCP_REGION}" \
    --description="GreenBook-FinRAG reproducible training and evaluation images"
fi

echo "=== [4/5] Building & pushing containerized pipeline via Cloud Build ==="
gcloud builds submit \
  --region="${GCP_REGION}" \
  --tag="${IMAGE_URI}" \
  -f cloud/Dockerfile .

echo "=== [5/5] Uploading frozen local raw/processed v1 snapshot to GCS (if present) ==="
if [[ -d data/raw ]]; then
  gcloud storage rsync -r data/raw "gs://${GCS_BUCKET}/greenbook-finrag/v1/raw"
fi
if [[ -d data/processed/v1 ]]; then
  gcloud storage rsync -r data/processed/v1 "gs://${GCS_BUCKET}/greenbook-finrag/v1/processed/v1"
fi

echo "[OK] GCP bootstrap complete. Image URI: ${IMAGE_URI}"
echo "Next: export IMAGE_URI=${IMAGE_URI} && bash cloud/submit_training.sh"
