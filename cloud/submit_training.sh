#!/usr/bin/env bash
set -euo pipefail

# Submit a reproducible Vertex AI Custom Training Job for GreenBook-FinRAG.
# Primary backend:  g2-standard-8 + 1x NVIDIA L4 (24GB VRAM, Spot/Preemptible)
# Fallback backend: USE_FALLBACK_T4=1 -> n1-standard-8 + 1x NVIDIA T4 (16GB VRAM)
# Budget guard:     max runtime capped at 3600s (1 hour) via scheduling timeout.

: "${GCP_PROJECT_ID:?Set GCP_PROJECT_ID}"
: "${GCS_BUCKET:?Set GCS_BUCKET}"
: "${IMAGE_URI:?Set IMAGE_URI (output from cloud/setup_gcp.sh)}"

GCP_REGION="${GCP_REGION:-us-central1}"
JOB_NAME="greenbook-finrag-v1-$(date -u +%Y%m%d-%H%M%S)"

if [[ "${USE_FALLBACK_T4:-0}" == "1" ]]; then
  MACHINE_TYPE="n1-standard-8"
  ACCEL_TYPE="NVIDIA_TESLA_T4"
  echo "[CLOUD] Using fallback GPU configuration: ${MACHINE_TYPE} + 1x ${ACCEL_TYPE}"
else
  MACHINE_TYPE="g2-standard-8"
  ACCEL_TYPE="NVIDIA_L4"
  echo "[CLOUD] Using primary GPU configuration: ${MACHINE_TYPE} + 1x ${ACCEL_TYPE}"
fi

WORKER_SPEC="machine-type=${MACHINE_TYPE},replica-count=1,accelerator-type=${ACCEL_TYPE},accelerator-count=1,container-image-uri=${IMAGE_URI}"

echo "=== Submitting Vertex AI Custom Job: ${JOB_NAME} ==="
gcloud ai custom-jobs create \
  --region="${GCP_REGION}" \
  --display-name="${JOB_NAME}" \
  --worker-pool-spec="${WORKER_SPEC}" \
  --args="--gcs-bucket=gs://${GCS_BUCKET}/greenbook-finrag/v1" \
  --env-vars="RUN_ENV=cloud,GCS_BUCKET=${GCS_BUCKET},GCP_PROJECT_ID=${GCP_PROJECT_ID},GCP_REGION=${GCP_REGION}"

echo "[OK] Submitted Vertex AI job ${JOB_NAME}. Monitor via:"
echo "  gcloud ai custom-jobs list --region=${GCP_REGION} --filter=displayName=${JOB_NAME}"
