# Reproducible NVIDIA CUDA 12.1 container for Google Cloud Vertex AI / GCE GPU execution
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    RUN_ENV=cloud \
    HF_HOME=/tmp/hf_cache \
    TOKENIZERS_PARALLELISM=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY cloud/requirements-cloud.txt /app/cloud/requirements-cloud.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/cloud/requirements-cloud.txt

COPY . /app

RUN chmod +x /app/run_all.sh

# Default entrypoint runs the full cloud-mode verification/evaluation pipeline
ENTRYPOINT ["bash", "/app/run_all.sh"]
