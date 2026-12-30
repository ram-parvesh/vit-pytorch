#!/usr/bin/env bash
# Run this file with Bash and stop immediately on command errors or unset variables.
set -euo pipefail

# Find this script's directory, regardless of where the command was launched.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# The repository root contains api.py, train.py, the model, and CIFAR-10 data.
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
# Allow an alternate Docker image tag through IMAGE_NAME=...; otherwise use this tag.
IMAGE_NAME="${IMAGE_NAME:-vit-python:2.4.1-cu121}"
# PORT is the host port; the API listens on port 8000 inside the container.
PORT="${PORT:-8000}"
# The model checkpoint saved by train.py must be available before starting the API.
CHECKPOINT="$PROJECT_DIR/vit_cifar10.pth"

# Stop with instructions if training has not created the checkpoint yet.
if [[ ! -f "$CHECKPOINT" ]]; then
    echo "Checkpoint not found: $CHECKPOINT" >&2
    echo "Run the Python training command first." >&2
    exit 1
fi

# Check that the Docker command is installed and available on PATH.
if ! command -v docker >/dev/null 2>&1; then
    echo "Docker is not installed or not on PATH." >&2
    exit 1
fi

# Build the Python image, including PyTorch and the API packages.
echo "Building image: $IMAGE_NAME"
docker build -f "$SCRIPT_DIR/Dockerfile" -t "$IMAGE_NAME" "$SCRIPT_DIR"

# Confirm the container can see CUDA before starting the API. Exit instead of
# silently serving predictions on CPU if Docker GPU passthrough is unavailable.
if ! docker run --rm --gpus all "$IMAGE_NAME" -c \
    'import torch; print("Container CUDA:", torch.cuda.is_available()); print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable"); raise SystemExit(0 if torch.cuda.is_available() else 1)'; then
    echo "Docker cannot access an NVIDIA GPU. Check the host driver and NVIDIA Container Toolkit." >&2
    exit 1
fi

# Start the container, enable NVIDIA GPU access, and map host PORT to container port 8000.
# Mount the repository at /workspace so api.py and the checkpoint are accessible.
# Docker forwards the remaining arguments to the image's `python` entrypoint,
# which starts Gunicorn and serves the Flask app at api:app.
echo "Starting inference API on port $PORT"
docker run --rm --gpus all \
    -p "$PORT:8000" \
    -e REQUIRE_CUDA=1 \
    -e MAX_MODEL_WAIT_SECONDS="${MAX_MODEL_WAIT_SECONDS:-5}" \
    -v "$PROJECT_DIR:/workspace" \
    -w /workspace \
    "$IMAGE_NAME" \
    -m gunicorn.app.wsgiapp --bind 0.0.0.0:8000 \
    --workers 1 --threads 4 --worker-class gthread api:app
