#!/usr/bin/env bash
# Use Bash, stop on errors, reject unset variables, and fail pipeline commands.
set -euo pipefail

# Find this script's directory so it works from any current working directory.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Let callers override the image tag with IMAGE_NAME=... if desired.
IMAGE_NAME="${IMAGE_NAME:-cifar10-vit-inference:2.4.1-cu121}"
# Optional arguments: checkpoint path, then converted CIFAR-10 test-data path.
CHECKPOINT="${1:-$SCRIPT_DIR/vit_cifar10.pt}"
TEST_DATA="${2:-$SCRIPT_DIR/data/cifar10_test.bin}"

# Stop early when the model has not been trained and saved yet.
if [[ ! -f "$CHECKPOINT" ]]; then
    echo "Checkpoint not found: $CHECKPOINT" >&2
    echo "Train the C++ model first; it saves cppcode/vit_cifar10.pt." >&2
    exit 1
fi
# Docker bind mounts need absolute host paths.
CHECKPOINT="$(realpath "$CHECKPOINT")"

# Create the binary CIFAR test file if it is missing. The converter uses the
# active host Python environment and the repository's CIFAR-10 source data.
if [[ ! -f "$TEST_DATA" ]]; then
    echo "CIFAR-10 test data not found: $TEST_DATA" >&2
    echo "Preparing it with the active Python environment..."
    python "$SCRIPT_DIR/prepare_cifar10.py"
    TEST_DATA="$SCRIPT_DIR/data/cifar10_test.bin"
fi
TEST_DATA="$(realpath "$TEST_DATA")"

# Fail with a clear message if the Docker CLI is unavailable.
if ! command -v docker >/dev/null 2>&1; then
    echo "Docker is not installed or not on PATH." >&2
    exit 1
fi

# Build the image using cppcode/ as the Docker build context.
echo "Building Docker image: $IMAGE_NAME"
docker build -f "$SCRIPT_DIR/Dockerfile" -t "$IMAGE_NAME" "$SCRIPT_DIR"

# Confirm CUDA is visible inside the image before running inference.
if ! docker run --rm --gpus all --entrypoint python "$IMAGE_NAME" -c \
    'import torch; print("Container CUDA:", torch.cuda.is_available()); print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable"); raise SystemExit(0 if torch.cuda.is_available() else 1)'; then
    echo "Docker cannot access an NVIDIA GPU. Check the host driver and NVIDIA Container Toolkit." >&2
    exit 1
fi

# Start the C++ executable in test mode, pass through the NVIDIA GPU, and
# mount the checkpoint and test data read-only from the host.
echo "Running CIFAR-10 inference with the NVIDIA GPU"
docker run --rm --gpus all \
    -v "$CHECKPOINT:/app/cppcode/vit_cifar10.pt:ro" \
    -v "$TEST_DATA:/app/cppcode/data/cifar10_test.bin:ro" \
    "$IMAGE_NAME" test
