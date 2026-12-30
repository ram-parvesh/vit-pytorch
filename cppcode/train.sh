#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXECUTABLE="$SCRIPT_DIR/build/cifar10_vit"
TRAIN_DATA="$SCRIPT_DIR/data/cifar10_train.bin"
TEST_DATA="$SCRIPT_DIR/data/cifar10_test.bin"

if [[ ! -x "$EXECUTABLE" ]]; then
    echo "Training executable not found: $EXECUTABLE" >&2
    echo "Build it first with: cmake --build '$SCRIPT_DIR/build' --config Release -j2" >&2
    exit 1
fi

if [[ ! -f "$TRAIN_DATA" || ! -f "$TEST_DATA" ]]; then
    echo "Converting CIFAR-10 data..."
    python "$SCRIPT_DIR/prepare_cifar10.py"
fi

"$EXECUTABLE" train
