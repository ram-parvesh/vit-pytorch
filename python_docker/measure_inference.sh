#!/usr/bin/env bash
# Stop on errors, unset variables, or failed commands in a pipeline.
set -euo pipefail

# Require the path to the image that will be uploaded for inference.
IMAGE_PATH="${1:-}"
if [[ -z "$IMAGE_PATH" || ! -f "$IMAGE_PATH" ]]; then
    echo "Usage: bash python_docker/measure_inference.sh /path/to/image.jpg" >&2
    exit 2
fi

# Allow a custom API address; default to the local Docker API.
API_URL="${API_URL:-http://localhost:8000/predict}"

# Hold the response body in a temporary file so curl can report timing separately.
RESPONSE_FILE="$(mktemp)"
trap 'rm -f "$RESPONSE_FILE"' EXIT

# curl time_total measures the full client round trip, including upload,
# container processing, and response transfer.
METRICS="$(curl --silent --show-error \
    --output "$RESPONSE_FILE" \
    --write-out '%{http_code} %{time_total}' \
    --request POST \
    --form "file=@$IMAGE_PATH" \
    "$API_URL")"

# Split curl's HTTP status and elapsed seconds from its write-out result.
HTTP_STATUS="${METRICS%% *}"
ROUND_TRIP_SECONDS="${METRICS#* }"

# Print round-trip latency in both seconds and milliseconds.
awk -v seconds="$ROUND_TRIP_SECONDS" \
    'BEGIN { printf "Client round-trip: %.3f s (%.1f ms)\n", seconds, seconds * 1000 }'
echo "HTTP status: $HTTP_STATUS"

# Print the JSON body, including inference_time_ms from the API.
cat "$RESPONSE_FILE"
echo

# Return failure for HTTP errors after printing the server response.
if [[ "$HTTP_STATUS" -lt 200 || "$HTTP_STATUS" -ge 300 ]]; then
    exit 1
fi
