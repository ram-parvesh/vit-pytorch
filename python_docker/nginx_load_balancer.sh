#!/usr/bin/env bash
# Manage and use the Nginx load-balanced image inference stack.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
COMPOSE_FILE="$SCRIPT_DIR/compose.loadbalance.yml"
BASE_URL="${BASE_URL:-http://localhost:8000}"

usage() {
    cat <<'USAGE'
Usage:
  bash python_docker/nginx_load_balancer.sh up
  bash python_docker/nginx_load_balancer.sh status
  bash python_docker/nginx_load_balancer.sh health
  bash python_docker/nginx_load_balancer.sh predict IMAGE_PATH
  bash python_docker/nginx_load_balancer.sh logs
  bash python_docker/nginx_load_balancer.sh down

BASE_URL may override the Nginx URL (default: http://localhost:8000).
USAGE
}

command_name="${1:-help}"

case "$command_name" in
    up)
        # Build the API image and start both API replicas and the Nginx proxy.
        docker compose -f "$COMPOSE_FILE" up --build -d
        ;;
    status)
        # Show the state and health of Nginx and both API replicas.
        docker compose -f "$COMPOSE_FILE" ps
        ;;
    health)
        # Request the API health response through Nginx.
        curl --fail --show-error "$BASE_URL/health"
        printf '\n'
        ;;
    predict)
        # Upload one image to Nginx and print the API's JSON prediction result.
        if [[ $# -lt 2 ]]; then
            echo "predict requires an image path" >&2
            usage >&2
            exit 2
        fi
        image_path="$2"
        if [[ ! -f "$image_path" ]]; then
            echo "Image file does not exist: $image_path" >&2
            exit 2
        fi
        curl --fail --show-error --silent \
            -X POST "$BASE_URL/predict" \
            -F "file=@${image_path}"
        printf '\n'
        ;;
    logs)
        # Follow logs from Nginx and both backend replicas.
        docker compose -f "$COMPOSE_FILE" logs --follow
        ;;
    down)
        # Stop and remove the Nginx and API containers for this Compose project.
        docker compose -f "$COMPOSE_FILE" down
        ;;
    help|-h|--help)
        usage
        ;;
    *)
        echo "Unknown command: $command_name" >&2
        usage >&2
        exit 2
        ;;
esac
