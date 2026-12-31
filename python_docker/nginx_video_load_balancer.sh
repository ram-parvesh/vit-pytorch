#!/usr/bin/env bash
# Manage and use the Nginx load balancer for ViT3D video inference.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
COMPOSE_FILE="$SCRIPT_DIR/compose.video-loadbalance.yml"
BASE_URL="${BASE_URL:-http://localhost:8000}"

usage() {
    cat <<'USAGE'
Usage:
  bash python_docker/nginx_video_load_balancer.sh up
  bash python_docker/nginx_video_load_balancer.sh status
  bash python_docker/nginx_video_load_balancer.sh health
  bash python_docker/nginx_video_load_balancer.sh predict VIDEO_PATH
  bash python_docker/nginx_video_load_balancer.sh logs
  bash python_docker/nginx_video_load_balancer.sh down

BASE_URL may override the Nginx URL (default: http://localhost:8000).
USAGE
}

command_name="${1:-help}"

case "$command_name" in
    up)
        # Build the inference image and start both ViT3D replicas plus Nginx.
        docker compose -f "$COMPOSE_FILE" up --build -d
        ;;
    status)
        # Show the state and health of Nginx and both video API replicas.
        docker compose -f "$COMPOSE_FILE" ps
        ;;
    health)
        # Query the video API health endpoint through the Nginx proxy.
        curl --fail --show-error "$BASE_URL/health"
        printf '\n'
        ;;
    predict)
        # Upload one video and print the predicted action JSON from ViT3D.
        if [[ $# -lt 2 ]]; then
            echo "predict requires a video path" >&2
            usage >&2
            exit 2
        fi
        video_path="$2"
        if [[ ! -f "$video_path" ]]; then
            echo "Video file does not exist: $video_path" >&2
            exit 2
        fi
        curl --fail --show-error --silent \
            -X POST "$BASE_URL/predict" \
            -F "file=@${video_path}"
        printf '\n'
        ;;
    logs)
        # Follow logs from Nginx and both ViT3D API replicas.
        docker compose -f "$COMPOSE_FILE" logs --follow
        ;;
    down)
        # Stop and remove the video API and Nginx containers.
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
