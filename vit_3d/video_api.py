"""Flask API for ViT3D video action classification."""

import os
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from flask import Flask, jsonify, request
from werkzeug.exceptions import RequestEntityTooLarge

if __package__:
    from .video_data import load_video_clip
    from .vit_3d import ViT3D
else:  # Also support: python vit_3d/video_api.py
    from video_data import load_video_clip
    from vit_3d import ViT3D


PROJECT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = Path(os.environ.get(
    "VIT3D_CHECKPOINT", PROJECT_DIR / "vit_3d/checkpoints/ucf101_vit3d.pt"
))
if not CHECKPOINT_PATH.is_file():
    raise FileNotFoundError(
        f"ViT3D checkpoint not found: {CHECKPOINT_PATH}. Train the model first."
    )

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if os.environ.get("REQUIRE_CUDA", "0") == "1" and DEVICE.type != "cuda":
    raise RuntimeError(
        "GPU access was requested, but CUDA is unavailable inside the container. "
        "Check the host NVIDIA driver and NVIDIA Container Toolkit."
    )

CHECKPOINT = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
MODEL_CONFIG = CHECKPOINT["config"]
CLASS_NAMES = CHECKPOINT["classes"]
MODEL = ViT3D(**MODEL_CONFIG).to(DEVICE)
MODEL.load_state_dict(CHECKPOINT["model"])
MODEL.eval()

MODEL_LOCK = threading.Lock()
MAX_MODEL_WAIT_SECONDS = float(os.environ.get("MAX_MODEL_WAIT_SECONDS", "15"))
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "256"))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


@app.errorhandler(RequestEntityTooLarge)
def upload_too_large(_error):
    return jsonify(error=f"Video exceeds the {MAX_UPLOAD_MB} MB upload limit."), 413


@app.get("/health")
def health():
    return jsonify(
        status="ok",
        model="ViT3D",
        device=str(DEVICE),
        classes=len(CLASS_NAMES),
        checkpoint=CHECKPOINT_PATH.name,
    )


@app.post("/predict")
def predict():
    request_started = time.perf_counter()
    if "file" not in request.files:
        return jsonify(error="Send a video in the multipart field named 'file'."), 400

    uploaded_file = request.files["file"]
    if not uploaded_file.filename:
        return jsonify(error="Choose a video file to upload."), 400

    extension = Path(uploaded_file.filename).suffix.lower()
    if extension not in {".avi", ".mp4", ".mov", ".mkv", ".webm"}:
        return jsonify(error="Supported video types are AVI, MP4, MOV, MKV, and WebM."), 415

    try:
        with tempfile.TemporaryDirectory(prefix="vit3d-") as temp_dir:
            video_path = Path(temp_dir) / f"upload{extension}"
            uploaded_file.save(video_path)
            if video_path.stat().st_size == 0:
                return jsonify(error="The uploaded video is empty."), 400
            clip = load_video_clip(
                video_path,
                frames=MODEL_CONFIG["frame"],
                image_size=MODEL_CONFIG["image_size"],
            )
    except RuntimeError:
        return jsonify(error="Could not decode the uploaded video. Check that it is a valid video."), 400

    input_tensor = clip.unsqueeze(0).to(DEVICE)
    queue_started = time.perf_counter()
    if not MODEL_LOCK.acquire(timeout=MAX_MODEL_WAIT_SECONDS):
        response = jsonify(error="The video inference service is busy. Retry shortly.")
        response.status_code = 503
        response.headers["Retry-After"] = "1"
        return response

    queue_wait_ms = (time.perf_counter() - queue_started) * 1000
    try:
        if DEVICE.type == "cuda":
            torch.cuda.synchronize(DEVICE)
        inference_timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        inference_started = time.perf_counter()
        with torch.inference_mode():
            probabilities = torch.softmax(MODEL(input_tensor), dim=1)[0]
            class_index = int(probabilities.argmax().item())
        if DEVICE.type == "cuda":
            torch.cuda.synchronize(DEVICE)
    finally:
        MODEL_LOCK.release()

    inference_ms = (time.perf_counter() - inference_started) * 1000
    server_ms = (time.perf_counter() - request_started) * 1000
    response = jsonify(
        class_index=class_index,
        class_name=CLASS_NAMES[class_index],
        confidence=float(probabilities[class_index].item()),
        inference_timestamp=inference_timestamp,
        inference_time_ms=round(inference_ms, 3),
        queue_wait_time_ms=round(queue_wait_ms, 3),
        server_processing_time_ms=round(server_ms, 3),
    )
    response.headers["Server-Timing"] = (
        f"inference;dur={inference_ms:.3f}, queue;dur={queue_wait_ms:.3f}, "
        f"server;dur={server_ms:.3f}"
    )
    return response


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    app.run(host="0.0.0.0", port=port)
