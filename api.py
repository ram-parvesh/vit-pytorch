import os
import threading
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import torch
import torchvision.transforms as T
from flask import Flask, jsonify, request
from PIL import Image, ImageOps, UnidentifiedImageError

from test import build_model


PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = Path(os.environ.get("MODEL_CHECKPOINT", PROJECT_DIR / "vit_cifar10.pth"))
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
PREPROCESS = T.Compose([
    T.Resize((32, 32)),
    T.ToTensor(),
    T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

if not CHECKPOINT_PATH.is_file():
    raise FileNotFoundError(
        f"Model checkpoint not found: {CHECKPOINT_PATH}. Run train.py first."
    )

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if os.environ.get("REQUIRE_CUDA", "0") == "1" and DEVICE.type != "cuda":
    raise RuntimeError(
        "GPU access was requested, but CUDA is unavailable inside the container. "
        "Check the host NVIDIA driver and NVIDIA Container Toolkit."
    )
MODEL = build_model().to(DEVICE)
MODEL.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True))
MODEL.eval()
MODEL_LOCK = threading.Lock()
MAX_MODEL_WAIT_SECONDS = float(os.environ.get("MAX_MODEL_WAIT_SECONDS", "5"))

app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify(status="ok", device=str(DEVICE))


@app.post("/predict")
def predict():
    request_started = time.perf_counter()
    if "file" not in request.files:
        return jsonify(error="Send an image in the multipart field named 'file'."), 400

    uploaded_file = request.files["file"]
    if not uploaded_file.filename:
        return jsonify(error="Choose an image file to upload."), 400

    try:
        image = Image.open(BytesIO(uploaded_file.read()))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify(error="Upload a valid image file."), 400

    input_tensor = PREPROCESS(image).unsqueeze(0).to(DEVICE)
    queue_started = time.perf_counter()
    if not MODEL_LOCK.acquire(timeout=MAX_MODEL_WAIT_SECONDS):
        response = jsonify(
            error="The inference service is busy. Retry this request shortly."
        )
        response.status_code = 503
        response.headers["Retry-After"] = "1"
        return response

    queue_wait_time_ms = (time.perf_counter() - queue_started) * 1000
    try:
        if DEVICE.type == "cuda":
            # CUDA launches are asynchronous; synchronize for accurate timing.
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

    inference_time_ms = (time.perf_counter() - inference_started) * 1000

    server_processing_time_ms = (time.perf_counter() - request_started) * 1000
    response = jsonify(
        class_index=class_index,
        class_name=CLASS_NAMES[class_index],
        confidence=float(probabilities[class_index].item()),
        inference_timestamp=inference_timestamp,
        inference_time_ms=round(inference_time_ms, 3),
        queue_wait_time_ms=round(queue_wait_time_ms, 3),
        server_processing_time_ms=round(server_processing_time_ms, 3),
    )
    response.headers["Server-Timing"] = (
        f"inference;dur={inference_time_ms:.3f}, "
        f"queue;dur={queue_wait_time_ms:.3f}, "
        f"server;dur={server_processing_time_ms:.3f}"
    )
    return response


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    app.run(host="0.0.0.0", port=port)
