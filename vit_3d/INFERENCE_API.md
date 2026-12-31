# ViT3D Flask inference API with Nginx

This guide runs training and test evaluation in the host Conda environment,
then uses Docker only for video inference. The Compose stack starts two Flask
API replicas under Gunicorn and puts Nginx in front of them. Each replica loads
the trained checkpoint and uses its assigned GPU.

## 1. Train and test on the host

From the repository root, activate the Conda environment and install the
project's pinned dependencies if needed:

```bash
# Activate the host environment used to train and test ViT3D.
conda activate vit

# Install the pinned packages and CUDA 12.1 PyTorch wheels into this environment.
python -m pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu121

# Train ViT3D using the prepared UCF101 folders and save the best checkpoint.
python -m vit_3d.train --data data/ucf101 --epochs 20 --batch-size 4

# Evaluate the saved checkpoint on the held-out official UCF101 test split.
python -m vit_3d.test --data data/ucf101
```

Training saves `vit_3d/checkpoints/ucf101_vit3d.pt`. The inference containers
read that file from the repository through a read-only bind mount. The file
must exist before starting the Compose stack.

## 2. Start video inference behind Nginx

This configuration requires two NVIDIA GPUs, Docker Compose, and NVIDIA
Container Toolkit. It assigns `video_api0` to GPU 0 and `video_api1` to GPU 1.
Run from the repository root:

```bash
# Build the inference image and start the two ViT3D APIs with Nginx.
bash python_docker/nginx_video_load_balancer.sh up

# Check the Nginx and API container states and health checks.
bash python_docker/nginx_video_load_balancer.sh status

# Query the health endpoint through Nginx.
bash python_docker/nginx_video_load_balancer.sh health
```

The load-balanced service is available at `http://localhost:8000`. The API
accepts uploads up to 256 MB and the proxy allows 256 MB request bodies.

## 3. Send a video and read the prediction

Choose a video clip and send it to `/predict` as multipart form data. Replace
the example path with a real video file on the host:

```bash
# Find an example UCF101 test clip on the host.
VIDEO_PATH="$(find data/ucf101/test -type f -name '*.avi' -print -quit)"

# Upload that clip through Nginx and print the predicted action JSON.
bash python_docker/nginx_video_load_balancer.sh predict "$VIDEO_PATH"
```

The equivalent direct request is:

```bash
# Post the clip in the multipart field named file to the Nginx endpoint.
curl --fail --show-error -X POST http://localhost:8000/predict \
  -F "file=@/path/to/video.avi"
```

Example response:

```json
{
  "class_index": 0,
  "class_name": "ApplyEyeMakeup",
  "confidence": 0.87,
  "inference_timestamp": "2026-12-31T10:30:00.000Z",
  "inference_time_ms": 42.1,
  "queue_wait_time_ms": 0.3,
  "server_processing_time_ms": 810.5
}
```

The actual class and timing values depend on the uploaded video and machine.
The model decodes the clip, samples the same number of frames used at training
(16 by default), resizes them, and returns the top predicted action and its
softmax confidence.

## 4. Logs and shutdown

```bash
# Follow Nginx and both Flask/Gunicorn inference replica logs.
bash python_docker/nginx_video_load_balancer.sh logs

# Stop and remove the video inference stack.
bash python_docker/nginx_video_load_balancer.sh down
```

If only one GPU is available, this two-replica configuration is not suitable:
each replica loads its own copy of ViT3D. Use a single API container with the
same command and one GPU, or change the Compose file to run one replica.

The decoder reads each full clip before selecting frames. UCF101 clips are
short; for long videos, cut them into clips before upload.
