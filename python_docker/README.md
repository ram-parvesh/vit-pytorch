# Run Python training and inference with Docker

This guide runs the repository's existing `train.py` and `test.py` in a
CUDA-enabled container. The project directory is mounted into the container,
so downloaded CIFAR-10 data and the model checkpoint remain on the host.

## 1. Install host Docker and GPU support

Install Docker Engine and NVIDIA Container Toolkit on the Ubuntu host using the
commented instructions in [DOCKER_INSTALL.md](../cppcode/DOCKER_INSTALL.md).
The host also needs a working NVIDIA driver. Check it with:

```bash
nvidia-smi
```

Then verify Docker can see the GPU:

```bash
docker run --rm --gpus all \
  nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

## 2. Build the Python image

Run this from the repository root (`vit-pytorch/`):

```bash
docker build -f python_docker/Dockerfile \
  -t vit-python:2.4.1-cu121 python_docker
```

The image uses PyTorch `2.4.1+cu121` and installs Accelerate `1.0.1` and
einops `0.8.1`. The PyTorch image includes torchvision `0.19.1+cu121`.

## 3. Train the model

```bash
docker run --rm --gpus all \
  -v "$PWD:/workspace" \
  -w /workspace \
  vit-python:2.4.1-cu121 train.py
```

The `-v` option mounts the repository into the container. Training downloads
CIFAR-10 into the host's `data/` folder and saves the checkpoint to the host's
`vit_cifar10.pth` file. `--rm` removes the container after training finishes;
the mounted files stay on the host.

## 4. Run test-set inference

After training completes, run:

```bash
docker run --rm --gpus all \
  -v "$PWD:/workspace" \
  -w /workspace \
  vit-python:2.4.1-cu121 test.py
```

`test.py` loads `vit_cifar10.pth`, predicts CIFAR-10 test images in batches of
128, prints ten predicted and actual class names, and reports overall accuracy.

## 5. Start an image prediction API

The Flask API accepts an uploaded image at `POST /predict`. Train first so that
`vit_cifar10.pth` exists in the repository root.

**Terminal 1:** start the Docker API and leave this terminal open. The script
builds the image, checks GPU access, and runs the container in the foreground:

```bash
bash python_docker/run_api.sh
```

When Gunicorn reports that it is listening on port 8000, open **Terminal 2**.
Check that the model loaded:

```bash
curl http://localhost:8000/health
```

Send an image from the host as multipart form data. The path after `@` must be
a file that exists on Ubuntu. From the repository root, this project image can
be used as an example:

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@images/vit.gif"
```

Example JSON response:

```json
{
  "class_index": 8,
  "class_name": "ship",
  "confidence": 0.91
}
```

The uploaded image is converted to RGB, resized to 32×32, normalized with the
CIFAR-10 training statistics, and passed to the ViT. Set `PORT` to expose the
API on another host port, for example `PORT=8080 bash python_docker/run_api.sh`.
The launcher checks CUDA inside the container and exits if the GPU is
unavailable; the API also requires CUDA in this Docker workflow. Press Ctrl+C
in Terminal 1 to stop the container.

### Handle concurrent requests

The API uses one Gunicorn worker with four request threads, but allows only one
model forward pass at a time. This keeps multiple workers from loading duplicate
model copies into GPU memory. Other threads can decode and preprocess uploads
while waiting for the GPU. A request that cannot acquire the model within five
seconds receives HTTP `503` and a `Retry-After` header. Set
`MAX_MODEL_WAIT_SECONDS` to change that wait, for example:

```bash
MAX_MODEL_WAIT_SECONDS=15 bash python_docker/run_api.sh
```

The response includes `queue_wait_time_ms` to show time spent waiting for the
model. For sustained traffic, scale with Kubernetes only when there are enough
GPU resources: each replica loads its own model and the Kubernetes deployment
requests one GPU per pod.

### Load balance multiple Docker API containers

For Docker Compose load balancing, this project includes an Nginx proxy and two
API replicas. This example requires **two NVIDIA GPUs**: `api0` is pinned to GPU
0 and `api1` to GPU 1. Each replica loads its own model. Stop the single API
started with `run_api.sh` first so port 8000 is free.

```bash
# Build and start the two GPU-pinned API containers and the Nginx load balancer.
docker compose -f python_docker/compose.loadbalance.yml up --build -d

# Check that both model replicas and the proxy are running.
docker compose -f python_docker/compose.loadbalance.yml ps

# Query the load-balanced endpoint.
curl http://localhost:8000/health
```

Use `app.py` to send multiple image requests concurrently through Nginx. It
uses the host Python `requests` package; install it if it is not already
available:

```bash
# Install the HTTP client dependency in the active host Python environment.
python -m pip install requests==2.32.3

# Send ten concurrent uploads through the load balancer.
python python_docker/app.py images/vit.gif --count 10 --workers 10
```

Nginx uses `least_conn` to route to the backend with fewer active requests.
Each API replica still serializes its GPU model calls and returns HTTP `503`
if its model queue is busy for more than five seconds. View logs or stop the
stack with:

```bash
# Follow logs from the proxy and both model replicas.
docker compose -f python_docker/compose.loadbalance.yml logs -f

# Stop and remove the load-balanced stack.
docker compose -f python_docker/compose.loadbalance.yml down
```

With one GPU, use the single-container `run_api.sh` setup above. Multiple
containers on one GPU each load another model copy and can exhaust VRAM.

To measure end-to-end time for one image upload and response, use another
terminal while the API is running:

```bash
bash python_docker/measure_inference.sh /path/to/image.jpg
```

The output includes client round-trip time (upload + server work + response)
and the JSON response's `inference_time_ms` (model forward pass only),
`queue_wait_time_ms` (time waiting for the model), and
`server_processing_time_ms` (image decode/preprocess, queue wait, and inference).

## Run train and test in one go

```bash
docker run --rm --gpus all \
  -v "$PWD:/workspace" \
  -w /workspace \
  --entrypoint bash \
  vit-python:2.4.1-cu121 -lc 'python train.py && python test.py'
```

## CPU-only mode

To run without GPU passthrough, remove `--gpus all` from the `docker run`
commands used for `train.py` and `test.py`. Those scripts select CPU
automatically when CUDA is unavailable. The API launcher intentionally requires
GPU access and will stop if CUDA is unavailable.

## Troubleshooting

- `could not select device driver ... with capabilities: [[gpu]]`: install or
  configure NVIDIA Container Toolkit by following the host setup guide linked
  above, then restart Docker.
- `Checkpoint not found`: run the training command first and confirm
  `vit_cifar10.pth` exists in the repository root.
- CIFAR-10 download errors: check host network access; the data is downloaded
  into the mounted `data/` folder and can be reused on later runs.

For commands to inspect a container and copy files between Ubuntu and Docker,
see [DOCKER_COMMANDS.md](DOCKER_COMMANDS.md).
