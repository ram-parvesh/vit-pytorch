# Nginx load balancer for image inference

This guide runs the project's Flask image prediction API behind Nginx. Nginx
accepts requests on port `8000` and balances them across two Gunicorn API
replicas using `least_conn`.

> This Compose setup serves the repository's image API (`api.py`) and its
> CIFAR-10 checkpoint. It does not serve the ViT3D video classifier.

For the ViT3D video API, use the separate [ViT3D inference guide](../vit_3d/INFERENCE_API.md)
and `compose.video-loadbalance.yml` stack.

## Requirements

- Docker Engine with the Docker Compose plugin.
- Two NVIDIA GPUs, visible to Docker as GPU `0` and GPU `1`.
- NVIDIA Container Toolkit configured for Docker.
- Conda on the host for training and testing outside Docker.

The Compose stack below runs inference only. Training and test evaluation run
directly in the host Python environment. The current Nginx Compose stack serves
the image classifier and reads `vit_cifar10.pth` from the repository root.

Check GPU access before starting:

```bash
# Show NVIDIA GPUs available to the host.
nvidia-smi

# Confirm that Docker containers can access the GPUs.
docker run --rm --gpus all \
  nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

## Train and test outside Docker

Activate your Conda environment from the repository root. The commands below
use the existing environment name `vit`:

```bash
# Activate the Conda environment used for host-side training and testing.
conda activate vit

# Upgrade pip inside the activated Conda environment.
python -m pip install --upgrade pip

# Install the pinned project packages and CUDA 12.1 PyTorch wheels.
python -m pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu121

# Confirm that the host Python environment can see the GPU.
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

# Train locally; this downloads CIFAR-10 and saves vit_cifar10.pth in the repo.
python train.py

# Evaluate the saved checkpoint locally on the CIFAR-10 test split.
python test.py
```

If you do not have an NVIDIA GPU for host-side training and testing, activate
the same Conda environment and install the CPU PyTorch wheels instead:

```bash
# Install all pinned project dependencies; CUDA will be unavailable on CPU-only hosts.
python -m pip install -r requirements.txt
```

CPU training will be slower. The trained `vit_cifar10.pth` file must remain in
the repository root so the inference containers can read it through their
read-only bind mount.

## Start Nginx and the API replicas

Build the inference image and run the API replicas and Nginx from the
repository root. The Docker stack does not run training or test evaluation.

```bash
# Build the inference image and start two GPU-backed APIs plus the Nginx proxy.
bash python_docker/nginx_load_balancer.sh up

# Display the inference containers and their health status.
bash python_docker/nginx_load_balancer.sh status
```

The same operation without the helper script is:

```bash
# Build the inference image and start the API and Nginx containers in background.
docker compose -f python_docker/compose.loadbalance.yml up --build -d
```

`api0` is assigned GPU 0 and `api1` is assigned GPU 1. Compose waits for both
API health checks before starting Nginx. Port `8000` on the host is the public
entry point. Stop any other service already using that port before starting.

## Send a request and read the result

First check that the load-balanced endpoint responds:

```bash
# Request the health endpoint through Nginx.
bash python_docker/nginx_load_balancer.sh health
```

Upload an image to `/predict`. The API returns JSON with the predicted class
and confidence:

```bash
# Upload an image file and print the JSON prediction response.
bash python_docker/nginx_load_balancer.sh predict images/vit.gif
```

You can also send the request directly with `curl`:

```bash
# Post the image as multipart form data to the Nginx endpoint.
curl --fail --show-error -X POST http://localhost:8000/predict \
  -F "file=@images/vit.gif"
```

Example response:

```json
{
  "class_index": 8,
  "class_name": "ship",
  "confidence": 0.91
}
```

The exact predicted class and confidence depend on the checkpoint. For a
different image, replace `images/vit.gif` with its path. To reach Nginx at a
different hostname or port, set `BASE_URL` when using the helper script, for
example:

```bash
# Query the health endpoint at a custom Nginx URL.
BASE_URL=http://127.0.0.1:8080 \
  bash python_docker/nginx_load_balancer.sh health
```

## Logs and shutdown

```bash
# Follow logs from Nginx and both API replicas.
bash python_docker/nginx_load_balancer.sh logs

# Stop and remove this Compose stack.
bash python_docker/nginx_load_balancer.sh down
```

## Troubleshooting

- **GPU reservation or driver error:** confirm `nvidia-smi` works on the host
  and from the Docker GPU check above.
- **Nginx does not start:** run `status` and `logs`; Compose waits for both API
  health checks. Confirm `vit_cifar10.pth` exists in the repository root.
- **Port 8000 is already in use:** stop the other service, or change the
  published Nginx port in `compose.loadbalance.yml` from `8000:80` to an
  available host port such as `8080:80`, then use `BASE_URL` accordingly.
- **Only one GPU is available:** this two-replica setup is not a good fit.
  Use the single-container API in `python_docker/README.md`; two model copies
  on one GPU can run out of VRAM.
