<img src="./images/vit.gif" width="500px"></img>

## Table of Contents
- [Vision Transformer - Pytorch](#vision-transformer---pytorch)
- [Install](#install)
- [Usage](#usage)
- [Parameters](#parameters)
- [Simple ViT](#simple-vit)





## Vision Transformer - Pytorch

Implementation of <a href="https://openreview.net/pdf?id=YicbFdNTTy">Vision Transformer</a>, a simple way to achieve SOTA in vision classification with only a single transformer encoder, in Pytorch. Significance is further explained in <a href="https://www.youtube.com/watch?v=TrdevFK_am4">Yannic Kilcher's</a> video. There's really not much to code here, but may as well lay it out for everyone so we expedite the attention revolution.

For a Pytorch implementation with pretrained models, please see Ross Wightman's repository <a href="https://github.com/rwightman/pytorch-image-models">here</a>.

The official Jax repository is <a href="https://github.com/google-research/vision_transformer">here</a>.

A tensorflow2 translation also exists <a href="https://github.com/taki0112/vit-tensorflow">here</a>, created by research scientist <a href="https://github.com/taki0112">Junho Kim</a>! 🙏

<a href="https://github.com/conceptofmind/vit-flax">Flax translation</a> by <a href="https://github.com/conceptofmind">Enrico Shippole</a>!

## Install

```bash
$ pip install vit-pytorch
```

## Usage

```python
import torch
from vit_pytorch import ViT

v = ViT(
    image_size = 256,
    patch_size = 32,
    num_classes = 1000,
    dim = 1024,
    depth = 6,
    heads = 16,
    mlp_dim = 2048,
    dropout = 0.1,
    emb_dropout = 0.1
)

img = torch.randn(1, 3, 256, 256)

preds = v(img) # (1, 1000)
```

## Complete Docker, API, and Kubernetes command sequence

This section collects the commands used for this project in one place. It
assumes Ubuntu and an NVIDIA GPU. The host driver must work (`nvidia-smi`)
before Docker or Kubernetes can use the GPU.

### Check and install the NVIDIA driver

```bash
# Check the NVIDIA driver and GPU on the Ubuntu host.
nvidia-smi

# If that fails and an NVIDIA GPU is installed, inspect the recommended driver.
sudo ubuntu-drivers devices

# Install Ubuntu's recommended NVIDIA driver, then reboot and check nvidia-smi again.
sudo ubuntu-drivers autoinstall
sudo reboot
```

### Install Docker Engine

```bash
# Install tools for Docker's official apt repository.
sudo apt update
sudo apt install -y ca-certificates curl

# Add Docker's signing key.
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
  -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

# Register the Docker stable repository for this Ubuntu release.
sudo tee /etc/apt/sources.list.d/docker.sources >/dev/null <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF

# Install and start Docker Engine.
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io \
  docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker

# Verify Docker.
sudo docker run --rm hello-world

# Optional: permit this account to run Docker without sudo; log out and back in after this.
sudo usermod -aG docker "$USER"
```

### Install NVIDIA Container Toolkit and verify Docker GPU access

```bash
# Install tools and create NVIDIA's apt keyring directory.
sudo apt install -y ca-certificates curl gnupg2
sudo install -m 0755 -d /usr/share/keyrings

# Add NVIDIA's package signing key and stable repository.
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# Install and configure the NVIDIA runtime for Docker.
sudo apt update
sudo apt install -y nvidia-container-toolkit
command -v nvidia-ctk
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Confirm a CUDA container can see the same GPU as the host.
sudo docker run --rm --gpus all \
  nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

### Python Docker training and testing

```bash
# Build the Python image with PyTorch, torchvision, Accelerate, and einops.
docker build -f python_docker/Dockerfile \
  -t vit-python:2.4.1-cu121 python_docker

# Train and persist the dataset and Python checkpoint in this repository.
docker run --rm --gpus all -v "$PWD:/workspace" -w /workspace \
  vit-python:2.4.1-cu121 train.py

# Test the model saved by the training command.
docker run --rm --gpus all -v "$PWD:/workspace" -w /workspace \
  vit-python:2.4.1-cu121 test.py
```

### Start the Python image inference API

Train first so `vit_cifar10.pth` exists, then start the API:

```bash
# Run this in Terminal 1 and leave it open; it builds the image and serves port 8000.
bash python_docker/run_api.sh
```

When the API reports that it is listening on port 8000, open Terminal 2 for
health checks, image uploads, and round-trip timing:

```bash
# Check API readiness and the device selected by PyTorch.
curl http://localhost:8000/health

# Upload an existing image from the host; this example is in the repository.
curl -X POST http://localhost:8000/predict \
  -F "file=@images/vit.gif"

# Measure complete client upload/inference/response round-trip time.
bash python_docker/measure_inference.sh /absolute/path/to/image.jpg
```

### Inspect and copy Docker files

```bash
# List running containers and use an ID/name in the commands below.
docker ps

# Enter a running container to inspect files.
docker exec -it <container> bash

# Copy a checkpoint from Ubuntu into a container or back to Ubuntu.
docker cp ./vit_cifar10.pth <container>:/workspace/vit_cifar10.pth
docker cp <container>:/workspace/vit_cifar10.pth ./vit_cifar10.pth
```

Use `-v "$PWD:/workspace"` when starting the container to share the project
directory continuously. A container started with `--rm` is deleted after it
exits, so `docker cp` must happen before then.

### C++/CUDA build and inference

The CUDA Toolkit used by `nvcc` should match the CUDA version of LibTorch. This
project's Python environment uses PyTorch `2.4.1+cu121`; see
[cppcode/README.md](cppcode/README.md) for the matching setup.

```bash
# Convert CIFAR-10 to the binary records read by the C++ program.
python cppcode/prepare_cifar10.py

# Configure CMake to use LibTorch from the active Python environment.
cmake -S cppcode -B cppcode/build \
  -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"

# Compile the C++ and CUDA executable.
cmake --build cppcode/build --config Release -j2

# Train and save cppcode/vit_cifar10.pt, then run C++ test inference.
./cppcode/build/cifar10_vit train
./cppcode/build/cifar10_vit test
```

### Kubernetes GPU inference with Minikube

Docker and GPU passthrough from the earlier steps must work first.

```bash
# Download and install kubectl for x86-64 Linux.
curl -LO "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"
sudo install -o root -g root -m 0755 kubectl /usr/local/bin/kubectl
rm kubectl

# Download and install Minikube.
curl -LO https://storage.googleapis.com/minikube/releases/latest/minikube-linux-amd64
sudo install minikube-linux-amd64 /usr/local/bin/minikube
rm minikube-linux-amd64

# Start a local Kubernetes cluster with the host NVIDIA GPU.
minikube start --driver=docker --container-runtime=docker --gpus all

# Install the Kubernetes NVIDIA device plugin and check GPU capacity.
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.17.1/deployments/static/nvidia-device-plugin.yml
kubectl get nodes -o custom-columns='NODE:.metadata.name,GPUS:.status.allocatable.nvidia\.com/gpu'

# Build and load the Python API image (requires vit_cifar10.pth in the repository root).
docker build -f kubernetes/Dockerfile -t vit-inference:local .
minikube image load vit-inference:local

# Deploy the GPU-backed API and its load-balancing Service.
kubectl apply -f kubernetes/inference.yaml
kubectl get pods -w

# Forward the Service to localhost; send an upload from another terminal.
kubectl port-forward service/cifar10-vit-api 8000:8000
curl -X POST http://localhost:8000/predict \
  -F "file=@/absolute/path/to/image.jpg"

# Scale to two replicas only when two GPUs are allocatable (one per pod).
kubectl scale deployment/cifar10-vit-api --replicas=2
kubectl get pods -l app=cifar10-vit-api -o wide

# Remove the deployment and stop Minikube when finished.
kubectl delete -f kubernetes/inference.yaml
minikube stop
```

### Troubleshooting commands

```bash
# If Docker is stopped, inspect and start its daemon.
sudo systemctl status docker --no-pager -l
sudo systemctl reset-failed docker
sudo systemctl start docker
sudo docker info

# Check the two prerequisites for GPU passthrough.
nvidia-smi
command -v nvidia-ctk
```

`nvidia-ctk: command not found` means the NVIDIA Container Toolkit install did
not complete. `failed to discover GPU vendor from CDI` means the host driver or
Docker GPU runtime is not exposing an NVIDIA GPU. Fix host `nvidia-smi` first,
then configure the toolkit and repeat the CUDA container check.

## Docker installation (Ubuntu)

Install Docker Engine from Docker's official apt repository. Each command is
commented to explain what it does:

```bash
# Refresh the apt package index.
sudo apt update

# Install tools required to register Docker's apt repository.
sudo apt install -y ca-certificates curl

# Create the directory where apt stores repository signing keys.
sudo install -m 0755 -d /etc/apt/keyrings

# Download Docker's official package signing key.
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
  -o /etc/apt/keyrings/docker.asc

# Make the signing key readable by apt.
sudo chmod a+r /etc/apt/keyrings/docker.asc

# Register Docker's stable repository for this Ubuntu version and architecture.
sudo tee /etc/apt/sources.list.d/docker.sources >/dev/null <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF

# Refresh package information with Docker's repository included.
sudo apt update

# Install Docker Engine, CLI, container runtime, Buildx, and Compose.
sudo apt install -y docker-ce docker-ce-cli containerd.io \
  docker-buildx-plugin docker-compose-plugin

# Start Docker now and enable it at system startup.
sudo systemctl enable --now docker

# Confirm Docker can start a container successfully.
sudo docker run --rm hello-world
```

For GPU containers, install the [NVIDIA Container Toolkit](cppcode/DOCKER_INSTALL.md)
as well. That guide includes commented installation commands, a GPU test, and
steps for running the project's inference container. See the [Python Docker
guide](python_docker/README.md) for the Python model and API workflow.

For a local Kubernetes GPU inference deployment, see the commented
[Kubernetes guide](kubernetes/README.md).

For one consolidated list of the Docker, Python, C++/CUDA, API, and Kubernetes
commands used in this project, see [WORKFLOW_COMMANDS.md](WORKFLOW_COMMANDS.md).

## Parameters

- `image_size`: int.  
Image size. If you have rectangular images, make sure your image size is the maximum of the width and height
- `patch_size`: int.  
Number of patches. `image_size` must be divisible by `patch_size`.  
The number of patches is: ` n = (image_size // patch_size) ** 2` and `n` **must be greater than 16**.
- `num_classes`: int.  
Number of classes to classify.
- `dim`: int.  
Last dimension of output tensor after linear transformation `nn.Linear(..., dim)`.
- `depth`: int.  
Number of Transformer blocks.
- `heads`: int.  
Number of heads in Multi-head Attention layer. 
- `mlp_dim`: int.  
Dimension of the MLP (FeedForward) layer. 
- `channels`: int, default `3`.  
Number of image's channels. 
- `dropout`: float between `[0, 1]`, default `0.`.  
Dropout rate. 
- `emb_dropout`: float between `[0, 1]`, default `0`.  
Embedding dropout rate.
- `pool`: string, either `cls` token pooling or `mean` pooling


## Simple ViT

<a href="https://arxiv.org/abs/2205.01580">An update</a> from some of the same authors of the original paper proposes simplifications to `ViT` that allows it to train faster and better.

Among these simplifications include 2d sinusoidal positional embedding, global average pooling (no CLS token), no dropout, batch sizes of 1024 rather than 4096, and use of RandAugment and MixUp augmentations. They also show that a simple linear at the end is not significantly worse than the original MLP head

You can use it by importing the `SimpleViT` as shown below

```python
import torch
from vit_pytorch import SimpleViT

v = SimpleViT(
    image_size = 256,
    patch_size = 32,
    num_classes = 1000,
    dim = 1024,
    depth = 6,
    heads = 16,
    mlp_dim = 2048
)

img = torch.randn(1, 3, 256, 256)

preds = v(img) # (1, 1000)
```
