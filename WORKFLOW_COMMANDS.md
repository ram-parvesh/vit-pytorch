# Project command guide

Run project commands from the repository root unless a step says otherwise.
Docker GPU commands require a working NVIDIA host driver and NVIDIA Container
Toolkit. Detailed setup notes are in [cppcode/DOCKER_INSTALL.md](cppcode/DOCKER_INSTALL.md),
[python_docker/README.md](python_docker/README.md), and
[kubernetes/README.md](kubernetes/README.md).

## 1. Check NVIDIA GPU on Ubuntu

```bash
# Confirm the host driver can see the GPU before configuring Docker or Kubernetes.
nvidia-smi
```

If the command is missing or the driver cannot communicate, install Ubuntu's
recommended driver and reboot, then check `nvidia-smi` again:

```bash
# Show the recommended NVIDIA driver for detected hardware.
sudo ubuntu-drivers devices

# Install Ubuntu's recommended NVIDIA driver.
sudo ubuntu-drivers autoinstall

# Reboot so the kernel driver can load.
sudo reboot
```

## 2. Install Docker Engine

```bash
# Refresh package information and install repository tools.
sudo apt update
sudo apt install -y ca-certificates curl

# Add Docker's official signing key.
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
  -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

# Add Docker's stable apt repository for this Ubuntu release and architecture.
sudo tee /etc/apt/sources.list.d/docker.sources >/dev/null <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF

# Install and start Docker Engine with its CLI and plugins.
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io \
  docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker

# Verify Docker works.
sudo docker run --rm hello-world
```

To run Docker commands without `sudo`, add your account to the Docker group,
then log out and back in (or run `newgrp docker`):

```bash
# Allow this account to connect to the Docker daemon.
sudo usermod -aG docker "$USER"
newgrp docker

# Verify access in the updated shell.
docker ps
```

## 3. Install NVIDIA Container Toolkit

Run this only after host `nvidia-smi` succeeds:

```bash
# Install tools needed to register NVIDIA's package repository.
sudo apt install -y ca-certificates curl gnupg2
sudo install -m 0755 -d /usr/share/keyrings

# Add NVIDIA's signing key and stable package repository.
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# Install the toolkit, configure Docker, and restart the daemon.
sudo apt update
sudo apt install -y nvidia-container-toolkit
command -v nvidia-ctk
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Verify GPU passthrough to a temporary container.
sudo docker run --rm --gpus all \
  nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

## 4. Python training and test

Build the Python image:

```bash
# Build the image with PyTorch, torchvision, Accelerate, and einops.
docker build -f python_docker/Dockerfile \
  -t vit-python:2.4.1-cu121 python_docker
```

Run training and test. The bind mount keeps `data/` and `vit_cifar10.pth` on
the host repository:

```bash
# Train with GPU access; CIFAR-10 downloads into the mounted data/ directory.
docker run --rm --gpus all \
  -v "$PWD:/workspace" -w /workspace \
  vit-python:2.4.1-cu121 train.py

# Evaluate the saved Python checkpoint on the CIFAR-10 test split.
docker run --rm --gpus all \
  -v "$PWD:/workspace" -w /workspace \
  vit-python:2.4.1-cu121 test.py
```

## 5. Run Python Flask inference API

Train first so `vit_cifar10.pth` exists, then start the API:

```bash
# Build the API image, check GPU passthrough, and serve port 8000.
bash python_docker/run_api.sh
```

In another terminal, check health and upload a local image:

```bash
# Confirm the API device and readiness.
curl http://localhost:8000/health

# Send an image as multipart form data.
curl -X POST http://localhost:8000/predict \
  -F "file=@/absolute/path/to/image.jpg"

# Measure complete client round-trip time for one inference request.
bash python_docker/measure_inference.sh /absolute/path/to/image.jpg
```

The JSON response includes class prediction, UTC inference timestamp, model
inference time, queue wait, and server processing time. The measure script
prints end-to-end client round-trip time.

## 6. Inspect or copy files in Docker

```bash
# List active containers and copy the ID from the output.
docker ps

# Open a shell in a running container; replace <container> with its ID/name.
docker exec -it <container> bash

# Copy a host checkpoint into a running or stopped container that still exists.
docker cp ./vit_cifar10.pth <container>:/workspace/vit_cifar10.pth

# Copy a file from a container back to the host.
docker cp <container>:/workspace/vit_cifar10.pth ./vit_cifar10.pth
```

For ongoing access, use a bind mount such as `-v "$PWD:/workspace"` instead
of copying. Containers started with `--rm` are deleted when they exit.

## 7. C++/CUDA build and inference

Use a CUDA Toolkit that matches the CUDA version used by LibTorch. The Python
environment used in this project has PyTorch `2.4.1+cu121`; a local `nvcc`
11.5 installation is not a match. See [cppcode/README.md](cppcode/README.md)
for dependency details.

```bash
# Convert CIFAR-10 Python data into the binary format read by the C++ program.
python cppcode/prepare_cifar10.py

# Configure CMake using the LibTorch CMake package from the active Python env.
cmake -S cppcode -B cppcode/build \
  -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"

# Compile the C++ and CUDA inference/training executable.
cmake --build cppcode/build --config Release -j2

# Train and save cppcode/vit_cifar10.pt.
./cppcode/build/cifar10_vit train

# Run C++ test-set inference.
./cppcode/build/cifar10_vit test
```

## 8. Kubernetes GPU inference with Minikube

Install `kubectl` and Minikube, then start a GPU-enabled local cluster. The
host Docker and NVIDIA setup from steps 1–3 must already work.

```bash
# Download and install kubectl for 64-bit x86 Linux.
curl -LO "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"
sudo install -o root -g root -m 0755 kubectl /usr/local/bin/kubectl
rm kubectl

# Download and install the latest stable Minikube binary.
curl -LO https://storage.googleapis.com/minikube/releases/latest/minikube-linux-amd64
sudo install minikube-linux-amd64 /usr/local/bin/minikube
rm minikube-linux-amd64

# Start Minikube using Docker and pass through host NVIDIA GPUs.
minikube start --driver=docker --container-runtime=docker --gpus all

# Install the NVIDIA Kubernetes device plugin.
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.17.1/deployments/static/nvidia-device-plugin.yml

# Confirm the Kubernetes node advertises its GPU resource.
kubectl get nodes -o custom-columns='NODE:.metadata.name,GPUS:.status.allocatable.nvidia\.com/gpu'
```

After Python training creates `vit_cifar10.pth`, build and deploy the API image:

```bash
# Build the Python API image with its model checkpoint bundled inside.
docker build -f kubernetes/Dockerfile -t vit-inference:local .

# Load the image into the local Minikube node.
minikube image load vit-inference:local

# Apply the API Deployment and load-balancing Service.
kubectl apply -f kubernetes/inference.yaml

# Wait for the pod to become ready.
kubectl get pods -w
```

Forward the Service and send an image:

```bash
# Expose the in-cluster Service on localhost:8000.
kubectl port-forward service/cifar10-vit-api 8000:8000

# In another terminal, send an inference request.
curl -X POST http://localhost:8000/predict \
  -F "file=@/absolute/path/to/image.jpg"
```

Scale the Service's backends only when there is one GPU available per replica:

```bash
# Two replicas need two allocatable GPUs because each pod requests one GPU.
kubectl scale deployment/cifar10-vit-api --replicas=2

# Check pod readiness and Service endpoints.
kubectl get pods -l app=cifar10-vit-api -o wide
kubectl get endpointslice -l kubernetes.io/service-name=cifar10-vit-api

# Remove the deployment and stop Minikube when finished.
kubectl delete -f kubernetes/inference.yaml
minikube stop
```

## Troubleshooting quick checks

```bash
# Host GPU visibility (must work before Docker GPU passthrough).
nvidia-smi

# Docker daemon status and access.
sudo systemctl status docker --no-pager -l
sudo docker info

# NVIDIA Container Toolkit command availability.
command -v nvidia-ctk

# Docker GPU visibility.
sudo docker run --rm --gpus all \
  nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

If `nvidia-ctk` is missing, install the NVIDIA Container Toolkit. If Docker
reports permission denied on `/var/run/docker.sock`, run Docker with `sudo` or
add your user to the Docker group and re-login. If CDI reports no known GPU
vendor, fix host `nvidia-smi` first, then configure the NVIDIA toolkit.
