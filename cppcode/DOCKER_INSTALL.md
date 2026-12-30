# Docker installation and GPU inference

These commands are for Ubuntu (including Ubuntu 22.04). Install a working
NVIDIA driver on the host first; the container uses the host driver to access
the GPU.

## 1. Check or install the NVIDIA host driver

Check that Ubuntu can see and use the GPU before setting up Docker GPU access:

```bash
# This must print the NVIDIA GPU and driver information on the host.
nvidia-smi
```

If `nvidia-smi` is missing or cannot communicate with the driver, check for an
NVIDIA device and install Ubuntu's recommended driver package:

```bash
# Show NVIDIA hardware and recommended driver choices, if detected.
sudo ubuntu-drivers devices

# Install Ubuntu's recommended NVIDIA driver for the detected hardware.
sudo ubuntu-drivers autoinstall

# Reboot so the installed kernel driver can load.
sudo reboot
```

After reboot, run `nvidia-smi` again. Continue only after it succeeds. If no
NVIDIA device is listed, this machine cannot provide NVIDIA GPU inference.

## 2. Install Docker Engine

Add Docker's official apt signing key and repository, then install Docker Engine
and its Compose and Buildx plugins.

```bash
# Stop this command block as soon as any install step fails.
set -euo pipefail

# Refresh apt package information.
sudo apt update

# Install tools needed to add a signed apt repository.
sudo apt install -y ca-certificates curl

# Create the directory used for apt repository signing keys.
sudo install -m 0755 -d /etc/apt/keyrings

# Download Docker's official signing key.
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
  -o /etc/apt/keyrings/docker.asc

# Allow apt to read the key.
sudo chmod a+r /etc/apt/keyrings/docker.asc

# Add Docker's stable apt repository for this Ubuntu release and CPU architecture.
sudo tee /etc/apt/sources.list.d/docker.sources >/dev/null <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF

# Refresh apt package information to include Docker's repository.
sudo apt update

# Install Docker Engine, command-line tools, containerd, Buildx, and Compose.
sudo apt install -y docker-ce docker-ce-cli containerd.io \
  docker-buildx-plugin docker-compose-plugin

# Start Docker now and enable it to start automatically after reboot.
sudo systemctl enable --now docker

# Confirm Docker can launch a container.
sudo docker run --rm hello-world
```

To run Docker without `sudo`, add your account to the `docker` group and then
log out and back in so the group change takes effect:

```bash
# Add the current account to Docker's user group.
sudo usermod -aG docker "$USER"

# Open a shell with the updated group for the current session.
newgrp docker

# Verify Docker works without sudo.
docker run --rm hello-world
```

## 3. Install NVIDIA Container Toolkit

This connects Docker to the NVIDIA driver installed on the host.

```bash
# Stop before configuring Docker if any repository or package step fails.
set -euo pipefail

# Install tools used to add NVIDIA's apt repository.
sudo apt install -y ca-certificates curl gnupg2

# Ensure the keyring directory exists.
sudo install -m 0755 -d /usr/share/keyrings

# Download and install the NVIDIA repository signing key.
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

# Add NVIDIA's stable apt repository and tell apt which key signs it.
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# Refresh apt package information to include NVIDIA's repository.
sudo apt update

# Install the NVIDIA Container Toolkit.
sudo apt install -y nvidia-container-toolkit

# Confirm that the toolkit installed the command used to configure Docker.
command -v nvidia-ctk

# Configure Docker to use NVIDIA's container runtime.
sudo nvidia-ctk runtime configure --runtime=docker

# Restart Docker so it loads the NVIDIA runtime configuration.
sudo systemctl restart docker
```

## 4. Verify GPU access inside Docker

```bash
# Start a temporary CUDA 12.1 container, expose all NVIDIA GPUs, and run nvidia-smi.
sudo docker run --rm --gpus all \
  nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

This command must show the same GPU as the host `nvidia-smi` command. If it
fails, check the toolkit install and Docker configuration before running the
inference script.

## 5. Run CIFAR-10 inference

First train the model for the workflow you want to run. The C++ workflow needs
`cppcode/vit_cifar10.pt`; the Python workflow needs `vit_cifar10.pth` in the
repository root.

Run C++ inference from the repository root:

```bash
# Build the inference image and run the C++ test-set prediction command.
bash cppcode/docker_infer.sh
```

If your user has not been added to the Docker group, run `sudo bash
cppcode/docker_infer.sh` instead.

The script mounts the checkpoint and converted CIFAR-10 test records into the
container as read-only files. It builds the image from `cppcode/Dockerfile` and
uses the GPU through Docker's `--gpus all` option.

Run the Python Flask inference API instead:

```bash
# Build the Python API image, verify GPU access, and start the API container.
bash python_docker/run_api.sh
```

The API listens on port 8000. Upload a CIFAR-like image from another terminal:

```bash
# Send an image to the Python API and print its class prediction.
curl -X POST http://localhost:8000/predict \
  -F "file=@/path/to/image.jpg"
```

You can provide different paths for the checkpoint and test data:

```bash
# Arguments are: checkpoint path, then CIFAR-10 test binary path.
bash cppcode/docker_infer.sh /path/to/vit_cifar10.pt /path/to/cifar10_test.bin
```

## Troubleshooting

| Failure message | Meaning | What to do |
| --- | --- | --- |
| `nvidia-smi: command not found` or cannot communicate with the driver | The host NVIDIA driver is missing or not working. | Follow step 1; verify host `nvidia-smi` before continuing. |
| `sudo: nvidia-ctk: command not found` | NVIDIA Container Toolkit was not installed, or its install step failed. | Complete step 3 and confirm `command -v nvidia-ctk` prints a path. |
| `failed to discover GPU vendor from CDI` | Docker cannot find an NVIDIA GPU runtime/device. | Verify host `nvidia-smi`, finish step 3, restart Docker, then rerun the GPU check in step 4. |
| `Cannot connect to the Docker daemon` | Docker is stopped or failed to start. | Use the daemon recovery commands below. |

Do not continue to `nvidia-ctk runtime configure` if installing the toolkit
failed. The `set -euo pipefail` line in step 3 makes the shell stop at the first
failed command.

If Docker says it cannot connect to `/var/run/docker.sock`, check and start the
Docker daemon:

```bash
# Show why the Docker daemon failed, if it is not running.
sudo systemctl status docker --no-pager -l

# Clear systemd's failed-start counter, then start Docker again.
sudo systemctl reset-failed docker
sudo systemctl start docker

# Confirm the daemon is reachable.
sudo docker info
```

If `failed to discover GPU vendor from CDI` appears, first make sure host
`nvidia-smi` succeeds, then complete the NVIDIA Container Toolkit setup and the
GPU test above.

## Official installation guides

- [Docker Engine on Ubuntu](https://docs.docker.com/engine/install/ubuntu/)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
