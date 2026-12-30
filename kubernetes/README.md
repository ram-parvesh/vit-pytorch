# Kubernetes GPU inference

This folder deploys the Python Flask API from `api.py` to Kubernetes. The model
checkpoint is bundled into the inference image, and the pod requests one NVIDIA
GPU. The commands below use Minikube for a local Ubuntu cluster.

> GPU setup requires a working NVIDIA host driver and NVIDIA Container Toolkit.
> Verify the host first with `nvidia-smi`. If it fails, GPU inference cannot run
> in Docker or Kubernetes yet. See [DOCKER_INSTALL.md](../cppcode/DOCKER_INSTALL.md)
> for Docker and NVIDIA Container Toolkit setup.

## 1. Install `kubectl` and Minikube

```bash
# Download the latest stable kubectl client for 64-bit x86 Linux.
curl -LO "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"

# Install kubectl in the system executable directory.
sudo install -o root -g root -m 0755 kubectl /usr/local/bin/kubectl

# Remove the downloaded copy after installation.
rm kubectl

# Download the latest stable Minikube binary for 64-bit x86 Linux.
curl -LO https://storage.googleapis.com/minikube/releases/latest/minikube-linux-amd64

# Install Minikube in the system executable directory.
sudo install minikube-linux-amd64 /usr/local/bin/minikube

# Remove the downloaded copy after installation.
rm minikube-linux-amd64

# Confirm both command-line tools are installed.
kubectl version --client
minikube version
```

Minikube's Docker GPU support needs Minikube 1.32.0 or newer. Docker must also
be installed and usable by your account. If Docker needs `sudo`, fix the Docker
group access or prefix the Docker commands below with `sudo`.

## 2. Start a local cluster with NVIDIA GPU support

```bash
# Start a single-node Kubernetes cluster using Docker and expose host GPUs.
minikube start --driver=docker --container-runtime=docker --gpus all

# Check that the Kubernetes node is ready.
kubectl get nodes

# Install NVIDIA's Kubernetes device plugin so pods can request nvidia.com/gpu.
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.17.1/deployments/static/nvidia-device-plugin.yml

# Wait briefly, then confirm the node advertises its GPU resource.
kubectl get nodes -o custom-columns='NODE:.metadata.name,GPUS:.status.allocatable.nvidia\.com/gpu'
```

The last command should show a GPU count. If it shows `<none>` or zero, stop
here and resolve the host driver, Docker GPU runtime, and device-plugin setup.

## 3. Build and load the inference image

Train the Python model first so `vit_cifar10.pth` exists in the repository
root. Then run these commands from the repository root:

```bash
# Build an inference image containing api.py, ViT code, and the checkpoint.
docker build -f kubernetes/Dockerfile -t vit-inference:local .

# Make the locally built image available to Minikube's Kubernetes node.
minikube image load vit-inference:local
```

For a remote Kubernetes cluster, push the image to a registry the cluster can
access, then change `image` and `imagePullPolicy` in `inference.yaml`.

## 4. Deploy the API

```bash
# Create the model API Deployment and its internal Service.
kubectl apply -f kubernetes/inference.yaml

# Watch until the model-serving pod reports Ready.
kubectl get pods -w
```

The pod requests one GPU in `inference.yaml`. Its readiness check waits for the
Flask `/health` endpoint. Because the image sets `REQUIRE_CUDA=1`, the container
exits if PyTorch cannot use CUDA.

## Load balancing across replicas

The `cifar10-vit-api` Kubernetes Service is the load balancer: it routes
requests to ready pods selected by the `app: cifar10-vit-api` label. The default
deployment has one replica. Scale it to two with:

```bash
# Run two API pods; each pod requests one NVIDIA GPU.
kubectl scale deployment/cifar10-vit-api --replicas=2

# Wait for the new replicas to become ready.
kubectl rollout status deployment/cifar10-vit-api

# Check which pods are ready and where they are running.
kubectl get pods -l app=cifar10-vit-api -o wide

# Check the ready pod addresses currently behind the Service.
kubectl get endpointslice \
  -l kubernetes.io/service-name=cifar10-vit-api
```

Each replica loads its own model and requests `nvidia.com/gpu: 1`, so two
replicas need two allocatable GPUs. With one GPU, keep one replica; the API's
four Gunicorn threads and serialized model access handle concurrent requests on
that GPU. Scale back down with:

```bash
# Return to one GPU-backed API pod.
kubectl scale deployment/cifar10-vit-api --replicas=1
```

The Service remains the single address clients use. For local access, forward
the Service port as described in the inference steps above; Kubernetes routes
each request to one of its ready replica endpoints.

## 5. Send an image for inference

Open a second terminal and forward local port 8000 to the Kubernetes Service:

```bash
# Forward localhost:8000 to the API Service inside the cluster.
kubectl port-forward service/cifar10-vit-api 8000:8000
```

In another terminal, check the API and upload an image. Replace the example
path with an image on your Ubuntu host:

```bash
# Confirm the service reports the device used by the API.
curl http://localhost:8000/health

# Send an image in the multipart field named "file".
curl -X POST http://localhost:8000/predict \
  -F "file=@/path/to/image.jpg"
```

The prediction response includes a CIFAR-10 class index, class name, and
confidence.

## 6. Inspect logs or remove the deployment

```bash
# View API startup messages and inference server logs.
kubectl logs deployment/cifar10-vit-api

# Check the pod's status and scheduled node.
kubectl describe pod -l app=cifar10-vit-api

# Remove the Service and Deployment when finished.
kubectl delete -f kubernetes/inference.yaml

# Stop the local Minikube cluster without deleting it.
minikube stop
```

## Official references

- [Minikube installation](https://minikube.sigs.k8s.io/docs/start/)
- [Minikube NVIDIA GPU setup](https://minikube.sigs.k8s.io/docs/tutorials/nvidia/)
- [Install kubectl on Linux](https://kubernetes.io/docs/tasks/tools/install-kubectl-linux/)
- [NVIDIA Kubernetes device plugin](https://github.com/NVIDIA/k8s-device-plugin)
