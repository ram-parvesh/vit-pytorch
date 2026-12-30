# Use the same CUDA-enabled PyTorch version as the Python project.
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

# Keep the application and bundled checkpoint together inside the image.
WORKDIR /app

# Install Flask API serving and the ViT dependency.
RUN pip install --no-cache-dir \
    einops==0.8.1 \
    Flask==3.0.3 \
    gunicorn==23.0.0

# Copy only the inference code and model needed at runtime.
COPY api.py test.py ./
COPY vit_pytorch ./vit_pytorch
COPY vit_cifar10.pth ./vit_cifar10.pth

# Make startup fail if Kubernetes does not provide a GPU.
ENV REQUIRE_CUDA=1

# Document the API's listening port.
EXPOSE 8000

# Run Flask through Gunicorn on all container network interfaces.
CMD ["python", "-m", "gunicorn.app.wsgiapp", "--bind", "0.0.0.0:8000", "api:app"]
