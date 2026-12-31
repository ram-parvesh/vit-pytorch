# CUDA-enabled PyTorch image matching the repository's Python environment.
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV PYTHONUNBUFFERED=1
WORKDIR /workspace

# Install the extra packages imported by train.py, test.py, and vit.py.
RUN pip install --no-cache-dir \
    accelerate==1.0.1 \
    av==12.3.0 \
    einops==0.8.1 \
    Flask==3.0.3 \
    gunicorn==23.0.0 \
    requests==2.32.3

# Source code and outputs are bind-mounted from the host at runtime.
ENTRYPOINT ["python"]
