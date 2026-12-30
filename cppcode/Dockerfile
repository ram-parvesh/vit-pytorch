# Builder image: PyTorch/LibTorch plus CUDA compiler and development libraries.
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel AS build

# Install the native build tools needed for the C++ and CUDA sources.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

# Keep source, built binary, checkpoint mount, and data mount under one path.
WORKDIR /app/cppcode
# Copy this Docker build context (the cppcode directory) into the image.
COPY . /app/cppcode

# Configure against the LibTorch bundled with this PyTorch image, then compile.
RUN cmake -S /app/cppcode -B /app/cppcode/build \
      -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')" \
    && cmake --build /app/cppcode/build --config Release -j2

# Runtime image: keeps CUDA and LibTorch runtime libraries, drops build tools.
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

WORKDIR /app/cppcode
# Copy only the compiled inference executable from the build stage.
COPY --from=build /app/cppcode/build/cifar10_vit /app/cppcode/build/cifar10_vit
# Create mount destinations; the host checkpoint and test data replace them.
RUN mkdir -p /app/cppcode/data \
    && touch /app/cppcode/vit_cifar10.pt /app/cppcode/data/cifar10_test.bin

# Run the C++ ViT executable; default to its test/inference mode.
ENTRYPOINT ["/app/cppcode/build/cifar10_vit"]
CMD ["test"]
