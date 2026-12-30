# CIFAR-10 ViT in C++ and CUDA

This folder contains a LibTorch C++ implementation of the CIFAR-10 ViT training
and test workflow. The model and optimizer run on CUDA when the installed
LibTorch build has CUDA support. `normalize.cu` provides the CUDA image
normalization kernel. The checkpoint is saved as `vit_cifar10.pt` in this folder.

The data converter uses the CIFAR-10 data already stored in the repository's
`data/` folder and writes one label byte followed by 3,072 channel-first image
bytes per record.

## Build

### Required versions

The versions below match the Python environment in this repository and are a
known-compatible setup for the C++/CUDA sources:

| Component | Version |
| --- | --- |
| Python, for `prepare_cifar10.py` | 3.8 or newer |
| PyTorch / LibTorch | 2.4.1 with CUDA 12.1 (`2.4.1+cu121`) |
| torchvision, for the data converter | 0.19.1 with CUDA 12.1 (`0.19.1+cu121`) |
| CUDA Toolkit (`nvcc`) | 12.1 |
| CMake | 3.18 or newer |
| Host C++ compiler | GCC 11 on Ubuntu 22.04 |
| C++ language standard | C++17 for C++; C++14 for the CUDA kernel |

Install PyTorch and torchvision in the Python environment used for conversion.
The installed PyTorch wheel also provides the LibTorch CMake package and shared
libraries used by this project:

```bash
python -m pip install torch==2.4.1 torchvision==0.19.1 \
  --index-url https://download.pytorch.org/whl/cu121
```

Make sure `nvcc --version` reports CUDA 12.1 and that `torch.version.cuda`
prints `12.1`. The CUDA Toolkit used to compile the `.cu` file should match the
CUDA version used to build PyTorch. CUDA 11.5 with GCC 11 is not a supported
combination and can fail in GCC's `std::function` header. CUDA 12.1 supports the
GCC 11 host compiler on Ubuntu 22.04. See the [PyTorch 2.4.1 install matrix](https://docs.pytorch.org/get-started/previous-versions/)
and [NVIDIA CUDA 12.1 Linux installation guide](https://docs.nvidia.com/cuda/archive/12.1.0/cuda-installation-guide-linux/index.html).

### Check dependencies

Run these commands in the same activated Python environment you will use to
build and convert the dataset:

```bash
python --version
python -c "import torch, torchvision; print('PyTorch:', torch.__version__); print('torchvision:', torchvision.__version__); print('PyTorch CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('LibTorch CMake:', torch.utils.cmake_prefix_path)"
nvcc --version
cmake --version
g++ --version
```

Expected key values are PyTorch `2.4.1+cu121`, torchvision `0.19.1+cu121`,
PyTorch CUDA `12.1`, and `nvcc` release `12.1`. `torch.cuda.is_available()` may
be `False` on a machine without a usable NVIDIA GPU/driver, but the CUDA
toolkit is still needed to compile `normalize.cu`.

### Configure and build

From the repository root, activate the Python environment containing the
versions above, then run:

```bash
python prepare_cifar10.py
cmake -S cppcode -B cppcode/build \
  -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build cppcode/build --config Release -j2
```

The CUDA-enabled LibTorch build is required for GPU training. The program falls
back to CPU if CUDA is unavailable at runtime.

## Train and test

To train with the Bash helper (after building), run this from the repository
root. It converts the CIFAR-10 data first if the binary files are missing:

```bash
bash cppcode/train.sh
```

Or run the executable directly:

```bash
./cppcode/build/cifar10_vit train
./cppcode/build/cifar10_vit test
```

Training runs for 10 epochs and saves `vit_cifar10.pt`. Testing loads that
checkpoint, prints ten predicted and actual CIFAR-10 numeric labels, and reports
accuracy over the test split. Numeric labels use CIFAR-10 order: airplane,
automobile, bird, cat, deer, dog, frog, horse, ship, truck.

The C++ checkpoint is a LibTorch checkpoint and is separate from the Python
`vit_cifar10.pth` state dictionary.

## Docker inference

For commented Docker Engine and NVIDIA Container Toolkit installation
commands, GPU verification, and inference steps, see
[DOCKER_INSTALL.md](DOCKER_INSTALL.md).

After training has created `cppcode/vit_cifar10.pt`, run this from the
repository root. The script builds the image and runs the test split using the
GPU. If the converted test data is missing, it creates it first with the active
Python environment.

```bash
bash cppcode/docker_infer.sh
```

You can pass alternate checkpoint and test-data paths:

```bash
bash cppcode/docker_infer.sh /path/to/vit_cifar10.pt /path/to/cifar10_test.bin
```

The host needs Docker, an NVIDIA driver, and NVIDIA Container Toolkit so Docker
can pass the GPU through with `--gpus all`. The launcher checks CUDA inside the
container and exits if the GPU is unavailable. The image uses the official
`pytorch/pytorch:2.4.1-cuda12.1-cudnn9` build and runtime images.

### What the inference script does

`docker_infer.sh` resolves paths relative to itself, so it can be launched from
the repository root or another directory. It checks that the C++ checkpoint is
present, creates the CIFAR-10 binary test file if needed, builds the Docker
image, then starts the executable with `test` mode. The `-v ...:ro` options
mount the host checkpoint and test data into the container as read-only files;
`--rm` removes the temporary container after inference, and `--gpus all` gives
the container access to the host NVIDIA GPU. The Dockerfile uses one CUDA
development image to compile, then copies the executable into a smaller runtime
image that contains LibTorch and CUDA shared libraries.
