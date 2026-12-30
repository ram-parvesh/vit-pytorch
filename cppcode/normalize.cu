#include "normalize.h"

#include <cuda.h>
#include <cuda_runtime.h>

namespace {
constexpr int kImageBytes = 3 * 32 * 32;
__global__ void normalize_kernel(const uint8_t* input, float* output, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int64_t pixel_index = i % kImageBytes;
    const int channel = static_cast<int>(pixel_index / (32 * 32));
    const float value = static_cast<float>(input[i]) / 255.0f;
    const float mean = channel == 0 ? 0.4914f : (channel == 1 ? 0.4822f : 0.4465f);
    const float std = channel == 0 ? 0.2470f : (channel == 1 ? 0.2435f : 0.2616f);
    output[i] = (value - mean) / std;
}
}  // namespace

void launch_normalize_cifar_cuda(const uint8_t* input, float* output,
                                int64_t count, void* stream_ptr) {
    constexpr int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    normalize_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream_ptr)>>>(input, output, count);
}
