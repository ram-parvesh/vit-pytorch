#pragma once
#include <cstdint>

void launch_normalize_cifar_cuda(const uint8_t* input, float* output,
                                 int64_t count, void* stream);
