#pragma once

#include <torch/torch.h>

struct TransformerBlockImpl : torch::nn::Module {
    explicit TransformerBlockImpl(int64_t dim = 256, int64_t heads = 8,
                                  int64_t mlp_dim = 512, double dropout = 0.1);
    torch::Tensor forward(torch::Tensor x);

    int64_t dim_;
    int64_t heads_;
    int64_t head_dim_;
    double dropout_;
    torch::nn::LayerNorm norm1{nullptr}, norm2{nullptr};
    torch::nn::Linear qkv{nullptr}, attention_out{nullptr};
    torch::nn::Linear mlp1{nullptr}, mlp2{nullptr};
};
TORCH_MODULE(TransformerBlock);

struct ViTImpl : torch::nn::Module {
    ViTImpl(int64_t image_size = 32, int64_t patch_size = 4,
            int64_t num_classes = 10, int64_t dim = 256,
            int64_t depth = 4, int64_t heads = 8, int64_t mlp_dim = 512,
            double dropout = 0.1);
    torch::Tensor forward(torch::Tensor images);

    int64_t image_size_;
    int64_t patch_size_;
    int64_t num_patches_;
    double dropout_;
    torch::nn::Conv2d patch_embedding{nullptr};
    torch::nn::LayerNorm head_norm{nullptr};
    torch::nn::Linear classifier{nullptr};
    torch::nn::ModuleList blocks;
    torch::Tensor cls_token;
    torch::Tensor position_embedding;
};
TORCH_MODULE(ViT);
