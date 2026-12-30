#include "vit.h"

#include <cmath>

TransformerBlockImpl::TransformerBlockImpl(int64_t dim, int64_t heads,
                                           int64_t mlp_dim, double dropout)
    : dim_(dim), heads_(heads), head_dim_(64), dropout_(dropout) {
    norm1 = register_module("norm1", torch::nn::LayerNorm(torch::nn::LayerNormOptions({dim})));
    norm2 = register_module("norm2", torch::nn::LayerNorm(torch::nn::LayerNormOptions({dim})));
    qkv = register_module(
        "qkv", torch::nn::Linear(
            torch::nn::LinearOptions(dim, 3 * heads * head_dim_).bias(false)));
    attention_out = register_module("attention_out", torch::nn::Linear(heads * head_dim_, dim));
    mlp1 = register_module("mlp1", torch::nn::Linear(dim, mlp_dim));
    mlp2 = register_module("mlp2", torch::nn::Linear(mlp_dim, dim));
}

torch::Tensor TransformerBlockImpl::forward(torch::Tensor x) {
    const auto batch = x.size(0);
    const auto tokens = x.size(1);
    auto qkv_values = qkv(norm1(x))
        .view({batch, tokens, 3, heads_, head_dim_})
        .permute({2, 0, 3, 1, 4});
    auto q = qkv_values[0];
    auto k = qkv_values[1];
    auto v = qkv_values[2];

    auto scores = torch::matmul(q, k.transpose(-2, -1)) / std::sqrt(static_cast<double>(head_dim_));
    auto attention = torch::softmax(scores, -1);
    attention = torch::dropout(attention, dropout_, is_training());
    auto attended = torch::matmul(attention, v)
        .transpose(1, 2)
        .contiguous()
        .view({batch, tokens, heads_ * head_dim_});
    x = x + torch::dropout(attention_out(attended), dropout_, is_training());

    auto hidden = torch::gelu(mlp1(norm2(x)));
    hidden = torch::dropout(hidden, dropout_, is_training());
    hidden = mlp2(hidden);
    return x + torch::dropout(hidden, dropout_, is_training());
}

ViTImpl::ViTImpl(int64_t image_size, int64_t patch_size, int64_t num_classes,
                 int64_t dim, int64_t depth, int64_t heads, int64_t mlp_dim,
                 double dropout)
    : image_size_(image_size), patch_size_(patch_size),
      num_patches_((image_size / patch_size) * (image_size / patch_size)),
      dropout_(dropout) {
    TORCH_CHECK(image_size % patch_size == 0, "image size must be divisible by patch size");
    patch_embedding = register_module(
        "patch_embedding",
        torch::nn::Conv2d(torch::nn::Conv2dOptions(3, dim, patch_size).stride(patch_size)));
    blocks = register_module("blocks", torch::nn::ModuleList());
    for (int64_t i = 0; i < depth; ++i) {
        blocks->push_back(TransformerBlock(dim, heads, mlp_dim, dropout));
    }
    head_norm = register_module("head_norm", torch::nn::LayerNorm(torch::nn::LayerNormOptions({dim})));
    classifier = register_module("classifier", torch::nn::Linear(dim, num_classes));

    cls_token = register_parameter("cls_token", torch::empty({1, 1, dim}));
    position_embedding = register_parameter("position_embedding", torch::empty({1, num_patches_ + 1, dim}));
    torch::nn::init::normal_(cls_token, 0.0, 1.0);
    torch::nn::init::normal_(position_embedding, 0.0, 1.0);
}

torch::Tensor ViTImpl::forward(torch::Tensor images) {
    TORCH_CHECK(images.size(2) == image_size_ && images.size(3) == image_size_,
                "input images must be ", image_size_, "x", image_size_);
    auto x = patch_embedding(images).flatten(2).transpose(1, 2);
    auto cls = cls_token.expand({images.size(0), 1, cls_token.size(2)});
    x = torch::cat({cls, x}, 1) + position_embedding;
    x = torch::dropout(x, dropout_, is_training());
    for (const auto& block : *blocks) {
        x = block->as<TransformerBlockImpl>()->forward(x);
    }
    return classifier(head_norm(x.select(1, 0)));
}
