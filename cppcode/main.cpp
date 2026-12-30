#include "normalize.h"
#include "vit.h"

#include <torch/torch.h>
#include <torch/cuda.h>
#include <ATen/cuda/CUDAContext.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
constexpr int64_t kImageBytes = 3 * 32 * 32;
constexpr int64_t kBatchSize = 128;
constexpr int64_t kEpochs = 10;
constexpr double kLearningRate = 3e-4;

torch::Tensor normalize_cifar_cuda(torch::Tensor raw_images) {
    TORCH_CHECK(raw_images.is_cuda(), "raw_images must be on CUDA");
    TORCH_CHECK(raw_images.scalar_type() == torch::kUInt8, "raw_images must use uint8 values");
    TORCH_CHECK(raw_images.dim() == 2 && raw_images.size(1) == kImageBytes,
                "raw_images must have shape [batch, 3072]");
    auto input = raw_images.contiguous();
    auto output = torch::empty(input.sizes(), input.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_normalize_cifar_cuda(input.data_ptr<uint8_t>(), output.data_ptr<float>(),
                                input.numel(), static_cast<void*>(stream.stream()));
    return output.view({input.size(0), 3, 32, 32});
}

struct Record {
    uint8_t label;
    std::vector<uint8_t> pixels;
};

std::vector<Record> read_records(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Could not open " + path.string() +
            ". Run: python prepare_cifar10.py");
    }
    std::vector<Record> records;
    while (true) {
        Record record;
        record.pixels.resize(kImageBytes);
        char label = 0;
        file.read(&label, 1);
        if (file.eof()) break;
        if (!file || !file.read(reinterpret_cast<char*>(record.pixels.data()), kImageBytes)) {
            throw std::runtime_error("Invalid CIFAR binary record in " + path.string());
        }
        record.label = static_cast<uint8_t>(label);
        if (record.label >= 10) throw std::runtime_error("CIFAR label must be in [0, 9]");
        records.push_back(std::move(record));
    }
    if (records.empty()) throw std::runtime_error("No CIFAR images found in " + path.string());
    return records;
}

torch::Device get_device() {
    if (torch::cuda::is_available()) return torch::Device(torch::kCUDA);
    return torch::Device(torch::kCPU);
}

torch::Tensor make_batch(const std::vector<Record>& records,
                         const std::vector<size_t>& indices,
                         size_t begin, size_t end,
                         const torch::Device& device,
                         torch::Tensor& labels,
                         bool augment,
                         std::mt19937& rng) {
    std::vector<uint8_t> image_bytes;
    std::vector<int64_t> label_values;
    image_bytes.reserve((end - begin) * kImageBytes);
    label_values.reserve(end - begin);
    for (size_t i = begin; i < end; ++i) {
        const auto& record = records[indices[i]];
        if (!augment) {
            image_bytes.insert(image_bytes.end(), record.pixels.begin(), record.pixels.end());
        } else {
            std::uniform_int_distribution<int> crop_offset(0, 8);
            std::bernoulli_distribution flip(0.5);
            const int top = crop_offset(rng);
            const int left = crop_offset(rng);
            const bool flip_horizontal = flip(rng);
            for (int channel = 0; channel < 3; ++channel) {
                for (int y = 0; y < 32; ++y) {
                    for (int x = 0; x < 32; ++x) {
                        const int padded_y = top + y;
                        const int padded_x = left + (flip_horizontal ? 31 - x : x);
                        const int source_y = padded_y - 4;
                        const int source_x = padded_x - 4;
                        uint8_t value = 0;
                        if (source_y >= 0 && source_y < 32 && source_x >= 0 && source_x < 32) {
                            value = record.pixels[channel * 32 * 32 + source_y * 32 + source_x];
                        }
                        image_bytes.push_back(value);
                    }
                }
            }
        }
        label_values.push_back(record.label);
    }
    auto raw = torch::from_blob(image_bytes.data(),
        {static_cast<int64_t>(end - begin), kImageBytes}, torch::kUInt8).clone().to(device);
    labels = torch::from_blob(label_values.data(),
        {static_cast<int64_t>(end - begin)}, torch::kInt64).clone().to(device);
    if (device.is_cuda()) return normalize_cifar_cuda(raw);

    auto images = raw.to(torch::kFloat32).div_(255.0).view({-1, 3, 32, 32});
    auto means = torch::tensor({0.4914f, 0.4822f, 0.4465f}, images.options()).view({1, 3, 1, 1});
    auto stds = torch::tensor({0.2470f, 0.2435f, 0.2616f}, images.options()).view({1, 3, 1, 1});
    return (images - means) / stds;
}

void train(const fs::path& data_dir, const fs::path& checkpoint, const torch::Device& device) {
    auto records = read_records(data_dir / "cifar10_train.bin");
    ViT model;
    model->to(device);
    torch::optim::AdamW optimizer(model->parameters(), torch::optim::AdamWOptions(kLearningRate));
    std::vector<size_t> indices(records.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 rng(std::random_device{}());

    std::cout << "Training on " << device << " with " << records.size() << " images\n";
    for (int64_t epoch = 0; epoch < kEpochs; ++epoch) {
        model->train();
        std::shuffle(indices.begin(), indices.end(), rng);
        double loss_sum = 0.0;
        size_t seen = 0;

        for (size_t begin = 0; begin < indices.size(); begin += kBatchSize) {
            const size_t end = std::min(begin + kBatchSize, indices.size());
            torch::Tensor labels;
            auto images = make_batch(records, indices, begin, end, device, labels, true, rng);
            optimizer.zero_grad();
            auto logits = model->forward(images);
            auto loss = torch::nn::functional::cross_entropy(logits, labels);
            loss.backward();
            optimizer.step();

            const auto batch_count = end - begin;
            loss_sum += loss.item<double>() * batch_count;
            seen += batch_count;
            if ((begin / kBatchSize + 1) % 100 == 0) {
                std::cout << "Epoch " << (epoch + 1) << "/" << kEpochs
                          << ", batch " << (begin / kBatchSize + 1)
                          << ", loss " << loss.item<double>() << '\n';
            }
        }
        std::cout << "Epoch " << (epoch + 1) << "/" << kEpochs
                  << " average loss: " << (loss_sum / seen) << '\n';
    }

    fs::create_directories(checkpoint.parent_path());
    torch::save(model, checkpoint.string());
    std::cout << "Saved checkpoint to " << checkpoint << '\n';
}

void test(const fs::path& data_dir, const fs::path& checkpoint, const torch::Device& device) {
    auto records = read_records(data_dir / "cifar10_test.bin");
    ViT model;
    torch::load(model, checkpoint.string(), device);
    model->to(device);
    model->eval();
    std::vector<size_t> indices(records.size());
    std::iota(indices.begin(), indices.end(), 0);

    int64_t correct = 0;
    int64_t total = 0;
    int64_t printed = 0;
    torch::NoGradGuard no_grad;
    for (size_t begin = 0; begin < indices.size(); begin += kBatchSize) {
        const size_t end = std::min(begin + kBatchSize, indices.size());
        torch::Tensor labels;
        static std::mt19937 no_augmentation_rng(0);
        auto images = make_batch(records, indices, begin, end, device, labels, false, no_augmentation_rng);
        auto predictions = model->forward(images).argmax(1);
        correct += predictions.eq(labels).sum().item<int64_t>();
        total += labels.size(0);

        const auto count = std::min<int64_t>(10 - printed, labels.size(0));
        for (int64_t i = 0; i < count; ++i) {
            std::cout << "Predicted: " << predictions[i].item<int64_t>()
                      << " | Actual: " << labels[i].item<int64_t>() << '\n';
            ++printed;
        }
    }
    std::cout << "Test accuracy: " << (100.0 * correct / total) << "% ("
              << correct << '/' << total << ")\n";
}

int main(int argc, char** argv) {
    try {
        const fs::path app_dir = CIFAR10_PROJECT_DIR;
        const fs::path data_dir = app_dir / "data";
        const fs::path checkpoint = app_dir / "vit_cifar10.pt";
        const std::string mode = argc > 1 ? argv[1] : "train";
        const auto device = get_device();
        if (mode == "train") train(data_dir, checkpoint, device);
        else if (mode == "test") test(data_dir, checkpoint, device);
        else throw std::runtime_error("Usage: cifar10_vit [train|test]");
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
