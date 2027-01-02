#pragma once

#include <cstddef>
#include <cstdint>
#include <random>

#include <neuralforge/core/precision.h>
#include <neuralforge/model/gpt.h>
#include <neuralforge/optim/adamw.h>

namespace neuralforge {

// 一个样本是一个训练窗口。每批更新一次，最后一个不足整批的窗口组也算一次更新。
struct GPTTrainingProgress {
    std::size_t epoch{};             // 已完整训练并验证的轮数
    std::size_t batch_size{};
    std::size_t seed{};              // 初始种子，供日志与默认采样使用
    std::size_t samples_per_epoch{};
    std::uint64_t data_fingerprint{};
    std::mt19937_64 shuffle{};       // 下一轮洗牌前的随机流
};

// 优化器按 model.parameter_values 的顺序绑定此模型。移动后保留绑定和矩的所有权。
template<TrainingValue T>
struct GPTCheckpoint {
    GPT<T> model;
    AdamW<T> optimizer;
    GPTTrainingProgress progress;
};

} // namespace neuralforge
