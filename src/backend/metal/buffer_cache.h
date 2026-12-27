#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <utility>

namespace neuralforge::detail::metal {

// 使用期间由一个命令批次独占。共享引用只能判断张量是否存活，不能判断 GPU 是否已完成访问。
template<typename Buffer>
class BufferCache {
public:
    [[nodiscard]] std::shared_ptr<Buffer> acquire(std::size_t bytes) noexcept;
    void remember(const std::shared_ptr<Buffer>& buffer, std::size_t bytes, std::size_t limit = 32 * 1024 * 1024, std::size_t slots = 64) noexcept;
    void completed() noexcept;
    void prepare() noexcept;

private:
    struct Entry {
        std::shared_ptr<Buffer> buffer;
        std::size_t bytes;
        bool ready;
    };

    void remove(std::size_t index) noexcept;

    std::array<Entry, 64> entries_{};
    std::size_t count_ = 0;
    std::size_t bytes_ = 0;
};

template<typename Buffer>
std::shared_ptr<Buffer> BufferCache<Buffer>::acquire(std::size_t bytes) noexcept {
    for (std::size_t i = 0; i < count_; ++i) {
        auto& entry = entries_[i];
        if (entry.ready && entry.bytes == bytes) {
            entry.ready = false;
            return entry.buffer;
        }
    }
    return {};
}

template<typename Buffer>
void BufferCache<Buffer>::remove(std::size_t index) noexcept {
    bytes_ -= entries_[index].bytes;
    --count_;
    if (index != count_) {
        entries_[index] = std::move(entries_[count_]);
    }
    entries_[count_] = {};
}

template<typename Buffer>
void BufferCache<Buffer>::remember(const std::shared_ptr<Buffer>& buffer, std::size_t bytes, std::size_t limit, std::size_t slots) noexcept {
    if (bytes > limit || !buffer || slots == 0) {
        return;
    }
    // 形状变化时为新尺寸腾出空间。只淘汰已经空闲的条目。
    while (count_ >= std::min(slots, entries_.size()) || bytes_ > limit - bytes) {
        std::size_t i = 0;
        while (i < count_ && !entries_[i].ready) {
            ++i;
        }
        if (i == count_) {
            return;
        }
        remove(i);
    }
    entries_[count_++] = {buffer, bytes, false};
    bytes_ += bytes;
}

template<typename Buffer>
void BufferCache<Buffer>::completed() noexcept {
    // 仅在等待成功后调用。外部张量和视图均通过同一个分配持有缓冲区。
    for (std::size_t i = 0; i < count_; ++i) {
        auto& entry = entries_[i];
        entry.ready = entry.buffer.use_count() == 1;
    }
}

template<typename Buffer>
void BufferCache<Buffer>::prepare() noexcept {
    // 上一批输出可能在同步后才释放。仍有外部持有者的资源退出缓存，避免跟踪后续跨批读取。
    for (std::size_t i = count_; i > 0; --i) {
        auto& entry = entries_[i - 1];
        if (entry.buffer.use_count() == 1) {
            entry.ready = true;
        } else {
            remove(i - 1);
        }
    }
}

} // namespace neuralforge::detail::metal
