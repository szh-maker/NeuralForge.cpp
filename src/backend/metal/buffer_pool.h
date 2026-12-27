#pragma once

#include <cstddef>
#include <mutex>
#include <new>
#include <vector>

#include "buffer_cache.h"

namespace neuralforge::detail::metal {

// 每个 Metal 上下文只保留上一批的缓存。锁仅保护批次交接，不覆盖编码、分配或 GPU 等待。
template<typename Buffer>
class BufferPool {
public:
    using Caches = std::vector<BufferCache<Buffer>>;

    [[nodiscard]] Caches begin(std::size_t groups, bool reuse) noexcept;
    void end(Caches caches = {}) noexcept;
    void clear() noexcept;

private:
    std::mutex mutex_;
    std::size_t active_ = 0;
    Caches idle_;
};

template<typename Buffer>
BufferPool<Buffer>::Caches BufferPool<Buffer>::begin(std::size_t groups, bool reuse) noexcept {
    Caches caches;
    {
        const std::lock_guard lock(mutex_);
        // 有并行批次时，旧输出可能仍被另一批的命令读取。只在上下文没有活动批次时接收缓存。
        if (active_++ == 0) {
            caches.swap(idle_);
            if (reuse && caches.size() == groups) {
                // 在放行下一批前检查所有权，避免它编码旧输出后释放最后一个张量引用。
                for (auto& cache : caches) {
                    cache.prepare();
                }
                return caches;
            }
        }
    }
    caches.clear();
    if (groups > caches.max_size()) {
        return {};
    }
    try {
        caches.resize(groups);
    } catch (const std::bad_alloc&) {
        // 缓存是可选优化，元数据分配失败时本批仍可正常使用设备内存。
        return {};
    }
    return caches;
}

template<typename Buffer>
void BufferPool<Buffer>::end(Caches caches) noexcept {
    const std::lock_guard lock(mutex_);
    if (--active_ == 0) {
        idle_.swap(caches);
    }
}

template<typename Buffer>
void BufferPool<Buffer>::clear() noexcept {
    Caches discarded;
    const std::lock_guard lock(mutex_);
    discarded.swap(idle_);
}

} // namespace neuralforge::detail::metal
