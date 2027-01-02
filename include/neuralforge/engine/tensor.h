#pragma once

#include <cassert>
#include <utility>

#include <neuralforge/core/context.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/storage.h>

namespace neuralforge {

namespace detail {
template<typename Derived, DeviceContext Context>
class EngineBase;
} // namespace detail

// 副本共享存储，各自持有布局。
template<typename T>
class Tensor {
public:
    Tensor(const Tensor&) = default;
    Tensor(Tensor&&) noexcept = default;
    Tensor& operator=(Tensor other) noexcept;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] DeviceInfo device() const noexcept;
    [[nodiscard]] const TensorLayout& layout() const & noexcept;

    // 禁止从即将销毁的临时 Tensor 取得布局引用
    const TensorLayout& layout() const && = delete;

    void swap(Tensor& other) noexcept;

private:
    template<typename Derived, DeviceContext Context>
    friend class detail::EngineBase;
    friend class detail::TensorInterval;

    // EngineBase 先校验存储与布局，再绑定张量。
    Tensor(Storage<T> storage, TensorLayout layout) noexcept;
    Storage<T> storage_;
    TensorLayout layout_;
};

template<typename T>
Tensor<T>::Tensor(Storage<T> storage, TensorLayout layout) noexcept
    : storage_(std::move(storage)), layout_(std::move(layout)) {}

template<typename T>
Tensor<T>& Tensor<T>::operator=(Tensor<T> other) noexcept {
    swap(other);
    return *this;
}

template<typename T>
bool Tensor<T>::valid() const noexcept {
    return storage_.valid();
}

template<typename T>
DeviceInfo Tensor<T>::device() const noexcept {
    return storage_.device();
}

template<typename T>
const TensorLayout& Tensor<T>::layout() const & noexcept {
    assert(valid());
    return layout_;
}

template<typename T>
void Tensor<T>::swap(Tensor<T>& other) noexcept {
    storage_.swap(other.storage_);
    layout_.swap(other.layout_);
}

template<typename T>
void swap(Tensor<T>& lhs, Tensor<T>& rhs) noexcept {
    lhs.swap(rhs);
}

}
