// 模拟仅调用业务库的入口。这里不能包含 GPU 头文件，否则会直接引用适配器。
namespace gpu_engine_test {
bool metal_linked() noexcept;
}

int main() {
#ifdef NEURALFORGE_WITH_METAL
    constexpr bool expected = true;
#else
    constexpr bool expected = false;
#endif
    return gpu_engine_test::metal_linked() == expected ? 0 : 1;
}
