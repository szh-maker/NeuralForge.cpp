#include <neuralforge/core/device.h>

#include <cstdio>
#include <type_traits>

int main() {
    using neuralforge::BackendKind;
    using neuralforge::DeviceInfo;
    using neuralforge::DeviceKind;

    constexpr DeviceInfo cpu{};
    constexpr DeviceInfo metal{BackendKind::metal, 0};
    constexpr DeviceInfo cuda{BackendKind::cuda, 0};

    static_assert(std::is_trivially_copyable_v<DeviceInfo>);
    static_assert(noexcept(cpu.kind()));
    static_assert(cpu.backend == BackendKind::cpu && cpu.ordinal == 0);
    static_assert(cpu == DeviceInfo{BackendKind::cpu, 0});
    static_assert(cpu.kind() == DeviceKind::cpu);
    static_assert(metal.kind() == DeviceKind::gpu && cuda.kind() == DeviceKind::gpu);
    static_assert(metal != cuda);
    static_assert(cuda != DeviceInfo{BackendKind::cuda, 1});
    static_assert(DeviceInfo{BackendKind::cuda, 1}.kind() == DeviceKind::gpu);

    std::puts("Device checks passed");
}
