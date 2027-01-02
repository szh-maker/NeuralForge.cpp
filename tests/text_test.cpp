#include <neuralforge/io/text.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ios>
#include <random>
#include <string>
#include <string_view>
#include <system_error>

#include <neuralforge/engine/engine_result.h>

namespace {

namespace fs = std::filesystem;

struct RemoveDirectory {
    const fs::path& path;

    ~RemoveDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

bool round_trip(const fs::path& path, std::string_view bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.close();
    const auto text = neuralforge::read_text(path);
    return out && text && *text == bytes;
}

bool rejected(const fs::path& path) {
    const auto result = neuralforge::read_text(path);
    return !result && result.error().code == neuralforge::EngineErrorCode::io_error;
}

} // namespace

int main() {
    using namespace std::string_view_literals;
    const auto directory = fs::temp_directory_path() / ("neuralforge_text_" + std::to_string(std::random_device{}()));
    if (!fs::create_directory(directory)) {
        std::fputs("Cannot create test directory\n", stderr);
        return EXIT_FAILURE;
    }
    const RemoveDirectory cleanup{directory};
    const auto path = directory / "input.txt";
    if (!rejected(directory) || !rejected(path)) {
        std::fputs("Expected an I/O error for a directory or a missing file\n", stderr);
        return EXIT_FAILURE;
    }
    if (!round_trip(path, ""sv) || !round_trip(path, "A\0中文\r\n\xff\x80"sv) ||
        !round_trip(path, std::string(65537, 'x'))) {
        std::fputs("Text bytes did not round trip\n", stderr);
        return EXIT_FAILURE;
    }
    auto invalid = path;
    invalid += fs::path::value_type{};
    invalid += ".suffix";
    if (!rejected(invalid)) {
        std::fputs("Embedded NUL must not truncate the path\n", stderr);
        return EXIT_FAILURE;
    }
}
