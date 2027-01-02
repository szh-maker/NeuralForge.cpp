#include <neuralforge/data/byte_tokenizer.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include <neuralforge/engine/engine_result.h>

namespace {

using neuralforge::ByteTokenizer;
using neuralforge::EngineErrorCode;

void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", name);
        std::exit(EXIT_FAILURE);
    }
}

void test_bytes() {
    static_assert(ByteTokenizer::vocab_size == 256);
    const auto empty_ids = ByteTokenizer::encode({});
    const auto empty_text = ByteTokenizer::decode({});
    check(empty_ids && empty_ids->empty() && empty_text && empty_text->empty(), "empty input");

    std::string bytes;
    for (std::size_t id = 0; id < ByteTokenizer::vocab_size; ++id) {
        bytes.push_back(static_cast<char>(id));
    }
    const auto ids = ByteTokenizer::encode(bytes);
    check(ids && ids->size() == bytes.size(), "one ID per byte");
    for (std::size_t i = 0; i < ids->size(); ++i) {
        check((*ids)[i] == i, "unsigned byte ID");
    }
    const auto text = ByteTokenizer::decode(*ids);
    check(text && *text == bytes, "round trip all bytes including invalid UTF-8");
}

void test_text() {
    using namespace std::string_view_literals;
    constexpr auto input = "A\0中文"sv;
    const auto ids = ByteTokenizer::encode(input);
    check(ids && *ids == std::vector<std::size_t>{65, 0, 0xe4, 0xb8, 0xad, 0xe6, 0x96, 0x87}, "UTF-8 byte IDs");
    const auto text = ByteTokenizer::decode(*ids);
    check(text && *text == input, "UTF-8 with embedded NUL");
}

void test_invalid_ids() {
    for (const auto bad : {ByteTokenizer::vocab_size, std::numeric_limits<std::size_t>::max()}) {
        const auto text = ByteTokenizer::decode(std::array<std::size_t, 3>{65, 255, bad});
        check(!text && text.error().code == EngineErrorCode::invalid_argument, "reject out-of-vocabulary ID");
    }
}

} // namespace

int main() {
    test_bytes();
    test_text();
    test_invalid_ids();
}
