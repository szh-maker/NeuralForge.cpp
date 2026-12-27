#include <backend/metal/buffer_cache.h>
#include <backend/metal/buffer_pool.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <utility>

namespace {

using Cache = neuralforge::detail::metal::BufferCache<int>;
using Pool = neuralforge::detail::metal::BufferPool<int>;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

void test_reuse() {
    std::shared_ptr<int> escaped;
    {
        Cache cache;
        auto a = std::make_shared<int>(1);
        cache.remember(a, 16);
        cache.remember(std::make_shared<int>(2), 16);
        check(!cache.acquire(16), "a released resource may still be used by a pending command");
        cache.completed();
        check(!cache.acquire(8), "different lengths cannot share a cache entry");
        auto b = cache.acquire(16);
        check(b && *b == 2 && !cache.acquire(16), "only completed resources without a live tensor can be reused");
        b.reset();
        check(!cache.acquire(16), "reused resources must wait for the next completion");
        cache.completed();
        a.reset();
        escaped = cache.acquire(16);
        check(escaped && *escaped == 2 && !cache.acquire(16), "a release after completion is deferred");
        cache.completed();
        auto next = cache.acquire(16);
        check(next && *next == 1, "an earlier input is reusable once the consuming command completes");
    }
    check(escaped && *escaped == 2 && escaped.use_count() == 1, "a result may outlive the command batch");
}

void test_limits(std::size_t slots, std::size_t limit) {
    Cache cache;
    const auto remember = [&](std::size_t bytes) {
        const auto buffer = std::make_shared<int>();
        if (slots == 64) {
            cache.remember(buffer, bytes);
        } else {
            cache.remember(buffer, bytes, limit, slots);
        }
    };
    remember(limit - 1);
    remember(2);
    remember(1);
    cache.completed();
    remember(limit + 1);
    check(!cache.acquire(2) && cache.acquire(1) && cache.acquire(limit - 1), "enforce total byte limit");

    cache = {};
    for (std::size_t i = 0; i <= slots; ++i) {
        remember(4);
    }
    cache.completed();
    for (std::size_t i = 0; i < slots; ++i) {
        check(cache.acquire(4) != nullptr, "reuse each entry once");
    }
    check(!cache.acquire(4), "bound the number of small entries");
}

void test_eviction() {
    Cache cache;
    cache.remember(std::make_shared<int>(), 4, 12);
    cache.remember(std::make_shared<int>(), 8, 12);
    cache.completed();
    check(cache.acquire(4) != nullptr, "start using the first buffer");
    cache.remember(std::make_shared<int>(), 7, 12);
    cache.remember(std::make_shared<int>(), 5, 12);
    check(!cache.acquire(4) && !cache.acquire(7), "changing sizes cannot release in-flight buffers");
    cache.completed();
    check(cache.acquire(4) && cache.acquire(7) && !cache.acquire(8) && !cache.acquire(5), "evict only the idle buffer");
}

void test_handoff() {
    Pool pool;
    auto first = pool.begin(1, true);
    auto output = std::make_shared<int>(1);
    auto view = std::make_shared<int>(2);
    first[0].remember(view, 4);
    first[0].remember(output, 4);
    first[0].completed();
    pool.end(std::move(first));
    output.reset();

    auto next = pool.begin(1, true);
    auto reused = next[0].acquire(4);
    check(reused && *reused == 1 && !next[0].acquire(4), "reuse a result released after the previous batch ended");
    check(view.use_count() == 1 && *view == 2, "remove storage retained by a live view from the cache");
    view.reset();
    next[0].completed();
    check(!next[0].acquire(4), "a later release cannot return an escaped buffer to this batch");
    pool.end(std::move(next));
}

void test_overlapping_batches() {
    Pool pool;
    auto first = pool.begin(1, true);
    first[0].remember(std::make_shared<int>(1), 4);
    auto second = pool.begin(1, true);
    check(!second[0].acquire(4), "overlapping batches have separate caches");
    second[0].remember(std::make_shared<int>(2), 4);
    pool.end(std::move(first));
    auto third = pool.begin(1, true);
    check(!third[0].acquire(4), "the second batch may still be reading the first batch's result");
    pool.end(std::move(third));
    pool.end(std::move(second));
    auto next = pool.begin(1, true);
    auto reused = next[0].acquire(4);
    check(reused && *reused == 2 && !next[0].acquire(4), "only the final completed batch hands off its cache");
    pool.end(std::move(next));
}

void test_pool_reset() {
    Pool pool;
    check(pool.begin(std::numeric_limits<std::size_t>::max(), true).empty(), "skip impossible cache metadata allocation");
    pool.end();
    auto batch = pool.begin(1, true);
    batch[0].remember(std::make_shared<int>(), 4);
    pool.end(std::move(batch));
    batch = pool.begin(16, true);
    check(batch.size() == 16 && !batch[0].acquire(4), "discard the ordinary cache when switching to deferred groups");
    batch[15].remember(std::make_shared<int>(), 8);
    pool.end(std::move(batch));
    batch = pool.begin(16, true);
    check(!batch[0].acquire(8) && batch[15].acquire(8), "preserve the group owning each buffer");
    pool.end(std::move(batch));
    batch = pool.begin(16, false);
    check(!batch[15].acquire(8), "disable cross-batch reuse");
    pool.end();

    batch = pool.begin(1, true);
    batch[0].remember(std::make_shared<int>(), 4);
    pool.end(std::move(batch));
    batch = pool.begin(1, true);
    check(batch[0].acquire(4) != nullptr, "acquire a buffer before a failed submission");
    pool.end();
    batch = pool.begin(1, true);
    check(!batch[0].acquire(4), "discard a failed batch");
    auto resource = std::make_shared<int>();
    batch[0].remember(resource, 4);
    pool.end(std::move(batch));
    check(resource.use_count() == 2, "hold a candidate until the next batch");
    pool.clear();
    check(resource.use_count() == 1, "release cached references immediately under memory pressure");
}

} // namespace

int main() {
    test_reuse();
    test_limits(64, 32 * 1024 * 1024);
    test_limits(32, 4 * 1024 * 1024);
    test_eviction();
    test_handoff();
    test_overlapping_batches();
    test_pool_reset();
    std::puts("Metal buffer cache checks passed");
}
