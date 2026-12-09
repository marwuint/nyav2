#include "Runtime/object_pool.hpp"
#include "check.hpp"

#include <atomic>
#include <cstddef>
#include <thread>
#include <utility>
#include <vector>

namespace {

using nyav2::ObjectPool;
using nyav2::PoolPtr;
using nyav2::PoolRef;

struct Item {
    explicit Item(size_t index_in)
        : index(index_in) {}

    void recycle() {
        value = 0;
        ++recycled;
    }

    size_t index;
    int value = 0;
    int recycled = 0;
};

// Not movable: the pool has to build it in place.
struct Pinned {
    std::atomic<int> value = 0;
};

void unique_ownership() {
    ObjectPool<Item> pool(2, [](size_t index) {
        return Item(index);
    });
    CHECK(pool.capacity() == 2);
    CHECK(pool.free_count() == 2);

    PoolPtr<Item> a = pool.try_acquire();
    PoolPtr<Item> b = pool.try_acquire();
    CHECK(static_cast<bool>(a));
    CHECK(static_cast<bool>(b));
    CHECK(a->index != b->index);
    CHECK(pool.free_count() == 0);
    CHECK(!pool.try_acquire());

    a->value = 7;
    Item const* const first = a.get();
    PoolPtr<Item> moved = std::move(a);
    CHECK(moved.get() == first);
    CHECK(pool.free_count() == 0);

    moved.reset();
    CHECK(pool.free_count() == 1);
    // The object comes back recycled, so nothing of its last use is visible.
    PoolPtr<Item> const again = pool.try_acquire();
    CHECK(again.get() == first);
    CHECK(again->value == 0);
    CHECK(again->recycled == 1);
}

void shared_ownership() {
    ObjectPool<Item> pool(1, [](size_t index) {
        return Item(index);
    });
    int releases = 0;
    pool.set_release_listener([&releases] {
        ++releases;
    });

    PoolRef<Item> writer = pool.try_acquire().share();
    writer->value = 3;
    PoolRef<Item const> const reader = writer;
    PoolRef<Item const> second;
    second = reader;
    CHECK(second->value == 3);

    writer.reset();
    CHECK(pool.free_count() == 0);
    CHECK(releases == 0);
    second.reset();
    CHECK(pool.free_count() == 0);
    CHECK(reader->value == 3);
}

void listener_runs_after_each_return() {
    ObjectPool<Pinned> pool(3, [](size_t) -> Pinned {
        return {};
    });
    int releases = 0;
    pool.set_release_listener([&releases] {
        ++releases;
    });
    {
        PoolPtr<Pinned> const a = pool.try_acquire();
        PoolRef<Pinned> const b = pool.try_acquire().share();
        PoolRef<Pinned> c;
        c = b;
        CHECK(c.get() == b.get());
        CHECK(a.get() != b.get());
        CHECK(pool.free_count() == 1);
    }
    CHECK(releases == 2);
    CHECK(pool.free_count() == 3);
}

// `acquire` blocks until another thread returns an object.
void blocking_acquire() {
    constexpr int rounds = 2000;
    ObjectPool<Pinned> pool(2, [](size_t) -> Pinned {
        return {};
    });
    std::atomic<int> total = 0;
    {
        std::vector<std::jthread> threads;
        threads.reserve(4);
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&pool, &total] {
                for (int i = 0; i < rounds; ++i) {
                    PoolPtr<Pinned> const item = pool.acquire();
                    // Each object has one owner at a time.
                    CHECK(item->value.fetch_add(1) == 0);
                    total.fetch_add(1);
                    item->value.fetch_sub(1);
                }
            });
        }
    }
    CHECK(total.load() == 4 * rounds);
    CHECK(pool.free_count() == 2);
}

} // namespace

int main() {
    unique_ownership();
    shared_ownership();
    listener_runs_after_each_return();
    blocking_acquire();
    return check_result();
}
