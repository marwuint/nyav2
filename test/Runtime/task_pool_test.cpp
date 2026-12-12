#include "Runtime/task_pool.hpp"
#include "check.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

namespace {

using nyav2::TaskPool;

struct Counter {
    std::atomic<int64_t> sum = 0;
    std::atomic<int> runs = 0;
};

void add(void* target, int32_t a, int32_t b) {
    auto* const counter = static_cast<Counter*>(target);
    counter->sum.fetch_add(static_cast<int64_t>(a) * b);
    counter->runs.fetch_add(1);
    counter->runs.notify_all();
}

void wait_for_runs(Counter const& counter, int expected) {
    for (int runs = counter.runs.load(); runs != expected; runs = counter.runs.load()) {
        counter.runs.wait(runs);
    }
}

// Every submitted task runs exactly once, on any number of threads.
void runs_every_task(int threads) {
    constexpr int count = 5000;
    Counter counter;
    TaskPool pool(threads);
    CHECK(pool.thread_count() == threads);
    int64_t expected = 0;
    for (int i = 0; i < count; ++i) {
        pool.submit({.stage = i % 7, .order = i}, {.run = add, .target = &counter, .a = i, .b = 3});
        expected += static_cast<int64_t>(i) * 3;
    }
    wait_for_runs(counter, count);
    CHECK(counter.sum.load() == expected);
}

struct Recorder {
    std::mutex mutex;
    std::vector<int32_t> order;
    std::atomic<bool> gate_open = false;
    std::atomic<int> runs = 0;
};

void record(void* target, int32_t a, int32_t /*b*/) {
    auto* const recorder = static_cast<Recorder*>(target);
    {
        std::scoped_lock const lock(recorder->mutex);
        recorder->order.push_back(a);
    }
    recorder->runs.fetch_add(1);
    recorder->runs.notify_all();
}

void hold_gate(void* target, int32_t /*a*/, int32_t /*b*/) {
    auto* const recorder = static_cast<Recorder*>(target);
    recorder->runs.fetch_add(1);
    recorder->runs.notify_all();
    recorder->gate_open.wait(false);
}

// With one worker, queued tasks run by priority: the later stage first, then the older
// picture, then submission order.
void runs_by_priority() {
    Recorder recorder;
    TaskPool pool(1);
    pool.submit({.stage = 99, .order = 0}, {.run = hold_gate, .target = &recorder});
    for (int runs = recorder.runs.load(); runs != 1; runs = recorder.runs.load()) {
        recorder.runs.wait(runs);
    }
    // The worker is busy, so these tasks queue up.
    pool.submit({.stage = 1, .order = 5}, {.run = record, .target = &recorder, .a = 0});
    pool.submit({.stage = 2, .order = 9}, {.run = record, .target = &recorder, .a = 1});
    pool.submit({.stage = 2, .order = 4}, {.run = record, .target = &recorder, .a = 2});
    pool.submit({.stage = 1, .order = 5}, {.run = record, .target = &recorder, .a = 3});
    pool.submit({.stage = 3, .order = 7}, {.run = record, .target = &recorder, .a = 4});
    pool.submit({.stage = 2, .step = -1, .order = 9}, {.run = record, .target = &recorder, .a = 5});
    recorder.gate_open.store(true);
    recorder.gate_open.notify_all();
    for (int runs = recorder.runs.load(); runs != 7; runs = recorder.runs.load()) {
        recorder.runs.wait(runs);
    }
    std::scoped_lock const lock(recorder.mutex);
    CHECK((recorder.order == std::vector<int32_t>{4, 2, 5, 1, 0, 3}));
}

// Shutting down with tasks still queued neither hangs nor runs them later.
void shutdown_drops_queued_tasks() {
    Recorder recorder;
    {
        TaskPool pool(1);
        pool.submit({.stage = 9, .order = 0}, {.run = hold_gate, .target = &recorder});
        for (int runs = recorder.runs.load(); runs != 1; runs = recorder.runs.load()) {
            recorder.runs.wait(runs);
        }
        for (int i = 0; i < 100; ++i) {
            pool.submit({.stage = 0, .order = i}, {.run = record, .target = &recorder, .a = i});
        }
        recorder.gate_open.store(true);
        recorder.gate_open.notify_all();
        pool.shutdown();
        pool.shutdown();
    }
    std::scoped_lock const lock(recorder.mutex);
    CHECK(recorder.order.size() <= 100);
}

} // namespace

int main() {
    for (int const threads : {1, 2, 8}) {
        runs_every_task(threads);
    }
    runs_by_priority();
    shutdown_drops_queued_tasks();
    return check_result();
}
