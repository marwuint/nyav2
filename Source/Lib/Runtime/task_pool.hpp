#pragma once

#include "Globals/contracts.hpp"

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <stop_token>
#include <thread>
#include <vector>

namespace nyav2 {

// One unit of work. A plain struct, so queueing a task never allocates.
struct Task {
    void (*run)(void* target, int32_t a, int32_t b) = nullptr;
    void* target = nullptr;
    int32_t a = 0;
    int32_t b = 0;
};

// Workers take the task of the latest stage first, and inside a stage the oldest picture
// first. Finishing pictures before starting new ones bounds the number of pictures in flight.
struct TaskPriority {
    int32_t stage = 0;
    int64_t order = 0;
};

// A fixed set of worker threads and one priority queue. A task must never block on another
// task: work that has to wait is split into a task that runs when its input arrives.
class TaskPool {
  public:
    explicit TaskPool(int thread_count) NY_PRE(thread_count >= 1);

    TaskPool(TaskPool const&) = delete;
    TaskPool& operator=(TaskPool const&) = delete;
    TaskPool(TaskPool&&) = delete;
    TaskPool& operator=(TaskPool&&) = delete;

    ~TaskPool();

    // Stops the workers after the tasks they are running and joins them. Queued tasks that
    // have not started are dropped, so the owner must finish its work first. Call it before
    // destroying anything a running task may use. Calling it twice is harmless.
    void shutdown();

    // A worker returning to the queue can cover one continuation itself. Wake a
    // sleeper only for additional work. A continuation still competes by priority.
    void submit(TaskPriority priority, Task task, bool continuation = false) NY_PRE(
        task.run != nullptr
    );

    [[nodiscard]] int thread_count() const {
        return static_cast<int>(workers_.size());
    }

  private:
    struct Entry {
        TaskPriority priority;
        uint64_t sequence = 0;
        Task task;
    };

    // True when `a` runs after `b`; the heap keeps the task that runs first on top.
    [[nodiscard]] static bool runs_after(Entry const& a, Entry const& b);

    void work(std::stop_token const& stop);

    std::mutex mutex_;
    std::condition_variable_any ready_;
    std::vector<Entry> heap_;
    uint64_t next_sequence_ = 0;
    std::vector<std::jthread> workers_;
};

} // namespace nyav2
