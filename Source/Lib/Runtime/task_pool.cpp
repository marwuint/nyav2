#include "Runtime/task_pool.hpp"

#include <algorithm>

namespace nyav2 {

TaskPool::TaskPool(int thread_count) {
    workers_.reserve(static_cast<size_t>(thread_count));
    for (int i = 0; i < thread_count; ++i) {
        workers_.emplace_back([this](std::stop_token const& stop) {
            work(stop);
        });
    }
}

TaskPool::~TaskPool() {
    shutdown();
}

void TaskPool::shutdown() {
    for (std::jthread& worker : workers_) {
        worker.request_stop();
    }
    ready_.notify_all();
    for (std::jthread& worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
}

bool TaskPool::runs_after(Entry const& a, Entry const& b) {
    if (a.priority.stage != b.priority.stage) {
        return a.priority.stage < b.priority.stage;
    }
    if (a.priority.order != b.priority.order) {
        return a.priority.order > b.priority.order;
    }
    return a.sequence > b.sequence;
}

void TaskPool::submit(TaskPriority priority, Task task) {
    {
        std::scoped_lock const lock(mutex_);
        heap_.push_back({.priority = priority, .sequence = next_sequence_++, .task = task});
        std::ranges::push_heap(heap_, runs_after);
    }
    ready_.notify_one();
}

void TaskPool::work(std::stop_token const& stop) {
    while (true) {
        Task task;
        {
            std::unique_lock lock(mutex_);
            ready_.wait(lock, stop, [this] {
                return !heap_.empty();
            });
            if (stop.stop_requested()) {
                return;
            }
            std::ranges::pop_heap(heap_, runs_after);
            task = heap_.back().task;
            heap_.pop_back();
        }
        task.run(task.target, task.a, task.b);
    }
}

} // namespace nyav2
