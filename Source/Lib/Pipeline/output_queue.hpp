#pragma once

#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <utility>

namespace nyav2 {

// Unbounded queue from a stage to the application thread.
template<typename T>
class OutputQueue {
  public:
    void push(T value) {
        {
            std::scoped_lock const lock(mutex_);
            values_.push_back(std::move(value));
        }
        changed_.notify_one();
    }

    // No value follows.
    void close() {
        {
            std::scoped_lock const lock(mutex_);
            closed_ = true;
        }
        changed_.notify_all();
    }

    // Blocks until a value is there. Empty once the queue is closed and drained.
    [[nodiscard]] std::optional<T> pop() {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [this] {
            return !values_.empty() || closed_;
        });
        return take();
    }

    // Does not block. Empty when no value is there now.
    [[nodiscard]] std::optional<T> try_pop() {
        std::scoped_lock const lock(mutex_);
        return take();
    }

  private:
    // The caller holds the mutex.
    [[nodiscard]] std::optional<T> take() {
        if (values_.empty()) {
            return std::nullopt;
        }
        T value = std::move(values_.front());
        values_.pop_front();
        return value;
    }

    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<T> values_;
    bool closed_ = false;
};

} // namespace nyav2
