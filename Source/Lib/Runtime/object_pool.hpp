#pragma once

#include "Globals/contracts.hpp"

#include <atomic>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

namespace nyav2 {

template<typename T>
class ObjectPool;

namespace detail {

template<typename T>
struct PoolSlot {
    template<typename Factory>
    PoolSlot(ObjectPool<T>* pool_in, Factory& factory, size_t index)
        : object(factory(index))
        , pool(pool_in) {}

    T object;
    std::atomic<uint32_t> owners = 0;
    ObjectPool<T>* pool;
};

} // namespace detail

// Shared owner of a pooled object. The object returns to its pool when the last owner lets go.
// `PoolRef<T const>` is the read-only form; a `PoolRef<T>` converts to it.
template<typename T>
class PoolRef {
  public:
    using Slot = detail::PoolSlot<std::remove_const_t<T>>;

    PoolRef() = default;

    PoolRef(PoolRef const& other)
        : slot_(other.slot_) {
        retain();
    }

    PoolRef(PoolRef&& other) noexcept
        : slot_(std::exchange(other.slot_, nullptr)) {}

    template<typename U>
        requires std::is_const_v<T> && std::same_as<U const, T>
    PoolRef(PoolRef<U> const& other) // NOLINT(misc-explicit-constructor)
        : slot_(other.slot_) {
        retain();
    }

    PoolRef& operator=(PoolRef other) noexcept {
        std::swap(slot_, other.slot_);
        return *this;
    }

    ~PoolRef() {
        reset();
    }

    void reset();

    [[nodiscard]] explicit operator bool() const {
        return slot_ != nullptr;
    }

    [[nodiscard]] T* get() const {
        return slot_ != nullptr ? &slot_->object : nullptr;
    }

    [[nodiscard]] T& operator*() const NY_PRE(slot_ != nullptr) {
        return slot_->object;
    }

    [[nodiscard]] T* operator->() const NY_PRE(slot_ != nullptr) {
        return &slot_->object;
    }

  private:
    friend class ObjectPool<std::remove_const_t<T>>;
    template<typename U>
    friend class PoolRef;

    explicit PoolRef(Slot* slot)
        : slot_(slot) {}

    void retain() const {
        if (slot_ != nullptr) {
            slot_->owners.fetch_add(1, std::memory_order_relaxed);
        }
    }

    Slot* slot_ = nullptr;
};

// Sole owner of a pooled object. Move-only. `share()` turns it into a `PoolRef`.
template<typename T>
class PoolPtr {
  public:
    PoolPtr() = default;

    PoolPtr(PoolPtr&& other) noexcept
        : ref_(std::move(other.ref_)) {}

    PoolPtr& operator=(PoolPtr&& other) noexcept {
        ref_ = std::move(other.ref_);
        return *this;
    }

    PoolPtr(PoolPtr const&) = delete;
    PoolPtr& operator=(PoolPtr const&) = delete;
    ~PoolPtr() = default;

    void reset() {
        ref_.reset();
    }

    [[nodiscard]] explicit operator bool() const {
        return static_cast<bool>(ref_);
    }

    [[nodiscard]] T* get() const {
        return ref_.get();
    }

    [[nodiscard]] T& operator*() const NY_PRE(static_cast<bool>(*this)) {
        return *ref_;
    }

    [[nodiscard]] T* operator->() const NY_PRE(static_cast<bool>(*this)) {
        return ref_.operator->();
    }

    // Gives up sole ownership. The result can be copied.
    [[nodiscard]] PoolRef<T> share() && {
        return std::move(ref_);
    }

  private:
    friend class ObjectPool<T>;

    explicit PoolPtr(PoolRef<T> ref)
        : ref_(std::move(ref)) {}

    PoolRef<T> ref_;
};

// A fixed set of objects, built once and reused. Nothing is allocated after construction.
//
// A returning object is recycled first: if `T` has a `recycle()` member the pool calls it, so
// no state of one use leaks into the next. Then the release listener runs, outside the pool
// lock. The pool must outlive every handle.
template<typename T>
class ObjectPool {
  public:
    // `factory(index)` builds object `index`.
    template<typename Factory>
        requires std::is_invocable_r_v<T, Factory&, size_t>
    ObjectPool(size_t capacity, Factory factory) {
        slots_.reserve(capacity);
        free_.reserve(capacity);
        for (size_t i = 0; i < capacity; ++i) {
            slots_.push_back(std::make_unique<Slot>(this, factory, i));
            free_.push_back(slots_.back().get());
        }
    }

    ObjectPool(ObjectPool const&) = delete;
    ObjectPool& operator=(ObjectPool const&) = delete;
    ObjectPool(ObjectPool&&) = delete;
    ObjectPool& operator=(ObjectPool&&) = delete;

    ~ObjectPool() {
        NY_ASSERT(free_.size() == slots_.size());
    }

    // Called after each object returns. Set it before the first acquire.
    void set_release_listener(std::move_only_function<void()> listener) {
        listener_ = std::move(listener);
    }

    // Never blocks. Returns an empty handle when every object is in use.
    [[nodiscard]] PoolPtr<T> try_acquire() {
        std::scoped_lock const lock(mutex_);
        return take();
    }

    // Blocks until an object is free. Only threads outside the task pool may call this.
    [[nodiscard]] PoolPtr<T> acquire() {
        std::unique_lock lock(mutex_);
        available_.wait(lock, [this] {
            return !free_.empty();
        });
        return take();
    }

    [[nodiscard]] size_t capacity() const {
        return slots_.size();
    }

    [[nodiscard]] size_t free_count() const {
        std::scoped_lock const lock(mutex_);
        return free_.size();
    }

  private:
    friend class PoolRef<T>;
    friend class PoolRef<T const>;
    using Slot = detail::PoolSlot<T>;

    [[nodiscard]] PoolPtr<T> take() {
        if (free_.empty()) {
            return {};
        }
        Slot* const slot = free_.back();
        free_.pop_back();
        slot->owners.store(1, std::memory_order_relaxed);
        return PoolPtr<T>(PoolRef<T>(slot));
    }

    void give_back(Slot* slot) {
        if constexpr (requires(T& object) { object.recycle(); }) {
            slot->object.recycle();
        }
        {
            std::scoped_lock const lock(mutex_);
            free_.push_back(slot);
        }
        available_.notify_one();
        if (listener_) {
            listener_();
        }
    }

    std::vector<std::unique_ptr<Slot>> slots_;
    mutable std::mutex mutex_;
    std::condition_variable available_;
    std::vector<Slot*> free_;
    std::move_only_function<void()> listener_;
};

template<typename T>
void PoolRef<T>::reset() {
    Slot* const slot = std::exchange(slot_, nullptr);
    if (slot != nullptr && slot->owners.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        slot->pool->give_back(slot);
    }
}

} // namespace nyav2
