#pragma once

#include "Common/sample.hpp"
#include "check.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <span>
#include <utility>

// The harness every SIMD variant test uses: buffers that catch a read or a write outside the
// view a kernel is given, and the sample patterns that reach a kernel's extremes.
//
// A `Guarded` buffer maps its elements between two inaccessible pages and places the view
// flush against one of them, so that reading one element past the last row, or one before the
// first, faults. The elements around the view (the rest of each row's stride and the slack in
// front of the first row or behind the last) hold a guard value; `intact` says whether a
// kernel wrote any of them. A test runs the variant twice with two guard values and requires
// the same output: a kernel that reads a guard element where it may not changes its result.

namespace nyav2::test {

// Where a `Guarded` view sits in its mapping: its last element touches the inaccessible page
// after it, or its first element touches the one before it.
enum class Flush : uint8_t {
    End,
    Start,
};

template<typename T>
class Guarded {
  public:
    // `width` x `height` elements with a stride of `width + pad`.
    Guarded(int width, int height, int pad, Flush flush, T guard)
        : width_(width)
        , height_(height)
        , stride_(static_cast<ptrdiff_t>(width) + pad)
        , guard_(guard) {
        size_t const page = page_size();
        size_t const used = height > 0
                                ? (static_cast<size_t>(height - 1) * static_cast<size_t>(stride_))
                                      + static_cast<size_t>(width)
                                : 0;
        size_t const bytes = std::max<size_t>(used * sizeof(T), 1);
        data_pages_ = (bytes + page - 1) / page;
        mapped_ = (data_pages_ + 2) * page;
        void* const base =
            mmap(nullptr, mapped_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(base != MAP_FAILED);
        base_ = static_cast<std::byte*>(base);
        CHECK(mprotect(base_, page, PROT_NONE) == 0);
        CHECK(mprotect(base_ + ((data_pages_ + 1) * page), page, PROT_NONE) == 0);
        std::byte* const first = base_ + page;
        std::byte* const last = base_ + ((data_pages_ + 1) * page);
        // T is at most 8 bytes and a page holds a whole number of them, so either end aligns.
        begin_ = reinterpret_cast<T*>(first); // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
        end_ = reinterpret_cast<T*>(last); // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
        data_ = flush == Flush::Start ? begin_ : end_ - used;
        std::fill(begin_, end_, guard_);
    }

    Guarded(Guarded const&) = delete;
    Guarded& operator=(Guarded const&) = delete;
    Guarded(Guarded&&) = delete;
    Guarded& operator=(Guarded&&) = delete;

    ~Guarded() {
        munmap(base_, mapped_);
    }

    [[nodiscard]] BasicPlaneView<T> view() const {
        return {data_, stride_, width_, height_};
    }

    [[nodiscard]] BasicPlaneView<T const> cview() const {
        return {data_, stride_, width_, height_};
    }

    [[nodiscard]] T& at(int x, int y) const {
        return data_[(y * stride_) + x];
    }

    // Element `i` of the view in raster order.
    [[nodiscard]] T& operator[](size_t i) const {
        auto const w = static_cast<size_t>(width_);
        return at(static_cast<int>(i % w), static_cast<int>(i / w));
    }

    [[nodiscard]] size_t size() const {
        return static_cast<size_t>(width_) * static_cast<size_t>(height_);
    }

    // True when every element outside the view still holds the guard value.
    [[nodiscard]] bool intact() const {
        for (T const* p = begin_; p < end_; ++p) {
            if (!inside(p) && *p != guard_) {
                return false;
            }
        }
        return true;
    }

    // True when the view holds the same elements as `other`'s.
    template<typename U>
    [[nodiscard]] bool same_samples(Guarded<U> const& other) const {
        if (other.size() != size()) {
            return false;
        }
        for (size_t i = 0; i < size(); ++i) {
            if ((*this)[i] != other[i]) {
                return false;
            }
        }
        return true;
    }

    void copy_from(Guarded const& other) const {
        for (size_t i = 0; i < size(); ++i) {
            (*this)[i] = other[i];
        }
    }

  private:
    static size_t page_size() {
        return static_cast<size_t>(sysconf(_SC_PAGESIZE));
    }

    [[nodiscard]] bool inside(T const* p) const {
        ptrdiff_t const offset = p - data_;
        if (offset < 0 || width_ == 0 || height_ == 0) {
            return false;
        }
        ptrdiff_t const row = offset / stride_;
        return row < height_ && offset - (row * stride_) < width_;
    }

    int width_;
    int height_;
    ptrdiff_t stride_;
    T guard_;
    size_t data_pages_ = 0;
    size_t mapped_ = 0;
    std::byte* base_ = nullptr;
    T* begin_ = nullptr;
    T* end_ = nullptr;
    T* data_ = nullptr;
};

// How a test fills an input: uniform values, or one of the patterns that drive a kernel's
// sums to their extremes.
enum class Fill : uint8_t {
    Random,
    Zero,
    Max,
    Extremes, // each element 0 or the maximum at random
    Alternate, // 0 and the maximum in a checkerboard
};

inline constexpr std::array<Fill, 5> every_fill{
    Fill::Random,
    Fill::Zero,
    Fill::Max,
    Fill::Extremes,
    Fill::Alternate,
};

// Fills the view of `buffer` with values in [low, high].
template<typename T>
void fill(Guarded<T> const& buffer, Fill how, int64_t low, int64_t high, std::mt19937& rng) {
    std::uniform_int_distribution<int64_t> value(low, high);
    std::bernoulli_distribution coin;
    auto const view = buffer.view();
    for (int y = 0; y < view.height; ++y) {
        for (int x = 0; x < view.width; ++x) {
            int64_t v = low;
            switch (how) {
            case Fill::Random:
                v = value(rng);
                break;
            case Fill::Zero:
                v = std::clamp<int64_t>(0, low, high);
                break;
            case Fill::Max:
                v = high;
                break;
            case Fill::Extremes:
                v = coin(rng) ? high : low;
                break;
            case Fill::Alternate:
                v = (x + y) % 2 != 0 ? high : low;
                break;
            }
            buffer.at(x, y) = static_cast<T>(v);
        }
    }
}

// Two guard values for an element type: a variant must not depend on which one it sees.
template<typename T>
inline constexpr std::array<T, 2> guard_values{static_cast<T>(0x5A5A5A5A), static_cast<T>(-1)};

} // namespace nyav2::test
