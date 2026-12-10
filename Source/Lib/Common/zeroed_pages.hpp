#pragma once

#include <cstddef>
#include <optional>
#include <utility>

namespace nyav2 {

// Anonymous memory straight from the kernel: it reads as zero and costs no page fault and no
// resident memory until it is written. A pool allocated for the most objects that can be alive
// then pays only for the objects an encode uses, and a buffer that is zeroed on creation is
// not written twice. A block of at least `huge_page_bytes` is aligned to it and asks for
// transparent huge pages, so its first touch faults once per 2 MB instead of once per 4 KB.
class ZeroedPages {
  public:
    static constexpr size_t huge_page_bytes = size_t{2} << 20U;

    // Nullopt when the kernel refuses the mapping. Zero bytes give an empty block.
    [[nodiscard]] static std::optional<ZeroedPages> allocate(size_t bytes);

    ZeroedPages() = default;

    ZeroedPages(ZeroedPages&& other) noexcept
        : data_(std::exchange(other.data_, nullptr))
        , size_(std::exchange(other.size_, 0)) {}

    ZeroedPages& operator=(ZeroedPages&& other) noexcept {
        std::swap(data_, other.data_);
        std::swap(size_, other.size_);
        return *this;
    }

    ZeroedPages(ZeroedPages const&) = delete;
    ZeroedPages& operator=(ZeroedPages const&) = delete;

    ~ZeroedPages();

    // Page aligned; null for an empty block.
    [[nodiscard]] std::byte* data() const {
        return data_;
    }

    [[nodiscard]] size_t size() const {
        return size_;
    }

  private:
    ZeroedPages(std::byte* data, size_t size)
        : data_(data)
        , size_(size) {}

    std::byte* data_ = nullptr;
    size_t size_ = 0;
};

} // namespace nyav2
