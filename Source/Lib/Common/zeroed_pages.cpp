#include "Common/zeroed_pages.hpp"

#include <sys/mman.h>

#include <memory>

namespace nyav2 {

namespace {

constexpr size_t page_bytes = 4096;

[[nodiscard]] constexpr size_t round_up(size_t value, size_t multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

[[nodiscard]] std::byte* map(size_t bytes) {
    void* const address =
        mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return address == MAP_FAILED ? nullptr : static_cast<std::byte*>(address);
}

} // namespace

std::optional<ZeroedPages> ZeroedPages::allocate(size_t const bytes) {
    if (bytes == 0) {
        return ZeroedPages();
    }
    size_t const size = round_up(bytes, page_bytes);
    if (size < huge_page_bytes) {
        std::byte* const data = map(size);
        if (data == nullptr) {
            return std::nullopt;
        }
        return ZeroedPages(data, size);
    }
    // Map a huge page more than needed and return the unaligned ends, so the block starts on a
    // huge page boundary and every whole huge page of it can be one.
    size_t const span = size + huge_page_bytes;
    std::byte* const mapped = map(span);
    if (mapped == nullptr) {
        return std::nullopt;
    }
    void* aligned = mapped;
    size_t space = span;
    std::align(huge_page_bytes, size, aligned, space);
    size_t const head = span - space;
    std::byte* const data = mapped + head;
    if (head > 0) {
        munmap(mapped, head);
    }
    if (size_t const tail = span - head - size; tail > 0) {
        munmap(data + size, tail);
    }
    // Advice only: without transparent huge pages the block still works with small pages.
    static_cast<void>(madvise(data, size, MADV_HUGEPAGE));
    return ZeroedPages(data, size);
}

ZeroedPages::~ZeroedPages() {
    if (data_ != nullptr) {
        munmap(data_, size_);
    }
}

} // namespace nyav2
