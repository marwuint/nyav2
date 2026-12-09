#include "Common/tx_size.hpp"
#include "Entropy/scan.hpp"
#include "check.hpp"

#include <cstddef>
#include <cstdint>
#include <print>

extern "C" {
#include "av2/common/scan.h"
}

namespace {

using nyav2::ScanOrder;
using nyav2::TxSize;
using nyav2::TxType;

// Coefficients AVM codes for a transform: a 64-sample side counts as 32.
size_t coded_count(TxSize const size) {
    int const wide = nyav2::tx_width(size);
    int const high = nyav2::tx_height(size);
    return static_cast<size_t>(wide > 32 ? 32 : wide) * static_cast<size_t>(high > 32 ? 32 : high);
}

void check_pair(size_t const size_index, size_t const type_index) {
    TxSize const size{static_cast<uint8_t>(size_index)};
    TxType const type{static_cast<uint8_t>(type_index)};
    ScanOrder const ours = nyav2::scan_order(size, type);
    SCAN_ORDER const* const theirs =
        get_scan(static_cast<TX_SIZE>(size_index), static_cast<TX_TYPE>(type_index));

    size_t const count = coded_count(size);
    CHECK(ours.scan.size() == count);
    CHECK(ours.iscan.size() == count);
    if (ours.scan.size() != count || ours.iscan.size() != count) {
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        if (ours.scan[i] != theirs->scan[i] || ours.iscan[i] != theirs->iscan[i]) {
            std::println(stderr, "size {} type {} entry {} differs", size_index, type_index, i);
            CHECK(false);
            return;
        }
    }
}

} // namespace

int main() {
    for (size_t size = 0; size < nyav2::tx_size_count; ++size) {
        for (size_t type = 0; type < nyav2::tx_type_count; ++type) {
            check_pair(size, type);
        }
    }
    return check_result();
}
