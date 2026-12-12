#include "Codec/intrabc.hpp"
#include "check.hpp"

#include <array>

namespace {
using namespace nyav2;

void reference_area() {
    MiTile const tile{.row_start = 0, .row_end = 64, .col_start = 0, .col_end = 160};
    BlockRect block{.mi_row = 4, .mi_col = 4, .size = BlockSize::Block16x16};
    CHECK(copy_reference_allowed(block, {.col = -128}, tile, 32));
    CHECK(copy_reference_allowed(block, {.row = -128}, tile, 32));
    CHECK(!copy_reference_allowed(block, {.row = -126}, tile, 32));
    CHECK(!copy_reference_allowed(block, {.row = -112}, tile, 32));
    CHECK(!copy_reference_allowed(block, {.col = -144}, tile, 32));
    CHECK(!copy_reference_allowed(block, {.col = 128}, tile, 32));
    // The global reference must end strictly before the four-column delay.
    block.mi_col = 96;
    CHECK(copy_reference_allowed(block, {.col = -272 * 8}, tile, 32));
    CHECK(!copy_reference_allowed(block, {.col = -270 * 8}, tile, 32));
    block.mi_row = 32;
    CHECK(copy_reference_allowed(block, {.row = -16 * 8}, tile, 32));
    CHECK(!copy_reference_allowed(block, {.row = -16 * 8, .col = 128 * 8}, tile, 32));
}

void hash_chain() {
    std::array<Sample, 64> flat{};
    CopyIndex index;
    index.reserve(2, 2);
    for (int pass = 0; pass < 2; ++pass) {
        index.build({flat.data(), 8, 8, 8});
        CHECK(index.previous(3) == 2);
        CHECK(index.previous(0) == -1);
    }
}
} // namespace

int main() {
    reference_area();
    hash_chain();
    return check_result();
}
