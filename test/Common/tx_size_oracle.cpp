#include "Common/block_size.hpp"
#include "Common/tx_size.hpp"
#include "check.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>

extern "C" {
#include "av2/common/common_data.h"
}

namespace {

using nyav2::BlockSize;
using nyav2::TxMode;
using nyav2::TxSize;
using nyav2::TxType;
using nyav2::TxType1d;

#define SAME(ours, theirs) static_assert(std::to_underlying(ours) == (theirs))

// Every enumerator has the numeric value AVM gives it.
SAME(TxSize::Tx4x4, TX_4X4);
SAME(TxSize::Tx8x8, TX_8X8);
SAME(TxSize::Tx16x16, TX_16X16);
SAME(TxSize::Tx32x32, TX_32X32);
SAME(TxSize::Tx64x64, TX_64X64);
SAME(TxSize::Tx4x8, TX_4X8);
SAME(TxSize::Tx8x4, TX_8X4);
SAME(TxSize::Tx8x16, TX_8X16);
SAME(TxSize::Tx16x8, TX_16X8);
SAME(TxSize::Tx16x32, TX_16X32);
SAME(TxSize::Tx32x16, TX_32X16);
SAME(TxSize::Tx32x64, TX_32X64);
SAME(TxSize::Tx64x32, TX_64X32);
SAME(TxSize::Tx4x16, TX_4X16);
SAME(TxSize::Tx16x4, TX_16X4);
SAME(TxSize::Tx8x32, TX_8X32);
SAME(TxSize::Tx32x8, TX_32X8);
SAME(TxSize::Tx16x64, TX_16X64);
SAME(TxSize::Tx64x16, TX_64X16);
SAME(TxSize::Tx4x32, TX_4X32);
SAME(TxSize::Tx32x4, TX_32X4);
SAME(TxSize::Tx8x64, TX_8X64);
SAME(TxSize::Tx64x8, TX_64X8);
SAME(TxSize::Tx4x64, TX_4X64);
SAME(TxSize::Tx64x4, TX_64X4);
SAME(TxSize::Invalid, TX_INVALID);

SAME(TxType::DctDct, DCT_DCT);
SAME(TxType::AdstDct, ADST_DCT);
SAME(TxType::DctAdst, DCT_ADST);
SAME(TxType::AdstAdst, ADST_ADST);
SAME(TxType::FlipadstDct, FLIPADST_DCT);
SAME(TxType::DctFlipadst, DCT_FLIPADST);
SAME(TxType::FlipadstFlipadst, FLIPADST_FLIPADST);
SAME(TxType::AdstFlipadst, ADST_FLIPADST);
SAME(TxType::FlipadstAdst, FLIPADST_ADST);
SAME(TxType::Idtx, IDTX);
SAME(TxType::VDct, V_DCT);
SAME(TxType::HDct, H_DCT);
SAME(TxType::VAdst, V_ADST);
SAME(TxType::HAdst, H_ADST);
SAME(TxType::VFlipadst, V_FLIPADST);
SAME(TxType::HFlipadst, H_FLIPADST);

SAME(TxType1d::Dct1d, DCT_1D);
SAME(TxType1d::Adst1d, ADST_1D);
SAME(TxType1d::Flipadst1d, FLIPADST_1D);
SAME(TxType1d::Idtx1d, IDTX_1D);
SAME(TxType1d::Ddt1d, DDT_1D);

SAME(TxMode::Only4x4, ONLY_4X4);
SAME(TxMode::Largest, TX_MODE_LARGEST);
SAME(TxMode::Select, TX_MODE_SELECT);

static_assert(nyav2::tx_size_count == TX_SIZES_ALL);
static_assert(nyav2::tx_type_count == TX_TYPES);
static_assert(nyav2::tx_type_1d_count == TX_TYPES_1D);
static_assert(nyav2::tx_mode_count == TX_MODES);

TxSize ours(size_t index) {
    return static_cast<TxSize>(index);
}

BlockSize ours_block(size_t index) {
    return static_cast<BlockSize>(index);
}

TX_SIZE theirs(TxSize size) {
    return static_cast<TX_SIZE>(std::to_underlying(size));
}

} // namespace

int main() {
    for (size_t i = 0; i < TX_SIZES_ALL; ++i) {
        TxSize const size = ours(i);
        CHECK(nyav2::is_valid(size));
        CHECK(nyav2::tx_width(size) == tx_size_wide[i]);
        CHECK(nyav2::tx_height(size) == tx_size_high[i]);
        CHECK(nyav2::tx_width_unit(size) == tx_size_wide_unit[i]);
        CHECK(nyav2::tx_height_unit(size) == tx_size_high_unit[i]);
        CHECK(nyav2::tx_width_log2(size) == tx_size_wide_log2[i]);
        CHECK(nyav2::tx_height_log2(size) == tx_size_high_log2[i]);
        CHECK(nyav2::tx_area(size) == tx_size_2d[i]);
        CHECK(nyav2::tx_log2_minus4(size) == txsize_log2_minus4[i]);
        CHECK(theirs(nyav2::tx_size_horz(size)) == txsize_horz_map[i]);
        CHECK(theirs(nyav2::tx_size_vert(size)) == txsize_vert_map[i]);
        CHECK(theirs(nyav2::square_tx_size(size)) == txsize_sqr_map[i]);
        CHECK(theirs(nyav2::square_up_tx_size(size)) == txsize_sqr_up_map[i]);
    }
    CHECK(!nyav2::is_valid(TxSize::Invalid));

    for (size_t i = 0; i < BLOCK_SIZES_ALL; ++i) {
        BlockSize const size = ours_block(i);
        CHECK(theirs(nyav2::max_tx_size(size)) == max_txsize_lookup[i]);
        CHECK(theirs(nyav2::max_rect_tx_size(size)) == max_txsize_rect_lookup[i]);
        CHECK(theirs(nyav2::lossless_max_tx_size(size)) == lossless_max_txsize_lookup[i]);
    }

    for (size_t i = 0; i < TX_TYPES; ++i) {
        TxType const type = static_cast<TxType>(i);
        CHECK(nyav2::is_valid(type));
        CHECK(std::to_underlying(nyav2::vertical_kernel(type)) == vtx_tab[i]);
        CHECK(std::to_underlying(nyav2::horizontal_kernel(type)) == htx_tab[i]);
    }

    for (size_t i = 0; i < TX_MODES; ++i) {
        TxMode const mode = static_cast<TxMode>(i);
        CHECK(nyav2::is_valid(mode));
        CHECK(theirs(nyav2::biggest_tx_size(mode)) == tx_mode_to_biggest_tx_size[i]);
    }
    return check_result();
}
