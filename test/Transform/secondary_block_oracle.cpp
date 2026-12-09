// Compares the block-level secondary transform with AVM's av2_fwd_stxfm and av2_inv_stxfm for
// every transform size, primary type, intra mode, kernel set, kernel and bit depth, and checks
// that the kernel set mapping round trips. AVM's rtcd is pinned to C with AVM_SIMD_CAPS=0.

#include "Common/prediction_mode.hpp"
#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/scan.hpp"
#include "Transform/secondary.hpp"
#include "Transform/secondary_block.hpp"
#include "check.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <print>
#include <random>
#include <span>
#include <vector>

extern "C" {
#include "av2/common/idct.h"
#include "av2/encoder/hybrid_fwd_txfm.h"
#include "config/av2_rtcd.h"
#include "config/avm_dsp_rtcd.h"
}

namespace {

using nyav2::BitDepth;
using nyav2::PredictionMode;
using nyav2::SecondaryTxBlock;
using nyav2::TxSize;
using nyav2::TxType;

constexpr std::array<BitDepth, 3> bit_depths = {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};
constexpr int intra_modes_with_ist = 12; // DC to SMOOTH_H
constexpr int cases_per_kernel = 3;

long forward_checks = 0;
long inverse_checks = 0;

TxfmParam avm_param(SecondaryTxBlock const& b) {
    TxfmParam p{};
    p.tx_type = static_cast<TX_TYPE>(b.tx_type);
    p.sec_tx_type = static_cast<TX_TYPE>(b.sec_tx_type);
    p.sec_tx_set = static_cast<TX_TYPE>(b.kernel_set);
    p.intra_mode = static_cast<PREDICTION_MODE>(b.intra_mode);
    p.is_inter = b.is_inter ? 1 : 0;
    p.tx_size = static_cast<TX_SIZE>(b.tx_size);
    p.bd = nyav2::bit_count(b.bit_depth);
    return p;
}

// Primary transform output: random values in a range the kernels accept (bd + 8 bit signed),
// some blocks small, some at the extremes.
std::vector<int> random_coeffs(
    std::mt19937& rng,
    size_t const n,
    BitDepth const bd,
    int const style
) {
    int const limit = 1 << (nyav2::bit_count(bd) + 7);
    std::uniform_int_distribution<int> full(-limit, limit - 1);
    std::uniform_int_distribution<int> small(-64, 64);
    std::vector<int> v(n);
    for (int& c : v) {
        if (style == 0) {
            c = full(rng);
        } else if (style == 1) {
            c = small(rng);
        } else {
            c = (rng() & 1U) != 0 ? limit - 1 : -limit;
        }
    }
    return v;
}

void check_block(std::mt19937& rng, SecondaryTxBlock const& b) {
    size_t const area = nyav2::stx_block_area(b.tx_size);
    std::span<int16_t const> const scan = nyav2::scan_order(b.tx_size, b.tx_type).scan;
    TxfmParam param = avm_param(b);
    for (int c = 0; c < cases_per_kernel; ++c) {
        // Forward: dense primary coefficients.
        std::vector<int> ours = random_coeffs(rng, area, b.bit_depth, c);
        std::vector<tran_low_t> theirs(ours.begin(), ours.end());
        int64_t const sse = nyav2::forward_secondary_block(ours, b, scan);
        int64_t avm_sse = -1;
        av2_fwd_stxfm(theirs.data(), &param, &avm_sse);
        bool same = sse == avm_sse;
        for (size_t i = 0; i < area; ++i) {
            same = same && ours[i] == theirs[i];
        }
        if (!same) {
            std::println(
                stderr,
                "forward differs: tx {} type {} inter {} mode {} set {} stx {} bd {}",
                nyav2::to_index(b.tx_size),
                nyav2::to_index(b.tx_type),
                b.is_inter,
                nyav2::to_index(b.intra_mode),
                b.kernel_set,
                b.sec_tx_type,
                nyav2::bit_count(b.bit_depth)
            );
        }
        CHECK(same);
        ++forward_checks;

        // Inverse: dequantized coefficients up to the largest end of block that codes the
        // secondary transform.
        std::vector<int> in(area, 0);
        std::vector<int> const values = random_coeffs(rng, area, b.bit_depth, c);
        int const n = nyav2::stx_coded_count(b.tx_size, b.tx_type);
        int const eob = 1 + static_cast<int>(rng() % static_cast<unsigned>(n));
        for (int i = 0; i < eob; ++i) {
            auto const pos = static_cast<size_t>(scan[static_cast<size_t>(i)]);
            in[pos] = values[static_cast<size_t>(i)];
        }
        std::vector<tran_low_t> avm_in(in.begin(), in.end());
        nyav2::inverse_secondary_block(in, b, scan);
        av2_inv_stxfm(avm_in.data(), &param);
        bool same_inv = true;
        for (size_t i = 0; i < area; ++i) {
            same_inv = same_inv && in[i] == avm_in[i];
        }
        if (!same_inv) {
            std::println(
                stderr,
                "inverse differs: tx {} type {} inter {} mode {} set {} stx {} bd {}",
                nyav2::to_index(b.tx_size),
                nyav2::to_index(b.tx_type),
                b.is_inter,
                nyav2::to_index(b.intra_mode),
                b.kernel_set,
                b.sec_tx_type,
                nyav2::bit_count(b.bit_depth)
            );
        }
        CHECK(same_inv);
        ++inverse_checks;
    }
}

// The kernel set of every coded value, and back.
void check_set_mapping() {
    for (size_t t = 0; t < nyav2::tx_size_count; ++t) {
        auto const size = static_cast<TxSize>(t);
        for (TxType const type : {TxType::DctDct, TxType::AdstAdst}) {
            for (int m = 0; m < intra_modes_with_ist; ++m) {
                auto const mode = static_cast<PredictionMode>(m);
                int const choices = nyav2::stx_set_choices(size, type);
                std::array<bool, nyav2::ist_4x4_set_count> seen{};
                for (int coded = 0; coded < choices; ++coded) {
                    int const set = nyav2::stx_kernel_set(size, type, false, mode, coded);
                    CHECK(nyav2::most_probable_stx_set(size, type, mode, set) == coded);
                    seen.at(static_cast<size_t>(set)) = true;
                }
                // Each coded value names a different set of the primary type's range.
                int const base = type == TxType::AdstAdst ? nyav2::ist_set_size : 0;
                for (int s = base; s < base + choices; ++s) {
                    CHECK(seen.at(static_cast<size_t>(s)));
                }
            }
        }
        CHECK(nyav2::stx_kernel_set(size, TxType::DctDct, true, PredictionMode::Dc, 0) == 0);
    }
}

} // namespace

int main() {
    setenv("AVM_SIMD_CAPS", "0", 1);
    av2_rtcd();
    avm_dsp_rtcd();
    std::mt19937 rng(34);
    check_set_mapping();
    for (size_t t = 0; t < nyav2::tx_size_count; ++t) {
        auto const size = static_cast<TxSize>(t);
        for (BitDepth const bd : bit_depths) {
            for (int k = 1; k <= nyav2::max_sec_tx_type; ++k) {
                // Inter blocks: DCT_DCT, set 0.
                check_block(
                    rng,
                    {.tx_size = size,
                     .tx_type = TxType::DctDct,
                     .sec_tx_type = k,
                     .kernel_set = 0,
                     .is_inter = true,
                     .intra_mode = PredictionMode::Dc,
                     .bit_depth = bd}
                );
                for (TxType const type : {TxType::DctDct, TxType::AdstAdst}) {
                    int const base = type == TxType::AdstAdst ? nyav2::ist_set_size : 0;
                    for (int m = 0; m < intra_modes_with_ist; ++m) {
                        for (int s = 0; s < nyav2::stx_set_choices(size, type); ++s) {
                            check_block(
                                rng,
                                {.tx_size = size,
                                 .tx_type = type,
                                 .sec_tx_type = k,
                                 .kernel_set = base + s,
                                 .is_inter = false,
                                 .intra_mode = static_cast<PredictionMode>(m),
                                 .bit_depth = bd}
                            );
                        }
                    }
                }
            }
        }
    }
    std::println(
        "secondary_block_oracle: {} forward and {} inverse blocks",
        forward_checks,
        inverse_checks
    );
    return check_result();
}
