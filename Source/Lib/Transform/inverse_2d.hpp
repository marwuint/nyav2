#pragma once

#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Globals/contracts.hpp"
#include "Transform/inverse_1d.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

// How the lossless residual is accumulated after the transform (AVM's "DPCM" modes).
// Vertical adds each row's residual to the sum of the rows above it, horizontal does the
// same along each row.
enum class DpcmMode : uint8_t {
    None,
    Vertical,
    Horizontal,
};

// The TxfmParam fields the inverse transform reads.
struct Inverse2dParams {
    TxSize tx_size;
    TxType tx_type;
    BitDepth bit_depth;
    // Number of coded coefficients in scan order. Only the lossless 4x4 path reads it: it
    // takes a DC-only shortcut when `eob` is 1 and ignores every other coefficient then.
    int eob;
    // Lossless blocks use the reversible Walsh-Hadamard transform instead of a 1D kernel.
    bool lossless;
    // Replace ADST and FLIPADST by the data-driven DDTX and FDDT kernels at the sizes AVM
    // enables (8 and 16, not 4).
    bool use_ddt;
};

// AVM: inv_tx_shift. The rounding shift after the row pass and after the column pass,
// indexed by TxSize.
inline constexpr std::array<int, tx_size_count> inverse_first_shifts{
    7, 7, 6, 6, 6, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 6, 6, 6, 6,
};

inline constexpr std::array<int, tx_size_count> inverse_second_shifts{
    10, 11, 13, 13, 13, 10, 10, 11, 11, 12, 12, 12, 12,
    12, 12, 13, 13, 13, 13, 11, 11, 12, 12, 13, 13,
};

// AVM: REPLACE_ADST4, REPLACE_ADST8, REPLACE_ADST16.
[[nodiscard]] constexpr bool ddt_replaces_adst(int const length) {
    return length == 8 || length == 16;
}

// AVM's tx_type_index for a 1D kernel, after the optional ADST -> DDT replacement.
[[nodiscard]] constexpr Kernel1d inverse_direction_kernel(
    TxType1d const kernel,
    int const length,
    bool const use_ddt
) {
    bool const ddt = use_ddt && ddt_replaces_adst(length);
    switch (kernel) {
    case TxType1d::Adst1d:
        return ddt ? Kernel1d::Ddtx : Kernel1d::Adst;
    case TxType1d::Flipadst1d:
        return ddt ? Kernel1d::Fddt : Kernel1d::Fdst;
    case TxType1d::Idtx1d:
        return Kernel1d::Idtx;
    case TxType1d::Dct1d:
    case TxType1d::Ddt1d:
        break;
    }
    return Kernel1d::Dct2;
}

// Coefficient buffer layout: row major with `coded_width` entries per row, where the coded
// dimensions are the transform dimensions capped at 32.
//
// 64-sample dimensions. There is no 64-point inverse 1D kernel. AV2 codes only the
// top-left 32x32 coefficients of a 64-wide or 64-high block (the rest are zero), runs the
// 32-point transform in that direction, and fills the 64 output samples by repeating each
// of the 32 results twice (sample 2k and 2k + 1 both get result k). A 64x16 block is
// therefore a 32x16 transform whose output columns are doubled, a 64x64 block a 32x32
// transform doubled in both directions. This is what the upstream `width < tx_size_wide`
// branches in `inv_txfm_c` do. The upstream `skipWidth` and `skipHeight` locals are always
// zero because the dimensions are capped at 32 before they are computed, so that code is
// dead and not ported.
// Both 1D kernels of the transform exist for the block: ADST and friends stop at 16,
// DCT2 and identity at 32.
[[nodiscard]] constexpr bool inverse_2d_supports(TxSize size, TxType type) NY_PRE(
    is_valid(size) && is_valid(type)
) {
    auto const supported = [](TxType1d kernel, int length) {
        if (kernel == TxType1d::Dct1d || kernel == TxType1d::Idtx1d) {
            return length <= 32;
        }
        return length <= 16;
    };
    return supported(horizontal_kernel(type), coded_tx_width(size))
           && supported(vertical_kernel(type), coded_tx_height(size));
}

// True when `inverse_transform_2d_add` accepts these arguments: valid enums, `eob` of at least
// 1, a coefficient buffer that holds the coded block, a destination of the transform's size,
// and, unless lossless, kernels that exist for the size and type. A lossless call needs a 4x4
// DCT_DCT transform. O(1): the range of the coefficients is the caller's.
[[nodiscard]] constexpr bool inverse_transform_args_valid(
    size_t coeffs_length,
    PlaneView dest,
    Inverse2dParams const& params
) {
    if (!is_valid(params.tx_size) || !is_valid(params.tx_type) || params.eob < 1) {
        return false;
    }
    TxSize const size = params.tx_size;
    bool const shape_ok = coeffs_length >= static_cast<size_t>(coded_tx_width(size))
                                               * static_cast<size_t>(coded_tx_height(size))
                          && dest.width == tx_width(size) && dest.height == tx_height(size);
    bool const type_ok = params.lossless ? params.tx_type == TxType::DctDct && size == TxSize::Tx4x4
                                         : inverse_2d_supports(size, params.tx_type);
    return shape_ok && type_ok;
}

// Upstream: inv_txfm_c. Adds the inverse transform of `coeffs` to `dest`, clipping each
// sample to the bit depth.
//
// `coeffs` holds `coded_width * coded_height` values, already clamped by the caller to the
// range AVM guarantees. `dest` is exactly the transform block. The lossless path is the
// 4x4 Walsh-Hadamard transform and needs DCT_DCT (lossless identity blocks go through
// `lossless_inverse_transform_add`).
void inverse_transform_2d_add(
    std::span<Coeff const> coeffs,
    PlaneView dest,
    Inverse2dParams const& params
) NY_PRE(inverse_transform_args_valid(coeffs.size(), dest, params));

// `inverse_transform_args_valid`, compiled with the scalar kernel, for the variant's
// precondition (see `forward_transform_args_hold`).
[[nodiscard]] bool inverse_transform_args_hold(
    size_t coeffs_length,
    PlaneView dest,
    Inverse2dParams const& params
);

// The AVX2 variant (inverse_avx2.cpp): the same contract and output at every transform size
// and type, 8 to 12 bits. A lossless call runs the scalar Walsh-Hadamard transform.
namespace avx2 {

void inverse_transform_2d_add(
    std::span<Coeff const> coeffs,
    PlaneView dest,
    Inverse2dParams const& params
) NY_PRE(inverse_transform_args_hold(coeffs.size(), dest, params));

} // namespace avx2

// The AVX-512 variant (inverse_avx512.cpp): the same contract and output. Blocks with a coded
// side of 4, and 8 by 8, run the AVX2 variant.
namespace avx512 {

void inverse_transform_2d_add(
    std::span<Coeff const> coeffs,
    PlaneView dest,
    Inverse2dParams const& params
) NY_PRE(inverse_transform_args_hold(coeffs.size(), dest, params));

} // namespace avx512

// Upstream: av2_highbd_iwht4x4_add, _vert_add and _horz_add (each with its `_16` and `_1`
// variant, chosen by `eob`). Reads 16 coefficients, or only the first when `eob` is 1.
void inverse_wht4x4_add(
    std::span<Coeff const> coeffs,
    PlaneView dest,
    int eob,
    BitDepth bit_depth,
    DpcmMode mode
) NY_PRE(eob >= 1) NY_PRE(coeffs.size() >= 16) NY_PRE(dest.width == 4 && dest.height == 4);

// Upstream: av2_lossless_inv_idtx_add{,_vert,_horz}_c. Coefficients are row major with the
// full transform width (not capped), shifted right by 3 - tx_scale.
void lossless_inverse_idtx_add(std::span<Coeff const> coeffs, PlaneView dest, TxSize tx_size, BitDepth bit_depth, DpcmMode mode) NY_PRE(
    is_valid(tx_size)
) NY_PRE(coeffs.size() >= static_cast<size_t>(tx_area(tx_size))) NY_PRE(dest.width == tx_width(tx_size) && dest.height == tx_height(tx_size));

// Lossless reconstruction of one block in any DPCM mode. Upstream:
// av2_highbd_inv_txfm_add_{vert,horz}_c and av2_highbd_inv_txfm_add_master (identity goes
// to the identity kernel, everything else to the 4x4 Walsh-Hadamard transform).
void lossless_inverse_transform_add(
    std::span<Coeff const> coeffs,
    PlaneView dest,
    Inverse2dParams const& params,
    DpcmMode mode
)
    NY_PRE(params.lossless && is_valid(params.tx_size) && is_valid(params.tx_type))
        NY_PRE(params.eob >= 1)
            NY_PRE(params.tx_type == TxType::Idtx || (params.tx_type == TxType::DctDct && params.tx_size == TxSize::Tx4x4))
                NY_PRE(dest.width == tx_width(params.tx_size) && dest.height == tx_height(params.tx_size))
                    NY_PRE(coeffs.size() >= static_cast<size_t>(tx_area(params.tx_size)));

} // namespace nyav2
