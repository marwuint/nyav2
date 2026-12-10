#pragma once

#include "Common/divisor.hpp"
#include "Common/picture.hpp"
#include "Common/sample.hpp"
#include "Common/syntax_limits.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstdint>
#include <limits>

namespace nyav2 {

// Chroma from luma (CfL) kernels. AV2 spec 7.13.5 (predict chroma from luma process), with the
// helpers of 7.13.3.25 (resolve_division), 7.13.6 (mul_fixed32_adapt) and 7.13.8
// (get_division_scale_shift).
//
// What `av2_cfl_predict_block` does around these kernels, in order (AVM av2/common/cfl.c; the
// spec has the same steps inside 7.13.5):
//   1. Luma was stored earlier, when the luma block was reconstructed: `cfl_store` runs
//      `subsample_luma` into a 128-wide buffer of Q3 samples (`CFL_CTX::recon_buf_q3`).
//   2. Return if neither CfL nor MHCCP is enabled in the sequence header.
//   3. `cfl_pad`: if the chroma block reaches past the stored luma (the block hangs over the
//      frame edge), repeat the last stored column and row. Spec: the clamp of the luma reads
//      to the frame size.
//   4. Subtract the luma average (`CFL_CTX::avg_l`, from `cfl_calc_luma_dc`, the average of the
//      neighbouring luma) from the stored luma: `subtract_luma_average`. This gives the AC
//      values.
//   5. Pick the scaling factor by `cfl_idx`. MHCCP predicts and returns. Derived alpha reads
//      `cfl_implicit_alpha` (`cfl_derive_implicit_scaling_factor`, which fetches neighbouring
//      luma and chroma and calls `derive_linear_parameters_alpha`). Explicit alpha is
//      `cfl_alpha_from_index` shifted left by `cfl_add_bits_alpha`.
//   6. `predict_cfl` adds the scaled AC values to the DC prediction already in the block.
// Steps 1 to 3 are the caller's: it passes the luma of the block to `subsample_luma`. The
// neighbour fetches and the luma average follow the spec: `cfl_neighbour_luma` and
// `cfl_derived_alpha`.

// AVM: CFL_BUF_LINE. The widest and tallest luma block whose luma is stored for CfL.
inline constexpr int cfl_max_luma_size = 128;

// Largest subsampled luma sample: 8 times a 12-bit sample. Luma samples and their average stay
// within it, so that an AC value (their difference) fits 16 bits.
inline constexpr int cfl_max_luma_q3 = 8 * 4095;

// AVM: CFL_ADD_BITS_ALPHA. Explicit alphas are multiplied by 2^5 before `predict_cfl`.
inline constexpr int cfl_add_bits_alpha = 5;

// AVM: the fractional bits of the subsampled luma ("Q3").
inline constexpr int cfl_luma_fraction_bits = 3;

// AVM: CFL_ALPHABET_SIZE: the magnitudes of an explicit alpha, 1 to 8.

// AVM: CFL_JOINT_SIGNS: the values of cfl_alpha_signs. Zero signs for both planes is excluded.
inline constexpr int cfl_joint_sign_count = 8;

// Largest |alpha| `resolve_division` returns for the shift CfL uses (3 + cfl_add_bits_alpha):
// (2 << 8) - 1.
inline constexpr int cfl_max_alpha = 511;

// AVM: CFL_SIGN_TYPE.
enum class CflSign : uint8_t {
    Zero,
    Neg,
    Pos,
};

// AVM: CFL_PRED_TYPE; the plane an alpha belongs to.
enum class CflPlane : uint8_t {
    U,
    V,
};

// Luma downsampling filter of 4:2:0 and 4:2:2 (spec: cfl_ds_filter_index, AVM: filter_type).
// 4:4:4 has no filter. The spec's index 3 behaves as `Default`; see `cfl_filter_from_index`.
enum class CflFilter : uint8_t {
    Default, // 4:2:0 average of 2x2 samples; 4:2:2 average of 2x1
    Filter121, // 1-2-1 horizontally
    Colocated, // 4:2:0 plus-shaped kernel centred on the top-left sample; 4:2:2 that sample alone
};

// Spec 7.13.5: `if (filterIdx == 3) filterIdx = 0`.
[[nodiscard]] constexpr CflFilter cfl_filter_from_index(int index) NY_PRE(
    index >= 0 && index <= 3
) {
    return index == 3 ? CflFilter::Default : static_cast<CflFilter>(index);
}

// Luma AC values: signed Q3 luma minus its average. They fit 16 bits.
using CflAcView = BasicPlaneView<int16_t>;
using ConstCflAcView = BasicPlaneView<int16_t const>;

// True when `luma` is a region `subsample_luma` accepts for `format`: not empty, no larger than
// `cfl_max_luma_size`, and with a width and height that the chroma subsampling halves exactly.
[[nodiscard]] constexpr bool is_cfl_luma_region(ConstPlaneView luma, ChromaFormat format) {
    if (format == ChromaFormat::Yuv400) {
        return false;
    }
    // Subsampling is 0 or 1, so the factor 2^ss is 1 + ss.
    int const ssx = subsampling_x(format);
    int const ssy = subsampling_y(format);
    return luma.width > 0 && luma.height > 0 && luma.width <= cfl_max_luma_size
           && luma.height <= cfl_max_luma_size && (luma.width % (1 + ssx)) == 0
           && (luma.height % (1 + ssy)) == 0;
}

// AVM: cfl_luma_subsampling_{420,422,444}_hbd_c and their 1-2-1 and colocated variants.
// Spec 7.13.5, array L. Downsamples a region of reconstructed luma to the chroma grid with 3
// fractional bits: `out_q3` is `luma.width >> ssx` by `luma.height >> ssy`. Every filter's
// weights sum to 8, so a sample of value v alone gives 8 * v.
//
// The filters that look left or up (`Filter121`, `Colocated`) repeat the sample itself instead
// where the neighbour would lie outside the block or on the other side of a 64-sample
// boundary. Spec: `clampX`, `clampY`. The boundary is taken relative to the region, which is
// the same as the spec's absolute test because a region starts on a multiple of 64 whenever it
// is wider or taller than 64. Reads stay inside `luma`.
void subsample_luma(ConstPlaneView luma, PlaneView out_q3, ChromaFormat format, CflFilter filter) NY_PRE(
    is_cfl_luma_region(luma, format)
) NY_PRE(out_q3.width == (luma.width >> subsampling_x(format))) NY_PRE(out_q3.height == (luma.height >> subsampling_y(format)));

// AVM: subtract_average_c. Subtracts the rounded average of the whole block from every sample.
// `src_q3` and `ac` have the same size and the sample count is a power of two. AVM's decoder
// never calls this (the average comes from the neighbours, see `subtract_luma_average`); the
// encoder's filter analysis does.
void subtract_block_average(ConstPlaneView src_q3, CflAcView ac) NY_PRE(src_q3.width > 0 && src_q3.height > 0 && src_q3.width <= cfl_max_luma_size && src_q3.height <= cfl_max_luma_size) NY_PRE(
    ac.width == src_q3.width && ac.height == src_q3.height
) NY_PRE(((src_q3.width * src_q3.height) & ((src_q3.width * src_q3.height) - 1)) == 0);

// AVM: subtract_average_neighbor. Spec 7.13.5: `L[i][j] - lumaAvg`. `average_q3` is lumaAvg,
// computed by the caller from the neighbouring luma.
void subtract_luma_average(ConstPlaneView src_q3, CflAcView ac, int average_q3) NY_PRE(
    src_q3.width > 0 && src_q3.height > 0 && src_q3.width <= cfl_max_luma_size
    && src_q3.height <= cfl_max_luma_size
) NY_PRE(ac.width == src_q3.width && ac.height == src_q3.height) NY_PRE(average_q3 >= 0 && average_q3 <= cfl_max_luma_q3);

// AVM: cfl_idx_to_alpha. Spec 5.20.7.32 (read_cfl_alphas) and Table 6.27: CflAlphaU or CflAlphaV.
// `alpha_index` packs the two magnitudes (AVM: cfl_alpha_idx), `cfl_alpha_u * 8 + cfl_alpha_v`, and
// `joint_sign` is cfl_alpha_signs. Returns -8 to 8 (Q3); 0 when the plane's sign is zero.
[[nodiscard]] int cfl_alpha_from_index(uint8_t alpha_index, int joint_sign, CflPlane plane) NY_PRE(
    alpha_index < cfl_alphabet_size * cfl_alphabet_size
) NY_PRE(joint_sign >= 0 && joint_sign < cfl_joint_sign_count);

// AVM: av2_cfl_predict_hbd_c. Spec 7.13.5, last loop: adds `Round2Signed(alpha * ac, 11)` to
// each sample of `dst`, which holds the DC prediction, and clips to the bit depth. An explicit
// alpha is passed as `cfl_alpha_from_index(...) << cfl_add_bits_alpha` (spec: CflAlphaU * 32);
// a derived alpha is passed as `derive_linear_parameters_alpha` returned it (spec:
// implicitAlpha).
void predict_cfl(ConstCflAcView ac, PlaneView dst, int alpha_q3, BitDepth depth) NY_PRE(
    dst.width > 0 && dst.height > 0 && ac.width == dst.width && ac.height == dst.height
) NY_PRE(alpha_q3 >= -cfl_max_alpha && alpha_q3 <= cfl_max_alpha);

// The types of `subsample_luma`, `subtract_luma_average` and `predict_cfl`, and of their
// variants.
using SubsampleLumaFn =
    void (*)(ConstPlaneView luma, PlaneView out_q3, ChromaFormat format, CflFilter filter);
using SubtractLumaAverageFn = void (*)(ConstPlaneView src_q3, CflAcView ac, int average_q3);
using PredictCflFn = void (*)(ConstCflAcView ac, PlaneView dst, int alpha_q3, BitDepth depth);

// The AVX2 variants (cfl_avx2.cpp): the same contracts and output.
namespace avx2 {

void subsample_luma(ConstPlaneView luma, PlaneView out_q3, ChromaFormat format, CflFilter filter) NY_PRE(
    is_cfl_luma_region(luma, format)
) NY_PRE(out_q3.width == (luma.width >> subsampling_x(format))) NY_PRE(out_q3.height == (luma.height >> subsampling_y(format)));

void subtract_luma_average(ConstPlaneView src_q3, CflAcView ac, int average_q3) NY_PRE(
    src_q3.width > 0 && src_q3.height > 0 && src_q3.width <= cfl_max_luma_size
    && src_q3.height <= cfl_max_luma_size
) NY_PRE(ac.width == src_q3.width && ac.height == src_q3.height) NY_PRE(average_q3 >= 0 && average_q3 <= cfl_max_luma_q3);

void predict_cfl(ConstCflAcView ac, PlaneView dst, int alpha_q3, BitDepth depth) NY_PRE(
    dst.width > 0 && dst.height > 0 && ac.width == dst.width && ac.height == dst.height
) NY_PRE(alpha_q3 >= -cfl_max_alpha && alpha_q3 <= cfl_max_alpha);

} // namespace avx2

// The AVX-512 variants (cfl_avx512.cpp): the same contracts and output; blocks narrower than
// 32 chroma samples run the AVX2 ones.
namespace avx512 {

void subsample_luma(ConstPlaneView luma, PlaneView out_q3, ChromaFormat format, CflFilter filter) NY_PRE(
    is_cfl_luma_region(luma, format)
) NY_PRE(out_q3.width == (luma.width >> subsampling_x(format))) NY_PRE(out_q3.height == (luma.height >> subsampling_y(format)));

void subtract_luma_average(ConstPlaneView src_q3, CflAcView ac, int average_q3) NY_PRE(
    src_q3.width > 0 && src_q3.height > 0 && src_q3.width <= cfl_max_luma_size
    && src_q3.height <= cfl_max_luma_size
) NY_PRE(ac.width == src_q3.width && ac.height == src_q3.height) NY_PRE(average_q3 >= 0 && average_q3 <= cfl_max_luma_q3);

void predict_cfl(ConstCflAcView ac, PlaneView dst, int alpha_q3, BitDepth depth) NY_PRE(
    dst.width > 0 && dst.height > 0 && ac.width == dst.width && ac.height == dst.height
) NY_PRE(alpha_q3 >= -cfl_max_alpha && alpha_q3 <= cfl_max_alpha);

} // namespace avx512

// AVM: derive_linear_parameters_alpha. Spec 7.13.5, implicitAlpha: the slope of the
// least-squares line y = alpha * x + beta from the sums over `count` points. `shift` is
// 3 + cfl_add_bits_alpha for CfL. The sums must fit 32 bits, as in AVM; the products of two
// sums inside are 64 bits.
[[nodiscard]] int derive_linear_parameters_alpha(
    int sum_x,
    int sum_y,
    int sum_xx,
    int sum_xy,
    int count,
    int shift
) NY_PRE(count >= 0 && shift >= 0 && shift <= 14);

// AVM: cfl_derive_block_implicit_scaling_factor. Alpha of the line that maps the luma samples
// `luma_q3 >> 3` to the chroma samples over a whole block (encoder analysis). Both views have
// the same size. The sums must fit 32 bits: the count times the square of the largest sample
// of `depth` must not exceed INT32_MAX, which AVM leaves unchecked.
[[nodiscard]] int
derive_block_alpha(ConstPlaneView luma_q3, ConstPlaneView chroma, BitDepth depth) NY_PRE(
    luma_q3.width > 0 && luma_q3.height > 0 && luma_q3.width == chroma.width
    && luma_q3.height == chroma.height
) NY_PRE(static_cast<int64_t>(luma_q3.width) * luma_q3.height * max_sample(depth) * max_sample(depth) <= std::numeric_limits<int32_t>::max());

// The widest and tallest chroma block that may use chroma from luma (spec cflAllowed).
inline constexpr int cfl_max_chroma_size = 64;

// AVM: NUM_REF_SAM_CFL. Neighbouring samples a derived alpha fits its line to.
inline constexpr int cfl_reference_samples = 8;

// A chroma from luma transform block and what spec 7.13.5 reads around it.
struct CflPlace {
    // startX and startY: the top-left sample in the chroma plane. The size is the transform
    // block's, which is the whole chroma block.
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
    ChromaFormat format = ChromaFormat::Yuv420;
    CflFilter filter = CflFilter::Default;
    BitDepth depth = BitDepth::Eight;
    // AvailUChroma and AvailLChroma.
    bool have_above = false;
    bool have_left = false;
    // sbTop: the luma row of the top of the superblock.
    int superblock_top = 0;
    // MiCols * MI_SIZE and MiRows * MI_SIZE: luma beyond them is not read.
    int coded_width = 0;
    int coded_height = 0;
};

[[nodiscard]] constexpr bool is_valid(CflPlace const& place) {
    int const ssx = subsampling_x(place.format);
    int const ssy = subsampling_y(place.format);
    return place.format != ChromaFormat::Yuv400 && place.width >= 4 && place.height >= 4
           && place.width <= cfl_max_chroma_size && place.height <= cfl_max_chroma_size
           && place.x >= 0 && place.y >= 0 && place.superblock_top >= 0
           && place.superblock_top <= shl(place.y, ssy) && place.coded_width > shl(place.x, ssx)
           && place.coded_height > shl(place.y, ssy);
}

// Spec 7.13.5: lumaAvg, lumaAbove and lumaLeft.
struct CflNeighbours {
    // lumaAvg, with 3 fractional bits.
    int luma_average_q3 = 0;
    // lumaAbove and lumaLeft: the filtered luma above and left of each chroma column and row,
    // without fractional bits; 0 where the spec leaves them 0 (every second entry when the
    // block is wider or taller than 32, or the whole side when it is not available).
    std::array<int, cfl_max_chroma_size> above{};
    std::array<int, cfl_max_chroma_size> left{};
};

// Spec 7.13.5, the first part: the reconstructed luma above and left of the block, filtered
// to the chroma grid, and its average. `luma` is the luma plane in picture coordinates; the
// rows above the block and the columns left of it must be reconstructed where the place says
// they are available. AVM: cfl_implicit_fetch_neighbor_luma and cfl_calc_luma_dc, which repeat
// from `pd->dst.width`, the 8-aligned frame width, which is MiCols * MI_SIZE.
[[nodiscard]] CflNeighbours cfl_neighbour_luma(ConstPlaneView luma, CflPlace const& place) NY_PRE(
    is_valid(place)
);

// Spec 7.13.5 implicitAlpha: the slope of the line through the neighbouring (luma, chroma)
// pairs, for the chroma plane `chroma` in picture coordinates. AVM:
// cfl_implicit_fetch_neighbor_chroma and cfl_derive_implicit_scaling_factor.
[[nodiscard]] int cfl_derived_alpha(
    ConstPlaneView chroma,
    CflPlace const& place,
    CflNeighbours const& neighbours
) NY_PRE(is_valid(place));

// Spec 7.13.8, get_division_scale_shift: `denom` is approximately 2^shift / scale * 2^16.
struct DivisionScale {
    int32_t scale;
    int shift;
};

// AVM: get_division_scale_shift. The spec returns only the scale and the shift; AVM also
// returns a rounding offset that nothing reads, which is left out. `denom` is at least 1.
[[nodiscard]] DivisionScale get_division_scale_shift(uint32_t denom) NY_PRE(denom >= 1);

// AVM: mul_fixed32_adapt. Spec 7.13.6. About `(a * b) >> shift`, rounded to nearest with ties
// away from zero, using only 32-bit intermediates: operands that are too wide lose their low
// bits first. Returns 0 if the remaining shift is above 29. `a` and `b` are not INT32_MIN
// (AVM negates them).
[[nodiscard]] int32_t mul_fixed32_adapt(int32_t a, int32_t b, int shift) NY_PRE(
    a != std::numeric_limits<int32_t>::min() && b != std::numeric_limits<int32_t>::min()
);

// ---- Multi-hypothesis cross-component prediction (MHCCP, cfl_index CFL_MULTI)

// The widest and tallest MHCCP chroma block (is_mhccp_allowed).
inline constexpr int mhccp_max_chroma_size = 32;

// CflRef: at most 128 luma samples each way, on the chroma grid.
inline constexpr int mhccp_reference_size = 64;

// AVM: MHCCP_NUM_PARAMS. The terms: a luma sample, its square, and a constant.
inline constexpr int mhccp_parameter_count = 3;

// cfl_mh_dir: whether the first term is the co-located luma sample (0), the one above it (1)
// or the one left of it (2).
inline constexpr int mhccp_directions = 3;

// Where an MHCCP block lies and what is decoded around it.
struct MhccpPlace {
    // The transform block, which is the whole chroma block, as for CfL. `coded_width` and
    // `coded_height` are not read: the reference stops at the tile instead.
    CflPlace block;
    // pxTopRight and pxBotLeft: the chroma samples above-right and below-left that are decoded
    // (IntraNeighbours::above_right and below_left).
    int above_right = 0;
    int below_left = 0;
    // MiColEnd * MI_SIZE and MiRowEnd * MI_SIZE: the end of the tile, in luma samples.
    int tile_right = 0;
    int tile_bottom = 0;
};

[[nodiscard]] constexpr bool is_valid(MhccpPlace const& place) {
    CflPlace const& b = place.block;
    int const ssx = subsampling_x(b.format);
    int const ssy = subsampling_y(b.format);
    return b.format != ChromaFormat::Yuv400 && b.width >= 4 && b.height >= 4
           && b.width <= mhccp_max_chroma_size && b.height <= mhccp_max_chroma_size && b.x >= 0
           && b.y >= 0 && b.superblock_top >= 0 && b.superblock_top <= shl(b.y, ssy)
           && place.above_right >= 0 && place.above_right <= b.width && place.below_left >= 0
           && place.below_left <= b.height && place.tile_right >= shl(b.x + b.width, ssx)
           && place.tile_bottom >= shl(b.y + b.height, ssy);
}

// Spec 7.13.2.1, the arrays CflRef, on the chroma grid, row `i` and column `j` from (startX -
// CflLeft, startY - CflAbove).
using MhccpSamples = std::array<std::array<uint16_t, mhccp_reference_size>, mhccp_reference_size>;

// The extent of CflRef and CflRef[0], which U and V share.
struct MhccpReference {
    // CflAbove and CflLeft: 2 rows and columns of neighbours, or 0 where there are none.
    int above = 0;
    int left = 0;
    // Round2(CflRefWidth, SubsamplingX) and Round2(CflRefHeight, SubsamplingY): the extent.
    int width = 0;
    int height = 0;
    // CflRef[0]: the filtered luma of the block and its neighbours, 0 where it is not
    // available.
    MhccpSamples luma{};
};

// Spec 7.13.2.1: the extent of the reference and CflRef[0]. `luma` is the luma plane in
// picture coordinates, reconstructed in the block and wherever the place says a neighbour is.
// AVM: mhccp_implicit_fetch_neighbor_luma.
void mhccp_luma_reference(
    ConstPlaneView luma,
    MhccpPlace const& place,
    MhccpReference& out
) NY_PRE(is_valid(place));

// Spec 7.13.2.1: CflRef[plane] of the chroma plane `chroma`, in picture coordinates, for the
// `reference` of mhccp_luma_reference; written only where i < CflAbove or j < CflLeft. AVM:
// av2_mhccp_implicit_fetch_neighbor_chroma.
void mhccp_chroma_reference(
    ConstPlaneView chroma,
    MhccpPlace const& place,
    MhccpReference const& reference,
    MhccpSamples& out
) NY_PRE(is_valid(place));

using MhccpParameters = std::array<int32_t, mhccp_parameter_count>;

// Spec 7.13.7 and 7.13.8: the least-squares parameters of `direction` that map the luma of
// `reference` to `chroma` over the neighbours. AVM: av2_mhccp_derive_multi_param_hv.
[[nodiscard]] MhccpParameters mhccp_parameters(
    MhccpReference const& reference,
    MhccpSamples const& chroma,
    int direction,
    BitDepth depth
) NY_PRE(direction >= 0 && direction < mhccp_directions);

// Spec 7.13.6: predicts the block into `dst`, of the block's size. AVM: mhccp_predict_hv_hbd.
void predict_mhccp(MhccpReference const& reference, MhccpParameters const& parameters, int direction, PlaneView dst, BitDepth depth) NY_PRE(direction >= 0 && direction < mhccp_directions) NY_PRE(
    dst.width > 0 && dst.height > 0
) NY_PRE(reference.above + dst.height <= mhccp_reference_size) NY_PRE(reference.left + dst.width <= mhccp_reference_size);

// The type of `predict_mhccp` and of its variants.
using PredictMhccpFn = void (*)(
    MhccpReference const& reference,
    MhccpParameters const& parameters,
    int direction,
    PlaneView dst,
    BitDepth depth
);

// The AVX2 variant (mhccp_avx2.cpp) and the AVX-512 one (mhccp_avx512.cpp; blocks narrower than
// 16 samples run the AVX2 one): the same contract and output for a reference whose samples are at
// most the bit depth's maximum, as the filtered luma of a picture is.
namespace avx2 {

void predict_mhccp(MhccpReference const& reference, MhccpParameters const& parameters, int direction, PlaneView dst, BitDepth depth) NY_PRE(direction >= 0 && direction < mhccp_directions) NY_PRE(
    dst.width > 0 && dst.height > 0
) NY_PRE(reference.above + dst.height <= mhccp_reference_size) NY_PRE(reference.left + dst.width <= mhccp_reference_size);

} // namespace avx2

namespace avx512 {

void predict_mhccp(MhccpReference const& reference, MhccpParameters const& parameters, int direction, PlaneView dst, BitDepth depth) NY_PRE(direction >= 0 && direction < mhccp_directions) NY_PRE(
    dst.width > 0 && dst.height > 0
) NY_PRE(reference.above + dst.height <= mhccp_reference_size) NY_PRE(reference.left + dst.width <= mhccp_reference_size);

} // namespace avx512

} // namespace nyav2
