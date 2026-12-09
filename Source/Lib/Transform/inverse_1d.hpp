#pragma once

#include "Common/sample.hpp"
#include "Globals/contracts.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

// 1D inverse transform kernel families, in the order of AVM's `tx_type_index`.
enum class Kernel1d : uint8_t {
    Dct2,
    Idtx,
    Adst,
    Fdst,
    Ddtx,
    Fddt,
};

// Transform lengths each family is defined for. DCT2 and IDTX stop at 32 (a 64-point
// transform is a 32-point one with the upper half of the input zero). The other families
// stop at 16.
[[nodiscard]] constexpr bool kernel_supports_size(Kernel1d const kernel, int const size) {
    bool const power_of_two_up_to_16 = size == 4 || size == 8 || size == 16;
    if (kernel == Kernel1d::Dct2 || kernel == Kernel1d::Idtx) {
        return power_of_two_up_to_16 || size == 32;
    }
    return power_of_two_up_to_16;
}

// Arguments shared by every kernel, with the meaning they have upstream.
//
// `line` input vectors of `size` coefficients are transformed, but only the first
// `line - skip_line` are read. Output `k` of vector `i` lands in `dst[k * line + i]`, so
// the result is the transpose of the input layout. Every output is clamped to
// [coef_min, coef_max] after rounding with `shift`.
struct Inverse1dParams {
    int shift;
    int line;
    int skip_line;
    // Unused by the C kernels (upstream ignores it too); kept so the signature is stable
    // for SIMD versions that read it.
    int zero_line;
    int coef_min;
    int coef_max;
};

// Each kernel reads `size * (line - skip_line)` values from `src` and writes the
// `size * (line - skip_line)` outputs described above into `dst`. Rows of `dst` beyond
// `line - skip_line` are not touched.
//
// `src` and `dst` must not overlap. The caller keeps intermediate values inside the range
// AVM guarantees (coefficients clamped to bit depth + 8 bits), which is what keeps the
// int arithmetic from overflowing, exactly as upstream.

// Upstream: inv_txfm_dct2_size{4,8,16,32}_c.
void inverse_dct2(int size, std::span<Coeff const> src, std::span<Coeff> dst, Inverse1dParams const& p) NY_PRE(kernel_supports_size(Kernel1d::Dct2, size)) NY_PRE(p.shift >= 1 && p.shift < 31) NY_PRE(
    p.line >= 1 && p.line >= p.skip_line
) NY_PRE(p.skip_line >= 0 && p.coef_min <= p.coef_max) NY_PRE(src.size() >= static_cast<size_t>(size * (p.line - p.skip_line))) NY_PRE(dst.size() >= static_cast<size_t>(size * p.line));

// Upstream: inv_txfm_idtx_size{4,8,16,32}_c. Scales by 128, 181, 256, 362.
void inverse_idtx(int size, std::span<Coeff const> src, std::span<Coeff> dst, Inverse1dParams const& p) NY_PRE(kernel_supports_size(Kernel1d::Idtx, size)) NY_PRE(p.shift >= 1 && p.shift < 31) NY_PRE(
    p.line >= 1 && p.line >= p.skip_line
) NY_PRE(p.skip_line >= 0 && p.coef_min <= p.coef_max) NY_PRE(src.size() >= static_cast<size_t>(size * (p.line - p.skip_line))) NY_PRE(dst.size() >= static_cast<size_t>(size * p.line));

// Upstream: inv_txfm_adst_size{4,8,16}_c.
void inverse_adst(int size, std::span<Coeff const> src, std::span<Coeff> dst, Inverse1dParams const& p) NY_PRE(kernel_supports_size(Kernel1d::Adst, size)) NY_PRE(p.shift >= 1 && p.shift < 31) NY_PRE(
    p.line >= 1 && p.line >= p.skip_line
) NY_PRE(p.skip_line >= 0 && p.coef_min <= p.coef_max) NY_PRE(src.size() >= static_cast<size_t>(size * (p.line - p.skip_line))) NY_PRE(dst.size() >= static_cast<size_t>(size * p.line));

// Upstream: inv_txfm_fdst_size{4,8,16}_c.
void inverse_fdst(int size, std::span<Coeff const> src, std::span<Coeff> dst, Inverse1dParams const& p) NY_PRE(kernel_supports_size(Kernel1d::Fdst, size)) NY_PRE(p.shift >= 1 && p.shift < 31) NY_PRE(
    p.line >= 1 && p.line >= p.skip_line
) NY_PRE(p.skip_line >= 0 && p.coef_min <= p.coef_max) NY_PRE(src.size() >= static_cast<size_t>(size * (p.line - p.skip_line))) NY_PRE(dst.size() >= static_cast<size_t>(size * p.line));

// Upstream: inv_txfm_ddtx_size{4,8,16}_c.
void inverse_ddtx(int size, std::span<Coeff const> src, std::span<Coeff> dst, Inverse1dParams const& p) NY_PRE(kernel_supports_size(Kernel1d::Ddtx, size)) NY_PRE(p.shift >= 1 && p.shift < 31) NY_PRE(
    p.line >= 1 && p.line >= p.skip_line
) NY_PRE(p.skip_line >= 0 && p.coef_min <= p.coef_max) NY_PRE(src.size() >= static_cast<size_t>(size * (p.line - p.skip_line))) NY_PRE(dst.size() >= static_cast<size_t>(size * p.line));

// Upstream: inv_txfm_fddt_size{4,8,16}_c (the DDTX matrix read with reversed columns).
void inverse_fddt(int size, std::span<Coeff const> src, std::span<Coeff> dst, Inverse1dParams const& p) NY_PRE(kernel_supports_size(Kernel1d::Fddt, size)) NY_PRE(p.shift >= 1 && p.shift < 31) NY_PRE(
    p.line >= 1 && p.line >= p.skip_line
) NY_PRE(p.skip_line >= 0 && p.coef_min <= p.coef_max) NY_PRE(src.size() >= static_cast<size_t>(size * (p.line - p.skip_line))) NY_PRE(dst.size() >= static_cast<size_t>(size * p.line));

// Upstream: inv_transform_1d_c, with the family and size given directly.
void inverse_transform_1d(
    Kernel1d kernel,
    int size,
    std::span<Coeff const> src,
    std::span<Coeff> dst,
    Inverse1dParams const& p
) NY_PRE(kernel_supports_size(kernel, size));

} // namespace nyav2
