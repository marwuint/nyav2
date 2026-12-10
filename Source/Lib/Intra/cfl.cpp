// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/cfl.c, av2/common/cfl.h, av2/common/warped_motion.h
// (resolve_divisor_32_CfL).

#include "Intra/cfl.hpp"

#include "Common/bit_math.hpp"
#include "Common/divisor.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <utility>

namespace nyav2 {

namespace {

// AVM: MHCCP_DECIM_BITS, spec MHCCP_BITS.
constexpr int mhccp_bits = 16;

// AVM: DIV_PREC_BITS, DIV_PREC_BITS_POW2, DIV_SLOT_BITS.
constexpr int div_prec_bits = 14;
constexpr int div_slot_bits = 3;
constexpr int div_pow2_shift = 8;

// AVM: pow2W, pow2O and pow2B. Spec: Division_Pow2_W, Division_Pow2_O, Division_Pow2_B.
constexpr std::array<int, 8> pow2_w = {214, 153, 113, 86, 67, 53, 43, 35};
constexpr std::array<int, 8> pow2_o = {4822, 5952, 6624, 6792, 6408, 5424, 3792, 1466};
constexpr std::array<int, 8> pow2_b = {12784, 12054, 11670, 11583, 11764, 12195, 12870, 13782};

// Spec: `lumaX % 64 == 0` (clampX) and `lumaY % 64 == 0` (clampY); `index` counts from the start of
// the region.
[[nodiscard]] constexpr bool on_64_boundary(int index) {
    return index % 64 == 0;
}

// 4:2:0, `Default`: the 2x2 samples added and doubled.
void subsample_420_default(ConstPlaneView luma, PlaneView out) {
    for (int y = 0; y < out.height; ++y) {
        Sample const* const top = luma.row(2 * y).data();
        Sample const* const bottom = luma.row((2 * y) + 1).data();
        Sample* const dst = out.row(y).data();
        for (int x = 0; x < out.width; ++x) {
            int const i = 2 * x;
            dst[x] = static_cast<Sample>((top[i] + top[i + 1] + bottom[i] + bottom[i + 1]) * 2);
        }
    }
}

// 4:2:0, `Colocated`: top-left sample of the 2x2 weighted 4, its four neighbours 1.
void subsample_420_colocated(ConstPlaneView luma, PlaneView out) {
    for (int y = 0; y < out.height; ++y) {
        int const j = 2 * y;
        Sample const* const centre = luma.row(j).data();
        Sample const* const above = luma.row(on_64_boundary(j) ? j : j - 1).data();
        Sample const* const below = luma.row(j + 1).data();
        Sample* const dst = out.row(y).data();
        for (int x = 0; x < out.width; ++x) {
            int const i = 2 * x;
            int const left = on_64_boundary(i) ? i : i - 1;
            dst[x] = static_cast<Sample>(
                centre[left] + (4 * centre[i]) + centre[i + 1] + above[i] + below[i]
            );
        }
    }
}

// 4:2:0, `Filter121`: 1-2-1 along each of the two rows.
void subsample_420_121(ConstPlaneView luma, PlaneView out) {
    for (int y = 0; y < out.height; ++y) {
        Sample const* const top = luma.row(2 * y).data();
        Sample const* const bottom = luma.row((2 * y) + 1).data();
        Sample* const dst = out.row(y).data();
        for (int x = 0; x < out.width; ++x) {
            int const i = 2 * x;
            int const left = on_64_boundary(i) ? i : i - 1;
            dst[x] = static_cast<Sample>(
                top[left] + (2 * top[i]) + top[i + 1] + bottom[left] + (2 * bottom[i])
                + bottom[i + 1]
            );
        }
    }
}

void subsample_420(ConstPlaneView luma, PlaneView out, CflFilter filter) {
    switch (filter) {
    case CflFilter::Default:
        subsample_420_default(luma, out);
        break;
    case CflFilter::Filter121:
        subsample_420_121(luma, out);
        break;
    case CflFilter::Colocated:
        subsample_420_colocated(luma, out);
        break;
    }
}

// 4:2:2: AVM: cfl_adaptive_luma_subsampling_422_hbd_c.
void subsample_422(ConstPlaneView luma, PlaneView out, CflFilter filter) {
    for (int y = 0; y < out.height; ++y) {
        Sample const* const src = luma.row(y).data();
        Sample* const dst = out.row(y).data();
        for (int x = 0; x < out.width; ++x) {
            int const i = 2 * x;
            switch (filter) {
            case CflFilter::Filter121: {
                int const left = on_64_boundary(i) ? i : i - 1;
                dst[x] = static_cast<Sample>((src[left] + (2 * src[i]) + src[i + 1]) * 2);
                break;
            }
            case CflFilter::Colocated:
                dst[x] = static_cast<Sample>(src[i] * 8);
                break;
            case CflFilter::Default:
                dst[x] = static_cast<Sample>((src[i] + src[i + 1]) * 4);
                break;
            }
        }
    }
}

// AVM: cfl_luma_subsampling_444_hbd_c.
void subsample_444(ConstPlaneView luma, PlaneView out) {
    for (int y = 0; y < out.height; ++y) {
        Sample const* const src = luma.row(y).data();
        Sample* const dst = out.row(y).data();
        for (int x = 0; x < out.width; ++x) {
            dst[x] = static_cast<Sample>(src[x] * pow2(cfl_luma_fraction_bits));
        }
    }
}

// Spec 7.13.5: Cfl_Filters_420 and Cfl_Filters_422, by filter, dy + subY and dx + subX.
constexpr std::array<std::array<std::array<int, 3>, 3>, 3> filters_420{
    {
        {{{0, 0, 0}, {0, 2, 2}, {0, 2, 2}}},
        {{{0, 0, 0}, {1, 2, 1}, {1, 2, 1}}},
        {{{0, 1, 0}, {1, 4, 1}, {0, 1, 0}}},
    },
};
constexpr std::array<std::array<int, 3>, 3> filters_422{{{0, 4, 4}, {2, 4, 2}, {0, 8, 0}}};

// The spec's `t`: the luma around one chroma position filtered to 3 fractional bits.
// `row(dy)` and `column(dx)` are the luma row and column read at each offset.
template<typename Row, typename Column>
[[nodiscard]] int filtered_luma(
    ConstPlaneView luma,
    CflPlace const& place,
    Row row,
    Column column
) {
    int const ssx = subsampling_x(place.format);
    int const ssy = subsampling_y(place.format);
    auto const filter = static_cast<size_t>(place.filter);
    int t = 0;
    for (int dy = -ssy; dy <= ssy; ++dy) {
        for (int dx = -ssx; dx <= ssx; ++dx) {
            int const v = luma.row(row(dy))[static_cast<size_t>(column(dx))];
            auto const fy = static_cast<size_t>(dy) + static_cast<size_t>(ssy);
            auto const fx = static_cast<size_t>(dx) + static_cast<size_t>(ssx);
            if (ssx != 0 && ssy != 0) {
                t += filters_420[filter][fy][fx] * v;
            } else if (ssx != 0) {
                t += filters_422[filter][fx] * v;
            } else {
                t += 8 * v;
            }
        }
    }
    return t;
}

// The neighbouring chroma of one side, with the spec's repeat past the coded picture: `count`
// samples, `inside` of them read by `read(k)`.
template<typename Read>
void neighbour_chroma(std::span<int> samples, int inside, BitDepth depth, Read read) {
    int previous = pow2(static_cast<int>(depth) - 1);
    for (int k = 0; std::cmp_less(k, samples.size()); ++k) {
        int const sample = k < inside ? read(k) : previous;
        samples[static_cast<size_t>(k)] = sample;
        previous = sample;
    }
}

} // namespace

CflNeighbours cfl_neighbour_luma(ConstPlaneView luma, CflPlace const& place) {
    int const ssx = subsampling_x(place.format);
    int const ssy = subsampling_y(place.format);
    int const x = shl(place.x, ssx);
    int const y = shl(place.y, ssy);
    int const mid = pow2(static_cast<int>(place.depth) - 1);
    CflNeighbours out;
    int sum = 0;
    int count = 0;
    if (place.have_above) {
        int const step = place.width > 32 ? 2 : 1;
        int const inside = asr(place.coded_width - x, ssx);
        int previous = mid;
        for (int i = 0; i < place.width; ++i) {
            int t = previous;
            if (i < inside) {
                t = filtered_luma(
                    luma,
                    place,
                    [&](int dy) {
                        return std::max(place.superblock_top - 1, y - 1 - ssy + dy);
                    },
                    [&](int dx) {
                        return x + std::max(0, shl(i, ssx) + dx);
                    }
                );
            }
            if (i % step == 0) {
                sum += t;
                out.above[static_cast<size_t>(i)] = asr(t, cfl_luma_fraction_bits);
            }
            previous = t;
        }
        count += place.width / step;
    }
    if (place.have_left) {
        int const step = place.height > 32 ? 2 : 1;
        int const inside = asr(place.coded_height - y, ssy);
        int previous = mid;
        for (int j = 0; j < place.height; ++j) {
            int t = previous;
            if (j < inside) {
                t = filtered_luma(
                    luma,
                    place,
                    [&](int dy) {
                        return y + std::max(0, shl(j, ssy) + dy);
                    },
                    [&](int dx) {
                        return x - 1 - ssx + dx;
                    }
                );
            }
            if (j % step == 0) {
                sum += t;
                out.left[static_cast<size_t>(j)] = asr(t, cfl_luma_fraction_bits);
            }
            previous = t;
        }
        count += place.height / step;
    }
    out.luma_average_q3 = 8 * pow2(static_cast<int>(place.depth) - 1);
    if (count > 0) {
        // Spec approx_divide: Round2(num * scale, shift) with resolve_divisor.
        int shift = 0;
        int const scale = detail::resolve_divisor_32(static_cast<uint32_t>(count), shift);
        // sum and scale are not negative.
        uint64_t const scaled = (static_cast<uint64_t>(sum) * static_cast<uint64_t>(scale))
                                + ((uint64_t{1} << static_cast<unsigned>(shift)) >> 1U);
        int const limit = (8 * pow2(static_cast<int>(place.depth))) - 1;
        out.luma_average_q3 =
            std::min(limit, static_cast<int>(scaled >> static_cast<unsigned>(shift)));
    }
    return out;
}

int cfl_derived_alpha(
    ConstPlaneView chroma,
    CflPlace const& place,
    CflNeighbours const& neighbours
) {
    int above = 0;
    int left = 0;
    if (place.have_above && place.have_left) {
        if (place.width > place.height * 2) {
            above = cfl_reference_samples;
        } else if (place.height > place.width * 2) {
            left = cfl_reference_samples;
        } else {
            above = cfl_reference_samples / 2;
            left = cfl_reference_samples / 2;
        }
    } else {
        above = place.have_above ? cfl_reference_samples : 0;
        left = place.have_left ? cfl_reference_samples : 0;
    }
    above = std::min(above, place.width);
    left = std::min(left, place.height);
    int const ssx = subsampling_x(place.format);
    int const ssy = subsampling_y(place.format);
    int count = 0;
    int sum_x = 0;
    int sum_y = 0;
    int sum_xy = 0;
    int sum_xx = 0;
    std::array<int, cfl_max_chroma_size> samples{};
    auto const add = [&](int luma, int sample) {
        sum_x += luma;
        sum_y += sample;
        sum_xy += luma * sample;
        sum_xx += luma * luma;
        ++count;
    };
    if (above > 0) {
        int const step = place.width / above;
        neighbour_chroma(
            std::span{samples}.first(static_cast<size_t>(place.width)),
            asr(place.coded_width, ssx) - place.x,
            place.depth,
            [&](int i) {
                auto const column = static_cast<size_t>(place.x) + static_cast<size_t>(i);
                return static_cast<int>(chroma.row(place.y - 1)[column]);
            }
        );
        for (int i = step / 2; i < place.width; i += step) {
            add(neighbours.above[static_cast<size_t>(i)], samples[static_cast<size_t>(i)]);
        }
    }
    if (left > 0) {
        int const step = place.height / left;
        neighbour_chroma(
            std::span{samples}.first(static_cast<size_t>(place.height)),
            asr(place.coded_height, ssy) - place.y,
            place.depth,
            [&](int j) {
                return int{chroma.row(place.y + j)[static_cast<size_t>(place.x - 1)]};
            }
        );
        for (int j = step / 2; j < place.height; j += step) {
            add(neighbours.left[static_cast<size_t>(j)], samples[static_cast<size_t>(j)]);
        }
    }
    return derive_linear_parameters_alpha(
        sum_x,
        sum_y,
        sum_xx,
        sum_xy,
        count,
        cfl_luma_fraction_bits + cfl_add_bits_alpha
    );
}

void subsample_luma(ConstPlaneView luma, PlaneView out_q3, ChromaFormat format, CflFilter filter) {
    switch (format) {
    case ChromaFormat::Yuv420:
        subsample_420(luma, out_q3, filter);
        break;
    case ChromaFormat::Yuv422:
        subsample_422(luma, out_q3, filter);
        break;
    case ChromaFormat::Yuv444:
        subsample_444(luma, out_q3);
        break;
    case ChromaFormat::Yuv400:
        break;
    }
}

void subtract_block_average(ConstPlaneView src_q3, CflAcView ac) {
    int const count = src_q3.width * src_q3.height;
    int sum = count / 2;
    for (int y = 0; y < src_q3.height; ++y) {
        for (Sample const v : src_q3.row(y)) {
            sum += v;
        }
    }
    int const average = asr(sum, std::countr_zero(static_cast<unsigned>(count)));
    subtract_luma_average(src_q3, ac, average);
}

void subtract_luma_average(ConstPlaneView src_q3, CflAcView ac, int average_q3) {
    for (int y = 0; y < src_q3.height; ++y) {
        Sample const* const src = src_q3.row(y).data();
        int16_t* const dst = ac.row(y).data();
        for (int x = 0; x < src_q3.width; ++x) {
            dst[x] = static_cast<int16_t>(src[x] - average_q3);
        }
    }
}

int cfl_alpha_from_index(uint8_t alpha_index, int joint_sign, CflPlane plane) {
    // Spec: signU = (cfl_alpha_signs + 1) / 3, signV = (cfl_alpha_signs + 1) % 3.
    int const sign_u = (joint_sign + 1) / 3;
    int const sign_v = (joint_sign + 1) % 3;
    auto const sign = static_cast<CflSign>(plane == CflPlane::U ? sign_u : sign_v);
    if (sign == CflSign::Zero) {
        return 0;
    }
    int const magnitude =
        plane == CflPlane::U ? alpha_index / cfl_alphabet_size : alpha_index % cfl_alphabet_size;
    return sign == CflSign::Pos ? magnitude + 1 : -magnitude - 1;
}

void predict_cfl(ConstCflAcView ac, PlaneView dst, int alpha_q3, BitDepth depth) {
    int const max = max_sample(depth);
    // Q3 alpha times Q3 luma is Q6; the extra alpha bits add `cfl_add_bits_alpha`.
    int const scaled_shift = 6 + cfl_add_bits_alpha;
    for (int y = 0; y < dst.height; ++y) {
        int16_t const* const src = ac.row(y).data();
        Sample* const out = dst.row(y).data();
        for (int x = 0; x < dst.width; ++x) {
            int const scaled = round_shift_signed(alpha_q3 * src[x], scaled_shift);
            out[x] = static_cast<Sample>(std::clamp(scaled + out[x], 0, max));
        }
    }
}

int derive_linear_parameters_alpha(
    int sum_x,
    int sum_y,
    int sum_xx,
    int sum_xy,
    int count,
    int shift
) {
    if (count == 0) {
        return 0;
    }
    int const der = sum_xx - static_cast<int32_t>(static_cast<int64_t>(sum_x) * sum_x / count);
    int const nor = sum_xy - static_cast<int32_t>(static_cast<int64_t>(sum_x) * sum_y / count);
    if (der == 0 || nor == 0) {
        return 0;
    }
    return resolve_division(nor, der, shift);
}

int derive_block_alpha(ConstPlaneView luma_q3, ConstPlaneView chroma, BitDepth /*depth*/) {
    int sum_x = 0;
    int sum_y = 0;
    int sum_xy = 0;
    int sum_xx = 0;
    for (int y = 0; y < luma_q3.height; ++y) {
        Sample const* const l = luma_q3.row(y).data();
        Sample const* const c = chroma.row(y).data();
        for (int x = 0; x < luma_q3.width; ++x) {
            int const luma = l[x] / pow2(cfl_luma_fraction_bits);
            sum_x += luma;
            sum_y += c[x];
            sum_xy += luma * c[x];
            sum_xx += luma * luma;
        }
    }
    int const count = luma_q3.width * luma_q3.height;
    return derive_linear_parameters_alpha(
        sum_x,
        sum_y,
        sum_xx,
        sum_xy,
        count,
        cfl_luma_fraction_bits + cfl_add_bits_alpha
    );
}

DivisionScale get_division_scale_shift(uint32_t denom) {
    int const shift = std::bit_width(denom) - 1;
    // Spec: Clip3(1, 32767, Round2(denom << DIV_PREC_BITS, shift)). Done in 64 bits: AVM adds
    // the rounding bias to a 32-bit denominator, which wraps for denom >= 2^32 - 2^16.
    uint64_t const scaled = static_cast<uint64_t>(denom) << static_cast<unsigned>(div_prec_bits);
    uint64_t const rounded = shift == 0
                                 ? scaled
                                 : (scaled + (uint64_t{1} << static_cast<unsigned>(shift - 1)))
                                       >> static_cast<unsigned>(shift);
    auto const clipped = static_cast<int>(std::clamp<uint64_t>(
        rounded,
        1,
        (uint64_t{1} << static_cast<unsigned>(div_prec_bits + 1)) - 1
    ));
    // The fractional part: the bits below the leading one of the normalised denominator.
    int const norm_diff = clipped % pow2(div_prec_bits);
    auto const index = static_cast<size_t>(norm_diff / pow2(div_prec_bits - div_slot_bits));
    int const offset = norm_diff - pow2_o[index];
    int const scale =
        ((pow2_w[index] * ((offset * offset) / pow2(div_prec_bits))) / pow2(div_pow2_shift))
        - asr(offset, 1) + pow2_b[index];
    return {.scale = scale * pow2(mhccp_bits - div_prec_bits), .shift = shift};
}

int32_t mul_fixed32_adapt(int32_t a, int32_t b, int shift) {
    // Number of bits of the magnitude; zero counts as one bit.
    auto const bits = [](int32_t v) {
        return std::bit_width(static_cast<uint32_t>(v < 0 ? -v : v) | 1U);
    };
    // Keep the product within 29 bits, so that it and the rounding bias fit 32 bits.
    constexpr int bits_limit = 29;
    int const need = std::max(0, bits(a) + bits(b) - bits_limit);
    int const drop_a = need / 2;
    int const drop_b = need - drop_a;
    int const adjusted_shift = shift - (drop_a + drop_b);
    int32_t const product = asr(a, drop_a) * asr(b, drop_b);
    if (adjusted_shift <= 0) {
        return product;
    }
    if (adjusted_shift > bits_limit) {
        return 0;
    }
    auto const bias = uint32_t{1} << static_cast<unsigned>(adjusted_shift - 1);
    if (product >= 0) {
        return static_cast<int32_t>(
            (static_cast<uint32_t>(product) + bias) >> static_cast<unsigned>(adjusted_shift)
        );
    }
    return -static_cast<int32_t>(
        (static_cast<uint32_t>(-product) + bias) >> static_cast<unsigned>(adjusted_shift)
    );
}

} // namespace nyav2
