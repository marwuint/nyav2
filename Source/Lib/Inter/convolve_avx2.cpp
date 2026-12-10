// AVX2 variants of the sub-pixel filter passes (AV2 spec 7.13.3.18). The scalar kernels in
// convolve.cpp are the specification; these give the same output for every input at 8 and 10
// bits and hand a 12-bit call to them.
//
// Both passes multiply 16-bit values by 16-bit taps with `madd`, which sums two products into
// 32 bits exactly: a sample or an intermediate value and a tap each fit 16 bits, and a sum of
// eight products fits 32. The rounding is the scalar `round2` (add half, arithmetic shift).
// Every load reads only samples of the views: the horizontal pass loads the samples past a
// group of outputs from where they end, never one element further.

#include "Common/sample.hpp"
#include "Dsp/simd_avx2.hpp"
#include "Inter/convolve.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/interp_filters.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX2 file.
// NOLINTBEGIN(bugprone-signed-bitwise, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

// The taps as four pairs, (k0, k1) to (k6, k7), each pair repeated in every 32-bit lane.
struct TapPairs {
    __m256i k01;
    __m256i k23;
    __m256i k45;
    __m256i k67;
};

TapPairs tap_pairs(SubpelKernel kernel) {
    __m128i const taps = _mm_loadu_si128(reinterpret_cast<__m128i const*>(kernel.data()));
    __m256i const both = _mm256_broadcastsi128_si256(taps);
    return {
        .k01 = _mm256_shuffle_epi32(both, 0x00),
        .k23 = _mm256_shuffle_epi32(both, 0x55),
        .k45 = _mm256_shuffle_epi32(both, 0xAA),
        .k67 = _mm256_shuffle_epi32(both, 0xFF),
    };
}

__m256i round_shift(__m256i sum, __m256i half, __m128i shift) {
    return _mm256_sra_epi32(_mm256_add_epi32(sum, half), shift);
}

__m128i round_shift(__m128i sum, __m128i half, __m128i shift) {
    return _mm_sra_epi32(_mm_add_epi32(sum, half), shift);
}

// Horizontal pass: per 128-bit lane, `lo` holds the samples w0..w7 of a run and `hi` w8..w14
// (the 16th element is never used). Returns the eight int16 outputs of the run, rounded.
__m256i horizontal_16(__m256i lo, __m256i hi, TapPairs const& k, __m256i half, __m128i shift) {
    __m256i const even = _mm256_add_epi32(
        _mm256_add_epi32(
            _mm256_madd_epi16(lo, k.k01),
            _mm256_madd_epi16(_mm256_alignr_epi8(hi, lo, 4), k.k23)
        ),
        _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_alignr_epi8(hi, lo, 8), k.k45),
            _mm256_madd_epi16(_mm256_alignr_epi8(hi, lo, 12), k.k67)
        )
    );
    __m256i const odd = _mm256_add_epi32(
        _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_alignr_epi8(hi, lo, 2), k.k01),
            _mm256_madd_epi16(_mm256_alignr_epi8(hi, lo, 6), k.k23)
        ),
        _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_alignr_epi8(hi, lo, 10), k.k45),
            _mm256_madd_epi16(_mm256_alignr_epi8(hi, lo, 14), k.k67)
        )
    );
    __m256i const e = round_shift(even, half, shift);
    __m256i const o = round_shift(odd, half, shift);
    // (e0, o1, e2, o3) and (e4, o5, e6, o7): outputs 0 to 7 in order once packed.
    return _mm256_packs_epi32(_mm256_unpacklo_epi32(e, o), _mm256_unpackhi_epi32(e, o));
}

__m128i horizontal_8(__m128i lo, __m128i hi, TapPairs const& k, __m128i half, __m128i shift) {
    auto const k01 = _mm256_castsi256_si128(k.k01);
    auto const k23 = _mm256_castsi256_si128(k.k23);
    auto const k45 = _mm256_castsi256_si128(k.k45);
    auto const k67 = _mm256_castsi256_si128(k.k67);
    __m128i const even = _mm_add_epi32(
        _mm_add_epi32(_mm_madd_epi16(lo, k01), _mm_madd_epi16(_mm_alignr_epi8(hi, lo, 4), k23)),
        _mm_add_epi32(
            _mm_madd_epi16(_mm_alignr_epi8(hi, lo, 8), k45),
            _mm_madd_epi16(_mm_alignr_epi8(hi, lo, 12), k67)
        )
    );
    __m128i const odd = _mm_add_epi32(
        _mm_add_epi32(
            _mm_madd_epi16(_mm_alignr_epi8(hi, lo, 2), k01),
            _mm_madd_epi16(_mm_alignr_epi8(hi, lo, 6), k23)
        ),
        _mm_add_epi32(
            _mm_madd_epi16(_mm_alignr_epi8(hi, lo, 10), k45),
            _mm_madd_epi16(_mm_alignr_epi8(hi, lo, 14), k67)
        )
    );
    __m128i const e = round_shift(even, half, shift);
    __m128i const o = round_shift(odd, half, shift);
    return _mm_packs_epi32(_mm_unpacklo_epi32(e, o), _mm_unpackhi_epi32(e, o));
}

} // namespace

void convolve_horizontal(
    ConstPlaneView src,
    SubpelKernel kernel,
    InterIntermediateView dst,
    BitDepth depth
) {
    if (depth == BitDepth::Twelve) {
        nyav2::convolve_horizontal(src, kernel, dst, depth);
        return;
    }
    int const round0 = inter_rounding(depth, false).round0;
    TapPairs const k = tap_pairs(kernel);
    __m256i const half = _mm256_set1_epi32(1 << (round0 - 1));
    __m128i const shift = _mm_cvtsi32_si128(round0);
    __m128i const half_128 = _mm256_castsi256_si128(half);
    int const width = dst.width;
    for (int r = 0; r < dst.height; ++r) {
        Sample const* const in = src.data + (r * src.stride);
        InterIntermediate* const out = dst.data + (r * dst.stride);
        int c = 0;
        // Outputs c to c + 15 read samples c to c + 22. The second load ends there: it reads
        // c + 7 to c + 22 and moves them one place down, so that per lane it holds the samples
        // after the first load's.
        for (; c + 16 <= width; c += 16) {
            __m256i const lo = load_256(in + c);
            __m256i const tail = load_256(in + c + 7);
            __m256i const hi =
                _mm256_alignr_epi8(_mm256_permute2x128_si256(tail, tail, 0x81), tail, 2);
            store_256(out + c, horizontal_16(lo, hi, k, half, shift));
        }
        // Outputs c to c + 7 read samples c to c + 14.
        if (c + 8 <= width) {
            __m128i const lo = load_128(in + c);
            __m128i const hi = _mm_srli_si128(load_128(in + c + 7), 2);
            store_128(out + c, horizontal_8(lo, hi, k, half_128, shift));
            c += 8;
        }
        // Outputs c to c + 3 read samples c to c + 10.
        if (c + 4 <= width) {
            __m128i const lo = load_128(in + c);
            __m128i const hi = _mm_srli_si128(load_64(in + c + 7), 2);
            store_64(out + c, horizontal_8(lo, hi, k, half_128, shift));
            c += 4;
        }
        for (; c < width; ++c) {
            int32_t sum = 0;
            for (int t = 0; t < subpel_taps; ++t) {
                sum += kernel[static_cast<size_t>(t)] * in[c + t];
            }
            out[c] = static_cast<InterIntermediate>((sum + (1 << (round0 - 1))) >> round0);
        }
    }
}

namespace {

// The vertical pass over one run of columns: the eight rows from `p` (stride `stride`),
// interleaved in pairs and multiplied by the tap pairs. `lo` gets columns 0 to 3 of each lane
// (0-3 and 8-11 of a 16-column run), `hi` columns 4 to 7 (4-7 and 12-15).
struct VerticalSums {
    __m256i lo;
    __m256i hi;
};

VerticalSums vertical_16(InterIntermediate const* p, ptrdiff_t stride, TapPairs const& k) {
    __m256i const r0 = load_256(p);
    __m256i const r1 = load_256(p + stride);
    __m256i const r2 = load_256(p + (2 * stride));
    __m256i const r3 = load_256(p + (3 * stride));
    __m256i const r4 = load_256(p + (4 * stride));
    __m256i const r5 = load_256(p + (5 * stride));
    __m256i const r6 = load_256(p + (6 * stride));
    __m256i const r7 = load_256(p + (7 * stride));
    __m256i const lo = _mm256_add_epi32(
        _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_unpacklo_epi16(r0, r1), k.k01),
            _mm256_madd_epi16(_mm256_unpacklo_epi16(r2, r3), k.k23)
        ),
        _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_unpacklo_epi16(r4, r5), k.k45),
            _mm256_madd_epi16(_mm256_unpacklo_epi16(r6, r7), k.k67)
        )
    );
    __m256i const hi = _mm256_add_epi32(
        _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_unpackhi_epi16(r0, r1), k.k01),
            _mm256_madd_epi16(_mm256_unpackhi_epi16(r2, r3), k.k23)
        ),
        _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_unpackhi_epi16(r4, r5), k.k45),
            _mm256_madd_epi16(_mm256_unpackhi_epi16(r6, r7), k.k67)
        )
    );
    return {.lo = lo, .hi = hi};
}

// Eight columns (or four, with `load_64`), in the low lane only.
template<__m128i (*Load)(InterIntermediate const*)>
VerticalSums vertical_8(InterIntermediate const* p, ptrdiff_t stride, TapPairs const& k) {
    auto const row = [&](int t) {
        return _mm256_castsi128_si256(Load(p + (t * stride)));
    };
    __m256i const r0 = row(0);
    __m256i const r1 = row(1);
    __m256i const r2 = row(2);
    __m256i const r3 = row(3);
    __m256i const r4 = row(4);
    __m256i const r5 = row(5);
    __m256i const r6 = row(6);
    __m256i const r7 = row(7);
    __m256i const lo = _mm256_add_epi32(
        _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_unpacklo_epi16(r0, r1), k.k01),
            _mm256_madd_epi16(_mm256_unpacklo_epi16(r2, r3), k.k23)
        ),
        _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_unpacklo_epi16(r4, r5), k.k45),
            _mm256_madd_epi16(_mm256_unpacklo_epi16(r6, r7), k.k67)
        )
    );
    __m256i const hi = _mm256_add_epi32(
        _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_unpackhi_epi16(r0, r1), k.k01),
            _mm256_madd_epi16(_mm256_unpackhi_epi16(r2, r3), k.k23)
        ),
        _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_unpackhi_epi16(r4, r5), k.k45),
            _mm256_madd_epi16(_mm256_unpackhi_epi16(r6, r7), k.k67)
        )
    );
    return {.lo = lo, .hi = hi};
}

__m128i load_8_of(InterIntermediate const* p) {
    return load_128(p);
}

__m128i load_4_of(InterIntermediate const* p) {
    return load_64(p);
}

int32_t vertical_sum(InterIntermediate const* p, ptrdiff_t stride, SubpelKernel kernel) {
    int32_t sum = 0;
    for (int t = 0; t < subpel_taps; ++t) {
        sum += kernel[static_cast<size_t>(t)] * p[t * stride];
    }
    return sum;
}

// The vertical pass with `Out` storing a run: `store16(dst, lo, hi)` sixteen columns,
// `store8(dst, lo, hi)` eight, `store4(dst, lo)` four (the low lane of `lo` only), and
// `store1(dst, sum)` one scalar sum.
template<typename Out>
void vertical_pass(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    int width,
    int height,
    Out const& out
) {
    TapPairs const k = tap_pairs(kernel);
    ptrdiff_t const stride = src.stride;
    for (int r = 0; r < height; ++r) {
        InterIntermediate const* const in = src.data + (r * stride);
        int c = 0;
        for (; c + 16 <= width; c += 16) {
            VerticalSums const s = vertical_16(in + c, stride, k);
            out.store16(r, c, s.lo, s.hi);
        }
        if (c + 8 <= width) {
            VerticalSums const s = vertical_8<load_8_of>(in + c, stride, k);
            out.store8(r, c, s.lo, s.hi);
            c += 8;
        }
        if (c + 4 <= width) {
            VerticalSums const s = vertical_8<load_4_of>(in + c, stride, k);
            out.store4(r, c, s.lo);
            c += 4;
        }
        for (; c < width; ++c) {
            out.store1(r, c, vertical_sum(in + c, stride, kernel));
        }
    }
}

// Single prediction: Clip1(Round2(sum, InterRound1)) as 16-bit samples.
struct SingleOut {
    PlaneView dst;
    int round1 = 0;
    int max = 0;
    __m256i half{};
    __m128i shift{};
    __m256i max_value{};

    [[nodiscard]] __m256i pack(__m256i lo, __m256i hi) const {
        // packus saturates below 0; the minimum clips above the bit depth's maximum.
        return _mm256_min_epu16(
            _mm256_packus_epi32(round_shift(lo, half, shift), round_shift(hi, half, shift)),
            max_value
        );
    }

    void store16(int r, int c, __m256i lo, __m256i hi) const {
        store_256(dst.data + (r * dst.stride) + c, pack(lo, hi));
    }

    void store8(int r, int c, __m256i lo, __m256i hi) const {
        store_128(dst.data + (r * dst.stride) + c, _mm256_castsi256_si128(pack(lo, hi)));
    }

    void store4(int r, int c, __m256i lo) const {
        store_64(dst.data + (r * dst.stride) + c, _mm256_castsi256_si128(pack(lo, lo)));
    }

    void store1(int r, int c, int32_t sum) const {
        int32_t const v = (sum + (1 << (round1 - 1))) >> round1;
        dst.data[(r * dst.stride) + c] = static_cast<Sample>(std::clamp(v, 0, max));
    }
};

// Compound prediction: Round2(sum, InterRound1) as 32-bit values.
struct CompoundOut {
    InterPredView dst;
    int round1 = 0;
    __m256i half{};
    __m128i shift{};

    void store16(int r, int c, __m256i lo, __m256i hi) const {
        __m256i const l = round_shift(lo, half, shift);
        __m256i const h = round_shift(hi, half, shift);
        InterPred* const p = dst.data + (r * dst.stride) + c;
        store_256(p, _mm256_permute2x128_si256(l, h, 0x20));
        store_256(p + 8, _mm256_permute2x128_si256(l, h, 0x31));
    }

    void store8(int r, int c, __m256i lo, __m256i hi) const {
        __m256i const l = round_shift(lo, half, shift);
        __m256i const h = round_shift(hi, half, shift);
        store_256(dst.data + (r * dst.stride) + c, _mm256_permute2x128_si256(l, h, 0x20));
    }

    void store4(int r, int c, __m256i lo) const {
        store_128(
            dst.data + (r * dst.stride) + c,
            _mm256_castsi256_si128(round_shift(lo, half, shift))
        );
    }

    void store1(int r, int c, int32_t sum) const {
        dst.data[(r * dst.stride) + c] = (sum + (1 << (round1 - 1))) >> round1;
    }
};

} // namespace

void convolve_vertical(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    PlaneView dst,
    BitDepth depth
) {
    if (depth == BitDepth::Twelve) {
        nyav2::convolve_vertical(src, kernel, dst, depth);
        return;
    }
    int const round1 = inter_rounding(depth, false).round1;
    SingleOut const out{
        .dst = dst,
        .round1 = round1,
        .max = max_sample(depth),
        .half = _mm256_set1_epi32(1 << (round1 - 1)),
        .shift = _mm_cvtsi32_si128(round1),
        .max_value = _mm256_set1_epi16(static_cast<int16_t>(max_sample(depth))),
    };
    vertical_pass(src, kernel, dst.width, dst.height, out);
}

void convolve_vertical_compound(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    InterPredView dst,
    BitDepth depth
) {
    if (depth == BitDepth::Twelve) {
        nyav2::convolve_vertical_compound(src, kernel, dst, depth);
        return;
    }
    int const round1 = inter_rounding(depth, true).round1;
    CompoundOut const out{
        .dst = dst,
        .round1 = round1,
        .half = _mm256_set1_epi32(1 << (round1 - 1)),
        .shift = _mm_cvtsi32_si128(round1),
    };
    vertical_pass(src, kernel, dst.width, dst.height, out);
}

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, portability-simd-intrinsics)
