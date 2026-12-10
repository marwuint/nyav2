// Copyright (c) 2018, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause
// Derived from svt-av1: Source/Lib/ASM_AVX512/synonyms_avx512.h (zz_loadu_512, zz_storeu_512),
// Source/Lib/ASM_SSE2/synonyms.h, Source/Lib/ASM_AVX2/synonyms_avx2.h

// SVT-AV1's shorthands for loads and stores, under their upstream names, in the AVX-512 level's
// namespace: `xx_` on 128-bit registers, `yy_` on 256-bit ones and `zz_` on 512-bit ones. The
// first two are the copies of `Dsp/synonyms_avx2.hpp` that a file of this level needs: an AVX2
// header included here would emit its inline functions, compiled for AVX-512, under the AVX2
// level's names (see "Kernel dispatch" in Docs/architecture.md). The `_mask` loads and stores
// are new: AVX-512 suppresses the fault of a masked-off lane, which is how a variant reads
// and writes nothing beyond the last sample of a row. Include it only from a file built with
// the AVX-512 flags (Source/Lib/meson.build).

#pragma once

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx512 {

[[nodiscard]] inline __m128i xx_loadu_128(void const* a) {
    return _mm_loadu_si128(static_cast<__m128i const*>(a));
}

inline void xx_storeu_128(void* a, __m128i v) {
    _mm_storeu_si128(static_cast<__m128i*>(a), v);
}

[[nodiscard]] inline __m256i yy_loadu_256(void const* a) {
    return _mm256_loadu_si256(static_cast<__m256i const*>(a));
}

inline void yy_storeu_256(void* a, __m256i v) {
    _mm256_storeu_si256(static_cast<__m256i*>(a), v);
}

[[nodiscard]] inline __m512i zz_loadu_512(void const* a) {
    return _mm512_loadu_si512(a);
}

inline void zz_storeu_512(void* a, __m512i v) {
    _mm512_storeu_si512(a, v);
}

// The low `count` (0 to 32) of the 16-bit lanes of a register, as a mask.
[[nodiscard]] constexpr __mmask32 lanes_mask_16(size_t count) {
    return count >= 32 ? ~__mmask32{0} : static_cast<__mmask32>((uint32_t{1} << count) - 1U);
}

// The low `count` (0 to 16) of the 32-bit lanes of a register, as a mask.
[[nodiscard]] constexpr __mmask16 lanes_mask_32(size_t count) {
    return static_cast<__mmask16>((uint32_t{1} << count) - 1U);
}

// The first `count` (0 to 32) 16-bit values at `a`, zero above them; nothing past them is read.
[[nodiscard]] inline __m512i zz_loadu_mask_16(void const* a, size_t count) {
    return _mm512_maskz_loadu_epi16(lanes_mask_16(count), a);
}

// Stores the first `count` (0 to 32) 16-bit lanes of `v` to `a` and writes nothing else.
inline void zz_storeu_mask_16(void* a, __m512i v, size_t count) {
    _mm512_mask_storeu_epi16(a, lanes_mask_16(count), v);
}

} // namespace nyav2::avx512

// NOLINTEND(portability-simd-intrinsics)
