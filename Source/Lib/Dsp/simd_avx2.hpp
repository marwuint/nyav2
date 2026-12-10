// Unaligned loads and stores of AVX2 and SSE registers, shared by the `*_avx2.cpp` files.
// Include it only from a file built with the AVX2 flags (Source/Lib/meson.build): a file
// built without them would compile these templates for another target under the same names.

#pragma once

#include <immintrin.h>

namespace nyav2::avx2 {

template<typename T>
[[nodiscard]] __m256i load_256(T const* p) {
    return _mm256_loadu_si256(reinterpret_cast<__m256i const*>(p));
}

template<typename T>
[[nodiscard]] __m128i load_128(T const* p) {
    return _mm_loadu_si128(reinterpret_cast<__m128i const*>(p));
}

template<typename T>
[[nodiscard]] __m128i load_64(T const* p) {
    return _mm_loadl_epi64(reinterpret_cast<__m128i const*>(p));
}

template<typename T>
void store_256(T* p, __m256i v) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
}

template<typename T>
void store_128(T* p, __m128i v) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v);
}

template<typename T>
void store_64(T* p, __m128i v) {
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p), v);
}

} // namespace nyav2::avx2
