// No SVT-AV1 counterpart. Uses the signed spec weights in column pairs so each lane
// computes a separate output without horizontal reductions or padding the input.

#include "Dsp/synonyms_avx2.hpp"
#include "Intra/dip.hpp"
#include "Intra/dip_pairs.hpp"

#include <immintrin.h>

// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx2 {

void dip_matrix(DipFeatures input, DipOutput output, unsigned mode, BitDepth depth) {
    auto const& weights = dip_pairs[mode];
    for (size_t i = 0; i < output.size(); i += 8) {
        __m256i sum = _mm256_set1_epi32(512);
        for (size_t k = 0; k < weights.size(); ++k) {
            int const pair = input[2 * k] + (k == 5 ? 0 : 65536 * input[(2 * k) + 1]);
            __m256i const w = yy_loadu_256(weights[k].data() + (2 * i));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(w, _mm256_set1_epi32(pair)));
        }
        __m256i const v =
            _mm256_min_epi32(_mm256_srai_epi32(sum, 10), _mm256_set1_epi32(max_sample(depth)));
        xx_storeu_128(
            output.data() + i,
            _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1))
        );
    }
}

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics)
