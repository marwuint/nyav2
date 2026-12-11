// No SVT-AV1 counterpart. Uses the signed spec weights in column pairs so each lane
// computes a separate output without horizontal reductions or padding the input.

#include "Dsp/synonyms_avx512.hpp"
#include "Intra/dip.hpp"
#include "Intra/dip_pairs.hpp"

#include <immintrin.h>

// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx512 {

void dip_matrix(DipFeatures input, DipOutput output, unsigned mode, BitDepth depth) {
    auto const& weights = dip_pairs[mode];
    for (size_t i = 0; i < output.size(); i += 16) {
        __m512i sum = _mm512_set1_epi32(512);
        for (size_t k = 0; k < weights.size(); ++k) {
            int const pair = input[2 * k] + (k == 5 ? 0 : 65536 * input[(2 * k) + 1]);
            __m512i const w = zz_loadu_512(weights[k].data() + (2 * i));
            sum = _mm512_add_epi32(sum, _mm512_madd_epi16(w, _mm512_set1_epi32(pair)));
        }
        __m512i const v =
            _mm512_min_epi32(_mm512_srai_epi32(sum, 10), _mm512_set1_epi32(max_sample(depth)));
        yy_storeu_256(
            output.data() + i,
            _mm512_cvtusepi32_epi16(_mm512_max_epi32(v, _mm512_setzero_si512()))
        );
    }
}

} // namespace nyav2::avx512

// NOLINTEND(portability-simd-intrinsics)
