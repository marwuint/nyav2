#include "Codec/cctx.hpp"

#include "Common/bit_math.hpp"

#include <algorithm>
#include <array>

namespace nyav2 {

namespace {

// AV2 7.14.6, Cctx_Mtx, with the identity first.
struct Rotation {
    int cosine;
    int sine;
};

constexpr std::array<Rotation, cctx_type_count> rotations{
    {
        {.cosine = 256, .sine = 0},
        {.cosine = 181, .sine = 181},
        {.cosine = 222, .sine = 128},
        {.cosine = 128, .sine = 222},
        {.cosine = 181, .sine = -181},
        {.cosine = 222, .sine = -128},
        {.cosine = 128, .sine = -222},
    },
};

} // namespace

void rotate_chroma(
    std::span<Coeff> u,
    std::span<Coeff> v,
    CctxType type,
    BitDepth depth,
    CctxDirection direction
) {
    if (type == CctxType::None) {
        return;
    }
    auto const [c, sine] = rotations[to_index(type)];
    int const s = direction == CctxDirection::Inverse ? sine : -sine;
    int const limit = pow2(bit_count(depth) + 7);
    // The primary coefficients have fewer than bit_count + 9 magnitude bits, so both
    // products and their sum fit in 32 bits.
    for (size_t i = 0; i < u.size(); ++i) {
        int const a = u[i];
        int const b = v[i];
        u[i] = std::clamp(round_shift_signed((c * a) - (s * b), 8), -limit, limit - 1);
        v[i] = std::clamp(round_shift_signed((s * a) + (c * b), 8), -limit, limit - 1);
    }
}

CctxType strongest_rotation(std::span<Coeff const> u, std::span<Coeff const> v) {
    // AVM's search_cctx_type discards rotations with more energy in V after dequantizing.
    // Estimate that energy before quantizing any rotation, from three inner products.
    int64_t uu = 0;
    int64_t uv = 0;
    int64_t vv = 0;
    for (size_t i = 0; i < u.size(); ++i) {
        int64_t const a = u[i];
        int64_t const b = v[i];
        uu += a * a;
        uv += a * b;
        vv += b * b;
    }
    // Scale before multiplying by squared matrix entries, so a full 32x32 rectangle
    // of extreme 10-bit forward coefficients still fits in int64_t.
    uu /= 4;
    uv /= 4;
    vv /= 4;
    int64_t least = std::min(uu, vv) * 65536;
    CctxType best = CctxType::None;
    for (size_t i = 1; i < rotations.size(); ++i) {
        auto const [c, s] = rotations[i];
        int64_t const energy = (uu * s * s) - (uv * 2 * c * s) + (vv * c * c);
        if (energy < least) {
            least = energy;
            best = static_cast<CctxType>(i);
        }
    }
    return best;
}

} // namespace nyav2
