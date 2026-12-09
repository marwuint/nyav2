#include "Transform/inverse_2d.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <print>
#include <random>
#include <span>
#include <vector>

extern "C" {
#include "av2/common/idct.h"

// Not declared in any AVM header. All are `T` symbols in libavm.a.
void av2_highbd_inv_txfm_add_4x4_vert_c(
    tran_low_t const* input,
    uint16_t* dest,
    int stride,
    TxfmParam const* txfm_param
);
void av2_highbd_inv_txfm_add_4x4_horz_c(
    tran_low_t const* input,
    uint16_t* dest,
    int stride,
    TxfmParam const* txfm_param
);
}

namespace {

using nyav2::BitDepth;
using nyav2::DpcmMode;
using nyav2::Inverse2dParams;
using nyav2::PlaneView;
using nyav2::Sample;
using nyav2::TxSize;
using nyav2::TxType;

constexpr std::array<int, 3> bit_depths = {8, 10, 12};
constexpr int pad = 3;
constexpr uint16_t guard = 0xBEEF;
constexpr int lossy_cases_per_config = 24;
constexpr int lossless_cases_per_config = 200;

long compared = 0;

std::mt19937 rng(20260209);

int uniform(int lo, int hi) {
    return std::uniform_int_distribution<int>(lo, hi)(rng);
}

BitDepth to_depth(int bd) {
    return static_cast<BitDepth>(bd);
}

// Destination block with a guard border, so a write outside the block is caught.
struct Dest {
    int width;
    int height;
    int stride;
    std::vector<uint16_t> pixels;

    Dest(int w, int h)
        : width(w)
        , height(h)
        , stride(w + (2 * pad))
        , pixels(static_cast<size_t>(stride) * static_cast<size_t>(h + (2 * pad)), guard) {}

    [[nodiscard]] uint16_t* origin() {
        return pixels.data() + (static_cast<ptrdiff_t>(pad) * stride) + pad;
    }

    [[nodiscard]] PlaneView view() {
        return {origin(), stride, width, height};
    }

    void fill(int bd, int mode) {
        int const max = (1 << bd) - 1;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                int value = 0;
                switch (mode) {
                case 0:
                    value = uniform(0, max);
                    break;
                case 1:
                    value = 0;
                    break;
                case 2:
                    value = max;
                    break;
                default:
                    value = uniform(0, 1) != 0 ? max : 0;
                    break;
                }
                origin()[(y * stride) + x] = static_cast<uint16_t>(value);
            }
        }
    }
};

// `count` coefficients in [lo, hi]: dense, sparse, extreme-only, or all at one end.
std::vector<int> random_coeffs(size_t count, int lo, int hi) {
    std::vector<int> c(count, 0);
    switch (uniform(0, 4)) {
    case 0:
        for (int& v : c) {
            v = uniform(lo, hi);
        }
        break;
    case 1: {
        int const nonzero = uniform(1, 6);
        for (int i = 0; i < nonzero; ++i) {
            c[static_cast<size_t>(uniform(0, static_cast<int>(std::min<size_t>(count, 64)) - 1))] =
                uniform(lo, hi);
        }
        break;
    }
    case 2:
        for (int& v : c) {
            v = uniform(0, 1) != 0 ? hi : lo;
        }
        break;
    case 3:
        std::ranges::fill(c, uniform(0, 1) != 0 ? hi : lo);
        break;
    default:
        for (int& v : c) {
            v = uniform(-40, 40);
        }
        break;
    }
    return c;
}

int pick_eob(int max_eob) {
    switch (uniform(0, 3)) {
    case 0:
        return 1;
    case 1:
        return 2;
    case 2:
        return max_eob;
    default:
        return uniform(1, max_eob);
    }
}

TxfmParam avm_params(TxSize size, TxType type, int bd, int eob, bool lossless, bool use_ddt) {
    TxfmParam p;
    std::memset(&p, 0, sizeof(p));
    p.tx_size = static_cast<TX_SIZE>(size);
    p.tx_type = static_cast<TX_TYPE>(type);
    p.bd = bd;
    p.eob = eob;
    p.lossless = lossless ? 1 : 0;
    p.use_ddt = use_ddt ? 1 : 0;
    p.tx_set_type = EXT_TX_SET_ALL16;
    return p;
}

void report(char const* what, TxSize size, TxType type, int bd, int eob, DpcmMode mode) {
    std::println(
        stderr,
        "{} mismatch: size={} type={} bd={} eob={} dpcm={}",
        what,
        static_cast<int>(size),
        static_cast<int>(type),
        bd,
        eob,
        static_cast<int>(mode)
    );
}

// Runs `avm` on a copy of `before` and `ours` on another and compares everything,
// guard border included.
template<typename AvmFn, typename OurFn>
void compare(
    char const* what,
    Dest const& before,
    TxSize size,
    TxType type,
    int bd,
    int eob,
    DpcmMode mode,
    AvmFn avm,
    OurFn ours
) {
    Dest expected = before;
    Dest got = before;
    avm(expected.origin(), expected.stride);
    ours(got.view());
    ++compared;
    bool const same = expected.pixels == got.pixels;
    if (!same) {
        report(what, size, type, bd, eob, mode);
    }
    CHECK(same);
}

void check_scale() {
    for (size_t i = 0; i < nyav2::tx_size_count; ++i) {
        auto const size = static_cast<TxSize>(i);
        CHECK(nyav2::tx_scale(size) == av2_get_tx_scale(static_cast<TX_SIZE>(i)));
        ++compared;
    }
}

void check_lossy() {
    for (size_t s = 0; s < nyav2::tx_size_count; ++s) {
        auto const size = static_cast<TxSize>(s);
        int const w = nyav2::tx_width(size);
        int const h = nyav2::tx_height(size);
        auto const coded = static_cast<size_t>(nyav2::coded_tx_width(size))
                           * static_cast<size_t>(nyav2::coded_tx_height(size));
        for (size_t t = 0; t < nyav2::tx_type_count; ++t) {
            auto const type = static_cast<TxType>(t);
            if (!nyav2::inverse_2d_supports(size, type)) {
                continue;
            }
            for (int const bd : bit_depths) {
                int const lo = -(1 << (bd + 7));
                int const hi = (1 << (bd + 7)) - 1;
                for (int const use_ddt : {0, 1}) {
                    for (int n = 0; n < lossy_cases_per_config; ++n) {
                        std::vector<int> const coeffs = random_coeffs(coded, lo, hi);
                        int const eob = pick_eob(static_cast<int>(coded));
                        Dest before(w, h);
                        before.fill(bd, n % 4);
                        TxfmParam const p = avm_params(size, type, bd, eob, false, use_ddt != 0);
                        Inverse2dParams const
                            params{size, type, to_depth(bd), eob, false, use_ddt != 0};
                        compare(
                            "inverse_transform_2d_add",
                            before,
                            size,
                            type,
                            bd,
                            eob,
                            DpcmMode::None,
                            [&](uint16_t* dest, int stride) {
                                inv_txfm_c(coeffs.data(), dest, stride, &p);
                            },
                            [&](PlaneView dest) {
                                nyav2::inverse_transform_2d_add(coeffs, dest, params);
                            }
                        );
                    }
                }
            }
        }
    }
}

using AvmWht = void (*)(tran_low_t const*, uint16_t*, int, int);
using AvmWhtEob = void (*)(tran_low_t const*, uint16_t*, int, int, int);
using AvmIdtx = void (*)(tran_low_t const*, uint16_t*, int, TxfmParam const*);

constexpr std::array<DpcmMode, 3> dpcm_modes = {
    DpcmMode::None,
    DpcmMode::Vertical,
    DpcmMode::Horizontal,
};

AvmWht wht_16(DpcmMode mode) {
    switch (mode) {
    case DpcmMode::None:
        return av2_highbd_iwht4x4_16_add_c;
    case DpcmMode::Vertical:
        return av2_highbd_iwht4x4_16_vert_add_c;
    case DpcmMode::Horizontal:
        return av2_highbd_iwht4x4_16_horz_add_c;
    }
    return nullptr;
}

AvmWht wht_1(DpcmMode mode) {
    switch (mode) {
    case DpcmMode::None:
        return av2_highbd_iwht4x4_1_add_c;
    case DpcmMode::Vertical:
        return av2_highbd_iwht4x4_1_vert_add_c;
    case DpcmMode::Horizontal:
        return av2_highbd_iwht4x4_1_horz_add_c;
    }
    return nullptr;
}

AvmWhtEob wht_wrapper(DpcmMode mode) {
    switch (mode) {
    case DpcmMode::None:
        return av2_highbd_iwht4x4_add;
    case DpcmMode::Vertical:
        return av2_highbd_iwht4x4_vert_add;
    case DpcmMode::Horizontal:
        return av2_highbd_iwht4x4_horz_add;
    }
    return nullptr;
}

AvmIdtx idtx_avm(DpcmMode mode) {
    switch (mode) {
    case DpcmMode::None:
        return av2_lossless_inv_idtx_add_c;
    case DpcmMode::Vertical:
        return av2_lossless_inv_idtx_add_vert_c;
    case DpcmMode::Horizontal:
        return av2_lossless_inv_idtx_add_horz_c;
    }
    return nullptr;
}

AvmIdtx wht_dpcm_avm(DpcmMode mode) {
    switch (mode) {
    case DpcmMode::None:
        return inv_txfm_c;
    case DpcmMode::Vertical:
        return av2_highbd_inv_txfm_add_4x4_vert_c;
    case DpcmMode::Horizontal:
        return av2_highbd_inv_txfm_add_4x4_horz_c;
    }
    return nullptr;
}

AvmIdtx any_dpcm_avm(DpcmMode mode) {
    switch (mode) {
    case DpcmMode::None:
        return inv_txfm_c;
    case DpcmMode::Vertical:
        return av2_highbd_inv_txfm_add_vert_c;
    case DpcmMode::Horizontal:
        return av2_highbd_inv_txfm_add_horz_c;
    }
    return nullptr;
}

void check_wht() {
    for (int const bd : bit_depths) {
        // Lossless coefficients are residuals scaled by 8 (UNIT_QUANT_FACTOR).
        int const lo = -(1 << (bd + 4));
        int const hi = (1 << (bd + 4)) - 1;
        for (DpcmMode const mode : dpcm_modes) {
            for (int n = 0; n < lossless_cases_per_config; ++n) {
                std::vector<int> const coeffs = random_coeffs(16, lo, hi);
                int const eob = pick_eob(16);
                Dest before(4, 4);
                before.fill(bd, n % 4);
                TxfmParam const p = avm_params(TxSize::Tx4x4, TxType::DctDct, bd, eob, true, false);
                Inverse2dParams const params{
                    TxSize::Tx4x4,
                    TxType::DctDct,
                    to_depth(bd),
                    eob,
                    true,
                    false,
                };
                auto const ours = [&](PlaneView dest) {
                    nyav2::inverse_wht4x4_add(coeffs, dest, eob, to_depth(bd), mode);
                };
                // The exact `_16` or `_1` kernel the wrapper picks, the upstream wrapper
                // itself, and the whole-block entry points above them.
                compare(
                    "inverse_wht4x4_add vs kernel",
                    before,
                    TxSize::Tx4x4,
                    TxType::DctDct,
                    bd,
                    eob,
                    mode,
                    [&](uint16_t* dest, int stride) {
                        (eob > 1 ? wht_16(mode) : wht_1(mode))(coeffs.data(), dest, stride, bd);
                    },
                    ours
                );
                compare(
                    "inverse_wht4x4_add vs wrapper",
                    before,
                    TxSize::Tx4x4,
                    TxType::DctDct,
                    bd,
                    eob,
                    mode,
                    [&](uint16_t* dest, int stride) {
                        wht_wrapper(mode)(coeffs.data(), dest, stride, eob, bd);
                    },
                    ours
                );
                compare(
                    "lossless 4x4",
                    before,
                    TxSize::Tx4x4,
                    TxType::DctDct,
                    bd,
                    eob,
                    mode,
                    [&](uint16_t* dest, int stride) {
                        wht_dpcm_avm(mode)(coeffs.data(), dest, stride, &p);
                    },
                    [&](PlaneView dest) {
                        if (mode == DpcmMode::None) {
                            nyav2::inverse_transform_2d_add(coeffs, dest, params);
                        } else {
                            nyav2::lossless_inverse_transform_add(coeffs, dest, params, mode);
                        }
                    }
                );
                compare(
                    "lossless_inverse_transform_add 4x4",
                    before,
                    TxSize::Tx4x4,
                    TxType::DctDct,
                    bd,
                    eob,
                    mode,
                    [&](uint16_t* dest, int stride) {
                        any_dpcm_avm(mode)(coeffs.data(), dest, stride, &p);
                    },
                    [&](PlaneView dest) {
                        nyav2::lossless_inverse_transform_add(coeffs, dest, params, mode);
                    }
                );
            }
        }
    }
}

void check_lossless_idtx() {
    for (size_t s = 0; s < nyav2::tx_size_count; ++s) {
        auto const size = static_cast<TxSize>(s);
        int const w = nyav2::tx_width(size);
        int const h = nyav2::tx_height(size);
        auto const area = static_cast<size_t>(nyav2::tx_area(size));
        for (int const bd : bit_depths) {
            int const lo = -(1 << (bd + 4));
            int const hi = (1 << (bd + 4)) - 1;
            for (DpcmMode const mode : dpcm_modes) {
                for (int n = 0; n < 12; ++n) {
                    std::vector<int> const coeffs = random_coeffs(area, lo, hi);
                    Dest before(w, h);
                    before.fill(bd, n % 4);
                    TxfmParam const p = avm_params(size, TxType::Idtx, bd, 1, true, false);
                    Inverse2dParams const params{size, TxType::Idtx, to_depth(bd), 1, true, false};
                    compare(
                        "lossless_inverse_idtx_add",
                        before,
                        size,
                        TxType::Idtx,
                        bd,
                        1,
                        mode,
                        [&](uint16_t* dest, int stride) {
                            idtx_avm(mode)(coeffs.data(), dest, stride, &p);
                        },
                        [&](PlaneView dest) {
                            nyav2::lossless_inverse_idtx_add(
                                coeffs,
                                dest,
                                size,
                                to_depth(bd),
                                mode
                            );
                        }
                    );
                    if (mode != DpcmMode::None) {
                        compare(
                            "lossless_inverse_transform_add idtx",
                            before,
                            size,
                            TxType::Idtx,
                            bd,
                            1,
                            mode,
                            [&](uint16_t* dest, int stride) {
                                any_dpcm_avm(mode)(coeffs.data(), dest, stride, &p);
                            },
                            [&](PlaneView dest) {
                                nyav2::lossless_inverse_transform_add(coeffs, dest, params, mode);
                            }
                        );
                    }
                }
            }
        }
    }
}

} // namespace

int main() {
    check_scale();
    check_lossy();
    check_wht();
    check_lossless_idtx();
    std::println("inverse_2d_oracle: {} comparisons", compared);
    return check_result();
}
