#pragma once

#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Kernel/kernel_table.hpp"
#include "Kernel/variant_check.hpp"
#include "Transform/forward_2d.hpp"
#include "Transform/inverse_2d.hpp"
#include "Transform/secondary.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <print>
#include <random>
#include <span>

// Variant tests of the Transform kernels: every transform size and type the scalar kernel
// accepts, with and without the data-driven kernels, every bit depth, random and extreme
// inputs, with guarded buffers (variant_check.hpp).

namespace nyav2::test {

inline constexpr std::array<BitDepth, 3> transform_depths{
    BitDepth::Eight,
    BitDepth::Ten,
    BitDepth::Twelve,
};

// One case of a size-and-type sweep.
struct TransformCase {
    TxSize size = TxSize::Tx4x4;
    TxType type = TxType::DctDct;
    BitDepth depth = BitDepth::Ten;
    bool use_ddt = false;
    Fill how = Fill::Random;
    int pad = 0;
    Flush flush = Flush::End;
};

inline void report_transform(char const* kernel, TransformCase const& c) {
    std::println(
        stderr,
        "  {}: {}x{}, type {}, {} bits, ddt {}, fill {}, pad {}",
        kernel,
        tx_width(c.size),
        tx_height(c.size),
        static_cast<int>(c.type),
        bit_count(c.depth),
        c.use_ddt,
        static_cast<int>(c.how),
        c.pad
    );
}

// Every size and type, ddt on and off, every depth, every fill.
template<typename Supported, typename F>
void for_each_transform_case(Supported const& supported, std::mt19937& rng, F const& f) {
    std::uniform_int_distribution<int> pad(0, 9);
    for (size_t s = 0; s < tx_size_count; ++s) {
        auto const size = static_cast<TxSize>(s);
        for (size_t t = 0; t < tx_type_count; ++t) {
            auto const type = static_cast<TxType>(t);
            if (!supported(size, type)) {
                continue;
            }
            for (bool const use_ddt : {false, true}) {
                for (BitDepth const depth : transform_depths) {
                    for (Fill const how : every_fill) {
                        f(TransformCase{
                            .size = size,
                            .type = type,
                            .depth = depth,
                            .use_ddt = use_ddt,
                            .how = how,
                            .pad = pad(rng),
                            .flush = (s + t) % 2 == 0 ? Flush::End : Flush::Start,
                        });
                    }
                }
            }
        }
    }
}

// The row a sample of a column of `length` samples lands on after the DCT's folds (sample j
// is summed with sample length - 1 - j, then the halves the same way) down to four rows.
inline int dct_fold(int index, int length) {
    while (length > 4) {
        index = std::min(index, length - 1 - index);
        length /= 2;
    }
    return index;
}

// A variant may multiply the DCT's differences in 16 bits when the residuals are at most
// `max_sample` (the 10-bit bound is 32736 of 32767, in a column of 64): columns whose folded
// rows 0 and 3 are the two extremes make that bound tight, in both signs.
inline void check_forward_transform_pair_bound(KernelTable const& table, std::mt19937& rng) {
    for (size_t s = 0; s < tx_size_count; ++s) {
        auto const size = static_cast<TxSize>(s);
        for (BitDepth const depth : transform_depths) {
            ForwardTransformParams const params{
                .tx_size = size,
                .tx_type = TxType::DctDct,
                .bit_depth = depth,
                .lossless = false,
                .use_ddt = false,
            };
            int const width = tx_width(size);
            int const height = tx_height(size);
            if (!forward_transform_supported(size, params.tx_type) || height < 8) {
                continue;
            }
            int const limit = max_sample(depth);
            std::uniform_int_distribution<int> any(0, 1);
            for (int const sign : {1, -1}) {
                Guarded<Residual> const residual(width, height, 1, Flush::End, 0x5A5A);
                for (int y = 0; y < height; ++y) {
                    int const folded = dct_fold(y, height);
                    for (int x = 0; x < width; ++x) {
                        int extreme = (any(rng) * 2) - 1;
                        if (folded == 0) {
                            extreme = 1;
                        } else if (folded == 3) {
                            extreme = -1;
                        }
                        residual
                            [(static_cast<size_t>(y) * static_cast<size_t>(width))
                             + static_cast<size_t>(x)] =
                                static_cast<Residual>(sign * extreme * limit);
                    }
                }
                if (!forward_transform_args_valid(
                        residual.cview(),
                        static_cast<size_t>(tx_area(size)),
                        params
                    )) {
                    continue;
                }
                int const coded_width = coded_tx_width(size);
                int const coded_height = coded_tx_height(size);
                auto const count =
                    static_cast<size_t>(coded_width) * static_cast<size_t>(coded_height);
                Guarded<Coeff> const want(coded_width, coded_height, 0, Flush::End, 0);
                forward_transform_2d(residual.cview(), std::span(want.view().data, count), params);
                Guarded<Coeff> const got(coded_width, coded_height, 0, Flush::End, -1);
                table.forward_transform_2d(
                    residual.cview(),
                    std::span(got.view().data, count),
                    params
                );
                bool const ok = got.same_samples(want) && got.intact();
                CHECK(ok);
                if (!ok) {
                    std::println(
                        stderr,
                        "  forward_transform_2d pair bound: {}x{}, {} bits, sign {}",
                        width,
                        height,
                        bit_count(depth),
                        sign
                    );
                }
            }
        }
    }
}

inline void check_forward_transform_2d(KernelTable const& table, std::mt19937& rng) {
    for_each_transform_case(
        [](TxSize size, TxType type) {
            return forward_transform_supported(size, type);
        },
        rng,
        [&](TransformCase const& c) {
            auto const& [size, type, depth, use_ddt, how, pad, flush] = c;
            ForwardTransformParams const params{
                .tx_size = size,
                .tx_type = type,
                .bit_depth = depth,
                .lossless = false,
                .use_ddt = use_ddt,
            };
            int const width = tx_width(size);
            int const height = tx_height(size);
            Guarded<Residual> const residual(width, height, pad, flush, 0x5A5A);
            int const limit = max_sample(depth);
            fill(residual, how, -limit, limit, rng);
            if (!forward_transform_args_valid(
                    residual.cview(),
                    static_cast<size_t>(tx_area(size)),
                    params
                )) {
                return;
            }
            int const coded_width = coded_tx_width(size);
            int const coded_height = coded_tx_height(size);
            auto const count = static_cast<size_t>(coded_width) * static_cast<size_t>(coded_height);
            Guarded<Coeff> const want(coded_width, coded_height, 0, flush, 0);
            forward_transform_2d(residual.cview(), std::span(want.view().data, count), params);
            for (Coeff const guard : guard_values<Coeff>) {
                Guarded<Residual> const in(width, height, pad, flush, static_cast<Residual>(guard));
                in.copy_from(residual);
                Guarded<Coeff> const got(coded_width, coded_height, 0, flush, guard);
                table.forward_transform_2d(in.cview(), std::span(got.view().data, count), params);
                bool const ok = got.same_samples(want) && got.intact();
                CHECK(ok);
                if (!ok) {
                    report_transform("forward_transform_2d", c);
                }
            }
        }
    );

    check_forward_transform_pair_bound(table, rng);

    // The lossless Walsh-Hadamard transform.
    for (BitDepth const depth : transform_depths) {
        for (Fill const how : every_fill) {
            ForwardTransformParams const params{
                .tx_size = TxSize::Tx4x4,
                .tx_type = TxType::DctDct,
                .bit_depth = depth,
                .lossless = true,
                .use_ddt = false,
            };
            Guarded<Residual> const residual(4, 4, 3, Flush::End, 0x5A5A);
            int const limit = max_sample(depth);
            fill(residual, how, -limit, limit, rng);
            Guarded<Coeff> const want(4, 4, 0, Flush::End, 0);
            forward_transform_2d(residual.cview(), std::span(want.view().data, 16), params);
            Guarded<Coeff> const got(4, 4, 0, Flush::End, -1);
            table.forward_transform_2d(residual.cview(), std::span(got.view().data, 16), params);
            CHECK(got.same_samples(want));
        }
    }
}

inline void check_inverse_transform_2d_add(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int> eob(1, 1024);
    for_each_transform_case(
        [](TxSize size, TxType type) {
            return inverse_2d_supports(size, type);
        },
        rng,
        [&](TransformCase const& c) {
            auto const& [size, type, depth, use_ddt, how, pad, flush] = c;
            Inverse2dParams const params{
                .tx_size = size,
                .tx_type = type,
                .bit_depth = depth,
                .eob = eob(rng),
                .lossless = false,
                .use_ddt = use_ddt,
            };
            int const width = tx_width(size);
            int const height = tx_height(size);
            int const coded_width = coded_tx_width(size);
            int const coded_height = coded_tx_height(size);
            auto const count = static_cast<size_t>(coded_width) * static_cast<size_t>(coded_height);
            Guarded<Coeff> const coeffs(coded_width, coded_height, 0, flush, 0x5A5A5A5A);
            // The whole range of `int`, the range the transform clamps to, and the few small
            // coefficients a typical block has.
            int64_t const range = std::array<int64_t, 3>{
                std::numeric_limits<int32_t>::max(),
                int64_t{1} << (bit_count(depth) + 8), // NOLINT(bugprone-signed-bitwise)
                int64_t{300},
            }[static_cast<size_t>(pad) % 3];
            fill(coeffs, how, -range, range, rng);
            if (range == 300 && how == Fill::Random) {
                // Mostly zero, as a quantized block is.
                for (size_t i = 0; i < count; ++i) {
                    if (i % 5 != 0) {
                        coeffs[i] = 0;
                    }
                }
            }
            Guarded<Sample> const pixels(width, height, pad, flush, 0x5A5A);
            fill(pixels, Fill::Random, 0, max_sample(depth), rng);
            Guarded<Sample> const want(width, height, pad, flush, 0);
            want.copy_from(pixels);
            inverse_transform_2d_add(
                std::span<Coeff const>(coeffs.view().data, count),
                want.view(),
                params
            );
            for (Sample const guard : guard_values<Sample>) {
                Guarded<Coeff> const
                    in(coded_width, coded_height, 0, flush, static_cast<Coeff>(guard));
                in.copy_from(coeffs);
                Guarded<Sample> const got(width, height, pad, flush, guard);
                got.copy_from(pixels);
                table.inverse_transform_2d_add(
                    std::span<Coeff const>(in.view().data, count),
                    got.view(),
                    params
                );
                bool const ok = got.same_samples(want) && got.intact();
                CHECK(ok);
                if (!ok) {
                    report_transform("inverse_transform_2d_add", c);
                }
            }
        }
    );

    // The lossless Walsh-Hadamard transform, with and without the DC-only shortcut.
    for (BitDepth const depth : transform_depths) {
        for (int const count : {1, 16}) {
            Inverse2dParams const params{
                .tx_size = TxSize::Tx4x4,
                .tx_type = TxType::DctDct,
                .bit_depth = depth,
                .eob = count,
                .lossless = true,
                .use_ddt = false,
            };
            Guarded<Coeff> const coeffs(4, 4, 0, Flush::End, 0);
            fill(coeffs, Fill::Random, -4096, 4096, rng);
            Guarded<Sample> const pixels(4, 4, 3, Flush::End, 0x5A5A);
            fill(pixels, Fill::Random, 0, max_sample(depth), rng);
            Guarded<Sample> const want(4, 4, 3, Flush::End, 0);
            want.copy_from(pixels);
            inverse_transform_2d_add(
                std::span<Coeff const>(coeffs.view().data, 16),
                want.view(),
                params
            );
            Guarded<Sample> const got(4, 4, 3, Flush::End, 0);
            got.copy_from(pixels);
            table.inverse_transform_2d_add(
                std::span<Coeff const>(coeffs.view().data, 16),
                got.view(),
                params
            );
            CHECK(got.same_samples(want));
        }
    }
}

// The secondary transform kernels, `forward` selecting which of the two.
template<bool forward>
void check_secondary_transform(KernelTable const& table, std::mt19937& rng) {
    for (int size_class = stx_size_4x4; size_class <= stx_size_adst; ++size_class) {
        // The forward kernel reads the block's inputs and writes the outputs; the inverse the
        // other way round.
        int const reads = forward ? stx_input_count(size_class) : stx_output_count(size_class);
        int const writes = forward ? stx_output_count(size_class) : stx_input_count(size_class);
        for (int set = 0; set < stx_set_count(size_class); ++set) {
            for (int stx_idx = 0; stx_idx < stx_kernels_per_set; ++stx_idx) {
                for (BitDepth const depth : transform_depths) {
                    for (Fill const how : every_fill) {
                        Flush const flush = (set + stx_idx) % 2 == 0 ? Flush::End : Flush::Start;
                        // The range the secondary transform's callers keep coefficients in.
                        int64_t const limit =
                            int64_t{1} << (bit_count(depth) + 7); // NOLINT(bugprone-signed-bitwise)
                        Guarded<Coeff> const in(reads, 1, 0, flush, 0x5A5A5A5A);
                        fill(in, how, -limit, limit - 1, rng);
                        std::span<Coeff const> const src(
                            in.view().data,
                            static_cast<size_t>(reads)
                        );
                        Guarded<Coeff> const want(writes, 1, 0, flush, 0);
                        std::span<Coeff> const expected(
                            want.view().data,
                            static_cast<size_t>(writes)
                        );
                        if (forward) {
                            forward_secondary_transform(
                                src,
                                expected,
                                set,
                                stx_idx,
                                size_class,
                                depth
                            );
                        } else {
                            inverse_secondary_transform(
                                src,
                                expected,
                                set,
                                stx_idx,
                                size_class,
                                depth
                            );
                        }
                        for (Coeff const guard : guard_values<Coeff>) {
                            Guarded<Coeff> const copy(reads, 1, 0, flush, guard);
                            copy.copy_from(in);
                            Guarded<Coeff> const got(writes, 1, 0, flush, guard);
                            std::span<Coeff const> const input(
                                copy.view().data,
                                static_cast<size_t>(reads)
                            );
                            std::span<Coeff> const output(
                                got.view().data,
                                static_cast<size_t>(writes)
                            );
                            if (forward) {
                                table.forward_secondary_transform(
                                    input,
                                    output,
                                    set,
                                    stx_idx,
                                    size_class,
                                    depth
                                );
                            } else {
                                table.inverse_secondary_transform(
                                    input,
                                    output,
                                    set,
                                    stx_idx,
                                    size_class,
                                    depth
                                );
                            }
                            bool const ok = got.same_samples(want) && got.intact();
                            CHECK(ok);
                            if (!ok) {
                                std::println(
                                    stderr,
                                    "  {}_secondary_transform: class {}, set {}, kernel {}, {} "
                                    "bits, fill {}",
                                    forward ? "forward" : "inverse",
                                    size_class,
                                    set,
                                    stx_idx,
                                    bit_count(depth),
                                    static_cast<int>(how)
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

inline void check_forward_secondary_transform(KernelTable const& table, std::mt19937& rng) {
    check_secondary_transform<true>(table, rng);
}

inline void check_inverse_secondary_transform(KernelTable const& table, std::mt19937& rng) {
    check_secondary_transform<false>(table, rng);
}

} // namespace nyav2::test
