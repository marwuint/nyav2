// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: avm_dsp/entenc.c, avm_dsp/entcode.c

#include "Entropy/range_encoder.hpp"

#include <array>
#include <bit>

namespace nyav2 {

namespace {

constexpr unsigned od_bitres = 16;

// avm_od_ec_tell_frac()
uint64_t tell_frac_from(uint32_t const nbits_total, uint32_t rng) {
    uint64_t const nbits = static_cast<uint64_t>(nbits_total) << od_bitres;
    uint64_t l = 0;
    for (unsigned i = od_bitres; i-- > 0;) {
        rng = (rng * rng) >> 15U;
        uint32_t const b = rng >> 16U;
        l = (l << 1U) | b;
        rng >>= b;
    }
    return nbits - l;
}

} // namespace

void RangeEncoder::normalize(uint64_t low, unsigned const rng, int const n_bypass) {
    int c = 0;
    unsigned d = 0;
    if (n_bypass > 0) {
        c = cnt_ + n_bypass;
        d = 0;
    } else {
        c = cnt_;
        // Leading zeros in the 16-bit representation of rng.
        d = static_cast<unsigned>(std::countl_zero(static_cast<uint16_t>(rng)));
    }
    int s = c + static_cast<int>(d);
    if (s >= 0) {
        auto shift = static_cast<unsigned>(c + 16);
        uint64_t m = (uint64_t{1} << shift) - 1;
        if (s >= 8) {
            precarry_.push_back(static_cast<uint16_t>(low >> shift));
            low &= m;
            shift -= 8;
            m >>= 8U;
        }
        precarry_.push_back(static_cast<uint16_t>(low >> shift));
        s = static_cast<int>(shift) + static_cast<int>(d) - 24;
        low &= m;
    }
    low_ = low << d;
    rng_ = static_cast<uint16_t>(rng << d);
    cnt_ = s;
}

void RangeEncoder::encode_q15(
    unsigned const fl,
    unsigned const fh,
    int const symbol,
    int const nsymbs
) {
    uint64_t l = low_;
    unsigned r = rng_;
    if (fl < static_cast<unsigned>(cdf_prob_top)) {
        unsigned const u = prob_scale(static_cast<uint16_t>(fl), r, symbol - 1, nsymbs);
        unsigned const v = prob_scale(static_cast<uint16_t>(fh), r, symbol, nsymbs);
        l += r - u;
        r = u - v;
    } else {
        unsigned const v = prob_scale(static_cast<uint16_t>(fh), r, symbol, nsymbs);
        r -= v;
    }
    normalize(l, r, 0);
}

void RangeEncoder::encode_cdf(
    int const symbol,
    std::span<CdfProb const> const cdf,
    int const nsymbs
) {
    auto const s = static_cast<size_t>(symbol);
    encode_q15(symbol > 0 ? cdf[s - 1] : icdf(0), cdf[s], symbol, nsymbs);
}

void RangeEncoder::encode_symbol(int const symbol, std::span<CdfProb> const cdf, int const nsymbs) {
    encode_cdf(symbol, cdf, nsymbs);
    update_cdf(cdf, symbol, nsymbs);
}

void RangeEncoder::encode_bool(bool const value, unsigned const prob_one) {
    uint64_t l = low_;
    unsigned r = rng_;
    unsigned const v = prob_scale(static_cast<uint16_t>(prob_one), r, 0, 2);
    if (value) {
        l += r - v;
    }
    r = value ? v : r - v;
    normalize(l, r, 0);
}

void RangeEncoder::encode_bypass(uint32_t const value, int const bits) {
    uint64_t l = low_;
    unsigned const r = rng_;
    l <<= static_cast<unsigned>(bits);
    l += static_cast<uint64_t>(r) * value;
    normalize(l, r, bits);
}

void RangeEncoder::encode_bypass_bool(bool const value) {
    encode_bypass(value ? 1U : 0U, 1);
}

void RangeEncoder::encode_literal(uint32_t const value, int bits) {
    while (bits > 0) {
        int const n = std::min(bits, 8);
        bits -= n;
        encode_bypass(
            (value >> static_cast<unsigned>(bits)) & ((1U << static_cast<unsigned>(n)) - 1U),
            n
        );
    }
}

void RangeEncoder::encode_flag(bool const value, std::span<CdfProb> const cdf) {
    encode_symbol(value ? 1 : 0, cdf, 2);
}

int RangeEncoder::tell() const {
    return (cnt_ + 10) + (static_cast<int>(precarry_.size()) * 8);
}

uint64_t RangeEncoder::tell_frac() const {
    return tell_frac_from(static_cast<uint32_t>(tell()), rng_);
}

std::vector<uint8_t> RangeEncoder::finish() const {
    // Emit the fewest bits that decode correctly whatever bits follow.
    uint64_t const m = 0x3FFF;
    uint64_t e = ((low_ + m) & ~m) | (m + 1);
    int const c = cnt_;
    int s = 10 + c;
    std::array<uint16_t, 2> tail{};
    size_t tail_size = 0;
    if (s > 0) {
        auto shift = static_cast<unsigned>(c + 16);
        uint64_t n = (uint64_t{1} << shift) - 1;
        do {
            NY_ASSERT(tail_size < tail.size());
            tail[tail_size++] = static_cast<uint16_t>(e >> shift);
            e &= n;
            s -= 8;
            shift -= 8;
            n >>= 8U;
        } while (s > 0);
    }
    // Carry propagation, from the last byte back to the first.
    size_t const total = precarry_.size() + tail_size;
    std::vector<uint8_t> out(total);
    unsigned carry = 0;
    for (size_t i = total; i-- > 0;) {
        unsigned const byte = i < precarry_.size() ? precarry_[i] : tail[i - precarry_.size()];
        carry += byte;
        out[i] = static_cast<uint8_t>(carry);
        carry >>= 8U;
    }
    return out;
}

} // namespace nyav2
