// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: avm_dsp/entenc.h, avm_dsp/entenc.c, avm_dsp/entcode.c

#pragma once

#include "Entropy/cdf.hpp"
#include "Globals/contracts.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace nyav2 {

// Multi-symbol range encoder (od_ec_enc). Output bytes accumulate with their pending carries
// and are resolved by `finish()`. The object is a plain value: copy it to checkpoint, assign a
// copy back to roll back. Allocation failure terminates the process; there is no error state.
class RangeEncoder {
  public:
    // od_ec_encode_cdf_q15(): `cdf` holds the inverse CDF of an alphabet of `nsymbs` symbols
    // (so `cdf[nsymbs - 1]` is 0). The CDF is not adapted.
    void
    encode_cdf(int symbol, std::span<CdfProb const> cdf, int nsymbs) NY_PRE(nsymbs >= min_alphabet_size && nsymbs <= max_alphabet_size) NY_PRE(
        cdf.size() >= static_cast<size_t>(nsymbs)
    ) NY_PRE(symbol >= 0 && symbol < nsymbs) NY_PRE(cdf[static_cast<size_t>(nsymbs) - 1] == 0);

    // avm_write_symbol() with CDF adaptation: encodes, then runs `update_cdf`.
    void encode_symbol(int symbol, std::span<CdfProb> cdf, int nsymbs) NY_PRE(
        nsymbs >= min_alphabet_size && nsymbs <= max_alphabet_size
    ) NY_PRE(cdf.size() >= cdf_size(nsymbs)) NY_PRE(symbol >= 0 && symbol < nsymbs);

    // od_ec_encode_bool_q15(): `prob_one` is the probability of a 1, scaled by 32768.
    void encode_bool(bool value, unsigned prob_one) NY_PRE(prob_one > 0 && prob_one < 32768);

    // od_ec_encode_literal_bypass(): `bits` equiprobable bits, most significant first.
    void encode_bypass(uint32_t value, int bits) NY_PRE(bits >= 1 && bits <= 16) NY_PRE(
        value < (uint32_t{1} << bits)
    );

    // od_ec_encode_bool_bypass().
    void encode_bypass_bool(bool value);

    // avm_write_literal(): `bits` bypass bits, most significant first, at most 8 per bypass
    // call. `value` has no bit set at or above `bits`.
    void encode_literal(uint32_t value, int bits) NY_PRE(bits >= 0 && bits <= 32) NY_PRE(
        bits == 32 || value < (uint32_t{1} << bits)
    );

    // avm_write_symbol() of a two-symbol alphabet: the flag, coded with the adaptive `cdf`.
    void encode_flag(bool value, std::span<CdfProb> cdf) NY_PRE(cdf.size() >= cdf_size(2));

    // avm_od_ec_enc_tell(): whole bits used so far, rounded up, including the terminating bit.
    [[nodiscard]] int tell() const;

    // avm_od_ec_enc_tell_frac(): the same in 1/65536 bit units.
    [[nodiscard]] uint64_t tell_frac() const;

    // avm_od_ec_enc_done(): the bytes of the stream so far, terminated. Does not alter the
    // encoder, so coding may continue afterwards.
    [[nodiscard]] std::vector<uint8_t> finish() const;

  private:
    void normalize(uint64_t low, unsigned rng, int n_bypass);
    void encode_q15(unsigned fl, unsigned fh, int symbol, int nsymbs);

    // Bytes already shifted out of `low`; each slot may carry a ninth bit.
    std::vector<uint16_t> precarry_;
    uint64_t low_ = 0;
    uint16_t rng_ = 0x8000;
    // Starts at -9 so it crosses zero after one byte plus one carry bit.
    int cnt_ = -9;
};

} // namespace nyav2
