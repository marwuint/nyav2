#pragma once

#include "Codec/rd_cost.hpp"
#include "Entropy/coeff_writer.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Entropy/partition_writer.hpp"
#include "Entropy/range_encoder.hpp"
#include "Entropy/tx_writer.hpp"

#include <memory>
#include <optional>

// The cost in bits of syntax that mode decision considers coding.
//
// A rate model answers "what would these symbols cost now": every query takes the entropy
// state (`FrameContext`) the symbols would be coded with, and the same syntax structs the
// writers of `Entropy/` take, and leaves the state as it was. The state itself moves on only
// when the search commits a decision: then the real writers code it (see `SymbolCounter`).
//
// `ExactRateModel` is the reference: it runs the real writers on a copy of the state into a
// range coder and reads the coder's bit count, so CDF adaptation within the queried syntax and
// the coder's own rounding are included. A table-driven estimator (ticket 52,
// `Entropy/rate_estimator`) plugs in as another implementation and is tested against this one.

namespace nyav2 {

class RateModel {
  public:
    RateModel() = default;
    RateModel(RateModel const&) = delete;
    RateModel(RateModel&&) = delete;
    RateModel& operator=(RateModel const&) = delete;
    RateModel& operator=(RateModel&&) = delete;
    virtual ~RateModel() = default;

    // The partition symbols of a block (none when the partition is inferred).
    [[nodiscard]] virtual Rate partition(FrameContext const& fc, PartitionSyntax const& syntax) = 0;
    // The mode info of a block of an intra frame.
    [[nodiscard]] virtual Rate intra_mode_info(
        FrameContext const& fc,
        IntraBlockSyntax const& syntax
    ) = 0;
    // The transform size and partition symbols of a block.
    [[nodiscard]] virtual Rate tx_size(FrameContext const& fc, BlockTxSyntax const& syntax) = 0;
    // The coefficients syntax of one transform block: all_zero, end of block, the transform
    // type syntax `tx_type` describes (luma only; empty for chroma, which codes none with
    // cross-chroma transforms off), levels, signs and escapes.
    [[nodiscard]] virtual Rate coefficients(
        FrameContext const& fc,
        CoeffBlock const& block,
        std::optional<TxTypeSyntax> const& tx_type
    ) = 0;
};

// Commits syntax: runs the real writers on the search's own entropy state, so the CDFs adapt
// as the tile writer's will, and returns what the symbols cost. Its range coder only counts:
// the bytes are never used.
class SymbolCounter {
  public:
    [[nodiscard]] Rate partition(FrameContext& fc, PartitionSyntax const& syntax);
    [[nodiscard]] Rate intra_mode_info(FrameContext& fc, IntraBlockSyntax const& syntax);
    [[nodiscard]] Rate tx_size(FrameContext& fc, BlockTxSyntax const& syntax);

    // Also gives the context byte the writer returns, which goes above and left of the block.
    struct CoeffResult {
        Rate rate;
        uint8_t context = 0;
        int eob = 0;
    };

    [[nodiscard]] CoeffResult coefficients(
        FrameContext& fc,
        CoeffBlock const& block,
        std::optional<TxTypeSyntax> const& tx_type
    );

  private:
    // Restarts the coder; keeps the capacity of its byte buffer.
    void reset();
    [[nodiscard]] Rate since_reset() const;

    RangeEncoder encoder_;
    RangeEncoder const empty_;
};

// The reference model. Each query copies `fc` (35 kB) and codes into a fresh range coder, so it
// is exact and slow. One object per thread: queries reuse its buffers.
class ExactRateModel final : public RateModel {
  public:
    ExactRateModel();

    [[nodiscard]] Rate partition(FrameContext const& fc, PartitionSyntax const& syntax) override;
    [[nodiscard]] Rate intra_mode_info(
        FrameContext const& fc,
        IntraBlockSyntax const& syntax
    ) override;
    [[nodiscard]] Rate tx_size(FrameContext const& fc, BlockTxSyntax const& syntax) override;
    [[nodiscard]] Rate coefficients(
        FrameContext const& fc,
        CoeffBlock const& block,
        std::optional<TxTypeSyntax> const& tx_type
    ) override;

  private:
    std::unique_ptr<FrameContext> scratch_;
    SymbolCounter counter_;
};

} // namespace nyav2
