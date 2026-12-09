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
// A rate model answers "what would these symbols cost now": `set_context` names the entropy
// state (`FrameContext`) the symbols would be coded with, and each query takes the same syntax
// structs the writers of `Entropy/` take. The state moves on only when the search commits a
// decision: then the real writers code it (see `SymbolCounter`), and the next superblock's
// search names the new state.
//
// `ExactRateModel` is the reference: it runs the real writers on a copy of the state into a
// range coder and reads the coder's bit count, so CDF adaptation within the queried syntax and
// the coder's own rounding are included. A table-driven estimator (ticket 52,
// `Entropy/rate_estimator`) plugs in as another implementation, builds its tables in
// `set_context`, and is tested against this one.

namespace nyav2 {

// The rate of one transform block's coefficients syntax, and the context byte the coefficients
// writer returns for it (`write_coefficients`), which goes above and left of the block for the
// blocks after it.
struct ExactCoeffRate {
    ExactRate rate;
    uint8_t context = 0;
};

class RateModel {
  public:
    RateModel() = default;
    RateModel(RateModel const&) = delete;
    RateModel(RateModel&&) = delete;
    RateModel& operator=(RateModel const&) = delete;
    RateModel& operator=(RateModel&&) = delete;
    virtual ~RateModel() = default;

    // The state the queries read until the next call. `fc` must outlive them and not change
    // meanwhile.
    virtual void set_context(FrameContext const& fc) = 0;
    // The partition symbols of a block (none when the partition is inferred).
    [[nodiscard]] virtual ExactRate partition(PartitionSyntax const& syntax) = 0;
    // The mode info of a block of an intra frame.
    [[nodiscard]] virtual ExactRate intra_mode_info(IntraBlockSyntax const& syntax) = 0;
    // The transform size and partition symbols of a block.
    [[nodiscard]] virtual ExactRate tx_size(BlockTxSyntax const& syntax) = 0;
    // The coefficients syntax of one transform block: all_zero, end of block, the transform
    // type syntax `tx_type` describes (luma only; empty for chroma, which codes none with
    // cross-chroma transforms off), levels, signs and escapes.
    [[nodiscard]] virtual ExactCoeffRate coefficients(
        CoeffBlock const& block,
        std::optional<TxTypeSyntax> const& tx_type
    ) = 0;
};

// Commits syntax: runs the real writers on the search's own entropy state, so the CDFs adapt
// as the tile writer's will, and returns what the symbols cost. Its range coder only counts:
// the bytes are never used.
class SymbolCounter {
  public:
    [[nodiscard]] ExactRate partition(FrameContext& fc, PartitionSyntax const& syntax);
    [[nodiscard]] ExactRate intra_mode_info(FrameContext& fc, IntraBlockSyntax const& syntax);
    [[nodiscard]] ExactRate tx_size(FrameContext& fc, BlockTxSyntax const& syntax);

    [[nodiscard]] ExactCoeffRate coefficients(
        FrameContext& fc,
        CoeffBlock const& block,
        std::optional<TxTypeSyntax> const& tx_type
    );

  private:
    // Restarts the coder; keeps the capacity of its byte buffer.
    void reset();
    [[nodiscard]] ExactRate since_reset() const;

    RangeEncoder encoder_;
    RangeEncoder const empty_;
};

// The reference model. Each query codes into a fresh range coder on a copy of the state, then
// copies back the members the query's writers adapt (rate_model_test holds the lists to the
// writers). Exact and slow. One object per thread: queries reuse its buffers.
class ExactRateModel final : public RateModel {
  public:
    ExactRateModel();

    void set_context(FrameContext const& fc) override;
    [[nodiscard]] ExactRate partition(PartitionSyntax const& syntax) override;
    [[nodiscard]] ExactRate intra_mode_info(IntraBlockSyntax const& syntax) override;
    [[nodiscard]] ExactRate tx_size(BlockTxSyntax const& syntax) override;
    [[nodiscard]] ExactCoeffRate coefficients(
        CoeffBlock const& block,
        std::optional<TxTypeSyntax> const& tx_type
    ) override;

  private:
    // Equal to `*source_` between queries.
    std::unique_ptr<FrameContext> scratch_;
    FrameContext const* source_ = nullptr;
    SymbolCounter counter_;
};

} // namespace nyav2
