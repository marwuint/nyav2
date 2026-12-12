#pragma once

#include "Codec/cctx.hpp"
#include "Codec/rd_cost.hpp"
#include "Entropy/coeff_writer.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Entropy/partition_writer.hpp"
#include "Entropy/range_encoder.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Entropy/tx_writer.hpp"
#include "Entropy/txb_context.hpp"

#include <memory>
#include <optional>

// The cost in bits of syntax that mode decision considers coding, as a `Rate` (1/512 bit).
//
// A rate model answers "what would these symbols cost now": `set_context` names the entropy
// state (`FrameContext`) the symbols would be coded with, and each query takes the same syntax
// structs the writers of `Entropy/` take. The state moves on only when the search commits a
// decision: then the real writers code it (see `SymbolCounter`), and the next superblock's
// search names the new state.
//
// Two models:
//  - `EstimatedRateModel`, the default: ticket 52's estimator (`Entropy/rate_estimator`). The
//    writers run with a `CostCounter`, which costs each symbol under the CDFs as the state holds
//    them, and the coefficients are costed with table look-ups (`coeff_rate`). It leaves out the
//    adaptation of the CDFs within one query and the range coder's rounding.
//  - `ExactRateModel`, the reference: it runs the real writers on a copy of the state into a
//    range coder and reads the coder's bit count, so CDF adaptation within the queried syntax
//    and the coder's own rounding are included. Exact and slow.
//
// mode_decision_test bounds the difference of the two over a superblock.

namespace nyav2 {

// The rate of one transform block's coefficients syntax (with its transform type syntax), and
// the context byte the coefficients writer returns for it (`write_coefficients`), which goes
// above and left of the block for the blocks after it.
struct TxBlockRate {
    Rate rate;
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
    // meanwhile. A query may adapt `fc` while it runs and puts it back before it returns.
    virtual void set_context(FrameContext& fc) = 0;
    // The partition symbols of a block (none when the partition is inferred).
    [[nodiscard]] virtual Rate partition(PartitionSyntax const& syntax) = 0;
    // The mode info of a block of an intra frame.
    [[nodiscard]] virtual Rate intra_mode_info(IntraBlockSyntax const& syntax) = 0;
    // The mode info of a block of an inter frame.
    [[nodiscard]] virtual Rate inter_frame_mode_info(InterBlockSyntax const& syntax) = 0;
    // The transform size and partition symbols of a block.
    [[nodiscard]] virtual Rate palette_tokens(
        PaletteTokensSyntax const& syntax,
        ColorMap const& map
    ) = 0;
    [[nodiscard]] virtual Rate tx_size(BlockTxSyntax const& syntax) = 0;
    // The coefficients syntax of one transform block: all_zero, end of block, the transform
    // type syntax `tx_type` describes (luma only; empty for chroma, which codes none with
    // cross-chroma transforms off), levels, signs and escapes.
    [[nodiscard]] virtual TxBlockRate coefficients(
        CoeffBlock const& block,
        std::optional<TxTypeSyntax> const& tx_type
    ) = 0;
};

// Commits syntax: runs the real writers on the search's own entropy state, so the CDFs adapt
// as the tile writer's will, and returns what the symbols cost. Its range coder only counts:
// the bytes are never used.
class SymbolCounter {
  public:
    // Whether the rates returned are the range coder's. When nothing reads them, the writers
    // run without the coder: the CDFs adapt the same, and the rates are the estimate of the
    // adapting CDFs (`Adaptation::Committed`).
    void set_exact(bool exact) {
        exact_ = exact;
    }

    [[nodiscard]] Rate partition(FrameContext& fc, PartitionSyntax const& syntax);
    [[nodiscard]] Rate region(FrameContext& fc, BlockSize size, bool intra);
    [[nodiscard]] Rate intra_mode_info(FrameContext& fc, IntraBlockSyntax const& syntax);
    [[nodiscard]] Rate inter_frame_mode_info(FrameContext& fc, InterBlockSyntax const& syntax);
    [[nodiscard]] Rate palette_tokens(
        FrameContext& fc,
        PaletteTokensSyntax const& syntax,
        ColorMap const& map
    );
    [[nodiscard]] Rate tx_size(FrameContext& fc, BlockTxSyntax const& syntax);

    // `eob` is the block's end of block, `coded_eob(block)`, which the caller knows.
    [[nodiscard]] TxBlockRate coefficients(
        FrameContext& fc,
        CoeffBlock const& block,
        std::optional<TxTypeSyntax> const& tx_type,
        int eob,
        CctxSyntax const* cctx = nullptr
    ) NY_PRE(eob == coded_eob(block));

  private:
    // Restarts the coder; keeps the capacity of its byte buffer.
    void reset();
    [[nodiscard]] Rate since_reset() const;

    RangeEncoder encoder_;
    RangeEncoder const empty_;
    bool exact_ = true;
};

// The reference model. Each query codes into a fresh range coder on a copy of the state, then
// copies back the members the query's writers adapt (rate_model_test holds the lists to the
// writers). Exact and slow. One object per thread: queries reuse its buffers.
class ExactRateModel final : public RateModel {
  public:
    ExactRateModel();

    void set_context(FrameContext& fc) override;
    [[nodiscard]] Rate partition(PartitionSyntax const& syntax) override;
    [[nodiscard]] Rate region(BlockSize size, bool intra);
    [[nodiscard]] Rate intra_mode_info(IntraBlockSyntax const& syntax) override;
    // Restores the whole state: the inter syntax adapts too many members to list.
    [[nodiscard]] Rate inter_frame_mode_info(InterBlockSyntax const& syntax) override;
    [[nodiscard]] Rate palette_tokens(
        PaletteTokensSyntax const& syntax,
        ColorMap const& map
    ) override;
    [[nodiscard]] Rate tx_size(BlockTxSyntax const& syntax) override;
    [[nodiscard]] TxBlockRate coefficients(
        CoeffBlock const& block,
        std::optional<TxTypeSyntax> const& tx_type
    ) override;
    [[nodiscard]] TxBlockRate coefficients(
        CoeffBlock const& block,
        std::optional<TxTypeSyntax> const& tx_type,
        CctxSyntax const* cctx
    );

  private:
    // Equal to `*source_` between queries.
    std::unique_ptr<FrameContext> scratch_;
    FrameContext const* source_ = nullptr;
    SymbolCounter counter_;
};

// The context byte `write_coefficients` returns for `block`: the sum of its levels (at most
// 7) and the sign of its first coefficient (`with_dc_sign`).
[[nodiscard]] uint8_t coefficient_context(CoeffBlock const& block);

// The estimator. Coefficients are costed with `tables`, which its owner refreshes
// (`CoeffRateTables::refresh`) from the state `set_context` names before it queries
// coefficients, so the same tables can serve a trellis quantizer (Codec/rdoq.hpp). Every other
// query reads the CDFs of that state directly. Cheap to construct; queries allocate nothing.
class EstimatedRateModel final : public RateModel {
  public:
    explicit EstimatedRateModel(CoeffRateTables const& tables)
        : tables_(&tables) {}

    void set_context(FrameContext& fc) override;
    [[nodiscard]] Rate partition(PartitionSyntax const& syntax) override;
    [[nodiscard]] Rate intra_mode_info(IntraBlockSyntax const& syntax) override;
    [[nodiscard]] Rate inter_frame_mode_info(InterBlockSyntax const& syntax) override;
    [[nodiscard]] Rate palette_tokens(
        PaletteTokensSyntax const& syntax,
        ColorMap const& map
    ) override;
    [[nodiscard]] Rate tx_size(BlockTxSyntax const& syntax) override;
    [[nodiscard]] TxBlockRate coefficients(
        CoeffBlock const& block,
        std::optional<TxTypeSyntax> const& tx_type
    ) override;

    // The same for a block whose coefficient rate is known, as a quantizer returns it with
    // the levels: `rate` must be `coeff_rate(tables, block)` and `eob` `coded_eob(block)`.
    [[nodiscard]] TxBlockRate coefficients(
        CoeffBlock const& block,
        std::optional<TxTypeSyntax> const& tx_type,
        CoeffRate const& rate,
        int eob
    );

  private:
    CoeffRateTables const* tables_;
    FrameContext* fc_ = nullptr;
};

} // namespace nyav2
