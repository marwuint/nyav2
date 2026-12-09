#include "Codec/rate_model.hpp"

namespace nyav2 {

void SymbolCounter::reset() {
    // Copy assignment keeps the vector's capacity, so the coder stops allocating once its
    // buffer has grown to the largest block.
    encoder_ = empty_;
}

Rate SymbolCounter::since_reset() const {
    return {static_cast<int64_t>(encoder_.tell_frac()) - static_cast<int64_t>(empty_.tell_frac())};
}

Rate SymbolCounter::partition(FrameContext& fc, PartitionSyntax const& syntax) {
    reset();
    write_partition(encoder_, fc, syntax);
    return since_reset();
}

Rate SymbolCounter::intra_mode_info(FrameContext& fc, IntraBlockSyntax const& syntax) {
    reset();
    write_intra_frame_mode_info(encoder_, fc, syntax);
    return since_reset();
}

Rate SymbolCounter::tx_size(FrameContext& fc, BlockTxSyntax const& syntax) {
    reset();
    write_block_tx_size(encoder_, fc, syntax);
    return since_reset();
}

SymbolCounter::CoeffResult SymbolCounter::coefficients(
    FrameContext& fc,
    CoeffBlock const& block,
    std::optional<TxTypeSyntax> const& tx_type
) {
    reset();
    int coded = 0;
    uint8_t const context = write_coefficients(encoder_, fc, block, [&](int eob) {
        coded = eob;
        if (tx_type) {
            write_transform_type(encoder_, fc, *tx_type, eob);
        }
    });
    return {.rate = since_reset(), .context = context, .eob = coded};
}

ExactRateModel::ExactRateModel()
    : scratch_(std::make_unique<FrameContext>()) {}

Rate ExactRateModel::partition(FrameContext const& fc, PartitionSyntax const& syntax) {
    *scratch_ = fc;
    return counter_.partition(*scratch_, syntax);
}

Rate ExactRateModel::intra_mode_info(FrameContext const& fc, IntraBlockSyntax const& syntax) {
    *scratch_ = fc;
    return counter_.intra_mode_info(*scratch_, syntax);
}

Rate ExactRateModel::tx_size(FrameContext const& fc, BlockTxSyntax const& syntax) {
    *scratch_ = fc;
    return counter_.tx_size(*scratch_, syntax);
}

Rate ExactRateModel::coefficients(
    FrameContext const& fc,
    CoeffBlock const& block,
    std::optional<TxTypeSyntax> const& tx_type
) {
    *scratch_ = fc;
    return counter_.coefficients(*scratch_, block, tx_type).rate;
}

} // namespace nyav2
