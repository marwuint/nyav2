#include "Codec/rate_model.hpp"

#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstring>
#include <type_traits>

namespace nyav2 {

void SymbolCounter::reset() {
    // Copy assignment keeps the vector's capacity, so the coder stops allocating once its
    // buffer has grown to the largest block.
    encoder_ = empty_;
}

Rate SymbolCounter::since_reset() const {
    return rate_of_tell_frac(encoder_.tell_frac() - empty_.tell_frac());
}

Rate SymbolCounter::partition(FrameContext& fc, PartitionSyntax const& syntax) {
    if (!exact_) {
        CostCounter counter(Adaptation::Committed);
        write_partition(counter, fc, syntax);
        return counter.rate();
    }
    reset();
    write_partition(encoder_, fc, syntax);
    return since_reset();
}

Rate SymbolCounter::region(FrameContext& fc, BlockSize size, bool intra) {
    if (!exact_) {
        CostCounter counter(Adaptation::Committed);
        write_region_type(counter, fc, size, intra);
        return counter.rate();
    }
    reset();
    write_region_type(encoder_, fc, size, intra);
    return since_reset();
}

Rate SymbolCounter::intra_mode_info(FrameContext& fc, IntraBlockSyntax const& syntax) {
    if (!exact_) {
        CostCounter counter(Adaptation::Committed);
        write_intra_frame_mode_info(counter, fc, syntax);
        return counter.rate();
    }
    reset();
    write_intra_frame_mode_info(encoder_, fc, syntax);
    return since_reset();
}

Rate SymbolCounter::inter_frame_mode_info(FrameContext& fc, InterBlockSyntax const& syntax) {
    if (!exact_) {
        CostCounter counter(Adaptation::Committed);
        write_inter_frame_mode_info(counter, fc, syntax);
        return counter.rate();
    }
    reset();
    write_inter_frame_mode_info(encoder_, fc, syntax);
    return since_reset();
}

Rate SymbolCounter::palette_tokens(
    FrameContext& fc,
    PaletteTokensSyntax const& syntax,
    ColorMap const& map
) {
    if (!exact_) {
        return palette_tokens_rate(fc, syntax, map, Adaptation::Committed);
    }
    reset();
    write_palette_tokens(encoder_, fc, syntax, map);
    return since_reset();
}

Rate SymbolCounter::tx_size(FrameContext& fc, BlockTxSyntax const& syntax) {
    if (!exact_) {
        CostCounter counter(Adaptation::Committed);
        write_block_tx_size(counter, fc, syntax);
        return counter.rate();
    }
    reset();
    write_block_tx_size(encoder_, fc, syntax);
    return since_reset();
}

TxBlockRate SymbolCounter::coefficients(
    FrameContext& fc,
    CoeffBlock const& block,
    std::optional<TxTypeSyntax> const& tx_type,
    int const eob,
    CctxSyntax const* cctx
) {
    if (!exact_) {
        CostCounter counter(Adaptation::Committed);
        uint8_t const context = write_coefficients(counter, fc, block, eob, [&](int coded) {
            if (tx_type) {
                write_transform_type(counter, fc, *tx_type, coded);
            } else if (cctx != nullptr) {
                write_cctx_type(counter, fc, cctx->context, cctx->type, coded);
            }
        });
        return {.rate = counter.rate(), .context = context};
    }
    reset();
    uint8_t const context = write_coefficients(encoder_, fc, block, eob, [&](int coded) {
        if (tx_type) {
            write_transform_type(encoder_, fc, *tx_type, coded);
        } else if (cctx != nullptr) {
            write_cctx_type(encoder_, fc, cctx->context, cctx->type, coded);
        }
    });
    return {.rate = since_reset(), .context = context};
}

namespace {

static_assert(
    std::is_trivially_copyable_v<FrameContext> && std::is_standard_layout_v<FrameContext>
);

struct ByteRange {
    size_t begin = 0;
    size_t end = 0;
};

// What the coefficients and transform type writers adapt: the coefficient CDFs lead the
// struct, and the transform type CDFs sit together further on (rate_model_test checks that a
// coefficients query changes nothing else).
constexpr std::array<ByteRange, 2> coefficient_state{
    {
        {.begin = 0, .end = offsetof(FrameContext, inter_single_mode_cdf)},
        {
            .begin = offsetof(FrameContext, intra_ext_tx_cdf),
            .end = offsetof(FrameContext, cctx_type_cdf) + sizeof(FrameContext::cctx_type_cdf),
        },
    },
};

// The members `write_partition` adapts.
void restore_partition(FrameContext& to, FrameContext const& from) {
    to.do_split_cdf = from.do_split_cdf;
    to.do_square_split_cdf = from.do_square_split_cdf;
    to.rect_type_cdf = from.rect_type_cdf;
    to.do_ext_partition_cdf = from.do_ext_partition_cdf;
    to.do_uneven_4way_partition_cdf = from.do_uneven_4way_partition_cdf;
}

// The members `write_intra_frame_mode_info` adapts.
void restore_mode_info(FrameContext& to, FrameContext const& from) {
    to.seg = from.seg;
    to.intrabc_cdf = from.intrabc_cdf;
    to.gdf_cdf = from.gdf_cdf;
    to.cdef_cdf = from.cdef_cdf;
    to.cdef_strength_index0_cdf = from.cdef_strength_index0_cdf;
    to.ccso_cdf = from.ccso_cdf;
    to.delta_q_cdf = from.delta_q_cdf;
    to.y_mode_set_cdf = from.y_mode_set_cdf;
    to.y_mode_idx_cdf = from.y_mode_idx_cdf;
    to.y_mode_idx_offset_cdf = from.y_mode_idx_offset_cdf;
    to.uv_mode_cdf = from.uv_mode_cdf;
    to.cfl_cdf = from.cfl_cdf;
    to.cfl_alpha_cdf = from.cfl_alpha_cdf;
    to.cfl_index_cdf = from.cfl_index_cdf;
    to.cfl_mhccp_cdf = from.cfl_mhccp_cdf;
    to.cfl_sign_cdf = from.cfl_sign_cdf;
    to.mrl_index_cdf = from.mrl_index_cdf;
    to.multi_line_mrl_cdf = from.multi_line_mrl_cdf;
    to.fsc_mode_cdf = from.fsc_mode_cdf;
    to.dpcm_cdf = from.dpcm_cdf;
    to.dpcm_vert_horz_cdf = from.dpcm_vert_horz_cdf;
    to.dpcm_uv_cdf = from.dpcm_uv_cdf;
    to.dpcm_uv_vert_horz_cdf = from.dpcm_uv_vert_horz_cdf;
    to.filter_dir_cdf = from.filter_dir_cdf;
    to.intra_dip_cdf = from.intra_dip_cdf;
    to.intra_dip_mode_n6_cdf = from.intra_dip_mode_n6_cdf;
    to.palette_y_mode_cdf = from.palette_y_mode_cdf;
    to.palette_y_size_cdf = from.palette_y_size_cdf;
}

// The members `write_block_tx_size` adapts.
void restore_tx_size(FrameContext& to, FrameContext const& from) {
    to.txfm_do_partition_cdf = from.txfm_do_partition_cdf;
    to.txfm_4way_partition_type_cdf = from.txfm_4way_partition_type_cdf;
    to.txfm_2or3_way_partition_type_cdf = from.txfm_2or3_way_partition_type_cdf;
    to.lossless_tx_size_cdf = from.lossless_tx_size_cdf;
}

} // namespace

ExactRateModel::ExactRateModel()
    : scratch_(std::make_unique<FrameContext>()) {}

void ExactRateModel::set_context(FrameContext& fc) {
    source_ = &fc;
    *scratch_ = fc;
}

Rate ExactRateModel::partition(PartitionSyntax const& syntax) {
    NY_ASSERT(source_ != nullptr);
    Rate const rate = counter_.partition(*scratch_, syntax);
    restore_partition(*scratch_, *source_);
    return rate;
}

Rate ExactRateModel::region(BlockSize size, bool intra) {
    NY_ASSERT(source_ != nullptr);
    Rate const rate = counter_.region(*scratch_, size, intra);
    scratch_->region_type_cdf = source_->region_type_cdf;
    return rate;
}

Rate ExactRateModel::intra_mode_info(IntraBlockSyntax const& syntax) {
    NY_ASSERT(source_ != nullptr);
    Rate const rate = counter_.intra_mode_info(*scratch_, syntax);
    restore_mode_info(*scratch_, *source_);
    if (syntax.use_intrabc) {
        scratch_->intrabc_mode_cdf = source_->intrabc_mode_cdf;
        scratch_->intrabc_bv_precision_cdf = source_->intrabc_bv_precision_cdf;
        scratch_->skip_txfm_cdfs = source_->skip_txfm_cdfs;
        scratch_->ndvc = source_->ndvc;
    }
    return rate;
}

Rate ExactRateModel::inter_frame_mode_info(InterBlockSyntax const& syntax) {
    NY_ASSERT(source_ != nullptr);
    Rate const rate = counter_.inter_frame_mode_info(*scratch_, syntax);
    *scratch_ = *source_;
    return rate;
}

Rate ExactRateModel::palette_tokens(PaletteTokensSyntax const& syntax, ColorMap const& map) {
    NY_ASSERT(source_ != nullptr);
    Rate const rate = counter_.palette_tokens(*scratch_, syntax, map);
    scratch_->identity_row_cdf_y = source_->identity_row_cdf_y;
    scratch_->palette_y_color_index_cdf = source_->palette_y_color_index_cdf;
    return rate;
}

Rate ExactRateModel::tx_size(BlockTxSyntax const& syntax) {
    NY_ASSERT(source_ != nullptr);
    Rate const rate = counter_.tx_size(*scratch_, syntax);
    restore_tx_size(*scratch_, *source_);
    return rate;
}

TxBlockRate ExactRateModel::coefficients(
    CoeffBlock const& block,
    std::optional<TxTypeSyntax> const& tx_type
) {
    return coefficients(block, tx_type, nullptr);
}

TxBlockRate ExactRateModel::coefficients(
    CoeffBlock const& block,
    std::optional<TxTypeSyntax> const& tx_type,
    CctxSyntax const* cctx
) {
    NY_ASSERT(source_ != nullptr);
    TxBlockRate const rate =
        counter_.coefficients(*scratch_, block, tx_type, coded_eob(block), cctx);
    auto const* const from = reinterpret_cast<std::byte const*>(source_);
    auto* const to = reinterpret_cast<std::byte*>(scratch_.get());
    for (ByteRange const range : coefficient_state) {
        std::memcpy(to + range.begin, from + range.begin, range.end - range.begin);
    }
    return rate;
}

uint8_t coefficient_context(CoeffBlock const& block) {
    int sum = 0;
    for (int32_t const coeff : block.coeffs) {
        sum += coeff < 0 ? -coeff : coeff;
        if (sum >= coeff_context_mask) {
            sum = coeff_context_mask;
            break;
        }
    }
    int32_t const dc = block.coeffs.empty() ? 0 : block.coeffs[0];
    return static_cast<uint8_t>(with_dc_sign(sum, dc));
}

void EstimatedRateModel::set_context(FrameContext& fc) {
    fc_ = &fc;
}

Rate EstimatedRateModel::partition(PartitionSyntax const& syntax) {
    NY_ASSERT(fc_ != nullptr);
    return partition_rate(*fc_, syntax);
}

Rate EstimatedRateModel::intra_mode_info(IntraBlockSyntax const& syntax) {
    NY_ASSERT(fc_ != nullptr);
    return intra_mode_info_rate(*fc_, syntax);
}

Rate EstimatedRateModel::inter_frame_mode_info(InterBlockSyntax const& syntax) {
    NY_ASSERT(fc_ != nullptr);
    return inter_frame_mode_info_rate(*fc_, syntax);
}

Rate EstimatedRateModel::palette_tokens(PaletteTokensSyntax const& syntax, ColorMap const& map) {
    NY_ASSERT(fc_ != nullptr);
    return palette_tokens_rate(*fc_, syntax, map);
}

Rate EstimatedRateModel::tx_size(BlockTxSyntax const& syntax) {
    NY_ASSERT(fc_ != nullptr);
    return block_tx_size_rate(*fc_, syntax);
}

TxBlockRate EstimatedRateModel::coefficients(
    CoeffBlock const& block,
    std::optional<TxTypeSyntax> const& tx_type
) {
    return coefficients(block, tx_type, coeff_rate(*tables_, block), coded_eob(block));
}

TxBlockRate EstimatedRateModel::coefficients(
    CoeffBlock const& block,
    std::optional<TxTypeSyntax> const& tx_type,
    CoeffRate const& rate,
    int eob
) {
    NY_ASSERT(fc_ != nullptr);
    TxBlockRate out{.rate = rate.total(), .context = 0};
    if (eob == 0) {
        return out;
    }
    if (tx_type) {
        out.rate += transform_type_rate(*fc_, *tx_type, eob);
    }
    out.context = coefficient_context(block);
    return out;
}

} // namespace nyav2
