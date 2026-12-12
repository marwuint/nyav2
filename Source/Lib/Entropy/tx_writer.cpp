// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/bitstream.c, av2/common/blockd.h, av2/common/av2_common_int.h,
// av2/common/common_data.h, av2/common/entropymode.h, av2/common/pred_common.h

#include "Entropy/tx_writer.hpp"

#include "Common/block_size.hpp"
#include "Common/prediction_mode.hpp"
#include "Common/syntax_limits.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/cdf.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/range_encoder.hpp"
#include "Entropy/rate_estimator.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

namespace nyav2 {

namespace {

using enum TxType;

// Marks a block size without a group in the transform partition group tables.
constexpr uint8_t no_group = 255;

// Tables keep AVM's row layout; clang-format would turn every entry into its own line.
// clang-format off

// Size_To_Tx_Part_Group_Lookup (AVM size_to_tx_part_group_lookup), by BlockSize.
constexpr std::array<uint8_t, block_size_count> tx_part_group{
    0, 0, 0, 1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
};

// Size_To_Tx_Type_Group_Vert_And_Horz (AVM size_to_tx_type_group_vert_and_horz_lookup).
constexpr std::array<uint8_t, block_size_count> tx_type_group_vert_and_horz{
    no_group, no_group, no_group, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 9, 9, 9, 9,
    no_group, no_group, 10, 11, 12, 13, no_group, no_group, 10, 11,
};

// Size_To_Tx_Type_Group_Vert_Or_Horz (AVM size_to_tx_type_group_vert_or_horz_lookup).
constexpr std::array<uint8_t, block_size_count> tx_type_group_vert_or_horz{
    0, 0, 0, no_group, no_group, no_group, no_group, no_group, no_group, no_group, no_group,
    no_group, no_group, no_group, no_group, no_group, no_group, no_group, no_group, 1, 2,
    no_group, no_group, no_group, no_group, 1, 2, no_group, no_group,
};

// Size_Group (AVM size_group_lookup).
constexpr std::array<uint8_t, block_size_count> lossless_size_group{
    0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2,
};

// Size_Class (AVM av2_size_class), by TxSize.
constexpr std::array<uint8_t, tx_size_count> stx_size_class{
    0, 1, 2, 3, 3, 0, 0, 1, 1, 3, 3, 3, 3, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
};

// clang-format on

constexpr int intra_set1_size = 7; // AVM: INTRA_TX_SET1
constexpr int intra_set2_size = 2; // AVM: av2_num_reduced_tx_set
constexpr size_t md_size_classes = 4; // AVM: EXT_TX_SIZES
constexpr size_t md_modes = 13; // AVM: INTRA_MODES

// Md_Idx_To_Type[sizeInfo][intraDir][intra_tx_type] (AVM av2_md_idx2type).
constexpr std::array<std::array<std::array<TxType, intra_set1_size>, md_modes>, md_size_classes>
    md_idx_to_type{
        {
            {
                {
                    {DctDct, AdstAdst, AdstDct, DctAdst, AdstFlipadst, FlipadstAdst, HAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, AdstFlipadst, VDct, VAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, FlipadstAdst, HDct, HAdst},
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        FlipadstFlipadst,
                        AdstFlipadst,
                        FlipadstAdst,
                    },
                    {DctDct, AdstAdst, AdstDct, DctAdst, AdstFlipadst, FlipadstAdst, HAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, AdstFlipadst, VAdst, VFlipadst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, AdstFlipadst, FlipadstAdst, HAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, FlipadstAdst, HDct, HAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, AdstFlipadst, VDct, VAdst},
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        FlipadstFlipadst,
                        AdstFlipadst,
                        FlipadstAdst,
                    },
                    {DctDct, AdstAdst, AdstDct, DctAdst, AdstFlipadst, FlipadstAdst, VAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, AdstFlipadst, FlipadstAdst, HAdst},
                    {DctDct, AdstAdst, DctAdst, VDct, HDct, VAdst, HAdst},
                },
            },
            {
                {
                    {DctDct, AdstAdst, AdstDct, DctAdst, FlipadstDct, AdstFlipadst, FlipadstAdst},
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        AdstFlipadst,
                        FlipadstFlipadst,
                        FlipadstAdst,
                    },
                    {DctDct, AdstAdst, AdstDct, DctAdst, FlipadstAdst, FlipadstDct, AdstFlipadst},
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        FlipadstFlipadst,
                        AdstFlipadst,
                        FlipadstAdst,
                    },
                    {DctDct, AdstAdst, AdstDct, DctAdst, DctFlipadst, AdstFlipadst, FlipadstAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, DctFlipadst, AdstFlipadst, FlipadstAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, FlipadstDct, AdstFlipadst, FlipadstAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, FlipadstDct, FlipadstAdst, AdstFlipadst},
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        DctFlipadst,
                        FlipadstFlipadst,
                        AdstFlipadst,
                    },
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        FlipadstFlipadst,
                        AdstFlipadst,
                        FlipadstAdst,
                    },
                    {DctDct, AdstAdst, AdstDct, DctAdst, FlipadstDct, AdstFlipadst, FlipadstAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, DctFlipadst, AdstFlipadst, FlipadstAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, VDct, HDct, HAdst},
                },
            },
            {
                {
                    {DctDct, AdstAdst, AdstDct, DctAdst, FlipadstDct, AdstFlipadst, FlipadstAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, DctFlipadst, AdstFlipadst, FlipadstAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, FlipadstDct, FlipadstAdst, AdstFlipadst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, FlipadstDct, AdstFlipadst, FlipadstAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, FlipadstDct, AdstFlipadst, FlipadstAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, DctFlipadst, AdstFlipadst, FlipadstAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, FlipadstDct, AdstFlipadst, FlipadstAdst},
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        FlipadstDct,
                        FlipadstFlipadst,
                        FlipadstAdst,
                    },
                    {DctDct, AdstAdst, AdstDct, DctAdst, DctFlipadst, AdstFlipadst, FlipadstAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, FlipadstDct, AdstFlipadst, FlipadstAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, FlipadstDct, AdstFlipadst, FlipadstAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, DctFlipadst, AdstFlipadst, FlipadstAdst},
                    {DctDct, AdstAdst, AdstDct, DctAdst, VDct, HDct, VAdst},
                },
            },
            {
                {
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        FlipadstDct,
                        DctFlipadst,
                        FlipadstFlipadst,
                    },
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        FlipadstDct,
                        DctFlipadst,
                        FlipadstFlipadst,
                    },
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        FlipadstDct,
                        DctFlipadst,
                        FlipadstFlipadst,
                    },
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        FlipadstDct,
                        DctFlipadst,
                        FlipadstFlipadst,
                    },
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        FlipadstDct,
                        DctFlipadst,
                        FlipadstFlipadst,
                    },
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        FlipadstDct,
                        DctFlipadst,
                        FlipadstFlipadst,
                    },
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        FlipadstDct,
                        DctFlipadst,
                        FlipadstFlipadst,
                    },
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        FlipadstDct,
                        DctFlipadst,
                        FlipadstFlipadst,
                    },
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        FlipadstDct,
                        DctFlipadst,
                        FlipadstFlipadst,
                    },
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        FlipadstDct,
                        DctFlipadst,
                        FlipadstFlipadst,
                    },
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        FlipadstDct,
                        DctFlipadst,
                        FlipadstFlipadst,
                    },
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        FlipadstDct,
                        DctFlipadst,
                        FlipadstFlipadst,
                    },
                    {
                        DctDct,
                        AdstAdst,
                        AdstDct,
                        DctAdst,
                        FlipadstDct,
                        DctFlipadst,
                        FlipadstFlipadst,
                    },
                },
            },
        },
};

// AV2 spec 5.20.8.2 inversion tables: the type of each coded index.
constexpr std::array<TxType, 16> inter_set1{
    Idtx,
    VDct,
    HDct,
    VAdst,
    HAdst,
    VFlipadst,
    HFlipadst,
    DctDct,
    AdstDct,
    DctAdst,
    FlipadstDct,
    DctFlipadst,
    AdstAdst,
    FlipadstFlipadst,
    AdstFlipadst,
    FlipadstAdst,
};
constexpr std::array<TxType, 12> inter_set2{
    Idtx,
    VDct,
    HDct,
    DctDct,
    AdstDct,
    DctAdst,
    FlipadstDct,
    DctFlipadst,
    AdstAdst,
    FlipadstFlipadst,
    AdstFlipadst,
    FlipadstAdst,
};
constexpr std::array<TxType, 2> inter_set3{
    Idtx,
    DctDct,
};
constexpr std::array<TxType, 4> inter_set4{
    DctDct,
    VDct,
    HDct,
    Idtx,
};
// Tx_Type_Inv_Long[is_long_side_dct][high][index].
constexpr std::array<std::array<std::array<TxType, 4>, 2>, 2> inv_long{
    {
        {
            {
                {VDct, VAdst, VFlipadst, Idtx},
                {HDct, HAdst, HFlipadst, Idtx},
            },
        },
        {
            {
                {DctDct, AdstDct, FlipadstDct, HDct},
                {DctDct, DctAdst, DctFlipadst, VDct},
            },
        },
    },
};

// AVM: INTER_TX_TYPE_INDEX_COUNT, INTER_TX_TYPE_OFFSET1_COUNT, INTER_TX_TYPE_OFFSET2_COUNT.
constexpr int inter_tx_type_index_count = 8;
constexpr int inter_tx_type_offset1_count = 8;
constexpr int inter_tx_type_offset2_count = 4;
constexpr int long_side_type_count = 4;
constexpr int stx_type_count = 4; // AVM: STX_TYPES
// eobLim of spec transform_type (AVM IST_4x4_HEIGHT, IST_8x8_HEIGHT_RED, IST_8x8_HEIGHT).

template<size_t N>
[[nodiscard]] int index_of(std::span<TxType const, N> const table, TxType const type) {
    auto const it = std::ranges::find(table, type);
    return static_cast<int>(it - table.begin());
}

template<size_t N>
[[nodiscard]] uint16_t type_mask(std::span<TxType const, N> const table) {
    unsigned mask = 0;
    for (TxType const t : table) {
        mask |= 1U << to_index(t);
    }
    return static_cast<uint16_t>(mask);
}

[[nodiscard]] uint16_t type_bit(TxType const type) {
    return static_cast<uint16_t>(1U << to_index(type));
}

[[nodiscard]] bool is_long_set(TxSet const set) {
    return set == TxSet::Wide64 || set == TxSet::High64 || set == TxSet::Wide32
           || set == TxSet::High32;
}

[[nodiscard]] bool is_high_set(TxSet const set) {
    return set == TxSet::High64 || set == TxSet::High32;
}

// The `Md_Idx_To_Type` row of an intra block.
[[nodiscard]] std::span<TxType const, intra_set1_size> intra_types(
    TxSize const size,
    PredictionMode const intra_mode
) {
    return md_idx_to_type[stx_size_class[to_index(size)]][to_index(intra_mode)];
}

// Spec transform_type: true when the primary type has syntax (anything but the inferred
// cases). Lossless inter blocks are handled before this.
[[nodiscard]] bool codes_set_type(TxTypeContext const& ctx, TxSet const set) {
    return set != TxSet::DctOnly && !ctx.lossless && (ctx.reduced_tx_set != 2 || ctx.is_inter);
}

// The primary types `set` can code, for a block with this context.
[[nodiscard]] uint16_t set_types(TxTypeContext const& ctx, TxSet const set) {
    switch (set) {
    case TxSet::DctOnly:
        return type_bit(DctDct);
    case TxSet::Intra1:
        return type_mask(intra_types(ctx.tx_size, ctx.intra_mode));
    case TxSet::Intra2:
        return type_mask(intra_types(ctx.tx_size, ctx.intra_mode).first<intra_set2_size>());
    case TxSet::Inter1:
        return type_mask(std::span{inter_set1});
    case TxSet::Inter2:
        return type_mask(std::span{inter_set2});
    case TxSet::DctIdtx:
        return type_mask(std::span{inter_set3});
    case TxSet::DctIdtxIddct:
        return type_mask(std::span{inter_set4});
    case TxSet::Wide64:
        return type_mask(std::span{inv_long[1][0]});
    case TxSet::High64:
        return type_mask(std::span{inv_long[1][1]});
    case TxSet::Wide32:
        return type_mask(std::span{inv_long[0][0]}) | type_mask(std::span{inv_long[1][0]});
    case TxSet::High32:
        return type_mask(std::span{inv_long[0][1]}) | type_mask(std::span{inv_long[1][1]});
    }
    std::unreachable();
}

// AV2 spec 8.3.2, `inter_tx_type` and `inter_tx_type_offset`: the context from the position of
// the last coefficient. The offset context uses the unclamped size, which differs only for
// a 64 sample side; those transforms never code an offset. AVM: get_lp2tx_ctx.
[[nodiscard]] size_t eob_tx_ctx(TxSize const size, int const eob) {
    int const row = std::min(tx_width(size), 32);
    int const eoby = (eob - 1) / row;
    int const eobx = (eob - 1) % row;
    int const diag = eobx + eoby;
    if (diag < 2) {
        return 1;
    }
    if (diag > coded_tx_width(size) + coded_tx_height(size) - 4) {
        return 2;
    }
    return 0;
}

// Spec `is_long_side_dct` of a type in a Wide32/High32 set: the long side uses DCT.
[[nodiscard]] bool long_side_dct(TxSet const set, TxType const type) {
    return std::ranges::contains(inv_long[1][is_high_set(set) ? 1 : 0], type);
}

template<class Encoder>
void write_tx_partition(Encoder& enc, FrameContext& fc, BlockTxSyntax const& block) {
    size_t const bsize = to_index(block.block_size);
    TxSize const max = max_rect_tx_size(block.block_size);
    bool const allow_horz = find_tx_size(tx_width(max), tx_height(max) / 2) != TxSize::Invalid;
    bool const allow_vert = find_tx_size(tx_width(max) / 2, tx_height(max)) != TxSize::Invalid;
    size_t const fsc = block.fsc_mode ? 1 : 0;
    size_t const inter = block.is_inter ? 1 : 0;
    TxPartition const partition = block.partition;
    bool const do_partition = partition != TxPartition::None;
    enc.encode_symbol(
        do_partition ? 1 : 0,
        fc.txfm_do_partition_cdf[fsc][inter][tx_part_group[bsize]],
        2
    );
    if (!do_partition) {
        return;
    }
    if (allow_horz && allow_vert) {
        enc.encode_symbol(
            static_cast<int>(to_index(partition)) - 1,
            fc.txfm_4way_partition_type_cdf[fsc][inter][tx_type_group_vert_and_horz[bsize]],
            static_cast<int>(tx_partition_count) - 1
        );
    } else if (tx_type_group_vert_or_horz[bsize] > 0 && !block.reduced_tx_part_set) {
        bool const is_4way = partition == TxPartition::Horz4 || partition == TxPartition::Vert4;
        enc.encode_symbol(
            is_4way ? 1 : 0,
            fc.txfm_2or3_way_partition_type_cdf[fsc][inter][tx_type_group_vert_or_horz[bsize] - 1U],
            2
        );
    }
}

// Spec transform_type, primary part, for a block where `codes_set_type` holds.
template<class Encoder>
void write_set_type(
    Encoder& enc,
    FrameContext& fc,
    TxTypeContext const& ctx,
    TxSet const set,
    TxType const type,
    int const eob
) {
    size_t const inter = ctx.is_inter ? 1 : 0;
    size_t const sqr = to_index(square_tx_size(ctx.tx_size));
    if (is_long_set(set)) {
        bool const long_dct = long_side_dct(set, type);
        if (set == TxSet::Wide32 || set == TxSet::High32) {
            enc.encode_symbol(long_dct ? 1 : 0, fc.tx_ext_32_cdf[inter], 2);
        }
        int const index =
            index_of(std::span{inv_long[long_dct ? 1 : 0][is_high_set(set) ? 1 : 0]}, type);
        if (ctx.is_inter) {
            enc.encode_symbol(
                index,
                fc.inter_ext_tx_short_side_cdf[eob_tx_ctx(ctx.tx_size, eob)][sqr],
                long_side_type_count
            );
        } else {
            enc.encode_symbol(index, fc.intra_ext_tx_short_side_cdf[sqr], long_side_type_count);
        }
        return;
    }
    if (!ctx.is_inter) {
        // AVM intra_ext_tx_cdf[1] holds the 7 symbol set, [2] the 2 symbol (reduced) set.
        bool const reduced = set == TxSet::Intra2;
        enc.encode_symbol(
            index_of(intra_types(ctx.tx_size, ctx.intra_mode), type),
            fc.intra_ext_tx_cdf[reduced ? 2 : 1][sqr],
            reduced ? intra_set2_size : intra_set1_size
        );
        return;
    }
    size_t const ctx_eob = eob_tx_ctx(ctx.tx_size, eob);
    if (set == TxSet::Inter1 || set == TxSet::Inter2) {
        // AVM inter_tx_type_set / inter_tx_type_idx [0] is Inter1, [1] is Inter2.
        bool const set1 = set == TxSet::Inter1;
        size_t const signalling_set = set1 ? 0 : 1;
        int const index =
            set1 ? index_of(std::span{inter_set1}, type) : index_of(std::span{inter_set2}, type);
        int const high = index >= inter_tx_type_index_count ? 1 : 0;
        enc.encode_symbol(high, fc.inter_tx_type_set[signalling_set][ctx_eob][sqr], 2);
        int const offset = index - (high * inter_tx_type_index_count);
        if (high == 0) {
            enc.encode_symbol(
                offset,
                fc.inter_tx_type_idx[signalling_set][ctx_eob],
                inter_tx_type_index_count
            );
        } else if (set1) {
            enc.encode_symbol(
                offset,
                fc.inter_tx_type_offset_1[ctx_eob],
                inter_tx_type_offset1_count
            );
        } else {
            enc.encode_symbol(
                offset,
                fc.inter_tx_type_offset_2[ctx_eob],
                inter_tx_type_offset2_count
            );
        }
        return;
    }
    // AVM inter_ext_tx_cdf[3] is DCT_IDTX, [4] is DCT_IDTX_IDDCT.
    if (set == TxSet::DctIdtx) {
        enc.encode_symbol(
            index_of(std::span{inter_set3}, type),
            fc.inter_ext_tx_cdf[3][ctx_eob][sqr],
            static_cast<int>(inter_set3.size())
        );
    } else {
        enc.encode_symbol(
            index_of(std::span{inter_set4}, type),
            fc.inter_ext_tx_cdf[4][ctx_eob][sqr],
            static_cast<int>(inter_set4.size())
        );
    }
}

} // namespace

// AV2 spec 5.20.6.3
TxSize find_tx_size(int const width, int const height) {
    for (size_t i = 0; i < tx_size_count; ++i) {
        auto const size = static_cast<TxSize>(i);
        if (tx_width(size) == width && tx_height(size) == height) {
            return size;
        }
    }
    return TxSize::Invalid;
}

namespace {

// A block of a partition in samples, before the size is known to exist.
struct SampleBlock {
    int width;
    int height;
    int row;
    int col;
};

struct SampleBlocks {
    std::array<SampleBlock, max_tx_partition_blocks> blocks{};
    int count = 0;

    void add(int const row, int const col, int const height, int const width) {
        blocks[static_cast<size_t>(count)] =
            {.width = width, .height = height, .row = row, .col = col};
        ++count;
    }
};

// AV2 spec 5.20.6.3, the set_tx_size calls of read_tx_partition, listed in the coding order of
// 5.20.7.23 `residual` (rows of blocks; Vert5 sets LumaTxScanOrder and goes by columns).
[[nodiscard]] SampleBlocks partition_sample_blocks(TxPartition const partition, TxSize const size) {
    int const w = tx_width(size);
    int const h = tx_height(size);
    SampleBlocks out;
    switch (partition) {
    case TxPartition::None:
        out.add(0, 0, h, w);
        break;
    case TxPartition::Split:
        out.add(0, 0, h / 2, w / 2);
        out.add(0, w / 2, h / 2, w / 2);
        out.add(h / 2, 0, h / 2, w / 2);
        out.add(h / 2, w / 2, h / 2, w / 2);
        break;
    case TxPartition::Horz:
        out.add(0, 0, h / 2, w);
        out.add(h / 2, 0, h / 2, w);
        break;
    case TxPartition::Vert:
        out.add(0, 0, h, w / 2);
        out.add(0, w / 2, h, w / 2);
        break;
    case TxPartition::Horz4:
        for (int i = 0; i < 4; ++i) {
            out.add(i * h / 4, 0, h / 4, w);
        }
        break;
    case TxPartition::Vert4:
        for (int i = 0; i < 4; ++i) {
            out.add(0, i * w / 4, h, w / 4);
        }
        break;
    case TxPartition::Horz5:
        out.add(0, 0, h / 4, w / 2);
        out.add(0, w / 2, h / 4, w / 2);
        out.add(h / 4, 0, h / 2, w);
        out.add(3 * h / 4, 0, h / 4, w / 2);
        out.add(3 * h / 4, w / 2, h / 4, w / 2);
        break;
    case TxPartition::Vert5:
        out.add(0, 0, h / 2, w / 4);
        out.add(h / 2, 0, h / 2, w / 4);
        out.add(0, w / 4, h, w / 2);
        out.add(0, 3 * w / 4, h / 2, w / 4);
        out.add(h / 2, 3 * w / 4, h / 2, w / 4);
        break;
    }
    return out;
}

} // namespace

bool tx_partition_fits(TxPartition const partition, TxSize const size) {
    SampleBlocks const blocks = partition_sample_blocks(partition, size);
    for (int i = 0; i < blocks.count; ++i) {
        SampleBlock const& b = blocks.blocks[static_cast<size_t>(i)];
        if (find_tx_size(b.width, b.height) == TxSize::Invalid) {
            return false;
        }
    }
    return true;
}

TxPartitionBlocks tx_partition_blocks(TxPartition const partition, TxSize const size) {
    SampleBlocks const blocks = partition_sample_blocks(partition, size);
    TxPartitionBlocks out;
    out.count = blocks.count;
    auto const count = static_cast<size_t>(blocks.count);
    for (size_t i = 0; i < count; ++i) {
        SampleBlock const& b = blocks.blocks[i];
        out.blocks[i] = {
            .size = find_tx_size(b.width, b.height),
            .row4 = b.row / 4,
            .col4 = b.col / 4,
        };
    }
    return out;
}

// AV2 spec 5.20.6.3, read_tx_partition: which partitions the syntax can produce.
bool tx_partition_allowed(
    BlockSize const size,
    TxPartition const partition,
    bool const reduced_tx_part_set
) {
    if (partition == TxPartition::None) {
        return true;
    }
    if (size == BlockSize::Block4x4 || block_width(size) > 64 || block_height(size) > 64) {
        return false;
    }
    TxSize const max = max_rect_tx_size(size);
    if (!tx_partition_fits(partition, max)) {
        return false;
    }
    bool const allow_horz = find_tx_size(tx_width(max), tx_height(max) / 2) != TxSize::Invalid;
    bool const allow_vert = find_tx_size(tx_width(max) / 2, tx_height(max)) != TxSize::Invalid;
    if (reduced_tx_part_set && to_index(partition) > to_index(TxPartition::Vert)) {
        return false;
    }
    if (allow_horz && allow_vert) {
        return true;
    }
    bool const two_or_three = tx_type_group_vert_or_horz[to_index(size)] > 0;
    if (allow_horz) {
        return partition == TxPartition::Horz || (two_or_three && partition == TxPartition::Horz4);
    }
    return partition == TxPartition::Vert || (two_or_three && partition == TxPartition::Vert4);
}

// AV2 spec 5.20.6.1 and 5.20.6.2
bool tx_partition_coded(BlockTxSyntax const& block) {
    return block.tx_mode_select && !block.lossless && block.block_size != BlockSize::Block4x4
           && (!block.is_inter || !block.skip) && block_width(block.block_size) <= 64
           && block_height(block.block_size) <= 64;
}

bool lossless_tx_size_coded(BlockTxSyntax const& block) {
    return block.lossless && block.block_size != BlockSize::Block4x4
           && (block.is_inter || block.fsc_mode) && (!block.skip || !block.is_inter);
}

bool is_codable(BlockTxSyntax const& block) {
    if (!is_valid(block.block_size) || !is_valid(block.partition)) {
        return false;
    }
    if ((block.skip && !block.is_inter) || (block.fsc_mode && block.is_inter)) {
        return false;
    }
    if (block.lossless_tx_size && !lossless_tx_size_coded(block)) {
        return false;
    }
    if (!tx_partition_coded(block)) {
        return block.partition == TxPartition::None;
    }
    return tx_partition_allowed(block.block_size, block.partition, block.reduced_tx_part_set);
}

TxSize max_block_tx_size(BlockTxSyntax const& block) {
    if (block.lossless) {
        return block.lossless_tx_size ? lossless_max_tx_size(block.block_size) : TxSize::Tx4x4;
    }
    return max_rect_tx_size(block.block_size);
}

TxPartitionBlocks block_tx_blocks(BlockTxSyntax const& block) {
    return tx_partition_blocks(block.partition, max_block_tx_size(block));
}

template<class Encoder>
void write_block_tx_size(Encoder& enc, FrameContext& fc, BlockTxSyntax const& block) {
    if (lossless_tx_size_coded(block)) {
        enc.encode_symbol(
            block.lossless_tx_size ? 1 : 0,
            fc.lossless_tx_size_cdf[lossless_size_group[to_index(block.block_size)]]
                                   [block.is_inter ? 1 : 0],
            2
        );
    } else if (tx_partition_coded(block)) {
        write_tx_partition(enc, fc, block);
    }
}

// AV2 spec 5.20.8.3
TxSet tx_set(TxSize const size, bool const is_inter, int const reduced) {
    TxSize const sqr = square_tx_size(size);
    TxSize const sqr_up = square_up_tx_size(size);
    bool const wide = tx_width(size) > tx_height(size);
    if (sqr_up > TxSize::Tx32x32) {
        if (sqr >= TxSize::Tx32x32) {
            return TxSet::DctOnly;
        }
        return wide ? TxSet::Wide64 : TxSet::High64;
    }
    if (sqr_up == TxSize::Tx32x32 && sqr != TxSize::Tx32x32) {
        return wide ? TxSet::Wide32 : TxSet::High32;
    }
    if (!is_inter && sqr_up == TxSize::Tx32x32) {
        return TxSet::DctOnly;
    }
    if (sqr_up == TxSize::Tx32x32 || reduced == 1) {
        return is_inter ? TxSet::DctIdtx : TxSet::Intra2;
    }
    if (reduced == 2) {
        return TxSet::DctIdtx;
    }
    if (reduced == 3) {
        return is_inter ? TxSet::DctIdtxIddct : TxSet::Intra2;
    }
    if (is_inter) {
        return sqr == TxSize::Tx16x16 ? TxSet::Inter2 : TxSet::Inter1;
    }
    return TxSet::Intra1;
}

TxType chroma_tx_type(
    TxSize const size,
    bool const is_inter,
    bool const chroma_dctonly,
    TxType const luma_type,
    PredictionMode const uv_dir
) {
    if (chroma_dctonly) {
        return DctDct;
    }
    // Spec Mode_To_Txfm, by intra mode.
    static constexpr std::array<TxType, intra_mode_count> mode_to_txfm{
        DctDct, // DC_PRED
        AdstDct, // V_PRED
        DctAdst, // H_PRED
        DctDct, // D45_PRED
        AdstAdst, // D135_PRED
        AdstDct, // D113_PRED
        DctAdst, // D157_PRED
        DctAdst, // D203_PRED
        AdstDct, // D67_PRED
        AdstAdst, // SMOOTH_PRED
        AdstDct, // SMOOTH_V_PRED
        DctAdst, // SMOOTH_H_PRED
        AdstAdst, // PAETH_PRED
    };
    TxType const type = is_inter ? luma_type : mode_to_txfm[to_index(uv_dir)];
    // Spec is_tx_type_in_set: Tx_Type_In_Set_Intra holds every type for the two intra sets,
    // whatever the mode; every other row is the set's own types.
    TxSet const set = tx_set(size, is_inter, 0);
    uint16_t const in_set = set == TxSet::Intra1 || set == TxSet::Intra2
                                ? uint16_t{0xFFFF}
                                : set_types({.tx_size = size, .is_inter = is_inter}, set);
    return (in_set & type_bit(type)) != 0 ? type : DctDct;
}

// AV2 spec 5.20.8.2: the primary types each branch of transform_type can produce.
uint16_t allowed_tx_types(TxTypeContext const& ctx, int const eob) {
    if (ctx.fsc_mode) {
        return type_bit(Idtx);
    }
    if (!ctx.is_inter && eob == 1) {
        return type_bit(DctDct);
    }
    if (ctx.lossless && ctx.is_inter) {
        return ctx.tx_size == TxSize::Tx4x4 ? type_bit(DctDct) | type_bit(Idtx) : type_bit(Idtx);
    }
    TxSet const set = tx_set(ctx.tx_size, ctx.is_inter, ctx.reduced_tx_set);
    if (!codes_set_type(ctx, set)) {
        return type_bit(DctDct);
    }
    return set_types(ctx, set);
}

bool secondary_tx_coded(TxTypeContext const& ctx, TxType const tx_type, int const eob) {
    int const w = tx_width(ctx.tx_size);
    int const h = tx_height(ctx.tx_size);
    bool const large = w >= 8 && h >= 8;
    int eob_limit = ist_8x8_height;
    if (!large) {
        eob_limit = ist_4x4_height;
    } else if (ctx.tx_size == TxSize::Tx8x8 || tx_type == AdstAdst) {
        eob_limit = ist_8x8_height_red;
    }
    bool const mode_condition =
        ctx.is_inter ? ctx.enable_inter_ist && eob > 3 && tx_type == DctDct && w >= 16 && h >= 16
                     : ctx.enable_intra_ist && eob != 1;
    return mode_condition && !ctx.lossless && (tx_type == AdstAdst || tx_type == DctDct)
           && (ctx.is_inter || ctx.intra_mode != PredictionMode::Paeth) && eob <= eob_limit;
}

int most_probable_stx_set_count(TxSize const size, TxType const tx_type) {
    return tx_type == AdstAdst && tx_width(size) >= 8 && tx_height(size) >= 8 ? ist_reduced_set_size
                                                                              : ist_set_size;
}

bool is_codable(TxTypeSyntax const& syntax, int const eob) {
    TxTypeContext const& ctx = syntax.context;
    if (!is_valid(ctx) || eob < 1 || !is_valid(syntax.tx_type)) {
        return false;
    }
    if ((allowed_tx_types(ctx, eob) & type_bit(syntax.tx_type)) == 0) {
        return false;
    }
    if (syntax.sec_tx_type < 0 || syntax.sec_tx_type >= stx_type_count) {
        return false;
    }
    bool const stx_coded = secondary_tx_coded(ctx, syntax.tx_type, eob);
    if (!stx_coded && syntax.sec_tx_type != 0) {
        return false;
    }
    if (stx_coded && syntax.sec_tx_type != 0 && !ctx.is_inter) {
        return syntax.most_probable_stx_set >= 0
               && syntax.most_probable_stx_set
                      < most_probable_stx_set_count(ctx.tx_size, syntax.tx_type);
    }
    return syntax.most_probable_stx_set == 0;
}

// AV2 spec 5.20.8.2, transform_type up to the secondary transform.
template<class Encoder>
void write_primary_tx_type(
    Encoder& enc,
    FrameContext& fc,
    TxTypeSyntax const& syntax,
    int const eob
) {
    TxTypeContext const& ctx = syntax.context;
    if (ctx.fsc_mode || (!ctx.is_inter && eob == 1)) {
        return;
    }
    if (ctx.lossless && ctx.is_inter) {
        if (ctx.tx_size == TxSize::Tx4x4) {
            enc.encode_symbol(syntax.tx_type == Idtx ? 1 : 0, fc.lossless_inter_tx_type_cdf, 2);
        }
        return;
    }
    TxSet const set = tx_set(ctx.tx_size, ctx.is_inter, ctx.reduced_tx_set);
    if (codes_set_type(ctx, set)) {
        write_set_type(enc, fc, ctx, set, syntax.tx_type, eob);
    }
}

// AV2 spec 5.20.8.2, the `sec_tx_type` part of transform_type.
template<class Encoder>
void write_secondary_tx_type(
    Encoder& enc,
    FrameContext& fc,
    TxTypeSyntax const& syntax,
    int const eob
) {
    TxTypeContext const& ctx = syntax.context;
    if (!secondary_tx_coded(ctx, syntax.tx_type, eob)) {
        return;
    }
    enc.encode_symbol(
        syntax.sec_tx_type,
        fc.stx_cdf[ctx.is_inter ? 1 : 0][to_index(square_tx_size(ctx.tx_size))],
        stx_type_count
    );
    if (syntax.sec_tx_type == 0 || ctx.is_inter) {
        return;
    }
    int const count = most_probable_stx_set_count(ctx.tx_size, syntax.tx_type);
    if (count == ist_reduced_set_size) {
        enc.encode_symbol(
            syntax.most_probable_stx_set,
            fc.most_probable_stx_set_cdf_adst_adst,
            count
        );
    } else {
        enc.encode_symbol(syntax.most_probable_stx_set, fc.most_probable_stx_set_cdf, count);
    }
}

template<class Encoder>
void write_transform_type(
    Encoder& enc,
    FrameContext& fc,
    TxTypeSyntax const& syntax,
    int const eob
) {
    write_primary_tx_type(enc, fc, syntax, eob);
    write_secondary_tx_type(enc, fc, syntax, eob);
}

bool is_cctx_allowed(CctxContext const& ctx) {
    bool const is420 = ctx.ss_x == 1 && ctx.ss_y == 1;
    BlockSize const plane_size = subsampled_size(ctx.chroma_block_size, ctx.ss_x, ctx.ss_y);
    return ctx.enable_cctx && !ctx.lossless
           && (is420 || block_width(plane_size) < 32 || block_height(plane_size) < 32);
}

// AV2 spec 5.20.7.27: `cctx_type` follows the end of block of a U block with coefficients.
bool cctx_type_coded(CctxContext const& ctx, int const eob) {
    return eob > 0 && (ctx.is_inter || eob != 1) && is_cctx_allowed(ctx);
}

template<class Encoder>
void write_cctx_type(
    Encoder& enc,
    FrameContext& fc,
    CctxContext const& ctx,
    CctxType const type,
    int const eob
) {
    if (cctx_type_coded(ctx, eob)) {
        enc.encode_symbol(
            static_cast<int>(to_index(type)),
            fc.cctx_type_cdf,
            static_cast<int>(cctx_type_count)
        );
    }
}

// AV2 spec 5.20.7.25 and 5.20.7.23
TxSize chroma_tx_size(
    BlockSize const chroma_block_size,
    int const ss_x,
    int const ss_y,
    bool const lossless
) {
    if (lossless) {
        return TxSize::Tx4x4;
    }
    return max_rect_tx_size(subsampled_size(chroma_block_size, ss_x, ss_y));
}

// The syntax is written by the range encoder and costed by the rate estimator.
template void write_block_tx_size<RangeEncoder>(RangeEncoder&, FrameContext&, BlockTxSyntax const&);
template void write_primary_tx_type<RangeEncoder>(
    RangeEncoder&,
    FrameContext&,
    TxTypeSyntax const&,
    int
);
template void write_secondary_tx_type<RangeEncoder>(
    RangeEncoder&,
    FrameContext&,
    TxTypeSyntax const&,
    int
);
template void write_transform_type<RangeEncoder>(
    RangeEncoder&,
    FrameContext&,
    TxTypeSyntax const&,
    int
);
template void write_cctx_type<
    RangeEncoder>(RangeEncoder&, FrameContext&, CctxContext const&, CctxType, int);
template void write_block_tx_size<CostCounter>(CostCounter&, FrameContext&, BlockTxSyntax const&);
template void write_primary_tx_type<CostCounter>(
    CostCounter&,
    FrameContext&,
    TxTypeSyntax const&,
    int
);
template void write_secondary_tx_type<CostCounter>(
    CostCounter&,
    FrameContext&,
    TxTypeSyntax const&,
    int
);
template void write_transform_type<CostCounter>(
    CostCounter&,
    FrameContext&,
    TxTypeSyntax const&,
    int
);
template void write_cctx_type<
    CostCounter>(CostCounter&, FrameContext&, CctxContext const&, CctxType, int);

} // namespace nyav2
