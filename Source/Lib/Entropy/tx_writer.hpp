// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/bitstream.c, av2/common/blockd.h, av2/common/av2_common_int.h,
// av2/common/common_data.h, av2/common/entropymode.h, av2/common/pred_common.h

#pragma once

#include "Common/block_size.hpp"
#include "Common/prediction_mode.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/range_encoder.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// Transform size, partition and type syntax: AV2 spec 5.20.6 (`read_tx_size`,
// `read_block_tx_size`, `read_tx_partition`), 5.20.8.2 (`transform_type`, which also holds the
// secondary transform syntax), 5.20.8.3 (`get_tx_set`), `cctx_type` in 5.20.7.27 and the CDF
// selection of 8.3.2.
//
// Per block, `write_block_tx_size` goes after the mode info and the palette tokens and before
// any coefficients (spec `decode_block`). The transform type syntax sits inside the
// coefficients syntax of each transform block, between the end of block and the levels:
// `write_transform_type` for luma, `write_cctx_type` for the first chroma plane.

namespace nyav2 {

// AV2 spec Table 6.23; numeric values equal AVM's TX_PARTITION_TYPE.
enum class TxPartition : uint8_t {
    None,
    Split, // four quarters
    Horz, // two halves, one above the other
    Vert, // two halves side by side
    Horz4, // four horizontal strips
    Vert4, // four vertical strips
    Horz5, // a middle half with two quarters above and two below
    Vert5, // a middle half with two quarters left and two right
};

inline constexpr size_t tx_partition_count = 8;
inline constexpr size_t max_tx_partition_blocks = 5; // AVM: MAX_TX_PARTITIONS

[[nodiscard]] constexpr size_t to_index(TxPartition partition) {
    return static_cast<size_t>(partition);
}

[[nodiscard]] constexpr bool is_valid(TxPartition partition) {
    return to_index(partition) < tx_partition_count;
}

// AV2 spec 5.20.6.3, find_tx_size (AVM get_tx_size): the transform of `width` x `height`
// samples, Invalid when there is none.
[[nodiscard]] TxSize find_tx_size(int width, int height);

// One transform block of a partition, at (`row4`, `col4`) in 4-sample units from the top left
// of the partitioned transform.
struct TxBlock {
    TxSize size = TxSize::Tx4x4;
    int row4 = 0;
    int col4 = 0;
};

// The transform blocks of a partition in coding order (spec `residual`: rows of blocks, except
// Vert5, which spec `LumaTxScanOrder` codes in columns).
struct TxPartitionBlocks {
    std::array<TxBlock, max_tx_partition_blocks> blocks{};
    int count = 0;

    [[nodiscard]] std::span<TxBlock const> view() const {
        return std::span<TxBlock const>{blocks}.first(static_cast<size_t>(count));
    }
};

// True when every block that `partition` cuts `size` into is a transform size (spec: it is a
// requirement of bitstream conformance that set_tx_size does not return TX_INVALID). AVM:
// use_tx_partition for a block that may be partitioned.
[[nodiscard]] bool tx_partition_fits(TxPartition partition, TxSize size) NY_PRE(
    is_valid(partition)
) NY_PRE(is_valid(size));

// The blocks of spec read_tx_partition. AVM: get_tx_partition_sizes.
[[nodiscard]] TxPartitionBlocks tx_partition_blocks(TxPartition partition, TxSize size) NY_PRE(
    is_valid(partition)
) NY_PRE(is_valid(size)) NY_PRE(tx_partition_fits(partition, size));

// True when the transform partition syntax of a luma block of `size` can code `partition`: the
// partition fits `max_rect_tx_size(size)`, the syntax has a code for it, and with
// `reduced_tx_part_set` it is one of None, Split, Horz and Vert (AVM's encoder never codes the
// others then, and the 2-or-3 way case cannot). Blocks larger than 64 on a side and 4x4 blocks
// only have None.
[[nodiscard]] bool tx_partition_allowed(
    BlockSize size,
    TxPartition partition,
    bool reduced_tx_part_set
) NY_PRE(is_valid(size)) NY_PRE(is_valid(partition));

// What spec read_block_tx_size reads for a luma block (also in the luma tree of a separate
// chroma tree). The partition applies to each 64x64 chunk of a larger block, where it is
// always None.
struct BlockTxSyntax {
    BlockSize block_size = BlockSize::Block4x4;
    bool is_inter = false; // spec `is_inter` (intra block copy counts as inter)
    bool skip = false; // spec `skip_flag`; only inter blocks can be skipped
    bool lossless = false; // spec `Lossless` of the block's segment
    bool fsc_mode = false; // forward skip coding chosen for the block
    bool tx_mode_select = false; // frame `TxMode == TX_MODE_SELECT`
    bool reduced_tx_part_set = false; // sequence `reduced_tx_part_set`
    TxPartition partition = TxPartition::None;
    // Spec `lossless_tx_size`: a lossless block uses the largest transform of at most 32x32
    // instead of 4x4.
    bool lossless_tx_size = false;
};

// True when the syntax codes `tx_do_partition` (and maybe a partition type) for the block.
[[nodiscard]] bool tx_partition_coded(BlockTxSyntax const& block);

// True when the syntax codes `lossless_tx_size` for the block.
[[nodiscard]] bool lossless_tx_size_coded(BlockTxSyntax const& block);

// The decisions are ones the syntax can carry: the partition is None unless it is coded, and
// then allowed; `lossless_tx_size` is false unless it is coded; only inter blocks skip.
[[nodiscard]] bool is_codable(BlockTxSyntax const& block);

// The transform the partition splits (spec `maxRectTxSize`, or the lossless transform size),
// per 64x64 chunk for larger blocks. AVM: get_vartx_max_txsize.
[[nodiscard]] TxSize max_block_tx_size(BlockTxSyntax const& block) NY_PRE(is_codable(block));

// The luma transform blocks of one 64x64 chunk (the whole block when it is not larger).
[[nodiscard]] TxPartitionBlocks block_tx_blocks(BlockTxSyntax const& block) NY_PRE(
    is_codable(block)
);

// `Encoder` is `RangeEncoder`, or `CostCounter` (rate_estimator.hpp) to cost the syntax
// without coding it; the .cpp instantiates both.
// Spec read_tx_size / read_block_tx_size / read_tx_partition for the encoder: writes
// `lossless_tx_size`, or `tx_do_partition` and `tx_partition_type` / `tx_2or3_partition_type`,
// or nothing, and adapts the CDFs. AVM: write_tx_partition and the lossless_tx_size symbol in
// write_modes_b.
template<class Encoder>
void write_block_tx_size(Encoder& enc, FrameContext& fc, BlockTxSyntax const& block) NY_PRE(
    is_codable(block)
);

// AV2 spec 5.20.8.3 transform sets.
enum class TxSet : uint8_t {
    DctOnly,
    Intra1, // 7 mode dependent types
    Intra2, // 2 mode dependent types (reduced sets)
    Inter1, // all 16 types
    Inter2, // 12 types, 16x16 square size class
    DctIdtx, // DCT_DCT and IDTX
    DctIdtxIddct, // DCT_DCT, IDTX, V_DCT and H_DCT
    Wide64, // 4 types for a transform 64 wide and less than 32 high
    High64,
    Wide32, // 8 types for a transform 32 wide and less than 32 high
    High32,
};

// AV2 spec 5.20.8.3, get_tx_set. `reduced` is the frame's `reduced_tx_set` (0 to 3) for luma,
// or the sequence's `enable_chroma_dctonly` for chroma. AVM: av2_get_ext_tx_set_type.
[[nodiscard]] TxSet tx_set(TxSize size, bool is_inter, int reduced) NY_PRE(is_valid(size)) NY_PRE(
    reduced >= 0 && reduced <= 3
);

// AV2 spec 5.20.7.29, compute_tx_type, for a chroma transform block of `size` in a frame that is
// not lossless (AVM av2_get_tx_type): DCT_DCT with `chroma_dctonly` (the sequence's
// enable_chroma_dctonly). Else an inter block's is `luma_type`, TxTypes at the luma position of
// the chroma block: the primary type of the luma transform block there, DCT_DCT when that block
// codes no coefficient. An intra block's follows `uv_dir`, its chroma mode after
// wide_angle_mapping for the transform size (DC_PRED for UV_CFL_PRED). Either is DCT_DCT where
// the chroma set of the size does not hold it.
[[nodiscard]] TxType chroma_tx_type(
    TxSize size,
    bool is_inter,
    bool chroma_dctonly,
    TxType luma_type,
    PredictionMode uv_dir
) NY_PRE(is_valid(size)) NY_PRE(is_inter ? is_valid(luma_type) : is_intra_mode(uv_dir));

// What the transform type syntax of a luma transform block depends on.
struct TxTypeContext {
    TxSize tx_size = TxSize::Tx4x4;
    bool is_inter = false;
    bool lossless = false;
    bool fsc_mode = false;
    int reduced_tx_set = 0; // frame `reduced_tx_set`
    bool enable_intra_ist = false; // sequence `enable_intra_ist`
    bool enable_inter_ist = false; // sequence `enable_inter_ist`
    // Intra blocks: spec `intraDir`, the luma mode after wide_angle_mapping for this transform
    // size (AVM get_intra_mode). Not read for inter blocks.
    PredictionMode intra_mode = PredictionMode::Dc;
};

[[nodiscard]] constexpr bool is_valid(TxTypeContext const& ctx) {
    return is_valid(ctx.tx_size) && ctx.reduced_tx_set >= 0 && ctx.reduced_tx_set <= 3
           && (ctx.is_inter || is_intra_mode(ctx.intra_mode)) && !(ctx.fsc_mode && ctx.is_inter);
}

// Bit `t` is set when primary type `t` can be coded for a luma block with end of block `eob`
// (the value the coefficients syntax coded, at least 1). A single type means nothing is coded.
[[nodiscard]] uint16_t allowed_tx_types(TxTypeContext const& ctx, int eob) NY_PRE(
    is_valid(ctx)
) NY_PRE(eob >= 1);

// True when the syntax codes `sec_tx_type` for a block of primary type `tx_type`.
[[nodiscard]] bool secondary_tx_coded(TxTypeContext const& ctx, TxType tx_type, int eob) NY_PRE(
    is_valid(ctx)
) NY_PRE(is_valid(tx_type)) NY_PRE(eob >= 1);

// Number of values `most_probable_stx_set` has: 4 for an ADST_ADST block of at least 8x8,
// else 7.
[[nodiscard]] int most_probable_stx_set_count(TxSize size, TxType tx_type) NY_PRE(
    is_valid(size)
) NY_PRE(is_valid(tx_type));

// The transform type decisions of a luma transform block.
struct TxTypeSyntax {
    TxTypeContext context;
    TxType tx_type = TxType::DctDct; // primary type
    int sec_tx_type = 0; // 0 (none) or the kernel 1 to 3 of the secondary transform
    // Coded value of the kernel set for an intra block with a secondary transform; see
    // `stx_kernel_set` in Transform/secondary_block.hpp for the mapping.
    int most_probable_stx_set = 0;
};

// True when `syntax` is what the syntax can carry for a block with end of block `eob`.
[[nodiscard]] bool is_codable(TxTypeSyntax const& syntax, int eob);

// The primary part of spec transform_type: `lossless_inter_tx_type`, `is_long_side_dct`,
// `inter_tx_type`, `inter_tx_type_offset` or `intra_tx_type`. AVM: av2_write_tx_type.
template<class Encoder>
void write_primary_tx_type(
    Encoder& enc,
    FrameContext& fc,
    TxTypeSyntax const& syntax,
    int eob
) NY_PRE(is_codable(syntax, eob));

// The secondary part of spec transform_type: `sec_tx_type` and `most_probable_stx_set`. AVM:
// av2_write_sec_tx_type.
template<class Encoder>
void write_secondary_tx_type(
    Encoder& enc,
    FrameContext& fc,
    TxTypeSyntax const& syntax,
    int eob
) NY_PRE(is_codable(syntax, eob));

// AV2 spec 5.20.8.2, transform_type: the primary then the secondary part. Called by the
// coefficients syntax of a luma block right after its end of block.
template<class Encoder>
void write_transform_type(
    Encoder& enc,
    FrameContext& fc,
    TxTypeSyntax const& syntax,
    int eob
) NY_PRE(is_codable(syntax, eob));

// AV2 spec `cctx_type` (6.19.7.23); numeric values equal AVM's CctxType.
enum class CctxType : uint8_t {
    None,
    Rotate45,
    Rotate30,
    Rotate60,
    RotateMinus45,
    RotateMinus30,
    RotateMinus60,
};

inline constexpr size_t cctx_type_count = 7;

[[nodiscard]] constexpr size_t to_index(CctxType type) {
    return static_cast<size_t>(type);
}

[[nodiscard]] constexpr bool is_valid(CctxType type) {
    return to_index(type) < cctx_type_count;
}

// What the cross-chroma transform syntax depends on.
struct CctxContext {
    bool enable_cctx = false; // sequence `enable_cctx`
    bool lossless = false;
    bool is_inter = false;
    int ss_x = 1;
    int ss_y = 1;
    // Spec `ChromaMiSize`: the luma size of the block that carries the chroma.
    BlockSize chroma_block_size = BlockSize::Block8x8;
};

[[nodiscard]] constexpr bool is_valid(CctxContext const& ctx) {
    return (ctx.ss_x == 0 || ctx.ss_x == 1) && (ctx.ss_y == 0 || ctx.ss_y == 1)
           && (ctx.ss_x == 1 || ctx.ss_y == 0) && is_valid(ctx.chroma_block_size)
           && is_valid(subsampled_size(ctx.chroma_block_size, ctx.ss_x, ctx.ss_y));
}

// AV2 spec 5.20.7.27, is_cctx_allowed. AVM: is_cctx_allowed.
[[nodiscard]] bool is_cctx_allowed(CctxContext const& ctx) NY_PRE(is_valid(ctx));

// True when the U block with end of block `eob` codes `cctx_type`.
[[nodiscard]] bool cctx_type_coded(CctxContext const& ctx, int eob) NY_PRE(is_valid(ctx)) NY_PRE(
    eob >= 0
);

// Writes `cctx_type` of a U transform block that has coefficients. AVM: av2_write_cctx_type.
template<class Encoder>
void write_cctx_type(Encoder& enc, FrameContext& fc, CctxContext const& ctx, CctxType type, int eob) NY_PRE(
    is_valid(ctx)
) NY_PRE(is_valid(type)) NY_PRE(cctx_type_coded(ctx, eob) || type == CctxType::None);

// The transform size of a chroma block (spec `get_tx_size` for plane 1 and 2, with the 4x4 of
// a lossless block from spec `residual`). AVM: av2_get_tx_size for chroma,
// av2_get_max_uv_txsize.
[[nodiscard]] TxSize
chroma_tx_size(BlockSize chroma_block_size, int ss_x, int ss_y, bool lossless) NY_PRE(is_valid(chroma_block_size)) NY_PRE(
    ss_x == 0 || ss_x == 1
) NY_PRE(ss_y == 0 || ss_y == 1) NY_PRE(is_valid(subsampled_size(chroma_block_size, ss_x, ss_y)));

} // namespace nyav2
