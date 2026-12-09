// Compares the partition syntax with AVM:
// - the CDF contexts of do_split, do_square_split, rect_type, do_ext_partition and
//   do_uneven_4way_partition for every size that codes a partition and every pair of
//   neighbour sizes, against partition_plane_context fed with partition_context_lookup masks;
// - partition_allowed, partition_implied and inferred_partition against
//   init_allowed_partitions_for_signaling, av2_get_normative_forced_partition_type and
//   only_allowed_partition: every block size, every distance to the right and bottom picture
//   edges up to the block size (interior, right edge, bottom edge, corner), shared, luma and
//   chroma trees, intra frames with and without SDP, inter frames (mixed region and the luma
//   tree of an intra region), 4:2:0, 4:2:2, 4:4:4 and monochrome, every combination of the
//   extended and uneven 4-way partition flags and every maximum aspect ratio; then every block
//   of random superblock tree walks, which reach the chroma states of decode_partition (chroma
//   offsets, 8x32 and 32x8 middle chroma), the chroma tree that follows luma, extended SDP
//   regions in inter frames, inactive BRU superblocks and 64, 128 and 256 superblocks;
// - write_partition: written bytes and adapted CDFs against AVM's write_partition, and the
//   bytes read back with AVM's read_partition. Both are static functions in bitstream.c and
//   decodeframe.c, so they are transcribed below on top of AVM's header functions;
// - update_partition_context: during the walks, every neighbour size we keep maps through
//   partition_context_lookup to the mask AVM's update_partition_context stored.

#include "Codec/block_geometry.hpp"
#include "Common/block_size.hpp"
#include "Entropy/cdf.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/partition_writer.hpp"
#include "Entropy/range_encoder.hpp"
#include "check.hpp"
#include "random_cdf.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <print>
#include <random>
#include <span>
#include <vector>

extern "C" {
#include "av2/common/av2_common_int.h"
#include "av2/common/blockd.h"
#include "av2/common/common_data.h"
#include "avm_dsp/bitreader.h"
#include "avm_dsp/bitwriter.h"
#include "config/avm_dsp_rtcd.h"
}

namespace {

using nyav2::BlockSize;
using nyav2::ChromaState;
using nyav2::FrameContext;
using nyav2::PartitionBlock;
using nyav2::PartitionNeighbours;
using nyav2::PartitionPicture;
using nyav2::PartitionSet;
using nyav2::PartitionSyntax;
using nyav2::PartitionType;
using nyav2::RectType;
using nyav2::TreeType;

static_assert(static_cast<int>(TreeType::Shared) == SHARED_PART);
static_assert(static_cast<int>(TreeType::Luma) == LUMA_PART);
static_assert(static_cast<int>(TreeType::Chroma) == CHROMA_PART);
static_assert(static_cast<int>(RectType::Horz) == HORZ);
static_assert(static_cast<int>(RectType::Vert) == VERT);
static_assert(PARTITION_CONTEXTS == 64);
static_assert(SQUARE_SPLIT_CONTEXTS == 8);
static_assert(BLOCK_INVALID == static_cast<int>(BlockSize::Invalid));
static_assert(PARTITION_INVALID == static_cast<int>(PartitionType::Invalid));
static_assert(UNEVEN_4A == 0 && UNEVEN_4B == 1);

// A FrameContext holds the same bytes as the CDFs at the start of a FRAME_CONTEXT, which then
// has `int initialized` (frame_context_oracle checks every member), so one is copied into the
// other.
static_assert(offsetof(FRAME_CONTEXT, initialized) >= sizeof(FrameContext));
static_assert(offsetof(FrameContext, do_split_cdf) == offsetof(FRAME_CONTEXT, do_split_cdf));
static_assert(
    offsetof(FrameContext, do_square_split_cdf) == offsetof(FRAME_CONTEXT, do_square_split_cdf)
);
static_assert(offsetof(FrameContext, rect_type_cdf) == offsetof(FRAME_CONTEXT, rect_type_cdf));
static_assert(
    offsetof(FrameContext, do_ext_partition_cdf) == offsetof(FRAME_CONTEXT, do_ext_partition_cdf)
);
static_assert(
    offsetof(FrameContext, do_uneven_4way_partition_cdf)
    == offsetof(FRAME_CONTEXT, do_uneven_4way_partition_cdf)
);

BLOCK_SIZE avm_size(BlockSize const size) {
    return static_cast<BLOCK_SIZE>(nyav2::to_index(size));
}

PARTITION_TYPE avm_partition(PartitionType const p) {
    return static_cast<PARTITION_TYPE>(nyav2::to_index(p));
}

TREE_TYPE avm_tree(TreeType const t) {
    return static_cast<TREE_TYPE>(t);
}

PartitionType ours_partition(int const p) {
    return static_cast<PartitionType>(p);
}

uint32_t below(std::mt19937& rng, uint32_t const limit) {
    return static_cast<uint32_t>(rng() % limit);
}

bool chance(std::mt19937& rng, double const p) {
    return std::uniform_real_distribution<double>(0.0, 1.0)(rng) < p;
}

constexpr int above_array_size = 2048;

// One partition decision, as we see it and as AVM sees it.
struct Case {
    PartitionSyntax ours;
    bool intra = true;
    bool enable_sdp = false;
    // AVM's view of the tree walk: the block's chroma reference info, its parent's region and
    // the luma tree a 64x64 chroma tree may follow.
    CHROMA_REF_INFO chroma_ref{};
    REGION_TYPE parent_region = INTRA_REGION;
    PARTITION_TREE const* luma_tree = nullptr;
    // AVM's partition context masks at the four cells partition_plane_context reads.
    std::array<PARTITION_CONTEXT, 4> masks{};
};

std::array<PARTITION_CONTEXT, 4> masks_of(PartitionNeighbours const& n) {
    return {
        partition_context_lookup[nyav2::to_index(n.above)].above,
        partition_context_lookup[nyav2::to_index(n.above_mid)].above,
        partition_context_lookup[nyav2::to_index(n.left)].left,
        partition_context_lookup[nyav2::to_index(n.left_mid)].left,
    };
}

void print_case(Case const& k) {
    PartitionPicture const& pic = k.ours.picture;
    PartitionBlock const& b = k.ours.block;
    std::println(
        stderr,
        "  size {} at ({}, {}) in {}x{} mi, tree {}, chroma offset {} has {}, mixed {}, follows "
        "{}, bru {}, ss {}{} mono {}, ext {} uneven {} ratio {}, intra {} sdp {}, partition {}",
        nyav2::to_index(b.size),
        b.mi_row,
        b.mi_col,
        pic.mi_cols,
        pic.mi_rows,
        static_cast<int>(b.tree_type),
        b.chroma.chroma_offset,
        b.chroma.has_chroma,
        b.mixed_region,
        static_cast<int>(b.followed_luma_partition),
        b.bru_active,
        pic.ss_x,
        pic.ss_y,
        pic.monochrome,
        pic.enable_ext_partitions,
        pic.enable_uneven_4way_partitions,
        pic.max_pb_aspect_ratio,
        k.intra,
        k.enable_sdp,
        static_cast<int>(k.ours.partition)
    );
}

// Counts a mismatch and prints the first ones with their case.
void mismatch(char const* const what, int const ours, int const theirs, Case const& k) {
    static int printed = 0;
    if (printed++ < 20) {
        std::println(stderr, "{}: ours {} AVM {}", what, ours, theirs);
        print_case(k);
    }
    CHECK(ours == theirs);
}

int log2_of(int const v) {
    int n = 0;
    while ((1 << (n + 1)) <= v) {
        ++n;
    }
    return n;
}

// The AV2_COMMON and MACROBLOCKD fields the partition functions read, loaded from a case.
class Avm {
  public:
    Avm()
        : cm_(std::make_unique<AV2_COMMON>())
        , xd_(std::make_unique<MACROBLOCKD>()) {
        above_.fill(0);
    }

    void load(Case const& k) {
        PartitionPicture const& pic = k.ours.picture;
        PartitionBlock const& b = k.ours.block;
        cm_->mi_params.mi_rows = pic.mi_rows;
        cm_->mi_params.mi_cols = pic.mi_cols;
        SequenceHeader& seq = cm_->seq_params;
        seq.subsampling_x = pic.ss_x;
        seq.subsampling_y = pic.ss_y;
        seq.monochrome = pic.monochrome ? 1 : 0;
        seq.enable_ext_partitions = pic.enable_ext_partitions ? 1 : 0;
        seq.enable_uneven_4way_partitions = pic.enable_uneven_4way_partitions ? 1 : 0;
        seq.max_pb_aspect_ratio_log2_m1 =
            static_cast<uint8_t>(log2_of(pic.max_pb_aspect_ratio) - 1);
        seq.enable_sdp = k.enable_sdp ? 1 : 0;
        cm_->current_frame.frame_type = k.intra ? KEY_FRAME : INTER_FRAME;
        cm_->sb_size = BLOCK_256X256;
        xd_->tree_type = avm_tree(b.tree_type);
        int const plane = b.tree_type == TreeType::Chroma ? 1 : 0;
        xd_->above_partition_context[plane] = above_.data();
        auto const c = static_cast<size_t>(b.mi_col);
        auto const half_wide = static_cast<size_t>(nyav2::block_width_mi(b.size) / 2);
        above_.at(c) = k.masks[0];
        above_.at(c + half_wide) = k.masks[1];
        auto const r = static_cast<size_t>(b.mi_row & MAX_MIB_MASK);
        auto const half_high = static_cast<size_t>(nyav2::block_height_mi(b.size) / 2);
        std::span<PARTITION_CONTEXT> const left(xd_->left_partition_context[plane]);
        left[r] = k.masks[2];
        left[r + half_high] = k.masks[3];
    }

    [[nodiscard]] AV2_COMMON const* cm() const {
        return cm_.get();
    }

    [[nodiscard]] MACROBLOCKD* xd() const {
        return xd_.get();
    }

  private:
    std::unique_ptr<AV2_COMMON> cm_;
    std::unique_ptr<MACROBLOCKD> xd_;
    std::array<PARTITION_CONTEXT, above_array_size> above_{};
};

std::array<bool, ALL_PARTITION_TYPES> avm_allowed(Avm const& a, Case const& k) {
    std::array<bool, ALL_PARTITION_TYPES> allowed{};
    PartitionBlock const& b = k.ours.block;
    init_allowed_partitions_for_signaling(
        allowed.data(),
        a.cm(),
        avm_tree(b.tree_type),
        k.parent_region,
        b.mi_row,
        b.mi_col,
        k.ours.picture.ss_x,
        k.ours.picture.ss_y,
        avm_size(b.size),
        &k.chroma_ref
    );
    return allowed;
}

PARTITION_TYPE avm_forced(Avm const& a, Case const& k) {
    PartitionBlock const& b = k.ours.block;
    return av2_get_normative_forced_partition_type(
        &a.cm()->mi_params,
        avm_tree(b.tree_type),
        k.ours.picture.ss_x,
        k.ours.picture.ss_y,
        b.mi_row,
        b.mi_col,
        avm_size(b.size),
        k.luma_tree
    );
}

// AVM write_partition (av2/encoder/bitstream.c, static), transcribed. The partition tree
// nodes are replaced by what they supply (Case::chroma_ref, parent_region, luma_tree),
// bru_is_sb_active() by the block's bru_active, and the asserts by CHECKs.
void avm_write_partition(Avm const& a, Case const& k, avm_writer* const w) {
    MACROBLOCKD const* const xd = a.xd();
    PartitionBlock const& b = k.ours.block;
    int const mi_row = b.mi_row;
    int const mi_col = b.mi_col;
    BLOCK_SIZE const bsize = avm_size(b.size);
    PARTITION_TYPE const p = avm_partition(k.ours.partition);
    bool const sb_active = b.bru_active;
    int const plane = xd->tree_type == CHROMA_PART;

    PARTITION_TYPE derived_partition = avm_forced(a, k);
    std::array<bool, ALL_PARTITION_TYPES> partition_allowed = avm_allowed(a, k);
    if (derived_partition != PARTITION_INVALID && partition_allowed[derived_partition]) {
        CHECK(p == derived_partition);
        return;
    }
    derived_partition = only_allowed_partition(partition_allowed.data());
    if (derived_partition != PARTITION_INVALID) {
        CHECK(p == derived_partition);
        return;
    }
    FRAME_CONTEXT* const ec_ctx = xd->tile_ctx;

    bool do_split = p != PARTITION_NONE;
    bool implied_do_split = false;
    if (is_do_split_implied(partition_allowed.data(), &implied_do_split)) {
        if (!sb_active) {
            do_split = false;
        } else {
            CHECK(do_split == implied_do_split);
        }
    } else {
        if (!sb_active) {
            do_split = false;
        } else {
            int const ctx = partition_plane_context(xd, mi_row, mi_col, bsize, 0, SPLIT_CTX_MODE);
            avm_write_symbol(w, do_split ? 1 : 0, ec_ctx->do_split_cdf[plane][ctx], 2);
        }
    }
    if (!do_split) {
        return;
    }

    bool const do_square_split = p == PARTITION_SPLIT;
    if (partition_allowed[PARTITION_SPLIT]) {
        int const square_split_ctx =
            partition_plane_context(xd, mi_row, mi_col, bsize, 0, SQUARE_SPLIT_CTX_MODE);
        avm_write_symbol(
            w,
            do_square_split ? 1 : 0,
            ec_ctx->do_square_split_cdf[plane][square_split_ctx],
            2
        );
    }
    if (do_square_split) {
        return;
    }

    RECT_PART_TYPE rect_type = rect_type_implied_by_bsize(bsize, xd->tree_type);
    if (rect_type == RECT_INVALID) {
        rect_type = only_allowed_rect_type(partition_allowed.data());
    }
    if (rect_type == RECT_INVALID) {
        rect_type = get_rect_part_type(p);
        int const ctx = partition_plane_context(xd, mi_row, mi_col, bsize, 0, RECT_TYPE_CTX_MODE);
        avm_write_symbol(w, rect_type, ec_ctx->rect_type_cdf[plane][ctx], NUM_RECT_PARTS);
    } else {
        CHECK(rect_type == get_rect_part_type(p));
    }

    bool const do_ext_partition = p >= PARTITION_HORZ_3;
    bool implied_do_ext = false;
    if (is_do_ext_partition_implied(partition_allowed.data(), rect_type, &implied_do_ext)) {
        CHECK(do_ext_partition == implied_do_ext);
    } else {
        int const ctx =
            partition_plane_context(xd, mi_row, mi_col, bsize, rect_type, EXT_PART_CTX_MODE);
        avm_write_symbol(
            w,
            do_ext_partition ? 1 : 0,
            ec_ctx->do_ext_partition_cdf[plane][0][ctx],
            2
        );
    }
    if (do_ext_partition) {
        bool const do_uneven_4way_partition = p >= PARTITION_HORZ_4A;
        bool implied_do_uneven_4way = false;
        if (is_do_uneven_4way_partition_implied(
                partition_allowed.data(),
                rect_type,
                &implied_do_uneven_4way
            )) {
            CHECK(do_uneven_4way_partition == implied_do_uneven_4way);
        } else {
            int const ctx =
                partition_plane_context(xd, mi_row, mi_col, bsize, rect_type, FOUR_WAY_CTX_MODE);
            avm_write_symbol(
                w,
                do_uneven_4way_partition ? 1 : 0,
                ec_ctx->do_uneven_4way_partition_cdf[plane][0][ctx],
                2
            );
        }
        if (do_uneven_4way_partition) {
            UNEVEN_4WAY_PART_TYPE const uneven_4way_type =
                (p == PARTITION_HORZ_4A || p == PARTITION_VERT_4A) ? UNEVEN_4A : UNEVEN_4B;
            avm_write_bit(w, uneven_4way_type);
        }
    }
}

// Rect_Part_Table of AVM read_partition.
constexpr std::array<std::array<std::array<std::array<PARTITION_TYPE, NUM_RECT_PARTS>, 2>, 2>, 2>
    rect_part_table{{
        {{
            {{{PARTITION_HORZ, PARTITION_VERT}, {PARTITION_HORZ, PARTITION_VERT}}},
            {{{PARTITION_HORZ, PARTITION_VERT}, {PARTITION_HORZ, PARTITION_VERT}}},
        }},
        {{
            {{{PARTITION_HORZ_3, PARTITION_VERT_3}, {PARTITION_HORZ_3, PARTITION_VERT_3}}},
            {{{PARTITION_HORZ_4A, PARTITION_VERT_4A}, {PARTITION_HORZ_4B, PARTITION_VERT_4B}}},
        }},
    }};

// AVM read_partition (av2/decoder/decodeframe.c, static) and the is_partition_point test of
// its caller decode_partition, transcribed the same way (a bridge frame is not modelled).
PARTITION_TYPE avm_read_partition(Avm const& a, Case const& k, avm_reader* const r) {
    MACROBLOCKD const* const xd = a.xd();
    PartitionBlock const& b = k.ours.block;
    int const mi_row = b.mi_row;
    int const mi_col = b.mi_col;
    BLOCK_SIZE const bsize = avm_size(b.size);
    bool const sb_active = b.bru_active;
    if (!is_partition_point(bsize)) {
        return PARTITION_NONE;
    }
    FRAME_CONTEXT* const ec_ctx = xd->tile_ctx;
    int const plane = xd->tree_type == CHROMA_PART;

    PARTITION_TYPE derived_partition = avm_forced(a, k);
    std::array<bool, ALL_PARTITION_TYPES> partition_allowed = avm_allowed(a, k);
    if (derived_partition != PARTITION_INVALID && partition_allowed[derived_partition]) {
        return derived_partition;
    }
    derived_partition = only_allowed_partition(partition_allowed.data());
    if (derived_partition != PARTITION_INVALID) {
        return derived_partition;
    }

    bool do_split = false;
    bool implied_do_split = false;
    if (is_do_split_implied(partition_allowed.data(), &implied_do_split)) {
        do_split = sb_active ? implied_do_split : false;
    } else {
        if (!sb_active) {
            do_split = false;
        } else {
            int const ctx = partition_plane_context(xd, mi_row, mi_col, bsize, 0, SPLIT_CTX_MODE);
            do_split =
                avm_read_symbol(r, ec_ctx->do_split_cdf[plane][ctx], 2, ACCT_INFO("do_split")) != 0;
        }
    }
    if (!do_split) {
        return PARTITION_NONE;
    }

    if (partition_allowed[PARTITION_SPLIT]) {
        int const square_split_ctx =
            partition_plane_context(xd, mi_row, mi_col, bsize, 0, SQUARE_SPLIT_CTX_MODE);
        bool const do_square_split = avm_read_symbol(
                                         r,
                                         ec_ctx->do_square_split_cdf[plane][square_split_ctx],
                                         2,
                                         ACCT_INFO("do_square_split")
                                     )
                                     != 0;
        if (do_square_split) {
            return PARTITION_SPLIT;
        }
    }

    RECT_PART_TYPE rect_type = rect_type_implied_by_bsize(bsize, xd->tree_type);
    if (rect_type == RECT_INVALID) {
        rect_type = only_allowed_rect_type(partition_allowed.data());
    }
    if (rect_type == RECT_INVALID) {
        int const ctx = partition_plane_context(xd, mi_row, mi_col, bsize, 0, RECT_TYPE_CTX_MODE);
        rect_type = static_cast<RECT_PART_TYPE>(avm_read_symbol(
            r,
            ec_ctx->rect_type_cdf[plane][ctx],
            NUM_RECT_PARTS,
            ACCT_INFO("rect_type")
        ));
    }

    bool do_ext_partition = false;
    bool do_uneven_4way_partition = false;
    int uneven_4way_partition_type = UNEVEN_4A;
    bool implied_do_ext = false;
    if (is_do_ext_partition_implied(partition_allowed.data(), rect_type, &implied_do_ext)) {
        do_ext_partition = implied_do_ext;
    } else {
        int const ctx =
            partition_plane_context(xd, mi_row, mi_col, bsize, rect_type, EXT_PART_CTX_MODE);
        do_ext_partition = avm_read_symbol(
                               r,
                               ec_ctx->do_ext_partition_cdf[plane][0][ctx],
                               2,
                               ACCT_INFO("do_ext_partition")
                           )
                           != 0;
    }
    if (do_ext_partition) {
        bool implied_do_uneven_4way = false;
        if (is_do_uneven_4way_partition_implied(
                partition_allowed.data(),
                rect_type,
                &implied_do_uneven_4way
            )) {
            do_uneven_4way_partition = implied_do_uneven_4way;
        } else {
            int const ctx =
                partition_plane_context(xd, mi_row, mi_col, bsize, rect_type, FOUR_WAY_CTX_MODE);
            do_uneven_4way_partition = avm_read_symbol(
                                           r,
                                           ec_ctx->do_uneven_4way_partition_cdf[plane][0][ctx],
                                           2,
                                           ACCT_INFO("do_uneven_4way_partition")
                                       )
                                       != 0;
        }
        if (do_uneven_4way_partition) {
            uneven_4way_partition_type = avm_read_bit(r, ACCT_INFO("uneven_4way_partition_type"));
        }
    }
    return rect_part_table[do_ext_partition ? 1 : 0][do_uneven_4way_partition ? 1 : 0]
                          [static_cast<size_t>(uneven_4way_partition_type)][rect_type];
}

// Compares the allowed set, the implied and inferred partitions and every context of a case.
void check_rules(Avm const& a, Case const& k) {
    PartitionPicture const& pic = k.ours.picture;
    PartitionBlock const& b = k.ours.block;
    std::array<bool, ALL_PARTITION_TYPES> const theirs = avm_allowed(a, k);
    PartitionSet const ours = nyav2::partition_allowed(pic, b);
    int ours_bits = 0;
    int theirs_bits = 0;
    for (int p = 0; p < ALL_PARTITION_TYPES; ++p) {
        ours_bits |= ours.contains(ours_partition(p)) ? 1 << p : 0;
        theirs_bits |= theirs[static_cast<size_t>(p)] ? 1 << p : 0;
    }
    if (ours_bits != theirs_bits) {
        mismatch("allowed partitions", ours_bits, theirs_bits, k);
    }

    PARTITION_TYPE const forced = avm_forced(a, k);
    PartitionType const implied = nyav2::partition_implied(pic, b);
    if (static_cast<int>(implied) != forced) {
        mismatch("implied partition", static_cast<int>(implied), forced, k);
    }

    PARTITION_TYPE inferred = PARTITION_INVALID;
    if (forced != PARTITION_INVALID && theirs[forced]) {
        inferred = forced;
    } else {
        inferred = only_allowed_partition(theirs.data());
        if (inferred == PARTITION_INVALID && !b.bru_active) {
            inferred = PARTITION_NONE;
        }
    }
    PartitionType const ours_inferred = nyav2::inferred_partition(pic, b);
    if (static_cast<int>(ours_inferred) != inferred) {
        mismatch("inferred partition", static_cast<int>(ours_inferred), inferred, k);
    }

    if (!nyav2::is_partition_point(b.size)) {
        return;
    }
    MACROBLOCKD const* const xd = a.xd();
    BLOCK_SIZE const bsize = avm_size(b.size);
    PartitionNeighbours const& n = k.ours.neighbours;
    int const split = partition_plane_context(xd, b.mi_row, b.mi_col, bsize, 0, SPLIT_CTX_MODE);
    if (nyav2::do_split_context(b.size, n) != split) {
        mismatch("do_split context", nyav2::do_split_context(b.size, n), split, k);
    }
    int const rect = partition_plane_context(xd, b.mi_row, b.mi_col, bsize, 0, RECT_TYPE_CTX_MODE);
    if (nyav2::rect_type_context(b.size, n) != rect) {
        mismatch("rect_type context", nyav2::rect_type_context(b.size, n), rect, k);
    }
    if (b.size == BlockSize::Block128x128 || b.size == BlockSize::Block256x256) {
        int const square =
            partition_plane_context(xd, b.mi_row, b.mi_col, bsize, 0, SQUARE_SPLIT_CTX_MODE);
        if (nyav2::square_split_context(b.size, n) != square) {
            mismatch(
                "do_square_split context",
                nyav2::square_split_context(b.size, n),
                square,
                k
            );
        }
    }
    for (RectType const rt : {RectType::Horz, RectType::Vert}) {
        auto const avm_rt = static_cast<RECT_PART_TYPE>(rt);
        int const ext =
            partition_plane_context(xd, b.mi_row, b.mi_col, bsize, avm_rt, EXT_PART_CTX_MODE);
        int const four =
            partition_plane_context(xd, b.mi_row, b.mi_col, bsize, avm_rt, FOUR_WAY_CTX_MODE);
        int const ours_ext = nyav2::ext_partition_context(b.size, rt, n);
        if (ours_ext != ext) {
            mismatch("do_ext_partition context", ours_ext, ext, k);
        }
        if (ours_ext != four) {
            mismatch("do_uneven_4way_partition context", ours_ext, four, k);
        }
    }
}

bool same_cdfs(FrameContext const& ours, FRAME_CONTEXT const& theirs) {
    return std::memcmp(&ours, &theirs, sizeof(FrameContext)) == 0;
}

bool same_cdfs(FRAME_CONTEXT const& ours, FRAME_CONTEXT const& theirs) {
    return std::memcmp(&ours, &theirs, sizeof(FrameContext)) == 0;
}

bool same_partition_cdfs(FrameContext const& ours, FRAME_CONTEXT const& theirs) {
    return std::memcmp(&ours.do_split_cdf, &theirs.do_split_cdf, sizeof(ours.do_split_cdf)) == 0
           && std::memcmp(
                  &ours.do_square_split_cdf,
                  &theirs.do_square_split_cdf,
                  sizeof(ours.do_square_split_cdf)
              ) == 0
           && std::memcmp(&ours.rect_type_cdf, &theirs.rect_type_cdf, sizeof(ours.rect_type_cdf))
                  == 0
           && std::memcmp(
                  &ours.do_ext_partition_cdf,
                  &theirs.do_ext_partition_cdf,
                  sizeof(ours.do_ext_partition_cdf)
              ) == 0
           && std::memcmp(
                  &ours.do_uneven_4way_partition_cdf,
                  &theirs.do_uneven_4way_partition_cdf,
                  sizeof(ours.do_uneven_4way_partition_cdf)
              ) == 0;
}

void randomize_cdfs(std::span<nyav2::Cdf<2>> const cdfs, std::mt19937& rng) {
    for (nyav2::Cdf<2>& cdf : cdfs) {
        if (chance(rng, 0.5)) {
            std::vector<nyav2::CdfProb> const r = random_cdf(rng, 2);
            std::ranges::copy(r, cdf.begin());
        }
    }
}

// Default CDFs with about half of the partition CDFs replaced by random ones.
void init_frame_context(FrameContext& fc, std::mt19937& rng) {
    nyav2::init_default(fc, static_cast<int>(below(rng, 256)), false);
    for (size_t plane = 0; plane < 2; ++plane) {
        randomize_cdfs(fc.do_split_cdf[plane], rng);
        randomize_cdfs(fc.do_square_split_cdf[plane], rng);
        randomize_cdfs(fc.rect_type_cdf[plane], rng);
        randomize_cdfs(fc.do_ext_partition_cdf[plane][0], rng);
        randomize_cdfs(fc.do_uneven_4way_partition_cdf[plane][0], rng);
    }
}

struct Totals {
    size_t cases = 0;
    // Cases that code at least one symbol.
    size_t coded = 0;
    std::array<size_t, nyav2::partition_type_count> written{};
    // States the walks must reach.
    size_t crossing_edge = 0;
    size_t inherited_chroma_offset = 0;
    size_t middle_chroma = 0;
    size_t chroma_follows_luma = 0;
    size_t intra_region = 0;
    size_t inactive = 0;
    // PARTITION_NONE allowed by the syntax but not a legal choice.
    size_t none_not_codable = 0;
};

void tally(size_t& counter, bool const condition) {
    counter += condition ? 1U : 0U;
}

void count(Case const& k, Totals& totals) {
    PartitionPicture const& pic = k.ours.picture;
    PartitionBlock const& b = k.ours.block;
    bool const coded = nyav2::inferred_partition(pic, b) == PartitionType::Invalid;
    tally(totals.coded, coded);
    ++totals.written[nyav2::to_index(k.ours.partition)];
    tally(
        totals.crossing_edge,
        b.mi_row + nyav2::block_height_mi(b.size) > pic.mi_rows
            || b.mi_col + nyav2::block_width_mi(b.size) > pic.mi_cols
    );
    tally(totals.inherited_chroma_offset, b.chroma.chroma_offset && b.chroma.has_chroma);
    tally(
        totals.middle_chroma,
        b.chroma.has_chroma && b.tree_type == TreeType::Shared
            && ((b.size == BlockSize::Block8x32 && pic.ss_x != 0)
                || (b.size == BlockSize::Block32x8 && pic.ss_y != 0))
    );
    tally(totals.chroma_follows_luma, b.followed_luma_partition != PartitionType::Invalid);
    tally(totals.intra_region, b.tree_type == TreeType::Luma && !k.intra);
    tally(totals.inactive, !b.bru_active);
    PartitionSyntax none = k.ours;
    none.partition = PartitionType::None;
    tally(
        totals.none_not_codable,
        coded && nyav2::partition_allowed(pic, b).contains(PartitionType::None)
            && !nyav2::is_codable(none)
    );
}

// Writes the cases in order with ours and with AVM, compares the CDFs after each and the bytes
// at the end, then reads the bytes back with AVM.
void run_stream(std::vector<Case> const& cases, std::mt19937& rng, Totals& totals) {
    if (cases.empty()) {
        return;
    }
    FrameContext fc{};
    init_frame_context(fc, rng);
    auto const avm_fc = std::make_unique<FRAME_CONTEXT>();
    std::memcpy(avm_fc.get(), &fc, sizeof(FrameContext));
    auto const start = std::make_unique<FRAME_CONTEXT>(*avm_fc);

    nyav2::RangeEncoder encoder;
    avm_writer writer{};
    avm_od_ec_enc_init(&writer.ec, 1);
    writer.allow_update_cdf = 1;
    Avm avm;
    avm.xd()->tile_ctx = avm_fc.get();
    int cdf_mismatches = 0;
    for (Case const& k : cases) {
        avm.load(k);
        check_rules(avm, k);
        bool const codable = nyav2::is_codable(k.ours);
        CHECK(codable);
        if (!codable) {
            print_case(k);
            continue;
        }
        count(k, totals);
        nyav2::write_partition(encoder, fc, k.ours);
        avm_write_partition(avm, k, &writer);
        if (!same_partition_cdfs(fc, *avm_fc) && cdf_mismatches++ < 5) {
            std::println(stderr, "adapted CDFs differ after");
            print_case(k);
            CHECK(false);
        }
    }
    totals.cases += cases.size();
    CHECK(same_cdfs(fc, *avm_fc));

    std::vector<uint8_t> const bytes = encoder.finish();
    uint32_t nbytes = 0;
    unsigned char const* const avm_bytes = avm_od_ec_enc_done(&writer.ec, &nbytes);
    CHECK(avm_bytes != nullptr && bytes.size() == nbytes);
    CHECK(
        avm_bytes != nullptr
        && std::equal(bytes.begin(), bytes.end(), avm_bytes, avm_bytes + nbytes)
    );
    avm_od_ec_enc_clear(&writer.ec);

    auto const read_fc = std::make_unique<FRAME_CONTEXT>(*start);
    avm_reader reader{};
    CHECK(avm_reader_init(&reader, bytes.data(), bytes.size()) == 0);
    reader.allow_update_cdf = 1;
    avm.xd()->tile_ctx = read_fc.get();
    int read_mismatches = 0;
    for (Case const& k : cases) {
        avm.load(k);
        PARTITION_TYPE const got = avm_read_partition(avm, k, &reader);
        if (got != avm_partition(k.ours.partition) && read_mismatches++ < 5) {
            mismatch("read back", static_cast<int>(k.ours.partition), got, k);
        }
    }
    CHECK(same_cdfs(*read_fc, *avm_fc));
}

// Every context against partition_plane_context, for every size that codes a partition and
// every pair of neighbour sizes.
void check_contexts() {
    Avm avm;
    for (size_t s = 0; s < nyav2::block_size_count; ++s) {
        auto const size = static_cast<BlockSize>(s);
        if (!nyav2::is_partition_point(size)) {
            continue;
        }
        bool const one_wide = nyav2::block_width_mi(size) == 1;
        bool const one_high = nyav2::block_height_mi(size) == 1;
        for (size_t i = 0; i < nyav2::block_size_count; ++i) {
            for (size_t j = 0; j < nyav2::block_size_count; ++j) {
                auto const first = static_cast<BlockSize>(i);
                auto const second = static_cast<BlockSize>(j);
                for (TreeType const tree : {TreeType::Shared, TreeType::Chroma}) {
                    Case k;
                    k.ours.picture.mi_rows = 512;
                    k.ours.picture.mi_cols = 512;
                    k.ours.block.size = size;
                    k.ours.block.mi_row = 64;
                    k.ours.block.mi_col = 64;
                    k.ours.block.tree_type = tree;
                    k.ours.neighbours = {
                        .above = first,
                        .above_mid = one_wide ? first : second,
                        .left = second,
                        .left_mid = one_high ? second : first,
                    };
                    k.masks = masks_of(k.ours.neighbours);
                    avm.load(k);
                    MACROBLOCKD const* const xd = avm.xd();
                    BLOCK_SIZE const bsize = avm_size(size);
                    PartitionNeighbours const& n = k.ours.neighbours;
                    CHECK(
                        nyav2::do_split_context(size, n)
                        == partition_plane_context(xd, 64, 64, bsize, 0, SPLIT_CTX_MODE)
                    );
                    CHECK(
                        nyav2::rect_type_context(size, n)
                        == partition_plane_context(xd, 64, 64, bsize, 0, RECT_TYPE_CTX_MODE)
                    );
                    if (size == BlockSize::Block128x128 || size == BlockSize::Block256x256) {
                        CHECK(
                            nyav2::square_split_context(size, n)
                            == partition_plane_context(xd, 64, 64, bsize, 0, SQUARE_SPLIT_CTX_MODE)
                        );
                    }
                    for (RectType const rt : {RectType::Horz, RectType::Vert}) {
                        auto const avm_rt = static_cast<RECT_PART_TYPE>(rt);
                        CHECK(
                            nyav2::ext_partition_context(size, rt, n)
                            == partition_plane_context(xd, 64, 64, bsize, avm_rt, EXT_PART_CTX_MODE)
                        );
                    }
                }
            }
        }
    }
}

BlockSize random_size(std::mt19937& rng) {
    return static_cast<BlockSize>(below(rng, nyav2::block_size_count));
}

// A random codable partition: the inferred one, else NONE with probability `none_bias` (when
// it is codable), else any codable one.
PartitionType choose(PartitionSyntax const& s, std::mt19937& rng, double const none_bias) {
    PartitionType const inferred = nyav2::inferred_partition(s.picture, s.block);
    if (inferred != PartitionType::Invalid) {
        return inferred;
    }
    std::vector<PartitionType> options;
    for (size_t p = 0; p < nyav2::partition_type_count; ++p) {
        PartitionSyntax candidate = s;
        candidate.partition = static_cast<PartitionType>(p);
        if (nyav2::is_codable(candidate)) {
            options.push_back(candidate.partition);
        }
    }
    CHECK(!options.empty());
    if (options.front() == PartitionType::None && chance(rng, none_bias)) {
        return PartitionType::None;
    }
    return options[below(rng, static_cast<uint32_t>(options.size()))];
}

struct Sampling {
    int ss_x;
    int ss_y;
    bool monochrome;
};

constexpr std::array<Sampling, 4> samplings{{
    {.ss_x = 1, .ss_y = 1, .monochrome = false},
    {.ss_x = 1, .ss_y = 0, .monochrome = false},
    {.ss_x = 0, .ss_y = 0, .monochrome = false},
    {.ss_x = 1, .ss_y = 1, .monochrome = true},
}};

// Frame kind and tree of a single block: intra with SDP (shared above 64x64, luma and chroma
// trees up to 64x64), intra without SDP, inter (shared tree in the mixed region, and the luma
// tree of an intra region up to 64x64).
struct TreeConfig {
    bool intra;
    bool enable_sdp;
    TreeType tree;
    bool mixed;
};

constexpr std::array<TreeConfig, 6> tree_configs{{
    {.intra = true, .enable_sdp = true, .tree = TreeType::Shared, .mixed = false},
    {.intra = true, .enable_sdp = true, .tree = TreeType::Luma, .mixed = false},
    {.intra = true, .enable_sdp = true, .tree = TreeType::Chroma, .mixed = false},
    {.intra = true, .enable_sdp = false, .tree = TreeType::Shared, .mixed = false},
    {.intra = false, .enable_sdp = true, .tree = TreeType::Shared, .mixed = true},
    {.intra = false, .enable_sdp = true, .tree = TreeType::Luma, .mixed = false},
}};

bool reachable(TreeConfig const& t, Sampling const& s, BlockSize const size) {
    bool const above_64 = nyav2::block_width(size) > 64 || nyav2::block_height(size) > 64;
    if (t.tree == TreeType::Chroma) {
        // The chroma tree stops at 8x8 and splits 8xN and Nx8 blocks towards it, so it never
        // has a side of 4.
        return !s.monochrome && !above_64 && nyav2::block_width(size) >= 8
               && nyav2::block_height(size) >= 8;
    }
    if (t.tree == TreeType::Luma) {
        return !s.monochrome && !above_64;
    }
    if (t.intra && t.enable_sdp && !s.monochrome) {
        return above_64;
    }
    // A shared block with a side of 4 in a subsampled direction always inherits a chroma
    // offset from its parent; the tree walks cover it.
    return !(s.ss_x != 0 && nyav2::block_width(size) == 4)
           && !(s.ss_y != 0 && nyav2::block_height(size) == 4);
}

// One block at every distance to the right and bottom edges, with the chroma state of a tree
// root, for every tree, sampling and sequence flag combination where that state is reachable.
void sweep_single_blocks(std::mt19937& rng, Totals& totals) {
    constexpr int origin = 64;
    for (size_t s = 0; s < nyav2::block_size_count; ++s) {
        auto const size = static_cast<BlockSize>(s);
        int const wide = nyav2::block_width_mi(size);
        int const high = nyav2::block_height_mi(size);
        for (TreeConfig const& t : tree_configs) {
            for (Sampling const& sampling : samplings) {
                if (!reachable(t, sampling, size)) {
                    continue;
                }
                std::vector<Case> cases;
                for (int flags = 0; flags < 3; ++flags) {
                    for (int const ratio : {2, 4, 8}) {
                        for (int dr = 1; dr <= high + 1; ++dr) {
                            for (int dc = 1; dc <= wide + 1; ++dc) {
                                Case k;
                                PartitionPicture& pic = k.ours.picture;
                                pic.mi_rows = origin + dr;
                                pic.mi_cols = origin + dc;
                                pic.ss_x = sampling.ss_x;
                                pic.ss_y = sampling.ss_y;
                                pic.monochrome = sampling.monochrome;
                                pic.max_pb_aspect_ratio = ratio;
                                pic.enable_ext_partitions = flags < 2;
                                pic.enable_uneven_4way_partitions = flags == 0;
                                PartitionBlock& b = k.ours.block;
                                b.size = size;
                                b.mi_row = origin;
                                b.mi_col = origin;
                                b.tree_type = t.tree;
                                b.mixed_region = t.mixed;
                                b.bru_active = !chance(rng, 0.05);
                                k.intra = t.intra;
                                k.enable_sdp = t.enable_sdp && !sampling.monochrome;
                                k.parent_region = t.mixed ? MIXED_INTER_INTRA_REGION : INTRA_REGION;
                                set_chroma_ref_info(
                                    avm_tree(t.tree),
                                    origin,
                                    origin,
                                    0,
                                    avm_size(size),
                                    &k.chroma_ref,
                                    nullptr,
                                    BLOCK_INVALID,
                                    PARTITION_NONE,
                                    sampling.ss_x,
                                    sampling.ss_y
                                );
                                BlockSize const a = random_size(rng);
                                BlockSize const l = random_size(rng);
                                k.ours.neighbours = {
                                    .above = a,
                                    .above_mid = wide == 1 ? a : random_size(rng),
                                    .left = l,
                                    .left_mid = high == 1 ? l : random_size(rng),
                                };
                                k.masks = masks_of(k.ours.neighbours);
                                k.ours.partition = choose(k.ours, rng, 0.2);
                                cases.push_back(k);
                            }
                        }
                    }
                }
                run_stream(cases, rng, totals);
            }
        }
    }
}

// A picture coded as a sequence of superblock tree walks.
struct WalkConfig {
    PartitionPicture picture;
    bool intra = true;
    bool enable_sdp = false;
    bool extended_sdp = false;
    BlockSize sb_size = BlockSize::Block128x128;
    double inactive_rate = 0.0;
    double none_bias = 0.3;
};

// Walks the partition trees of a picture the way decode_partition does, choosing random
// partitions, and records one case per block. It keeps both context representations: our
// AboveMiSizes / LeftMiSizes arrays and AVM's masks, updated by AVM's update_partition_context.
class Walker {
  public:
    Walker(WalkConfig const& config, std::mt19937& rng, std::vector<Case>& cases)
        : config_(config)
        , rng_(rng)
        , cases_(cases)
        , xd_(std::make_unique<MACROBLOCKD>()) {
        int const sb_mi = nyav2::block_width_mi(config.sb_size);
        auto const cols =
            static_cast<size_t>(((config.picture.mi_cols + sb_mi - 1) / sb_mi) * sb_mi);
        auto const rows =
            static_cast<size_t>(((config.picture.mi_rows + sb_mi - 1) / sb_mi) * sb_mi);
        for (size_t plane = 0; plane < 2; ++plane) {
            above_[plane].assign(cols, nyav2::cleared_partition_context);
            left_[plane].assign(rows, nyav2::cleared_partition_context);
            avm_above_[plane].assign(cols, 0);
            xd_->above_partition_context[plane] = avm_above_[plane].data();
        }
    }

    void walk_picture() {
        int const sb_mi = nyav2::block_width_mi(config_.sb_size);
        for (int r = 0; r < config_.picture.mi_rows; r += sb_mi) {
            // clear_left_context; AVM av2_zero_left_context.
            for (size_t plane = 0; plane < 2; ++plane) {
                std::ranges::fill(left_[plane], nyav2::cleared_partition_context);
                std::span<PARTITION_CONTEXT> const left(xd_->left_partition_context[plane]);
                std::ranges::fill(left, PARTITION_CONTEXT{0});
            }
            for (int c = 0; c < config_.picture.mi_cols; c += sb_mi) {
                Node root;
                root.mi_row = r;
                root.mi_col = c;
                root.size = config_.sb_size;
                root.tree = TreeType::Shared;
                root.mixed = !config_.intra;
                root.bru_active = !chance(rng_, config_.inactive_rate);
                root.extended_sdp_allowed = config_.extended_sdp;
                walk(root);
            }
        }
    }

  private:
    struct Node {
        int mi_row = 0;
        int mi_col = 0;
        BlockSize size = BlockSize::Invalid;
        TreeType tree = TreeType::Shared;
        ChromaState chroma;
        bool mixed = false;
        bool bru_active = true;
        bool extended_sdp_allowed = false;
        PARTITION_TREE* parent = nullptr;
        int index = 0;
        PARTITION_TREE const* luma_tree = nullptr;
        PartitionType followed = PartitionType::Invalid;
    };

    PARTITION_TREE* alloc(PARTITION_TREE* const parent, int const index) {
        nodes_.push_back(std::make_unique<PARTITION_TREE>());
        PARTITION_TREE* const node = nodes_.back().get();
        node->parent = parent;
        node->index = index;
        node->partition = PARTITION_INVALID;
        if (parent != nullptr) {
            std::span<PARTITION_TREE*> const children(parent->sub_tree);
            children[static_cast<size_t>(index)] = node;
        }
        return node;
    }

    void walk(Node const& n) {
        PARTITION_TREE* const node = alloc(n.parent, n.index);
        if (n.mi_row >= config_.picture.mi_rows || n.mi_col >= config_.picture.mi_cols) {
            return;
        }
        if (config_.enable_sdp && n.tree == TreeType::Shared && n.size == BlockSize::Block64x64) {
            Node luma = n;
            luma.tree = TreeType::Luma;
            luma.chroma = {};
            PartitionType const luma_partition = code(node, luma);
            std::vector<PartitionType> children;
            for (PARTITION_TREE const* const child :
                 std::span<PARTITION_TREE* const>(node->sub_tree)) {
                if (child != nullptr && child->partition != PARTITION_INVALID) {
                    children.push_back(ours_partition(child->partition));
                }
            }
            bool const follows = nyav2::chroma_follows_luma(luma_partition, children);
            Node chroma = n;
            chroma.tree = TreeType::Chroma;
            chroma.chroma = {};
            chroma.luma_tree = node;
            chroma.followed = follows ? luma_partition : PartitionType::Invalid;
            code(alloc(n.parent, n.index), chroma);
            return;
        }
        code(node, n);
    }

    void update_contexts(size_t const plane, int const r, int const c, BlockSize const size) {
        nyav2::update_partition_context(
            std::span(above_[plane]).subspan(static_cast<size_t>(c)),
            std::span(left_[plane]).subspan(static_cast<size_t>(r)),
            size
        );
        xd_->tree_type = plane == 1 ? CHROMA_PART : SHARED_PART;
        update_partition_context(xd_.get(), r, c, avm_size(size), avm_size(size));
    }

    PartitionType code(PARTITION_TREE* const node, Node const& n) {
        PartitionPicture const& pic = config_.picture;
        PARTITION_TREE const* const parent = n.parent;
        node->bsize = avm_size(n.size);
        node->mi_row = n.mi_row;
        node->mi_col = n.mi_col;
        set_chroma_ref_info(
            avm_tree(n.tree),
            n.mi_row,
            n.mi_col,
            n.index,
            avm_size(n.size),
            &node->chroma_ref_info,
            parent != nullptr ? &parent->chroma_ref_info : nullptr,
            parent != nullptr ? parent->bsize : BLOCK_INVALID,
            parent != nullptr ? parent->partition : PARTITION_TYPE{PARTITION_NONE},
            pic.ss_x,
            pic.ss_y
        );

        Case k;
        k.ours.picture = pic;
        k.ours.block = {
            .size = n.size,
            .mi_row = n.mi_row,
            .mi_col = n.mi_col,
            .tree_type = n.tree,
            .chroma = n.chroma,
            .mixed_region = n.mixed,
            .followed_luma_partition = n.followed,
            .bru_active = n.bru_active,
        };
        size_t const plane = n.tree == TreeType::Chroma ? 1 : 0;
        auto const r = static_cast<size_t>(n.mi_row);
        auto const c = static_cast<size_t>(n.mi_col);
        k.ours.neighbours = nyav2::partition_neighbours(
            std::span<BlockSize const>(above_[plane]).subspan(c),
            std::span<BlockSize const>(left_[plane]).subspan(r),
            n.size
        );
        auto const half_wide = static_cast<size_t>(nyav2::block_width_mi(n.size) / 2);
        auto const half_high = static_cast<size_t>(nyav2::block_height_mi(n.size) / 2);
        std::span<PARTITION_CONTEXT const> const avm_left(xd_->left_partition_context[plane]);
        size_t const left_row = r & MAX_MIB_MASK;
        k.masks = {
            avm_above_[plane][c],
            avm_above_[plane][c + half_wide],
            avm_left[left_row],
            avm_left[left_row + half_high],
        };
        if (k.masks != masks_of(k.ours.neighbours)) {
            mismatch("context masks", 0, 1, k);
        }
        k.intra = config_.intra;
        k.enable_sdp = config_.enable_sdp;
        k.chroma_ref = node->chroma_ref_info;
        k.parent_region = parent != nullptr ? parent->region_type : REGION_TYPE{INTRA_REGION};
        k.luma_tree = n.luma_tree;
        PartitionType const p = choose(k.ours, rng_, config_.none_bias);
        k.ours.partition = p;
        cases_.push_back(k);

        node->partition = avm_partition(p);
        if (parent != nullptr) {
            node->region_type = parent->region_type;
        } else {
            node->region_type = config_.intra ? INTRA_REGION : MIXED_INTER_INTRA_REGION;
        }
        if (p == PartitionType::None) {
            update_contexts(plane, n.mi_row, n.mi_col, n.size);
            if (config_.enable_sdp && n.tree == TreeType::Shared) {
                update_contexts(1, n.mi_row, n.mi_col, n.size);
            }
            return p;
        }

        // Extended SDP (spec decode_partition, region_type): the parts of an intra region form
        // a luma tree.
        TreeType child_tree = n.tree;
        bool child_mixed = n.mixed;
        if (!config_.intra && n.size != config_.sb_size && n.extended_sdp_allowed
            && n.tree == TreeType::Shared && n.bru_active
            && is_bsize_allowed_for_extended_sdp(avm_size(n.size), avm_partition(p)) != 0
            && chance(rng_, 0.4)) {
            node->region_type = INTRA_REGION;
            child_tree = TreeType::Luma;
            child_mixed = false;
        }
        nyav2::PartitionChildren const children = nyav2::partition_children(p, n.size);
        BlockSize const first = children.front().size;
        bool extended_sdp_allowed = n.extended_sdp_allowed && nyav2::block_width(first) > 4
                                    && nyav2::block_height(first) > 4;
        if (p == PartitionType::Horz3 || p == PartitionType::Vert3) {
            BlockSize const middle = children[1].size;
            extended_sdp_allowed = extended_sdp_allowed && nyav2::block_width(middle) > 4
                                   && nyav2::block_height(middle) > 4;
        }
        for (size_t i = 0; i < children.size(); ++i) {
            Node child;
            child.mi_row = n.mi_row + children[i].row_offset_mi;
            child.mi_col = n.mi_col + children[i].col_offset_mi;
            child.size = children[i].size;
            child.tree = child_tree;
            child.chroma = nyav2::child_chroma_state(
                n.chroma,
                p,
                n.size,
                static_cast<int>(i),
                pic.ss_x,
                pic.ss_y
            );
            child.mixed = child_mixed;
            child.bru_active = n.bru_active;
            child.extended_sdp_allowed = extended_sdp_allowed;
            child.parent = node;
            child.index = static_cast<int>(i);
            walk(child);
        }
        return p;
    }

    WalkConfig config_;
    std::mt19937& rng_;
    std::vector<Case>& cases_;
    std::unique_ptr<MACROBLOCKD> xd_;
    std::array<std::vector<BlockSize>, 2> above_;
    std::array<std::vector<BlockSize>, 2> left_;
    std::array<std::vector<PARTITION_CONTEXT>, 2> avm_above_;
    std::vector<std::unique_ptr<PARTITION_TREE>> nodes_;
};

void walk_pictures(std::mt19937& rng, Totals& totals, int const pictures) {
    constexpr std::array<BlockSize, 3> sb_sizes{
        BlockSize::Block64x64,
        BlockSize::Block128x128,
        BlockSize::Block256x256,
    };
    for (int i = 0; i < pictures; ++i) {
        WalkConfig config;
        config.sb_size = sb_sizes[static_cast<size_t>(i) % sb_sizes.size()];
        int const sb_mi = nyav2::block_width_mi(config.sb_size);
        Sampling const& sampling = samplings[below(rng, samplings.size())];
        PartitionPicture& pic = config.picture;
        pic.mi_rows = 1 + static_cast<int>(below(rng, static_cast<uint32_t>(2 * sb_mi)));
        pic.mi_cols = 1 + static_cast<int>(below(rng, static_cast<uint32_t>(2 * sb_mi)));
        pic.ss_x = sampling.ss_x;
        pic.ss_y = sampling.ss_y;
        pic.monochrome = sampling.monochrome;
        pic.max_pb_aspect_ratio = 2 << below(rng, 3);
        pic.enable_ext_partitions = below(rng, 4) != 0;
        pic.enable_uneven_4way_partitions = pic.enable_ext_partitions && below(rng, 4) != 0;
        config.intra = chance(rng, 0.5);
        config.enable_sdp = config.intra && !sampling.monochrome && chance(rng, 0.7);
        config.extended_sdp = !config.intra && !sampling.monochrome && chance(rng, 0.7);
        config.inactive_rate = chance(rng, 0.2) ? 0.3 : 0.0;
        config.none_bias = std::uniform_real_distribution<double>(0.05, 0.5)(rng);
        std::vector<Case> cases;
        Walker walker(config, rng, cases);
        walker.walk_picture();
        run_stream(cases, rng, totals);
    }
}

// The inferred partition of a block in an inactive BRU superblock is PARTITION_NONE (spec
// read_partition), and nothing is written for it.
void check_inactive_superblock() {
    PartitionSyntax s;
    s.picture.mi_rows = 64;
    s.picture.mi_cols = 64;
    s.block.size = BlockSize::Block32x32;
    s.block.bru_active = false;
    s.partition = PartitionType::None;
    CHECK(nyav2::inferred_partition(s.picture, s.block) == PartitionType::None);
    CHECK(nyav2::is_codable(s));
    s.partition = PartitionType::Horz;
    CHECK(!nyav2::is_codable(s));
    s.partition = PartitionType::None;
    FrameContext fc{};
    nyav2::init_default(fc, 0, false);
    FrameContext const before = fc;
    nyav2::RangeEncoder encoder;
    nyav2::write_partition(encoder, fc, s);
    CHECK(encoder.tell() == nyav2::RangeEncoder{}.tell());
    CHECK(std::memcmp(&fc, &before, sizeof(FrameContext)) == 0);
}

} // namespace

int main() {
    // The reader decodes through AVM's rtcd (od_ec_decode_cdf_q15); pin it to C.
    setenv("AVM_SIMD_CAPS", "0", 1);
    avm_dsp_rtcd();
    std::mt19937 rng{20260528};
    check_contexts();
    check_inactive_superblock();
    Totals sweep;
    sweep_single_blocks(rng, sweep);
    Totals walks;
    walk_pictures(rng, walks, 4000);
    std::println(
        "single blocks: {} cases, {} with symbols; walks: {} blocks, {} with symbols",
        sweep.cases,
        sweep.coded,
        walks.cases,
        walks.coded
    );
    for (size_t p = 0; p < nyav2::partition_type_count; ++p) {
        std::println(
            "partition {}: {} in single blocks, {} in walks",
            p,
            sweep.written[p],
            walks.written[p]
        );
        CHECK(sweep.written[p] > 0);
        CHECK(walks.written[p] > 0);
    }
    std::println(
        "walks: {} crossing an edge, {} with an inherited chroma offset, {} 8x32/32x8 with "
        "chroma, {} following luma, {} in an intra region, {} inactive",
        walks.crossing_edge,
        walks.inherited_chroma_offset,
        walks.middle_chroma,
        walks.chroma_follows_luma,
        walks.intra_region,
        walks.inactive
    );
    std::println("NONE allowed but not codable: {} single blocks", sweep.none_not_codable);
    CHECK(walks.crossing_edge > 0);
    CHECK(walks.inherited_chroma_offset > 0);
    CHECK(walks.middle_chroma > 0);
    CHECK(walks.chroma_follows_luma > 0);
    CHECK(walks.intra_region > 0);
    CHECK(walks.inactive > 0);
    CHECK(sweep.none_not_codable > 0);
    return check_result();
}
