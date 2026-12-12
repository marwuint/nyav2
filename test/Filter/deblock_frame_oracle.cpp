// Compares the deblocking filter over a picture (Filter/deblock_frame) with AVM's
// av2_loop_filter_frame, sample for sample, on random pictures:
// - every superblock size, picture sizes that are not multiples of 8, 4:2:0, 4:2:2, 4:4:4 and
//   monochrome, 8, 10 and 12 bits, each apply_deblocking_filter flag on and off;
// - random legal partition trees (the shared tree, the luma and chroma trees of intra frames
//   with SDP, intra regions of inter frames), so every block size is reached, with chroma
//   blocks that cover several luma blocks;
// - every transform partition and size, lossless blocks with 4x4 and larger transforms,
//   skipped inter blocks;
// - prediction subblocks of TIP and refined MV blocks with allow_df_sub_pu (optical flow is off:
//   AVM decides it from the reference frames, which this test does not build);
// - segments with their own quantizer, delta quantizer per superblock, filter level deltas;
// - tiles with and without disable_loopfilters_across_tiles, inactive BRU superblocks.
// The layout is generated on AVM's side (mode info per 4x4 unit) and translated into the arrays
// the spec's decoding process stores, which is what our filter reads. Coverage counters fail the
// test when a decision of spec 7.17.2 is never reached.

#include "Codec/block_geometry.hpp"
#include "Common/block_size.hpp"
#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/partition_writer.hpp"
#include "Entropy/tx_writer.hpp"
#include "Filter/deblock_frame.hpp"
#include "Filter/deblock_kernels.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <print>
#include <random>
#include <set>
#include <span>
#include <tuple>
#include <vector>

extern "C" {
#include "av2/common/av2_common_int.h"
#include "av2/common/av2_loopfilter.h"
#include "av2/common/blockd.h"
#include "av2/common/common_data.h"
#include "av2/common/quant_common.h"
#include "avm_scale/yv12config.h"
#include "config/avm_dsp_rtcd.h"
}

namespace {

using nyav2::BitDepth;
using nyav2::BlockSize;
using nyav2::ChromaState;
using nyav2::DeblockBlock;
using nyav2::DeblockEdgeDecision;
using nyav2::DeblockFrameParams;
using nyav2::DeblockLayout;
using nyav2::DeblockOutcome;
using nyav2::DeblockTx;
using nyav2::DeblockUnit;
using nyav2::EdgeDirection;
using nyav2::PartitionBlock;
using nyav2::PartitionPicture;
using nyav2::PartitionSyntax;
using nyav2::PartitionType;
using nyav2::PlaneView;
using nyav2::Sample;
using nyav2::TreeType;
using nyav2::TxPartition;
using nyav2::TxSize;

uint32_t below(std::mt19937& rng, uint32_t const bound) {
    return static_cast<uint32_t>(rng() % bound);
}

int between(std::mt19937& rng, int const lo, int const hi) {
    return lo + static_cast<int>(below(rng, static_cast<uint32_t>(hi - lo + 1)));
}

bool chance(std::mt19937& rng, double const p) {
    return std::uniform_real_distribution<double>(0.0, 1.0)(rng) < p;
}

BLOCK_SIZE avm_size(BlockSize const size) {
    return static_cast<BLOCK_SIZE>(nyav2::to_index(size));
}

TX_SIZE avm_tx(TxSize const size) {
    return static_cast<TX_SIZE>(nyav2::to_index(size));
}

TxSize ours_tx(TX_SIZE const size) {
    return static_cast<TxSize>(size);
}

PARTITION_TYPE avm_partition(PartitionType const p) {
    return static_cast<PARTITION_TYPE>(nyav2::to_index(p));
}

TREE_TYPE avm_tree(TreeType const t) {
    return static_cast<TREE_TYPE>(t);
}

int max_q(BitDepth const depth) {
    return 255 + (24 * (nyav2::bit_count(depth) - 8));
}

// The transform of `w` x `h` samples (find_tx_size).
TxSize tx_of(int const w, int const h) {
    for (size_t i = 0; i < nyav2::tx_size_count; ++i) {
        auto const t = static_cast<TxSize>(i);
        if (nyav2::tx_width(t) == w && nyav2::tx_height(t) == h) {
            return t;
        }
    }
    CHECK(false);
    return TxSize::Tx4x4;
}

void check_thresholds() {
    constexpr std::array<BitDepth, 3> depths{BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};
    for (BitDepth const depth : depths) {
        int const bd = nyav2::bit_count(depth);
        for (int lvl = -300; lvl <= 700; ++lvl) {
            nyav2::DeblockThresholds const t = nyav2::deblock_thresholds(lvl, depth);
            CHECK(t.q == df_quant_from_qindex(lvl, bd));
            CHECK(t.side == df_side_from_qindex(lvl, bd));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Partition trees.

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

// A block of the decoding order.
struct Coded {
    TreeType tree = TreeType::Shared;
    int mi_row = 0;
    int mi_col = 0;
    BlockSize size = BlockSize::Invalid;
    CHROMA_REF_INFO chroma_ref{};
    REGION_TYPE region = INTRA_REGION;
    bool active = true;
};

struct WalkConfig {
    PartitionPicture picture;
    bool intra = true;
    bool enable_sdp = false;
    bool extended_sdp = false;
    BlockSize sb_size = BlockSize::Block128x128;
    std::vector<bool> active; // per superblock
    double none_bias = 0.3;
};

// Walks the partition trees of a picture the way decode_partition does (after the partition
// oracle's walker), choosing random legal partitions, and lists the coded blocks in decoding
// order.
class Walker {
  public:
    Walker(WalkConfig const& config, std::mt19937& rng)
        : config_(config)
        , rng_(rng) {}

    std::vector<Coded> walk_picture() {
        int const sb_mi = nyav2::block_width_mi(config_.sb_size);
        int const sb_cols = (config_.picture.mi_cols + sb_mi - 1) / sb_mi;
        for (int r = 0; r < config_.picture.mi_rows; r += sb_mi) {
            for (int c = 0; c < config_.picture.mi_cols; c += sb_mi) {
                Node root;
                root.mi_row = r;
                root.mi_col = c;
                root.size = config_.sb_size;
                root.tree = TreeType::Shared;
                root.mixed = !config_.intra;
                root.bru_active =
                    config_.active[static_cast<size_t>(((r / sb_mi) * sb_cols) + (c / sb_mi))];
                root.extended_sdp_allowed = config_.extended_sdp;
                walk(root);
            }
        }
        return std::move(blocks_);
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
                    children.push_back(static_cast<PartitionType>(child->partition));
                }
            }
            bool const follows = nyav2::chroma_follows_luma(luma_partition, children);
            Node chroma = n;
            chroma.tree = TreeType::Chroma;
            chroma.chroma = {};
            chroma.followed = follows ? luma_partition : PartitionType::Invalid;
            code(alloc(n.parent, n.index), chroma);
            return;
        }
        code(node, n);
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
        PartitionSyntax s;
        s.picture = pic;
        s.block = {
            .size = n.size,
            .mi_row = n.mi_row,
            .mi_col = n.mi_col,
            .tree_type = n.tree,
            .chroma = n.chroma,
            .mixed_region = n.mixed,
            .followed_luma_partition = n.followed,
            .bru_active = n.bru_active,
        };
        PartitionType const p = choose(s, rng_, config_.none_bias);
        node->partition = avm_partition(p);
        if (parent != nullptr) {
            node->region_type = parent->region_type;
        } else {
            node->region_type = config_.intra ? INTRA_REGION : MIXED_INTER_INTRA_REGION;
        }
        if (p == PartitionType::None) {
            blocks_.push_back({
                .tree = n.tree,
                .mi_row = n.mi_row,
                .mi_col = n.mi_col,
                .size = n.size,
                .chroma_ref = node->chroma_ref_info,
                .region = parent != nullptr ? parent->region_type : node->region_type,
                .active = n.bru_active,
            });
            return p;
        }

        // Extended SDP: the parts of an intra region form a luma tree, followed by one chroma
        // block of the region.
        TreeType child_tree = n.tree;
        bool child_mixed = n.mixed;
        bool intra_region = false;
        if (!config_.intra && n.size != config_.sb_size && n.extended_sdp_allowed
            && n.tree == TreeType::Shared && n.bru_active
            && is_bsize_allowed_for_extended_sdp(avm_size(n.size), avm_partition(p)) != 0
            && nyav2::is_valid(nyav2::subsampled_size(n.size, pic.ss_x, pic.ss_y))
            && chance(rng_, 0.4)) {
            node->region_type = INTRA_REGION;
            child_tree = TreeType::Luma;
            child_mixed = false;
            intra_region = true;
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
        if (intra_region) {
            CHROMA_REF_INFO info{};
            info.is_chroma_ref = 1;
            info.mi_row_chroma_base = n.mi_row;
            info.mi_col_chroma_base = n.mi_col;
            info.bsize = avm_size(n.size);
            info.bsize_base = avm_size(n.size);
            blocks_.push_back({
                .tree = TreeType::Chroma,
                .mi_row = n.mi_row,
                .mi_col = n.mi_col,
                .size = n.size,
                .chroma_ref = info,
                .region = INTRA_REGION,
                .active = n.bru_active,
            });
        }
        return p;
    }

    WalkConfig const& config_;
    std::mt19937& rng_;
    std::vector<std::unique_ptr<PARTITION_TREE>> nodes_;
    std::vector<Coded> blocks_;
};

// ---------------------------------------------------------------------------------------------
// One picture, on both sides.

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

struct Coverage {
    std::map<std::tuple<int, int>, size_t> outcomes; // (plane > 0, outcome)
    std::set<std::tuple<int, int, int>> widths; // (plane > 0, neg, pos) of filtered edges
    std::set<size_t> luma_block_sizes;
    std::set<size_t> chroma_block_sizes;
    std::set<size_t> luma_tx_sizes;
    std::set<size_t> chroma_tx_sizes;
    std::array<size_t, 4> filt_max_size_branches{};
    size_t sub_pu_only = 0; // filtered at a subblock edge inside a transform (threshold shift)
    size_t sub_pu_block_edge = 0; // subblock bases differ at a block edge that is filtered
    std::array<size_t, 2> clipped{};
    size_t one_side_lossless = 0;
    std::array<size_t, 2> intrabc_skip{}; // skipped IntraBC blocks, without and with SDP
    size_t tip_blocks = 0;
    size_t refinemv_blocks = 0;
    size_t odd_sizes = 0;
    std::array<size_t, 3> depths{};
    std::array<size_t, 4> samplings{};
    std::array<size_t, 3> sb_sizes{};
    std::array<size_t, 4> planes_off{}; // pictures with apply[i] == 0
    std::array<size_t, 4> planes_on{};
    size_t pictures = 0;
    size_t changed_samples = 0;
    size_t listed_edges = 0; // segments filtered from an edge list
};

struct Picture {
    DeblockFrameParams params;
    std::vector<uint16_t> tile_cols;
    std::vector<uint16_t> tile_rows;
    std::vector<bool> active_vec;
    std::unique_ptr<bool[]> active; // span<bool const> needs contiguous bools
    std::vector<DeblockUnit> units;
    std::array<std::vector<DeblockTx>, 3> tx;
    // AVM
    std::vector<MB_MODE_INFO> mi;
    std::vector<MB_MODE_INFO*> grid;
};

int pass_dim(TxSize const size, int const pass) {
    return pass == 0 ? nyav2::tx_width(size) : nyav2::tx_height(size);
}

class Case {
  public:
    Case(std::mt19937& rng, Coverage& cov)
        : rng_(rng)
        , cov_(cov)
        , cm_(std::make_unique<AV2_COMMON>())
        , xd_(std::make_unique<MACROBLOCKD>())
        , error_(std::make_unique<avm_internal_error_info>()) {}

    void run() {
        configure();
        layout();
        content();
        compare();
    }

  private:
    // Frame-level choices.
    void configure() {
        constexpr std::array<BlockSize, 3> sb_sizes{
            BlockSize::Block64x64,
            BlockSize::Block128x128,
            BlockSize::Block256x256,
        };
        constexpr std::array<BitDepth, 3> depths{BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};
        size_t const sb_index = below(rng_, 3);
        sb_size_ = sb_sizes[sb_index];
        size_t const depth_index = chance(rng_, 0.1) ? 2 : below(rng_, 2);
        depth_ = depths[depth_index];
        size_t const sampling_index = below(rng_, 4);
        sampling_ = samplings[sampling_index];
        int const sb_px = nyav2::block_width(sb_size_);
        width_ = between(rng_, 1, (sb_px * 2) + 40);
        height_ = between(rng_, 1, (sb_px * 2) + 40);
        if (sb_px == 256 && chance(rng_, 0.7)) {
            width_ = between(rng_, 1, 300);
            height_ = between(rng_, 1, 300);
        }
        mi_cols_ = 2 * ((width_ + 7) >> 3);
        mi_rows_ = 2 * ((height_ + 7) >> 3);
        plane_count_ = sampling_.monochrome ? 1 : 3;
        intra_ = chance(rng_, 0.4);
        enable_sdp_ = !sampling_.monochrome && chance(rng_, 0.6);
        extended_sdp_ = !intra_ && enable_sdp_ && chance(rng_, 0.7);
        sub_pu_ = chance(rng_, 0.7);
        enable_tip_refinemv_ = chance(rng_, 0.3);

        cov_.depths[depth_index] += 1;
        cov_.samplings[sampling_index] += 1;
        cov_.sb_sizes[sb_index] += 1;
        if (width_ % 8 != 0 || height_ % 8 != 0) {
            cov_.odd_sizes += 1;
        }

        DeblockFrameParams& f = pic_.params;
        f.mi_rows = mi_rows_;
        f.mi_cols = mi_cols_;
        f.sb_size = sb_size_;
        f.depth = depth_;
        f.plane_count = plane_count_;
        f.ss_x = sampling_.ss_x;
        f.ss_y = sampling_.ss_y;
        f.apply[0] = chance(rng_, 0.85);
        f.apply[1] = chance(rng_, 0.85);
        bool const luma = f.apply[0] || f.apply[1];
        f.apply[2] = !sampling_.monochrome && luma && chance(rng_, 0.8);
        f.apply[3] = !sampling_.monochrome && luma && chance(rng_, 0.8);
        for (size_t i = 0; i < 4; ++i) {
            (f.apply[i] ? cov_.planes_on : cov_.planes_off)[i] += 1;
            f.delta_q[i] = chance(rng_, 0.5) ? 0 : between(rng_, -4, 3);
            if (chance(rng_, 0.05)) {
                f.delta_q[i] = between(rng_, -30, 30);
            }
            if (!f.apply[i]) {
                f.delta_q[i] = 0;
            }
        }
        f.sub_pu_edges = sub_pu_;
        f.intra_sdp = intra_ && enable_sdp_;
        f.tiles_independent = chance(rng_, 0.4);

        // Segments: some have their own quantizer, some are lossless.
        segmentation_ = chance(rng_, 0.6);
        int const segments = segmentation_ ? between(rng_, 1, 8) : 1;
        segment_count_ = segments;
        bool const any_lossless = segmentation_ && chance(rng_, 0.4);
        for (int s = 0; s < 8; ++s) {
            auto const i = static_cast<size_t>(s);
            alt_q_[i] = segmentation_ && chance(rng_, 0.6) ? between(rng_, -80, 80) : 0;
            alt_q_on_[i] = alt_q_[i] != 0;
            lossless_[i] = any_lossless && s < segments && chance(rng_, 0.4);
            if (lossless_[i]) {
                alt_q_[i] = -1000;
                alt_q_on_[i] = true;
            }
        }
        bool const has_lossless = std::ranges::any_of(lossless_, [](bool b) {
            return b;
        });
        int const ac_hi = has_lossless ? 0 : 20;
        base_uv_ac_ = chance(rng_, 0.5) ? 0 : between(rng_, -12, ac_hi / 2);
        u_ac_ = chance(rng_, 0.5) ? 0 : between(rng_, -20, ac_hi / 2);
        v_ac_ = chance(rng_, 0.5) ? 0 : between(rng_, -20, ac_hi / 2);
        if (has_lossless) {
            base_uv_ac_ = std::min(base_uv_ac_, 0);
            u_ac_ = std::min(u_ac_, 0);
            v_ac_ = std::min(v_ac_, 0);
        }
        f.chroma_ac_delta = {u_ac_ + base_uv_ac_, v_ac_ + base_uv_ac_};

        // Tiles at superblock boundaries.
        int const sb_mi = nyav2::block_width_mi(sb_size_);
        sb_cols_ = (mi_cols_ + sb_mi - 1) / sb_mi;
        sb_rows_ = (mi_rows_ + sb_mi - 1) / sb_mi;
        pic_.tile_cols = {0};
        pic_.tile_rows = {0};
        for (int s = 1; s < sb_cols_; ++s) {
            if (chance(rng_, 0.4)) {
                pic_.tile_cols.push_back(static_cast<uint16_t>(s * sb_mi));
            }
        }
        for (int s = 1; s < sb_rows_; ++s) {
            if (chance(rng_, 0.4)) {
                pic_.tile_rows.push_back(static_cast<uint16_t>(s * sb_mi));
            }
        }
        f.tile_col_starts = pic_.tile_cols;
        f.tile_row_starts = pic_.tile_rows;

        // BRU: some superblocks inactive (inter frames only).
        bru_ = !intra_ && chance(rng_, 0.15);
        auto const sb_count = static_cast<size_t>(sb_cols_ * sb_rows_);
        pic_.active_vec.assign(sb_count, true);
        pic_.active = std::make_unique<bool[]>(sb_count);
        for (size_t i = 0; i < sb_count; ++i) {
            pic_.active_vec[i] = !bru_ || !chance(rng_, 0.35);
            pic_.active[i] = pic_.active_vec[i];
        }
        f.active_superblocks =
            bru_ ? std::span<bool const>(pic_.active.get(), sb_count) : std::span<bool const>{};

        // Delta quantizer per superblock.
        bool const delta_q = chance(rng_, 0.5);
        int const base_q = chance(rng_, 0.1) ? 0 : between(rng_, 0, max_q(depth_));
        sb_q_.assign(sb_count, base_q);
        if (delta_q) {
            for (int& q : sb_q_) {
                q = std::clamp(base_q + between(rng_, -60, 60), 1, max_q(depth_));
            }
        }
    }

    [[nodiscard]] int seg_qindex(int const segment, int const current) const {
        auto const s = static_cast<size_t>(segment);
        if (alt_q_on_[s]) {
            return std::clamp(current + alt_q_[s], 0, max_q(depth_));
        }
        return current;
    }

    [[nodiscard]] size_t unit_index(int const r, int const c) const {
        return static_cast<size_t>((r * mi_cols_) + c);
    }

    [[nodiscard]] int sb_index(int const r, int const c) const {
        int const sb_mi = nyav2::block_width_mi(sb_size_);
        return ((r / sb_mi) * sb_cols_) + (c / sb_mi);
    }

    // Fills the per-plane transform grid with the transform `size` at luma 4x4 unit
    // (row, col), for the plane units the picture holds.
    void store_tx(int const plane, int const row, int const col, TxSize const size) {
        int const sub_x = plane == 0 ? 0 : sampling_.ss_x;
        int const sub_y = plane == 0 ? 0 : sampling_.ss_y;
        int const rows = mi_rows_ >> sub_y;
        int const cols = mi_cols_ >> sub_x;
        auto& grid = pic_.tx[static_cast<size_t>(plane)];
        for (int i = 0; i < nyav2::tx_height_unit(size); ++i) {
            for (int j = 0; j < nyav2::tx_width_unit(size); ++j) {
                int const r = (row >> sub_y) + i;
                int const c = (col >> sub_x) + j;
                if (r < rows && c < cols) {
                    grid[static_cast<size_t>((r * cols) + c)] = {
                        .size = size,
                        .mi_row = static_cast<uint16_t>(row),
                        .mi_col = static_cast<uint16_t>(col),
                    };
                }
            }
        }
        (plane == 0 ? cov_.luma_tx_sizes : cov_.chroma_tx_sizes).insert(nyav2::to_index(size));
    }

    // Transforms `size` tiled over a plane block at luma unit (row, col), `w` x `h` samples of
    // the plane.
    void tile_tx(
        int const plane,
        int const row,
        int const col,
        int const w,
        int const h,
        TxSize const size
    ) {
        int const sub_x = plane == 0 ? 0 : sampling_.ss_x;
        int const sub_y = plane == 0 ? 0 : sampling_.ss_y;
        int const x0 = (col * 4) >> sub_x;
        int const y0 = (row * 4) >> sub_y;
        for (int y = 0; y < h; y += nyav2::tx_height(size)) {
            for (int x = 0; x < w; x += nyav2::tx_width(size)) {
                store_tx(plane, ((y0 + y) << sub_y) >> 2, ((x0 + x) << sub_x) >> 2, size);
            }
        }
    }

    // Sets the sub-PU fields of tree `tree` for the units of a block whose prediction is split
    // into subblocks of `sw` x `sh` samples of the tree's planes (spec 7.13.3.15).
    void store_sub_pu(
        int const tree,
        int const row,
        int const col,
        BlockSize const size,
        int const sw,
        int const sh
    ) {
        int const sub_x = tree == 0 ? 0 : sampling_.ss_x;
        int const sub_y = tree == 0 ? 0 : sampling_.ss_y;
        int const w = nyav2::block_width(size) >> sub_x;
        int const h = nyav2::block_height(size) >> sub_y;
        if (sw == w && sh == h) {
            return;
        }
        TxSize const sub = tx_of(sw, sh);
        int const x0 = (col * 4) >> sub_x;
        int const y0 = (row * 4) >> sub_y;
        for (int y = 0; y < h; y += sh) {
            for (int x = 0; x < w; x += sw) {
                int const luma_row = (y0 + y) >> (2 - sub_y);
                int const luma_col = (x0 + x) >> (2 - sub_x);
                for (int r = 0; r < sh >> (2 - sub_y); ++r) {
                    for (int c = 0; c < sw >> (2 - sub_x); ++c) {
                        if (luma_row + r >= mi_rows_ || luma_col + c >= mi_cols_) {
                            continue;
                        }
                        DeblockBlock& b = pic_.units[unit_index(luma_row + r, luma_col + c)]
                                              .trees[static_cast<size_t>(tree)];
                        b.sub_pu_row = static_cast<uint16_t>(luma_row);
                        b.sub_pu_col = static_cast<uint16_t>(luma_col);
                        b.sub_pu_size = sub;
                    }
                }
            }
        }
    }

    struct Mode {
        int segment = 0;
        int qindex = 0; // get_qindex( 0, segment )
        bool inter = false; // is_inter: an inter or IntraBC block
        bool intrabc = false;
        bool skip = false;
        bool tip = false;
        bool refinemv = false;
    };

    void set_tree(
        int const tree,
        int const row,
        int const col,
        BlockSize const size,
        Mode const& m
    ) {
        int const bw = nyav2::block_width_mi(size);
        int const bh = nyav2::block_height_mi(size);
        for (int r = row; r < std::min(row + bh, mi_rows_); ++r) {
            for (int c = col; c < std::min(col + bw, mi_cols_); ++c) {
                DeblockBlock& b = pic_.units[unit_index(r, c)].trees[static_cast<size_t>(tree)];
                b.size = size;
                b.mi_row = static_cast<uint16_t>(row);
                b.mi_col = static_cast<uint16_t>(col);
                b.sub_pu_row = static_cast<uint16_t>(row);
                b.sub_pu_col = static_cast<uint16_t>(col);
                b.sub_pu_size = nyav2::max_rect_tx_size(size);
                b.qindex = static_cast<uint16_t>(m.qindex);
                b.lossless = lossless_[static_cast<size_t>(m.segment)];
            }
        }
        (tree == 0 ? cov_.luma_block_sizes : cov_.chroma_block_sizes)
            .insert(nyav2::to_index(size));
    }

    void set_final_qindex(MB_MODE_INFO& mbmi, int const qindex) const {
        auto const bd = static_cast<avm_bit_depth_t>(nyav2::bit_count(depth_));
        mbmi.final_qindex_ac[0] = av2_q_clamped(qindex, 0, 0, bd);
        mbmi.final_qindex_ac[1] = av2_q_clamped(qindex, u_ac_, base_uv_ac_, bd);
        mbmi.final_qindex_ac[2] = av2_q_clamped(qindex, v_ac_, base_uv_ac_, bd);
    }

    // The luma side of a shared or luma tree block.
    void place_luma(Coded const& b, Mode const& m) {
        bool const lossless = lossless_[static_cast<size_t>(m.segment)];
        TxPartition partition = TxPartition::None;
        TX_SIZE lossless_tx = TX_4X4;
        if (lossless) {
            if (m.inter && chance(rng_, 0.5)) {
                lossless_tx = avm_tx(nyav2::lossless_max_tx_size(b.size));
            }
        } else if (!m.skip) {
            std::vector<TxPartition> options;
            for (size_t p = 0; p < nyav2::tx_partition_count; ++p) {
                if (nyav2::tx_partition_allowed(b.size, static_cast<TxPartition>(p), false)) {
                    options.push_back(static_cast<TxPartition>(p));
                }
            }
            partition = options[below(rng_, static_cast<uint32_t>(options.size()))];
        }
        int const bw = nyav2::block_width_mi(b.size);
        int const bh = nyav2::block_height_mi(b.size);
        bool const active = pic_.active_vec[static_cast<size_t>(sb_index(b.mi_row, b.mi_col))];
        for (int r = b.mi_row; r < std::min(b.mi_row + bh, mi_rows_); ++r) {
            for (int c = b.mi_col; c < std::min(b.mi_col + bw, mi_cols_); ++c) {
                MB_MODE_INFO& mbmi = pic_.mi[unit_index(r, c)];
                mbmi.sb_type[0] = avm_size(b.size);
                if (b.tree == TreeType::Shared) {
                    mbmi.sb_type[1] = avm_size(b.size);
                    mbmi.chroma_ref_info = b.chroma_ref;
                }
                mbmi.mi_row_start = b.mi_row;
                mbmi.mi_col_start = b.mi_col;
                mbmi.chroma_mi_row_start = b.mi_row;
                mbmi.chroma_mi_col_start = b.mi_col;
                mbmi.region_type = b.region;
                mbmi.tree_type = static_cast<uint8_t>(avm_tree(b.tree));
                mbmi.segment_id = static_cast<uint8_t>(m.segment) & 0xFU;
                // The chroma tree of an SDP region sets its own skip_txfm[1], to 0 (it cannot use
                // IntraBC).
                mbmi.skip_txfm[0] = m.skip ? 1 : 0;
                mbmi.skip_txfm[1] = m.skip && b.tree == TreeType::Shared ? 1 : 0;
                mbmi.use_intrabc[0] = m.intrabc ? 1 : 0;
                mbmi.use_intrabc[1] = 0;
                mbmi.ref_frame[0] = m.inter && !m.intrabc ? (m.tip ? TIP_FRAME : 0) : INTRA_FRAME;
                mbmi.ref_frame[1] = m.refinemv ? 1 : NONE_FRAME;
                mbmi.mode = m.inter && !m.intrabc ? NEAR_NEARMV : DC_PRED;
                mbmi.refinemv_flag = m.refinemv ? 1 : 0;
                mbmi.comp_group_idx = 0;
                mbmi.interinter_comp.type = COMPOUND_AVERAGE;
                mbmi.tx_size = lossless_tx;
                std::span<TX_PARTITION_TYPE> const parts(mbmi.tx_partition_type);
                std::ranges::fill(parts, static_cast<TX_PARTITION_TYPE>(partition));
                mbmi.sb_active_mode = active ? BRU_ACTIVE_SB : BRU_INACTIVE_SB;
                set_final_qindex(mbmi, m.qindex);
                DeblockUnit& u = pic_.units[unit_index(r, c)];
                u.skip = m.skip;
                // AVM marks every block of an intra frame INTRA_REGION; the spec's RegionTypes
                // are MIXED_REGION there.
                u.intra_region = b.region == INTRA_REGION && !intra_;
            }
        }
        set_tree(0, b.mi_row, b.mi_col, b.size, m);

        // DeblockingTxSizes for luma, as AVM's get_transform_size reads them.
        if (lossless) {
            TxSize const t = m.inter ? ours_tx(lossless_tx) : TxSize::Tx4x4;
            tile_tx(
                0,
                b.mi_row,
                b.mi_col,
                nyav2::block_width(b.size),
                nyav2::block_height(b.size),
                t
            );
        } else {
            TxSize const max_tx = nyav2::max_rect_tx_size(b.size);
            for (int r = 0; r < bh; r += 16) {
                for (int c = 0; c < bw; c += 16) {
                    TXB_POS_INFO pos{};
                    std::array<TX_SIZE, MAX_TX_PARTITIONS> subs{};
                    int const n = get_tx_partition_sizes(
                        static_cast<TX_PARTITION_TYPE>(partition),
                        avm_tx(max_tx),
                        &pos,
                        subs.data(),
                        error_.get()
                    );
                    for (int i = 0; i < n; ++i) {
                        auto const k = static_cast<size_t>(i);
                        std::span<int const> const rows(pos.row_offset);
                        std::span<int const> const cols(pos.col_offset);
                        int const tr = b.mi_row + r + rows[k];
                        int const tc = b.mi_col + c + cols[k];
                        if (tr < mi_rows_ && tc < mi_cols_) {
                            store_tx(0, tr, tc, ours_tx(subs[k]));
                        }
                    }
                }
            }
        }

        // Prediction subblocks (spec 7.13.3.1 to 7.13.3.3, without optical flow).
        if (m.tip) {
            int const w = nyav2::block_width(b.size);
            int const h = nyav2::block_height(b.size);
            bool const big = enable_tip_refinemv_ ? (w == 256 && h == 256) : (w >= 16 && h >= 16);
            tip_size_ = big ? 16 : 8;
            store_sub_pu(0, b.mi_row, b.mi_col, b.size, tip_size_, tip_size_);
            cov_.tip_blocks += 1;
        } else if (m.refinemv) {
            int const w = nyav2::block_width(b.size);
            int const h = nyav2::block_height(b.size);
            store_sub_pu(0, b.mi_row, b.mi_col, b.size, std::min(w, 16), std::min(h, 16));
            cov_.refinemv_blocks += 1;
        }
    }

    // The chroma block of a shared tree block that carries chroma, or of a chroma tree block.
    void place_chroma(
        int const row,
        int const col,
        BlockSize const size,
        Mode const& m,
        bool const shared
    ) {
        int const ss_x = sampling_.ss_x;
        int const ss_y = sampling_.ss_y;
        set_tree(1, row, col, size, m);
        if (!shared) {
            int const bw = nyav2::block_width_mi(size);
            int const bh = nyav2::block_height_mi(size);
            for (int r = row; r < std::min(row + bh, mi_rows_); ++r) {
                for (int c = col; c < std::min(col + bw, mi_cols_); ++c) {
                    MB_MODE_INFO& mbmi = pic_.mi[unit_index(r, c)];
                    mbmi.sb_type[1] = avm_size(size);
                    mbmi.chroma_mi_row_start = row;
                    mbmi.chroma_mi_col_start = col;
                    pic_.units[unit_index(r, c)].intra_region = !intra_;
                }
            }
        }
        BlockSize const plane_size = nyav2::subsampled_size(size, ss_x, ss_y);
        int const w = nyav2::block_width(plane_size);
        int const h = nyav2::block_height(plane_size);
        bool const lossless = lossless_[static_cast<size_t>(m.segment)];
        TxSize const t =
            lossless ? TxSize::Tx4x4 : ours_tx(av2_get_max_uv_txsize(avm_size(size), ss_x, ss_y));
        for (int plane = 1; plane < 3; ++plane) {
            tile_tx(plane, row, col, w, h, t);
        }
        if (m.tip) {
            store_sub_pu(1, row, col, size, tip_size_ >> ss_x, tip_size_ >> ss_y);
        } else if (m.refinemv) {
            store_sub_pu(1, row, col, size, std::min(w, 16 >> ss_x), std::min(h, 16 >> ss_y));
        }
    }

    void layout() {
        WalkConfig config;
        config.picture.mi_rows = mi_rows_;
        config.picture.mi_cols = mi_cols_;
        config.picture.ss_x = sampling_.ss_x;
        config.picture.ss_y = sampling_.ss_y;
        config.picture.monochrome = sampling_.monochrome;
        config.picture.max_pb_aspect_ratio = 2 << below(rng_, 3);
        config.picture.enable_ext_partitions = below(rng_, 5) != 0;
        config.picture.enable_uneven_4way_partitions =
            config.picture.enable_ext_partitions && below(rng_, 4) != 0;
        config.intra = intra_;
        config.enable_sdp = intra_ && enable_sdp_;
        config.extended_sdp = extended_sdp_;
        config.sb_size = sb_size_;
        config.active = pic_.active_vec;
        config.none_bias = std::uniform_real_distribution<double>(0.05, 0.6)(rng_);
        std::vector<Coded> const blocks = Walker(config, rng_).walk_picture();

        auto const units = static_cast<size_t>(mi_rows_ * mi_cols_);
        pic_.units.assign(units, DeblockUnit{});
        pic_.mi.assign(units, MB_MODE_INFO{});
        pic_.grid.assign(units, nullptr);
        for (size_t i = 0; i < units; ++i) {
            pic_.grid[i] = &pic_.mi[i];
        }
        for (int plane = 0; plane < plane_count_; ++plane) {
            int const sub_x = plane == 0 ? 0 : sampling_.ss_x;
            int const sub_y = plane == 0 ? 0 : sampling_.ss_y;
            pic_.tx[static_cast<size_t>(plane)].assign(
                static_cast<size_t>((mi_rows_ >> sub_y) * (mi_cols_ >> sub_x)),
                DeblockTx{}
            );
        }

        for (Coded const& b : blocks) {
            int const current = sb_q_[static_cast<size_t>(sb_index(b.mi_row, b.mi_col))];
            if (b.tree == TreeType::Chroma) {
                // The chroma tree takes the segment of the luma block at its top left.
                Mode m;
                m.segment = pic_.mi[unit_index(b.mi_row, b.mi_col)].segment_id;
                m.qindex = seg_qindex(m.segment, current);
                place_chroma(b.mi_row, b.mi_col, b.size, m, false);
                continue;
            }
            Mode m;
            m.segment = static_cast<int>(below(rng_, static_cast<uint32_t>(segment_count_)));
            m.qindex = seg_qindex(m.segment, current);
            bool const mixed = !intra_ && b.region != INTRA_REGION;
            int const w = nyav2::block_width(b.size);
            int const h = nyav2::block_height(b.size);
            m.inter = mixed && (!b.active || chance(rng_, 0.6));
            // av2_allow_intrabc: intra frames, blocks smaller than 64x64.
            m.intrabc = intra_ && w <= 64 && h <= 64 && w * h < 64 * 64 && chance(rng_, 0.3);
            m.inter = m.inter || m.intrabc;
            m.skip = m.inter && (!b.active || chance(rng_, 0.4));
            if (m.intrabc && m.skip) {
                cov_.intrabc_skip[enable_sdp_ ? 1 : 0] += 1;
            }
            bool const own_chroma =
                sampling_.monochrome
                || (b.chroma_ref.is_chroma_ref != 0 && b.chroma_ref.bsize_base == avm_size(b.size)
                    && b.chroma_ref.mi_row_chroma_base == b.mi_row
                    && b.chroma_ref.mi_col_chroma_base == b.mi_col);
            if (m.inter && !m.intrabc && b.active && w >= 8 && h >= 8 && own_chroma) {
                uint32_t const kind = below(rng_, 4);
                m.tip = kind == 0;
                // is_refinemv_allowed_bsize: both sides at least 8, one at least 16.
                m.refinemv = kind == 1 && std::max(w, h) >= 16;
            }
            place_luma(b, m);
            if (b.tree == TreeType::Shared && !sampling_.monochrome
                && b.chroma_ref.is_chroma_ref != 0) {
                auto const base = static_cast<BlockSize>(b.chroma_ref.bsize_base);
                place_chroma(
                    b.chroma_ref.mi_row_chroma_base,
                    b.chroma_ref.mi_col_chroma_base,
                    base,
                    m,
                    true
                );
            }
        }
    }

    // Random samples with block structure: a level per luma block, a gradient, noise.
    void content() {
        int const bd = nyav2::bit_count(depth_);
        int const max_value = (1 << bd) - 1;
        int const scale = 1 << (bd - 8);
        uint32_t const kind = below(rng_, 6);
        std::array<int, 4> const steps{2, 8, 32, 128};
        int const step = steps[below(rng_, 4)] * scale;
        int const noise = static_cast<int>(below(rng_, 4)) * scale;
        for (int plane = 0; plane < plane_count_; ++plane) {
            int const sub_x = plane == 0 ? 0 : sampling_.ss_x;
            int const sub_y = plane == 0 ? 0 : sampling_.ss_y;
            int const w = (mi_cols_ * 4) >> sub_x;
            int const h = (mi_rows_ * 4) >> sub_y;
            auto const p = static_cast<size_t>(plane);
            // U and V share a stride in AVM.
            strides_[p] =
                plane == 2 ? strides_[1] : w + (2 * border) + static_cast<int>(below(rng_, 5));
            sizes_[p] = {w, h};
            std::vector<uint16_t>& buffer = ours_[p];
            buffer.assign(static_cast<size_t>(strides_[p] * (h + (2 * border))), 0);
            for (uint16_t& v : buffer) {
                v = static_cast<uint16_t>(below(rng_, static_cast<uint32_t>(max_value + 1)));
            }
            int const base = between(rng_, 0, max_value);
            int const gx = between(rng_, -2, 2);
            int const gy = between(rng_, -2, 2);
            std::map<std::pair<int, int>, int> levels;
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    int value = 0;
                    if (kind == 0) {
                        value = between(rng_, 0, max_value);
                    } else if (kind == 1) {
                        value = chance(rng_, 0.5) ? 0 : max_value;
                    } else {
                        int const r = (y << sub_y) >> 2;
                        int const c = (x << sub_x) >> 2;
                        DeblockBlock const& b =
                            pic_.units[unit_index(r, c)].trees[plane == 0 ? 0 : 1];
                        // Levels per subblock, so subblock and transform edges also have steps.
                        std::pair<int, int> const key{b.sub_pu_row, b.sub_pu_col};
                        auto it = levels.find(key);
                        if (it == levels.end()) {
                            it = levels.emplace(key, between(rng_, -step, step)).first;
                        }
                        value =
                            base + it->second + (gx * x) + (gy * y) + between(rng_, -noise, noise);
                        if (kind == 5 && (x % 4 == 0 || y % 4 == 0)) {
                            value += between(rng_, -step, step);
                        }
                    }
                    buffer[static_cast<size_t>(((y + border) * strides_[p]) + x + border)] =
                        static_cast<uint16_t>(std::clamp(value, 0, max_value));
                }
            }
            input_[p] = buffer;
            avm_strides_[p] = plane == 2 ? avm_strides_[1] : w + (2 * avm_border);
            avm_[p].assign(static_cast<size_t>(avm_strides_[p] * (h + (2 * avm_border))), 0);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    avm_[p][static_cast<size_t>(
                        ((y + avm_border) * avm_strides_[p]) + x + avm_border
                    )] = buffer[static_cast<size_t>(((y + border) * strides_[p]) + x + border)];
                }
            }
        }
    }

    void setup_avm() {
        AV2_COMMON& cm = *cm_;
        cm.mi_params.mi_rows = mi_rows_;
        cm.mi_params.mi_cols = mi_cols_;
        cm.mi_params.mi_stride = mi_cols_;
        cm.mi_params.mi_grid_base = pic_.grid.data();
        SequenceHeader& seq = cm.seq_params;
        seq.bit_depth = static_cast<avm_bit_depth_t>(nyav2::bit_count(depth_));
        seq.subsampling_x = sampling_.ss_x;
        seq.subsampling_y = sampling_.ss_y;
        seq.monochrome = sampling_.monochrome ? 1 : 0;
        seq.enable_sdp = enable_sdp_ ? 1 : 0;
        seq.disable_loopfilters_across_tiles = pic_.params.tiles_independent ? 1 : 0;
        seq.enable_tip_refinemv = enable_tip_refinemv_ ? 1 : 0;
        seq.enable_opfl_refine = AVM_OPFL_REFINE_NONE;
        seq.enable_refinemv = 1;
        seq.sb_size = avm_size(sb_size_);
        cm.sb_size = avm_size(sb_size_);
        int const sb_mi = nyav2::block_width_mi(sb_size_);
        cm.mib_size = sb_mi;
        cm.current_frame.frame_type = intra_ ? KEY_FRAME : INTER_FRAME;
        CommonTileParams& tiles = cm.tiles;
        tiles.mib_size_log2 = nyav2::block_width_mi_log2(sb_size_);
        tiles.cols = static_cast<int>(pic_.tile_cols.size());
        tiles.rows = static_cast<int>(pic_.tile_rows.size());
        std::span<int> const col_start(tiles.col_start_sb);
        std::span<int> const row_start(tiles.row_start_sb);
        for (size_t i = 0; i < pic_.tile_cols.size(); ++i) {
            col_start[i] = pic_.tile_cols[i] / sb_mi;
        }
        col_start[pic_.tile_cols.size()] = sb_cols_;
        for (size_t i = 0; i < pic_.tile_rows.size(); ++i) {
            row_start[i] = pic_.tile_rows[i] / sb_mi;
        }
        row_start[pic_.tile_rows.size()] = sb_rows_;
        FeatureFlags& features = cm.features;
        features.allow_lf_sub_pu = sub_pu_;
        features.opfl_refine_type = REFINE_NONE;
        std::span<bool> const lossless(features.lossless_segment);
        features.has_lossless_segment = false;
        for (size_t s = 0; s < 8; ++s) {
            lossless[s] = lossless_[s];
            features.has_lossless_segment = features.has_lossless_segment || lossless_[s];
            std::span<int> const xd_lossless(xd_->lossless);
            xd_lossless[s] = lossless_[s] ? 1 : 0;
        }
        struct loopfilter& lf = cm.lf;
        DeblockFrameParams const& f = pic_.params;
        lf.apply_deblocking_filter[0] = f.apply[0] ? 1 : 0;
        lf.apply_deblocking_filter[1] = f.apply[1] ? 1 : 0;
        lf.apply_deblocking_filter_u = f.apply[2] ? 1 : 0;
        lf.apply_deblocking_filter_v = f.apply[3] ? 1 : 0;
        lf.delta_q_luma[0] = f.delta_q[0];
        lf.delta_q_luma[1] = f.delta_q[1];
        lf.delta_side_luma[0] = f.delta_q[0];
        lf.delta_side_luma[1] = f.delta_q[1];
        lf.delta_q_u = f.delta_q[2];
        lf.delta_side_u = f.delta_q[2];
        lf.delta_q_v = f.delta_q[3];
        lf.delta_side_v = f.delta_q[3];
        lf.combine_vert_horz_lf = 1;
        cm.bru.enabled = bru_ ? 1 : 0;
        cm.bridge_frame_info.is_bridge_frame = 0;

        xd_->tree_type = SHARED_PART;
        xd_->error_info = error_.get();
        for (int plane = 0; plane < 3; ++plane) {
            std::span<macroblockd_plane> const planes(xd_->plane);
            planes[static_cast<size_t>(plane)].subsampling_x = plane == 0 ? 0 : sampling_.ss_x;
            planes[static_cast<size_t>(plane)].subsampling_y = plane == 0 ? 0 : sampling_.ss_y;
        }

        YV12_BUFFER_CONFIG& buf = frame_;
        buf = YV12_BUFFER_CONFIG{};
        std::span<uint16_t*> const buffers(buf.buffers);
        for (int plane = 0; plane < plane_count_; ++plane) {
            auto const p = static_cast<size_t>(plane);
            buffers[p] = avm_[p].data() + (avm_border * avm_strides_[p]) + avm_border;
        }
        std::span<int> const widths(buf.widths);
        std::span<int> const heights(buf.heights);
        std::span<int> const crop_widths(buf.crop_widths);
        std::span<int> const crop_heights(buf.crop_heights);
        std::span<int> const strides(buf.strides);
        widths[0] = sizes_[0][0];
        heights[0] = sizes_[0][1];
        crop_widths[0] = width_;
        crop_heights[0] = height_;
        strides[0] = avm_strides_[0];
        if (plane_count_ > 1) {
            widths[1] = sizes_[1][0];
            heights[1] = sizes_[1][1];
            crop_widths[1] = (width_ + sampling_.ss_x) >> sampling_.ss_x;
            crop_heights[1] = (height_ + sampling_.ss_y) >> sampling_.ss_y;
            strides[1] = avm_strides_[1];
        }
    }

    void tally() const {
        DeblockLayout const layout{
            .units = pic_.units,
            .tx = {pic_.tx[0], pic_.tx[1], pic_.tx[2]},
        };
        DeblockFrameParams const& f = pic_.params;
        for (int plane = 0; plane < plane_count_; ++plane) {
            int const sub_x = plane == 0 ? 0 : sampling_.ss_x;
            int const sub_y = plane == 0 ? 0 : sampling_.ss_y;
            int const chroma = plane > 0 ? 1 : 0;
            for (int pass = 0; pass < 2; ++pass) {
                if (!f.apply[static_cast<size_t>(plane == 0 ? pass : plane + 1)]) {
                    continue;
                }
                EdgeDirection const dir =
                    pass == 0 ? EdgeDirection::Vertical : EdgeDirection::Horizontal;
                for (int row = 0; row < mi_rows_; row += 1 << sub_y) {
                    for (int col = 0; col < mi_cols_; col += 1 << sub_x) {
                        DeblockEdgeDecision const d =
                            nyav2::deblock_edge_decision(f, layout, plane, dir, row, col);
                        cov_.outcomes[{chroma, static_cast<int>(d.outcome)}] += 1;
                        if (d.outcome == DeblockOutcome::Filtered) {
                            cov_.widths.insert(
                                {chroma, d.edge.filt_width_neg, d.edge.filt_width_pos}
                            );
                            if (d.sub_pu_edge && !d.tx_edge) {
                                cov_.sub_pu_only += 1;
                            }
                            if (d.clipped) {
                                cov_.clipped[static_cast<size_t>(chroma)] += 1;
                            }
                            if (d.edge.is_lossless_neg != d.edge.is_lossless_pos) {
                                cov_.one_side_lossless += 1;
                            }
                        }
                        tally_sub_pu(plane, pass, row, col, d);
                    }
                }
            }
        }
    }

    // Which branch of filt_max_size the current side takes at a subblock edge.
    void tally_sub_pu(
        int const plane,
        int const pass,
        int const row,
        int const col,
        DeblockEdgeDecision const& d
    ) const {
        if (!sub_pu_ || (pass == 0 && col == 0) || (pass == 1 && row == 0)) {
            return;
        }
        if (d.outcome == DeblockOutcome::InactiveSuperblock
            || d.outcome == DeblockOutcome::TileEdge) {
            return;
        }
        int const sub_x = plane == 0 ? 0 : sampling_.ss_x;
        int const sub_y = plane == 0 ? 0 : sampling_.ss_y;
        int const prev_row = row - (pass == 1 ? 1 << sub_y : 0);
        int const prev_col = col - (pass == 0 ? 1 << sub_x : 0);
        size_t const tree = plane == 0 ? 0 : 1;
        DeblockBlock const& curr = pic_.units[unit_index(row, col)].trees[tree];
        DeblockBlock const& prev = pic_.units[unit_index(prev_row, prev_col)].trees[tree];
        if (curr.sub_pu_row == prev.sub_pu_row && curr.sub_pu_col == prev.sub_pu_col) {
            return;
        }
        if (d.block_edge) {
            if (d.outcome == DeblockOutcome::Filtered
                && (curr.sub_pu_size != nyav2::max_rect_tx_size(curr.size)
                    || prev.sub_pu_size != nyav2::max_rect_tx_size(prev.size))) {
                cov_.sub_pu_block_edge += 1;
            }
            return;
        }
        auto const& grid = pic_.tx[static_cast<size_t>(plane)];
        int const cols = mi_cols_ >> sub_x;
        TxSize const tx = grid[static_cast<size_t>(((row >> sub_y) * cols) + (col >> sub_x))].size;
        int const tx_dim = pass_dim(tx, pass);
        int const sub_dim = pass_dim(curr.sub_pu_size, pass);
        size_t branch = 3;
        if (tx_dim < sub_dim) {
            branch = 0;
        } else if (!d.tx_edge && tx_dim == 8) {
            branch = 1;
        } else if (!d.tx_edge && tx_dim == 16 && sub_dim == 16) {
            branch = 2;
        }
        cov_.filt_max_size_branches[branch] += 1;
    }

    void dump(int const plane, int const sx, int const sy) const {
        int const ssx = plane == 0 ? 0 : sampling_.ss_x;
        int const ssy = plane == 0 ? 0 : sampling_.ss_y;
        auto const p = static_cast<size_t>(plane);
        DeblockLayout const lay{.units = pic_.units, .tx = {pic_.tx[0], pic_.tx[1], pic_.tx[2]}};
        for (int dir = 0; dir < 2; ++dir) {
            for (int k = -2; k <= 2; ++k) {
                int ex = (sx >> 2) << 2;
                int ey = (sy >> 2) << 2;
                if (dir == 0) {
                    ex += 4 * k;
                } else {
                    ey += 4 * k;
                }
                if (ex < 0 || ey < 0 || ex >= sizes_[p][0] || ey >= sizes_[p][1]) {
                    continue;
                }
                int const row = (ey << ssy) >> 2;
                int const col = (ex << ssx) >> 2;
                DeblockEdgeDecision const d = nyav2::deblock_edge_decision(
                    pic_.params,
                    lay,
                    plane,
                    dir == 0 ? EdgeDirection::Vertical : EdgeDirection::Horizontal,
                    row,
                    col
                );
                DeblockBlock const& b = pic_.units[unit_index(row, col)].trees[plane == 0 ? 0 : 1];
                MB_MODE_INFO const& mb = pic_.mi[unit_index(row, col)];
                std::println(
                    stderr,
                    "  dir {} edge ({}, {}) unit ({}, {}): outcome {} widths {} {} q {} side {} tx "
                    "{} sub {} fs {} | block {} at ({}, {}) subpu ({}, {}) {} q {} ll {} skip {} | "
                    "avm sb {} {} part {} txsz {} inter {} region {} tree {}",
                    dir,
                    ex,
                    ey,
                    row,
                    col,
                    static_cast<int>(d.outcome),
                    d.edge.filt_width_neg,
                    d.edge.filt_width_pos,
                    d.edge.q_thresh,
                    d.edge.side_thresh,
                    d.tx_edge,
                    d.sub_pu_edge,
                    d.filter_size,
                    nyav2::to_index(b.size),
                    b.mi_row,
                    b.mi_col,
                    b.sub_pu_row,
                    b.sub_pu_col,
                    nyav2::to_index(b.sub_pu_size),
                    b.qindex,
                    b.lossless,
                    pic_.units[unit_index(row, col)].skip,
                    static_cast<int>(mb.sb_type[0]),
                    static_cast<int>(mb.sb_type[1]),
                    static_cast<int>(mb.tx_partition_type[0]),
                    static_cast<int>(mb.tx_size),
                    is_inter_block(&mb, SHARED_PART),
                    static_cast<int>(mb.region_type),
                    static_cast<int>(mb.tree_type)
                );
            }
        }
        int const r0 = std::max(0, ((sy << ssy) >> 2) - 3);
        int const c0 = std::max(0, ((sx << ssx) >> 2) - 4);
        for (int r = r0; r < std::min(mi_rows_, r0 + 7); ++r) {
            std::print(stderr, "  mi {:3}:", r);
            for (int c = c0; c < std::min(mi_cols_, c0 + 9); ++c) {
                DeblockBlock const& b = pic_.units[unit_index(r, c)].trees[plane == 0 ? 0 : 1];
                MB_MODE_INFO const& mb = pic_.mi[unit_index(r, c)];
                std::print(
                    stderr,
                    " [{:2} {:2},{:2} {}{}{} t{} {}]",
                    nyav2::to_index(b.size),
                    b.mi_row,
                    b.mi_col,
                    is_inter_block(&mb, SHARED_PART) ? 'I' : 'i',
                    pic_.units[unit_index(r, c)].skip ? 'S' : '-',
                    mb.refinemv_flag != 0 ? 'R' : (mb.ref_frame[0] == TIP_FRAME ? 'T' : '-'),
                    nyav2::to_index(
                        pic_.tx[p]
                               [static_cast<size_t>(((r >> ssy) * (mi_cols_ >> ssx)) + (c >> ssx))]
                                   .size
                    ),
                    static_cast<int>(mb.tx_partition_type[0])
                );
            }
            std::println(stderr, "");
        }
        for (int y = sy - 8; y <= sy + 8; ++y) {
            std::print(stderr, "  row {:4}:", y);
            for (int x = sx - 8; x <= sx + 8; ++x) {
                if (x < 0 || y < 0 || x >= sizes_[p][0] || y >= sizes_[p][1]) {
                    std::print(stderr, "     .");
                    continue;
                }
                auto const i = static_cast<size_t>(((y + border) * strides_[p]) + x + border);
                auto const j =
                    static_cast<size_t>(((y + avm_border) * avm_strides_[p]) + x + avm_border);
                std::print(
                    stderr,
                    "{}{:5}",
                    ours_[p][i] == avm_[p][j] ? ' ' : '*',
                    static_cast<int>(avm_[p][j]) - ours_[p][i]
                );
            }
            std::println(stderr, "");
        }
    }

    void compare() {
        setup_avm();
        av2_loop_filter_frame(&frame_, cm_.get(), xd_.get(), 0, plane_count_, 0);

        std::array<PlaneView, 3> views{};
        for (int plane = 0; plane < plane_count_; ++plane) {
            auto const p = static_cast<size_t>(plane);
            views[p] = PlaneView{
                ours_[p].data() + (border * strides_[p]) + border,
                strides_[p],
                sizes_[p][0],
                sizes_[p][1],
            };
        }
        DeblockLayout const layout{
            .units = pic_.units,
            .tx = {pic_.tx[0], pic_.tx[1], pic_.tx[2]},
        };
        std::span<PlaneView const> const planes(views.data(), static_cast<size_t>(plane_count_));
        // Half the pictures run by superblock rows as the pipeline would: every vertical pass,
        // then the horizontal passes in reverse order.
        if (chance(rng_, 0.5)) {
            nyav2::deblock_frame(pic_.params, layout, planes);
        } else {
            int const rows = nyav2::deblock_superblock_rows_in(pic_.params);
            for (int r = 0; r < rows; ++r) {
                nyav2::deblock_superblock_rows(
                    pic_.params,
                    layout,
                    planes,
                    EdgeDirection::Vertical,
                    r,
                    r + 1
                );
            }
            for (int r = rows - 1; r >= 0; --r) {
                nyav2::deblock_superblock_rows(
                    pic_.params,
                    layout,
                    planes,
                    EdgeDirection::Horizontal,
                    r,
                    r + 1
                );
            }
        }

        // Inside the planes the samples must match AVM's. Outside them we must not write; AVM
        // does (see the comment at avm_border).
        for (int plane = 0; plane < plane_count_; ++plane) {
            auto const p = static_cast<size_t>(plane);
            size_t mismatches = 0;
            size_t outside_writes = 0;
            int const w = sizes_[p][0];
            int const h = sizes_[p][1];
            for (int y = -border; y < h + border; ++y) {
                for (int x = -border; x < w + border; ++x) {
                    auto const i = static_cast<size_t>(((y + border) * strides_[p]) + x + border);
                    if (x < 0 || y < 0 || x >= w || y >= h) {
                        outside_writes += ours_[p][i] != input_[p][i] ? 1U : 0U;
                        continue;
                    }
                    auto const j =
                        static_cast<size_t>(((y + avm_border) * avm_strides_[p]) + x + avm_border);
                    if (ours_[p][i] != input_[p][i]) {
                        cov_.changed_samples += 1;
                    }
                    if (ours_[p][i] == avm_[p][j]) {
                        continue;
                    }
                    if (mismatches == 0) {
                        std::println(
                            stderr,
                            "plane {} sample ({}, {}): ours {} avm {} input {}; picture {}x{} sb "
                            "{} "
                            "ss {}/{} depth {} intra {} sdp {} sub_pu {} bru {}",
                            plane,
                            x,
                            y,
                            ours_[p][i],
                            avm_[p][j],
                            input_[p][i],
                            width_,
                            height_,
                            nyav2::block_width(sb_size_),
                            sampling_.ss_x,
                            sampling_.ss_y,
                            nyav2::bit_count(depth_),
                            intra_,
                            enable_sdp_,
                            sub_pu_,
                            bru_
                        );
                        dump(plane, x, y);
                    }
                    ++mismatches;
                }
            }
            CHECK(mismatches == 0);
            CHECK(outside_writes == 0);
        }
        check_edge_lists(layout);
        tally();
        cov_.pictures += 1;
    }

  private:
    // The edge lists give the samples the frame filter gives: each plane's edges listed for the
    // picture, in pieces of a few rows, and filtered with the thresholds of DfDeltaQ, every
    // vertical edge first.
    void check_edge_lists(DeblockLayout const& layout) {
        DeblockFrameParams const& f = pic_.params;
        std::vector<nyav2::DeblockEdgeRecord> records;
        for (int plane = 0; plane < plane_count_; ++plane) {
            auto const p = static_cast<size_t>(plane);
            std::vector<uint16_t> listed = input_[p];
            PlaneView const view{
                listed.data() + (border * strides_[p]) + border,
                strides_[p],
                sizes_[p][0],
                sizes_[p][1],
            };
            for (EdgeDirection const edges : {EdgeDirection::Vertical, EdgeDirection::Horizontal}) {
                size_t const kind =
                    plane == 0 ? (edges == EdgeDirection::Vertical ? 0U : 1U) : 1U + p;
                if (!f.apply[kind]) {
                    continue;
                }
                nyav2::DeblockLevelThresholds const thresholds =
                    nyav2::deblock_level_thresholds(f.delta_q[kind], f.depth);
                int begin = 0;
                while (begin < f.mi_rows) {
                    int const end = std::min(begin + (2 * between(rng_, 1, 20)), f.mi_rows);
                    records.resize(nyav2::deblock_max_edges(f, plane, begin, end));
                    size_t const count = nyav2::deblock_collect_edges(
                        f,
                        layout,
                        {.plane = plane, .edges = edges, .mi_row_begin = begin, .mi_row_end = end},
                        records
                    );
                    nyav2::deblock_filter_edges(
                        std::span(records).first(count),
                        {.view = view},
                        edges,
                        thresholds,
                        f.depth
                    );
                    cov_.listed_edges += count;
                    begin = end;
                }
            }
            CHECK(listed == ours_[p]);
        }
    }

    static constexpr int border = 12;
    // AVM reuses an edge's parameters along a prediction block (mi_size_min in
    // set_lpf_parameters) without checking the picture edge, so it filters the edges of blocks
    // that reach past the picture up to the end of the superblock, writing into the padding.
    // Its buffer has room for that.
    static constexpr int avm_border = 288;

    std::mt19937& rng_;
    Coverage& cov_;
    std::unique_ptr<AV2_COMMON> cm_;
    std::unique_ptr<MACROBLOCKD> xd_;
    std::unique_ptr<avm_internal_error_info> error_;
    YV12_BUFFER_CONFIG frame_{};
    Picture pic_;

    BlockSize sb_size_ = BlockSize::Block128x128;
    BitDepth depth_ = BitDepth::Ten;
    Sampling sampling_{};
    int width_ = 0;
    int height_ = 0;
    int mi_rows_ = 0;
    int mi_cols_ = 0;
    int sb_rows_ = 0;
    int sb_cols_ = 0;
    int plane_count_ = 3;
    bool intra_ = true;
    bool enable_sdp_ = false;
    bool extended_sdp_ = false;
    bool sub_pu_ = false;
    bool enable_tip_refinemv_ = false;
    bool bru_ = false;
    bool segmentation_ = false;
    int segment_count_ = 1;
    std::array<int, 8> alt_q_{};
    std::array<bool, 8> alt_q_on_{};
    std::array<bool, 8> lossless_{};
    int base_uv_ac_ = 0;
    int u_ac_ = 0;
    int v_ac_ = 0;
    std::vector<int> sb_q_;
    int tip_size_ = 8;

    std::array<std::vector<uint16_t>, 3> ours_;
    std::array<std::vector<uint16_t>, 3> avm_;
    std::array<std::vector<uint16_t>, 3> input_;
    std::array<int, 3> strides_{};
    std::array<int, 3> avm_strides_{};
    std::array<std::array<int, 2>, 3> sizes_{};
};

void check_coverage(Coverage const& cov) {
    std::println(
        "{} pictures, {} samples changed, {} with a size not a multiple of 8, {} TIP and {} "
        "refined MV blocks",
        cov.pictures,
        cov.changed_samples,
        cov.odd_sizes,
        cov.tip_blocks,
        cov.refinemv_blocks
    );
    CHECK(cov.listed_edges > 0);
    constexpr std::array<DeblockOutcome, 8> outcomes{
        DeblockOutcome::Filtered,
        DeblockOutcome::InactiveSuperblock,
        DeblockOutcome::TileEdge,
        DeblockOutcome::PictureEdge,
        DeblockOutcome::NotAnEdge,
        DeblockOutcome::ZeroStrength,
        DeblockOutcome::Skipped,
        DeblockOutcome::Lossless,
    };
    constexpr std::array<char const*, 8> names{
        "filtered",
        "inactive superblock",
        "tile edge",
        "picture edge",
        "not an edge",
        "zero strength",
        "skipped",
        "lossless",
    };
    for (int chroma = 0; chroma < 2; ++chroma) {
        for (DeblockOutcome const o : outcomes) {
            auto const it = cov.outcomes.find({chroma, static_cast<int>(o)});
            size_t const n = it == cov.outcomes.end() ? 0 : it->second;
            std::println(
                "  {} {}: {}",
                chroma == 0 ? "luma" : "chroma",
                names[static_cast<size_t>(o)],
                n
            );
            CHECK(n > 0);
        }
    }
    // Every pair of filter lengths spec 7.17.3 gives: luma 4, 8, 16 and 32+ with and without a
    // 64 row or tile edge; chroma likewise.
    constexpr std::array<std::tuple<int, int, int>, 10> expected_widths{{
        {0, 4, 4},
        {0, 8, 8},
        {0, 14, 14},
        {0, 18, 18},
        {0, 14, 18},
        {1, 4, 4},
        {1, 8, 8},
        {1, 6, 8},
        {1, 10, 10},
        {1, 6, 10},
    }};
    for (auto const& w : expected_widths) {
        bool const seen = cov.widths.contains(w);
        if (!seen) {
            std::println(
                "  filter lengths not reached: plane class {} neg {} pos {}",
                std::get<0>(w),
                std::get<1>(w),
                std::get<2>(w)
            );
        }
        CHECK(seen);
    }
    CHECK(cov.widths.size() == 10);
    std::println(
        "  filt_max_size branches {} {} {} {}, subblock-only edges {}, subblock bases at block "
        "edges {}, clipped {} {}, one side lossless {}",
        cov.filt_max_size_branches[0],
        cov.filt_max_size_branches[1],
        cov.filt_max_size_branches[2],
        cov.filt_max_size_branches[3],
        cov.sub_pu_only,
        cov.sub_pu_block_edge,
        cov.clipped[0],
        cov.clipped[1],
        cov.one_side_lossless
    );
    for (size_t const n : cov.filt_max_size_branches) {
        CHECK(n > 0);
    }
    CHECK(cov.sub_pu_only > 0);
    CHECK(cov.sub_pu_block_edge > 0);
    CHECK(cov.clipped[0] > 0);
    CHECK(cov.clipped[1] > 0);
    CHECK(cov.one_side_lossless > 0);
    CHECK(cov.intrabc_skip[0] > 0);
    CHECK(cov.intrabc_skip[1] > 0);
    CHECK(cov.tip_blocks > 0);
    CHECK(cov.refinemv_blocks > 0);
    CHECK(cov.odd_sizes > 0);
    CHECK(cov.luma_block_sizes.size() == nyav2::block_size_count);
    CHECK(cov.chroma_block_sizes.size() == nyav2::block_size_count);
    CHECK(cov.luma_tx_sizes.size() == nyav2::tx_size_count);
    std::println(
        "  block sizes: luma {}, chroma {}; transform sizes: luma {}, chroma {}",
        cov.luma_block_sizes.size(),
        cov.chroma_block_sizes.size(),
        cov.luma_tx_sizes.size(),
        cov.chroma_tx_sizes.size()
    );
    for (size_t const n : cov.depths) {
        CHECK(n > 0);
    }
    for (size_t const n : cov.samplings) {
        CHECK(n > 0);
    }
    for (size_t const n : cov.sb_sizes) {
        CHECK(n > 0);
    }
    for (size_t i = 0; i < 4; ++i) {
        CHECK(cov.planes_on[i] > 0);
        CHECK(cov.planes_off[i] > 0);
    }
}

} // namespace

int main() {
    // AVM's loop filter calls the kernels through its dispatch pointers; the reference is the C
    // code.
    avm_highbd_lpf_vertical_generic = avm_highbd_lpf_vertical_generic_c;
    avm_highbd_lpf_horizontal_generic = avm_highbd_lpf_horizontal_generic_c;
    check_thresholds();
    std::mt19937 rng(20261209);
    Coverage cov;
    for (int i = 0; i < 3000; ++i) {
        Case(rng, cov).run();
        if (check_failures() > 0) {
            std::println(stderr, "failed at picture {}", i);
            break;
        }
    }
    check_coverage(cov);
    return check_result();
}
