#pragma once

#include "Bitstream/frame_header.hpp"
#include "Codec/decision_log.hpp"
#include "Codec/decision_map.hpp"
#include "Codec/delta_q.hpp"
#include "Codec/first_pass.hpp"
#include "Codec/intrabc.hpp"
#include "Codec/loop_filter.hpp"
#include "Codec/mode_info.hpp"
#include "Codec/palette.hpp"
#include "Codec/prediction_structure.hpp"
#include "Codec/search_labels.hpp"
#include "Codec/sequence_control.hpp"
#include "Codec/speed_features.hpp"
#include "Codec/temporal_filter.hpp"
#include "Codec/temporal_search.hpp"
#include "Codec/tpl.hpp"
#include "Common/block_size.hpp"
#include "Common/picture.hpp"
#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/inter_mode_writer.hpp"
#include "Entropy/partition_writer.hpp"
#include "Entropy/tx_writer.hpp"
#include "Globals/contracts.hpp"
#include "Inter/motion_field.hpp"
#include "Inter/motion_search.hpp"
#include "Quant/quantize.hpp"
#include "Runtime/object_pool.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <inplace_vector>
#include <memory>
#include <optional>
#include <vector>

namespace nyav2 {

// The segment at one 4x4 position, and its temporal prediction context.
struct SegmentCell {
    uint8_t id = 0;
    bool predicted = false;
};

// A coded picture as other pictures see it: an entry of the decoded picture buffer, with what
// the reference frame update process (AV2 spec 7.23) saves besides the header values.
//
// The entry exists from the moment its picture reaches the picture manager, so later pictures
// can name it before it is coded. The picture that owns it publishes two things, each once:
// the reconstruction with its saved motion field when the last in-loop filter is done, and the
// saved CDFs when entropy coding is done. From then on nobody writes them. The entry, and with
// it the reconstruction, goes back to its pool when no slot and no picture holds it.
class ReferenceEntry {
  public:
    explicit ReferenceEntry(SequenceControl const& sequence);

    // The motion field (7.22) the owner writes before it publishes the reconstruction.
    [[nodiscard]] SavedMotionField& motion_field() NY_PRE(!reconstruction_ready()) {
        return motion_field_;
    }

    // Hands over the finished reconstruction with what the owner's filter searches chose.
    // Called once per use, by the owning picture.
    void publish_reconstruction(
        PoolPtr<Picture> reconstruction,
        FilterMemory const& filters
    ) NY_PRE(!reconstruction_ready()) NY_PRE(static_cast<bool>(reconstruction)) {
        reconstruction_ = std::move(reconstruction);
        filter_memory_ = filters;
        reconstruction_ready_.store(true, std::memory_order_release);
    }

    [[nodiscard]] bool reconstruction_ready() const {
        return reconstruction_ready_.load(std::memory_order_acquire);
    }

    [[nodiscard]] Picture const& reconstruction() const NY_PRE(reconstruction_ready()) {
        return *reconstruction_;
    }

    [[nodiscard]] FilterMemory const& filter_memory() const NY_PRE(reconstruction_ready()) {
        return filter_memory_;
    }

    [[nodiscard]] SavedMotionField const& saved_motion_field() const NY_PRE(
        reconstruction_ready()
    ) {
        return motion_field_;
    }

    // The luma pyramid of the reconstruction that motion estimation searches
    // (Codec/motion_estimation.hpp). The owner builds it before it publishes the
    // reconstruction, if the picture is a reference.
    [[nodiscard]] MotionPyramid& motion_pyramid() NY_PRE(!reconstruction_ready()) {
        return pyramid_;
    }

    [[nodiscard]] MotionPyramid const& reconstruction_pyramid() const NY_PRE(
        reconstruction_ready()
    ) {
        return pyramid_;
    }

    // The CDFs save_cdfs stores: the tile average or copy after the symbol count reset of 7.5.
    // The owner writes them before it publishes them.
    [[nodiscard]] FrameContext& cdfs() NY_PRE(!entropy_ready()) {
        return *cdfs_;
    }

    // The size of the coded picture, which the owner sets before it publishes the entropy
    // state: the rate controller reads it (Codec/rate_control.hpp).
    void set_coded_bits(int64_t bits) NY_PRE(!entropy_ready()) {
        coded_bits_ = bits;
    }

    [[nodiscard]] int64_t coded_bits() const NY_PRE(entropy_ready()) {
        return coded_bits_;
    }

    void publish_entropy() NY_PRE(!entropy_ready()) {
        entropy_ready_.store(true, std::memory_order_release);
    }

    [[nodiscard]] bool entropy_ready() const {
        return entropy_ready_.load(std::memory_order_acquire);
    }

    [[nodiscard]] FrameContext const& saved_cdfs() const NY_PRE(entropy_ready()) {
        return *cdfs_;
    }

    void recycle() {
        reconstruction_.reset();
        reconstruction_ready_.store(false, std::memory_order_relaxed);
        entropy_ready_.store(false, std::memory_order_relaxed);
        display_order = -1;
    }

    // The owner sets these before publishing its reconstruction. The frame setup
    // created in decode order cannot yet know the results of the filter searches.
    std::array<std::optional<CcsoPlaneParams>, 3> saved_ccso;
    std::array<std::optional<WienerNsFrameFilters>, 3> saved_wiener;

    int64_t display_order = -1;
    // SavedSegmentIds, published with the reconstruction. Empty without segment AQ.
    std::vector<SegmentCell> segments;
    // Shorter luma block sides on a 16x16 grid, published with the reconstruction.
    std::vector<uint8_t> partition_sides;
    SkipHistory skip_history;

  private:
    std::atomic<bool> reconstruction_ready_ = false;
    std::atomic<bool> entropy_ready_ = false;
    PoolPtr<Picture> reconstruction_;
    int64_t coded_bits_ = 0;
    SavedMotionField motion_field_;
    FilterMemory filter_memory_;
    MotionPyramid pyramid_;
    std::unique_ptr<FrameContext> cdfs_;
};

// The frame values of an inter frame that the block syntax and motion vector prediction read
// (Codec/inter_frame.hpp derives them from the headers).
struct InterFrame {
    InterFrameTools tools;
    // The projected motion field is the coding state's `motion_field`, and the banks of recent
    // vectors are mode decision's (`DecisionContexts::banks`).
    MvPredFrame prediction;
    // SkipModeFrame (skip_mode_params, 5.18.8.2): the references of a skip mode block whose
    // neighbours name no pair.
    std::array<int, 2> skip_mode_frame{0, 0};
};

// The frame-level choices of an inter frame's header that inter mode decision reads.
struct InterFrameChoice {
    // FrameMvPrecision bounds the precision of newly coded differences.
    MvPrecision mv_precision = MvPrecision::EighthPel;
    // Frame filter, used for motion search even with switchable filters. Mode decision's
    // setup chooses it once the references are reconstructed (`choose_interpolation_filter`).
    InterpFilter interpolation_filter = InterpFilter::EightTap;
    // Whether blocks may predict from two references, and code skip mode.
    bool reference_select = false;
    bool skip_mode_present = false;
    // Whether the frame projects the references' saved motion (use_ref_frame_mvs).
    bool use_ref_frame_mvs = false;
    // Chosen after the references are reconstructed. The models always use
    // the default predictor, so later headers need no saved parameters.
    std::optional<GlobalMotionParams> global_motion;
    bool allow_bawp = false;
    // primary_ref_frame: primary_ref_choose for the reference the decoder derives, or the
    // reference entropy coding found cheaper (`PrimaryAlternative`).
    uint8_t primary_ref_frame = primary_ref_choose;
    std::optional<TipFrameMode> tip = std::nullopt;
};

// A reference an inter frame may signal as primary_ref_frame in place of the derived one, with
// what set_primary_ref_frame_and_ctx then gives: the secondary reference and the CDF sources.
struct PrimaryAlternative {
    uint8_t ref = 0;
    uint8_t secondary = primary_ref_none;
    std::inplace_vector<uint8_t, 2> cdf_sources;
};

// What the picture manager sets up for a picture's frame header, in decode order: the decoder
// state the header is read with, the OrderHint, the inter frame choices, and for an inter
// frame the references the decoder derives (7.7, 7.8). The header itself follows from these,
// the plan, the quantizer and the in-loop filters (`make_frame_header`).
struct FrameSetup {
    bool screen_sequence = false;
    bool allow_intrabc = false;
    DrlReorder copy_reorder = DrlReorder::Disabled;
    int max_bvp_drl_bits = 1;
    FrameHeaderContext context;
    uint32_t order_hint = 0;
    InterFrameChoice inter;
    DerivedReferences derived;
    // The references whose saved CDFs the frame's entropy state starts from (set_primary_ref_
    // frame_and_ctx), as indexes of `PictureControl::references`: none (the default CDFs), the
    // primary reference, or the primary reference and the one blended with it.
    std::inplace_vector<uint8_t, 2> cdf_sources;
    // The primary references entropy coding compares with the derived one (the speed feature
    // `primary_ref_search`); none when the frame takes the derived one.
    std::inplace_vector<PrimaryAlternative, refs_per_frame> primary_alternatives;
};

// Per-superblock results that later stages of the same picture read.
// A node in the interleaved SDP walk. A chroma leaf in an extended
// intra region has no partition symbol.
struct SdpNode {
    PartitionBlock block;
    PartitionNeighbours neighbours;
    PartitionType partition = PartitionType::None;
    bool signal_region = false;
    bool intra_region = false;
};

struct SuperblockState {
    std::vector<SdpNode> sdp_nodes;
    // Mode decision, for entropy coding: the partition of every block of the superblock's
    // tree in the order `walk_partition` visits them, the end of block (`coded_eob`) of every
    // transform block in the order `for_each_tx_block` visits them, and the quantized
    // coefficients of those that have any, each block's coded size in raster order. Capacity
    // is reserved once, so coding a picture does not allocate.
    std::vector<PartitionType> partitions;
    std::vector<uint16_t> eobs;
    std::vector<Coeff> coefficients;
    // The transform of every luma transform block, in coding order; DCT_DCT for a block
    // without coefficients.
    std::vector<TxChoice> tx_types;
    // One angle per U block where the cross-chroma transform is allowed, including None.
    std::vector<CctxType> cctx_types;
    // The inter mode syntax of every inter block, in coding order: what motion vector
    // prediction gave the search (the differences, NewMvContext), which the tile writer does
    // not derive again.
    std::vector<InterModeSyntax> inter_modes;
    std::vector<IntrabcSyntax> copy_modes;
    // What mode decision measured: the cost of the chosen tree, its rate as the search
    // estimated it (with the entropy state the superblock started from), and its rate with the
    // entropy state adapting symbol by symbol, as the tile writer codes it, filter syntax
    // left out, and (when reported) its rate with the exact rate model. The tile writer adds
    // what it wrote, filter syntax included.
    RdCost cost = 0;
    Rate estimated_rate;
    Rate committed_rate;
    Rate exact_rate;
    Rate written_rate;
    // Skeleton only: a hash of what each stage did to this superblock.
    uint64_t digest = 0;
};

// Mode decision's state between superblocks of one picture (see Codec/mode_decision.cpp). Each
// value is written by the superblock that finishes it before any superblock reads it, so it
// needs no clearing between pictures.
struct DecisionContexts {
    explicit DecisionContexts(SequenceControl const& sequence);

    // The partition sizes (AboveMiSizes) and coefficient context bytes of each plane above
    // each 4x4 column, and left of each 4x4 row of each superblock row, as the tile writer
    // will see them when it reaches the next superblock.
    std::vector<BlockSize> above_sizes;
    std::array<std::vector<uint8_t>, 3> above_coefficients;
    std::vector<BlockSize> left_sizes;
    std::array<std::vector<uint8_t>, 3> left_coefficients;
    // Two entropy states per superblock row and tile column: the one the row's next
    // superblock searches with, and the one the next row starts from.
    std::vector<FrameContext> entropy;
    // RefMvBank and WarpBank share one decoder state per tile column and superblock row.
    // The first superblock in the row clears it. Empty when neither bank is needed.
    std::vector<MvBanks> banks;
};

// The state of a picture while it is being coded (SVT-AV1's child PictureControlSet): block
// modes, per-superblock results and, later, coefficients and entropy contexts. It is large,
// so there are few of them; the picture manager lends one to a picture when the picture
// starts, and entropy coding gives it back.
struct CodingState {
    // `cdef_frame` has the sequence's size and format, and any border.
    CodingState(SequenceControl const& sequence, Picture cdef_frame);

    void recycle();

    ModeInfoGrid mode_info;
    // At the top-left 4x4 unit of each block, only in screen sequences.
    CopyIndex copies;
    std::vector<PaletteChoice> palettes;
    [[nodiscard]] PaletteChoice const& palette_at(int row, int col) const;

    std::vector<SuperblockState> superblocks;
    // The coded data of each tile, in tile order (AV2 spec 5.20.1 tile data without the size).
    std::vector<std::vector<uint8_t>> tiles;
    // Per tile, the bytes it takes from the CDFs of each of the frame's primary alternatives.
    std::vector<std::array<uint32_t, refs_per_frame>> tile_trial_bytes;
    // The CDFs every tile starts from (set_primary_ref_frame_and_ctx and init_coeff_cdfs), and
    // the final CDFs of the tiles the frame's saved CDFs come from: the first tile (the
    // context_update_tile_id the encoder signals) or the first 1 << numLog2 tiles to average.
    std::unique_ptr<FrameContext> initial_cdfs;
    std::vector<FrameContext> tile_cdfs;
    // The in-loop filters: block facts, parameters and the buffers besides the reconstruction.
    LoopFilterState filters;
    DecisionContexts decisions;
    // The projected motion field motion vector prediction reads in an inter picture (empty
    // without use_ref_frame_mvs). It stays with the coding state, so it is allocated once.
    MotionField motion_field;
};

// One picture on its way through the pipeline (SVT-AV1's PictureParentControlSet). Exactly one
// stage holds it at a time, and only that stage writes it.
struct PictureControl {
    PictureControl(SequenceControl const& sequence, Picture source_in, int slot_in);

    // Clears everything a previous use left behind, so reuse cannot change the output.
    void recycle();

    [[nodiscard]] bool is_intra() const {
        return type == FrameType::Key;
    }

    // Index of this object in its pool. Fixed for the object's lifetime.
    int slot;

    // Input. The caller sets `force_key` for a scene cut.
    Picture source;
    int64_t display_order = -1;
    bool force_key = false;
    // The same cfl_ds_filter_index on every picture, known at first submission.
    CflFilter cfl_filter = CflFilter::Default;
    IntraEdges intra_edges{};
    // Picture decision: the scene detector's verdict (Codec/scene_detection.hpp).
    bool scene_cut = false;

    // Picture analysis: activity of each superblock.
    std::vector<uint32_t> sb_activity;
    // Picture decision measures consecutive sources before filtering or reordering.
    std::vector<uint32_t> sb_change;
    // Picture analysis: the luma pyramid of the source, whose borders it extends. Other
    // pictures' analysis reads both (Codec/tpl.hpp).
    MotionPyramid source_pyramid;
    // Picture decision: the sources of references that the analysis reads, and motion
    // estimation: what it measured (Codec/tpl.hpp).
    std::inplace_vector<SourceReference, max_tpl_references> lookahead_sources;
    TplStats tpl;
    std::array<FullpelMv, max_references> scroll{};
    // The temporal filter (Codec/temporal_filter.hpp): the neighbours of a picture it filters,
    // chosen by initial rate control, the noise level of its source, from source-based
    // operations, and the buffer the picture manager gives it to filter into.
    std::inplace_vector<SourceReference, max_filter_neighbours> filter_neighbours;
    // Picture decision, on the first picture of a mini-GOP in decode order: the first pictures
    // of that mini-GOP in display order, which depend on the picture shown before them
    // (`following.after`). They are the future neighbours of that picture's filter, which finds
    // this one in the lookahead window before the neighbours themselves arrive there.
    FollowingSources following;
    int noise_q8 = -1;
    PoolPtr<Picture> filter_buffer;

    // The first pass (Codec/first_pass.hpp): picture analysis measures the picture by itself and
    // picture decision against the picture before it in display order.
    FirstPassPicture first_pass;
    // Rate control (Codec/rate_control.hpp). For a picture the controller decides at: the
    // pictures known when it is released, in decode order from the picture itself, which
    // picture decision and initial rate control fill. Picture manager: the `--qp` base the
    // controller chose for the picture, nullopt for the configured one.
    std::vector<RatePicture> rate_horizon;
    std::optional<int> base_qp;

    // The lookahead's priors for each superblock: a quantizer index offset, which delta q
    // codes, and a lambda scale. Empty for none.
    std::vector<SuperblockCell> superblock_priors;

    // Picture decision: the plan, and the frame type and temporal layer it gives.
    int64_t decode_order = -1;
    PicturePlan plan;
    FrameType type = FrameType::Key;
    uint8_t temporal_layer = 0;
    PictureFeatures features;
    bool screen_content = false;

    // Picture manager: the quantizer (later frame headers read it, so it is chosen in decode
    // order), the frame header setup, the entries of the references in reference order, this
    // picture's own entry, and when the picture starts what it needs to be coded.
    int qindex = 0;
    FrameSetup frame;
    std::inplace_vector<PoolRef<ReferenceEntry const>, max_references> references;
    PoolRef<ReferenceEntry> reference;
    PoolPtr<CodingState> coding;
    // The reconstruction while this picture writes it.
    PoolPtr<Picture> reconstruction;

    // Mode decision configuration: the quantizer of `qindex`, the lambda factors of the
    // picture's type and layer, and the picture's decision map, null for none.
    QuantizerTables quantizer;
    LambdaFactors lambda;
    // Mode decision's multiplier for the picture: `rd_multiplier` of `qindex` times `lambda.mode`.
    // The filter searches and global motion weigh their rates with it.
    int64_t rdmult = 0;
    DecisionMap const* decision_map = nullptr;
    // Delta q (Codec/delta_q.hpp): delta_q_res when the frame codes superblock quantizers, and
    // what each superblock is coded with, its quantizer index the frame's without delta q.
    std::optional<uint8_t> delta_q_res;
    std::optional<SegmentationParams> segmentation;
    // The primary reference for the map's prediction flags.
    uint8_t segment_primary = primary_ref_none;
    std::vector<SuperblockQuantizer> superblock_quantizers;
    // The frame values of an inter picture; nullopt for an intra one.
    std::optional<InterFrame> inter;
    // Mode decision, per superblock, when the configuration collects them: the decision log
    // and the policy's answers. Packetization hands them to the sink.
    std::vector<std::vector<DecisionRecord>> decision_log;
    std::vector<std::vector<DecisionEntry>> recorded_answers;
    // Training rows per superblock, when the configuration samples any.
    std::vector<LabelRows> search_labels;
    // What mode decision and the tile writer measured of each superblock, kept from the coding
    // state when a sink takes the decisions.
    std::vector<SuperblockRates> superblock_rates;
    // The same for the coded blocks (PictureDecisions::blocks).
    std::vector<BlockModeInfo> decided_blocks;

    // Entropy coding: the picture's temporal unit, OBUs ready for the output.
    std::vector<uint8_t> temporal_unit;

    // A hash of what every stage computed and wrote, which the determinism test compares.
    uint64_t digest = 0;
};

} // namespace nyav2
