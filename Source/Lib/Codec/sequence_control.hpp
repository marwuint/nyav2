#pragma once

#include "Bitstream/obu.hpp"
#include "Bitstream/sequence_header.hpp"
#include "Codec/intra_edges.hpp"
#include "Codec/prediction_structure.hpp"
#include "Codec/rate_control.hpp"
#include "Codec/rd_cost.hpp"
#include "Codec/scene_detection.hpp"
#include "Codec/screen_content.hpp"
#include "Codec/speed_features.hpp"
#include "Common/block_size.hpp"
#include "Common/picture.hpp"
#include "Common/reproducibility.hpp"
#include "Common/restoration_type.hpp"
#include "Common/sample.hpp"
#include "Common/syntax_limits.hpp"
#include "Entropy/coeff_writer.hpp"
#include "Filter/cdef_frame.hpp"
#include "Intra/cfl.hpp"
#include "Kernel/cpu_features.hpp"
#include "Kernel/kernel_table.hpp"
#include "Quant/quantize.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <inplace_vector>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace nyav2 {

class LearnedModels;
class PartitionNets;

class CandidatePolicy;
class DecisionMapSource;
class DecisionSink;

// How CCSO filters one plane: off, with edge and band classes, or with band offsets only.
enum class CcsoMode : uint8_t {
    Off,
    Edge,
    Band,
};

// The in-loop filters, each on or off, and the fixed parameters each one runs with. Deblocking
// and CDEF have a parameter search (`Codec/filter_search.hpp`), and CCSO, restoration and GDF have
// their own, which the picture's feature levels turn on; without it, and for the other filters,
// `Codec/loop_filter` derives every picture's parameters and per-unit choices from these by a fixed
// rule. A filter that is off is off in the sequence header.
struct LoopFilterConfig {
    // By default preserve sharp edges on screen pictures with palette search.
    std::optional<bool> deblocking;
    // DfDeltaQ of luma vertical edges, luma horizontal edges, U and V, -16 to 15.
    std::array<int, 4> deblocking_delta_q{};
    // The feature level may search DfDeltaQ. Off: every picture has `deblocking_delta_q`.
    bool deblocking_search = true;
    bool cdef = true;
    // The feature level may search the CDEF parameters. Off: every picture has `cdef_damping`
    // and `cdef_strengths`.
    bool cdef_search = true;
    int cdef_damping = 3; // 3 to 6
    // The strengths cdef_idx chooses from, 1 to 8.
    std::inplace_vector<CdefStrengths, max_cdef_strengths> cdef_strengths{
        {.y_pri = 4, .y_sec = 1, .uv_pri = 2, .uv_sec = 0},
    };
    bool ccso = false;
    std::array<CcsoMode, 3> ccso_modes{CcsoMode::Edge, CcsoMode::Band, CcsoMode::Band};
    bool gdf = false;
    // gdf_per_block, where the frame codes it.
    bool gdf_per_block = false;
    int gdf_qc = 0; // gdf_pic_qc_idx, 0 to 3
    int gdf_scale = 0; // gdf_pic_scale_idx, 0 to 3
    // With no fixed choice, use the preset's restoration search.
    std::optional<bool> restoration;
    // FrameRestorationType per plane; PcWiener and Switchable are for luma only.
    std::array<RestorationType, 3> restoration_types{
        RestorationType::Switchable,
        RestorationType::WienerNonsep,
        RestorationType::WienerNonsep,
    };
    // disable_loopfilters_across_tiles.
    bool independent_tiles = false;
};

// The candidate policies the encoder has (see Codec/candidate_policy.hpp).
enum class PolicyKind : uint8_t {
    // Every legal candidate: the reference search.
    Full,
    // The preset's heuristics.
    Preset,
    // A decision map per picture, the fallback where it has no entry.
    Map,
};

// The rate model mode decision costs syntax with (see Codec/rate_model.hpp).
enum class RateModelKind : uint8_t {
    // The estimator: cost tables and the CDFs the superblock starts from.
    Estimated,
    // The real writers into a range coder: the reference, slow.
    Exact,
};

// The coefficient coding tool every frame turns on. The syntax allows one at most.
enum class CoefficientTool : uint8_t {
    None,
    // allow_parity_hiding: luma blocks with enough levels code the parity of the first one in
    // the sum of the others.
    ParityHiding,
    // allow_tcq: luma 2D transforms code trellis-coded quantization indices. Plain rounding
    // does badly with it: it needs the trellis.
    Tcq,
};

// The coefficient coding flags of the transform blocks of an intra frame.
[[nodiscard]] constexpr CoeffCodingFlags intra_coefficient_flags(CoefficientTool tool) {
    return {
        .allow_tcq = tool == CoefficientTool::Tcq,
        .allow_parity_hiding = tool == CoefficientTool::ParityHiding,
    };
}

// How mode decision chooses a transform block's levels (see Codec/rdoq.hpp).
enum class QuantizerChoice : uint8_t {
    // The speed feature `PictureFeatures::quantizer_level`.
    SpeedFeature,
    // Plain rounding.
    Rounding,
    // The whole-block search for TCQ blocks, the trellis with its fast options for the others.
    BlockSearch,
    // The trellis with its fast options.
    FastTrellis,
    // The trellis with its full options.
    Trellis,
};

// How mode decision chooses its candidates, and what it reports.
struct DecisionConfig {
    PolicyKind policy = PolicyKind::Preset;
    RateModelKind rate_model = RateModelKind::Estimated;
    CoefficientTool coefficient_tool = CoefficientTool::Tcq;
    QuantizerChoice quantizer = QuantizerChoice::SpeedFeature;
    // Predefined matrices, selected by the frame's quantizer index.
    bool qm = false;
    // Signed frame deltas in qindex units. The sequence base deltas stay zero.
    QuantDeltas offsets{};
    // Answers what a map leaves out. Full or Preset.
    PolicyKind map_fallback = PolicyKind::Preset;
    // Replaces `policy` when set: a policy the caller owns, which outlives the encoder.
    CandidatePolicy const* custom_policy = nullptr;
    // Levels of speed features set by hand in place of the preset's, applied in order.
    // NOLINTNEXTLINE(readability-redundant-member-init): designated initialisers may omit it.
    std::inplace_vector<FeatureOverride, max_feature_overrides> feature_overrides{};
    // The maps of the `map` policy, owned by the caller, and the reproducibility class of
    // whatever filled them. Without maps the `map` policy is its fallback.
    DecisionMapSource const* maps = nullptr;
    bool maps_reproducible = true;
    // Superblocks per thousand searched with the `full` policy instead, picked by a hash of
    // the seed, the picture's display order and the superblock's index. 0 to 1000.
    int full_search_per_mille = 0;
    uint64_t full_search_seed = 0;
    // Superblocks per thousand whose search also writes training rows for the decision models
    // (Codec/search_labels.hpp), picked like the full-search sample. Their partitions are each
    // searched to the end, which costs time and can change the stream.
    int label_per_mille = 0;
    // The same for intra pictures, which are few: -1 takes `label_per_mille`.
    int label_intra_per_mille = -1;
    uint64_t label_seed = 0;
    // What to collect for `sink`, which the caller owns: the decision log, and the policy's
    // answers as a decision map.
    bool log = false;
    bool record = false;
    DecisionSink* sink = nullptr;
};

// A coding tool as the preset sets it, or on or off whatever the preset.
enum class ToolSwitch : uint8_t {
    Preset,
    Off,
    On,
};

// The intra tools of `IntraToolSet`, each as the user sets it.
struct IntraToolConfig {
    ToolSwitch cfl = ToolSwitch::Preset;
    ToolSwitch mhccp = ToolSwitch::Preset;
    ToolSwitch dip = ToolSwitch::Preset;
    ToolSwitch mrls = ToolSwitch::Preset;
    ToolSwitch ist = ToolSwitch::Preset;
};

// The inter tools of `InterToolSet`, each as the user sets it.
struct InterToolConfig {
    ToolSwitch cwp = ToolSwitch::Preset;
    ToolSwitch local_warp = ToolSwitch::Preset;
    ToolSwitch warp_delta = ToolSwitch::Preset;
    ToolSwitch warp_mv = ToolSwitch::Preset;
    ToolSwitch warp_extend = ToolSwitch::Preset;
    ToolSwitch global_motion = ToolSwitch::Preset;
    ToolSwitch bawp = ToolSwitch::Preset;
    ToolSwitch wedge = ToolSwitch::Preset;
    ToolSwitch refinemv = ToolSwitch::Preset;
    ToolSwitch tip_output = ToolSwitch::Preset;
    ToolSwitch tip = ToolSwitch::Preset;
    ToolSwitch inter_intra = ToolSwitch::Preset;
    ToolSwitch switchable_filter = ToolSwitch::Preset;
    ToolSwitch mvd_sign_derive = ToolSwitch::Preset;
    ToolSwitch adaptive_mvd = ToolSwitch::Preset;
    ToolSwitch jmvd = ToolSwitch::Preset;
    ToolSwitch flex_mvres = ToolSwitch::Preset;
};

// The tools of `DerivedToolSet`, each as the user sets it.
struct DerivedToolConfig {
    ToolSwitch ref_mv_bank = ToolSwitch::Preset;
    ToolSwitch chroma_tx_types = ToolSwitch::Preset;
};

class TemporalPrefilter;

enum class AqSegments : uint8_t {
    Off,
    Auto,
    On,
};

// The tools that look at source pictures ahead of coding, and how their results are coded.
struct LookaheadConfig {
    // Code each superblock's quantizer offset (a decision map's, or the lookahead's priors) with
    // delta q. Without it the offsets are ignored.
    bool delta_q = true;
    // Spend more bits in smooth superblocks, at the same mean quantizer index.
    bool aq = false;
    // Implies AQ. Auto compares the map rate against delta q, On forces the map.
    AqSegments aq_segments = AqSegments::Off;
    // Run the temporal dependency model (Codec/tpl.hpp) when there is a lookahead: it codes the
    // pictures later pictures depend on finer than the layer table does.
    bool tpl = true;
    // With `tpl`, also spread the quantizer of each key and base-layer picture across its
    // superblocks: delta q offsets, or lambda scales without `delta_q`.
    bool tpl_superblocks = false;
    // Alternative to tpl_superblocks. Uses the built-in temporal filter's motion errors.
    bool tpl_bounded = false;
    // Filter key, base-layer and layer 1 pictures (Codec/temporal_filter.hpp) when there is a
    // lookahead, with `prefilter` in place of the encoder's filter when it is set. Owned by the
    // caller.
    bool temporal_filter = true;
    TemporalPrefilter const* prefilter = nullptr;
};

// Values in place of the tables', per class of pictures {key, layer 0, ..., layer 5}, nullopt
// for the table's value.
struct TuningConfig {
    // Quantizer index offsets from the `--qp` base (`LayerOffsets`), -128 to 127.
    PerPictureClass<std::optional<int>> qp_offsets{};
    // Lambda factors in 1/128 (`LambdaTable`), 16 to 1024.
    PerPictureClass<std::optional<int>> lambda_mode{};
    PerPictureClass<std::optional<int>> lambda_motion{};
    PerPictureClass<std::optional<int>> lambda_trellis_luma{};
    PerPictureClass<std::optional<int>> lambda_trellis_chroma{};
};

// What the user asks for. Zero means "let the encoder choose" where a comment says so.
struct EncoderConfig {
    int width = 0;
    int height = 0;
    ChromaFormat format = ChromaFormat::Yuv420;
    BitDepth bit_depth = BitDepth::Ten;
    uint32_t frame_rate_num = 30;
    uint32_t frame_rate_den = 1;
    // H.273 codes. Range and chroma position use -1 for an absent option.
    int color_primaries = 2;
    int transfer_characteristics = 2;
    int matrix_coefficients = 2;
    int color_range = -1;
    int chroma_sample_position = -1;
    int preset = 8;
    // AVM's `--qp` scale, 0 to 255.
    int qp = 160;
    // Distance between key pictures. 0: only the first picture is a key picture. 1: all intra.
    int intra_period = 0;
    // Temporal layers, 1 to 6. 0: the preset decides.
    int hierarchical_levels = 0;
    // Hierarchical mini-GOPs or low delay (see Codec/prediction_structure.hpp).
    StructureKind prediction_structure = StructureKind::RandomAccess;
    // Keys after the first are open loop keys. Random access only.
    bool open_gop = false;
    // References one picture names at most, 1 to 7.
    int max_references = 4;
    // Scene-cut detection (Codec/scene_detection.hpp), and the pictures from a key to the
    // earliest key a scene cut may place.
    SceneConfig scene{};
    int min_key_interval = 0;
    bool adaptive_mini_gop = false;
    // Rate control (Codec/rate_control.hpp): the mode, the bitrate in bits per second that
    // `Vbr` and `Cbr` target and `CappedCrf` does not exceed, and the decoder buffer.
    RateControlMode rate_control_mode = RateControlMode::Crf;
    int64_t bitrate = 0;
    BufferConfig buffer{};
    // Previous pass in display order, owned by the caller for the life of the encoder.
    std::span<PassRecord const> first_pass{}; // NOLINT(readability-redundant-member-init):
                                              // designated initializers may omit it.
    // Screen coding tools are gated by picture classification.
    ScreenContent screen_content = ScreenContent::Auto;
    bool palette = true;
    bool intrabc = false;
    std::optional<bool> fsc = std::nullopt;
    // Pictures the caller will submit, when it knows; 0 when it does not. A rate target is then
    // met over the stream instead of over a moving window.
    int64_t picture_count = 0;
    // How a frame's entropy state derives from its references' and its tiles' (the sequence
    // header's enable_avg_cdf and avg_cdf_type).
    CdfAveraging cdf_averaging = CdfAveraging::Tiles;
    // Pictures of lookahead. -1: the preset decides.
    int lookahead = -1;
    LookaheadConfig lookahead_tools{};
    // Worker threads. 0: one per hardware thread.
    int thread_count = 0;
    // 64, 128 or 256. 0: the preset decides.
    int superblock_size = 0;
    // 0 off, 1 SDP, 2 extended SDP, 3 force eligible intra regions for testing.
    int sdp = 0;
    int tile_columns = 1;
    int tile_rows = 1;
    // Highest instruction set the kernels may use: a level it includes. None: any the CPU runs.
    std::optional<CpuLevel> max_cpu_level = std::nullopt;
    LoopFilterConfig filters{};
    DecisionConfig decisions{};
    IntraToolConfig intra_tools{};
    // Empty selects cfl_ds_filter_index on the first input picture.
    std::optional<CflFilter> cfl_filter = CflFilter::Default;
    // Empty selects edge filtering and IBP together on the first input picture.
    std::optional<IntraEdges> intra_edges = IntraEdges{};
    TuningConfig tuning{};
    InterToolConfig inter_tools{};
    DerivedToolConfig derived_tools{};
    // Replace eligible inter ADST axes throughout the sequence (AV2 7.15.4).
    bool enable_inter_ddt = false;
};

// Each way a configuration can be wrong has its own value and message.
enum class ConfigError : uint8_t {
    PictureSize,
    BitDepth,
    FrameRate,
    ColorInfo,
    Preset,
    Qp,
    QuantizerOffsets,
    IntraPeriod,
    HierarchicalLevels,
    Structure,
    Lookahead,
    SceneDetection,
    RateControl,
    FirstPass,
    ThreadCount,
    SuperblockSize,
    Sdp,
    TileCount,
    LoopFilter,
    Decisions,
    SpeedFeature,
    DecisionModels,
    Tuning,
    OutOfMemory,
};

[[nodiscard]] std::string_view config_error_message(ConfigError error);

// A rectangle of superblocks. `end` values are one past the last.
struct TileRect {
    int sb_row_begin = 0;
    int sb_row_end = 0;
    int sb_col_begin = 0;
    int sb_col_end = 0;
};

// A rectangle of samples inside one plane.
struct PlaneRect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

// Everything that is fixed for the whole sequence (SVT-AV1's SequenceControlSet). Built once
// from a validated configuration and never changed, so every thread may read it.
class SequenceControl {
  public:
    [[nodiscard]] static std::expected<SequenceControl, ConfigError> create(
        EncoderConfig const& config
    );

    // Feature levels for one picture. The preset itself is not readable from here.
    [[nodiscard]] PictureFeatures picture_features(PictureTraits traits) const {
        traits.hierarchical_levels = structure.levels;
        PictureFeatures features =
            derive_picture_features(preset_, traits, intra_tools, inter_tools);
        if (filters.restoration.has_value()) {
            features.restoration_level = 0;
        }
        apply_feature_overrides(decisions.feature_overrides, traits, features);
        return features;
    }

    [[nodiscard]] int superblock_count() const {
        return sb_rows * sb_cols;
    }

    [[nodiscard]] int superblock_index(int sb_row, int sb_col) const NY_PRE(
        sb_row >= 0 && sb_row < sb_rows && sb_col >= 0 && sb_col < sb_cols
    ) {
        return (sb_row * sb_cols) + sb_col;
    }

    // The coded samples of one superblock in one plane of a picture of this sequence.
    [[nodiscard]] PlaneRect superblock_rect(int plane, int sb_row, int sb_col) const NY_PRE(
        plane >= 0 && plane < plane_count(format)
    ) NY_PRE(sb_row >= 0 && sb_row < sb_rows && sb_col >= 0 && sb_col < sb_cols);

    // Picture format.
    int width = 0;
    int height = 0;
    ChromaFormat format = ChromaFormat::Yuv420;
    BitDepth bit_depth = BitDepth::Ten;
    uint32_t frame_rate_num = 30;
    uint32_t frame_rate_den = 1;
    ContentInterpretation content{};
    // Border of every picture buffer, in luma samples.
    int border = 0;

    // Block grid. Sizes are in 4x4 mode-info units unless the name says otherwise.
    // The superblock size the sequence header signals.
    BlockSize sequence_superblock_size = BlockSize::Block128x128;

    // AV2 spec 5.18.2. The base grid is also used for analysis, before picture types
    // are known. A sequence signalling 256 has a second grid for inter pictures.
    [[nodiscard]] SequenceControl const& for_frame(bool intra) const {
        return !intra && inter_grid_ ? *inter_grid_ : *this;
    }

    BlockSize superblock_size = BlockSize::Block128x128;
    int superblock_size_mi = 0;
    int mi_rows = 0;
    int mi_cols = 0;
    int sb_rows = 0;
    int sb_cols = 0;
    std::vector<TileRect> tiles;
    // Only allocated for nonzero frame deltas. One table per superblock qindex.
    std::vector<QuantizerTables> offset_tables;

    // The in-loop filters and their fixed parameters.
    LoopFilterConfig filters{};

    // The partition types the sequence header turns on.
    int sdp = 0;
    bool ext_partitions = false;
    bool uneven_4way_partitions = false;
    // The intra and inter tools the sequence header turns on.
    IntraToolSet intra_tools{};
    std::optional<CflFilter> cfl_filter = CflFilter::Default;
    // Empty selects edge filtering and IBP together on the first input picture.
    std::optional<IntraEdges> intra_edges = IntraEdges{};
    InterToolSet inter_tools{};
    // The tools it turns on that the decoder derives.
    DerivedToolSet derived_tools{};
    bool enable_cctx = false;
    bool enable_inter_ist = false;
    bool enable_inter_ddt = false;

    // Mode decision: the policy every superblock asks, the decision models a policy may run,
    // and the configuration it came from.
    std::shared_ptr<CandidatePolicy const> policy;
    std::shared_ptr<LearnedModels const> learned_models;
    // The joint partition nets (Codec/partition_net.hpp).
    std::shared_ptr<PartitionNets const> partition_nets;
    DecisionConfig decisions{};

    // Whether the stream is a function of the input and the configuration on every machine:
    // the class of the policy, and of the maps it reads.
    [[nodiscard]] Reproducibility reproducibility() const;

    // Whether pictures of some kind ask a joint partition net (`PictureFeatures::partition_net`).
    [[nodiscard]] bool asks_partition_net() const;

    // Prediction structure, entropy state across frames and rate control.
    StructureConfig structure;
    CdfAveraging cdf_averaging = CdfAveraging::Tiles;
    ScreenContent screen_content = ScreenContent::Auto;
    bool palette = true;
    bool intrabc = false;
    bool fsc = false;
    int lookahead = 0;
    LookaheadConfig lookahead_tools{};
    SceneConfig scene{};
    RateControlConfig rate_control;
    // The lambda factors of each class of pictures (Codec/rd_cost.hpp).
    LambdaTable lambda;

    // Kernels of the instruction set chosen at start.
    KernelTable const* kernels = nullptr;

    // Threads and pool sizes. A pool size is the most objects of that kind alive at once.
    int thread_count = 1;
    // Pictures between input and packet output (SVT-AV1's parent picture control sets).
    size_t picture_count = 0;
    // Pictures between the picture manager and entropy coding (child picture control sets).
    size_t coding_state_count = 0;
    // Pictures in flight between the picture manager and the end of entropy coding, from the
    // earliest one not finished on, in decode order (see Pipeline/picture_manager.cpp).
    size_t decode_window = 0;
    // Reference entries and reconstructions. Each one alive belongs to a picture in the slots
    // before the earliest picture in flight, or to a picture of the decode window.
    size_t reconstruction_count = 0;
    size_t reference_entry_count = 0;

  private:
    SequenceControl() = default;

    Preset preset_;
    std::shared_ptr<SequenceControl const> inter_grid_;
};

} // namespace nyav2
