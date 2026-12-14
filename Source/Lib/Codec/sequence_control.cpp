#include "Codec/sequence_control.hpp"

#include "Codec/candidate_policy.hpp"
#include "Codec/decision_map.hpp"
#include "Codec/frame_quantization.hpp"
#include "Codec/learned_models.hpp"
#include "Codec/partition_net.hpp"
#include "Codec/temporal_filter.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <thread>
#include <utility>

namespace nyav2 {

namespace {

constexpr int max_picture_size = 65536;
constexpr int min_picture_size = 16;
constexpr int max_lookahead = 120;
constexpr int64_t min_bitrate = 1000;
constexpr int64_t max_bitrate = 4'000'000'000;
constexpr int max_threads = 256;
constexpr int max_tiles_per_axis = 64;
constexpr int max_coding_states = 8;
// AVM's AVM_BORDER_IN_PIXELS: a 256-sample superblock plus the interpolation margin.
constexpr int picture_border = 288;

[[nodiscard]] bool tuning_valid(TuningConfig const& tuning) {
    auto const within = [](PerPictureClass<std::optional<int>> const& row, int low, int high) {
        return std::ranges::all_of(row, [&](std::optional<int> const value) {
            return !value || (*value >= low && *value <= high);
        });
    };
    return within(tuning.qp_offsets, -128, 127)
           && within(tuning.lambda_mode, min_lambda_factor, max_lambda_factor)
           && within(tuning.lambda_motion, min_lambda_factor, max_lambda_factor)
           && within(tuning.lambda_trellis_luma, min_lambda_factor, max_lambda_factor)
           && within(tuning.lambda_trellis_chroma, min_lambda_factor, max_lambda_factor);
}

[[nodiscard]] LayerOffsets tuned_offsets(LayerOffsets offsets, TuningConfig const& tuning) {
    offsets.key = tuning.qp_offsets[0].value_or(offsets.key);
    for (size_t layer = 0; layer < offsets.layers.size(); ++layer) {
        offsets.layers[layer] = tuning.qp_offsets[layer + 1].value_or(offsets.layers[layer]);
    }
    return offsets;
}

[[nodiscard]] LambdaTable tuned_lambda(LambdaTable table, TuningConfig const& tuning) {
    auto const tune = [](LambdaTable::Row& row, PerPictureClass<std::optional<int>> const& values) {
        for (size_t i = 0; i < row.size(); ++i) {
            row[i] = static_cast<int16_t>(values[i].value_or(row[i]));
        }
    };
    tune(table.mode, tuning.lambda_mode);
    tune(table.motion, tuning.lambda_motion);
    tune(table.trellis_luma, tuning.lambda_trellis_luma);
    tune(table.trellis_chroma, tuning.lambda_trellis_chroma);
    return table;
}

[[nodiscard]] bool superblock_size_from(int samples, BlockSize& size) {
    switch (samples) {
    case 64:
        size = BlockSize::Block64x64;
        return true;
    case 128:
        size = BlockSize::Block128x128;
        return true;
    case 256:
        size = BlockSize::Block256x256;
        return true;
    default:
        return false;
    }
}

// Tiles of equal size in superblocks, the larger ones first.
[[nodiscard]] std::vector<TileRect> uniform_tiles(int sb_rows, int sb_cols, int rows, int cols) {
    std::vector<TileRect> tiles;
    tiles.reserve(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            tiles.push_back({
                .sb_row_begin = (r * sb_rows) / rows,
                .sb_row_end = ((r + 1) * sb_rows) / rows,
                .sb_col_begin = (c * sb_cols) / cols,
                .sb_col_end = ((c + 1) * sb_cols) / cols,
            });
        }
    }
    return tiles;
}

// The intra grid also serves pre-analysis and pictures whose grid is
// unchanged by the frame type.
[[nodiscard]] bool set_intra_grid(SequenceControl& seq, EncoderConfig const& config) {
    seq.superblock_size = seq.sequence_superblock_size == BlockSize::Block256x256
                              ? BlockSize::Block128x128
                              : seq.sequence_superblock_size;
    seq.superblock_size_mi = block_width_mi(seq.superblock_size);
    // The coded size is the picture size rounded up to a multiple of 8 samples.
    seq.mi_rows = ((config.height + 7) / 8) * 2;
    seq.mi_cols = ((config.width + 7) / 8) * 2;
    seq.sb_rows = (seq.mi_rows + seq.superblock_size_mi - 1) / seq.superblock_size_mi;
    seq.sb_cols = (seq.mi_cols + seq.superblock_size_mi - 1) / seq.superblock_size_mi;

    auto const tiles_ok = [](int count, int superblocks) {
        return count >= 1 && count <= std::min(superblocks, max_tiles_per_axis);
    };
    if (!tiles_ok(config.tile_rows, seq.sb_rows) || !tiles_ok(config.tile_columns, seq.sb_cols)) {
        return false;
    }
    seq.tiles = uniform_tiles(seq.sb_rows, seq.sb_cols, config.tile_rows, config.tile_columns);
    return true;
}

// Tile counts have passed the range checks on the intra grid. An
// inter picture needs at least one 256x256 superblock per tile.
[[nodiscard]] std::shared_ptr<SequenceControl const> inter_grid_256(
    SequenceControl& seq,
    EncoderConfig const& config
) {
    auto inter = std::make_shared<SequenceControl>(seq);
    inter->superblock_size = BlockSize::Block256x256;
    inter->superblock_size_mi = block_width_mi(inter->superblock_size);
    inter->sb_rows = (seq.sb_rows + 1) / 2;
    inter->sb_cols = (seq.sb_cols + 1) / 2;
    if (config.tile_rows > inter->sb_rows || config.tile_columns > inter->sb_cols) {
        return {};
    }
    inter->tiles =
        uniform_tiles(inter->sb_rows, inter->sb_cols, config.tile_rows, config.tile_columns);
    // Keep tile boundaries at the same sample on both grids. The filter
    // geometry in the pooled coding state then serves either picture type.
    for (size_t i = 0; i < seq.tiles.size(); ++i) {
        TileRect const& tile = inter->tiles[i];
        seq.tiles[i] = {
            .sb_row_begin = tile.sb_row_begin * 2,
            .sb_row_end = std::min(tile.sb_row_end * 2, seq.sb_rows),
            .sb_col_begin = tile.sb_col_begin * 2,
            .sb_col_end = std::min(tile.sb_col_end * 2, seq.sb_cols),
        };
    }
    return inter;
}

[[nodiscard]] bool cdef_secondary_valid(int secondary) {
    return (secondary >= 0 && secondary <= 2) || secondary == 4;
}

// The ranges of the syntax each parameter becomes (AV2 spec 5.18.5.2, 5.18.7.9 to 5.18.7.12).
[[nodiscard]] bool loop_filter_config_valid(LoopFilterConfig const& filters) {
    constexpr int delta_q_limit = 16; // df_par_bits is at most 5
    for (int const delta : filters.deblocking_delta_q) {
        if (delta < -delta_q_limit || delta >= delta_q_limit) {
            return false;
        }
    }
    if (filters.cdef_damping < 3 || filters.cdef_damping > 6 || filters.cdef_strengths.empty()) {
        return false;
    }
    for (CdefStrengths const& s : filters.cdef_strengths) {
        if (s.y_pri < 0 || s.y_pri > 15 || s.uv_pri < 0 || s.uv_pri > 15
            || !cdef_secondary_valid(s.y_sec) || !cdef_secondary_valid(s.uv_sec)) {
            return false;
        }
    }
    if (filters.gdf_qc < 0 || filters.gdf_qc > 3 || filters.gdf_scale < 0
        || filters.gdf_scale > 3) {
        return false;
    }
    for (size_t plane = 0; plane < 3; ++plane) {
        RestorationType const type = filters.restoration_types[plane];
        // Chroma has one tool besides RESTORE_NONE, so neither PC Wiener nor switchable.
        bool const luma_only =
            type == RestorationType::PcWiener || type == RestorationType::Switchable;
        if ((plane > 0 && luma_only) || type > RestorationType::Switchable) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] int max_chroma_position(ChromaFormat format) {
    if (format == ChromaFormat::Yuv420) {
        return 5;
    }
    return format == ChromaFormat::Yuv422 ? 1 : -1;
}

[[nodiscard]] ContentInterpretation content_interpretation(EncoderConfig const& config) {
    ContentInterpretation info;
    if (config.color_primaries != 2 || config.transfer_characteristics != 2
        || config.matrix_coefficients != 2 || config.color_range >= 0) {
        info.color = ColorDescription{
            .primaries = static_cast<uint8_t>(config.color_primaries),
            .transfer = static_cast<uint8_t>(config.transfer_characteristics),
            .matrix = static_cast<uint8_t>(config.matrix_coefficients),
            .full_range = config.color_range == 1,
        };
    }
    if (config.chroma_sample_position >= 0) {
        info.chroma_position = static_cast<uint8_t>(config.chroma_sample_position);
    }
    return info;
}

[[nodiscard]] std::expected<void, ConfigError> check_ranges(EncoderConfig const& config) {
    auto const size_ok = [](int v) {
        return v >= min_picture_size && v <= max_picture_size;
    };
    if (!size_ok(config.width) || !size_ok(config.height)) {
        return std::unexpected(ConfigError::PictureSize);
    }
    // bit_depth_idc greater than 1 is reserved (AV2 spec 6.4.1, Table 6.3).
    if (config.bit_depth != BitDepth::Eight && config.bit_depth != BitDepth::Ten) {
        return std::unexpected(ConfigError::BitDepth);
    }
    if (config.sdp < 0 || config.sdp > 3
        || (config.sdp != 0 && config.format == ChromaFormat::Yuv400)) {
        return std::unexpected(ConfigError::Sdp);
    }
    if (!std::in_range<uint8_t>(config.color_primaries)
        || !std::in_range<uint8_t>(config.transfer_characteristics)
        || !std::in_range<uint8_t>(config.matrix_coefficients) || config.color_range < -1
        || config.color_range > 1 || config.chroma_sample_position < -1
        || config.chroma_sample_position > max_chroma_position(config.format)) {
        return std::unexpected(ConfigError::ColorInfo);
    }
    if (config.frame_rate_num == 0 || config.frame_rate_den == 0) {
        return std::unexpected(ConfigError::FrameRate);
    }
    if (!is_valid(Preset{config.preset})) {
        return std::unexpected(ConfigError::Preset);
    }
    if (!valid_offsets(config.decisions.offsets, config.format)) {
        return std::unexpected(ConfigError::QuantizerOffsets);
    }
    if (config.qp < 0 || config.qp > max_qp) {
        return std::unexpected(ConfigError::Qp);
    }
    if (config.intra_period < 0) {
        return std::unexpected(ConfigError::IntraPeriod);
    }
    if (config.hierarchical_levels < 0 || config.hierarchical_levels > max_hierarchical_levels) {
        return std::unexpected(ConfigError::HierarchicalLevels);
    }
    if (config.max_references < 1 || config.max_references > max_references
        || (config.open_gop && config.prediction_structure == StructureKind::LowDelay)) {
        return std::unexpected(ConfigError::Structure);
    }
    if (config.lookahead < -1 || config.lookahead > max_lookahead) {
        return std::unexpected(ConfigError::Lookahead);
    }
    if (!is_valid(config.scene) || config.min_key_interval < 0) {
        return std::unexpected(ConfigError::SceneDetection);
    }
    bool const crf = config.rate_control_mode == RateControlMode::Crf;
    bool const cbr = config.rate_control_mode == RateControlMode::Cbr;
    if ((!crf && (config.bitrate < min_bitrate || config.bitrate > max_bitrate))
        || (cbr && config.prediction_structure != StructureKind::LowDelay)
        || (config.buffer.padding
            && (!cbr
                || int64_t{config.buffer.initial_ms} * config.frame_rate_num
                       < int64_t{1000} * config.frame_rate_den))
        || (config.buffer.max_rate != 0
            && (config.rate_control_mode != RateControlMode::Vbr
                || config.buffer.max_rate < config.bitrate || config.buffer.max_rate > max_bitrate))
        || !is_valid(config.buffer) || config.picture_count < 0) {
        return std::unexpected(ConfigError::RateControl);
    }
    if (config.thread_count < 0 || config.thread_count > max_threads) {
        return std::unexpected(ConfigError::ThreadCount);
    }
    if (!loop_filter_config_valid(config.filters)) {
        return std::unexpected(ConfigError::LoopFilter);
    }
    if (!tuning_valid(config.tuning)) {
        return std::unexpected(ConfigError::Tuning);
    }
    DecisionConfig const& decisions = config.decisions;
    if (!std::ranges::all_of(decisions.feature_overrides, valid_feature_override)) {
        return std::unexpected(ConfigError::SpeedFeature);
    }
    if (decisions.full_search_per_mille < 0 || decisions.full_search_per_mille > 1000
        || decisions.map_fallback == PolicyKind::Map) {
        return std::unexpected(ConfigError::Decisions);
    }
    return {};
}

[[nodiscard]] std::shared_ptr<CandidatePolicy const> make_policy(DecisionConfig const& config) {
    if (config.custom_policy != nullptr) {
        // Not owned: the caller keeps it alive.
        return {std::shared_ptr<void>(), config.custom_policy};
    }
    auto const plain = [](PolicyKind kind) -> std::shared_ptr<CandidatePolicy const> {
        if (kind == PolicyKind::Full) {
            return std::make_shared<FullPolicy const>();
        }
        return std::make_shared<PresetPolicy const>();
    };
    if (config.policy != PolicyKind::Map) {
        return plain(config.policy);
    }
    return std::make_shared<MapPolicy const>(
        plain(config.map_fallback),
        config.maps_reproducible ? Reproducibility::Reproducible : Reproducibility::NonReproducible
    );
}

// A tool of the sequence: the caller's choice where it made one, else the preset's.
[[nodiscard]] constexpr bool resolve(ToolSwitch choice, bool by_preset) {
    return choice == ToolSwitch::Preset ? by_preset : choice == ToolSwitch::On;
}

[[nodiscard]] IntraToolSet resolved_intra_tools(
    EncoderConfig const& config,
    IntraToolSet const& preset
) {
    return {
        // Chroma from luma needs chroma.
        .cfl = config.format != ChromaFormat::Yuv400 && resolve(config.intra_tools.cfl, preset.cfl),
        // The multi-hypothesis reference is checked against AVM in 4:2:0 only.
        .mhccp = config.format == ChromaFormat::Yuv420
                 && resolve(config.intra_tools.mhccp, preset.mhccp),
        .dip = resolve(config.intra_tools.dip, preset.dip),
        .mrls = resolve(config.intra_tools.mrls, preset.mrls),
        .ist = resolve(config.intra_tools.ist, preset.ist),
    };
}

void set_intra_tools(
    SequenceControl& seq,
    EncoderConfig const& config,
    IntraToolSet const& preset
) {
    seq.intra_tools = resolved_intra_tools(config, preset);
    seq.intra_edges = config.intra_edges;
    if (seq.format == ChromaFormat::Yuv420 || seq.format == ChromaFormat::Yuv422) {
        seq.cfl_filter = config.cfl_filter;
    }
}

[[nodiscard]] InterToolSet resolved_inter_tools(
    EncoderConfig const& config,
    InterToolSet const& preset
) {
    return {
        .cwp = resolve(config.inter_tools.cwp, preset.cwp),
        .local_warp = resolve(config.inter_tools.local_warp, preset.local_warp),
        .warp_delta = resolve(config.inter_tools.warp_delta, preset.warp_delta),
        .warp_mv = resolve(config.inter_tools.warp_mv, preset.warp_mv),
        .warp_extend = resolve(config.inter_tools.warp_extend, preset.warp_extend),
        .global_motion = resolve(config.inter_tools.global_motion, preset.global_motion),
        .bawp = resolve(config.inter_tools.bawp, preset.bawp),
        .wedge = resolve(config.inter_tools.wedge, preset.wedge),
        .refinemv = resolve(config.inter_tools.refinemv, preset.refinemv),
        .tip_output = resolve(config.inter_tools.tip_output, preset.tip_output),
        .tip = resolve(config.inter_tools.tip, preset.tip),
        .inter_intra = resolve(config.inter_tools.inter_intra, preset.inter_intra),
        .switchable_filter =
            resolve(config.inter_tools.switchable_filter, preset.switchable_filter),
        .mvd_sign_derive = resolve(config.inter_tools.mvd_sign_derive, preset.mvd_sign_derive),
        .adaptive_mvd = resolve(config.inter_tools.adaptive_mvd, preset.adaptive_mvd),
        .jmvd = resolve(config.inter_tools.jmvd, preset.jmvd),
        .flex_mvres = resolve(config.inter_tools.flex_mvres, preset.flex_mvres),
    };
}

[[nodiscard]] DerivedToolSet resolved_derived_tools(
    EncoderConfig const& config,
    DerivedToolSet const& preset
) {
    return {
        .ref_mv_bank = resolve(config.derived_tools.ref_mv_bank, preset.ref_mv_bank),
        // Chroma types need chroma.
        .chroma_tx_types = config.format != ChromaFormat::Yuv400
                           && resolve(config.derived_tools.chroma_tx_types, preset.chroma_tx_types),
    };
}

// The rate controller's settings, from the options and the sequence's structure and size.
[[nodiscard]] RateControlConfig rate_control_config(
    EncoderConfig const& config,
    SequenceControl const& seq
) {
    bool const planned = config.rate_control_mode == RateControlMode::Vbr
                         || config.rate_control_mode == RateControlMode::CappedCrf;
    return {
        .mode = config.rate_control_mode,
        .qp = config.qp,
        .offsets = tuned_offsets(layer_offsets(seq.structure), config.tuning),
        .bitrate = config.bitrate,
        .buffer = config.buffer,
        .frame_rate_num = config.frame_rate_num,
        .frame_rate_den = config.frame_rate_den,
        .picture_count = config.picture_count,
        .structure = seq.structure,
        // The controller plans a mini-GOP ahead; `Cbr` adds no delay.
        .lookahead = planned ? mini_gop_size(seq.structure) : 0,
        .first_pass_blocks = first_pass_blocks(seq.mi_cols * 4, seq.mi_rows * 4),
        .first_pass = config.first_pass,
    };
}

void set_lookahead(
    SequenceControl& seq,
    EncoderConfig const& config,
    SequenceFeatures const& features
) {
    seq.lookahead = config.lookahead >= 0 ? config.lookahead : features.lookahead;
    seq.lookahead_tools = config.lookahead_tools;
    if (seq.lookahead_tools.aq_segments != AqSegments::Off) {
        seq.lookahead_tools.aq = true;
    }
    if (!features.two_group_tpl || !seq.lookahead_tools.tpl
        || seq.rate_control.mode != RateControlMode::Crf
        || seq.structure.kind != StructureKind::RandomAccess
        || !std::cmp_equal(seq.structure.levels, features.hierarchical_levels)) {
        return;
    }
    // A base picture predicts into both the mini-GOP it closes and the one after it.
    int const group = mini_gop_size(seq.structure);
    if (config.lookahead < 0) {
        seq.lookahead = 2 * group;
    }
    // On repeated content, limit the picture boost to one mini-GOP's worth of reuse.
    if (seq.lookahead > group) {
        seq.rate_control.min_tpl_retained_q16 = 65536 / group;
    }
}

void set_transform_tools(SequenceControl& seq, EncoderConfig const& config) {
    PictureFeatures const inter = seq.picture_features({.is_intra = false});
    PictureFeatures const intra = seq.picture_features({.is_intra = true});
    seq.enable_inter_ddt = config.enable_inter_ddt;
    seq.enable_inter_ist = inter.inter_ist_level != 0;
    // The sequence must allow the symbol in both picture classes even if only one searches.
    seq.enable_cctx =
        seq.format != ChromaFormat::Yuv400 && (intra.cctx_level != 0 || inter.cctx_level != 0);
}

} // namespace

std::string_view config_error_message(ConfigError error) {
    switch (error) {
    case ConfigError::PictureSize:
        return "picture width and height must be between 16 and 65536";
    case ConfigError::BitDepth:
        return "bit depth must be 8 or 10; AV2 reserves 12";
    case ConfigError::ColorInfo:
        return "expected 8-bit colour codes, range -1..1 and a chroma position valid for the "
               "format";
    case ConfigError::FrameRate:
        return "frame rate numerator and denominator must not be zero";
    case ConfigError::Preset:
        return "preset must be between 0 and 13";
    case ConfigError::QuantizerOffsets:
        return "frame quantizer offsets must be -64 to 63, chroma offsets zero for monochrome and "
               "base deltas zero";
    case ConfigError::Qp:
        return "qp must be between 0 and 255";
    case ConfigError::IntraPeriod:
        return "intra period must not be negative";
    case ConfigError::HierarchicalLevels:
        return "hierarchical levels must be between 1 and 6, or 0 for the preset's choice";
    case ConfigError::Structure:
        return "references must be between 1 and 7, and an open GOP needs random access";
    case ConfigError::Lookahead:
        return "lookahead must be between 0 and 120, or -1 for the preset's choice";
    case ConfigError::SceneDetection:
        return "the scene cut threshold must be between 0 and 100, the horizon between 1 and 16, "
               "and the minimum key interval must not be negative";
    case ConfigError::FirstPass:
        return "two-pass VBR needs valid statistics for each picture at this resolution and depth";
    case ConfigError::RateControl:
        return "bitrates must be between 1 kbps and 4 Gbps, a VBR maximum must be at least "
               "the target, cbr needs the low "
               "delay structure, and the buffer levels must be between 20 ms and its size, "
               "which is at most 10000 ms. Padded CBR needs at least one frame of initial buffer";
    case ConfigError::ThreadCount:
        return "thread count must be between 1 and 256, or 0 for one per hardware thread";
    case ConfigError::Sdp:
        return "sdp requires chroma and a level from 0 to 3";
    case ConfigError::SuperblockSize:
        return "superblock size must be 64, 128 or 256, or 0 for the preset's choice";
    case ConfigError::TileCount:
        return "tile rows and columns must be at least 1 and at most the superblock count";
    case ConfigError::LoopFilter:
        return "an in-loop filter parameter is out of range (see --help)";
    case ConfigError::Decisions:
        return "full search per mille must be between 0 and 1000, and the map fallback must be "
               "full or preset";
    case ConfigError::SpeedFeature:
        return "invalid speed feature, picture class or level (see --help)";
    case ConfigError::DecisionModels:
        return "an embedded decision model does not load";
    case ConfigError::Tuning:
        return "a layer qp offset must be between -128 and 127 and a lambda factor between 16 "
               "and 1024";
    case ConfigError::OutOfMemory:
        break;
    }
    return "out of memory";
}

std::expected<SequenceControl, ConfigError> SequenceControl::create(EncoderConfig const& config) {
    if (auto const checked = check_ranges(config); !checked) {
        return std::unexpected(checked.error());
    }
    SequenceControl seq;
    seq.preset_ = Preset{config.preset};
    SequenceFeatures const features = derive_sequence_features(seq.preset_);

    seq.width = config.width;
    seq.height = config.height;
    seq.format = config.format;
    seq.bit_depth = config.bit_depth;
    seq.frame_rate_num = config.frame_rate_num;
    seq.frame_rate_den = config.frame_rate_den;
    seq.content = content_interpretation(config);
    seq.border = picture_border;
    seq.filters = config.filters;
    seq.sdp = config.sdp;
    seq.ext_partitions = features.ext_partitions;
    seq.uneven_4way_partitions = features.ext_partitions && features.uneven_4way_partitions;
    set_intra_tools(seq, config, features.intra_tools);
    seq.inter_tools = resolved_inter_tools(config, features.inter_tools);
    seq.derived_tools = resolved_derived_tools(config, features.derived_tools);
    seq.policy = make_policy(config.decisions);
    auto models = LearnedModels::load();
    if (!models) {
        return std::unexpected(ConfigError::DecisionModels);
    }
    seq.learned_models = std::make_shared<LearnedModels const>(std::move(*models));
    auto nets = PartitionNets::load();
    if (!nets) {
        return std::unexpected(ConfigError::DecisionModels);
    }
    seq.partition_nets = std::make_shared<PartitionNets const>(std::move(*nets));
    seq.decisions = config.decisions;
    set_transform_tools(seq, config);
    build_offset_tables(seq);

    // Keep 256 opt-in for streams with inter pictures.
    bool const all_intra = config.intra_period == 1;
    int sb_samples = config.superblock_size;
    if (sb_samples == 0) {
        sb_samples = !all_intra && features.superblock_size == 256 ? 128 : features.superblock_size;
    }
    if (!superblock_size_from(sb_samples, seq.sequence_superblock_size)) {
        return std::unexpected(ConfigError::SuperblockSize);
    }
    if (!set_intra_grid(seq, config)) {
        return std::unexpected(ConfigError::TileCount);
    }

    int levels = features.hierarchical_levels;
    if (config.intra_period == 1) {
        levels = 1;
    } else if (config.hierarchical_levels != 0) {
        levels = config.hierarchical_levels;
    }
    seq.structure = {
        .kind = config.prediction_structure,
        .levels = levels,
        .key_interval = config.intra_period,
        .open_gop = config.open_gop,
        .max_references = config.max_references,
        .min_key_interval = config.min_key_interval,
        .adaptive_mini_gop = config.adaptive_mini_gop,
    };
    seq.scene = config.scene;
    seq.scene.enabled = config.scene.enabled && !all_intra;
    // The adjacent pair still supplies the first pass, even with detection off.
    // Saved records provide the full following window without holding more inputs.
    if (!seq.scene.enabled || seq.scene.threshold == 0 || !config.first_pass.empty()
        || seq.structure.kind == StructureKind::LowDelay) {
        seq.scene.horizon = 1;
    }
    seq.cdf_averaging = config.cdf_averaging;
    seq.screen_content = config.screen_content;
    seq.palette = config.palette;
    seq.intrabc = config.intrabc;
    seq.fsc = config.fsc.value_or(features.screen_fsc);
    seq.rate_control = rate_control_config(config, seq);
    set_lookahead(seq, config, features);
    seq.lambda = tuned_lambda({}, config.tuning);
    if (!valid_first_pass(seq.rate_control, seq.bit_depth)) {
        return std::unexpected(ConfigError::FirstPass);
    }
    seq.kernels = &select_kernel_table(config.max_cpu_level);

    // Every hardware thread, SMT siblings included: they run the same instructions at lower
    // speed. Past 8 threads a thread adds only its own workspaces, including a pooled
    // mode-decision scratch.
    int const hardware = static_cast<int>(std::max(1U, std::thread::hardware_concurrency()));
    seq.thread_count = config.thread_count != 0 ? config.thread_count : hardware;

    // The picture decision holds a mini-GOP and the lookahead holds its window before either
    // lets a picture go on, so the input pool must be larger than both together.
    seq.coding_state_count =
        static_cast<size_t>(std::clamp(seq.thread_count, 2, max_coding_states));
    // Picture decision also holds the live first-pass window before planning.
    seq.picture_count =
        static_cast<size_t>(
            mini_gop_size(seq.structure) + std::max(seq.lookahead, seq.rate_control.lookahead)
            + seq.scene.horizon
        )
        + (2 * seq.coding_state_count);
    // Room for every coding state to be busy while the earliest picture in flight waits for
    // its references, and as many again to start when it finishes.
    seq.decode_window = 2 * seq.coding_state_count;
    seq.reconstruction_count = static_cast<size_t>(reference_slot_count) + seq.decode_window;
    seq.reference_entry_count = seq.reconstruction_count;
    if (!all_intra && sb_samples == 256) {
        seq.inter_grid_ = inter_grid_256(seq, config);
        if (!seq.inter_grid_) {
            return std::unexpected(ConfigError::TileCount);
        }
    }
    return seq;
}

Reproducibility SequenceControl::reproducibility() const {
    TemporalPrefilter const* const prefilter = lookahead_tools.prefilter;
    if (prefilter != nullptr && temporal_filter_enabled(*this)
        && prefilter->reproducibility() == Reproducibility::NonReproducible) {
        return Reproducibility::NonReproducible;
    }
    // A net is float inference.
    if (asks_partition_net()) {
        return Reproducibility::NonReproducible;
    }
    return policy->reproducibility();
}

bool SequenceControl::asks_partition_net() const {
    // The kinds of pictures a level can be set for (`FeaturePictures`).
    constexpr std::array kinds{
        PictureTraits{.is_intra = true},
        PictureTraits{.is_intra = false},
        PictureTraits{.is_intra = false, .temporal_layer = 2},
    };
    return std::ranges::any_of(kinds, [this](PictureTraits const& traits) {
        PictureFeatures const features = picture_features(traits);
        return features.partition_model != 0 && features.partition_net != 0;
    });
}

PlaneRect SequenceControl::superblock_rect(int plane, int sb_row, int sb_col) const {
    int const ss_x = plane == 0 ? 0 : subsampling_x(format);
    int const ss_y = plane == 0 ? 0 : subsampling_y(format);
    // A subsampling shift is 0 or 1, and every value here is a multiple of 8.
    int const sb_width = (superblock_size_mi * 4) / (1 + ss_x);
    int const sb_height = (superblock_size_mi * 4) / (1 + ss_y);
    int const coded_width = (mi_cols * 4) / (1 + ss_x);
    int const coded_height = (mi_rows * 4) / (1 + ss_y);
    int const x = sb_col * sb_width;
    int const y = sb_row * sb_height;
    return {
        .x = x,
        .y = y,
        .width = std::min(sb_width, coded_width - x),
        .height = std::min(sb_height, coded_height - y),
    };
}

} // namespace nyav2
