#include "encode_file.hpp"

#include "Codec/candidate_policy.hpp"
#include "Codec/decision_log.hpp"
#include "Codec/decision_map.hpp"
#include "Codec/first_pass.hpp"
#include "Pipeline/encoder.hpp"
#include "ivf_writer.hpp"
#include "reconstruction_writer.hpp"
#include "y4m_reader.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <print>
#include <ranges>
#include <string_view>
#include <system_error>
#include <utility>

namespace nyav2 {

namespace {

struct IntOption {
    std::string_view name;
    int EncoderConfig::* field;
    std::string_view help;
};

constexpr std::array int_options{
    IntOption{
        .name = "--color-primaries",
        .field = &EncoderConfig::color_primaries,
        .help = "H.273 colour primaries, 2 unspecified",
    },
    IntOption{
        .name = "--transfer-characteristics",
        .field = &EncoderConfig::transfer_characteristics,
        .help = "H.273 transfer characteristics, 2 unspecified",
    },
    IntOption{
        .name = "--matrix-coefficients",
        .field = &EncoderConfig::matrix_coefficients,
        .help = "H.273 matrix coefficients, 2 unspecified",
    },
    IntOption{
        .name = "--color-range",
        .field = &EncoderConfig::color_range,
        .help = "sample range, 0 limited, 1 full, -1 unspecified",
    },
    IntOption{
        .name = "--chroma-sample-position",
        .field = &EncoderConfig::chroma_sample_position,
        .help = "H.273 chroma position, 0 left, 1 centre, 2 to 5 for 4:2:0 only, -1 unspecified",
    },
    IntOption{
        .name = "--preset",
        .field = &EncoderConfig::preset,
        .help = "speed preset, 0 (slow) to 13",
    },
    IntOption{
        .name = "--qp",
        .field = &EncoderConfig::qp,
        .help = "quality, 0 (best) to 255",
    },
    IntOption{
        .name = "--threads",
        .field = &EncoderConfig::thread_count,
        .help = "worker threads, 0 for one per hardware thread",
    },
    IntOption{
        .name = "--keyint",
        .field = &EncoderConfig::intra_period,
        .help = "pictures between periodic keys, 0 disables the interval (default), 1 all intra. "
                "--scd and --force-key can also place keys",
    },
    IntOption{
        .name = "--hierarchical-levels",
        .field = &EncoderConfig::hierarchical_levels,
        .help = "temporal layers, 1 to 6, 0 for the preset's choice",
    },
    IntOption{
        .name = "--refs",
        .field = &EncoderConfig::max_references,
        .help = "references a picture names at most, 1 to 7 (default 4)",
    },
    IntOption{
        .name = "--lookahead",
        .field = &EncoderConfig::lookahead,
        .help = "pictures of lookahead, -1 for the preset's choice",
    },
    IntOption{
        .name = "--sb-size",
        .field = &EncoderConfig::superblock_size,
        .help = "superblock size: 64, 128 or 256, 0 for the preset's choice",
    },
    IntOption{
        .name = "--sdp",
        .field = &EncoderConfig::sdp,
        .help = "separate chroma tree: 0 off, 1 intra frames, 2 also intra regions of inter "
                "frames, 3 force eligible regions",
    },
    IntOption{
        .name = "--tile-columns",
        .field = &EncoderConfig::tile_columns,
        .help = "tile columns",
    },
    IntOption{
        .name = "--tile-rows",
        .field = &EncoderConfig::tile_rows,
        .help = "tile rows",
    },
};

template<typename T>
[[nodiscard]] bool parse_number(std::string_view text, T& value) {
    auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return error == std::errc{} && end == text.data() + text.size();
}

[[nodiscard]] bool parse_switch(std::string_view text, bool& value) {
    int number = 0;
    if (!parse_number(text, number) || (number != 0 && number != 1)) {
        return false;
    }
    value = number == 1;
    return true;
}

// Fails on an empty part.
template<typename Parse>
[[nodiscard]] bool parse_list(std::string_view text, char separator, Parse parse) {
    return std::ranges::all_of(std::views::split(text, separator), [&](auto const part) {
        std::string_view const item(part.begin(), part.end());
        return !item.empty() && parse(item);
    });
}

// Exactly N entries.
template<typename T, size_t N, typename Parse>
[[nodiscard]] bool parse_fields(
    std::string_view text,
    char separator,
    std::array<T, N> const& fields,
    Parse parse
) {
    size_t count = 0;
    bool const parsed = parse_list(text, separator, [&](std::string_view item) {
        if (count == N) {
            return false;
        }
        T const& field = fields[count];
        ++count;
        return parse(item, field);
    });
    return parsed && count == N;
}

// Exactly N comma-separated entries.
template<typename T, size_t N, typename Parse>
[[nodiscard]] bool parse_array(std::string_view text, std::array<T, N>& values, Parse parse) {
    std::array<T*, N> fields{};
    std::ranges::transform(values, fields.begin(), [](T& value) {
        return &value;
    });
    return parse_fields(text, ',', fields, [&](std::string_view item, T* value) {
        return parse(item, *value);
    });
}

template<typename T, size_t N>
[[nodiscard]] bool parse_name(
    std::string_view text,
    std::array<std::pair<std::string_view, T>, N> const& names,
    T& value
) {
    auto const found = std::ranges::find(names, text, &std::pair<std::string_view, T>::first);
    if (found == names.end()) {
        return false;
    }
    value = found->second;
    return true;
}

[[nodiscard]] bool parse_ccso_mode(std::string_view text, CcsoMode& mode) {
    constexpr auto names = std::to_array<std::pair<std::string_view, CcsoMode>>({
        {"off", CcsoMode::Off},
        {"edge", CcsoMode::Edge},
        {"band", CcsoMode::Band},
    });
    return parse_name(text, names, mode);
}

[[nodiscard]] bool parse_restoration_type(std::string_view text, RestorationType& type) {
    constexpr auto names = std::to_array<std::pair<std::string_view, RestorationType>>({
        {"none", RestorationType::None},
        {"pc-wiener", RestorationType::PcWiener},
        {"wiener", RestorationType::WienerNonsep},
        {"switchable", RestorationType::Switchable},
    });
    return parse_name(text, names, type);
}

// "yp.ys.up.us": luma primary and secondary, chroma primary and secondary.
[[nodiscard]] bool parse_cdef_strengths(std::string_view text, CdefStrengths& strengths) {
    std::array<int*, 4> const fields{
        &strengths.y_pri,
        &strengths.y_sec,
        &strengths.uv_pri,
        &strengths.uv_sec,
    };
    return parse_fields(text, '.', fields, [](std::string_view item, int* field) {
        return parse_number(item, *field);
    });
}

// Ranges are checked when the encoder is created.
struct FilterOption {
    std::string_view name;
    std::string_view value;
    bool (*parse)(std::string_view, LoopFilterConfig&);
    std::string_view help;
};

constexpr std::array filter_options{
    FilterOption{
        .name = "--deblock",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, LoopFilterConfig& config) {
                return parse_switch(text, config.deblocking.emplace());
            },
        .help =
            "deblocking filter (default off for screen pictures with palette search, on otherwise)",
    },
    FilterOption{
        .name = "--deblock-delta-q",
        .value = "<a,b,c,d>",
        .parse =
            [](std::string_view text, LoopFilterConfig& config) {
                config.deblocking_search = false;
                return parse_array(
                    text,
                    config.deblocking_delta_q,
                    [](std::string_view item, int& v) {
                        return parse_number(item, v);
                    }
                );
            },
        .help = "deblocking DfDeltaQ: luma vertical, luma horizontal, U, V; -16 to 15. "
                "Turns the preset's search of them off",
    },
    FilterOption{
        .name = "--cdef",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, LoopFilterConfig& config) {
                return parse_switch(text, config.cdef);
            },
        .help = "CDEF (default 1)",
    },
    FilterOption{
        .name = "--cdef-damping",
        .value = "<n>",
        .parse =
            [](std::string_view text, LoopFilterConfig& config) {
                config.cdef_search = false;
                return parse_number(text, config.cdef_damping);
            },
        .help = "CDEF damping, 3 to 6. Turns the preset's search of the CDEF parameters off",
    },
    FilterOption{
        .name = "--cdef-strengths",
        .value = "<yp.ys.up.us,...>",
        .parse =
            [](std::string_view text, LoopFilterConfig& config) {
                config.cdef_strengths.clear();
                config.cdef_search = false;
                return parse_list(text, ',', [&](std::string_view item) {
                    CdefStrengths strengths;
                    if (std::cmp_equal(config.cdef_strengths.size(), max_cdef_strengths)
                        || !parse_cdef_strengths(item, strengths)) {
                        return false;
                    }
                    config.cdef_strengths.push_back(strengths);
                    return true;
                });
            },
        .help = "1 to 8 CDEF strengths, luma and chroma primary (0 to 15) and secondary (0, 1, "
                "2, 4); the 64x64 units take them in turn. Turns the preset's search off",
    },
    FilterOption{
        .name = "--ccso",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, LoopFilterConfig& config) {
                return parse_switch(text, config.ccso);
            },
        .help = "CCSO (default 0)",
    },
    FilterOption{
        .name = "--ccso-modes",
        .value = "<m,m,m>",
        .parse =
            [](std::string_view text, LoopFilterConfig& config) {
                return parse_array(text, config.ccso_modes, parse_ccso_mode);
            },
        .help = "CCSO of Y, U and V: off, edge or band",
    },
    FilterOption{
        .name = "--gdf",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, LoopFilterConfig& config) {
                return parse_switch(text, config.gdf);
            },
        .help = "GDF (default 0)",
    },
    FilterOption{
        .name = "--gdf-per-block",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, LoopFilterConfig& config) {
                return parse_switch(text, config.gdf_per_block);
            },
        .help = "GDF on every other block instead of the whole picture",
    },
    FilterOption{
        .name = "--gdf-qc",
        .value = "<n>",
        .parse =
            [](std::string_view text, LoopFilterConfig& config) {
                return parse_number(text, config.gdf_qc);
            },
        .help = "GDF gdf_pic_qc_idx, 0 to 3",
    },
    FilterOption{
        .name = "--gdf-scale",
        .value = "<n>",
        .parse =
            [](std::string_view text, LoopFilterConfig& config) {
                return parse_number(text, config.gdf_scale);
            },
        .help = "GDF gdf_pic_scale_idx, 0 to 3",
    },
    FilterOption{
        .name = "--lr",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, LoopFilterConfig& config) {
                return parse_switch(text, config.restoration.emplace());
            },
        .help = "fixed loop restoration on or off (default from preset)",
    },
    FilterOption{
        .name = "--lr-types",
        .value = "<t,t,t>",
        .parse =
            [](std::string_view text, LoopFilterConfig& config) {
                return parse_array(text, config.restoration_types, parse_restoration_type);
            },
        .help = "loop restoration of Y, U and V: none, pc-wiener (Y), wiener or switchable (Y)",
    },
    FilterOption{
        .name = "--independent-tiles",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, LoopFilterConfig& config) {
                return parse_switch(text, config.independent_tiles);
            },
        .help = "in-loop filters do not cross tile edges (default 0)",
    },
};

[[nodiscard]] bool parse_policy(std::string_view text, PolicyKind& policy) {
    constexpr std::array<std::pair<std::string_view, PolicyKind>, 3> names{
        {
            {"full", PolicyKind::Full},
            {"preset", PolicyKind::Preset},
            {"map", PolicyKind::Map},
        },
    };
    auto const* const it =
        std::ranges::find(names, text, &std::pair<std::string_view, PolicyKind>::first);
    if (it == names.end()) {
        return false;
    }
    policy = it->second;
    return true;
}

constexpr std::array<std::pair<std::string_view, RateModelKind>, 2> rate_models{
    {
        {"estimated", RateModelKind::Estimated},
        {"exact", RateModelKind::Exact},
    },
};

constexpr std::array<std::pair<std::string_view, CoefficientTool>, 3> coefficient_tools{
    {
        {"none", CoefficientTool::None},
        {"parity-hiding", CoefficientTool::ParityHiding},
        {"tcq", CoefficientTool::Tcq},
    },
};

constexpr std::array<std::pair<std::string_view, QuantizerChoice>, 5> quantizer_choices{
    {
        {"preset", QuantizerChoice::SpeedFeature},
        {"rounding", QuantizerChoice::Rounding},
        {"block-search", QuantizerChoice::BlockSearch},
        {"fast-trellis", QuantizerChoice::FastTrellis},
        {"trellis", QuantizerChoice::Trellis},
    },
};

struct StructureOption {
    std::string_view name;
    std::string_view value;
    bool (*parse)(std::string_view, EncoderConfig&);
    std::string_view help;
};

constexpr std::array structure_options{
    StructureOption{
        .name = "--intra-edges",
        .value = "<both|ibp|filter|none|auto>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                constexpr auto names =
                    std::to_array<std::pair<std::string_view, std::optional<IntraEdges>>>({
                        {"both", IntraEdges{}},
                        {"ibp", IntraEdges{.filter = false}},
                        {"filter", IntraEdges{.ibp = false}},
                        {"none", IntraEdges{.ibp = false, .filter = false}},
                        {"auto", std::nullopt},
                    });
                return parse_name(text, names, config.intra_edges);
            },
        .help = "intra bi-prediction and edge filtering, both on by default, auto from the first "
                "input picture",
    },
    StructureOption{
        .name = "--cfl-filter",
        .value = "<0|1|2|auto>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                if (text == "auto") {
                    config.cfl_filter.reset();
                    return true;
                }
                int index = 0;
                if (!parse_number(text, index) || index < 0 || index > 2) {
                    return false;
                }
                config.cfl_filter = cfl_filter_from_index(index);
                return true;
            },
        .help = "sequence CfL downsampling filter, 0 box (default), 1 horizontal 1-2-1, "
                "2 colocated, auto from the first input picture",
    },
    StructureOption{
        .name = "--pred-structure",
        .value = "<ra|ld>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                constexpr auto names = std::to_array<std::pair<std::string_view, StructureKind>>({
                    {"ra", StructureKind::RandomAccess},
                    {"ld", StructureKind::LowDelay},
                });
                return parse_name(text, names, config.prediction_structure);
            },
        .help = "random access (hierarchical mini-GOPs, default) or low delay",
    },
    StructureOption{
        .name = "--open-gop",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                return parse_switch(text, config.open_gop);
            },
        .help = "keys after the first are open loop keys (default 0); random access only",
    },
    StructureOption{
        .name = "--cdf-averaging",
        .value = "<off|frames|tiles>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                constexpr auto names = std::to_array<std::pair<std::string_view, CdfAveraging>>({
                    {"off", CdfAveraging::Off},
                    {"frames", CdfAveraging::Frames},
                    {"tiles", CdfAveraging::Tiles},
                });
                return parse_name(text, names, config.cdf_averaging);
            },
        .help = "saved CDFs: of the first tile, blended with a second reference's, or the "
                "average of the tiles (default)",
    },
    StructureOption{
        .name = "--screen-content",
        .value = "<off|auto|force>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                constexpr auto names = std::to_array<std::pair<std::string_view, ScreenContent>>({
                    {"off", ScreenContent::Off},
                    {"auto", ScreenContent::Auto},
                    {"force", ScreenContent::Force},
                });
                return parse_name(text, names, config.screen_content);
            },
        .help = "screen tools, auto (default) detects per picture in sequences starting "
                "with screen content, force enables every picture",
    },
    StructureOption{
        .name = "--palette",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                return parse_switch(text, config.palette);
            },
        .help = "search luma palettes on screen pictures (default 1, requires --screen-content)",
    },
    StructureOption{
        .name = "--intrabc",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                return parse_switch(text, config.intrabc);
            },
        .help = "block copy on screen key pictures (default 0, needs --screen-content and "
                "--sb-size 64 or 128)",
    },
    StructureOption{
        .name = "--fsc",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                return parse_switch(text, config.fsc.emplace());
            },
        .help = "forward skip coding of luma IDTX in screen sequences (on by default)",
    },
    StructureOption{
        .name = "--inter-ddt",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                return parse_switch(text, config.enable_inter_ddt);
            },
        .help = "use data-driven transforms for inter ADST axes of length 8 or 16 (default 0)",
    },
    StructureOption{
        .name = "--delta-q",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                return parse_switch(text, config.lookahead_tools.delta_q);
            },
        .help = "code each superblock's quantizer offset with delta q (default 1)",
    },
    StructureOption{
        .name = "--aq",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                return parse_switch(text, config.lookahead_tools.aq);
            },
        .help = "adapt delta q to local luma variance (default 0)",
    },
    StructureOption{
        .name = "--tpl-bounded",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                return parse_switch(text, config.lookahead_tools.tpl_bounded);
            },
        .help = "damp TPL superblock offsets and limit them by filter error (default 0, needs "
                "--tpl 1, --delta-q 1 and positive --lookahead)",
    },
    StructureOption{
        .name = "--aq-segments",
        .value = "<off|auto|on>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                constexpr auto names = std::to_array<std::pair<std::string_view, AqSegments>>({
                    {"off", AqSegments::Off},
                    {"auto", AqSegments::Auto},
                    {"on", AqSegments::On},
                });
                return parse_name(text, names, config.lookahead_tools.aq_segments);
            },
        .help = "variance AQ by segment, automatically when cheaper than delta q or forced "
                "(default off)",
    },
    StructureOption{
        .name = "--chroma-q",
        .value = "<n>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                int value = 0;
                if (!parse_number(text, value)) {
                    return false;
                }
                auto& d = config.decisions.offsets;
                d.u_dc = d.u_ac = d.v_dc = d.v_ac = value;
                return true;
            },
        .help = "U and V DC and AC qindex offset, -64 to 63 (default 0)",
    },
    StructureOption{
        .name = "--q-deltas",
        .value = "<y,ud,ua,vd,va>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                std::array<int, 5> values{};
                if (!parse_array(text, values, parse_number<int>)) {
                    return false;
                }
                config.decisions.offsets = {
                    .y_dc = values[0],
                    .u_dc = values[1],
                    .u_ac = values[2],
                    .v_dc = values[3],
                    .v_ac = values[4],
                };
                return true;
            },
        .help = "Y DC, U DC, U AC, V DC and V AC qindex offsets, -64 to 63 (default 0)",
    },
    StructureOption{
        .name = "--qm",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                return parse_switch(text, config.decisions.qm);
            },
        .help = "use predefined quantization matrices (default 0)",
    },
    StructureOption{
        .name = "--tpl",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                return parse_switch(text, config.lookahead_tools.tpl);
            },
        .help = "run the temporal dependency model over the lookahead (default 1)",
    },
    StructureOption{
        .name = "--tpl-sb",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                return parse_switch(text, config.lookahead_tools.tpl_superblocks);
            },
        .help = "with --tpl 1, also give each superblock of a key or base-layer picture its own "
                "quantizer or lambda (default 0)",
    },
    StructureOption{
        .name = "--tf",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, EncoderConfig& config) {
                return parse_switch(text, config.lookahead_tools.temporal_filter);
            },
        .help = "filter key, base-layer and layer 1 pictures with their neighbours (default 1)",
    },
};

// A list for the classes of pictures, key first and then the layers from 0: each entry a number
// or empty for the table's value, and classes past the list's end keep the table's.
[[nodiscard]] bool parse_per_class(
    std::string_view text,
    PerPictureClass<std::optional<int>>& row
) {
    size_t count = 0;
    return std::ranges::all_of(std::views::split(text, ','), [&](auto const part) {
        std::string_view const item(part.begin(), part.end());
        if (count == row.size()) {
            return false;
        }
        std::optional<int>& value = row[count];
        ++count;
        return item.empty() || parse_number(item, value.emplace());
    });
}

struct TuningOption {
    std::string_view name;
    PerPictureClass<std::optional<int>> TuningConfig::* field;
    std::string_view help;
};

constexpr std::array tuning_options{
    TuningOption{
        .name = "--layer-qp-offsets",
        .field = &TuningConfig::qp_offsets,
        .help = "quantizer index offsets from --qp, -128 to 127",
    },
    TuningOption{
        .name = "--lambda-mode",
        .field = &TuningConfig::lambda_mode,
        .help = "mode decision's lambda in 1/128 of the quantizer's, 16 to 1024",
    },
    TuningOption{
        .name = "--lambda-motion",
        .field = &TuningConfig::lambda_motion,
        .help = "the motion search's lambda in 1/128 of mode decision's",
    },
    TuningOption{
        .name = "--lambda-trellis-luma",
        .field = &TuningConfig::lambda_trellis_luma,
        .help = "the trellis's lambda for luma in 1/128 of mode decision's",
    },
    TuningOption{
        .name = "--lambda-trellis-chroma",
        .field = &TuningConfig::lambda_trellis_chroma,
        .help = "the trellis's lambda for chroma in 1/128 of mode decision's",
    },
};

// A coding tool's switch: on or off whatever the preset; the preset decides without it.
struct ToolOption {
    std::string_view name;
    ToolSwitch& (*field)(EncoderConfig&);
    std::string_view help;
};

constexpr std::array tool_options{
    ToolOption{
        .name = "--cfl",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.intra_tools.cfl;
        },
        .help = "chroma from luma (enable_cfl_intra)",
    },
    ToolOption{
        .name = "--mhccp",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.intra_tools.mhccp;
        },
        .help = "multi-hypothesis chroma from luma, 4:2:0 only (enable_mhccp)",
    },
    ToolOption{
        .name = "--dip",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.intra_tools.dip;
        },
        .help = "data-driven luma prediction (enable_dip)",
    },
    ToolOption{
        .name = "--mrls",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.intra_tools.mrls;
        },
        .help = "reference lines for directional luma modes (enable_mrls)",
    },
    ToolOption{
        .name = "--ist",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.intra_tools.ist;
        },
        .help = "secondary transforms of intra luma blocks (enable_intra_ist)",
    },
    ToolOption{
        .name = "--cwp",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.inter_tools.cwp;
        },
        .help = "compound weights other than the plain average (enable_cwp)",
    },
    ToolOption{
        .name = "--local-warp",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.inter_tools.local_warp;
        },
        .help = "fit a local warp to neighbouring vectors",
    },
    ToolOption{
        .name = "--warp-delta",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.inter_tools.warp_delta;
        },
        .help = "refine warp parameters with a gradient solve",
    },
    ToolOption{
        .name = "--warp-mv",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.inter_tools.warp_mv;
        },
        .help = "predict directly from the warp reference list",
    },
    ToolOption{
        .name = "--warp-extend",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.inter_tools.warp_extend;
        },
        .help = "extend a neighbouring model across a block edge",
    },
    ToolOption{
        .name = "--global-motion",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.inter_tools.global_motion;
        },
        .help = "estimate reference rotation, zoom and affine motion",
    },
    ToolOption{
        .name = "--bawp",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.inter_tools.bawp;
        },
        .help = "adapt block weights on pictures with brightness changes",
    },
    ToolOption{
        .name = "--wedge",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.inter_tools.wedge;
        },
        .help = "compounds blended along a wedge (enable_masked_compound)",
    },
    ToolOption{
        .name = "--refinemv",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.inter_tools.refinemv;
        },
        .help = "compound vectors refined by the decoder (enable_refinemv)",
    },
    ToolOption{
        .name = "--tip-output",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.inter_tools.tip_output;
        },
        .help = "allow header-only TIP output with --tip 1",
    },
    ToolOption{
        .name = "--tip",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.inter_tools.tip;
        },
        .help = "temporal interpolated prediction with past and future references, width and "
                "height multiples of 16",
    },
    ToolOption{
        .name = "--inter-intra",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.inter_tools.inter_intra;
        },
        .help = "blend inter prediction with an intra predictor using smooth masks or wedges",
    },
    ToolOption{
        .name = "--switchable-filter",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.inter_tools.switchable_filter;
        },
        .help = "choose the interpolation filter per block",
    },
    ToolOption{
        .name = "--mvd-sign-derive",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.inter_tools.mvd_sign_derive;
        },
        .help = "derive the final sign for coarse motion vector differences",
    },
    ToolOption{
        .name = "--adaptive-mvd",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.inter_tools.adaptive_mvd;
        },
        .help = "adaptive motion vector differences (enable_adaptive_mvd)",
    },
    ToolOption{
        .name = "--jmvd",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.inter_tools.jmvd;
        },
        .help = "project one coded difference onto the other compound reference",
    },
    ToolOption{
        .name = "--flex-mvres",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.inter_tools.flex_mvres;
        },
        .help = "per-block motion vector precision (enable_flex_mvres)",
    },
    ToolOption{
        .name = "--ref-mv-bank",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.derived_tools.ref_mv_bank;
        },
        .help = "the bank of recent motion vectors in the vector stacks (enable_refmvbank)",
    },
    ToolOption{
        .name = "--chroma-tx-types",
        .field = [](EncoderConfig& c) -> ToolSwitch& {
            return c.derived_tools.chroma_tx_types;
        },
        .help = "chroma transform types the decoder derives (enable_chroma_dctonly off)",
    },
};

struct DecisionOption {
    std::string_view name;
    std::string_view value;
    bool (*parse)(std::string_view, EncodeOptions&);
    std::string_view help;
};

constexpr std::array decision_options{
    DecisionOption{
        .name = "--policy",
        .value = "<name>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                return parse_policy(text, options.config.decisions.policy);
            },
        .help = "mode decision candidates: full, preset (default) or map",
    },
    DecisionOption{
        .name = "--map-fallback",
        .value = "<name>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                PolicyKind& fallback = options.config.decisions.map_fallback;
                return parse_policy(text, fallback) && fallback != PolicyKind::Map;
            },
        .help = "what the map policy uses where a map has no answer: full or preset (default)",
    },
    DecisionOption{
        .name = "--rate-model",
        .value = "<name>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                return parse_name(text, rate_models, options.config.decisions.rate_model);
            },
        .help = "how mode decision costs syntax: estimated (default) or exact, the real writers",
    },
    DecisionOption{
        .name = "--coefficient-tool",
        .value = "<name>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                return parse_name(
                    text,
                    coefficient_tools,
                    options.config.decisions.coefficient_tool
                );
            },
        .help = "coefficient coding tool of every frame: none, parity-hiding or tcq (default)",
    },
    DecisionOption{
        .name = "--quantizer",
        .value = "<name>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                return parse_name(text, quantizer_choices, options.config.decisions.quantizer);
            },
        .help = "how mode decision picks levels: preset (default), rounding, block-search, "
                "fast-trellis or trellis",
    },
    DecisionOption{
        .name = "--speed-feature",
        .value = "<name>[@intra|@inter|@low|@high]=<level>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                auto& overrides = options.config.decisions.feature_overrides;
                std::optional<FeatureOverride> const parsed = parse_feature_override(text);
                if (!parsed || overrides.size() == max_feature_overrides) {
                    return false;
                }
                overrides.push_back(*parsed);
                return true;
            },
        .help = "set a speed feature's level in place of the preset's, in every picture or in "
                "intra or inter pictures only. Later settings take precedence",
    },
    DecisionOption{
        .name = "--decision-map-in",
        .value = "<path>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                options.decision_map_input = text;
                options.config.decisions.policy = PolicyKind::Map;
                return true;
            },
        .help = "search with these decision maps (sets --policy map)",
    },
    DecisionOption{
        .name = "--decision-map-out",
        .value = "<path>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                options.decision_map_output = text;
                return true;
            },
        .help = "write the policy's answers as decision maps, which --decision-map-in replays",
    },
    DecisionOption{
        .name = "--decision-log",
        .value = "<path>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                options.decision_log_path = text;
                return true;
            },
        .help = "write every decision's features, candidates and costs as tab-separated text",
    },
    DecisionOption{
        .name = "--search-labels",
        .value = "<prefix>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                options.search_labels_prefix = text;
                return true;
            },
        .help = "write training rows of the decision models to <prefix>.<kind>.bin",
    },
    DecisionOption{
        .name = "--search-labels-per-mille",
        .value = "<n>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                int& value = options.config.decisions.label_per_mille;
                return parse_number(text, value) && value >= 0 && value <= 1000;
            },
        .help = "superblocks per thousand searched exhaustively for --search-labels, 0 to 1000",
    },
    DecisionOption{
        .name = "--search-labels-intra-per-mille",
        .value = "<n>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                int& value = options.config.decisions.label_intra_per_mille;
                return parse_number(text, value) && value >= 0 && value <= 1000;
            },
        .help = "the same for intra pictures (default: as --search-labels-per-mille)",
    },
    DecisionOption{
        .name = "--search-labels-seed",
        .value = "<n>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                return parse_number(text, options.config.decisions.label_seed);
            },
        .help = "seed of the --search-labels sample",
    },
    DecisionOption{
        .name = "--full-search-per-mille",
        .value = "<n>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                int& value = options.config.decisions.full_search_per_mille;
                return parse_number(text, value) && value >= 0 && value <= 1000;
            },
        .help = "superblocks per thousand searched with the full policy, 0 to 1000",
    },
    DecisionOption{
        .name = "--full-search-seed",
        .value = "<n>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                return parse_number(text, options.config.decisions.full_search_seed);
            },
        .help = "seed of the superblocks --full-search-per-mille picks",
    },
};

struct RateOption {
    std::string_view name;
    std::string_view value;
    bool (*parse)(std::string_view text, EncodeOptions& options);
    std::string_view help;
};

// A bitrate in kilobits per second, stored in bits per second.
[[nodiscard]] bool parse_kbps(std::string_view text, int64_t& bitrate) {
    int64_t kbps = 0;
    if (!parse_number(text, kbps) || kbps <= 0 || kbps > 4'000'000) {
        return false;
    }
    bitrate = kbps * 1000;
    return true;
}

constexpr std::array rate_options{
    RateOption{
        .name = "--rc",
        .value = "<crf|vbr|cbr>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                constexpr auto names = std::to_array<std::pair<std::string_view, RateControlMode>>({
                    {"crf", RateControlMode::Crf},
                    {"vbr", RateControlMode::Vbr},
                    {"cbr", RateControlMode::Cbr},
                });
                return parse_name(text, names, options.config.rate_control_mode);
            },
        .help = "rate control: constant quality by --qp (default), a target bitrate over the "
                "stream, or a constant bitrate through a decoder buffer (low delay only)",
    },
    RateOption{
        .name = "--tbr",
        .value = "<kbps>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                return parse_kbps(text, options.target_bitrate);
            },
        .help = "target bitrate of --rc vbr and --rc cbr",
    },
    RateOption{
        .name = "--mbr",
        .value = "<kbps>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                return parse_kbps(text, options.max_bitrate);
            },
        .help = "maximum bitrate for capped CRF or VBR (at least --tbr)",
    },
    RateOption{
        .name = "--cbr-padding",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                return parse_switch(text, options.config.buffer.padding);
            },
        .help = "fill unused CBR bandwidth with padding OBUs (default 0)",
    },
    RateOption{
        .name = "--buf-sz",
        .value = "<ms>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                return parse_number(text, options.config.buffer.size_ms);
            },
        .help = "decoder buffer for --mbr or CBR, 20 to 10000 ms of channel rate (default 1000)",
    },
    RateOption{
        .name = "--buf-initial-sz",
        .value = "<ms>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                options.initial_buffer_set = true;
                return parse_number(text, options.config.buffer.initial_ms);
            },
        .help = "level of the buffer when decoding starts (default 600)",
    },
    RateOption{
        .name = "--buf-optimal-sz",
        .value = "<ms>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                return parse_number(text, options.config.buffer.optimal_ms);
            },
        .help = "level of the buffer the controller steers to (default 600)",
    },
    RateOption{
        .name = "--adaptive-mini-gop",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                return parse_switch(text, options.config.adaptive_mini_gop);
            },
        .help = "shorten random-access mini-GOPs on fast motion (default 0)",
    },
    RateOption{
        .name = "--scd",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                return parse_switch(text, options.config.scene.enabled);
            },
        .help = "detect scene cuts and place keys subject to --min-keyint (default 1)",
    },
    RateOption{
        .name = "--scene-transitions",
        .value = "<0|1>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                return parse_switch(text, options.config.scene.transitions);
            },
        .help = "with --scd, track fades and exclude flashes from references (default 0)",
    },
    RateOption{
        .name = "--scd-horizon",
        .value = "<1..16>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                return parse_number(text, options.config.scene.horizon);
            },
        .help = "following pictures for one-pass scene detection (default 3 in random access, "
                "always 1 in low delay). --stats-in uses up to 16 saved records",
    },
    RateOption{
        .name = "--scd-threshold",
        .value = "<0..100>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                return parse_number(text, options.config.scene.threshold);
            },
        .help = "maximum percent savings from prediction for a cut (default 20), reduced near "
                "a key picture. 0 leaves only the histogram test",
    },
    RateOption{
        .name = "--min-keyint",
        .value = "<n>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                return parse_number(text, options.config.min_key_interval);
            },
        .help = "pictures from a key picture to the earliest one a scene cut places (default 0)",
    },
    RateOption{
        .name = "--force-key",
        .value = "<n,n,...>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                options.forced_keys.clear();
                return parse_list(text, ',', [&](std::string_view item) {
                    int64_t display_order = 0;
                    if (!parse_number(item, display_order) || display_order < 0) {
                        return false;
                    }
                    options.forced_keys.push_back(display_order);
                    return true;
                });
            },
        .help = "pictures, counted from 0, to code as key pictures",
    },
    RateOption{
        .name = "--stats-in",
        .value = "<path>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                options.stats_input = text;
                return !text.empty();
            },
        .help = "two-pass VBR: read --stats from the same clip (a faster preset is fine)",
    },
    RateOption{
        .name = "--stats",
        .value = "<path>",
        .parse =
            [](std::string_view text, EncodeOptions& options) {
                options.stats_path = text;
                return !text.empty();
            },
        .help = "write the pass statistics of every picture: first pass, plan, quantizer, bits",
    },
};

// The encoder calls it from one thread at a time.
class DecisionFiles final : public DecisionSink {
  public:
    [[nodiscard]] static std::expected<std::unique_ptr<DecisionFiles>, std::string> open(
        std::string const& map_path,
        std::string const& log_path,
        std::string const& labels_prefix
    ) {
        auto files = std::make_unique<DecisionFiles>();
        if (!labels_prefix.empty()) {
            files->labels_prefix_ = labels_prefix;
            for (size_t kind = 0; kind < label_kind_count; ++kind) {
                auto const which = static_cast<LabelKind>(kind);
                std::ofstream& file = files->labels_[kind];
                file.open(
                    std::format("{}.{}.bin", labels_prefix, label_kind_name(which)),
                    std::ios::binary | std::ios::trunc
                );
                std::vector<uint8_t> header{'N', 'Y', 'A', 'V', 'L', 'B', 'L', '1'};
                for (uint32_t const value :
                     {static_cast<uint32_t>(kind), static_cast<uint32_t>(label_columns(which))}) {
                    for (unsigned shift = 0; shift < 32; shift += 8) {
                        header.push_back(static_cast<uint8_t>(value >> shift));
                    }
                }
                DecisionFiles::write(file, header);
            }
        }
        if (!map_path.empty()) {
            files->map_path_ = map_path;
            files->map_.open(map_path, std::ios::binary | std::ios::trunc);
            std::vector<uint8_t> const header = decision_map_file_header();
            DecisionFiles::write(files->map_, header);
        }
        if (!log_path.empty()) {
            files->log_path_ = log_path;
            files->log_.open(log_path, std::ios::trunc);
            files->log_ << decision_log_columns() << '\n';
        }
        if (auto const done = files->check(); !done) {
            return std::unexpected(done.error());
        }
        return files;
    }

    void picture(PictureDecisions&& decisions) override {
        if (map_.is_open() && decisions.map) {
            std::vector<uint8_t> bytes;
            append_picture_map(
                bytes,
                {.display_order = decisions.display_order, .map = std::move(*decisions.map)}
            );
            write(map_, bytes);
        }
        if (log_.is_open()) {
            for (DecisionRecord const& record : decisions.log) {
                log_ << format_decision_record(decisions.display_order, record) << '\n';
            }
        }
        for (size_t kind = 0; kind < label_kind_count; ++kind) {
            std::vector<int64_t> const& rows = decisions.labels.rows[kind];
            if (labels_[kind].is_open() && !rows.empty()) {
                static_assert(std::endian::native == std::endian::little);
                labels_[kind].write(
                    reinterpret_cast<char const*>(rows.data()),
                    static_cast<std::streamsize>(rows.size() * sizeof(int64_t))
                );
            }
        }
    }

    [[nodiscard]] std::expected<void, std::string> close() {
        if (map_.is_open()) {
            map_.close();
        }
        if (log_.is_open()) {
            log_.close();
        }
        for (std::ofstream& file : labels_) {
            if (file.is_open()) {
                file.close();
            }
        }
        return check();
    }

  private:
    static void write(std::ofstream& file, std::span<uint8_t const> bytes) {
        file.write(
            reinterpret_cast<char const*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size())
        );
    }

    [[nodiscard]] std::expected<void, std::string> check() const {
        if (!map_path_.empty() && map_.fail()) {
            return std::unexpected(std::format("{}: cannot write the decision maps", map_path_));
        }
        if (!log_path_.empty() && log_.fail()) {
            return std::unexpected(std::format("{}: cannot write the decision log", log_path_));
        }
        for (std::ofstream const& file : labels_) {
            if (!labels_prefix_.empty() && file.fail()) {
                return std::unexpected(
                    std::format("{}: cannot write the training rows", labels_prefix_)
                );
            }
        }
        return {};
    }

    std::string map_path_;
    std::string log_path_;
    std::string labels_prefix_;
    std::ofstream map_;
    std::ofstream log_;
    std::array<std::ofstream, label_kind_count> labels_;
};

[[nodiscard]] std::expected<std::unique_ptr<StoredDecisionMaps>, std::string> read_decision_maps(
    std::string const& path
) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return std::unexpected(std::format("{}: cannot open the decision maps", path));
    }
    std::vector<uint8_t> const bytes{
        std::istreambuf_iterator<char>(file),
        std::istreambuf_iterator<char>()
    };
    auto parsed = parse_decision_maps(bytes);
    if (!parsed) {
        return std::unexpected(std::format("{}: {}", path, parsed.error()));
    }
    return std::make_unique<StoredDecisionMaps>(std::move(*parsed));
}

// Both outlive the encoder.
struct DecisionIo {
    std::unique_ptr<StoredDecisionMaps> maps;
    std::unique_ptr<DecisionFiles> files;
};

[[nodiscard]] std::expected<DecisionIo, std::string> open_decision_io(
    EncodeOptions const& options,
    DecisionConfig& decisions
) {
    DecisionIo out;
    if (!options.decision_map_input.empty()) {
        auto read = read_decision_maps(options.decision_map_input);
        if (!read) {
            return std::unexpected(read.error());
        }
        out.maps = std::move(*read);
        decisions.maps = out.maps.get();
        // The stream follows from the maps.
        decisions.maps_reproducible = true;
    }
    if (!options.decision_map_output.empty() || !options.decision_log_path.empty()
        || !options.search_labels_prefix.empty()) {
        auto opened = DecisionFiles::open(
            options.decision_map_output,
            options.decision_log_path,
            options.search_labels_prefix
        );
        if (!opened) {
            return std::unexpected(opened.error());
        }
        out.files = std::move(*opened);
        decisions.sink = out.files.get();
        decisions.record = !options.decision_map_output.empty();
        decisions.log = !options.decision_log_path.empty();
    }
    return out;
}

[[nodiscard]] char const* packet_type_name(FrameType type) {
    return type == FrameType::Key ? "key" : "inter";
}

void print_packet(Packet const& packet) {
    std::println(
        "packet {:5}  picture {:5}  {:5}  layer {}  qindex {:3}  bytes {:8}  digest {:016x}",
        packet.decode_order,
        packet.display_order,
        packet_type_name(packet.type),
        packet.temporal_layer,
        packet.qindex,
        packet.data.size(),
        packet.digest
    );
}

[[nodiscard]] std::expected<void, std::string> settle_rate_control(EncodeOptions& options) {
    bool const targets = options.config.rate_control_mode == RateControlMode::Vbr
                         || options.config.rate_control_mode == RateControlMode::Cbr;
    if (options.config.buffer.padding && options.config.rate_control_mode != RateControlMode::Cbr) {
        return std::unexpected("--cbr-padding needs --rc cbr");
    }
    if (!options.stats_input.empty() && options.config.rate_control_mode != RateControlMode::Vbr) {
        return std::unexpected("--stats-in needs --rc vbr");
    }
    if (targets && options.target_bitrate == 0) {
        return std::unexpected("--rc vbr and --rc cbr need a target bitrate; give one with --tbr");
    }
    if (options.max_bitrate != 0) {
        if (options.config.rate_control_mode == RateControlMode::Cbr) {
            return std::unexpected("--rc cbr takes --tbr only");
        }
        if (options.max_bitrate < options.target_bitrate) {
            return std::unexpected("--mbr must be at least --tbr");
        }
        BufferConfig& buffer = options.config.buffer;
        if (!options.initial_buffer_set) {
            buffer.initial_ms = std::min(buffer.initial_ms, buffer.size_ms);
        }
        // Only CBR steers to an optimal level.
        buffer.optimal_ms = std::min(buffer.optimal_ms, buffer.size_ms);
        if (targets) {
            buffer.max_rate = options.max_bitrate;
        }
    }
    if (!targets && options.target_bitrate != 0) {
        return std::unexpected("--tbr needs --rc vbr or --rc cbr");
    }
    if (targets) {
        options.config.bitrate = options.target_bitrate;
    } else if (options.max_bitrate != 0) {
        options.config.rate_control_mode = RateControlMode::CappedCrf;
        options.config.bitrate = options.max_bitrate;
    }
    return {};
}

// Pictures in the file, 0 when it cannot tell, or fewer on request. A rate target is met over
// them.
[[nodiscard]] int64_t picture_count(int64_t in_file, int64_t limit) {
    if (limit == 0) {
        return in_file;
    }
    return in_file == 0 ? limit : std::min(in_file, limit);
}

// Decode order may change between passes. Index the previous encode by display order.
[[nodiscard]] std::expected<void, std::string> configure_input(
    EncodeOptions const& options,
    Y4mReader const& reader,
    EncoderConfig& config,
    std::vector<PassRecord>& records
) {
    Y4mInfo const& info = reader.info();
    config.width = info.width;
    config.height = info.height;
    config.format = info.chroma_format;
    config.bit_depth = info.bit_depth;
    config.frame_rate_num = info.frame_rate_num;
    config.frame_rate_den = info.frame_rate_den;
    config.picture_count = picture_count(reader.frame_count(), options.frame_limit);

    if (options.stats_input.empty()) {
        return {};
    }
    for (auto const* output : {
             &options.output_path,
             &options.reconstruction_path,
             &options.stats_path,
             &options.decision_map_output,
             &options.decision_log_path,
         }) {
        std::error_code error;
        if (*output == options.stats_input
            || (!output->empty()
                && std::filesystem::equivalent(options.stats_input, *output, error))) {
            return std::unexpected("--stats-in needs a path separate from the outputs");
        }
    }
    std::ifstream input(options.stats_input);
    if (!input) {
        return std::unexpected(options.stats_input + ": cannot open the pass statistics");
    }
    std::string const text{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    auto parsed = parse_pass_file(text);
    if (!parsed) {
        return std::unexpected(options.stats_input + ": " + parsed.error());
    }
    records = std::move(*parsed);
    if (records.empty()
        || (config.picture_count != 0 && std::ssize(records) != config.picture_count)) {
        return std::unexpected("--stats-in: expected one record per input picture");
    }
    int64_t decode = 0;
    for (PassRecord const& record : records) {
        if (record.decode_order != decode++) {
            return std::unexpected("--stats-in: expected consecutive decode order");
        }
    }
    std::ranges::sort(records, {}, &PassRecord::display_order);
    config.picture_count = std::ssize(records);
    config.first_pass = records;
    return {};
}

// A record per packet. Without a path it does nothing.
class PassStatsFile {
  public:
    explicit PassStatsFile(std::string const& path)
        : wanted_(!path.empty()) {
        if (wanted_) {
            file_.open(path, std::ios::trunc);
            file_ << pass_file_header();
        }
    }

    void add(Packet const& packet) {
        if (!wanted_) {
            return;
        }
        file_ << format_pass_record({
            .display_order = packet.display_order,
            .decode_order = packet.decode_order,
            .frame_type = packet.type == FrameType::Key ? 0 : 1,
            .temporal_layer = packet.temporal_layer,
            .scene_cut = packet.scene_cut,
            .qindex = packet.qindex,
            .bits = 8 * std::ssize(packet.data),
            .stats = packet.first_pass,
        });
    }

    // True when everything was written. A file that did not open wrote nothing.
    [[nodiscard]] bool close() {
        if (!wanted_) {
            return true;
        }
        file_.close();
        return !file_.fail();
    }

  private:
    bool wanted_;
    std::ofstream file_;
};

[[nodiscard]] std::expected<void, std::string> write_reconstructions(
    Encoder& encoder,
    std::optional<ReconstructionWriter>& writer
) {
    while (auto picture = encoder.next_reconstruction()) {
        if (!writer) {
            continue;
        }
        if (auto const done = writer->add(std::move(*picture)); !done) {
            return done;
        }
    }
    return {};
}

// Nothing when `path` is empty.
[[nodiscard]] std::expected<std::optional<IvfWriter>, std::string> open_stream(
    std::string const& path,
    Y4mInfo const& info
) {
    if (path.empty()) {
        return std::nullopt;
    }
    if (std::cmp_greater(info.width, UINT16_MAX) || std::cmp_greater(info.height, UINT16_MAX)) {
        return std::unexpected(
            std::format(
                "{}x{}: IVF holds a width and height of at most 65535",
                info.width,
                info.height
            )
        );
    }
    auto opened = IvfWriter::create(
        path,
        {
            .width = static_cast<uint16_t>(info.width),
            .height = static_cast<uint16_t>(info.height),
            .frame_rate_num = info.frame_rate_num,
            .frame_rate_den = info.frame_rate_den,
        }
    );
    if (!opened) {
        return std::unexpected(opened.error());
    }
    return std::optional<IvfWriter>(std::move(*opened));
}

} // namespace

std::string usage() {
    std::string text = "usage: nyav2enc -i <input.y4m> [options]\n"
                       "  --help                    print this help and exit\n"
                       "  -i <path>                 input file, YUV4MPEG2\n"
                       "  -o <path>                 output file, IVF\n"
                       "  --frames <n>              stop after n pictures\n"
                       "  --verbose                 print one line per packet\n"
                       "  --recon <path>            write the reconstruction as raw frames\n";
    for (IntOption const& option : int_options) {
        text += std::format("  {:<25} {}\n", std::format("{} <n>", option.name), option.help);
    }
    for (FilterOption const& option : filter_options) {
        text += std::format(
            "  {:<25} {}\n",
            std::format("{} {}", option.name, option.value),
            option.help
        );
    }
    for (StructureOption const& option : structure_options) {
        text += std::format(
            "  {:<25} {}\n",
            std::format("{} {}", option.name, option.value),
            option.help
        );
    }
    for (RateOption const& option : rate_options) {
        text += std::format(
            "  {:<25} {}\n",
            std::format("{} {}", option.name, option.value),
            option.help
        );
    }
    for (ToolOption const& option : tool_options) {
        text += std::format(
            "  {:<25} {}; 0 off, 1 on, the preset decides without it\n",
            std::format("{} <0|1>", option.name),
            option.help
        );
    }
    for (TuningOption const& option : tuning_options) {
        text += std::format(
            "  {:<25} {}: for key pictures, then layer 0 and up; an empty or missing entry "
            "keeps the measured value\n",
            std::format("{} <k,l0,..>", option.name),
            option.help
        );
    }
    for (DecisionOption const& option : decision_options) {
        text += std::format(
            "  {:<25} {}\n",
            std::format("{} {}", option.name, option.value),
            option.help
        );
    }
    text += std::format("Speed feature levels (up to {} overrides)\n", max_feature_overrides);
    for (FeatureOption const& option : feature_options()) {
        text += std::format("  {:<25} 0 to {}\n", option.name, option.maximum);
    }
    return text;
}

std::expected<EncodeOptions, std::string> parse_encoder_options(
    std::span<char const* const> arguments
) {
    EncodeOptions options;
    for (size_t i = 0; i < arguments.size(); ++i) {
        std::string_view const name = arguments[i];
        if (name == "--verbose") {
            options.verbose = true;
            continue;
        }
        if (i + 1 == arguments.size()) {
            return std::unexpected(std::format("{} needs a value", name));
        }
        std::string_view const value = arguments[++i];
        if (name == "-i") {
            options.input_path = value;
            continue;
        }
        if (name == "-o") {
            options.output_path = value;
            continue;
        }
        if (name == "--recon") {
            options.reconstruction_path = value;
            continue;
        }
        bool known = false;
        bool parsed = false;
        if (name == "--frames") {
            known = true;
            parsed = parse_number(value, options.frame_limit) && options.frame_limit >= 0;
        }
        for (IntOption const& option : int_options) {
            if (name == option.name) {
                known = true;
                parsed = parse_number(value, options.config.*option.field);
            }
        }
        for (FilterOption const& option : filter_options) {
            if (name == option.name) {
                if (!option.parse(value, options.config.filters)) {
                    return std::unexpected(
                        std::format("{}: '{}' is not of the form {}", name, value, option.value)
                    );
                }
                known = true;
                parsed = true;
            }
        }
        for (StructureOption const& option : structure_options) {
            if (name == option.name) {
                if (!option.parse(value, options.config)) {
                    return std::unexpected(
                        std::format("{}: '{}' is not of the form {}", name, value, option.value)
                    );
                }
                known = true;
                parsed = true;
            }
        }
        for (RateOption const& option : rate_options) {
            if (name == option.name) {
                if (!option.parse(value, options)) {
                    return std::unexpected(
                        std::format("{}: '{}' is not of the form {}", name, value, option.value)
                    );
                }
                known = true;
                parsed = true;
            }
        }
        for (ToolOption const& option : tool_options) {
            if (name == option.name) {
                bool on = false;
                if (!parse_switch(value, on)) {
                    return std::unexpected(std::format("{}: '{}' is not 0 or 1", name, value));
                }
                option.field(options.config) = on ? ToolSwitch::On : ToolSwitch::Off;
                known = true;
                parsed = true;
            }
        }
        for (TuningOption const& option : tuning_options) {
            if (name == option.name) {
                if (!parse_per_class(value, options.config.tuning.*option.field)) {
                    return std::unexpected(
                        std::format("{}: '{}' is not a list of at most 7 numbers", name, value)
                    );
                }
                known = true;
                parsed = true;
            }
        }
        for (DecisionOption const& option : decision_options) {
            if (name == option.name) {
                if (!option.parse(value, options)) {
                    return std::unexpected(
                        std::format("{}: '{}' is not a valid {}", name, value, option.value)
                    );
                }
                known = true;
                parsed = true;
            }
        }
        if (!known) {
            return std::unexpected(std::format("unknown option {}", name));
        }
        if (!parsed) {
            return std::unexpected(std::format("{}: '{}' is not a valid number", name, value));
        }
    }
    if (auto const settled = settle_rate_control(options); !settled) {
        return std::unexpected(settled.error());
    }
    if (options.config.decisions.policy == PolicyKind::Map && options.decision_map_input.empty()) {
        return std::unexpected("--policy map needs --decision-map-in");
    }
    return options;
}

std::expected<EncodeOptions, std::string> parse_options(std::span<char const* const> arguments) {
    auto options = parse_encoder_options(arguments);
    if (options && options->input_path.empty()) {
        return std::unexpected("no input file; give one with -i");
    }
    return options;
}

std::expected<EncodeSummary, std::string> encode_file(EncodeOptions const& options) {
    auto reader = Y4mReader::open(options.input_path);
    if (!reader) {
        return std::unexpected(reader.error());
    }
    Y4mInfo const& info = reader->info();
    EncoderConfig config = options.config;
    std::vector<PassRecord> records;
    if (auto const done = configure_input(options, *reader, config, records); !done) {
        return std::unexpected(done.error());
    }
    auto decision_io = open_decision_io(options, config.decisions);
    if (!decision_io) {
        return std::unexpected(decision_io.error());
    }

    auto stream = open_stream(options.output_path, info);
    if (!stream) {
        return std::unexpected(stream.error());
    }
    std::optional<IvfWriter> output = std::move(*stream);
    std::optional<ReconstructionWriter> writer;
    if (!options.reconstruction_path.empty()) {
        auto opened = ReconstructionWriter::open(options.reconstruction_path, info.bit_depth);
        if (!opened) {
            return std::unexpected(opened.error());
        }
        writer.emplace(std::move(*opened));
    }
    auto created = Encoder::create(
        config,
        writer ? ReconstructionOutput::Enabled : ReconstructionOutput::Disabled
    );
    if (!created) {
        return std::unexpected(std::string(config_error_message(created.error())));
    }
    std::unique_ptr<Encoder> const encoder = std::move(*created);
    PassStatsFile stats(options.stats_path);
    auto const start = std::chrono::steady_clock::now();

    int64_t submitted = 0;
    while (options.frame_limit == 0 || submitted < options.frame_limit) {
        PicturePtr picture = encoder->acquire_picture();
        Picture& source = picture->source;
        bool const mono = source.plane_count() == 1;
        auto const more = reader->read_frame(
            source.plane(0),
            mono ? PlaneView{} : source.plane(1),
            mono ? PlaneView{} : source.plane(2)
        );
        if (!more) {
            return std::unexpected(more.error());
        }
        if (!*more) {
            break;
        }
        picture->force_key = std::ranges::contains(options.forced_keys, submitted);
        encoder->submit(std::move(picture));
        ++submitted;
        if (auto const done = write_reconstructions(*encoder, writer); !done) {
            return std::unexpected(done.error());
        }
    }
    encoder->finish();
    if (!records.empty() && submitted != std::ssize(records)) {
        return std::unexpected("--stats-in: input length differs from the first pass");
    }

    EncodeSummary summary{
        .thread_count = encoder->sequence().thread_count,
        .reproducible = encoder->sequence().reproducibility() == Reproducibility::Reproducible,
    };
    while (auto const packet = encoder->next_packet()) {
        if (options.verbose) {
            print_packet(*packet);
        }
        if (!records.empty()
            && records[static_cast<size_t>(packet->display_order)].stats != packet->first_pass) {
            return std::unexpected("--stats-in: input pictures differ from the first pass");
        }
        stats.add(*packet);
        ++summary.pictures;
        summary.bytes += std::ssize(packet->data);
        summary.stream_digest = packet->digest;
        if (output) {
            auto const pts = static_cast<uint64_t>(packet->display_order);
            if (auto const done = output->write_frame(pts, packet->data); !done) {
                return std::unexpected(done.error());
            }
        }
    }
    if (output) {
        if (auto const done = output->close(); !done) {
            return std::unexpected(done.error());
        }
    }
    if (!stats.close()) {
        return std::unexpected(
            std::format("{}: cannot write the pass statistics", options.stats_path)
        );
    }
    if (decision_io->files) {
        if (auto const done = decision_io->files->close(); !done) {
            return std::unexpected(done.error());
        }
    }
    if (writer) {
        // Every packet is out, so every reconstruction is in the queue.
        if (auto const done = write_reconstructions(*encoder, writer); !done) {
            return std::unexpected(done.error());
        }
        if (auto const done = writer->finish(); !done) {
            return std::unexpected(done.error());
        }
    }
    summary.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return summary;
}

} // namespace nyav2
