#include "Codec/first_pass.hpp"
#include "Codec/search_labels.hpp"
#include "check.hpp"
#include "encode_file.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <format>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Files are written under the directory passed as argv[1] (the meson build directory).

namespace {

using nyav2::EncodeOptions;

constexpr int width = 96;
constexpr int height = 72;
constexpr int frames = 21;

// The sample of a clip at a place. Eight bits stay below 251, ten bits below 1021.
unsigned clip_sample(int frame, int x, int y, bool ten_bit) {
    return static_cast<unsigned>(((x * 3) + (y * 5) + (frame * 11)) % (ten_bit ? 1021 : 251));
}

// A 4:2:0 clip whose samples follow a formula: 8-bit, or 10-bit with two bytes per sample.
std::string write_clip(std::string const& dir, bool ten_bit) {
    std::string const path = dir + (ten_bit ? "/encode_file_test10.y4m" : "/encode_file_test.y4m");
    std::ofstream out{path, std::ios::binary | std::ios::trunc};
    out << "YUV4MPEG2 W" << width << " H" << height << " F30:1 Ip "
        << (ten_bit ? "C420p10" : "C420") << "\n";
    for (int frame = 0; frame < frames; ++frame) {
        out << "FRAME\n";
        // Luma, then two chroma planes of half the size.
        for (int const divisor : {1, 2, 2}) {
            for (int y = 0; y < height / divisor; ++y) {
                for (int x = 0; x < width / divisor; ++x) {
                    unsigned const value = clip_sample(frame, x, y, ten_bit);
                    out.put(static_cast<char>(value & 0xFFU));
                    if (ten_bit) {
                        out.put(static_cast<char>(value >> 8U));
                    }
                }
            }
        }
    }
    return path;
}

EncodeOptions options_for(std::string const& path, int threads) {
    EncodeOptions options;
    options.input_path = path;
    options.config.thread_count = threads;
    options.config.hierarchical_levels = 3;
    options.config.superblock_size = 64;
    return options;
}

void encodes_the_file(std::string const& path) {
    auto const one = nyav2::encode_file(options_for(path, 1));
    CHECK(one.has_value());
    if (!one) {
        return;
    }
    CHECK(one->pictures == frames);
    CHECK(one->thread_count == 1);
    CHECK(one->stream_digest != 0);
    // The same file on more threads gives the same stream.
    auto const many = nyav2::encode_file(options_for(path, 6));
    CHECK(many.has_value());
    CHECK(many->stream_digest == one->stream_digest);

    EncodeOptions limited = options_for(path, 2);
    limited.frame_limit = 5;
    auto const five = nyav2::encode_file(limited);
    CHECK(five.has_value());
    CHECK(five->pictures == 5);
    CHECK(five->stream_digest != one->stream_digest);
}

std::vector<unsigned char> read_file(std::string const& path) {
    std::ifstream in{path, std::ios::binary};
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Each reconstructed picture is closer to its own picture of the clip than to any other one,
// which checks the file layout, the sample width and the display order. That the
// reconstruction is what a decoder makes of the stream is test/App/conformance_test.py's job.
void checks_the_reconstruction(
    std::vector<unsigned char> const& file,
    bool ten_bit,
    int expected_frames
) {
    size_t const bytes = ten_bit ? 2U : 1U;
    constexpr size_t frame_samples = (width * height) + (2U * (width / 2) * (height / 2));
    CHECK(file.size() == static_cast<size_t>(expected_frames) * frame_samples * bytes);
    if (file.size() != static_cast<size_t>(expected_frames) * frame_samples * bytes) {
        return;
    }
    size_t offset = 0;
    int misplaced = 0;
    for (int frame = 0; frame < expected_frames; ++frame) {
        std::vector<uint64_t> distance(static_cast<size_t>(expected_frames));
        for (int const divisor : {1, 2, 2}) {
            for (int y = 0; y < height / divisor; ++y) {
                for (int x = 0; x < width / divisor; ++x) {
                    int value = file[offset];
                    if (ten_bit) {
                        value += file[offset + 1] * 256;
                    }
                    offset += bytes;
                    for (int other = 0; other < expected_frames; ++other) {
                        auto const expected = static_cast<int>(clip_sample(other, x, y, ten_bit));
                        distance[static_cast<size_t>(other)] +=
                            static_cast<uint64_t>(std::abs(value - expected));
                    }
                }
            }
        }
        misplaced += std::ranges::min_element(distance) - distance.begin() == frame ? 0 : 1;
    }
    CHECK(misplaced == 0);
}

void writes_the_reconstruction(std::string const& dir) {
    for (bool const ten_bit : {false, true}) {
        std::string const clip = write_clip(dir, ten_bit);
        std::string const first_path = dir + "/encode_file_test.recon";
        EncodeOptions options = options_for(clip, 1);
        options.reconstruction_path = first_path;
        auto const one = nyav2::encode_file(options);
        CHECK(one.has_value());
        checks_the_reconstruction(read_file(first_path), ten_bit, frames);

        // The same clip on more threads gives the same reconstruction.
        std::string const second_path = dir + "/encode_file_test2.recon";
        options = options_for(clip, 6);
        options.reconstruction_path = second_path;
        auto const many = nyav2::encode_file(options);
        CHECK(many.has_value());
        CHECK(read_file(first_path) == read_file(second_path));

        // A frame limit cuts the reconstruction as well.
        options.frame_limit = 5;
        auto const five = nyav2::encode_file(options);
        CHECK(five.has_value());
        checks_the_reconstruction(read_file(second_path), ten_bit, 5);
    }

    EncodeOptions unwritable = options_for(write_clip(dir, false), 1);
    unwritable.reconstruction_path = dir + "/no_such_directory/recon.yuv";
    auto const failed = nyav2::encode_file(unwritable);
    CHECK(!failed.has_value());
}

// The stream goes to an IVF file: a 32-byte file header, then a 12-byte header per picture.
void writes_the_stream(std::string const& dir) {
    std::string const clip = write_clip(dir, false);
    std::string const first_path = dir + "/encode_file_test.ivf";
    EncodeOptions options = options_for(clip, 1);
    options.output_path = first_path;
    auto const one = nyav2::encode_file(options);
    CHECK(one.has_value());
    if (!one) {
        return;
    }
    CHECK(one->bytes > 0);
    std::vector<unsigned char> const file = read_file(first_path);
    CHECK(std::cmp_equal(file.size(), 32 + (12 * frames) + one->bytes));
    CHECK(std::ranges::starts_with(file, std::string_view("DKIF")));

    // The same clip on more threads gives the same stream.
    std::string const second_path = dir + "/encode_file_test2.ivf";
    options = options_for(clip, 6);
    options.output_path = second_path;
    auto const many = nyav2::encode_file(options);
    CHECK(many.has_value());
    CHECK(read_file(second_path) == file);

    // IVF stores the size in 16 bits, so a picture 65536 samples wide cannot be written.
    std::string const wide = dir + "/encode_file_test_wide.y4m";
    std::ofstream{wide, std::ios::binary | std::ios::trunc}
        << "YUV4MPEG2 W65536 H16 F30:1 Ip C420\n";
    options = options_for(wide, 1);
    options.output_path = dir + "/encode_file_test_wide.ivf";
    auto const too_wide = nyav2::encode_file(options);
    CHECK(!too_wide.has_value());
    if (!too_wide) {
        CHECK(too_wide.error() == "65536x16: IVF holds a width and height of at most 65535");
    }

    options.output_path = dir + "/no_such_directory/out.ivf";
    CHECK(!nyav2::encode_file(options).has_value());
}

// `--stats` writes a record per picture, and says so when it cannot.
void writes_the_pass_statistics(std::string const& dir) {
    std::string const stats_path = dir + "/encode_file_test.stats";
    EncodeOptions options = options_for(write_clip(dir, false), 2);
    options.stats_path = stats_path;
    CHECK(nyav2::encode_file(options).has_value());
    std::ifstream in{stats_path};
    std::string const text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    auto const records = nyav2::parse_pass_file(text);
    CHECK(records.has_value());
    if (records) {
        CHECK(std::cmp_equal(records->size(), frames));
    }

    EncodeOptions second = options;
    second.config.rate_control_mode = nyav2::RateControlMode::Vbr;
    second.config.bitrate = 100'000;
    second.stats_input = stats_path;
    CHECK(!nyav2::encode_file(second).has_value());
    second.stats_path.clear();
    CHECK(nyav2::encode_file(second).has_value());
    // Every output must protect the first pass, even through another name for the file.
    auto const original = read_file(stats_path);
    for (auto const output : {
             &EncodeOptions::output_path,
             &EncodeOptions::reconstruction_path,
             &EncodeOptions::stats_path,
             &EncodeOptions::decision_map_output,
             &EncodeOptions::decision_log_path,
         }) {
        EncodeOptions collision = second;
        collision.*output = dir + "/./encode_file_test.stats";
        auto const result = nyav2::encode_file(collision);
        CHECK(!result);
        CHECK(read_file(stats_path) == original);
        if (result) {
            std::ofstream{stats_path} << text;
        } else {
            CHECK(result.error() == "--stats-in needs a path separate from the outputs");
        }
    }
    second.frame_limit = frames - 1;
    CHECK(!nyav2::encode_file(second).has_value());
    second.stats_input = stats_path + ".missing";
    CHECK(!nyav2::encode_file(second).has_value());

    options.stats_path = dir + "/no_such_directory/pass.stats";
    auto const failed = nyav2::encode_file(options);
    CHECK(!failed.has_value());
    if (!failed) {
        CHECK(failed.error() == options.stats_path + ": cannot write the pass statistics");
    }
}

void reports_errors(std::string const& path) {
    auto const missing = nyav2::encode_file(options_for(path + ".missing", 1));
    CHECK(!missing.has_value());
    EncodeOptions bad = options_for(path, 1);
    bad.config.qp = 999;
    auto const rejected = nyav2::encode_file(bad);
    CHECK(!rejected.has_value());
    CHECK(rejected.error() == "qp must be between 0 and 255");
}

void parses_the_command_line() {
    std::array<char const*, 13> const arguments{
        "-i",
        "clip.y4m",
        "-o",
        "out.ivf",
        "--preset",
        "4",
        "--qp",
        "110",
        "--frames",
        "8",
        "--verbose",
        "--recon",
        "out.yuv",
    };
    auto const options = nyav2::parse_options(arguments);
    CHECK(options.has_value());
    if (options) {
        CHECK(options->input_path == "clip.y4m");
        CHECK(options->output_path == "out.ivf");
        // Only the first picture is a key unless asked.
        CHECK(options->config.intra_period == 0);
        CHECK(options->config.preset == 4);
        CHECK(options->config.qp == 110);
        CHECK(options->frame_limit == 8);
        CHECK(options->verbose);
        CHECK(options->reconstruction_path == "out.yuv");
    }
    // Each mistake has its own message.
    std::array<char const*, 2> const unknown{"--bogus", "1"};
    CHECK(nyav2::parse_options(unknown).error() == "unknown option --bogus");
    std::array<char const*, 3> const no_value{"-i", "clip.y4m", "--qp"};
    CHECK(nyav2::parse_options(no_value).error() == "--qp needs a value");
    std::array<char const*, 4> const not_a_number{"-i", "clip.y4m", "--qp", "abc"};
    CHECK(nyav2::parse_options(not_a_number).error() == "--qp: 'abc' is not a valid number");
    std::array<char const*, 2> const no_input{"--qp", "100"};
    CHECK(nyav2::parse_options(no_input).error() == "no input file; give one with -i");
    // The prediction structure options.
    std::array<char const*, 10> const structure{
        "-i",
        "clip.y4m",
        "--pred-structure",
        "ld",
        "--open-gop",
        "1",
        "--refs",
        "2",
        "--cdf-averaging",
        "frames",
    };
    auto const parsed = nyav2::parse_options(structure);
    CHECK(parsed.has_value());
    if (parsed) {
        CHECK(parsed->config.prediction_structure == nyav2::StructureKind::LowDelay);
        CHECK(parsed->config.open_gop);
        CHECK(parsed->config.max_references == 2);
        CHECK(parsed->config.cdf_averaging == nyav2::CdfAveraging::Frames);
    }
    std::array<char const*, 4> const bad_structure{"-i", "clip.y4m", "--pred-structure", "x"};
    CHECK(
        nyav2::parse_options(bad_structure).error()
        == "--pred-structure: 'x' is not of the form <ra|ld>"
    );
    CHECK(nyav2::usage().contains("--preset"));
}

std::expected<EncodeOptions, std::string> parse(std::vector<char const*> const& arguments) {
    return nyav2::parse_options(arguments);
}

// Each check supplies a non-default value on a fresh command line. The set
// comparison catches a new option without a check or an option missing from help.
struct OptionChecks {
    std::set<std::string> checked;

    EncodeOptions operator()(
        char const* name,
        char const* value,
        std::initializer_list<char const*> setup = {}
    ) {
        std::vector<char const*> arguments{"-i", "clip.y4m"};
        arguments.insert(arguments.end(), setup.begin(), setup.end());
        arguments.push_back(name);
        if (value != nullptr) {
            arguments.push_back(value);
        }
        checked.insert(name);
        auto const result = parse(arguments);
        CHECK(result.has_value());
        return result.value_or(EncodeOptions{});
    }
};

void check_filter_options(OptionChecks& read) {
    CHECK(read("--deblock", "0").config.filters.deblocking == false);
    CHECK(read("--deblock", "1").config.filters.deblocking == true);
    CHECK(read("--deblock-delta-q", "3,2,1,0").config.filters.deblocking_delta_q[0] == 3);
    CHECK(!read("--cdef", "0").config.filters.cdef);
    CHECK(read("--cdef-damping", "5").config.filters.cdef_damping == 5);
    auto const filters = read("--cdef-strengths", "9.2.3.1").config.filters;
    CHECK(filters.cdef_strengths.size() == 1);
    if (!filters.cdef_strengths.empty()) {
        CHECK(filters.cdef_strengths.front().y_pri == 9);
    }
    CHECK(read("--ccso", "1").config.filters.ccso);
    CHECK(
        read("--ccso-modes", "band,off,off").config.filters.ccso_modes[0] == nyav2::CcsoMode::Band
    );
    CHECK(read("--gdf", "1").config.filters.gdf);
    CHECK(read("--gdf-per-block", "1").config.filters.gdf_per_block);
    CHECK(read("--gdf-qc", "2").config.filters.gdf_qc == 2);
    CHECK(read("--gdf-scale", "3").config.filters.gdf_scale == 3);
    CHECK(read("--lr", "0").config.filters.restoration == false);
    CHECK(read("--lr", "1").config.filters.restoration == true);
    CHECK(
        read("--lr-types", "none,none,none").config.filters.restoration_types[0]
        == nyav2::RestorationType::None
    );
    CHECK(read("--independent-tiles", "1").config.filters.independent_tiles);
}

void check_structure_options(OptionChecks& read) {
    CHECK(!read("--intra-edges", "auto").config.intra_edges);
    CHECK(!read("--cfl-filter", "auto").config.cfl_filter);
    CHECK(
        read("--pred-structure", "ld").config.prediction_structure == nyav2::StructureKind::LowDelay
    );
    CHECK(read("--open-gop", "1").config.open_gop);
    CHECK(read("--cdf-averaging", "frames").config.cdf_averaging == nyav2::CdfAveraging::Frames);
    CHECK(read("--screen-content", "force").config.screen_content == nyav2::ScreenContent::Force);
    CHECK(!read("--palette", "0").config.palette);
    CHECK(read("--intrabc", "1").config.intrabc);
    CHECK(read("--fsc", "1").config.fsc == true);
    CHECK(read("--fsc", "0").config.fsc == false);
    CHECK(read("--inter-ddt", "1").config.enable_inter_ddt);
    CHECK(!read("--delta-q", "0").config.lookahead_tools.delta_q);
    CHECK(read("--aq", "1").config.lookahead_tools.aq);
    CHECK(read("--tpl-bounded", "1").config.lookahead_tools.tpl_bounded);
    CHECK(read("--aq-segments", "on").config.lookahead_tools.aq_segments == nyav2::AqSegments::On);
    CHECK(read("--chroma-q", "-6").config.decisions.offsets.v_ac == -6);
    CHECK(read("--q-deltas", "3,2,1,0,-1").config.decisions.offsets.y_dc == 3);
    CHECK(read("--qm", "1").config.decisions.qm);
    CHECK(!read("--tpl", "0").config.lookahead_tools.tpl);
    CHECK(read("--tpl-sb", "1").config.lookahead_tools.tpl_superblocks);
    CHECK(!read("--tf", "0").config.lookahead_tools.temporal_filter);
}

void check_rate_options(OptionChecks& read) {
    CHECK(
        read("--rc", "vbr", {"--tbr", "500"}).config.rate_control_mode
        == nyav2::RateControlMode::Vbr
    );
    CHECK(read("--tbr", "500", {"--rc", "vbr"}).config.bitrate == 500'000);
    CHECK(read("--mbr", "900").config.bitrate == 900'000);
    CHECK(read("--cbr-padding", "1", {"--rc", "cbr", "--tbr", "500"}).config.buffer.padding);
    CHECK(read("--buf-sz", "1300").config.buffer.size_ms == 1300);
    CHECK(read("--buf-initial-sz", "300").config.buffer.initial_ms == 300);
    CHECK(read("--buf-optimal-sz", "400").config.buffer.optimal_ms == 400);
    CHECK(read("--adaptive-mini-gop", "1").config.adaptive_mini_gop);
    CHECK(!read("--scd", "0").config.scene.enabled);
    CHECK(read("--scene-transitions", "1").config.scene.transitions);
    CHECK(read("--scd-threshold", "35").config.scene.threshold == 35);
    CHECK(read("--scd-horizon", "7").config.scene.horizon == 7);
    CHECK(read("--min-keyint", "12").config.min_key_interval == 12);
    CHECK(read("--force-key", "5").forced_keys == std::vector<int64_t>{5});
    CHECK(read("--stats-in", "pass", {"--rc", "vbr", "--tbr", "500"}).stats_input == "pass");
    CHECK(read("--stats", "out").stats_path == "out");
}

void check_tool_options(OptionChecks& read) {
    using nyav2::ToolSwitch;
    CHECK(read("--cfl", "1").config.intra_tools.cfl == ToolSwitch::On);
    CHECK(read("--mhccp", "1").config.intra_tools.mhccp == ToolSwitch::On);
    CHECK(read("--dip", "1").config.intra_tools.dip == ToolSwitch::On);
    CHECK(read("--mrls", "1").config.intra_tools.mrls == ToolSwitch::On);
    CHECK(read("--ist", "1").config.intra_tools.ist == ToolSwitch::On);
    CHECK(read("--cwp", "1").config.inter_tools.cwp == ToolSwitch::On);
    CHECK(read("--local-warp", "1").config.inter_tools.local_warp == ToolSwitch::On);
    CHECK(read("--warp-delta", "1").config.inter_tools.warp_delta == ToolSwitch::On);
    CHECK(read("--warp-mv", "1").config.inter_tools.warp_mv == ToolSwitch::On);
    CHECK(read("--warp-extend", "1").config.inter_tools.warp_extend == ToolSwitch::On);
    CHECK(read("--global-motion", "1").config.inter_tools.global_motion == ToolSwitch::On);
    CHECK(read("--bawp", "1").config.inter_tools.bawp == ToolSwitch::On);
    CHECK(read("--wedge", "1").config.inter_tools.wedge == ToolSwitch::On);
    CHECK(read("--refinemv", "1").config.inter_tools.refinemv == ToolSwitch::On);
    CHECK(read("--tip-output", "1").config.inter_tools.tip_output == ToolSwitch::On);
    CHECK(read("--tip", "1").config.inter_tools.tip == ToolSwitch::On);
    CHECK(read("--inter-intra", "1").config.inter_tools.inter_intra == ToolSwitch::On);
    CHECK(read("--switchable-filter", "1").config.inter_tools.switchable_filter == ToolSwitch::On);
    CHECK(read("--mvd-sign-derive", "1").config.inter_tools.mvd_sign_derive == ToolSwitch::On);
    CHECK(read("--adaptive-mvd", "1").config.inter_tools.adaptive_mvd == ToolSwitch::On);
    CHECK(read("--jmvd", "1").config.inter_tools.jmvd == ToolSwitch::On);
    CHECK(read("--flex-mvres", "1").config.inter_tools.flex_mvres == ToolSwitch::On);
    CHECK(read("--ref-mv-bank", "1").config.derived_tools.ref_mv_bank == ToolSwitch::On);
    CHECK(read("--chroma-tx-types", "1").config.derived_tools.chroma_tx_types == ToolSwitch::On);
}

void check_decision_options(OptionChecks& read) {
    CHECK(read("--layer-qp-offsets", "-12").config.tuning.qp_offsets[0] == -12);
    CHECK(read("--lambda-mode", "180").config.tuning.lambda_mode[0] == 180);
    CHECK(read("--lambda-motion", "180").config.tuning.lambda_motion[0] == 180);
    CHECK(read("--lambda-trellis-luma", "180").config.tuning.lambda_trellis_luma[0] == 180);
    CHECK(read("--lambda-trellis-chroma", "180").config.tuning.lambda_trellis_chroma[0] == 180);
    CHECK(read("--policy", "full").config.decisions.policy == nyav2::PolicyKind::Full);
    CHECK(read("--map-fallback", "full").config.decisions.map_fallback == nyav2::PolicyKind::Full);
    CHECK(read("--rate-model", "exact").config.decisions.rate_model == nyav2::RateModelKind::Exact);
    CHECK(
        read("--coefficient-tool", "none").config.decisions.coefficient_tool
        == nyav2::CoefficientTool::None
    );
    CHECK(
        read("--quantizer", "trellis").config.decisions.quantizer == nyav2::QuantizerChoice::Trellis
    );
    CHECK(read("--decision-map-in", "in").decision_map_input == "in");
    CHECK(read("--decision-map-out", "out").decision_map_output == "out");
    CHECK(read("--decision-log", "log").decision_log_path == "log");
    CHECK(read("--search-labels", "rows").search_labels_prefix == "rows");
    CHECK(read("--search-labels-per-mille", "70").config.decisions.label_per_mille == 70);
    CHECK(
        read("--search-labels-intra-per-mille", "80").config.decisions.label_intra_per_mille == 80
    );
    CHECK(read("--search-labels-seed", "43").config.decisions.label_seed == 43);
    CHECK(read("--full-search-per-mille", "90").config.decisions.full_search_per_mille == 90);
    CHECK(read("--full-search-seed", "42").config.decisions.full_search_seed == 42);
    auto const help = nyav2::usage();
    for (auto const& option : nyav2::feature_options()) {
        CHECK(help.contains(std::format("  {:<25} 0 to {}\n", option.name, option.maximum)));
        auto const text = std::format("{}={}", option.name, option.maximum);
        auto const overrides =
            read("--speed-feature", text.c_str()).config.decisions.feature_overrides;
        CHECK(overrides.size() == 1);
        if (!overrides.empty()) {
            CHECK(overrides.front().field == option.field);
            CHECK(overrides.front().level == option.maximum);
        }
    }
}

// Conditions that can make a requested tool inactive belong on its own help line.
void help_names_the_dependencies() {
    auto const help = nyav2::usage();
    auto const explains = [&](std::string_view name, std::string_view condition) {
        size_t const start = help.find(std::format("  {} ", name));
        return start != std::string::npos
               && help.substr(start, help.find('\n', start) - start).contains(condition);
    };
    CHECK(explains("--keyint", "--scd"));
    CHECK(explains("--scd", "--min-keyint"));
    CHECK(explains("--intrabc", "--screen-content"));
    CHECK(explains("--intrabc", "--sb-size"));
    CHECK(explains("--palette", "--screen-content"));
    CHECK(explains("--tpl-bounded", "--delta-q"));
    CHECK(explains("--tpl-bounded", "--lookahead"));
    CHECK(explains("--tpl-sb", "--tpl"));
    CHECK(explains("--tip", "16"));
    CHECK(explains("--tip-output", "--tip"));
    CHECK(explains("--scene-transitions", "--scd"));
}

void every_option_reaches_its_field() {
    OptionChecks read;
    CHECK(read("--color-primaries", "9").config.color_primaries == 9);
    CHECK(read("--transfer-characteristics", "16").config.transfer_characteristics == 16);
    CHECK(read("--matrix-coefficients", "9").config.matrix_coefficients == 9);
    CHECK(read("--color-range", "1").config.color_range == 1);
    CHECK(read("--chroma-sample-position", "2").config.chroma_sample_position == 2);
    CHECK(read("-i", "input").input_path == "input");
    CHECK(read("-o", "stream").output_path == "stream");
    CHECK(read("--recon", "pixels").reconstruction_path == "pixels");
    CHECK(read("--verbose", nullptr).verbose);
    CHECK(read("--frames", "5").frame_limit == 5);
    CHECK(read("--preset", "12").config.preset == 12);
    CHECK(read("--qp", "145").config.qp == 145);
    CHECK(read("--threads", "2").config.thread_count == 2);
    CHECK(read("--keyint", "2").config.intra_period == 2);
    CHECK(read("--hierarchical-levels", "2").config.hierarchical_levels == 2);
    CHECK(read("--refs", "2").config.max_references == 2);
    CHECK(read("--lookahead", "2").config.lookahead == 2);
    CHECK(read("--sb-size", "256").config.superblock_size == 256);
    CHECK(read("--sdp", "2").config.sdp == 2);
    CHECK(read("--tile-columns", "2").config.tile_columns == 2);
    CHECK(read("--tile-rows", "2").config.tile_rows == 2);
    check_filter_options(read);
    check_structure_options(read);
    check_rate_options(read);
    check_tool_options(read);
    check_decision_options(read);
    read.checked.insert("--help"); // main handles it, tested by encoder_conformance.py.
    std::istringstream help(nyav2::usage());
    for (std::string line; std::getline(help, line);) {
        if (line.starts_with("  -")) {
            CHECK(read.checked.erase(line.substr(2, line.find(' ', 2) - 2)) == 1);
        }
    }
    CHECK(read.checked.empty());
}

// The rate control, scene detection and key picture options land in their own fields; without
// them the encoder keeps constant quality and detects scene cuts.
void parses_the_rate_control_options() {
    auto const defaults = parse({"-i", "clip.y4m"});
    CHECK(defaults.has_value());
    if (defaults) {
        CHECK(defaults->config.rate_control_mode == nyav2::RateControlMode::Crf);
        CHECK(defaults->config.bitrate == 0);
        CHECK(defaults->config.scene.enabled);
        CHECK(defaults->config.scene.threshold == 20);
        CHECK(defaults->config.scene.horizon == 3);
        CHECK(defaults->config.min_key_interval == 0);
        CHECK(defaults->forced_keys.empty());
        CHECK(defaults->stats_path.empty());
    }

    // Bitrates are given in kilobits per second and kept in bits per second.
    auto const vbr = parse({"-i", "clip.y4m", "--rc", "vbr", "--tbr", "2500"});
    CHECK(vbr.has_value());
    if (vbr) {
        CHECK(vbr->config.rate_control_mode == nyav2::RateControlMode::Vbr);
        CHECK(vbr->config.bitrate == 2'500'000);
    }
    auto const cbr = parse({
        "-i",
        "clip.y4m",
        "--rc",
        "cbr",
        "--tbr",
        "800",
        "--buf-sz",
        "2000",
        "--buf-initial-sz",
        "1500",
        "--buf-optimal-sz",
        "1200",
    });
    CHECK(cbr.has_value());
    if (cbr) {
        CHECK(cbr->config.rate_control_mode == nyav2::RateControlMode::Cbr);
        CHECK(cbr->config.bitrate == 800'000);
        CHECK(cbr->config.buffer.size_ms == 2000);
        CHECK(cbr->config.buffer.initial_ms == 1500);
        CHECK(cbr->config.buffer.optimal_ms == 1200);
    }
    auto const crf = parse({"-i", "clip.y4m", "--rc", "crf"});
    CHECK(crf.has_value());
    if (crf) {
        CHECK(crf->config.rate_control_mode == nyav2::RateControlMode::Crf);
    }
    // A maximum bitrate makes constant quality capped.
    auto const capped = parse({"-i", "clip.y4m", "--qp", "120", "--mbr", "1500"});
    CHECK(capped.has_value());
    if (capped) {
        CHECK(capped->config.rate_control_mode == nyav2::RateControlMode::CappedCrf);
        CHECK(capped->config.bitrate == 1'500'000);
        CHECK(capped->config.qp == 120);
    }
    auto const capped_after_rc = parse({"-i", "clip.y4m", "--rc", "crf", "--mbr", "900"});
    CHECK(capped_after_rc.has_value());
    if (capped_after_rc) {
        CHECK(capped_after_rc->config.rate_control_mode == nyav2::RateControlMode::CappedCrf);
        CHECK(capped_after_rc->config.bitrate == 900'000);
    }
    // The order of the mode and the maximum does not matter.
    auto const capped_before_rc = parse({"-i", "clip.y4m", "--mbr", "900", "--rc", "crf"});
    CHECK(capped_before_rc.has_value());
    if (capped_before_rc) {
        CHECK(capped_before_rc->config.rate_control_mode == nyav2::RateControlMode::CappedCrf);
        CHECK(capped_before_rc->config.bitrate == 900'000);
    }
    auto const largest = parse({"-i", "clip.y4m", "--rc", "vbr", "--tbr", "4000000"});
    CHECK(largest.has_value());
    if (largest) {
        CHECK(largest->config.bitrate == 4'000'000'000);
    }

    auto const scenes = parse({
        "-i",
        "clip.y4m",
        "--scd",
        "0",
        "--scd-threshold",
        "35",
        "--scd-horizon",
        "16",
        "--min-keyint",
        "12",
        "--force-key",
        "3,9,40",
        "--stats",
        "pass.txt",
    });
    CHECK(scenes.has_value());
    if (scenes) {
        CHECK(!scenes->config.scene.enabled);
        CHECK(scenes->config.scene.threshold == 35);
        CHECK(scenes->config.scene.horizon == 16);
        CHECK(scenes->config.min_key_interval == 12);
        CHECK((scenes->forced_keys == std::vector<int64_t>{3, 9, 40}));
        CHECK(scenes->stats_path == "pass.txt");
    }
    auto const scd_on = parse({"-i", "clip.y4m", "--scd", "1", "--force-key", "7"});
    CHECK(scd_on.has_value());
    if (scd_on) {
        CHECK(scd_on->config.scene.enabled);
        CHECK((scd_on->forced_keys == std::vector<int64_t>{7}));
    }
    // A later list replaces an earlier one.
    auto const replaced = parse({"-i", "clip.y4m", "--force-key", "1,2", "--force-key", "5"});
    CHECK(replaced.has_value());
    if (replaced) {
        CHECK((replaced->forced_keys == std::vector<int64_t>{5}));
    }
    CHECK(nyav2::usage().contains("--tbr"));
    CHECK(nyav2::usage().contains("--force-key"));
}

// A bitrate target needs a bitrate, and every option takes only a value of its own form.
void rejects_bad_rate_control_options() {
    auto const no_vbr_rate = parse({"-i", "clip.y4m", "--rc", "vbr"});
    CHECK(!no_vbr_rate.has_value());
    if (!no_vbr_rate) {
        CHECK(
            no_vbr_rate.error()
            == "--rc vbr and --rc cbr need a target bitrate; give one with --tbr"
        );
    }
    auto const no_cbr_rate = parse({"-i", "clip.y4m", "--rc", "cbr", "--buf-sz", "1000"});
    CHECK(!no_cbr_rate.has_value());
    if (!no_cbr_rate) {
        CHECK(
            no_cbr_rate.error()
            == "--rc vbr and --rc cbr need a target bitrate; give one with --tbr"
        );
    }
    // The bitrate may come after the mode, or before it.
    CHECK(parse({"-i", "clip.y4m", "--tbr", "500", "--rc", "cbr"}).has_value());
    // VBR takes a peak in either order.
    for (std::vector<char const*> const& arguments : {
             std::vector<char const*>{"--rc", "vbr", "--tbr", "500", "--mbr", "900"},
             std::vector<char const*>{"--mbr", "900", "--tbr", "500", "--rc", "vbr"},
         }) {
        std::vector<char const*> all{"-i", "clip.y4m"};
        all.insert(all.end(), arguments.begin(), arguments.end());
        auto const both = parse(all);
        CHECK(both.has_value());
        if (both) {
            CHECK(both->config.bitrate == 500'000);
            CHECK(both->config.buffer.max_rate == 900'000);
        }
    }
    CHECK(!parse({"-i", "clip.y4m", "--rc", "cbr", "--tbr", "500", "--mbr", "900"}));
    CHECK(!parse({"-i", "clip.y4m", "--rc", "vbr", "--tbr", "500", "--mbr", "400"}));
    auto const stray_target = parse({"-i", "clip.y4m", "--tbr", "500"});
    CHECK(!stray_target.has_value());
    if (!stray_target) {
        CHECK(stray_target.error() == "--tbr needs --rc vbr or --rc cbr");
    }

    struct Bad {
        std::vector<char const*> arguments;
        std::string_view error;
    };

    for (Bad const& bad : {
             Bad{
                 .arguments = {"--rc", "abr"},
                 .error = "--rc: 'abr' is not of the form <crf|vbr|cbr>",
             },
             Bad{.arguments = {"--rc", "1"}, .error = "--rc: '1' is not of the form <crf|vbr|cbr>"},
             Bad{
                 .arguments = {"--tbr", "fast"},
                 .error = "--tbr: 'fast' is not of the form <kbps>",
             },
             Bad{.arguments = {"--tbr", "0"}, .error = "--tbr: '0' is not of the form <kbps>"},
             Bad{
                 .arguments = {"--tbr", "-100"},
                 .error = "--tbr: '-100' is not of the form <kbps>",
             },
             Bad{
                 .arguments = {"--tbr", "4000001"},
                 .error = "--tbr: '4000001' is not of the form <kbps>",
             },
             Bad{.arguments = {"--tbr", "1.5"}, .error = "--tbr: '1.5' is not of the form <kbps>"},
             Bad{.arguments = {"--mbr", "x"}, .error = "--mbr: 'x' is not of the form <kbps>"},
             Bad{.arguments = {"--mbr", "0"}, .error = "--mbr: '0' is not of the form <kbps>"},
             Bad{
                 .arguments = {"--buf-sz", "big"},
                 .error = "--buf-sz: 'big' is not of the form <ms>",
             },
             Bad{
                 .arguments = {"--buf-initial-sz", "x"},
                 .error = "--buf-initial-sz: 'x' is not of the form <ms>",
             },
             Bad{
                 .arguments = {"--buf-optimal-sz", "x"},
                 .error = "--buf-optimal-sz: 'x' is not of the form <ms>",
             },
             Bad{.arguments = {"--scd", "2"}, .error = "--scd: '2' is not of the form <0|1>"},
             Bad{.arguments = {"--scd", "on"}, .error = "--scd: 'on' is not of the form <0|1>"},
             Bad{
                 .arguments = {"--scd-threshold", "high"},
                 .error = "--scd-threshold: 'high' is not of the form <0..100>",
             },
             Bad{
                 .arguments = {"--min-keyint", "x"},
                 .error = "--min-keyint: 'x' is not of the form <n>",
             },
             Bad{
                 .arguments = {"--force-key", "3,,5"},
                 .error = "--force-key: '3,,5' is not of the form <n,n,...>",
             },
             Bad{
                 .arguments = {"--force-key", "x"},
                 .error = "--force-key: 'x' is not of the form <n,n,...>",
             },
             Bad{
                 .arguments = {"--force-key", "3,x"},
                 .error = "--force-key: '3,x' is not of the form <n,n,...>",
             },
             Bad{
                 .arguments = {"--force-key", "3,-1"},
                 .error = "--force-key: '3,-1' is not of the form <n,n,...>",
             },
             Bad{
                 .arguments = {"--force-key", "-2"},
                 .error = "--force-key: '-2' is not of the form <n,n,...>",
             },
         }) {
        std::vector<char const*> arguments{"-i", "clip.y4m"};
        arguments.insert(arguments.end(), bad.arguments.begin(), bad.arguments.end());
        auto const parsed = parse(arguments);
        CHECK(!parsed.has_value());
        if (!parsed) {
            CHECK(parsed.error() == bad.error);
        }
    }
}

// A tuning list names the classes of pictures from the key up; an empty entry and the classes
// past its end keep the measured value.
void parses_the_tuning_options() {
    auto const tuned = parse({
        "-i",
        "clip.y4m",
        "--lambda-mode",
        "150,,140",
        "--lambda-trellis-chroma",
        ",80",
        "--layer-qp-offsets",
        "-30,-14,0,0,0,0,0",
    });
    CHECK(tuned.has_value());
    if (tuned) {
        nyav2::TuningConfig const& tuning = tuned->config.tuning;
        CHECK(tuning.lambda_mode[0] == 150);
        CHECK(!tuning.lambda_mode[1]);
        CHECK(tuning.lambda_mode[2] == 140);
        CHECK(!tuning.lambda_mode[3]);
        CHECK(!tuning.lambda_trellis_chroma[0]);
        CHECK(tuning.lambda_trellis_chroma[1] == 80);
        CHECK(tuning.qp_offsets[0] == -30);
        CHECK(tuning.qp_offsets[1] == -14);
        CHECK(tuning.qp_offsets[6] == 0);
        CHECK(std::ranges::none_of(tuning.lambda_motion, [](std::optional<int> const value) {
            return value.has_value();
        }));
    }
    auto const defaults = parse({"-i", "clip.y4m"});
    CHECK(defaults.has_value());
    if (defaults) {
        CHECK(!defaults->config.tuning.qp_offsets[0]);
    }
    CHECK(
        parse({"-i", "clip.y4m", "--lambda-motion", "1,2,3,4,5,6,7,8"}).error()
        == "--lambda-motion: '1,2,3,4,5,6,7,8' is not a list of at most 7 numbers"
    );
    CHECK(
        parse({"-i", "clip.y4m", "--lambda-trellis-luma", "128,x"}).error()
        == "--lambda-trellis-luma: '128,x' is not a list of at most 7 numbers"
    );
    CHECK(nyav2::usage().contains("--layer-qp-offsets"));
}

// `--search-labels` writes the rows of the sampled superblocks; with no superblock sampled the
// stream is the plain one.
void writes_the_search_labels(std::string const& dir) {
    std::string const clip = write_clip(dir, false);
    auto const plain = nyav2::encode_file(options_for(clip, 2));
    std::string const prefix = dir + "/encode_file_test_labels";
    std::string const path = prefix + ".partition.bin";
    constexpr size_t columns = nyav2::partition_label_columns;
    auto const rows_of = [&](int per_mille, int threads) {
        EncodeOptions options = options_for(clip, threads);
        options.search_labels_prefix = prefix;
        options.config.decisions.label_per_mille = per_mille;
        auto const encoded = nyav2::encode_file(options);
        CHECK(encoded.has_value());
        CHECK(plain.has_value());
        if (per_mille == 0 && encoded && plain) {
            CHECK(encoded->stream_digest == plain->stream_digest);
        }
        std::vector<unsigned char> const file = read_file(path);
        CHECK(file.size() >= 16);
        CHECK(std::ranges::starts_with(file, std::string_view("NYAVLBL1")));
        std::vector<int64_t> rows((file.size() - std::min<size_t>(file.size(), 16)) / 8);
        if (file.size() >= 16) {
            std::array<uint32_t, 2> header{};
            std::memcpy(header.data(), file.data() + 8, 8);
            CHECK(header[0] == 0);
            CHECK(header[1] == columns);
            std::memcpy(rows.data(), file.data() + 16, rows.size() * 8);
        }
        CHECK(rows.size() % columns == 0);
        return rows;
    };
    CHECK(rows_of(0, 2).empty());
    std::vector<int64_t> const one = rows_of(1000, 1);
    std::vector<int64_t> const many = rows_of(1000, 6);
    CHECK(!one.empty());
    CHECK(one.size() == many.size());
    // Everything but the search times is the same on any number of threads.
    size_t const times = nyav2::partition_label_meta + nyav2::partition_static_inputs
                         + nyav2::partition_label_none + 4;
    bool same = one.size() == many.size();
    bool priced = false;
    for (size_t i = 0; same && i < one.size(); ++i) {
        size_t const column = i % columns;
        if (column < times || column >= times + 8) {
            same = one[i] == many[i];
        }
        // A block of the picture has a partition that can be coded.
        priced = priced || (column >= times - 4 && column < times && one[i] > 0);
    }
    CHECK(same);
    CHECK(priced);
}

} // namespace

int main(int argc, char** argv) {
    std::span<char const* const> const arguments(argv, static_cast<size_t>(argc));
    if (arguments.size() < 2) {
        return EXIT_FAILURE;
    }
    std::string const path = write_clip(arguments[1], false);
    encodes_the_file(path);
    writes_the_reconstruction(arguments[1]);
    writes_the_stream(arguments[1]);
    writes_the_pass_statistics(arguments[1]);
    writes_the_search_labels(arguments[1]);
    reports_errors(path);
    parses_the_command_line();
    help_names_the_dependencies();
    every_option_reaches_its_field();
    parses_the_rate_control_options();
    rejects_bad_rate_control_options();
    parses_the_tuning_options();
    return check_result();
}
