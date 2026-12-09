#include "encode_file.hpp"

#include "Pipeline/encoder.hpp"
#include "ivf_writer.hpp"
#include "reconstruction_writer.hpp"
#include "y4m_reader.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <format>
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
        .help = "pictures between key pictures, 0 for the first only, 1 for all intra (default)",
    },
    IntOption{
        .name = "--hierarchical-levels",
        .field = &EncoderConfig::hierarchical_levels,
        .help = "temporal layers, 1 to 6, 0 for the preset's choice",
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

// Calls `parse` on each `separator`-separated part of `text`, and fails on an empty part.
template<typename Parse>
[[nodiscard]] bool parse_list(std::string_view text, char separator, Parse parse) {
    return std::ranges::all_of(std::views::split(text, separator), [&](auto const part) {
        std::string_view const item(part.begin(), part.end());
        return !item.empty() && parse(item);
    });
}

// Exactly N `separator`-separated entries, each read by `parse` into the next element.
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

// The value `names` gives `text`.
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

// An in-loop filter option. `parse` reads the value into the configuration; the ranges are
// checked when the encoder is created.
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
                return parse_switch(text, config.deblocking);
            },
        .help = "deblocking filter (default 1)",
    },
    FilterOption{
        .name = "--deblock-delta-q",
        .value = "<a,b,c,d>",
        .parse =
            [](std::string_view text, LoopFilterConfig& config) {
                return parse_array(
                    text,
                    config.deblocking_delta_q,
                    [](std::string_view item, int& v) {
                        return parse_number(item, v);
                    }
                );
            },
        .help = "deblocking DfDeltaQ: luma vertical, luma horizontal, U, V; -16 to 15",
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
                return parse_number(text, config.cdef_damping);
            },
        .help = "CDEF damping, 3 to 6",
    },
    FilterOption{
        .name = "--cdef-strengths",
        .value = "<yp.ys.up.us,...>",
        .parse =
            [](std::string_view text, LoopFilterConfig& config) {
                config.cdef_strengths.clear();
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
                "2, 4); the 64x64 units take them in turn",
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
                return parse_switch(text, config.restoration);
            },
        .help = "loop restoration (default 0)",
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

[[nodiscard]] char const* packet_type_name(FrameType type) {
    return type == FrameType::Key ? "key" : "inter";
}

// Hands every reconstruction the encoder has finished to the writer, if there is one.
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

// The IVF file the stream goes to, or nothing when `path` is empty.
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
    return text;
}

std::expected<EncodeOptions, std::string> parse_options(std::span<char const* const> arguments) {
    EncodeOptions options;
    // The encoder codes every picture as a key frame, in decode order, so the App defaults to
    // all intra: with another key picture interval a decoder shows them in decode order.
    options.config.intra_period = 1;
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
        if (!known) {
            return std::unexpected(std::format("unknown option {}", name));
        }
        if (!parsed) {
            return std::unexpected(std::format("{}: '{}' is not a valid number", name, value));
        }
    }
    if (options.input_path.empty()) {
        return std::unexpected("no input file; give one with -i");
    }
    if (!options.output_path.empty() && options.config.intra_period != 1) {
        return std::unexpected(
            "-o needs --keyint 1: every picture is coded as a key frame, so with another interval "
            "a decoder would show the pictures in decode order"
        );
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
    config.width = info.width;
    config.height = info.height;
    config.format = info.chroma_format;
    config.bit_depth = info.bit_depth;
    config.frame_rate_num = info.frame_rate_num;
    config.frame_rate_den = info.frame_rate_den;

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
        encoder->submit(std::move(picture));
        ++submitted;
        if (auto const done = write_reconstructions(*encoder, writer); !done) {
            return std::unexpected(done.error());
        }
    }
    encoder->finish();

    EncodeSummary summary{.thread_count = encoder->sequence().thread_count};
    while (auto const packet = encoder->next_packet()) {
        if (options.verbose) {
            std::println(
                "packet {:5}  picture {:5}  {:5}  layer {}  qindex {:3}  digest {:016x}",
                packet->decode_order,
                packet->display_order,
                packet_type_name(packet->type),
                packet->temporal_layer,
                packet->qindex,
                packet->digest
            );
        }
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
