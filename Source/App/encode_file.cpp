#include "encode_file.hpp"

#include "Pipeline/encoder.hpp"
#include "ivf_writer.hpp"
#include "reconstruction_writer.hpp"
#include "y4m_reader.hpp"

#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <format>
#include <memory>
#include <optional>
#include <print>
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
