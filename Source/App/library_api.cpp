// The C API of Source/API/nyav2.h over `Encoder`, with the options of nyav2enc.

#include "Pipeline/encoder.hpp"
#include "encode_file.hpp"
#include "nyav2.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

struct NyAv2Encoder {
    std::unique_ptr<nyav2::Encoder> encoder;
    int bytes_per_sample = 2;
    bool finished = false;
    bool ended = false;
    // The packet `nyav2_encoder_receive_packet` last returned, which owns its bytes.
    std::optional<nyav2::Packet> packet;
};

namespace {

void report(char* error, size_t error_size, std::string_view message) {
    if (error == nullptr || error_size == 0) {
        return;
    }
    size_t const length = std::min(message.size(), error_size - 1);
    std::memcpy(error, message.data(), length);
    error[length] = '\0';
}

[[nodiscard]] std::optional<nyav2::ChromaFormat> chroma_format(NyAv2ChromaFormat format) {
    switch (format) {
    case NYAV2_CHROMA_400:
        return nyav2::ChromaFormat::Yuv400;
    case NYAV2_CHROMA_420:
        return nyav2::ChromaFormat::Yuv420;
    case NYAV2_CHROMA_422:
        return nyav2::ChromaFormat::Yuv422;
    case NYAV2_CHROMA_444:
        return nyav2::ChromaFormat::Yuv444;
    }
    return std::nullopt;
}

[[nodiscard]] std::optional<nyav2::BitDepth> bit_depth(int depth) {
    switch (depth) {
    case 8:
        return nyav2::BitDepth::Eight;
    case 10:
        return nyav2::BitDepth::Ten;
    case 12:
        return nyav2::BitDepth::Twelve;
    default:
        return std::nullopt;
    }
}

// The library has no files to read or write: options for them are the command line's.
[[nodiscard]] std::string_view file_option(nyav2::EncodeOptions const& options) {
    if (!options.input_path.empty()) {
        return "-i";
    }
    if (!options.output_path.empty()) {
        return "-o";
    }
    if (!options.reconstruction_path.empty()) {
        return "--recon";
    }
    if (!options.decision_map_input.empty() || !options.decision_map_output.empty()
        || !options.decision_log_path.empty()) {
        return "decision map, log and label";
    }
    if (!options.stats_path.empty() || !options.stats_input.empty()) {
        return "--stats and --stats-in";
    }
    if (options.frame_limit != 0) {
        return "--frames";
    }
    if (!options.forced_keys.empty()) {
        return "forced key";
    }
    return {};
}

void copy_plane(nyav2::PlaneView plane, void const* data, ptrdiff_t stride, int bytes) {
    auto const* row = static_cast<uint8_t const*>(data);
    for (int y = 0; y < plane.height; ++y, row += stride) {
        std::span<nyav2::Sample> const out = plane.row(y);
        if (bytes == 2) {
            std::memcpy(out.data(), row, out.size_bytes());
        } else {
            std::ranges::copy(std::span(row, out.size()), out.begin());
        }
    }
}

} // namespace

extern "C" int nyav2_encoder_open(
    NyAv2Encoder** out,
    NyAv2StreamInfo const* info,
    int argument_count,
    char const* const* arguments,
    char* error,
    size_t error_size
) {
    *out = nullptr;
    auto const format = chroma_format(info->chroma_format);
    auto const depth = bit_depth(info->bit_depth);
    if (!format || !depth || info->width <= 0 || info->height <= 0 || info->frame_rate_num == 0
        || info->frame_rate_den == 0 || info->picture_count < 0
        || (info->bytes_per_sample != 1 && info->bytes_per_sample != 2)
        || (info->bytes_per_sample == 1 && info->bit_depth != 8)) {
        report(error, error_size, "unsupported stream format");
        return -1;
    }
    auto options = nyav2::parse_encoder_options(
        std::span(arguments, static_cast<size_t>(std::max(argument_count, 0)))
    );
    if (!options) {
        report(error, error_size, options.error());
        return -1;
    }
    if (std::string_view const refused = file_option(*options); !refused.empty()) {
        report(error, error_size, std::format("{} options are not available here", refused));
        return -1;
    }
    nyav2::EncoderConfig config = options->config;
    config.width = info->width;
    config.height = info->height;
    config.format = *format;
    config.bit_depth = *depth;
    config.frame_rate_num = info->frame_rate_num;
    config.frame_rate_den = info->frame_rate_den;
    config.picture_count = info->picture_count;
    auto created = nyav2::Encoder::create(config);
    if (!created) {
        report(error, error_size, nyav2::config_error_message(created.error()));
        return -1;
    }
    *out = new NyAv2Encoder{
        .encoder = std::move(*created),
        .bytes_per_sample = info->bytes_per_sample,
        .finished = false,
        .ended = false,
        .packet = std::nullopt,
    };
    return 0;
}

extern "C" void nyav2_encoder_close(NyAv2Encoder** encoder) {
    delete *encoder;
    *encoder = nullptr;
}

extern "C" int nyav2_encoder_send_picture(
    NyAv2Encoder* encoder,
    void const* const* planes,
    ptrdiff_t const* strides,
    int force_key
) {
    if (encoder->finished) {
        return -1;
    }
    nyav2::PicturePtr picture = encoder->encoder->acquire_picture();
    nyav2::Picture& source = picture->source;
    for (int i = 0; i < source.plane_count(); ++i) {
        copy_plane(source.plane(i), planes[i], strides[i], encoder->bytes_per_sample);
    }
    picture->force_key = force_key != 0;
    encoder->encoder->submit(std::move(picture));
    return 0;
}

extern "C" void nyav2_encoder_finish(NyAv2Encoder* encoder) {
    if (!encoder->finished) {
        encoder->finished = true;
        encoder->encoder->finish();
    }
}

extern "C" int nyav2_encoder_receive_packet(NyAv2Encoder* encoder, NyAv2Packet* packet, int wait) {
    if (encoder->ended) {
        return -1;
    }
    bool const blocking = wait != 0 || encoder->finished;
    encoder->packet =
        blocking ? encoder->encoder->next_packet() : encoder->encoder->try_next_packet();
    if (!encoder->packet) {
        // Before `finish` the queue stays open, so a blocking wait returns a packet.
        encoder->ended = blocking;
        return blocking ? -1 : 0;
    }
    nyav2::Packet const& out = *encoder->packet;
    *packet = {
        .data = out.data.data(),
        .size = out.data.size(),
        .decode_order = out.decode_order,
        .display_order = out.display_order,
        .key = out.type == nyav2::FrameType::Key ? 1 : 0,
    };
    return 1;
}
