#pragma once

#include "Codec/sequence_control.hpp"

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

namespace nyav2 {

// What `nyav2enc` was asked to do.
struct EncodeOptions {
    std::string input_path;
    // Write the stream here as IVF. Empty: do not write it.
    std::string output_path;
    // Size, format, bit depth and frame rate come from the input file, not from here.
    EncoderConfig config;
    // Stop after this many pictures. 0: encode the whole file.
    int64_t frame_limit = 0;
    // Print one line per packet.
    bool verbose = false;
    // Write the reconstruction of every picture here, in display order, as raw planar frames:
    // 8-bit samples as bytes, other depths as 16-bit little-endian. Empty: do not write it.
    std::string reconstruction_path;
    // Decision maps to search with (the `map` policy), in the format of
    // `Codec/decision_map.hpp`. Empty: none.
    std::string decision_map_input;
    // Write the policy's answers here as decision maps, which `decision_map_input` replays.
    // Empty: do not record them.
    std::string decision_map_output;
    // Write the decision log here as tab-separated text. Empty: do not write it.
    std::string decision_log_path;
    // Write the pass statistics here (Codec/first_pass.hpp). Empty: do not write them.
    std::string stats_path;
    // Read a previous encode's --stats for two-pass VBR.
    std::string stats_input;
    // Pictures, by display order, to code as key pictures.
    std::vector<int64_t> forced_keys;
    // `--tbr` and `--mbr` as given, in bits per second, 0 when absent. `parse_options` settles
    // them with `--rc` into `config.rate_control_mode` and `config.bitrate`, whatever the
    // order of the three on the command line; `encode_file` reads only `config`.
    int64_t target_bitrate = 0;
    int64_t max_bitrate = 0;
    bool initial_buffer_set = false;
};

struct EncodeSummary {
    int64_t pictures = 0;
    double seconds = 0.0;
    int thread_count = 0;
    // Bytes of every packet, without the IVF framing.
    int64_t bytes = 0;
    // Hash over every packet. Equal for every thread count.
    uint64_t stream_digest = 0;
    // Whether the stream is a function of the input and the options on every machine.
    bool reproducible = true;
};

// Parses the command line, without the program name. The error is a message for the user.
[[nodiscard]] std::expected<EncodeOptions, std::string> parse_options(
    std::span<char const* const> arguments
);

[[nodiscard]] std::string usage();

// Reads a Y4M file and pushes every picture through the encoder.
[[nodiscard]] std::expected<EncodeSummary, std::string> encode_file(EncodeOptions const& options);

} // namespace nyav2
