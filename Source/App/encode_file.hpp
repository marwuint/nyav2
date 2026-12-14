#pragma once

#include "Codec/sequence_control.hpp"

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

namespace nyav2 {

struct EncodeOptions {
    std::string input_path;
    // IVF. Empty: do not write the stream.
    std::string output_path;
    // Size, format, bit depth and frame rate come from the input file, not from here.
    EncoderConfig config;
    // 0: encode the whole file.
    int64_t frame_limit = 0;
    bool verbose = false;
    // Display order, raw planar: bytes at 8-bit, 16-bit little-endian otherwise. Empty: do not
    // write it.
    std::string reconstruction_path;
    // Decision maps for the `map` policy (Codec/decision_map.hpp). Empty: none.
    std::string decision_map_input;
    // Decision maps `decision_map_input` replays. Empty: do not record them.
    std::string decision_map_output;
    // Tab-separated text. Empty: do not write it.
    std::string decision_log_path;
    // Prefix of the training row files, one per kind: <prefix>.<kind>.bin.
    std::string search_labels_prefix;
    // Pass statistics (Codec/first_pass.hpp). Empty: do not write them.
    std::string stats_path;
    // A previous encode's --stats for two-pass VBR.
    std::string stats_input;
    // Display order of pictures to code as keys.
    std::vector<int64_t> forced_keys;
    // Bits per second, 0 when absent. `parse_options` settles them with `--rc` into `config`,
    // in any command-line order; `encode_file` reads only `config`.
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
    // Hash over every packet, equal for every thread count.
    uint64_t stream_digest = 0;
    // Whether the stream is a function of the input and the options on every machine.
    bool reproducible = true;
};

// Parses the command line, without the program name. The error is a message for the user.
[[nodiscard]] std::expected<EncodeOptions, std::string> parse_options(
    std::span<char const* const> arguments
);

// `parse_options` without the input file, for the library (Source/API/nyav2.h).
[[nodiscard]] std::expected<EncodeOptions, std::string> parse_encoder_options(
    std::span<char const* const> arguments
);

[[nodiscard]] std::string usage();

// Reads a Y4M file and pushes every picture through the encoder.
[[nodiscard]] std::expected<EncodeSummary, std::string> encode_file(EncodeOptions const& options);

} // namespace nyav2
