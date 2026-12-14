#pragma once

#include "Bitstream/bit_writer.hpp"
#include "Globals/contracts.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace nyav2 {

// obu_type, Table 6.1 of the AV2 spec. 0 and 26..31 are reserved and cannot be written.
enum class ObuType : uint8_t {
    SequenceHeader = 1,
    TemporalDelimiter = 2,
    MultiFrameHeader = 3,
    ClosedLoopKey = 4,
    OpenLoopKey = 5,
    LeadingTileGroup = 6,
    RegularTileGroup = 7,
    MetadataShort = 8,
    MetadataGroup = 9,
    Switch = 10,
    LeadingSef = 11,
    RegularSef = 12,
    LeadingTip = 13,
    RegularTip = 14,
    BufferRemovalTiming = 15,
    LayerConfigurationRecord = 16,
    AtlasSegment = 17,
    OperatingPointSet = 18,
    BridgeFrame = 19,
    MultiStreamDecoderOperation = 20,
    RasFrame = 21,
    QuantizationMatrix = 22,
    FilmGrain = 23,
    ContentInterpretation = 24,
    Padding = 25,
};

inline constexpr uint8_t max_tlayer_id = 3;
inline constexpr uint8_t max_mlayer_id = 7;
inline constexpr uint8_t global_xlayer_id = 31;

// Largest value the AV2 leb128 obu_size field may carry.
inline constexpr uint64_t max_leb128_value = UINT32_MAX;

[[nodiscard]] constexpr bool is_valid_obu_type(ObuType const type) {
    return static_cast<uint8_t>(type) >= static_cast<uint8_t>(ObuType::SequenceHeader)
           && static_cast<uint8_t>(type) <= static_cast<uint8_t>(ObuType::Padding);
}

// Typed fields of obu_header(). `obu_header_extension_flag` is derived: it is set exactly when
// the layer ids differ from what the decoder infers without the extension byte.
struct ObuHeader {
    ObuType type = ObuType::TemporalDelimiter;
    uint8_t tlayer_id = 0;
    uint8_t mlayer_id = 0;
    uint8_t xlayer_id = global_xlayer_id;

    [[nodiscard]] constexpr bool is_global_type() const {
        return type == ObuType::TemporalDelimiter || type == ObuType::MultiStreamDecoderOperation;
    }

    // obu_header_extension_flag
    [[nodiscard]] constexpr bool has_extension() const {
        uint8_t const inferred_xlayer_id = is_global_type() ? global_xlayer_id : uint8_t{0};
        return mlayer_id != 0 || xlayer_id != inferred_xlayer_id;
    }

    // Header size in bytes: 1, or 2 with the extension byte.
    [[nodiscard]] constexpr size_t size() const {
        return has_extension() ? 2 : 1;
    }

    // Layer ids in range, and the bitstream conformance rules of spec section 6.2.2:
    // the global layer carries tlayer 0 and mlayer 0, and temporal delimiter and MSDO OBUs
    // always live on it.
    [[nodiscard]] constexpr bool is_valid() const {
        if (!is_valid_obu_type(type) || tlayer_id > max_tlayer_id || mlayer_id > max_mlayer_id
            || xlayer_id > global_xlayer_id) {
            return false;
        }
        if (is_global_type() && xlayer_id != global_xlayer_id) {
            return false;
        }
        return xlayer_id != global_xlayer_id || (tlayer_id == 0 && mlayer_id == 0);
    }
};

// obu_header(): one byte, plus the extension byte when `header.has_extension()`.
void write_obu_header(BitWriter& writer, ObuHeader const& header) NY_PRE(header.is_valid());

// 1 to 10 bytes; AV2 bitstreams use at most 5.
[[nodiscard]] size_t leb128_size(uint64_t value);

// Appends `value` as leb128.
void write_leb128(std::vector<uint8_t>& out, uint64_t value) NY_PRE(value <= max_leb128_value);

// Appends one complete OBU: leb128 obu_size (header bytes plus payload bytes, as in the spec's
// open_bitstream_unit(sz)), the header, then `payload` verbatim, including any trailing bits.
void write_obu(
    std::vector<uint8_t>& out,
    ObuHeader const& header,
    std::span<uint8_t const> payload
) NY_PRE(header.is_valid()) NY_PRE(header.size() + payload.size() <= max_leb128_value);

// AV2 spec 5.15 and 6.14. A progressive stream can signal either field independently.
struct ColorDescription {
    uint8_t primaries;
    uint8_t transfer;
    uint8_t matrix;
    bool full_range;
};

struct ContentInterpretation {
    std::optional<ColorDescription> color;
    std::optional<uint8_t> chroma_position;
};

// Appends nothing when neither field is specified.
void write_content_interpretation_obu(
    std::vector<uint8_t>& out,
    ContentInterpretation const& info
) NY_PRE(!info.chroma_position || *info.chroma_position <= 5);

} // namespace nyav2
