#include "Pipeline/stages.hpp"

#include "Codec/temporal_filter.hpp"

#include <utility>
#include <vector>

namespace nyav2 {

namespace {

constexpr size_t filter_buffer_count = 2;

// Allocates `count` picture buffers of the sequence's size and format, or nothing.
[[nodiscard]] std::expected<std::vector<Picture>, ConfigError> allocate_pictures(
    SequenceControl const& sequence,
    size_t count,
    int border
) {
    std::vector<Picture> pictures;
    pictures.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        auto picture = Picture::create(sequence.width, sequence.height, sequence.format, border);
        if (!picture) {
            return std::unexpected(ConfigError::OutOfMemory);
        }
        pictures.push_back(std::move(*picture));
    }
    return pictures;
}

} // namespace

EncoderPools::EncoderPools(
    SequenceControl const& sequence,
    std::vector<Picture>& sources,
    std::vector<Picture>& buffers,
    std::vector<Picture>& cdef_frames,
    std::vector<Picture>& filtered
)
    : reconstructions(
          buffers.size(),
          [&](size_t index) {
              return std::move(buffers[index]);
          }
      )
    , reference_entries(
          sequence.reference_entry_count,
          [&](size_t) {
              return ReferenceEntry(sequence);
          }
      )
    , coding_states(
          sequence.coding_state_count,
          [&](size_t index) {
              return CodingState(sequence, std::move(cdef_frames[index]));
          }
      )
    , pictures(
          sources.size(),
          [&](size_t index) {
              return PictureControl(sequence, std::move(sources[index]), static_cast<int>(index));
          }
      )
    , filter_buffers(filtered.size(), [&](size_t index) {
        return std::move(filtered[index]);
    }) {}

std::expected<std::unique_ptr<EncoderPools>, ConfigError> EncoderPools::create(
    SequenceControl const& sequence
) {
    auto sources = allocate_pictures(sequence, sequence.picture_count, sequence.border);
    auto buffers = allocate_pictures(sequence, sequence.reconstruction_count, sequence.border);
    // CdefFrame of each coding state (`LoopFilterState`), read and written without a border.
    auto cdef_frames = allocate_pictures(sequence, sequence.coding_state_count, 0);
    // The picture manager waits for one before it starts a picture the filter filters, and the
    // filter returns one once the picture's source is the filtered one, before the picture is
    // coded. Two let a key and the base-layer picture after it, which are next to each other in
    // decode order, be filtered at once.
    auto filtered = allocate_pictures(
        sequence,
        temporal_filter_enabled(sequence) ? filter_buffer_count : 0,
        sequence.border
    );
    if (!sources || !buffers || !cdef_frames || !filtered) {
        return std::unexpected(ConfigError::OutOfMemory);
    }
    return std::make_unique<EncoderPools>(sequence, *sources, *buffers, *cdef_frames, *filtered);
}

void install_stages(StageContext const& context) {
    install_analysis_stages(context);
    install_picture_manager(context);
    install_coding_stages(context);
}

} // namespace nyav2
