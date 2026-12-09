#include "Pipeline/stages.hpp"

#include <utility>
#include <vector>

namespace nyav2 {

namespace {

// Allocates `count` picture buffers of the sequence's format, or nothing.
[[nodiscard]] std::expected<std::vector<Picture>, ConfigError> allocate_pictures(
    SequenceControl const& sequence,
    size_t count
) {
    std::vector<Picture> pictures;
    pictures.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        auto picture =
            Picture::create(sequence.width, sequence.height, sequence.format, sequence.border);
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
    std::vector<Picture>& buffers
)
    : reconstructions(
          buffers.size(),
          [&](size_t index) {
              return std::move(buffers[index]);
          }
      )
    , reference_entries(
          sequence.reference_entry_count,
          [](size_t) -> ReferenceEntry {
              return {};
          }
      )
    , coding_states(
          sequence.coding_state_count,
          [&](size_t) {
              return CodingState(sequence);
          }
      )
    , pictures(sources.size(), [&](size_t index) {
        return PictureControl(sequence, std::move(sources[index]), static_cast<int>(index));
    }) {}

std::expected<std::unique_ptr<EncoderPools>, ConfigError> EncoderPools::create(
    SequenceControl const& sequence
) {
    auto sources = allocate_pictures(sequence, sequence.picture_count);
    auto buffers = allocate_pictures(sequence, sequence.reconstruction_count);
    if (!sources || !buffers) {
        return std::unexpected(ConfigError::OutOfMemory);
    }
    return std::make_unique<EncoderPools>(sequence, *sources, *buffers);
}

void install_stages(StageContext const& context) {
    install_analysis_stages(context);
    install_picture_manager(context);
    install_coding_stages(context);
}

} // namespace nyav2
