#pragma once

#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"
#include "Common/picture.hpp"
#include "Pipeline/packet.hpp"
#include "Pipeline/pipeline.hpp"
#include "Pipeline/reconstruction.hpp"
#include "Pipeline/stage.hpp"
#include "Runtime/object_pool.hpp"

#include <expected>
#include <memory>
#include <vector>

namespace nyav2 {

// Allocated once, at start.
struct EncoderPools {
    [[nodiscard]] static std::expected<std::unique_ptr<EncoderPools>, ConfigError> create(
        SequenceControl const& sequence
    );

    // `sources` and `buffers` are the input and reconstruction pictures. `cdef_frames` has no
    // border.
    EncoderPools(
        SequenceControl const& sequence,
        std::vector<Picture>& sources,
        std::vector<Picture>& buffers,
        std::vector<Picture>& cdef_frames,
        std::vector<Picture>& filtered
    );

    ObjectPool<Picture> reconstructions;
    ObjectPool<ReferenceEntry> reference_entries;
    ObjectPool<CodingState> coding_states;
    ObjectPool<PictureControl> pictures;
    // Pictures the temporal filter writes (Codec/temporal_filter.hpp); none without it.
    ObjectPool<Picture> filter_buffers;
};

struct StageContext {
    SequenceControl const& sequence;
    EncoderPools& pools;
    Pipeline& pipeline;
    PacketQueue& output;
    // Null: nobody asked for reconstructions.
    ReconstructionQueue* reconstructions;
};

void install_stages(StageContext const& context);

void install_analysis_stages(StageContext const& context);
void install_picture_manager(StageContext const& context);
void install_coding_stages(StageContext const& context);

} // namespace nyav2
