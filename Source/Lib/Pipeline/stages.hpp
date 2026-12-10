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

// Every pooled object of one encoder. Allocated once, at start.
struct EncoderPools {
    [[nodiscard]] static std::expected<std::unique_ptr<EncoderPools>, ConfigError> create(
        SequenceControl const& sequence
    );

    // `sources` and `buffers` are the picture buffers of the input and reconstruction pools,
    // `cdef_frames` one picture without a border per coding state, and `filtered` those of the
    // temporal filter.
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
    // The pictures the temporal filter writes (Codec/temporal_filter.hpp); none without it.
    ObjectPool<Picture> filter_buffers;
};

// What a stage may reach besides the picture it is given.
struct StageContext {
    SequenceControl const& sequence;
    EncoderPools& pools;
    Pipeline& pipeline;
    PacketQueue& output;
    // Where the last in-loop filter copies each reconstruction. Null: nobody asked for them.
    ReconstructionQueue* reconstructions;
};

// Builds every stage and installs it in `context.pipeline`.
void install_stages(StageContext const& context);

// One function per source file of stages; `install_stages` calls them.
void install_analysis_stages(StageContext const& context);
void install_picture_manager(StageContext const& context);
void install_coding_stages(StageContext const& context);

} // namespace nyav2
