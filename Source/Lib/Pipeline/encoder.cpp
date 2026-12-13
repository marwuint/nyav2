#include "Pipeline/encoder.hpp"

#include "Codec/cfl_filter.hpp"

#include <utility>

namespace nyav2 {

std::expected<std::unique_ptr<Encoder>, ConfigError> Encoder::create(
    EncoderConfig const& config,
    ReconstructionOutput reconstruction_output
) {
    auto sequence = SequenceControl::create(config);
    if (!sequence) {
        return std::unexpected(sequence.error());
    }
    auto pools = EncoderPools::create(*sequence);
    if (!pools) {
        return std::unexpected(pools.error());
    }
    return std::unique_ptr<Encoder>(
        new Encoder(std::move(*sequence), std::move(*pools), reconstruction_output)
    );
}

Encoder::Encoder(
    SequenceControl sequence,
    std::unique_ptr<EncoderPools> pools,
    ReconstructionOutput reconstruction_output
)
    : sequence_(std::move(sequence))
    , pools_(std::move(pools))
    , tasks_(sequence_.thread_count)
    , pipeline_(tasks_, sequence_.picture_count) {
    install_stages({
        .sequence = sequence_,
        .pools = *pools_,
        .pipeline = pipeline_,
        .output = output_,
        .reconstructions =
            reconstruction_output == ReconstructionOutput::Enabled ? &reconstructions_ : nullptr,
    });
    // The picture manager waits for these pools.
    pools_->coding_states.set_release_listener([this] {
        pipeline_.wake(StageId::PictureManager);
    });
    pools_->reconstructions.set_release_listener([this] {
        pipeline_.wake(StageId::PictureManager);
    });
    pools_->filter_buffers.set_release_listener([this] {
        pipeline_.wake(StageId::PictureManager);
    });
}

Encoder::~Encoder() {
    if (!finished_) {
        finish();
    }
    while (!drained_) {
        static_cast<void>(next_packet());
    }
    // The last tasks still use the stages and the pools.
    tasks_.shutdown();
}

PicturePtr Encoder::acquire_picture() {
    return pools_->pictures.acquire();
}

void Encoder::submit(PicturePtr picture) {
    // Resolve the sequence choice before queueing work. No worker reads mutable
    // encoder state and repeated sequence headers carry the same choice.
    if (!sequence_.cfl_filter) {
        if (submitted_ == 0) {
            cfl_filter_ =
                choose_cfl_filter(picture->source, sequence_.bit_depth, *sequence_.kernels);
        }
        picture->cfl_filter = cfl_filter_;
    }
    if (!sequence_.intra_edges) {
        if (submitted_ == 0) {
            intra_edges_ = choose_intra_edges(
                picture->source.plane(0),
                sequence_.bit_depth,
                *sequence_.kernels
            );
        }
        picture->intra_edges = intra_edges_;
    }
    picture->display_order = submitted_++;
    pipeline_.push(std::move(picture));
}

void Encoder::finish() {
    finished_ = true;
    pipeline_.end_of_stream(submitted_);
}

std::optional<Packet> Encoder::next_packet() {
    std::optional<Packet> packet = output_.pop();
    if (!packet) {
        drained_ = true;
    }
    return packet;
}

std::optional<Packet> Encoder::try_next_packet() {
    return output_.try_pop();
}

std::optional<ReconstructedPicture> Encoder::next_reconstruction() {
    return reconstructions_.try_pop();
}

} // namespace nyav2
