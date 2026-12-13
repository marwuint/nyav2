#pragma once

#include "Codec/sequence_control.hpp"
#include "Globals/contracts.hpp"
#include "Pipeline/packet.hpp"
#include "Pipeline/pipeline.hpp"
#include "Pipeline/reconstruction.hpp"
#include "Pipeline/stage.hpp"
#include "Pipeline/stages.hpp"
#include "Runtime/task_pool.hpp"

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>

namespace nyav2 {

// `next_packet` may be called at any time from the driving thread or from a second one.
class Encoder {
  public:
    [[nodiscard]] static std::expected<std::unique_ptr<Encoder>, ConfigError> create(
        EncoderConfig const& config,
        ReconstructionOutput reconstruction_output = ReconstructionOutput::Disabled
    );

    Encoder(Encoder const&) = delete;
    Encoder& operator=(Encoder const&) = delete;
    Encoder(Encoder&&) = delete;
    Encoder& operator=(Encoder&&) = delete;

    // Finishes the stream if the caller did not, and waits for the pictures in flight.
    ~Encoder();

    [[nodiscard]] SequenceControl const& sequence() const {
        return sequence_;
    }

    // Blocks while every picture is in the pipeline.
    [[nodiscard]] PicturePtr acquire_picture() NY_PRE(!finished_);

    // Queues the next picture in display order.
    void submit(PicturePtr picture) NY_PRE(!finished_) NY_PRE(static_cast<bool>(picture));

    void finish() NY_PRE(!finished_);

    // Decode order. Blocks until a packet exists; empty after the last packet of a finished
    // stream.
    [[nodiscard]] std::optional<Packet> next_packet();

    // `next_packet` without blocking: empty when no packet is ready yet.
    [[nodiscard]] std::optional<Packet> try_next_packet();

    // Finish order, not display order, and it does not block. Empty when none is ready, unless
    // `create` was asked for them; after `next_packet` returns empty, every one is ready.
    [[nodiscard]] std::optional<ReconstructedPicture> next_reconstruction();

  private:
    Encoder(
        SequenceControl sequence,
        std::unique_ptr<EncoderPools> pools,
        ReconstructionOutput reconstruction_output
    );

    SequenceControl sequence_;
    std::unique_ptr<EncoderPools> pools_;
    PacketQueue output_;
    ReconstructionQueue reconstructions_;
    TaskPool tasks_;
    Pipeline pipeline_;
    CflFilter cfl_filter_ = CflFilter::Default;
    IntraEdges intra_edges_{};
    int64_t submitted_ = 0;
    bool finished_ = false;
    bool drained_ = false;
};

} // namespace nyav2
