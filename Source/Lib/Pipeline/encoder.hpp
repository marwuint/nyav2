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

// The encoder as one application thread drives it:
//
//     while there is input:  picture = acquire_picture(); fill picture->source; submit(picture)
//     finish()
//     while next_packet() returns a packet: write it
//
// `next_packet` may be called at any time from that thread or from a second one.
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

    // A free input picture. Blocks while every picture is in the pipeline, which is how the
    // encoder slows the application down to its own pace.
    [[nodiscard]] PicturePtr acquire_picture() NY_PRE(!finished_);

    // Queues the next picture in display order.
    void submit(PicturePtr picture) NY_PRE(!finished_) NY_PRE(static_cast<bool>(picture));

    // No picture follows.
    void finish() NY_PRE(!finished_);

    // The next packet in decode order. Blocks until it exists. Empty after the last packet
    // of a finished stream.
    [[nodiscard]] std::optional<Packet> next_packet();

    // The next reconstructed picture, in the order the pictures finished, which is not display
    // order. Does not block: empty when none is ready. After `next_packet` has returned empty,
    // every reconstruction is ready. Always empty unless `create` was asked for them.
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
