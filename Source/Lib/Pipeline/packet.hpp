#pragma once

#include "Codec/prediction_structure.hpp"
#include "Pipeline/output_queue.hpp"

#include <cstdint>
#include <vector>

namespace nyav2 {

// One coded picture, as the encoder hands it to the application. Packets leave in decode order.
struct Packet {
    int64_t decode_order = 0;
    int64_t display_order = 0;
    FrameType type = FrameType::Key;
    uint8_t temporal_layer = 0;
    int qindex = 0;
    // The bitstream of the picture. Empty until the bitstream writer exists.
    std::vector<uint8_t> data;
    // Skeleton only: a hash of everything the stages computed for this picture and for the
    // pictures before it in decode order.
    uint64_t digest = 0;
};

// From the packetization stage to the application thread.
using PacketQueue = OutputQueue<Packet>;

} // namespace nyav2
