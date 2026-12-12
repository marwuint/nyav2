#pragma once

#include "Codec/first_pass.hpp"
#include "Codec/rate_control.hpp"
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
    // What the lookahead found: whether the scene detector named the picture the first of a
    // scene, and the first pass's statistics (Codec/first_pass.hpp).
    bool scene_cut = false;
    FirstPassStats first_pass;
    // The bitstream of the picture. Empty until the bitstream writer exists.
    std::vector<uint8_t> data;
    // Skeleton only: a hash of everything the stages computed for this picture and for the
    // pictures before it in decode order.
    uint64_t digest = 0;

    friend bool operator==(Packet const&, Packet const&) = default;
};

// From the packetization stage to the application thread.
using PacketQueue = OutputQueue<Packet>;

} // namespace nyav2
