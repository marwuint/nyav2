#pragma once

#include "Codec/first_pass.hpp"
#include "Codec/rate_control.hpp"
#include "Pipeline/output_queue.hpp"

#include <cstdint>
#include <vector>

namespace nyav2 {

// Packets leave in decode order.
struct Packet {
    int64_t decode_order = 0;
    int64_t display_order = 0;
    FrameType type = FrameType::Key;
    uint8_t temporal_layer = 0;
    int qindex = 0;
    bool scene_cut = false;
    FirstPassStats first_pass;
    std::vector<uint8_t> data;
    // Hash of this picture and of the pictures before it in decode order.
    uint64_t digest = 0;

    friend bool operator==(Packet const&, Packet const&) = default;
};

using PacketQueue = OutputQueue<Packet>;

} // namespace nyav2
