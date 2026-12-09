#pragma once

#include "Codec/prediction_structure.hpp"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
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

// Unbounded queue from the packetization stage to the application thread.
class PacketQueue {
  public:
    void push(Packet packet) {
        {
            std::scoped_lock const lock(mutex_);
            packets_.push_back(std::move(packet));
        }
        changed_.notify_one();
    }

    // No packet follows.
    void close() {
        {
            std::scoped_lock const lock(mutex_);
            closed_ = true;
        }
        changed_.notify_all();
    }

    // Blocks until a packet is there. Empty once the queue is closed and drained.
    [[nodiscard]] std::optional<Packet> pop() {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [this] {
            return !packets_.empty() || closed_;
        });
        if (packets_.empty()) {
            return std::nullopt;
        }
        Packet packet = std::move(packets_.front());
        packets_.pop_front();
        return packet;
    }

  private:
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Packet> packets_;
    bool closed_ = false;
};

} // namespace nyav2
