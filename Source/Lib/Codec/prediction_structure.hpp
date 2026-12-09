#pragma once

#include "Globals/contracts.hpp"

#include <cstdint>
#include <inplace_vector>
#include <span>
#include <vector>

namespace nyav2 {

enum class FrameType : uint8_t {
    Key,
    Inter,
};

inline constexpr int max_hierarchical_levels = 6;
// Slots of the decoded picture buffer.
inline constexpr int reference_slot_count = 8;
// References one picture may name.
inline constexpr int max_references = 7;

// One picture of a mini-GOP. Offsets count pictures in display order from the previous
// base-layer picture: offset 0 is that picture, offset `size()` is this mini-GOP's own
// base-layer picture. References are named by offset, never by slot number.
struct MiniGopEntry {
    int offset = 0;
    uint8_t temporal_layer = 0;
    // False for a picture no other picture refers to.
    bool is_reference = true;
    std::inplace_vector<int, 2> reference_offsets;
};

// Pictures in a mini-GOP of `levels` temporal layers.
[[nodiscard]] constexpr int mini_gop_size(int levels) NY_PRE(
    levels >= 1 && levels <= max_hierarchical_levels
) {
    return static_cast<int>(1U << static_cast<unsigned>(levels - 1));
}

// A hierarchical mini-GOP: which pictures it has, the order they are coded in, and what each
// one refers to.
class PredictionStructure {
  public:
    // `levels` temporal layers; the mini-GOP has 2^(levels-1) pictures. With one level every
    // picture is a base-layer picture that refers to the one before it.
    [[nodiscard]] static PredictionStructure hierarchical(int levels) NY_PRE(
        levels >= 1 && levels <= max_hierarchical_levels
    );

    [[nodiscard]] int levels() const {
        return levels_;
    }

    // Pictures per mini-GOP.
    [[nodiscard]] int size() const {
        return static_cast<int>(entries_.size());
    }

    // In decode order. The base-layer picture comes first.
    [[nodiscard]] std::span<MiniGopEntry const> entries() const {
        return entries_;
    }

  private:
    int levels_ = 1;
    std::vector<MiniGopEntry> entries_;
};

// Slot of the decoded picture buffer a reference picture is stored in. The base layer
// alternates between two slots, so the previous base-layer picture stays available while the
// current mini-GOP is coded. Each higher layer has one slot. `base_parity` is 0 or 1.
[[nodiscard]] constexpr int reference_slot(int temporal_layer, int base_parity) NY_PRE(
    temporal_layer >= 0 && temporal_layer < max_hierarchical_levels
) NY_PRE(base_parity == 0 || base_parity == 1) {
    return temporal_layer == 0 ? base_parity : temporal_layer + 1;
}

} // namespace nyav2
