#include "Codec/prediction_structure.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>
#include <vector>

namespace {

using nyav2::MiniGopEntry;
using nyav2::PredictionStructure;

// Codes three mini-GOPs in a row against a model of the decoded picture buffer. Every picture
// a picture refers to must be in the buffer when that picture is decoded.
void references_are_in_the_buffer(int levels) {
    PredictionStructure const structure = PredictionStructure::hierarchical(levels);
    int const size = structure.size();
    CHECK(structure.levels() == levels);
    CHECK(size == nyav2::mini_gop_size(levels));

    // Display order of the picture each slot holds; -1 for an empty slot.
    std::array<int, nyav2::reference_slot_count> slots{};
    slots.fill(-1);
    int base_parity = 0;
    slots[static_cast<size_t>(nyav2::reference_slot(0, base_parity))] = 0; // key picture
    base_parity = 1 - base_parity;

    for (int gop = 0; gop < 3; ++gop) {
        int const base = gop * size;
        std::vector<int> seen;
        for (MiniGopEntry const& entry : structure.entries()) {
            CHECK(entry.offset >= 1);
            CHECK(entry.offset <= size);
            CHECK(std::cmp_less(entry.temporal_layer, levels));
            seen.push_back(entry.offset);
            CHECK(!entry.reference_offsets.empty());
            for (int const offset : entry.reference_offsets) {
                CHECK(offset >= 0);
                CHECK(offset <= size);
                CHECK(offset != entry.offset);
                CHECK(std::ranges::contains(slots, base + offset));
            }
            if (entry.is_reference) {
                auto const slot =
                    static_cast<size_t>(nyav2::reference_slot(entry.temporal_layer, base_parity));
                CHECK(slot < slots.size());
                slots[slot] = base + entry.offset;
                if (entry.temporal_layer == 0) {
                    base_parity = 1 - base_parity;
                }
            }
        }
        // Each picture of the mini-GOP is coded once.
        std::ranges::sort(seen);
        for (int i = 0; i < size; ++i) {
            CHECK(seen[static_cast<size_t>(i)] == i + 1);
        }
    }
}

void shape_of_the_structure() {
    PredictionStructure const structure = PredictionStructure::hierarchical(4);
    std::vector<int> order;
    for (MiniGopEntry const& entry : structure.entries()) {
        order.push_back(entry.offset);
    }
    CHECK((order == std::vector<int>{8, 4, 2, 1, 3, 6, 5, 7}));
    // The base-layer picture comes first and refers to the previous one.
    MiniGopEntry const& base = structure.entries().front();
    CHECK(base.temporal_layer == 0);
    CHECK(base.is_reference);
    CHECK(base.reference_offsets.size() == 1);
    CHECK(base.reference_offsets[0] == 0);
    // The top layer is not referred to; the picture in the middle is.
    CHECK(structure.entries()[1].temporal_layer == 1);
    CHECK(structure.entries()[1].is_reference);
    CHECK(structure.entries()[3].temporal_layer == 3);
    CHECK(!structure.entries()[3].is_reference);

    PredictionStructure const flat = PredictionStructure::hierarchical(1);
    CHECK(flat.size() == 1);
    CHECK(flat.entries().front().is_reference);
}

} // namespace

int main() {
    for (int levels = 1; levels <= nyav2::max_hierarchical_levels; ++levels) {
        references_are_in_the_buffer(levels);
    }
    shape_of_the_structure();
    return check_result();
}
