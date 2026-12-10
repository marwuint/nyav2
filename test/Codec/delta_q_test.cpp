#include "Codec/delta_q.hpp"
#include "Common/qindex.hpp"
#include "Common/sample.hpp"
#include "check.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <vector>

// What the encoder promises the decoder about the quantizer indices delta q codes.
namespace {

using namespace nyav2;

constexpr std::array<BitDepth, 2> depths{BitDepth::Eight, BitDepth::Ten};

std::optional<uint8_t> res_of(std::vector<int> const& offsets) {
    std::vector<SuperblockCell> layer(offsets.size());
    for (size_t i = 0; i < offsets.size(); ++i) {
        layer[i].qindex_offset = static_cast<int8_t>(offsets[i]);
    }
    return choose_delta_q_res(layer);
}

// The coarsest step that codes every offset exactly, at most 8; none without an offset.
void the_step_divides_every_offset() {
    CHECK(!res_of({}).has_value());
    CHECK(!res_of({0, 0, 0}).has_value());
    CHECK(res_of({0, 4, -8}) == 2);
    CHECK(res_of({-12, 0}) == 2);
    CHECK(res_of({16, -32, 64}) == 3);
    CHECK(res_of({6, 3}) == 0);
    CHECK(res_of({-2}) == 1);
}

// Every target is a whole number of steps from base_q_idx inside [1, MaxQ], so the decoder's
// Clip3(1, MaxQ, CurrentQIndex + delta << delta_q_res) never clips between two of them, and it
// is the nearest such index to the offset asked for.
void targets_are_reachable_without_clipping() {
    for (BitDepth const depth : depths) {
        int const top = max_qindex(depth);
        for (int base = 1; base <= top; ++base) {
            for (int res = 0; res <= max_delta_q_res; ++res) {
                int const step = static_cast<int>(1U << static_cast<unsigned>(res));
                for (int offset = -300; offset <= 300; offset += 1) {
                    int const target = lattice_qindex(base, offset, res, depth);
                    CHECK(target >= 1);
                    CHECK(target <= top);
                    CHECK((target - base) % step == 0);
                    int const wanted = base + offset;
                    if (wanted - step >= 1 && wanted + step <= top) {
                        CHECK(std::abs(target - wanted) <= step / 2);
                    } else if (wanted < 1) {
                        CHECK(target - step < 1);
                    } else if (wanted > top) {
                        CHECK(target + step > top);
                    }
                }
            }
        }
    }
}

} // namespace

int main() {
    the_step_divides_every_offset();
    targets_are_reachable_without_clipping();
    return check_result();
}
