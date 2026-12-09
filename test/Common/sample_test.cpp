#include "Common/sample.hpp"
#include "check.hpp"

#include <array>

int main() {
    using namespace nyav2;
    CHECK(max_sample(BitDepth::Ten) == 1023);
    CHECK(bit_count(BitDepth::Twelve) == 12);

    std::array<Sample, 12> pixels{};
    for (size_t i = 0; i < pixels.size(); ++i) {
        pixels.at(i) = static_cast<Sample>(i);
    }
    PlaneView const plane{pixels.data(), 4, 4, 3};
    ConstPlaneView const inner = plane.subview(1, 1, 2, 2);
    CHECK(inner.row(0)[0] == 5);
    CHECK(inner.row(1)[1] == 10);
    CHECK(inner.row(1).size() == 2);
    return check_result();
}
