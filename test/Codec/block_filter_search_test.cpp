#include "Codec/block_filter_search.hpp"
#include "check.hpp"

int main() {
    using namespace nyav2;
    using enum BlockSize;
    CHECK(decision::switchable_block(Block8x8, PredictionMode::NewMv, false));
    CHECK(decision::switchable_block(Block4x8, PredictionMode::GlobalMv, false));
    CHECK(!decision::switchable_block(Block8x8, PredictionMode::GlobalMv, false));
    CHECK(!decision::switchable_block(Block32x32, PredictionMode::GlobalGlobalMv, false));
    CHECK(!decision::switchable_block(Block32x32, PredictionMode::NearNearMv, true));
    return check_result();
}
