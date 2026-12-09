#include "Codec/loop_filter.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"
#include "Common/picture.hpp"
#include "Runtime/object_pool.hpp"
#include "check.hpp"

#include <array>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

// The in-loop filter parameters an encoder without a parameter search signals. Each per-unit
// choice follows from the unit's position, and must differ from unit to unit: otherwise the
// stream would not exercise the per-unit syntax, its contexts and the filters' unit handling,
// and the conformance test would pass without covering them.

namespace {

using nyav2::CcsoMode;
using nyav2::CodingState;
using nyav2::EncoderConfig;
using nyav2::LoopFilterParams;
using nyav2::LrPlaneParams;
using nyav2::LrUnit;
using nyav2::ObjectPool;
using nyav2::Picture;
using nyav2::PictureControl;
using nyav2::RestorationType;
using nyav2::SequenceControl;

EncoderConfig every_filter() {
    EncoderConfig config;
    config.width = 640;
    config.height = 480;
    config.superblock_size = 64;
    config.thread_count = 1;
    nyav2::LoopFilterConfig& filters = config.filters;
    filters.deblocking_delta_q = {2, -3, 4, -1};
    filters.cdef_strengths = {
        {.y_pri = 6, .y_sec = 2, .uv_pri = 3, .uv_sec = 1},
        {.y_pri = 0, .y_sec = 0, .uv_pri = 0, .uv_sec = 0},
        {.y_pri = 15, .y_sec = 4, .uv_pri = 7, .uv_sec = 4},
    };
    filters.ccso = true;
    filters.ccso_modes = {CcsoMode::Edge, CcsoMode::Band, CcsoMode::Edge};
    filters.gdf = true;
    filters.gdf_per_block = true;
    filters.restoration = true;
    filters.restoration_types = {
        RestorationType::Switchable,
        RestorationType::WienerNonsep,
        RestorationType::WienerNonsep,
    };
    return config;
}

template<typename T>
[[nodiscard]] size_t distinct(std::vector<T> const& values) {
    return std::set<T>(values.begin(), values.end()).size();
}

void check_restoration_units(LrPlaneParams const& plane, bool switchable) {
    std::set<RestorationType> types;
    std::set<std::vector<int16_t>> filters;
    for (LrUnit const& unit : plane.units) {
        types.insert(unit.type);
        if (unit.type == RestorationType::WienerNonsep) {
            filters.emplace(unit.filter.begin(), unit.filter.end());
        }
    }
    // Some units are off; with switchable, each type appears.
    CHECK(types.contains(RestorationType::None));
    CHECK(types.contains(RestorationType::WienerNonsep));
    CHECK(types.contains(RestorationType::PcWiener) == switchable);
    // Units with their own coefficients do not all share them.
    CHECK(filters.size() > 1);
}

void neighbouring_units_differ() {
    auto const sequence = SequenceControl::create(every_filter());
    CHECK(sequence.has_value());
    if (!sequence) {
        return;
    }
    auto make_picture = [&](int border) {
        auto created = Picture::create(sequence->width, sequence->height, sequence->format, border);
        CHECK(created.has_value());
        return std::move(*created);
    };
    ObjectPool<CodingState> states(1, [&](size_t) {
        return CodingState(*sequence, make_picture(0));
    });
    PictureControl picture(*sequence, make_picture(sequence->border), 0);
    picture.coding = states.try_acquire();
    picture.qindex = 100;
    nyav2::choose_loop_filters(*sequence, picture);
    LoopFilterParams const& params = picture.coding->filters.params;

    std::array<int8_t, 4> const delta_q{2, -3, 4, -1};
    CHECK(params.deblocking.delta_q == delta_q);
    CHECK(params.cdef.has_value());
    CHECK(distinct(params.cdef_idx) == 3);
    CHECK(params.ccso.has_value());
    for (std::vector<uint8_t> const& flags : params.ccso_blk) {
        CHECK(distinct(flags) == 2);
    }
    CHECK(params.gdf.has_value() && params.gdf->per_block);
    CHECK(distinct(params.gdf_blocks) == 2);
    check_restoration_units(params.restoration_units.planes[0], true);
    check_restoration_units(params.restoration_units.planes[1], false);
    check_restoration_units(params.restoration_units.planes[2], false);
    picture.coding.reset();
}

} // namespace

int main() {
    neighbouring_units_differ();
    return check_result();
}
