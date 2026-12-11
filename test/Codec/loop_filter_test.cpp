#include "Codec/loop_filter.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"
#include "Common/picture.hpp"
#include "Runtime/object_pool.hpp"
#include "check.hpp"

#include <algorithm>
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

// The same +3 correction applies to opposite halves of two pictures. Keep the
// table from the first picture and signal fresh switches on the second.
void ccso_switches_and_reuse() {
    EncoderConfig config;
    config.width = 512;
    config.height = 64;
    config.superblock_size = 64;
    config.thread_count = 1;
    config.filters.ccso_modes = {CcsoMode::Band, CcsoMode::Off, CcsoMode::Off};
    auto const sequence = SequenceControl::create(config);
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
    ObjectPool<Picture> buffers(1, [&](size_t) {
        return make_picture(sequence->border);
    });
    ObjectPool<nyav2::ReferenceEntry> references(1, [&](size_t) {
        return nyav2::ReferenceEntry(*sequence);
    });
    PictureControl picture(*sequence, make_picture(sequence->border), 0);
    picture.coding = states.try_acquire();
    picture.reconstruction = buffers.try_acquire();
    picture.reference = references.try_acquire().share();
    picture.features.ccso_level = 2;
    picture.rdmult = 2048;
    auto& state = picture.coding->filters;
    auto const decide = [&](size_t active) {
        nyav2::choose_loop_filters(*sequence, picture);
        for (int y = 0; y < config.height; ++y) {
            std::ranges::fill(picture.reconstruction->coded_plane(0).row(y), 80);
            std::ranges::fill(state.cdef_frame.coded_plane(0).row(y), 80);
            auto const src = picture.source.coded_plane(0).row(y);
            std::ranges::fill(src, 80);
            std::ranges::fill(src.subspan(active * 256, 256), 83);
        }
        state.ccso_search.measure(*sequence, picture, 0);
        state.ccso_search.decide(*sequence, picture);
        auto const& flags = state.params.ccso_blk[0];
        CHECK(flags.size() == 2);
        if (flags.size() == 2) {
            CHECK(flags[active] == 1);
            CHECK(flags[1 - active] == 0);
        }
    };
    decide(0);
    auto const& params = state.params.ccso;
    CHECK(params.has_value());
    if (params) {
        CHECK(params->planes[0].has_value());
        CHECK(!params->reuse[0].params);
    }
    picture.references.emplace_back(picture.reference);
    picture.reference.reset();
    picture.type = nyav2::FrameType::Inter;
    picture.frame.derived.num_total_refs = 1;
    picture.frame.context.slots[0].emplace();
    decide(1);
    CHECK(params.has_value());
    if (params) {
        CHECK(params->reuse[0].params);
        CHECK(params->reuse[0].ref == 0);
    }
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
    // A GDF block spans two superblock rows here. The first block gains from
    // QC 3 only when both rows count. The other blocks would lose with it.
    picture.features.gdf_level = 2;
    picture.rdmult = 2048;
    nyav2::choose_loop_filters(*sequence, picture);
    auto& search = picture.coding->filters.gdf_search;
    CHECK(params.gdf_block_size == 128);
    CHECK(search.rows.size() == 40);
    for (auto& costs : search.rows) {
        costs[3][2] = 100;
    }
    search.rows[5][3][2] = -500;
    search.rows[1][0][0] = -200;
    search.decide(*sequence, picture);
    CHECK(params.gdf.has_value());
    if (params.gdf) {
        CHECK(params.gdf->per_block);
        CHECK(params.gdf->pic_qc_idx == 3);
        CHECK(params.gdf->pic_scale_idx == 2);
    }
    CHECK(params.gdf_blocks.front() == 1);
    CHECK(params.gdf_blocks[1] == 0);
    nyav2::choose_loop_filters(*sequence, picture);
    search.decide(*sequence, picture);
    CHECK(!params.gdf);
    picture.coding.reset();
}

// Three units that need a fitted correction, the fixed PC filter, and no
// correction respectively. The second picture can copy the first one's fit.
void restoration_switches_and_reuse() {
    EncoderConfig config;
    config.width = 192;
    config.height = 64;
    config.superblock_size = 64;
    config.thread_count = 1;
    auto const sequence = SequenceControl::create(config);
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
    ObjectPool<nyav2::ReferenceEntry> references(1, [&](size_t) {
        return nyav2::ReferenceEntry(*sequence);
    });
    PictureControl picture(*sequence, make_picture(sequence->border), 0);
    picture.coding = states.try_acquire();
    picture.reference = references.try_acquire().share();
    picture.features.restoration_level = 2;
    picture.qindex = 100;
    picture.rdmult = 2048;
    auto& state = picture.coding->filters;
    auto const decide = [&] {
        nyav2::choose_loop_filters(*sequence, picture);
        auto& search = state.restoration_search;
        auto& data = search.planes[0];
        CHECK(data.switches.size() == 3);
        // 4096 samples with feature 128 and target correction 4.
        auto& stats = data.stats[0];
        stats.samples = 4096;
        stats.e[0] = stats.samples * 128 * 128;
        stats.b[0] = stats.samples * 128 * 4;
        data.pc_delta[1] = -10000;
        search.decide(*sequence, picture);
    };
    decide();
    auto const& header = state.params.restoration;
    CHECK(header.types[0] == RestorationType::Switchable);
    auto const& plane = state.params.restoration_units.planes[0];
    CHECK(plane.frame_filters_on);
    CHECK(plane.frame_filters[0][0] == 4);
    CHECK(plane.unit(0, 0).type == RestorationType::WienerNonsep);
    CHECK(plane.unit(0, 1).type == RestorationType::PcWiener);
    CHECK(plane.unit(0, 2).type == RestorationType::None);
    CHECK(!header.temporal_ref[0]);
    picture.references.emplace_back(picture.reference);
    picture.reference.reset();
    picture.type = nyav2::FrameType::Inter;
    picture.frame.derived.num_total_refs = 1;
    picture.frame.context.slots[0].emplace();
    decide();
    CHECK(header.temporal_ref[0] == 0);
    CHECK(plane.frame_filters[0][0] == 4);
}

} // namespace

int main() {
    ccso_switches_and_reuse();
    neighbouring_units_differ();
    restoration_switches_and_reuse();
    return check_result();
}
