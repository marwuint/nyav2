#include "Codec/loop_filter.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"
#include "Codec/speed_features.hpp"
#include "Common/picture.hpp"
#include "Runtime/object_pool.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <set>
#include <utility>
#include <vector>

// The in-loop filter parameters an encoder without a parameter search signals. Each per-unit
// choice follows from the unit's position, and must differ from unit to unit: otherwise the
// stream would not exercise the per-unit syntax, its contexts and the filters' unit handling,
// and the conformance test would pass without covering them.
//
// And the searches: what their statistics passes measure is what the filters then do to the
// picture.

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
    filters.deblocking_search = false;
    filters.cdef_search = false;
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

    // A pass with no work still finishes. Fixed parameters must survive,
    // and the next picture must see the new reference tables on all planes.
    ObjectPool<nyav2::ReferenceEntry> references(1, [&](size_t) {
        return nyav2::ReferenceEntry(*sequence);
    });
    picture.reference = references.try_acquire().share();
    for (auto& plane : picture.reference->saved_wiener) {
        plane.emplace();
    }
    auto const finish = [&](auto const& pass) {
        CHECK(pass.units(*sequence, picture) == 0);
        pass.decide(*sequence, picture);
    };
    finish(nyav2::deblock_search_pass);
    finish(nyav2::cdef_search_pass);
    finish(nyav2::ccso_search_pass);
    finish(nyav2::restoration_search_pass);
    finish(nyav2::gdf_search_pass);
    for (size_t p = 0; p < picture.reference->saved_ccso.size(); ++p) {
        CHECK(picture.reference->saved_ccso[p].has_value());
        CHECK(
            picture.reference->saved_wiener[p].has_value()
            == params.restoration.frame_filters[p].has_value()
        );
    }
    picture.reference.reset();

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

// --- The searches ------------------------------------------------------------------------------

using nyav2::BlockSize;
using nyav2::ConstPlaneView;
using nyav2::DeblockingParams;
using nyav2::EdgeDirection;
using nyav2::FilterSearchState;
using nyav2::LoopFilterState;
using nyav2::PlaneView;
using nyav2::Sample;
using nyav2::TxSize;

void fill(Picture& picture, std::mt19937& rng, int centre, int spread) {
    for (int plane = 0; plane < picture.plane_count(); ++plane) {
        PlaneView const view = picture.coded_plane(plane);
        for (int y = 0; y < view.height; ++y) {
            for (Sample& sample : view.row(y)) {
                // Steps at the 16x16 block edges, so that deblocking has something to do.
                int const block =
                    (((y / 16) * 7) + ((static_cast<int>(&sample - view.row(y).data()) / 16) * 13))
                    % 24;
                sample = static_cast<Sample>(
                    centre + block + static_cast<int>(rng() % static_cast<unsigned>(spread))
                );
            }
        }
    }
}

void copy(Picture const& from, Picture& to) {
    for (int plane = 0; plane < from.plane_count(); ++plane) {
        ConstPlaneView const src = from.coded_plane(plane);
        PlaneView const dst = to.coded_plane(plane);
        for (int y = 0; y < src.height; ++y) {
            std::ranges::copy(src.row(y), dst.row(y).begin());
        }
    }
}

[[nodiscard]] int64_t plane_error(Picture const& a, Picture const& b, int plane) {
    ConstPlaneView const x = a.coded_plane(plane);
    ConstPlaneView const y = b.coded_plane(plane);
    int64_t sum = 0;
    for (int row = 0; row < x.height; ++row) {
        for (int col = 0; col < x.width; ++col) {
            int64_t const diff =
                x.row(row)[static_cast<size_t>(col)] - y.row(row)[static_cast<size_t>(col)];
            sum += diff * diff;
        }
    }
    return sum;
}

// A picture of 16x16 blocks with random quantizers, skips and transform sizes, a noisy
// reconstruction with steps at the block edges and a source near it.
struct SearchedPicture {
    SequenceControl const& sequence;
    ObjectPool<CodingState> states;
    ObjectPool<Picture> pictures;
    PictureControl picture;
    nyav2::PoolPtr<Picture> pristine;

    [[nodiscard]] static Picture make(SequenceControl const& sequence, int border) {
        auto created = Picture::create(sequence.width, sequence.height, sequence.format, border);
        CHECK(created.has_value());
        return std::move(*created);
    }

    SearchedPicture(SequenceControl const& sequence_in, std::mt19937& rng)
        : sequence(sequence_in)
        , states(
              1,
              [&](size_t) {
                  return CodingState(sequence, make(sequence, 0));
              }
          )
        , pictures(
              2,
              [&](size_t) {
                  return make(sequence, sequence.border);
              }
          )
        , picture(sequence, make(sequence, sequence.border), 0)
        , pristine(pictures.try_acquire()) {
        picture.coding = states.try_acquire();
        picture.reconstruction = pictures.try_acquire();
        picture.qindex = 150;
        picture.rdmult = 0;
        picture.features = sequence.picture_features({.is_intra = true});
        fill(picture.source, rng, 400, 40);
        fill(*picture.reconstruction, rng, 400, 40);
        copy(*picture.reconstruction, *pristine);
        nyav2::LoopFilterFacts& facts = picture.coding->filters.facts;
        for (int mi_row = 0; mi_row < sequence.mi_rows; mi_row += 4) {
            for (int mi_col = 0; mi_col < sequence.mi_cols; mi_col += 4) {
                nyav2::record_filter_block(
                    sequence,
                    facts,
                    {.mi_row = mi_row, .mi_col = mi_col, .size = BlockSize::Block16x16},
                    120 + static_cast<int>(rng() % 60),
                    rng() % 3 == 0
                );
                bool const split = rng() % 2 == 0;
                for (int i = 0; i < (split ? 4 : 1); ++i) {
                    nyav2::record_filter_tx(
                        sequence,
                        facts,
                        {
                            .plane = 0,
                            .size = split ? TxSize::Tx8x8 : TxSize::Tx16x16,
                            .x = (mi_col * 4) + ((i % 2) * 8),
                            .y = (mi_row * 4) + ((i / 2) * 8),
                        },
                        1
                    );
                }
                for (int plane = 1; plane < 3; ++plane) {
                    nyav2::record_filter_tx(
                        sequence,
                        facts,
                        {.plane = plane, .size = TxSize::Tx8x8, .x = mi_col * 2, .y = mi_row * 2},
                        1
                    );
                }
            }
        }
        nyav2::choose_loop_filters(sequence, picture);
    }

    template<class Scratch>
    void run(nyav2::FilterSearchPass<Scratch> const& pass) {
        Scratch scratch;
        int const units = pass.units(sequence, picture);
        CHECK(units > 0);
        for (int unit = 0; unit < units; ++unit) {
            pass.measure(sequence, picture, scratch, unit);
        }
        pass.decide(sequence, picture);
    }

    void deblock() {
        for (EdgeDirection const edges : {EdgeDirection::Vertical, EdgeDirection::Horizontal}) {
            for (int row = 0; row < sequence.sb_rows; ++row) {
                nyav2::deblock_superblock_row(sequence, picture, edges, row);
            }
        }
    }
};

[[nodiscard]] EncoderConfig searching(int deblock_level, int cdef_level) {
    EncoderConfig config;
    config.width = 328;
    config.height = 216;
    config.superblock_size = 64;
    config.thread_count = 1;
    config.decisions.feature_overrides.push_back({
        .field = &nyav2::PictureFeatures::deblock_level,
        .level = static_cast<uint8_t>(deblock_level),
    });
    config.decisions.feature_overrides.push_back({
        .field = &nyav2::PictureFeatures::cdef_level,
        .level = static_cast<uint8_t>(cdef_level),
    });
    return config;
}

void screen_deblocking() {
    auto sequence = SequenceControl::create(searching(0, 0));
    CHECK(sequence.has_value());
    if (!sequence) {
        return;
    }
    CHECK(sequence->screen_content == nyav2::ScreenContent::Auto);
    std::mt19937 rng(97); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    SearchedPicture searched(*sequence, rng);
    PictureControl& picture = searched.picture;
    auto const enabled = [&] {
        nyav2::choose_loop_filters(*sequence, picture);
        return picture.coding->filters.params.deblocking.apply[0];
    };
    CHECK(enabled());
    picture.screen_content = true;
    CHECK(!enabled());
    sequence->palette = false;
    CHECK(enabled());
    sequence->palette = true;
    sequence->filters.deblocking = true;
    CHECK(enabled());
    sequence->filters.deblocking.reset();
    sequence->filters.deblocking_search = false;
    CHECK(enabled());
    sequence->filters.deblocking = false;
    CHECK(!enabled());
}

// With every row sampled, the sums of the deblocking trials are the errors of the picture
// deblocked with each candidate, and the decision takes the least.
void deblocking_trials_measure_the_filter() {
    auto const sequence = SequenceControl::create(searching(4, 0));
    CHECK(sequence.has_value());
    if (!sequence) {
        return;
    }
    CHECK(nyav2::deblocking_search_possible(*sequence));
    CHECK(nyav2::deblocking_par_bits(*sequence) == 5);
    std::mt19937 rng(97); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    SearchedPicture searched(*sequence, rng);
    PictureControl& picture = searched.picture;
    LoopFilterState& state = picture.coding->filters;
    searched.run(nyav2::deblock_search_pass);
    DeblockingParams const chosen = state.params.deblocking;
    FilterSearchState const& search = state.search;
    nyav2::DeblockCandidates const& candidates = search.deblock_candidates;
    size_t const size = nyav2::deblock_stats_size(candidates);
    std::vector<int64_t> totals(size, 0);
    for (size_t i = 0; i < search.deblock_stats.size(); ++i) {
        totals[i % size] += search.deblock_stats[i];
    }
    for (int plane = 0; plane < 3; ++plane) {
        CHECK(
            totals[static_cast<size_t>(plane)]
            == plane_error(*searched.pristine, picture.source, plane)
        );
    }
    // Luma under each pair, with chroma on its first candidates.
    std::array<int64_t, 3> least{INT64_MAX, INT64_MAX, INT64_MAX};
    size_t const chroma_base = 3 + candidates.luma.size();
    for (size_t i = 0; i < candidates.luma.size(); ++i) {
        size_t const u = i % candidates.chroma[0].size();
        size_t const v = i % candidates.chroma[1].size();
        state.params.deblocking = {
            .apply = {true, true, true, true},
            .delta_q = {
                candidates.luma[i][0],
                candidates.luma[i][1],
                candidates.chroma[0][u],
                candidates.chroma[1][v],
            },
        };
        copy(*searched.pristine, *picture.reconstruction);
        searched.deblock();
        std::array<int64_t, 3> const measured{
            totals[3 + i],
            totals[chroma_base + u],
            totals[chroma_base + candidates.chroma[0].size() + v],
        };
        for (int plane = 0; plane < 3; ++plane) {
            auto const p = static_cast<size_t>(plane);
            CHECK(measured[p] == plane_error(*picture.reconstruction, picture.source, plane));
            least[p] = std::min(least[p], measured[p]);
        }
    }
    CHECK(candidates.luma.size() >= candidates.chroma[0].size());
    // The trials change the picture, each differently.
    CHECK(
        std::set<int64_t>(totals.begin() + 3, totals.begin() + static_cast<ptrdiff_t>(chroma_base))
            .size()
        > 1
    );
    CHECK(least[0] < totals[0]);

    // Lambda is 0 here: the decision is the least error of each plane.
    state.params.deblocking = chosen;
    copy(*searched.pristine, *picture.reconstruction);
    searched.deblock();
    for (int plane = 0; plane < 3; ++plane) {
        auto const p = static_cast<size_t>(plane);
        CHECK(
            plane_error(*picture.reconstruction, picture.source, plane)
            == std::min(least[p], totals[p])
        );
    }
    // The pictures that refer to this one start from what it chose.
    nyav2::FilterMemory const memory = nyav2::filter_memory(picture);
    for (size_t i = 0; i < 4; ++i) {
        CHECK(
            memory.deblocking_delta_q[i]
            == (chosen.apply[i] ? chosen.delta_q[i] : search.deblock_start[i])
        );
    }
    picture.reconstruction.reset();
    picture.coding.reset();
}

// The error the CDEF statistics promise for the chosen strengths and indexes is the error the
// filter leaves, with and without CDEF on skipped blocks.
void cdef_statistics_measure_the_filter() {
    bool left_skipped_alone = false;
    bool filtered_skipped = false;
    for (int const round : {0, 1, 2, 3}) {
        // Levels that measure every block: the sums of a checkerboard promise less.
        auto const sequence = SequenceControl::create(searching(0, 3 + (round % 2)));
        CHECK(sequence.has_value());
        if (!sequence) {
            return;
        }
        CHECK(nyav2::cdef_search_possible(*sequence));
        CHECK(nyav2::cdef_on_skip_mode(*sequence) == nyav2::CdefOnSkipTxfm::Adaptive);
        std::mt19937 rng(static_cast<uint32_t>(98 + round));
        SearchedPicture searched(*sequence, rng);
        PictureControl& picture = searched.picture;
        LoopFilterState& state = picture.coding->filters;
        if (round >= 2) {
            // A source that is the reconstruction where blocks are skipped: filtering them
            // can only hurt.
            for (int plane = 0; plane < 3; ++plane) {
                ConstPlaneView const from =
                    std::as_const(*picture.reconstruction).coded_plane(plane);
                PlaneView const to = picture.source.coded_plane(plane);
                int const scale = plane == 0 ? 1 : 2;
                for (int y = 0; y < from.height; ++y) {
                    for (int x = 0; x < from.width; ++x) {
                        size_t const mi = (static_cast<size_t>((y * scale) / 4)
                                           * static_cast<size_t>(sequence->mi_cols))
                                          + static_cast<size_t>((x * scale) / 4);
                        if (state.facts.cdef_units[mi].skip_txfm) {
                            to.row(y)[static_cast<size_t>(x)] = from.row(y)[static_cast<size_t>(x)];
                        }
                    }
                }
            }
        }
        searched.run(nyav2::cdef_search_pass);
        FilterSearchState const& search = state.search;
        std::optional<nyav2::CdefParams> const chosen = state.params.cdef;
        CHECK(chosen.has_value());
        if (!chosen) {
            continue;
        }
        nyav2::CdefParams const& cdef = *chosen;
        (cdef.on_skip_txfm ? filtered_skipped : left_skipped_alone) = true;
        size_t const luma_count = search.cdef_plan.luma.size();
        size_t const class_size = luma_count + search.cdef_plan.chroma.size();
        uint64_t promised = 0;
        for (size_t unit = 0; unit < state.params.cdef_idx.size(); ++unit) {
            int8_t const idx = state.params.cdef_idx[unit];
            CHECK(idx < int{cdef.strength_count});
            size_t luma = 0;
            size_t chroma = 0;
            if (idx >= 0) {
                auto const at = static_cast<size_t>(static_cast<uint8_t>(idx));
                luma = static_cast<size_t>(
                    std::ranges::find(
                        search.cdef_plan.luma,
                        nyav2::CdefStrengthPair{
                            .primary = cdef.luma[at].primary,
                            .secondary = cdef.luma[at].secondary,
                        }
                    )
                    - search.cdef_plan.luma.begin()
                );
                chroma = static_cast<size_t>(
                    std::ranges::find(
                        search.cdef_plan.chroma,
                        nyav2::CdefStrengthPair{
                            .primary = cdef.chroma[at].primary,
                            .secondary = cdef.chroma[at].secondary,
                        }
                    )
                    - search.cdef_plan.chroma.begin()
                );
            }
            uint64_t const* const sums = search.cdef_stats.data() + (unit * 2 * class_size);
            bool const on_skip = idx >= 0 && cdef.on_skip_txfm;
            promised += sums[luma] + sums[luma_count + chroma];
            promised += sums[class_size + (on_skip ? luma : 0)]
                        + sums[class_size + luma_count + (on_skip ? chroma : 0)];
        }
        for (int row = 0; row < sequence->sb_rows; ++row) {
            nyav2::cdef_superblock_row(*sequence, picture, row);
        }
        int64_t left = 0;
        int64_t before = 0;
        for (int plane = 0; plane < 3; ++plane) {
            left += plane_error(state.cdef_frame, picture.source, plane);
            before += plane_error(*picture.reconstruction, picture.source, plane);
        }
        CHECK(std::cmp_equal(promised, left));
        CHECK(left < before);
        picture.reconstruction.reset();
        picture.coding.reset();
    }
    CHECK(left_skipped_alone);
    CHECK(filtered_skipped);
}

// A partial batch at the end of a class must count only the real samples.
void restoration_correlations() {
    EncoderConfig config;
    config.width = 40;
    config.height = 40;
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
    PictureControl picture(*sequence, make_picture(sequence->border), 0);
    picture.coding = states.try_acquire();
    picture.features.restoration_level = 3;
    picture.qindex = 100;
    auto& state = picture.coding->filters;
    nyav2::choose_loop_filters(*sequence, picture);
    for (int plane = 0; plane < picture.source.plane_count(); ++plane) {
        auto const rec = state.cdef_frame.coded_plane(plane);
        auto const src = picture.source.coded_plane(plane);
        for (int y = 0; y < rec.height; ++y) {
            std::ranges::fill(rec.row(y), y % 2 == 0 ? 0 : 255);
            std::ranges::fill(src.row(y), y % 2 == 0 ? 255 : 0);
        }
    }
    nyav2::RestorationScratch scratch;
    auto& search = state.restoration_search;
    search.measure(*sequence, picture, 0, scratch);
    for (int plane = 0; plane < picture.source.plane_count(); ++plane) {
        nyav2::WienerStats total;
        for (auto const& stats : search.planes[static_cast<size_t>(plane)].stats) {
            total.add(stats);
        }
        // The vertical pair sees two opposite rows except at the clamped edges.
        auto const rec = state.cdef_frame.coded_plane(plane);
        int64_t const row = int64_t{rec.width} * 255 * 255;
        CHECK(total.samples == int64_t{rec.width} * rec.height);
        CHECK(total.e[0] == row * ((4 * (rec.height - 2)) + 2));
        CHECK(total.b[0] == row * ((2 * (rec.height - 2)) + 2));
        CHECK(total.e[1] == 0);
    }
    picture.plan.is_reference = true;
    picture.features.restoration_level = 1;
    nyav2::choose_loop_filters(*sequence, picture);
    search.measure(*sequence, picture, 0, scratch);
    auto const& sampled = search.planes[0].stats;
    CHECK(sampled.size() == 1);
    if (sampled.size() == 1) {
        // Only the first sampled row has a clamped neighbour.
        constexpr int64_t side = 40 / 4;
        CHECK(sampled[0].samples == side * side);
        CHECK(sampled[0].b[0] == side * 255 * 255 * ((2 * side) - 1));
    }
    picture.plan.is_reference = false;
    nyav2::choose_loop_filters(*sequence, picture);
    CHECK(search.level == 0);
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
    screen_deblocking();
    deblocking_trials_measure_the_filter();
    cdef_statistics_measure_the_filter();
    restoration_correlations();
    restoration_switches_and_reuse();
    return check_result();
}
