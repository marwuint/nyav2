#include "Codec/decision_log.hpp"
#include "Codec/mode_info.hpp"
#include "Pipeline/encoder.hpp"
#include "check.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <print>
#include <span>
#include <utility>
#include <vector>

// The inter search on built sequences, observed through the blocks the decision sink returns:
// a translating texture is predicted with the motion that moved it, NEWMV where the vector is
// new and NEARMV once neighbours carry it, even where it moves further than the vector
// predictors reach and where the blocks along the edges predict from the reference's border;
// a still picture is skipped; a patch that appears in one picture is coded intra; the middle
// of a cross-fade averages the pictures on either side; and the rates the search counts for
// inter superblocks agree with what the tile writer writes.

namespace {

using nyav2::BlockModeInfo;
using nyav2::DecisionSink;
using nyav2::Encoder;
using nyav2::EncoderConfig;
using nyav2::Mv;
using nyav2::PictureDecisions;
using nyav2::PicturePtr;
using nyav2::PlaneView;
using nyav2::PredictionMode;
using nyav2::Sample;
using nyav2::StructureKind;
using nyav2::SuperblockRates;

[[nodiscard]] uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

// A texture without repeats: noise in 2x2 cells over a slow ramp, at 10 bits. Coordinates
// down to -4096 keep their cells.
[[nodiscard]] int texture(int plane, int x, int y) {
    uint64_t const noise =
        mix((static_cast<uint64_t>(plane) << 48U) ^ ((static_cast<uint64_t>(y + 4096) / 2) << 24U)
            ^ (static_cast<uint64_t>(x + 4096) / 2));
    return 300 + ((x + (2 * y)) % 200) + static_cast<int>(noise % 256);
}

// Noise in 4x4 cells, without the ramp: nothing leads a local search towards a distant match.
[[nodiscard]] int cells(int plane, int x, int y) {
    uint64_t const noise =
        mix((static_cast<uint64_t>(plane + 8) << 48U)
            ^ ((static_cast<uint64_t>(y + 4096) / 4) << 24U)
            ^ (static_cast<uint64_t>(x + 4096) / 4));
    return 200 + static_cast<int>(noise % 600);
}

using Content = std::function<int(int frame, int plane, int x, int y)>;

class Collector final : public DecisionSink {
  public:
    void picture(PictureDecisions&& decisions) override {
        pictures.push_back(std::move(decisions));
    }

    std::vector<PictureDecisions> pictures;
};

// Encodes `count` pictures of `content`; returns the decisions by display order.
std::vector<PictureDecisions> encode(EncoderConfig config, int count, Content const& content) {
    Collector collector;
    config.decisions.sink = &collector;
    auto created = Encoder::create(config);
    CHECK(created.has_value());
    if (!created) {
        return {};
    }
    std::unique_ptr<Encoder> const encoder = std::move(*created);
    for (int frame = 0; frame < count; ++frame) {
        PicturePtr picture = encoder->acquire_picture();
        for (int plane = 0; plane < picture->source.plane_count(); ++plane) {
            PlaneView const view = picture->source.plane(plane);
            for (int y = 0; y < view.height; ++y) {
                std::span<Sample> const row = view.row(y);
                for (int x = 0; x < view.width; ++x) {
                    row[static_cast<size_t>(x)] =
                        static_cast<Sample>(std::clamp(content(frame, plane, x, y), 0, 1023));
                }
            }
        }
        encoder->submit(std::move(picture));
    }
    encoder->finish();
    while (encoder->next_packet()) {
    }
    std::ranges::sort(collector.pictures, {}, &PictureDecisions::display_order);
    return std::move(collector.pictures);
}

// Low delay with one reference: each picture predicts from the one before.
EncoderConfig low_delay(int width, int height) {
    EncoderConfig config;
    config.width = width;
    config.height = height;
    config.prediction_structure = StructureKind::LowDelay;
    config.hierarchical_levels = 1;
    config.max_references = 1;
    config.thread_count = 2;
    config.qp = 120;
    config.preset = 8;
    config.filters.deblocking = false;
    config.filters.cdef = false;
    return config;
}

[[nodiscard]] int64_t area(BlockModeInfo const& block) {
    return int64_t{nyav2::block_width(block.size)} * nyav2::block_height(block.size);
}

// Whether the block lies `margin` luma samples or more inside a `width` x `height` picture.
[[nodiscard]] bool interior(BlockModeInfo const& block, int width, int height, int margin) {
    int const x = block.mi_col * 4;
    int const y = block.mi_row * 4;
    return x >= margin && y >= margin && x + nyav2::block_width(block.size) <= width - margin
           && y + nyav2::block_height(block.size) <= height - margin;
}

// A texture moving 4 samples left and 2 down per picture (2 and 1 in chroma): later
// pictures read it from the picture before at the vector (-16, 32) in 1/8 samples (rows,
// columns), with NEWMV where no neighbour carries the vector yet and NEARMV where one does.
void a_translating_texture_takes_its_motion() {
    constexpr int width = 192;
    constexpr int height = 128;
    std::vector<PictureDecisions> const pictures =
        encode(low_delay(width, height), 3, [](int frame, int plane, int x, int y) {
            int const scale = plane == 0 ? 1 : 2;
            return texture(plane, x + ((frame * 4) / scale), y - ((frame * 2) / scale));
        });
    CHECK(pictures.size() == 3);
    Mv const expected{.row = -16, .col = 32};
    for (size_t i = 1; i < pictures.size(); ++i) {
        int64_t interior_area = 0;
        int64_t moved_area = 0;
        bool new_mv = false;
        bool near_mv = false;
        for (BlockModeInfo const& block : pictures[i].blocks) {
            bool const moved = block.is_inter && block.ref_frame[0] == 0 && block.mv[0] == expected;
            if (moved) {
                new_mv = new_mv || block.inter_mode == PredictionMode::NewMv;
                near_mv = near_mv || block.inter_mode == PredictionMode::NearMv;
            }
            if (interior(block, width, height, 16)) {
                interior_area += area(block);
                moved_area += moved ? area(block) : 0;
            }
        }
        std::println(
            "translation picture {}: {} of {} interior samples at the vector, NEWMV {}, NEARMV {}",
            i,
            moved_area,
            interior_area,
            new_mv,
            near_mv
        );
        CHECK(interior_area > 0);
        CHECK(moved_area * 10 >= interior_area * 9);
        CHECK(new_mv);
        CHECK(near_mv);
    }
}

// The share of the area of the blocks `where` selects that is inter in reference 0 at the
// vector `expected` gives, as a percentage; prints it with `what`.
int64_t share_at(
    PictureDecisions const& picture,
    std::function<Mv(BlockModeInfo const&)> const& expected,
    std::function<bool(BlockModeInfo const&)> const& where,
    char const* what
) {
    int64_t total = 0;
    int64_t moved = 0;
    for (BlockModeInfo const& block : picture.blocks) {
        if (where(block)) {
            total += area(block);
            bool const at =
                block.is_inter && block.ref_frame[0] == 0 && block.mv[0] == expected(block);
            moved += at ? area(block) : 0;
        }
    }
    std::println(
        "{} picture {}: {} of {} samples at the vector",
        what,
        picture.display_order,
        moved,
        total
    );
    CHECK(total > 0);
    return total > 0 ? (moved * 100) / total : 0;
}

// The motion, in luma samples per picture, of the 64x64 area that holds (x, y): 24 to 56
// samples in each direction.
[[nodiscard]] Mv area_motion(int x, int y) {
    uint64_t const h = mix((static_cast<uint64_t>(y / 64) << 16U) | static_cast<uint64_t>(x / 64));
    auto const component = [](uint64_t bits) {
        int const magnitude = 24 + static_cast<int>(bits % 33);
        return (bits & 64U) != 0 ? -magnitude : magnitude;
    };
    return {.row = component(h >> 8U), .col = component(h >> 24U)};
}

// Noise in 64x64 areas, each moving its own distance of 24 to 56 samples per picture: nothing
// near a block's vector predictors leads the NEWMV pattern search there, and a neighbour in
// another area carries another vector, so only motion estimation finds each.
void large_motions_are_found() {
    constexpr int width = 384;
    constexpr int height = 256;
    std::vector<PictureDecisions> const pictures =
        encode(low_delay(width, height), 2, [](int frame, int plane, int x, int y) {
            int const scale = plane == 0 ? 1 : 2;
            Mv const v = area_motion(x * scale, y * scale);
            return cells(plane, x + ((frame * v.col) / scale), y + ((frame * v.row) / scale));
        });
    CHECK(pictures.size() == 2);
    // The areas whose content was inside the picture before: not along the edges.
    int64_t const share = share_at(
        pictures[1],
        [](BlockModeInfo const& block) {
            Mv const v = area_motion(block.mi_col * 4, block.mi_row * 4);
            return Mv{.row = v.row * 8, .col = v.col * 8};
        },
        [](BlockModeInfo const& block) {
            int const x = block.mi_col * 4;
            int const y = block.mi_row * 4;
            return x >= 64 && y >= 64 && x < width - 64 && y < height - 64;
        },
        "large motions"
    );
    CHECK(share >= 90);
}

// The first picture moved right and down, its left column and top row repeated where it
// leaves the edge: what the reference's border holds. The blocks along the left and top edges
// are predicted from inside the border, at the motion's vector.
void motion_into_the_border_is_taken() {
    constexpr int width = 128;
    constexpr int height = 96;
    EncoderConfig config = low_delay(width, height);
    // The preset's partition rules alone. Under the partition nets 1024 of the 5632 edge samples
    // of the third picture are coded with another vector, which leaves 81% at the motion's.
    config.decisions.feature_overrides.push_back(
        {.field = &nyav2::PictureFeatures::partition_model, .level = 0}
    );
    std::vector<PictureDecisions> const pictures =
        encode(config, 3, [](int frame, int plane, int x, int y) {
            int const scale = plane == 0 ? 1 : 2;
            return texture(
                plane,
                std::max(0, x - ((frame * 12) / scale)),
                std::max(0, y - ((frame * 8) / scale))
            );
        });
    CHECK(pictures.size() == 3);
    for (size_t i = 1; i < pictures.size(); ++i) {
        int64_t const share = share_at(
            pictures[i],
            [](BlockModeInfo const&) {
                return Mv{.row = -8 * 8, .col = -12 * 8};
            },
            [](BlockModeInfo const& block) {
                return block.mi_col == 0 || block.mi_row == 0;
            },
            "edge"
        );
        CHECK(share >= 90);
    }
}

// The same picture three times: the later two are skipped almost everywhere, at the zero
// vector. At the layer table's quantizers: the dependency model would code the second picture,
// which the third copies, fine enough to refine the key.
void a_still_picture_is_skipped() {
    constexpr int width = 128;
    constexpr int height = 128;
    EncoderConfig config = low_delay(width, height);
    config.lookahead_tools.tpl = false;
    std::vector<PictureDecisions> const pictures =
        encode(config, 3, [](int /*frame*/, int plane, int x, int y) {
            return texture(plane, x, y);
        });
    CHECK(pictures.size() == 3);
    for (size_t i = 1; i < pictures.size(); ++i) {
        int64_t total = 0;
        int64_t skipped = 0;
        for (BlockModeInfo const& block : pictures[i].blocks) {
            total += area(block);
            if (block.is_inter && block.skip && block.mv[0] == Mv{}) {
                skipped += area(block);
            }
        }
        std::println("still picture {}: {} of {} samples skipped", i, skipped, total);
        CHECK(skipped * 20 >= total * 19);
    }
}

// The texture stays, but in the second picture a flat 32x32 patch appears where the first
// had texture: nothing in the reference predicts it, so the blocks inside it are intra, also at
// a preset that searches intra blocks of inter pictures only after the inter candidates and
// with DC_PRED alone.
void an_appearing_patch_is_coded_intra(int preset) {
    constexpr int width = 128;
    constexpr int height = 128;
    auto const in_patch = [](int x, int y) {
        return x >= 48 && x < 80 && y >= 48 && y < 80;
    };
    EncoderConfig config = low_delay(width, height);
    config.preset = preset;
    std::vector<PictureDecisions> const pictures =
        encode(config, 2, [&](int frame, int plane, int x, int y) {
            int const scale = plane == 0 ? 1 : 2;
            if (frame == 1 && in_patch(x * scale, y * scale)) {
                return 700 + (plane * 40);
            }
            return texture(plane, x, y);
        });
    CHECK(pictures.size() == 2);
    if (pictures.size() != 2) {
        return;
    }
    int64_t patch = 0;
    int64_t intra = 0;
    int64_t outside = 0;
    int64_t outside_inter = 0;
    for (BlockModeInfo const& block : pictures[1].blocks) {
        int const x = block.mi_col * 4;
        int const y = block.mi_row * 4;
        bool const inside = in_patch(x, y)
                            && in_patch(
                                x + nyav2::block_width(block.size) - 1,
                                y + nyav2::block_height(block.size) - 1
                            );
        if (inside) {
            patch += area(block);
            intra += block.is_inter ? 0 : area(block);
        } else if (!in_patch(x, y)) {
            outside += area(block);
            outside_inter += block.is_inter ? area(block) : 0;
        }
    }
    std::println(
        "preset {} patch: {} of {} samples inside intra, {} of {} outside inter",
        preset,
        intra,
        patch,
        outside_inter,
        outside
    );
    CHECK(patch > 0);
    CHECK(intra * 10 >= patch * 9);
    CHECK(outside_inter * 10 >= outside * 9);
}

// A cross-fade between two textures in random access with two layers: the middle picture is
// the average of the pictures on either side, which it predicts from, so it takes both, as
// compounds or in skip mode.
void a_cross_fade_takes_both_references() {
    constexpr int width = 128;
    constexpr int height = 128;
    EncoderConfig config = low_delay(width, height);
    config.prediction_structure = StructureKind::RandomAccess;
    config.hierarchical_levels = 2;
    config.max_references = 2;
    std::vector<PictureDecisions> const pictures =
        encode(config, 3, [](int frame, int plane, int x, int y) {
            int const from = texture(plane, x, y);
            int const to = cells(plane, x, y);
            switch (frame) {
            case 0:
                return from;
            case 1:
                return (from + to + 1) / 2;
            default:
                return to;
            }
        });
    CHECK(pictures.size() == 3);
    if (pictures.size() != 3) {
        return;
    }
    int64_t total = 0;
    int64_t compound = 0;
    int64_t skip_mode = 0;
    for (BlockModeInfo const& block : pictures[1].blocks) {
        total += area(block);
        if (block.is_inter && block.ref_frame[1] != nyav2::no_ref_frame) {
            compound += area(block);
            skip_mode += block.skip_mode ? area(block) : 0;
        }
    }
    std::println(
        "cross-fade: {} of {} samples from both references, {} in skip mode",
        compound,
        total,
        skip_mode
    );
    CHECK(compound * 10 >= total * 9);
}

// An uneven cross-fade: the middle picture is three parts the picture before and one part the
// picture after. With compound weights most of it takes a weight that is not the plain
// average's and the picture costs less; without them in the sequence no block has one.
void an_uneven_cross_fade_takes_a_weight() {
    constexpr int width = 128;
    constexpr int height = 128;
    std::array<int64_t, 2> weighted{};
    std::array<int64_t, 2> cost{};
    for (bool const on : {false, true}) {
        EncoderConfig config = low_delay(width, height);
        config.prediction_structure = StructureKind::RandomAccess;
        config.hierarchical_levels = 2;
        config.max_references = 2;
        config.inter_tools.cwp = on ? nyav2::ToolSwitch::On : nyav2::ToolSwitch::Off;
        // The step to the middle picture is a third of the step from it.
        config.scene.enabled = false;
        // Every weight of every pair: the fast levels try a weight only where the plain
        // average is near the best candidate, and here one reference alone predicts as well.
        config.decisions.feature_overrides.push_back(
            {.field = &nyav2::PictureFeatures::inter_cwp_level, .level = 3}
        );
        std::vector<PictureDecisions> const pictures =
            encode(config, 3, [](int frame, int plane, int x, int y) {
                int const from = texture(plane, x, y);
                int const to = cells(plane, x, y);
                switch (frame) {
                case 0:
                    return from;
                case 1:
                    return ((3 * from) + to + 2) / 4;
                default:
                    return to;
                }
            });
        CHECK(pictures.size() == 3);
        if (pictures.size() != 3) {
            return;
        }
        for (BlockModeInfo const& block : pictures[1].blocks) {
            bool const compound = block.is_inter && block.ref_frame[1] != nyav2::no_ref_frame;
            if (!compound) {
                CHECK(block.cwp == nyav2::cwp_equal);
            }
            weighted[static_cast<size_t>(on)] += block.cwp != nyav2::cwp_equal ? area(block) : 0;
        }
        for (SuperblockRates const& rates : pictures[1].superblocks) {
            cost[static_cast<size_t>(on)] += rates.cost;
        }
    }
    std::println(
        "uneven cross-fade: {} of {} samples weighted, cost {} against {} without weights",
        weighted[1],
        width * height,
        cost[1],
        cost[0]
    );
    CHECK(weighted[0] == 0);
    CHECK(weighted[1] * 10 >= int64_t{width} * height * 8);
    CHECK(cost[1] * 10 < cost[0] * 9);
}

// A picture divided along a slanted line: left of it the picture before, right of it the
// picture after, which is another texture. A block on the line predicts each side from
// another reference: with wedge compounds some blocks take a wedge and the picture costs
// less; without them in the sequence no block has one.
void a_divided_picture_takes_wedges() {
    constexpr int width = 128;
    constexpr int height = 128;
    std::array<int64_t, 2> wedged{};
    std::array<int64_t, 2> cost{};
    for (bool const on : {false, true}) {
        EncoderConfig config = low_delay(width, height);
        config.prediction_structure = StructureKind::RandomAccess;
        config.hierarchical_levels = 2;
        config.max_references = 2;
        config.scene.enabled = false;
        config.qp = 105;
        config.inter_tools.wedge = on ? nyav2::ToolSwitch::On : nyav2::ToolSwitch::Off;
        config.decisions.feature_overrides.push_back(
            {.field = &nyav2::PictureFeatures::inter_wedge_level, .level = 3}
        );
        // The gain depends on the key picture: with two refined luma modes there, the wedge
        // picture costs more than the one without wedges.
        config.decisions.feature_overrides.push_back(
            {.field = &nyav2::PictureFeatures::intra_luma_refine_count, .level = 1}
        );
        // And on the partitions tried: with the partition model on the inter pictures, the
        // wedge picture also costs more.
        config.decisions.feature_overrides.push_back(
            {.field = &nyav2::PictureFeatures::partition_model, .level = 0}
        );
        std::vector<PictureDecisions> const pictures =
            encode(config, 3, [](int frame, int plane, int x, int y) {
                // The line runs from 5/8 of the top edge to 3/8 of the bottom edge.
                int const side = plane == 0 ? 128 : 64;
                bool const left = 8 * x * side < (5 * side * side) - (2 * side * y);
                bool const first = frame == 0 || (frame == 1 && left);
                return first ? texture(plane, x, y) : cells(plane, x, y);
            });
        CHECK(pictures.size() == 3);
        if (pictures.size() != 3) {
            return;
        }
        for (BlockModeInfo const& block : pictures[1].blocks) {
            bool const compound = block.is_inter && block.ref_frame[1] != nyav2::no_ref_frame;
            if (!compound) {
                CHECK(block.wedge == nyav2::no_wedge);
            }
            wedged[static_cast<size_t>(on)] += nyav2::has_wedge(block) ? area(block) : 0;
        }
        for (SuperblockRates const& rates : pictures[1].superblocks) {
            cost[static_cast<size_t>(on)] += rates.cost;
        }
    }
    std::println(
        "divided picture: {} of {} samples in wedge blocks, cost {} against {} without wedges",
        wedged[1],
        width * height,
        cost[1],
        cost[0]
    );
    CHECK(wedged[0] == 0);
    CHECK(wedged[1] > 0);
    CHECK(cost[1] < cost[0]);
}

// A sheared picture: every band of 16 rows of the picture before lies one sample further
// right than the band above it, and of the picture after one sample further left. One vector
// fits a block of one band; refine MV fits a block of several, a tile of 16x16 at a time.
// With it most of the picture is in refined blocks and costs no more; without it in the
// sequence no block is. (Blocks of one band predict as well, so the cost falls little.)
void a_sheared_picture_refines_its_vectors() {
    constexpr int width = 128;
    constexpr int height = 128;
    std::array<int64_t, 2> refined{};
    std::array<int64_t, 2> cost{};
    for (bool const on : {false, true}) {
        EncoderConfig config = low_delay(width, height);
        config.prediction_structure = StructureKind::RandomAccess;
        config.hierarchical_levels = 2;
        config.max_references = 2;
        config.inter_tools.refinemv = on ? nyav2::ToolSwitch::On : nyav2::ToolSwitch::Off;
        config.scene.enabled = false;
        config.decisions.feature_overrides.push_back(
            {.field = &nyav2::PictureFeatures::inter_refinemv_level, .level = 3}
        );
        std::vector<PictureDecisions> const pictures =
            encode(config, 3, [](int frame, int plane, int x, int y) {
                // The band's shift in luma samples, halved for the chroma planes.
                int const scale = plane == 0 ? 1 : 2;
                int const shift = ((scale * y) / 16) / scale;
                return texture(plane, x + ((1 - frame) * shift), y);
            });
        CHECK(pictures.size() == 3);
        if (pictures.size() != 3) {
            return;
        }
        for (BlockModeInfo const& block : pictures[1].blocks) {
            refined[static_cast<size_t>(on)] += nyav2::has_refined_mvs(block) ? area(block) : 0;
        }
        for (SuperblockRates const& rates : pictures[1].superblocks) {
            cost[static_cast<size_t>(on)] += rates.cost;
        }
    }
    std::println(
        "sheared picture: {} of {} samples in refined blocks, cost {} against {} without",
        refined[1],
        width * height,
        cost[1],
        cost[0]
    );
    CHECK(refined[0] == 0);
    CHECK(refined[1] * 2 >= int64_t{width} * height);
    CHECK(cost[1] * 100 <= cost[0] * 101);
}

[[nodiscard]] bool within(int64_t a, int64_t b, int64_t of, int64_t share_q8, int64_t bits) {
    // `bits` in 1/512 bit, times 256.
    return std::abs(a - b) * 256 <= (of * share_q8) + (bits * nyav2::rate_per_bit * 256);
}

// A zoom of 1/32 per picture. Bilinear samples give the warp filter a
// measurable advantage over translating the complete block.
void zoom_uses_warp(nyav2::InterToolConfig tools, PredictionMode expected) {
    EncoderConfig config = low_delay(256, 192);
    config.inter_tools = tools;
    auto const pictures = encode(config, 3, [](int frame, int plane, int x, int y) {
        int const u = x * (32 - frame);
        int const v = y * (32 - frame);
        auto const horizontal = [&](int row) {
            return (texture(plane, u / 32, row) * (32 - (u % 32)))
                   + (texture(plane, (u / 32) + 1, row) * (u % 32));
        };
        return ((horizontal(v / 32) * (32 - (v % 32))) + (horizontal((v / 32) + 1) * (v % 32))
                + 512)
               / 1024;
    });
    int warped = 0;
    for (auto const& picture : pictures) {
        for (auto const& block : picture.blocks) {
            if (block.inter_mode == expected
                && (expected != PredictionMode::GlobalMv || block.mv[0] != Mv{})) {
                ++warped;
            }
        }
        for (auto const& sb : picture.superblocks) {
            CHECK(within(sb.written.value, sb.committed.value, sb.committed.value, 10, 48));
        }
    }
    std::println("zoom mode {} uses {} warped blocks", static_cast<int>(expected), warped);
    CHECK(warped > 0);
}

// Keep the reconstructed reference used to measure the brightness gain and rate bounds.
constexpr nyav2::FeatureOverride full_key_shapes{
    .field = &nyav2::PictureFeatures::partition_shape_pruning,
    .level = 0,
    .pictures = nyav2::FeaturePictures::Intra,
};

void brightness_ramp() {
    std::array<int64_t, 2> cost{};
    for (size_t on = 0; on < 2; ++on) {
        auto config = low_delay(192, 128);
        config.decisions.feature_overrides.push_back(full_key_shapes);
        config.inter_tools.bawp = on == 0 ? nyav2::ToolSwitch::Off : nyav2::ToolSwitch::On;
        auto const pictures = encode(config, 3, [](int frame, int plane, int x, int y) {
            return texture(plane, x, y) + (frame * 48);
        });
        for (auto const& picture : pictures) {
            for (auto const& sb : picture.superblocks) {
                cost[on] += sb.cost;
                CHECK(within(sb.written.value, sb.committed.value, sb.committed.value, 10, 48));
            }
        }
    }
    CHECK(cost[1] < cost[0]);
}

// The rates of inter superblocks: what the search estimated, what the final pass committed and
// what the tile writer wrote, as mode_decision_test checks them for intra pictures, on a
// moving texture in random access. The estimate of an inter picture is allowed 14% where the
// key is allowed 4.3% (3.9% measured at preset 4 and 4.1% at preset 8 with the partition nets,
// the key's quantizer index 32 below `--qp`): the coefficient tables hold each CDF fixed through a
// transform block, the committed rate adapts it symbol by symbol, and the large transform blocks of
// inter blocks adapt the most (12.4% measured at preset 8 with the block search of its
// quantizer level, 7.4% of it inside a block; 12.0% with the trellis's fast options and 9.5%
// with its full ones). A
// superblock's committed rate may exceed what was written by 48 bits where intra ones are
// allowed 8: it counts every syntax element on a fresh range coder, which costs a fraction of
// a bit each, and a superblock of a fast preset has many small skipped blocks (38 bits measured
// at preset 13). Without the temporal filter: the bounds were measured on the texture as it is,
// and the filtered key and base pictures put one superblock of preset 8 at 16.8%. With the intra
// gate and the half-step TCQ start of preset 8 one superblock is at 17.1%.
void the_inter_rates_agree_with_the_writer() {
    for (int const preset : {4, 8, 13}) {
        EncoderConfig config = low_delay(160, 96);
        config.lookahead_tools.temporal_filter = false;
        config.decisions.feature_overrides.push_back(full_key_shapes);
        config.decisions.feature_overrides.push_back({
            .field = &nyav2::PictureFeatures::intra_rank_pruning,
            .level = 0,
            .pictures = nyav2::FeaturePictures::Intra,
        });
        config.prediction_structure = StructureKind::RandomAccess;
        config.hierarchical_levels = 3;
        config.max_references = 4;
        config.preset = preset;
        config.thread_count = 3;
        std::vector<PictureDecisions> const pictures =
            encode(config, 5, [](int frame, int plane, int x, int y) {
                int const scale = plane == 0 ? 1 : 2;
                return texture(plane, x + ((frame * 5) / scale), y - (frame / scale));
            });
        CHECK(pictures.size() == 5);
        for (PictureDecisions const& picture : pictures) {
            int64_t estimated = 0;
            int64_t committed = 0;
            int64_t written = 0;
            int64_t exact = 0;
            int outliers = 0;
            for (SuperblockRates const& superblock : picture.superblocks) {
                int64_t const c = superblock.committed.value;
                estimated += superblock.estimated.value;
                committed += c;
                written += superblock.written.value;
                exact += superblock.exact.value;
                bool const close = within(superblock.written.value, c, c, 10, 48)
                                   && within(superblock.estimated.value, c, c, 45, 8);
                outliers += close ? 0 : 1;
                if (!close) {
                    std::println(
                        "  outlier: estimated {} committed {} written {}",
                        superblock.estimated.value,
                        c,
                        superblock.written.value
                    );
                }
            }
            std::println(
                "preset {} picture {}: estimated {} exact {} committed {} written {} ({} outliers)",
                preset,
                picture.display_order,
                estimated,
                exact,
                committed,
                written,
                outliers
            );
            CHECK(!picture.superblocks.empty());
            CHECK(outliers == 0);
            CHECK(within(written, committed, committed, 4, 0));
            CHECK(within(estimated, committed, committed, picture.display_order == 0 ? 11 : 36, 0));
        }
    }
}

} // namespace

int main() {
    a_translating_texture_takes_its_motion();
    large_motions_are_found();
    motion_into_the_border_is_taken();
    a_still_picture_is_skipped();
    an_appearing_patch_is_coded_intra(6);
    an_appearing_patch_is_coded_intra(8);
    an_appearing_patch_is_coded_intra(13);
    a_cross_fade_takes_both_references();
    an_uneven_cross_fade_takes_a_weight();
    a_divided_picture_takes_wedges();
    constexpr auto on = nyav2::ToolSwitch::On;
    zoom_uses_warp({.local_warp = on}, PredictionMode::WarpNewMv);
    zoom_uses_warp({.warp_delta = on}, PredictionMode::WarpNewMv);
    zoom_uses_warp({.warp_extend = on}, PredictionMode::WarpNewMv);
    zoom_uses_warp({.warp_mv = on}, PredictionMode::WarpMv);
    zoom_uses_warp({.global_motion = on}, PredictionMode::GlobalMv);
    brightness_ramp();
    a_sheared_picture_refines_its_vectors();
    the_inter_rates_agree_with_the_writer();
    return check_result();
}
