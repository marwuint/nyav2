#include "Codec/prediction_structure.hpp"
#include "Codec/rate_control.hpp"
#include "Common/qindex.hpp"
#include "Common/sample.hpp"
#include "check.hpp"

#include <array>
#include <cstdint>
#include <optional>

// The quantizer of each picture of a structure: what the per-layer table promises its users.
namespace {

using namespace nyav2;

constexpr std::array<StructureKind, 2> kinds{StructureKind::RandomAccess, StructureKind::LowDelay};
constexpr std::array<BitDepth, 2> depths{BitDepth::Eight, BitDepth::Ten};

int qindex(RateControlConfig const& config, FrameType type, int layer, BitDepth depth) {
    return assign_qp(
               config,
               {
                   .type = type,
                   .temporal_layer = static_cast<uint8_t>(layer),
                   .bit_depth = depth,
                   .retained_q16 = std::nullopt,
               }
    )
        .qindex;
}

// Pictures that more pictures predict from get a quantizer at most as high: a key at most its
// base layer, each layer at most the one above. The top layer sits at the `--qp` base.
void lower_layers_get_lower_quantizers() {
    for (StructureKind const kind : kinds) {
        for (int levels = 1; levels <= max_hierarchical_levels; ++levels) {
            RateControlConfig const config{
                .qp = 150,
                .offsets = layer_offsets({.kind = kind, .levels = levels}),
            };
            int const base = qindex(config, FrameType::Inter, 0, BitDepth::Eight);
            CHECK(qindex(config, FrameType::Key, 0, BitDepth::Eight) <= base);
            for (int layer = 1; layer < levels; ++layer) {
                CHECK(
                    qindex(config, FrameType::Inter, layer - 1, BitDepth::Eight)
                    <= qindex(config, FrameType::Inter, layer, BitDepth::Eight)
                );
            }
            CHECK(qindex(config, FrameType::Inter, levels - 1, BitDepth::Eight) == 150);
            if (levels > 1) {
                CHECK(qindex(config, FrameType::Key, 0, BitDepth::Eight) < 150);
            }
        }
    }
}

// With every picture a key there is no layer to favour: each is coded at the `--qp` base.
void intra_only_streams_use_the_base() {
    RateControlConfig const config{
        .qp = 150,
        .offsets =
            layer_offsets({.kind = StructureKind::RandomAccess, .levels = 1, .key_interval = 1}),
    };
    CHECK(qindex(config, FrameType::Key, 0, BitDepth::Eight) == 150);
    CHECK(qindex(config, FrameType::Key, 0, BitDepth::Ten) == 150 + 48);
}

// Every `--qp` gives a valid quantizer index at every depth, a lossy one at the lowest.
void every_qp_gives_a_valid_index() {
    for (StructureKind const kind : kinds) {
        for (int levels = 1; levels <= max_hierarchical_levels; ++levels) {
            for (int qp = 0; qp <= max_qp; ++qp) {
                RateControlConfig const config{
                    .qp = qp,
                    .offsets = layer_offsets({.kind = kind, .levels = levels}),
                };
                for (BitDepth const depth : depths) {
                    for (int layer = 0; layer < levels; ++layer) {
                        int const q = qindex(config, FrameType::Inter, layer, depth);
                        CHECK(q > min_qindex);
                        CHECK(q <= max_qindex(depth));
                    }
                    int const key = qindex(config, FrameType::Key, 0, depth);
                    CHECK(key > min_qindex);
                    CHECK(key <= max_qindex(depth));
                }
            }
        }
    }
}

// Where the dependency model has data, it may code a picture finer than the table and never
// coarser: the step of the `--qp` base times the square root of the share no later picture
// inherits, or the layer's quantizer when that is finer.
void the_model_refines_the_table() {
    RateControlConfig const config{
        .qp = 150,
        .offsets = layer_offsets({.kind = StructureKind::RandomAccess, .levels = 4}),
    };
    for (BitDepth const depth : depths) {
        // `--qp` is on the 8-bit scale: 24 indices more for every bit beyond.
        int const base = 150 + ((bit_count(depth) - 8) * 24);
        for (int const layer : {0, 3}) {
            int const table = qindex(config, FrameType::Inter, layer, depth);
            auto const at = [&](int retained) {
                return assign_qp(
                           config,
                           {
                               .type = FrameType::Inter,
                               .temporal_layer = static_cast<uint8_t>(layer),
                               .bit_depth = depth,
                               .retained_q16 = retained,
                           }
                )
                    .qindex;
            };
            CHECK(at(65536) == table);
            // A quarter retained halves the step: one doubling, 24 indices, finer than either
            // layer's table.
            CHECK(at(16384) == base - 24);
            CHECK(at(1) >= min_qindex + 1);
            CHECK(at(1) < table);
        }
    }
}

} // namespace

int main() {
    lower_layers_get_lower_quantizers();
    intra_only_streams_use_the_base();
    every_qp_gives_a_valid_index();
    the_model_refines_the_table();
    return check_result();
}
