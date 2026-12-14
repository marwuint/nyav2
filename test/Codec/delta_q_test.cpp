#include "Codec/adaptive_quantization.hpp"
#include "Codec/delta_q.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/rd_cost.hpp"
#include "Codec/reference_manager.hpp"
#include "Codec/segmentation.hpp"
#include "Codec/sequence_control.hpp"
#include "Common/qindex.hpp"
#include "Common/sample.hpp"
#include "Runtime/object_pool.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <utility>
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

// A half-width edge with the same variance gets the same score. The smooth
// superblocks get more bits. Neither clipping nor rounding changes the mean.
void activity_sets_quantizers_and_lambdas() {
    for (BitDepth const depth : depths) {
        EncoderConfig config;
        config.width = 224;
        config.height = 64;
        config.bit_depth = depth;
        config.superblock_size = 64;
        config.lookahead_tools.aq = true;
        auto const seq = SequenceControl::create(config);
        CHECK(seq.has_value());
        if (!seq) {
            return;
        }
        auto source = Picture::create(seq->width, seq->height, seq->format, seq->border);
        CHECK(source.has_value());
        PictureControl picture(*seq, std::move(*source), 0);
        picture.sb_activity = {0, 0, 1024 * 256, 512 * 256};
        for (int base = 1; base <= max_qindex(depth); ++base) {
            picture.superblock_priors.clear();
            picture.qindex = base;
            adaptive_quantization(*seq, picture);
            prepare_superblock_quantizers(*seq, picture);
            int sum = 0;
            for (auto const& sb : picture.superblock_quantizers) {
                CHECK(std::abs(sb.qindex - base) <= 8);
                CHECK(sb.rdmult == rd_multiplier(sb.qindex, depth));
                sum += sb.qindex - base;
            }
            CHECK(sum == 0);
            if (base == 120) {
                CHECK(picture.superblock_quantizers[0].qindex == 112);
                CHECK(picture.superblock_quantizers[2].qindex == 128);
                CHECK(picture.superblock_quantizers[3].qindex == 128);
            }
        }
        picture.qindex = 120;
        picture.sb_activity = {1024, 1024, 1024, 512};
        picture.superblock_priors.clear();
        adaptive_quantization(*seq, picture);
        prepare_superblock_quantizers(*seq, picture);
        CHECK(!picture.delta_q_res);
    }
}

void temporal_activity_protects_static_regions() {
    for (BitDepth const depth : depths) {
        EncoderConfig config;
        config.width = 224;
        config.height = 64;
        config.bit_depth = depth;
        config.superblock_size = 64;
        config.decisions.feature_overrides.push_back({
            .field = &PictureFeatures::temporal_aq,
            .level = 1,
        });
        auto const seq = SequenceControl::create(config);
        CHECK(seq.has_value());
        if (!seq) {
            return;
        }
        auto const make = [&] {
            auto source = Picture::create(seq->width, seq->height, seq->format, seq->border);
            CHECK(source.has_value());
            return std::move(*source);
        };
        PictureControl previous(*seq, make(), 0);
        PictureControl picture(*seq, make(), 1);
        auto const current = picture.source.coded_plane(0);
        auto const prior = previous.source.coded_plane(0);
        for (int y = 0; y < current.height; ++y) {
            std::ranges::fill(prior.row(y), 0);
            std::ranges::fill(current.row(y).first(128), 0);
            std::ranges::fill(current.row(y).subspan(128), max_sample(depth));
        }
        picture.features = seq->picture_features({});
        picture.qindex = 120;
        measure_temporal_activity(*seq, picture, previous);
        adaptive_quantization(*seq, picture);
        prepare_superblock_quantizers(*seq, picture);
        for (size_t i = 0; i < 4; ++i) {
            CHECK(picture.superblock_quantizers[i].qindex == (i < 2 ? 104 : 136));
        }
        picture.superblock_priors.clear();
        measure_temporal_activity(*seq, picture, picture);
        adaptive_quantization(*seq, picture);
        prepare_superblock_quantizers(*seq, picture);
        CHECK(!picture.delta_q_res);
    }
}

// Four coded superblocks cover nine analysis cells. Only the right edge
// has activity, with the same variance in its half and quarter superblocks.
void inter_activity_uses_the_coded_grid() {
    EncoderConfig config;
    config.width = 384;
    config.height = 384;
    config.superblock_size = 256;
    config.lookahead_tools.aq = true;
    auto const seq = SequenceControl::create(config);
    CHECK(seq.has_value());
    if (!seq) {
        return;
    }
    auto source = Picture::create(seq->width, seq->height, seq->format, seq->border);
    CHECK(source.has_value());
    PictureControl picture(*seq, std::move(*source), 0);
    picture.type = FrameType::Inter;
    picture.qindex = 120;
    CHECK(picture.sb_activity.size() == 9);
    picture.sb_activity = {0, 0, 0, 0, 0, 4096 * 512, 0, 0, 4096 * 256};
    adaptive_quantization(*seq, picture);
    CHECK(picture.superblock_priors.size() == 4);
    prepare_superblock_quantizers(seq->for_frame(false), picture);
    CHECK(picture.superblock_quantizers.size() == 4);
    for (size_t i = 0; i < picture.superblock_quantizers.size(); ++i) {
        CHECK(picture.superblock_quantizers[i].qindex == (i % 2 == 0 ? 112 : 128));
    }
}

// Every superblock changes qindex by several steps from its neighbour. Each
// codes one leaf, and every id matches the reference. The predicted map wins.
void temporal_prediction_can_beat_delta_q() {
    EncoderConfig config;
    config.width = 512;
    config.height = 64;
    config.superblock_size = 64;
    config.lookahead_tools.aq_segments = AqSegments::Auto;
    auto const seq = SequenceControl::create(config);
    CHECK(seq.has_value());
    if (!seq) {
        return;
    }
    auto make = [&](int border) {
        auto source = Picture::create(seq->width, seq->height, seq->format, border);
        CHECK(source.has_value());
        return std::move(*source);
    };
    ObjectPool<CodingState> states(1, [&](size_t) {
        return CodingState(*seq, make(0));
    });
    ObjectPool<ReferenceEntry> entries(2, [&](size_t) {
        return ReferenceEntry(*seq);
    });
    PictureControl picture(*seq, make(seq->border), 0);
    picture.coding = states.try_acquire();
    picture.reference = entries.try_acquire().share();
    picture.type = FrameType::Inter;
    picture.qindex = 120;
    picture.frame.derived.derived_primary_ref_frame = 0;
    auto const previous = entries.try_acquire().share();
    std::array<int8_t, 4> const deltas{-8, 4, -4, 8};
    std::array<uint8_t, 4> const ids{3, 2, 1, 4};
    for (size_t i = 0; i < previous->segments.size(); ++i) {
        previous->segments[i].id = ids[(i / 16) % ids.size()];
    }
    picture.references.emplace_back(previous);
    for (int col = 0; col < seq->sb_cols; ++col) {
        auto const index = static_cast<size_t>(col);
        picture.superblock_priors.push_back({.qindex_offset = deltas[index % deltas.size()]});
        picture.coding->superblocks[index].partitions.push_back(PartitionType::None);
        picture.coding->mode_info.place(
            PlaneGroup::Luma,
            {.mi_col = col * 16, .size = seq->superblock_size}
        );
    }
    load_frame_cdfs(*seq, picture);
    prepare_superblock_quantizers(*seq, picture);
    choose_aq_segments(*seq, picture);
    CHECK(!picture.delta_q_res);
    CHECK(picture.segmentation && picture.segmentation->temporal_update);
    CHECK(std::ranges::all_of(picture.reference->segments, &SegmentCell::predicted));
    auto const bounds = tile_mi_bounds(*seq, seq->tiles.front());
    IntraBlockSyntax block;
    block.mi_col = 16;
    auto const predicted = segment_syntax(*seq, picture, bounds, block);
    CHECK(predicted.seg_id_predicted);
    CHECK(predicted.pred_context == 1);
    picture.frame.derived.derived_primary_ref_frame = 1;
    auto const explicit_id = segment_syntax(*seq, picture, bounds, block);
    CHECK(!explicit_id.seg_id_predicted);
    CHECK(explicit_id.pred_context == 0);
    CHECK(std::cmp_equal(block.segment_id, ids[1]));
}

} // namespace

int main() {
    temporal_activity_protects_static_regions();
    inter_activity_uses_the_coded_grid();
    temporal_prediction_can_beat_delta_q();
    activity_sets_quantizers_and_lambdas();
    the_step_divides_every_offset();
    targets_are_reachable_without_clipping();
    return check_result();
}
