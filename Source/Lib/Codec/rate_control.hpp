#pragma once

#include "Bitstream/frame_type.hpp"
#include "Codec/first_pass.hpp"
#include "Codec/prediction_structure.hpp"
#include "Common/sample.hpp"
#include "Globals/contracts.hpp"
#include "Quant/quantizer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace nyav2 {

class SequenceControl;

enum class RateControlMode : uint8_t {
    // Constant quality: the quantizer depends only on the picture's place in the structure.
    Crf,
    // Constant quality with a maximum bitrate: `--qp`, or coarser where the stream would
    // exceed the bitrate.
    CappedCrf,
    // A target bitrate over the stream, planned with lookahead or a complete first pass.
    Vbr,
    // A target bitrate through a decoder buffer of a given size, picture by picture. Low delay.
    Cbr,
};

// The decoder buffer, in milliseconds of the channel bitrate: its size, its level
// when decoding starts and the level the controller steers to (SVT-AV1's --buf-sz,
// --buf-initial-sz and --buf-optimal-sz).
struct BufferConfig {
    int size_ms = 1000;
    int initial_ms = 600;
    int optimal_ms = 600;
    // VBR peak in bits per second. Zero disables VBV for VBR. Capped CRF and CBR use
    // their configured bitrate as the channel rate.
    int64_t max_rate = 0;
    // Fill an unused cumulative CBR budget with AV2 padding OBUs.
    bool padding = false;
};

[[nodiscard]] constexpr bool is_valid(BufferConfig const& buffer) {
    return buffer.size_ms >= 20 && buffer.size_ms <= 10000 && buffer.initial_ms >= 20
           && buffer.initial_ms <= buffer.size_ms && buffer.optimal_ms >= 20
           && buffer.optimal_ms <= buffer.size_ms;
}

// The user's quality setting uses AVM's `--qp` scale: 0 to 255 at every bit depth. The
// quantizer index of the bitstream is 24 higher for each bit of depth above 8.
inline constexpr int max_qp = 255;

// Quantizer index offsets from the `--qp` base: of key pictures, and of the other pictures by
// temporal layer.
struct LayerOffsets {
    int key = 0;
    std::array<int, max_hierarchical_levels> layers{};
};

// The offsets of a prediction structure, from the measured table in `rate_control.cpp`. When
// every picture is a key (`key_interval` 1) none is offset.
[[nodiscard]] LayerOffsets layer_offsets(StructureConfig const& structure) NY_PRE(
    is_valid(structure)
);

struct RateControlConfig {
    RateControlMode mode = RateControlMode::Crf;
    int qp = 160;
    LayerOffsets offsets;
    // Bits per second: the target of `Vbr` and `Cbr`, the maximum of `CappedCrf`.
    int64_t bitrate = 0;
    BufferConfig buffer{};
    uint32_t frame_rate_num = 30;
    uint32_t frame_rate_den = 1;
    // Pictures the stream will have, when the caller knows; 0 when it does not.
    int64_t picture_count = 0;
    // The structure the pictures are planned with.
    StructureConfig structure{};
    // Pictures after a picture, in decode order, that initial rate control holds so that the
    // controller sees their first pass: a mini-GOP for `CappedCrf` and `Vbr`.
    int lookahead = 0;
    // Blocks the first pass measures in a picture (`FirstPassStats::blocks`).
    int32_t first_pass_blocks = 0;
    // In display order. Empty for one pass. The caller owns these records.
    std::span<PassRecord const> first_pass{}; // NOLINT(readability-redundant-member-init):
                                              // designated initializers may omit it.
};

[[nodiscard]] bool valid_first_pass(RateControlConfig const& config, BitDepth depth);

// What the rate model knows of a picture before it is coded: its place in the structure and
// the costs the first pass measured (Codec/first_pass.hpp).
struct RatePicture {
    int64_t decode_order = 0;
    int64_t display_order = 0;
    FrameType type = FrameType::Key;
    uint8_t temporal_layer = 0;
    int64_t intra_cost = 0;
    int64_t inter_cost = 0;
    // The first picture of a scene (Codec/scene_detection.hpp).
    bool scene_cut = false;
};

// Whether the controller chooses a `--qp` base at a picture of this layer: at every picture
// in low delay, and in random access at the pictures below the top two layers (of layers 0
// and 1 at least). A mini-GOP of 8 has two such pictures and one of 16 has four, so a decision
// covers about four pictures at any size, and the pictures between two decisions still run
// side by side.
[[nodiscard]] constexpr bool rate_decision_at(RateControlConfig const& config, int temporal_layer) {
    return config.mode != RateControlMode::Crf
           && (config.structure.kind == StructureKind::LowDelay
               || temporal_layer <= std::max(1, config.structure.levels - 3));
}

// The most pictures a `PictureControl::rate_horizon` of `sequence` holds.
[[nodiscard]] size_t rate_horizon_capacity(SequenceControl const& sequence);

// Everything the quantizer choice of one picture may depend on. The pipeline fills it before
// the picture starts, so the choice does not depend on when other pictures finish.
struct RateControlInput {
    // The `--qp` base the rate controller chose for the picture; nullopt for the configured one.
    std::optional<int> base_qp = std::nullopt;
    FrameType type = FrameType::Key;
    uint8_t temporal_layer = 0;
    BitDepth bit_depth = BitDepth::Ten;
    // The share of the picture that no later picture inherits, in 1/65536, from the temporal
    // dependency model (Codec/tpl.hpp); nullopt where the model has no data. It refines the
    // layer table: the picture's step is the `--qp` base's times its square root, or the
    // table's when that is finer.
    std::optional<int> retained_q16;
};

struct QpDecision {
    // Base quantizer index of the picture, in [min_qindex, max_qindex(depth)].
    int qindex = 0;
};

// The range of a `--qp` base the controller may choose. It reaches past `max_qp` so that a key,
// which the layer table codes below the base, can use the coarsest quantizer.
inline constexpr int max_base_qp = max_qp + 40;

// A pure function: the same input gives the same quantizer on any thread at any time.
[[nodiscard]] QpDecision
assign_qp(RateControlConfig const& config, RateControlInput const& input) NY_PRE(config.qp >= 0 && config.qp <= max_qp) NY_PRE(
    input.temporal_layer < max_hierarchical_levels
) NY_PRE(!input.base_qp || (*input.base_qp >= 0 && *input.base_qp <= max_base_qp));

// What the controller has done so far, for tests and reports.
struct RateStatus {
    int64_t pictures = 0;
    int64_t bits = 0;
    // With a channel rate: the level of the decoder buffer in bits, and the pictures that found it
    // short of their bits (an underflow: the decoder would have to wait) or left it full (an
    // overflow: the channel would have to idle or carry padding).
    int64_t buffer_level = 0;
    int64_t padding_bits = 0;
    int64_t underflows = 0;
    int64_t overflows = 0;
};

// Called in decode order, before publishing a packet. bits_before includes earlier
// padding. The model learns from the unpadded size and debits the same padded size.
void pad_cbr(
    RateControlConfig const& config,
    int64_t decode_order,
    int64_t bits_before,
    std::vector<uint8_t>& unit
);

// The rate controller of the bitrate modes. It lives in the picture manager, which calls it
// in decode order.
//
// The rate model. A picture's size is predicted from its class (a key, or an inter picture of
// a temporal layer), its first-pass cost per block and its quantizer index:
//     bits = overhead + blocks * (cost per block + floor) * 2^(level - slope * qindex)
// Bits fall with the quantizer at a rate that depends on the content: by half for each
// doubling of the step for most pictures, and three times as fast where a picture is noise
// that a coarser step stops coding (ticket 88 measured both on the 1080p clips). So each class
// keeps a point and two slopes, not a factor. The point is the level at the quantizer index
// the class last coded at, corrected by half of each coded picture's error in log2 as x264's
// predictors (ratecontrol.c, update_predictor) and libaom's rate correction factors are. The
// less of a picture's predicted size the first pass measured, the less of its error the level
// takes: a black picture teaches nothing. The slopes are the one below the point and the one
// above it, each learned between two pictures coded at least 8 indices apart. What makes one
// layer steeper below a quantizer than its constants is noise, which every layer has, so the
// other inter classes take the excess too. A class starts from measured constants, and an
// inter class that has coded nothing takes the mean distance of the other inter classes from
// theirs. A scene cut starts every class from its constants again. Everything is integer, so
// the decisions are the same on every machine.
//
// `Vbr` and `CappedCrf` decide at the pictures `rate_decision_at` names: the first of a
// mini-GOP in decode order and the pictures of the layers below the top two. Each waits for the
// sizes of the pictures before it, the most expensive of the mini-GOP. For a decision, picture
// decision and initial rate control list the pictures known then
// (`PictureControl::rate_horizon`): the rest of the mini-GOP and the lookahead behind it. The
// controller picks the `--qp` base at which the model predicts that a window of pictures meets
// its budget: the listed mini-GOP, then pictures like the first listed inter mini-GOP up to the
// window's end, and the keys the key interval places there. The window is the rest of the
// stream when its length is known, else the key interval or four seconds, and its budget is its
// share of the bitrate less what the stream is over so far. So a key is paid for over the
// window, not by the mini-GOP after it, and a wrong prediction is corrected over the window,
// not at once: between corrections the stream is coded as constant quality is, with the layer
// table and the temporal dependency model on top of the chosen base. A decision lowers the base
// by a bounded step, because the model is least reliable at quantizers finer than it has seen.
// `CappedCrf` takes the coarser of that base and `--qp`, and banks nothing while it is under
// the cap.
//
// VBV for VBR with a peak and for capped CRF. The channel delivers at most max_rate
// (the cap for capped CRF) and idles at capacity. Starting at initial_ms, remove one
// complete temporal unit at each decode tick, then refill for one frame period. Thus no
// picture may cost more than the level before removal. Before each decision simulate the
// mini-GOP with a margin for size error and raise its base until every removal fits. The
// actual sizes update the level, including any debt. This is a fixed-cadence encoder
// constraint, not AV2 Annex E signalling or level verification. A prediction error or
// even the coarsest quantizer costing too much can still cause a reported underflow.
//
// `Cbr` decides at every picture, with the target size and the buffer of libaom's one-pass
// CBR (av1_calc_pframe_target_size_one_pass_cbr, av1_calc_iframe_target_size_one_pass_cbr,
// update_buffer_level): the picture's share of the bitrate, moved by up to half with the
// buffer's distance from its optimal level. The base is the one at which a period of the
// low-delay layers meets that target per picture, made coarser until the picture itself is
// predicted to take at most half of what the buffer holds, or a quarter for the first picture
// of its class, whose size nothing has checked the model against. A key takes that much.
//
// Determinism. A decision reads the sizes of every picture before it in decode order, and
// the picture manager takes such a picture in only when they are all known.
class RateController {
  public:
    RateController(RateControlConfig const& config, BitDepth depth);

    // Starts the next picture in decode order and gives the `--qp` base to code it at, nullopt
    // for `Crf`. `horizon` is the picture's `rate_horizon`: not empty where the controller
    // decides, and then every picture started before must be finished. `retained_q16` is the
    // temporal dependency model's share for the picture (`RateControlInput::retained_q16`).
    [[nodiscard]] std::optional<int> start(
        RatePicture const& picture,
        std::span<RatePicture const> horizon,
        std::optional<int> retained_q16
    );

    // The coded size of the earliest started picture that is not finished.
    void finish(int64_t bits) NY_PRE(bits >= 0);

    [[nodiscard]] RateStatus status() const {
        return status_;
    }

  private:
    // Keys, then inter pictures by temporal layer.
    static constexpr size_t class_count = 1 + static_cast<size_t>(max_hierarchical_levels);

    struct ClassState {
        // The model's point: log2 of bits per block and unit of cost, in 1/65536, at the
        // quantizer index `anchor` (as of 8-bit video), and the slope per index.
        int64_t level_q16 = 0;
        int64_t slope_below_q16 = 0;
        int64_t slope_above_q16 = 0;
        int anchor = 0;
        int64_t observations = 0;
        // What the temporal dependency model takes off the table's quantizer index, averaged.
        int tpl_offset_q4 = 0;
    };

    struct Pending {
        size_t rate_class = 0;
        int qindex = 0;
        // log2 of blocks times cost per block, in 1/65536, and the share of that cost the
        // first pass measured (the rest is the floor every picture gets), in 1/256.
        int64_t scale_q16 = 0;
        int64_t measured_q8 = 0;
        int tpl_offset = 0;
        bool has_tpl = false;
        int64_t pass_prediction = 0;
    };

    // The first pass may have used a different hierarchy. Match by display order.
    struct Estimate {
        size_t rate_class = 0;
        int qindex = 0;
        int64_t content_q16 = 0;
        int64_t overhead = 0;
        int64_t weight = 0;

        [[nodiscard]] int64_t bits(int index, int64_t correction_q16 = 0) const;
    };

    void allocate_pass();
    [[nodiscard]] int two_pass_qp(
        std::span<RatePicture const> horizon,
        std::optional<int> retained_q16
    ) const;
    std::vector<Estimate> estimates_;
    std::array<int64_t, class_count> pass_correction_q16_{};
    int64_t remaining_weight_ = 0;

    [[nodiscard]] int64_t budget(int64_t pictures) const;
    // The level of a class at a quantizer index of 8-bit video.
    [[nodiscard]] int64_t level_q16(size_t rate_class, int qindex) const;
    [[nodiscard]] int64_t scale_q16(RatePicture const& picture) const;
    [[nodiscard]] int64_t measured_q8(RatePicture const& picture) const;
    // The quantizer index of a picture coded at `base_qp`: of the picture being started, whose
    // share from the temporal dependency model is known, and of a picture ahead of it.
    [[nodiscard]] int exact_qindex(
        int base_qp,
        RatePicture const& picture,
        std::optional<int> retained_q16
    ) const;
    [[nodiscard]] int planned_qindex(int base_qp, RatePicture const& picture) const;
    [[nodiscard]] int64_t predicted_bits(RatePicture const& picture, int qindex) const;
    // The predicted size of one period of the low-delay layers of pictures like `picture`.
    [[nodiscard]] int64_t period_bits(int base_qp, RatePicture const& picture) const;
    [[nodiscard]] int planned_qp(
        std::span<RatePicture const> horizon,
        std::optional<int> retained_q16
    ) const;
    [[nodiscard]] int64_t refill(int64_t tick) const;
    [[nodiscard]] int vbv_qp(
        std::span<RatePicture const> horizon,
        std::optional<int> retained_q16
    ) const;
    [[nodiscard]] int buffered_qp(
        RatePicture const& picture,
        std::optional<int> retained_q16
    ) const;

    RateControlConfig config_;
    BitDepth depth_;
    std::array<ClassState, class_count> classes_{};
    // Started pictures that are not finished, in decode order.
    std::vector<Pending> pending_;
    int base_qp_ = 0;
    int64_t started_ = 0;
    int64_t decisions_ = 0;
    int64_t since_key_ = 0;
    // The pictures started of the current mini-GOP of inter pictures, from its head.
    std::vector<RatePicture> group_;
    // Channel rate in bits per second, buffer in bits.
    int64_t channel_rate_ = 0;
    int64_t buffer_size_ = 0;
    int64_t buffer_optimal_ = 0;
    RateStatus status_;
};

} // namespace nyav2
