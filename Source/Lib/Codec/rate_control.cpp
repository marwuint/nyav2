#include "Codec/rate_control.hpp"

#include "Bitstream/obu.hpp"
#include "Codec/sequence_control.hpp"
#include "Codec/tpl.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

namespace nyav2 {

namespace {

constexpr int qindex_per_depth_bit = 24;

// Quantizer index offsets by structure and number of temporal layers: {key, layer 0, ...,
// layer 5}. The top layer is coded at the `--qp` base, as in AVM, the base layer below it in
// even steps, and the key 16 below the base. Measured on 17 frames of the four 1080p clips at
// `--qp` 110 to 210, preset 12, by the mean BD-rate of PSNR-Y and XPSNR (ticket 65): random
// access 4 layers with steps of 6 and 5 layers with steps of 4, low delay 4 layers with steps
// of 4. The rows not measured put the base layer 16 below the top.
using OffsetRow = std::array<int8_t, 1 + max_hierarchical_levels>;
constexpr std::array<OffsetRow, max_hierarchical_levels> random_access_offsets{
    OffsetRow{-16, 0, 0, 0, 0, 0, 0},
    OffsetRow{-32, -16, 0, 0, 0, 0, 0},
    OffsetRow{-32, -16, -8, 0, 0, 0, 0},
    OffsetRow{-34, -18, -12, -6, 0, 0, 0},
    OffsetRow{-32, -16, -12, -8, -4, 0, 0},
    OffsetRow{-32, -16, -13, -10, -6, -3, 0},
};
constexpr std::array<OffsetRow, max_hierarchical_levels> low_delay_offsets{
    OffsetRow{-16, 0, 0, 0, 0, 0, 0},
    OffsetRow{-32, -16, 0, 0, 0, 0, 0},
    OffsetRow{-32, -16, -8, 0, 0, 0, 0},
    OffsetRow{-28, -12, -8, -4, 0, 0, 0},
    OffsetRow{-32, -16, -12, -8, -4, 0, 0},
    OffsetRow{-32, -16, -13, -10, -6, -3, 0},
};

} // namespace

LayerOffsets layer_offsets(StructureConfig const& structure) {
    if (structure.key_interval == 1) {
        return {};
    }
    auto const& table =
        structure.kind == StructureKind::LowDelay ? low_delay_offsets : random_access_offsets;
    OffsetRow const& row = table[static_cast<size_t>(structure.levels - 1)];
    LayerOffsets offsets{.key = row[0]};
    std::ranges::copy(std::span{row}.subspan(1), offsets.layers.begin());
    return offsets;
}

size_t rate_horizon_capacity(SequenceControl const& sequence) {
    if (sequence.rate_control.mode == RateControlMode::Crf) {
        return 0;
    }
    // A release of picture decision holds at most the end of one mini-GOP and a key, or one
    // mini-GOP; initial rate control adds its window.
    return (2 * static_cast<size_t>(mini_gop_size(sequence.structure)))
           + static_cast<size_t>(std::max(sequence.lookahead, sequence.rate_control.lookahead)) + 2;
}

QpDecision assign_qp(RateControlConfig const& config, RateControlInput const& input) {
    int const depth_offset = (bit_count(input.bit_depth) - 8) * qindex_per_depth_bit;
    int const lowest = min_qindex + 1;
    int const highest = max_qindex(input.bit_depth);
    int const picture_offset = input.type == FrameType::Key
                                   ? config.offsets.key
                                   : config.offsets.layers[input.temporal_layer];
    int const qp = input.base_qp.value_or(config.qp);
    int const table = std::clamp(qp + depth_offset + picture_offset, lowest, highest);
    if (!input.retained_q16) {
        return {.qindex = table};
    }
    // The model may code a picture finer than the table, never coarser. Unbounded, it coded keys
    // up to 32 indices coarser, which gained in PSNR-Y and lost in SSIM and XPSNR (ticket 68).
    int const leaf = std::clamp(qp + depth_offset, lowest, highest);
    int const modelled = leaf + tpl_picture_offset(*input.retained_q16, leaf, input.bit_depth);
    return {.qindex = std::min(table, modelled)};
}

// Fixed point: the shifts below scale values that are not negative.
// NOLINTBEGIN(bugprone-signed-bitwise)
namespace {

// log2 of `value` in 1/65536, rounded down. `value` is at least 1.
[[nodiscard]] constexpr int64_t log2_q16(uint64_t value) {
    int const whole = 63 - std::countl_zero(value);
    // The mantissa, in [1, 2), with 31 fractional bits. Each squaring yields one bit.
    uint64_t mantissa = whole >= 31 ? value >> (whole - 31) : value << (31 - whole);
    int64_t result = int64_t{whole} << 16;
    for (int bit = 15; bit >= 0; --bit) {
        mantissa *= mantissa;
        if (mantissa >= (uint64_t{1} << 63)) {
            result |= int64_t{1} << bit;
            mantissa >>= 32;
        } else {
            mantissa >>= 31;
        }
    }
    return result;
}

// 2^(2^-k) for k from 1 to 16, in 1/2^32.
constexpr std::array<uint64_t, 16> binary_roots{
    6074001000,
    5107605667,
    4683695048,
    4485121744,
    4389014833,
    4341736423,
    4318288544,
    4306612134,
    4300785774,
    4297875550,
    4296421177,
    4295694175,
    4295330720,
    4295149004,
    4295058149,
    4295012722,
};
constexpr int64_t max_exponent_q16 = int64_t{60} << 16;

// 2 to the power of `exponent` / 65536, rounded down, for exponents from 0 to 60.
[[nodiscard]] constexpr int64_t exp2_q16(int64_t exponent) {
    exponent = std::clamp<int64_t>(exponent, 0, max_exponent_q16);
    // The fraction's power, in [1, 2), with 30 fractional bits.
    uint64_t mantissa = uint64_t{1} << 30;
    for (size_t k = 0; k < binary_roots.size(); ++k) {
        if (((exponent >> (15 - k)) & 1) != 0) {
            mantissa = (mantissa * binary_roots[k]) >> 32;
        }
    }
    auto const whole = static_cast<int>(exponent >> 16);
    return static_cast<int64_t>(whole >= 30 ? mantissa << (whole - 30) : mantissa >> (30 - whole));
}

static_assert(log2_q16(1) == 0 && log2_q16(1024) == int64_t{10} * 65536);
static_assert(exp2_q16(0) == 1 && exp2_q16(20 << 16) == 1 << 20);
// log2(181) is 7.49985, and 2^10.5 is 1448.15.
static_assert(log2_q16(181) >= 491500 && log2_q16(181) <= 491520);
static_assert(exp2_q16((21 << 16) / 2) == 1448);

// The rate model's starting point per class: the level at quantizer index 0 and the slope per
// index, both log2 in 1/65536, for a cost per block and a quantizer index of 8-bit video.
// Fitted to 48 frames of three 1080p clips at presets 8 and 12 and `--qp` 65 to 245 (ticket
// 88; the fourth clip opens on black). Bits halve 1.1 times (keys) to 1.8 times (top layers)
// per doubling of the quantizer step. A clip's pictures cost up to 2.8 times more or less than
// the levels say, the top layers' the most, which the first coded picture of a class corrects.
struct ClassModel {
    int64_t level_q16;
    int64_t slope_q16;
};

constexpr std::array<ClassModel, 1 + max_hierarchical_levels> class_models{
    ClassModel{.level_q16 = 133410, .slope_q16 = 2994},
    ClassModel{.level_q16 = 253866, .slope_q16 = 3739},
    ClassModel{.level_q16 = 257303, .slope_q16 = 4016},
    ClassModel{.level_q16 = 260482, .slope_q16 = 4315},
    ClassModel{.level_q16 = 272658, .slope_q16 = 4760},
    ClassModel{.level_q16 = 253550, .slope_q16 = 4992},
    ClassModel{.level_q16 = 253550, .slope_q16 = 4992},
};
// What is added to the cost per block, and the bits a picture takes whatever its content,
// as blocks over `overhead_blocks`.
constexpr int64_t cost_floor = 8;
constexpr int64_t overhead_blocks = 2;
// The least content the model tells from none, as a share of the overhead.
constexpr int64_t least_content_share = 4;
// A slope stays between half a halving and four halvings per doubling of the step. It follows
// two pictures at least `min_slope_distance` indices apart, the more the further apart.
constexpr int64_t min_slope_q16 = 65536 / 48;
constexpr int64_t max_slope_q16 = 65536 / 6;
constexpr int min_slope_distance = 8;
constexpr int full_slope_distance = 32;
// The most one decision of `Vbr` and `CappedCrf` lowers the base below the one before.
constexpr int max_base_drop = 16;

// Of a coded picture's error in log2: how much of it the level takes, and how far one picture
// may move it.
constexpr int64_t level_gain_q8 = 128;
constexpr int64_t first_level_gain_q8 = 192;
constexpr int64_t max_innovation_q16 = int64_t{2} << 16;

// `Vbr` without a known length plans over the key interval, or over this many seconds.
constexpr int64_t window_seconds = 4;
// libaom's undershoot and overshoot limits of the CBR target, in percent of the picture's
// share, applied as halves.
constexpr int64_t buffer_adjust_percent = 100;

[[nodiscard]] size_t class_of(RatePicture const& picture) {
    return picture.type == FrameType::Key ? 0 : 1 + size_t{picture.temporal_layer};
}

// The unstarted part of this mini-GOP in decode order. Low delay makes
// a separate rate decision for each picture.
[[nodiscard]] std::span<RatePicture const> rate_group(
    std::span<RatePicture const> horizon,
    StructureKind kind
) {
    size_t count = horizon.empty() ? 0 : 1;
    while (kind != StructureKind::LowDelay && count < horizon.size()
           && horizon[count].temporal_layer > 0) {
        ++count;
    }
    return horizon.first(count);
}

// The lowest base in [low, high] at which `bits` is at most `limit`; `high` when none is.
// `bits` does not grow with the base.
template<typename Bits>
[[nodiscard]] int lowest_qp(int low, int high, int64_t limit, Bits const& bits) {
    while (low < high) {
        int const middle = low + ((high - low) / 2);
        if (bits(middle) <= limit) {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    return low;
}

// Only pad a deficit after the whole stream so far, so a large key is repaid before
// padding resumes. Carry fractional bytes and a one-byte gap to the next tick.
[[nodiscard]] int64_t padding_bytes(
    RateControlConfig const& config,
    int64_t count,
    int64_t coded_bits
) {
    if (!config.buffer.padding) {
        return 0;
    }
    __int128_t const budget =
        (__int128_t{config.bitrate} * count * config.frame_rate_den) / config.frame_rate_num;
    __int128_t const bytes = (budget - coded_bits) / 8;
    return bytes < 2 ? 0 : static_cast<int64_t>(std::min<__int128_t>(bytes, UINT32_MAX));
}

} // namespace

void pad_cbr(
    RateControlConfig const& config,
    int64_t decode_order,
    int64_t bits_before,
    std::vector<uint8_t>& unit
) {
    auto size = static_cast<size_t>(
        padding_bytes(config, decode_order + 1, bits_before + (8 * std::ssize(unit)))
    );
    if (size == 0) {
        return;
    }
    // AV2 5.16 and 6.15. Layer zero, one-byte header. Empty payloads are legal.
    // When leb128 grows by one byte (e.g. 129 bytes total), no single OBU has
    // exactly that length. Split off a two-byte empty OBU.
    static uint8_t const header = [] {
        BitWriter writer;
        write_obu_header(writer, {.type = ObuType::Padding, .xlayer_id = 0});
        return writer.bytes().front();
    }();
    auto const body_size = [](size_t bytes) {
        size_t const minimum = bytes - leb128_size(bytes - 1);
        return bytes - leb128_size(minimum);
    };
    size_t body = body_size(size);
    if (body + leb128_size(body) != size) {
        write_leb128(unit, 1);
        unit.push_back(header);
        size -= 2;
        body = body_size(size);
    }
    write_leb128(unit, body);
    unit.push_back(header);
    if (body > 1) {
        unit.resize(unit.size() + body - 1, 0);
        unit.back() = 0x80;
    }
}

bool valid_first_pass(RateControlConfig const& config, BitDepth depth) {
    auto const records = config.first_pass;
    if (records.empty()) {
        return true;
    }
    if (config.mode != RateControlMode::Vbr || std::ssize(records) != config.picture_count
        || records.size() > INT32_MAX || records.front().frame_type != 0
        || records.front().display_order != 0) {
        return false;
    }
    int64_t display = 0;
    // The scene detector reads these costs before the live first pass can
    // check them. An 8x8 SATD has 64 coefficients of at most 64 12-bit samples.
    int64_t const max_cost = int64_t{config.first_pass_blocks} * 64 * 64 * 4095;
    for (PassRecord const& record : records) {
        if (record.display_order != display++ || record.qindex <= min_qindex
            || record.qindex > max_qindex(depth) || record.bits <= 0 || record.bits % 8 != 0
            || record.temporal_layer < 0 || record.temporal_layer >= max_hierarchical_levels
            || (record.frame_type != 0 && record.frame_type != 1)
            || (record.frame_type == 0 && record.temporal_layer != 0)
            || record.stats.blocks != config.first_pass_blocks || record.stats.inter_cost < 0
            || record.stats.intra_cost < record.stats.inter_cost
            || record.stats.intra_cost > max_cost || record.stats.intra_blocks < 0
            || record.stats.intra_blocks > record.stats.blocks) {
            return false;
        }
    }
    return true;
}

// The first pass measured this picture at its actual quantizer, including layer and TPL
// offsets. Move only the content along the class slope. A bounded weight keeps even a clip
// of INT32_MAX pictures representable, including during the search at very fine quantizers.
int64_t RateController::Estimate::bits(int index, int64_t correction_q16) const {
    int64_t const slope = class_models[rate_class].slope_q16;
    int64_t const content = exp2_q16(content_q16 + correction_q16 + (slope * (qindex - index)));
    return std::min<int64_t>(UINT32_MAX, overhead + content);
}

// Search the whole clip once for a common quality (x265's analyseABR2Pass). At that quality
// the sum of a scene's weights gives it its share of the clip, and a mini-GOP's sum gives
// it its share of the scene. The intermediate scene totals cancel in the ratio below.
void RateController::allocate_pass() {
    estimates_.resize(config_.first_pass.size());
    int64_t const overhead = config_.first_pass_blocks / overhead_blocks;
    for (PassRecord const& record : config_.first_pass) {
        int64_t const fixed = std::min(record.bits - 1, overhead);
        estimates_[static_cast<size_t>(record.display_order)] = {
            .rate_class =
                record.frame_type == 0 ? 0 : static_cast<size_t>(1 + record.temporal_layer),
            .qindex = record.qindex,
            .content_q16 = log2_q16(static_cast<uint64_t>(record.bits - fixed)),
            .overhead = fixed,
        };
    }
    auto const weight = [&](Estimate const& estimate, int base) {
        RatePicture const picture{
            .type = estimate.rate_class == 0 ? FrameType::Key : FrameType::Inter,
            .temporal_layer =
                static_cast<uint8_t>(estimate.rate_class == 0 ? 0 : estimate.rate_class - 1),
        };
        return estimate.bits(planned_qindex(base, picture));
    };
    int const common = lowest_qp(0, max_base_qp, budget(config_.picture_count), [&](int base) {
        int64_t sum = 0;
        for (Estimate const& estimate : estimates_) {
            sum += weight(estimate, base);
        }
        return sum;
    });
    for (Estimate& estimate : estimates_) {
        estimate.weight = weight(estimate, common);
        remaining_weight_ += estimate.weight;
    }
}

// As in SVT-AV1's calculate_total_gf_group_bits, divide the bits left by the complexity
// left. Revisit the unstarted part of this mini-GOP at each decision, so an error in the
// size of its anchor need not wait for the next one.
int RateController::two_pass_qp(
    std::span<RatePicture const> horizon,
    std::optional<int> retained_q16
) const {
    auto const group = rate_group(horizon, config_.structure.kind);
    int64_t weight = 0;
    for (RatePicture const& picture : group) {
        weight += estimates_[static_cast<size_t>(picture.display_order)].weight;
    }
    int64_t const left = std::max<int64_t>(0, budget(config_.picture_count) - status_.bits);
    auto const target = static_cast<int64_t>((__int128_t{left} * weight) / remaining_weight_);
    int const floor = decisions_ > 0 ? std::max(base_qp_ - max_base_drop, 0) : 0;
    return lowest_qp(floor, max_base_qp, target, [&](int base) {
        int64_t sum = 0;
        for (RatePicture const& picture : group) {
            int const index = picture.decode_order == started_
                                  ? exact_qindex(base, picture, retained_q16)
                                  : planned_qindex(base, picture);
            Estimate const& estimate = estimates_[static_cast<size_t>(picture.display_order)];
            // With a different hierarchy the first pass can have coded a leaf as a base.
            sum += class_of(picture) == estimate.rate_class
                       ? estimate.bits(index, pass_correction_q16_[estimate.rate_class])
                       : predicted_bits(picture, index);
        }
        return sum;
    });
}

RateController::RateController(RateControlConfig const& config, BitDepth depth)
    : config_(config)
    , depth_(depth)
    , base_qp_(config.qp) {
    // The picture manager admits a bounded number of pictures at once.
    pending_.reserve(32);
    if (!config_.first_pass.empty()) {
        allocate_pass();
    }
    group_.reserve(size_t{1} << (max_hierarchical_levels - 1));
    channel_rate_ =
        config_.mode == RateControlMode::Vbr ? config_.buffer.max_rate : config_.bitrate;
    if (channel_rate_ > 0) {
        buffer_size_ = (channel_rate_ * config_.buffer.size_ms) / 1000;
        buffer_optimal_ = (channel_rate_ * config_.buffer.optimal_ms) / 1000;
        status_.buffer_level = (channel_rate_ * config_.buffer.initial_ms) / 1000;
    }
}

int64_t RateController::budget(int64_t pictures) const {
    // bitrate * pictures * den / num without leaving 64 bits.
    uint64_t const scaled = static_cast<uint64_t>(config_.bitrate) * config_.frame_rate_den;
    uint64_t const whole = scaled / config_.frame_rate_num;
    uint64_t const rest = scaled % config_.frame_rate_num;
    auto const count = static_cast<uint64_t>(pictures);
    return static_cast<int64_t>((whole * count) + ((rest * count) / config_.frame_rate_num));
}

int64_t RateController::level_q16(size_t rate_class, int qindex) const {
    ClassState const& state = classes_[rate_class];
    if (state.observations > 0) {
        int64_t const slope = qindex < state.anchor ? state.slope_below_q16 : state.slope_above_q16;
        return state.level_q16 - (slope * (qindex - state.anchor));
    }
    ClassModel const& model = class_models[rate_class];
    int64_t const level = model.level_q16 - (model.slope_q16 * qindex);
    if (rate_class == 0) {
        return level;
    }
    // An inter class that has coded nothing: the clip is as far from the constants as the
    // other inter classes say. Keys say nothing of inter pictures: a clip that opens on black
    // has a key that costs nothing.
    int64_t sum = 0;
    int64_t count = 0;
    for (size_t other = 1; other < classes_.size(); ++other) {
        ClassState const& seen = classes_[other];
        if (seen.observations > 0) {
            sum +=
                seen.level_q16
                - (class_models[other].level_q16 - (class_models[other].slope_q16 * seen.anchor));
            ++count;
        }
    }
    return count > 0 ? level + (sum / count) : level;
}

int RateController::exact_qindex(
    int base_qp,
    RatePicture const& picture,
    std::optional<int> retained_q16
) const {
    return assign_qp(
               config_,
               {
                   .base_qp = base_qp,
                   .type = picture.type,
                   .temporal_layer = picture.temporal_layer,
                   .bit_depth = depth_,
                   .retained_q16 = retained_q16,
               }
    )
        .qindex;
}

int RateController::planned_qindex(int base_qp, RatePicture const& picture) const {
    int const table = exact_qindex(base_qp, picture, std::nullopt);
    return std::max(table + (classes_[class_of(picture)].tpl_offset_q4 / 16), min_qindex + 1);
}

int64_t RateController::scale_q16(RatePicture const& picture) const {
    bool const key = picture.type == FrameType::Key;
    int64_t const blocks = std::max(config_.first_pass_blocks, 1);
    int64_t const cost = (key ? picture.intra_cost : picture.inter_cost) >> (bit_count(depth_) - 8);
    return log2_q16(static_cast<uint64_t>(cost + (cost_floor * blocks)));
}

// The share of a picture's scale that the first pass measured, in 1/256: none for a black
// picture, nearly all for a textured one.
int64_t RateController::measured_q8(RatePicture const& picture) const {
    bool const key = picture.type == FrameType::Key;
    int64_t const blocks = std::max(config_.first_pass_blocks, 1);
    int64_t const cost = (key ? picture.intra_cost : picture.inter_cost) >> (bit_count(depth_) - 8);
    return (256 * cost) / (cost + (cost_floor * blocks));
}

int64_t RateController::predicted_bits(RatePicture const& picture, int qindex) const {
    int const qindex8 = qindex - (24 * (bit_count(depth_) - 8));
    int64_t const overhead = std::max(config_.first_pass_blocks, 1) / overhead_blocks;
    return overhead + exp2_q16(level_q16(class_of(picture), qindex8) + scale_q16(picture));
}

int64_t RateController::period_bits(int base_qp, RatePicture const& picture) const {
    int const levels = config_.structure.levels;
    int64_t bits = 0;
    for (unsigned position = 0; position < (1U << static_cast<unsigned>(levels - 1)); ++position) {
        RatePicture at = picture;
        at.type = FrameType::Inter;
        at.temporal_layer =
            static_cast<uint8_t>(position == 0 ? 0 : levels - 1 - std::countr_zero(position));
        bits += predicted_bits(at, planned_qindex(base_qp, at));
    }
    return bits;
}

int RateController::planned_qp(
    std::span<RatePicture const> horizon,
    std::optional<int> retained_q16
) const {
    bool const low_delay = config_.structure.kind == StructureKind::LowDelay;
    size_t const own = rate_group(horizon, config_.structure.kind).size();
    // The first listed mini-GOP of inter pictures stands for the pictures past the listed one.
    // A decision above the base layer lists its mini-GOP without the pictures that are started.
    bool const headless = !low_delay && horizon[0].temporal_layer > 0;
    size_t const typical_begin = horizon[0].type == FrameType::Inter ? 0 : own;
    auto const typical_group = rate_group(horizon.subspan(typical_begin), config_.structure.kind);
    bool const typical =
        typical_begin < horizon.size() && horizon[typical_begin].type == FrameType::Inter;

    auto const own_count = static_cast<int64_t>(own);
    int64_t const fps = std::max<int64_t>(config_.frame_rate_num / config_.frame_rate_den, 1);
    int64_t window =
        config_.structure.key_interval > 0 ? config_.structure.key_interval : window_seconds * fps;
    if (config_.picture_count > started_) {
        window = config_.picture_count - started_;
    }
    window = std::max(window, own_count);
    int64_t rest = window - own_count;
    int64_t future_keys = 0;
    if (int64_t const interval = config_.structure.key_interval; interval > 0) {
        // Pictures from the last key to the first picture past the listed mini-GOP: the keys
        // fall on the multiples of the interval.
        int64_t const position = (horizon[0].type == FrameType::Key ? 0 : since_key_) + own_count;
        future_keys = ((position + rest - 1) / interval) - ((position - 1) / interval);
    }
    if (!typical) {
        // Nothing is known of the inter pictures to come: plan the known pictures alone.
        rest = future_keys;
        window = own_count + rest;
    }

    // What the stream has spent beyond its bitrate comes out of the window, and what it has
    // saved goes in, each up to half of what the window gets, or a second of the stream when
    // the window is shorter (x264 bounds its correction to a factor of two either way,
    // ratecontrol.c, rate_estimate_qscale). A cap banks nothing.
    bool const capped = config_.mode == RateControlMode::CappedCrf;
    int64_t const most = budget(std::max(window, fps)) / 2;
    int64_t const over =
        std::clamp<int64_t>(status_.bits - budget(status_.pictures), capped ? 0 : -most, most);
    int64_t const target = budget(window) - over;
    RatePicture future_key = horizon[0];
    future_key.type = FrameType::Key;
    future_key.temporal_layer = 0;
    auto const bits = [&](int base_qp) {
        int64_t sum = predicted_bits(horizon[0], exact_qindex(base_qp, horizon[0], retained_q16));
        for (RatePicture const& picture : horizon.subspan(1, own - 1)) {
            sum += predicted_bits(picture, planned_qindex(base_qp, picture));
        }
        if (future_keys > 0) {
            sum += future_keys * predicted_bits(future_key, planned_qindex(base_qp, future_key));
        }
        if (typical) {
            int64_t group = 0;
            if (low_delay) {
                group = period_bits(base_qp, horizon[typical_begin]);
            } else {
                for (RatePicture const& picture : typical_group) {
                    group += predicted_bits(picture, planned_qindex(base_qp, picture));
                }
            }
            int64_t group_size = low_delay ? int64_t{1} << (config_.structure.levels - 1)
                                           : std::ssize(typical_group);
            if (headless) {
                for (RatePicture const& picture : group_) {
                    group += predicted_bits(picture, planned_qindex(base_qp, picture));
                }
                group_size += std::ssize(group_);
            }
            sum += (group * (rest - future_keys)) / group_size;
        }
        return sum;
    };
    // Past the first decision the base falls by a bounded step: what the model says of finer
    // quantizers than it has seen is its least reliable part.
    int const floor = decisions_ > 0 ? std::max(base_qp_ - max_base_drop, 0) : 0;
    return lowest_qp(std::max(capped ? config_.qp : 0, floor), max_base_qp, target, bits);
}

// Carry fractional bits across ticks, including at rates such as 30000/1001. The
// difference of the cumulative floors is independent of when the packet was reported.
int64_t RateController::refill(int64_t tick) const {
    __int128_t const per_tick = __int128_t{channel_rate_} * config_.frame_rate_den;
    __int128_t const before = per_tick * tick;
    return static_cast<int64_t>(
        ((before + per_tick) / config_.frame_rate_num) - (before / config_.frame_rate_num)
    );
}

int RateController::vbv_qp(
    std::span<RatePicture const> horizon,
    std::optional<int> retained_q16
) const {
    // All the pictures that share this decision must fit before we can react. Reserve
    // extra room for a class whose first size has yet to arrive.
    auto const exceeds = [&](int base) {
        int64_t level = status_.buffer_level;
        for (RatePicture const& picture : horizon) {
            bool const first = picture.decode_order == started_;
            if (!first && rate_decision_at(config_, picture.temporal_layer)) {
                break;
            }
            int const index =
                first ? exact_qindex(base, picture, retained_q16) : planned_qindex(base, picture);
            int64_t const bits = predicted_bits(picture, index);
            int64_t const margin = classes_[class_of(picture)].observations > 0 ? 2 : 4;
            if (bits > level / margin) {
                return 1;
            }
            level = std::min(buffer_size_, level - bits + refill(picture.decode_order));
        }
        return 0;
    };
    return lowest_qp(base_qp_, max_base_qp, 0, exceeds);
}

int RateController::buffered_qp(RatePicture const& picture, std::optional<int> retained_q16) const {
    int64_t const share = budget(1);
    int64_t const level = std::max<int64_t>(status_.buffer_level, 0);
    auto const own_bits = [&](int base_qp) {
        return predicted_bits(picture, exact_qindex(base_qp, picture, retained_q16));
    };
    // A picture takes half of the buffer at most, so that one twice its predicted size still
    // arrives in time. The first of its class, whose size nothing has checked the model
    // against yet, takes a quarter.
    int64_t const most = level / (classes_[class_of(picture)].observations > 0 ? 2 : 4);
    if (picture.type == FrameType::Key) {
        int64_t target = most;
        if (status_.pictures > 0) {
            int64_t const fps =
                std::max<int64_t>(config_.frame_rate_num / config_.frame_rate_den, 1);
            int64_t boost = std::max<int64_t>(32, (2 * fps) - 16);
            if (since_key_ < fps / 2) {
                boost = (boost * since_key_) / std::max<int64_t>(fps / 2, 1);
            }
            target = std::min(target, ((16 + boost) * share) / 16);
        }
        return lowest_qp(0, max_base_qp, target, own_bits);
    }
    int64_t const one_percent = 1 + (buffer_optimal_ / 100);
    int64_t const distance = buffer_optimal_ - level;
    int64_t const percent = std::min(std::abs(distance) / one_percent, buffer_adjust_percent);
    int64_t const target =
        distance > 0 ? share - ((share * percent) / 200) : share + ((share * percent) / 200);
    int64_t const period = int64_t{1} << (config_.structure.levels - 1);
    int const base_qp = lowest_qp(0, max_base_qp, period * target, [&](int at) {
        return period_bits(at, picture);
    });
    return lowest_qp(base_qp, max_base_qp, most, own_bits);
}

std::optional<int> RateController::start(
    RatePicture const& picture,
    std::span<RatePicture const> horizon,
    std::optional<int> retained_q16
) {
    if (config_.mode == RateControlMode::Crf) {
        return std::nullopt;
    }
    if (!horizon.empty()) {
        // The decision reads every earlier picture's size.
        NY_ASSERT(pending_.empty());
        // Within the minimum key interval the cut may be a leaf with no
        // rate decision. Restart once at the first decode of its mini-GOP.
        bool const at_head =
            config_.structure.kind == StructureKind::LowDelay || picture.temporal_layer == 0;
        if (at_head
            && (picture.scene_cut
                || std::ranges::any_of(
                    rate_group(horizon, config_.structure.kind).subspan(1),
                    &RatePicture::scene_cut
                ))) {
            // What the scene before taught the model is about other content: the new scene
            // starts as a stream does.
            classes_ = {};
            pass_correction_q16_ = {};
            decisions_ = 0;
        }
        if (config_.mode == RateControlMode::Cbr) {
            base_qp_ = buffered_qp(picture, retained_q16);
        } else if (!estimates_.empty() && std::ranges::all_of(horizon, [&](RatePicture const& at) {
                       return std::cmp_less(at.display_order, estimates_.size());
                   })) {
            base_qp_ = two_pass_qp(horizon, retained_q16);
        } else {
            base_qp_ = planned_qp(horizon, retained_q16);
        }
        if (channel_rate_ > 0 && config_.mode != RateControlMode::Cbr) {
            base_qp_ = vbv_qp(horizon, retained_q16);
        }
        ++decisions_;
    }
    int const qindex = exact_qindex(base_qp_, picture, retained_q16);
    pending_.push_back({
        .rate_class = class_of(picture),
        .qindex = qindex - (24 * (bit_count(depth_) - 8)),
        .scale_q16 = scale_q16(picture),
        .measured_q8 = measured_q8(picture),
        .tpl_offset = qindex - exact_qindex(base_qp_, picture, std::nullopt),
        .has_tpl = retained_q16.has_value(),
    });
    if (std::cmp_less(picture.display_order, estimates_.size())) {
        Estimate const& estimate = estimates_[static_cast<size_t>(picture.display_order)];
        remaining_weight_ -= estimate.weight;
        if (estimate.rate_class == class_of(picture)) {
            pending_.back().pass_prediction = estimate.bits(qindex);
        }
    }
    ++started_;
    since_key_ = picture.type == FrameType::Key ? 1 : since_key_ + 1;
    if (picture.temporal_layer == 0) {
        group_.clear();
    }
    if (picture.type == FrameType::Inter && group_.size() < group_.capacity()) {
        group_.push_back(picture);
    }
    return base_qp_;
}

void RateController::finish(int64_t bits) {
    ++status_.pictures;
    int64_t const padding = 8 * padding_bytes(config_, status_.pictures, status_.bits + bits);
    status_.bits += bits + padding;
    status_.padding_bits += padding;
    if (config_.mode == RateControlMode::Crf) {
        return;
    }
    NY_ASSERT(!pending_.empty());
    Pending const done = pending_.front();
    pending_.erase(pending_.begin());
    ClassState& state = classes_[done.rate_class];
    if (done.pass_prediction > 0) {
        // Learn the cost of switching presets per layer, within this scene.
        int64_t const error = log2_q16(static_cast<uint64_t>(std::max<int64_t>(bits, 1)))
                              - log2_q16(static_cast<uint64_t>(done.pass_prediction));
        int64_t& correction = pass_correction_q16_[done.rate_class];
        correction = (correction + std::clamp(error, -max_innovation_q16, max_innovation_q16)) / 2;
    }
    // A picture that is little more than its overhead says only that its content costs less
    // than a share of the overhead. Both sides of the comparison stop at that share, so a
    // picture predicted to cost nothing that costs nothing teaches nothing.
    int64_t const overhead = std::max(config_.first_pass_blocks, 1) / overhead_blocks;
    int64_t const least = std::max<int64_t>(overhead / least_content_share, 1);
    int64_t const least_q16 = log2_q16(static_cast<uint64_t>(least)) - done.scale_q16;
    bool const resolved = bits - overhead > least;
    int64_t const coded_q16 =
        resolved ? log2_q16(static_cast<uint64_t>(bits - overhead)) - done.scale_q16 : least_q16;
    int64_t const predicted_q16 = level_q16(done.rate_class, done.qindex);
    int64_t const innovation = std::clamp(
        coded_q16 - std::max(predicted_q16, least_q16),
        -max_innovation_q16,
        max_innovation_q16
    );
    // A picture with little measured cost says little of what a unit of cost costs: its size
    // is the floor's, so the level takes that much less of its error.
    int64_t const gain =
        ((state.observations == 0 ? first_level_gain_q8 : level_gain_q8) * done.measured_q8) / 256;
    int const distance = done.qindex - state.anchor;
    if (state.observations == 0) {
        state.slope_below_q16 = class_models[done.rate_class].slope_q16;
        state.slope_above_q16 = state.slope_below_q16;
    } else if (resolved && std::abs(distance) >= min_slope_distance) {
        // The slope between the class's point and this picture, the more trusted the further
        // apart the two are. It describes the side of the new point that the old one is on.
        // Bits fall faster at fine quantizers than at coarse ones, so the far side is at
        // least as steep below and at most as steep above.
        bool const below = distance < 0;
        int64_t const between =
            std::clamp((state.level_q16 - coded_q16) / distance, min_slope_q16, max_slope_q16);
        int64_t const weight = std::min(std::abs(distance), full_slope_distance);
        int64_t const used = below ? state.slope_below_q16 : state.slope_above_q16;
        int64_t const measured = used + (((between - used) * weight) / full_slope_distance);
        if (below) {
            state.slope_above_q16 = measured;
            state.slope_below_q16 = std::max(state.slope_below_q16, measured);
            if (done.rate_class > 0) {
                // What made this class steeper than its constants below a quantizer, noise
                // that the step stopped removing, is in the other layers' pictures too.
                int64_t const excess = between - class_models[done.rate_class].slope_q16;
                for (size_t other = 1; other < classes_.size(); ++other) {
                    ClassState& shared = classes_[other];
                    if (other != done.rate_class && shared.observations > 0) {
                        shared.slope_below_q16 = std::clamp(
                            class_models[other].slope_q16 + excess,
                            shared.slope_below_q16,
                            max_slope_q16
                        );
                    }
                }
            }
        } else {
            state.slope_below_q16 = measured;
            state.slope_above_q16 = std::min(state.slope_above_q16, measured);
        }
    }
    state.level_q16 = predicted_q16 + ((gain * innovation) / 256);
    state.anchor = done.qindex;
    ++state.observations;
    if (done.has_tpl) {
        state.tpl_offset_q4 = ((3 * state.tpl_offset_q4) + (16 * done.tpl_offset)) / 4;
    }
    if (channel_rate_ > 0) {
        // The decoder takes the picture out, then the channel delivers until the next one.
        status_.buffer_level -= bits + padding;
        if (status_.buffer_level < 0) {
            ++status_.underflows;
        }
        status_.buffer_level += refill(status_.pictures - 1);
        if (status_.buffer_level > buffer_size_) {
            status_.buffer_level = buffer_size_;
            ++status_.overflows;
        }
    }
}

// NOLINTEND(bugprone-signed-bitwise)

} // namespace nyav2
