#include "Codec/prediction_structure.hpp"

#include "Codec/first_pass.hpp"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <ranges>
#include <utility>

namespace nyav2 {

namespace {

// Base pictures a random access base picture refers to: the latest ones.
constexpr size_t kept_base_count = 2;

// SVT-AV1's dynamic mini-GOP uses early motion and distortion. Here each picture
// votes with the adjacent-frame search the first pass already made. A pan can be
// well predicted despite large vectors, and occlusion can defeat the search entirely.
[[nodiscard]] bool active(FirstPassPicture const& picture) {
    FirstPassStats const& stats = picture.stats;
    return (stats.blocks > 0 && picture.fast_blocks * 4 >= stats.blocks)
           || (stats.intra_cost > 0 && stats.inter_cost * 5 >= stats.intra_cost * 2);
}

// Closest first; of two at the same distance the earlier one.
void rank_references(int64_t display_order, std::vector<int64_t>& candidates, int limit) {
    std::ranges::sort(candidates);
    auto const [first, last] = std::ranges::unique(candidates);
    candidates.erase(first, last);
    std::ranges::stable_sort(candidates, [&](int64_t a, int64_t b) {
        return std::abs(a - display_order) < std::abs(b - display_order);
    });
    if (std::cmp_greater(candidates.size(), limit)) {
        candidates.resize(static_cast<size_t>(limit));
    }
}

// A plan of `kind` for the picture at `display_order`, the rest of it still to fill in.
PicturePlan new_plan(int64_t display_order, PictureKind kind) {
    PicturePlan plan;
    plan.display_order = display_order;
    plan.kind = kind;
    return plan;
}

} // namespace

bool is_valid(StructureConfig const& config) {
    return config.levels >= 1 && config.levels <= max_hierarchical_levels
           && config.key_interval >= 0 && config.min_key_interval >= 0 && config.max_references >= 1
           && config.max_references <= max_references
           && (!config.open_gop || config.kind != StructureKind::LowDelay);
}

StructurePlanner::StructurePlanner(StructureConfig const& config)
    : config_(config) {}

int mini_gop_size(StructureConfig const& config) {
    if (config.kind == StructureKind::LowDelay) {
        return 1;
    }
    return static_cast<int>(1U << static_cast<unsigned>(config.levels - 1));
}

void StructurePlanner::push(
    int64_t display_order,
    KeyRequest request,
    std::vector<PicturePlan>& out,
    FirstPassPicture const* analysis
) {
    if (request == KeyRequest::Flash && last_key_ >= 0 && config_.key_interval != 1) {
        // A periodic key due here moves to the next picture. Finish the preceding
        // hierarchy so the flash can be output immediately without a refresh.
        finish(out);
        PicturePlan flash = new_plan(display_order, PictureKind::Inter);
        flash.temporal_layer = static_cast<uint8_t>(config_.levels - 1);
        flash.is_reference = false;
        for (auto const reference : std::views::reverse(kept_)) {
            flash.references.push_back(reference);
        }
        emit(flash, out);
        anchor_ = display_order;
        return;
    }
    bool const cut = request == KeyRequest::SceneCut && last_key_ >= 0;
    bool const cut_key = cut && display_order - last_key_ >= config_.min_key_interval;
    bool const key =
        last_key_ < 0 || request == KeyRequest::Forced || cut_key
        || (config_.key_interval > 0 && display_order - last_key_ >= config_.key_interval);
    if (key) {
        plan_key(display_order, cut_key, out);
        return;
    }
    if (cut && !pending_.empty()) {
        // Too close to the last key for another: the mini-GOP still ends before the cut.
        plan_mini_gop(std::nullopt, out);
    }
    if (config_.kind == StructureKind::LowDelay) {
        plan_low_delay(display_order, out);
        return;
    }
    pending_.push_back(display_order);
    int const maximum = mini_gop_size(config_);
    int const count = static_cast<int>(pending_.size());
    if (config_.adaptive_mini_gop && analysis != nullptr && active(*analysis)) {
        ++active_pictures_;
    }
    // Decide at powers of two. Sustained activity ends a group at a quarter of its
    // maximum, a simple majority at half. Never split below a pair.
    bool const quarter = count * 4 == maximum && active_pictures_ * 4 >= count * 3;
    bool const half = count * 2 == maximum && active_pictures_ * 2 > count;
    if (count == maximum || (count >= 2 && (quarter || half))) {
        plan_mini_gop(std::nullopt, out);
    }
}

void StructurePlanner::finish(std::vector<PicturePlan>& out) {
    if (!pending_.empty()) {
        plan_mini_gop(std::nullopt, out);
    }
}

void StructurePlanner::plan_key(int64_t display_order, bool closed, std::vector<PicturePlan>& out) {
    bool const open = config_.open_gop && last_key_ >= 0 && !closed;
    if (!open) {
        // A closed GOP: the pictures before the key end their own mini-GOP first. They may
        // follow an open key, whose slot `emit` keeps by `last_key_`, so the key is not the
        // last one until they are planned.
        if (!pending_.empty()) {
            plan_mini_gop(std::nullopt, out);
        }
        last_key_ = display_order;
        emit(new_plan(display_order, PictureKind::ClosedKey), out);
        anchor_ = display_order;
        kept_ = {display_order};
        return;
    }
    last_key_ = display_order;
    plan_mini_gop(display_order, out);
}

void StructurePlanner::plan_mini_gop(std::optional<int64_t> right, std::vector<PicturePlan>& out) {
    int64_t const low = anchor_;
    std::vector<PicturePlan> batch;
    int64_t high = 0;
    if (right) {
        // The open key, then its leading pictures, which may refer to the pictures before it.
        high = *right;
        batch.push_back(new_plan(high, PictureKind::OpenKey));
    } else {
        high = pending_.back();
        PicturePlan base = new_plan(high, PictureKind::Inter);
        std::vector<int64_t> candidates(kept_.begin(), kept_.end());
        rank_references(high, candidates, config_.max_references);
        base.references.assign_range(candidates);
        batch.push_back(base);
    }

    // Each interval between two coded pictures is halved: the middle picture is coded, then
    // its left half, then its right half. A picture refers to the ends of every interval it
    // lies in, and to the kept base pictures.
    struct Interval {
        int64_t low;
        int64_t high;
        uint8_t depth;
        std::inplace_vector<int64_t, static_cast<size_t>(2 * max_hierarchical_levels)> ends;
    };

    std::vector<Interval> stack;
    stack.push_back({.low = low, .high = high, .depth = 1, .ends = {kept_.back(), high}});
    while (!stack.empty()) {
        Interval const interval = stack.back();
        stack.pop_back();
        if (interval.high - interval.low < 2) {
            continue;
        }
        int64_t const middle = interval.low + ((interval.high - interval.low) / 2);
        PicturePlan plan = new_plan(middle, PictureKind::Inter);
        plan.leading = right.has_value();
        plan.temporal_layer = interval.depth;
        std::vector<int64_t> candidates(interval.ends.begin(), interval.ends.end());
        candidates.insert(candidates.end(), kept_.begin(), kept_.end());
        rank_references(middle, candidates, config_.max_references);
        plan.references.assign_range(candidates);
        batch.push_back(plan);
        auto const depth = static_cast<uint8_t>(interval.depth + 1);
        Interval upper{.low = middle, .high = interval.high, .depth = depth, .ends = interval.ends};
        Interval lower{.low = interval.low, .high = middle, .depth = depth, .ends = interval.ends};
        upper.ends.push_back(middle);
        lower.ends.push_back(middle);
        stack.push_back(upper);
        stack.push_back(lower);
    }
    // Every pending picture is planned once: the base or the key, then the bisection.
    NY_ASSERT(batch.size() == pending_.size() + (right ? 1 : 0));
    // A picture is a reference when a later one names it; base and key pictures always are.
    batch_references_.clear();
    for (PicturePlan& plan : batch) {
        plan.is_reference = plan.temporal_layer == 0;
        for (PicturePlan const& other : batch) {
            if (std::ranges::contains(other.references, plan.display_order)) {
                plan.is_reference = true;
            }
        }
        batch_references_
            .insert(batch_references_.end(), plan.references.begin(), plan.references.end());
    }
    for (PicturePlan const& plan : batch) {
        int64_t const display_order = plan.display_order;
        bool const base = plan.temporal_layer == 0;
        emit(plan, out);
        if (base) {
            anchor_ = display_order;
            if (right) {
                kept_ = {display_order};
            } else {
                kept_.push_back(display_order);
                size_t const keep =
                    std::min(kept_base_count, static_cast<size_t>(config_.max_references));
                if (kept_.size() > keep) {
                    kept_.erase(kept_.begin(), kept_.end() - static_cast<ptrdiff_t>(keep));
                }
            }
        }
    }
    pending_.clear();
    active_pictures_ = 0;
}

void StructurePlanner::plan_low_delay(int64_t display_order, std::vector<PicturePlan>& out) {
    auto const period =
        static_cast<int64_t>(uint64_t{1} << static_cast<unsigned>(config_.levels - 1));
    auto const position = static_cast<uint64_t>((display_order - last_key_) % period);
    int const layer = position == 0 ? 0 : config_.levels - 1 - std::countr_zero(position);
    PicturePlan plan = new_plan(display_order, PictureKind::Inter);
    plan.temporal_layer = static_cast<uint8_t>(layer);
    plan.is_reference = config_.levels == 1 || layer < config_.levels - 1;
    std::vector<int64_t> candidates(kept_.begin(), kept_.end());
    rank_references(display_order, candidates, config_.max_references);
    plan.references.assign_range(candidates);
    bool const is_reference = plan.is_reference;
    emit(plan, out);
    if (is_reference) {
        kept_.push_back(display_order);
        if (std::cmp_greater(kept_.size(), config_.max_references)) {
            kept_.erase(kept_.begin());
        }
    }
}

void StructurePlanner::emit(PicturePlan plan, std::vector<PicturePlan>& out) {
    plan.decode_order = next_decode_order_++;
    int64_t const display_order = plan.display_order;
    if (plan.kind == PictureKind::OpenKey) {
        open_key_pending_ = true;
    } else if (open_key_pending_ && plan.kind == PictureKind::Inter && !plan.leading) {
        // The first regular picture after an open key: only the key's slot stays valid.
        for (Slot& slot : slots_) {
            if (slot.display_order != last_key_) {
                NY_ASSERT(!slot.awaiting_output);
                slot = {};
            }
        }
        open_key_pending_ = false;
    }
    for (int64_t const reference : plan.references) {
        int const slot = slot_of(reference);
        // The structure named a picture that is not in the buffer.
        NY_ASSERT(slot >= 0);
        plan.reference_slots.push_back(static_cast<uint8_t>(slot));
        auto const it = std::ranges::find(batch_references_, reference);
        if (it != batch_references_.end()) {
            batch_references_.erase(it);
        }
    }
    plan.implicit_output = plan.kind == PictureKind::OpenKey || display_order != next_output_;
    // Only a reference stays in the buffer until it is output.
    NY_ASSERT(plan.is_reference || !plan.implicit_output);
    if (plan.kind == PictureKind::ClosedKey) {
        slots_.fill({.display_order = display_order, .awaiting_output = false});
        plan.refresh_slot = 0;
    } else if (plan.is_reference) {
        int const slot = free_slot();
        // `StructureConfig` limits the references so that the slots suffice.
        NY_ASSERT(slot >= 0);
        slots_[static_cast<size_t>(slot)] = {
            .display_order = display_order,
            .awaiting_output = plan.implicit_output,
        };
        plan.refresh_slot = slot;
    }
    decoded_ahead_.push_back(display_order);
    output_ready();
    out.push_back(plan);
}

int StructurePlanner::free_slot() const {
    for (size_t i = 0; i < slots_.size(); ++i) {
        Slot const& slot = slots_[i];
        // A closed key fills every slot; references name its first copy.
        bool const copy = std::cmp_less(slot_of(slot.display_order), i);
        if (slot.display_order < 0 || copy
            || (!slot.awaiting_output && !needed(slot.display_order))) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

int StructurePlanner::slot_of(int64_t display_order) const {
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].display_order == display_order) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

bool StructurePlanner::needed(int64_t display_order) const {
    return std::ranges::contains(batch_references_, display_order)
           || std::ranges::contains(kept_, display_order);
}

void StructurePlanner::output_ready() {
    for (;;) {
        auto const it = std::ranges::find(decoded_ahead_, next_output_);
        if (it == decoded_ahead_.end()) {
            return;
        }
        decoded_ahead_.erase(it);
        for (Slot& slot : slots_) {
            if (slot.display_order == next_output_) {
                slot.awaiting_output = false;
            }
        }
        ++next_output_;
    }
}

} // namespace nyav2
