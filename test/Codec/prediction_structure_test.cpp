#include "Codec/prediction_structure.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <print>
#include <set>
#include <utility>
#include <vector>

namespace {

using nyav2::PictureKind;
using nyav2::PicturePlan;
using nyav2::StructureConfig;
using nyav2::StructureKind;
using nyav2::StructurePlanner;

[[nodiscard]] std::vector<PicturePlan> plan_stream(
    StructureConfig const& config,
    int64_t pictures,
    std::set<int64_t> const& forced_keys = {}
) {
    StructurePlanner planner(config);
    std::vector<PicturePlan> plans;
    for (int64_t display = 0; display < pictures; ++display) {
        planner.push(display, forced_keys.contains(display), plans);
    }
    planner.finish(plans);
    return plans;
}

// The decoded picture buffer and output processes of AV2 spec 7.20 and 7.21, for one embedded
// layer: what a decoder does with the plans, independent of how the planner models it.
class DecoderModel {
  public:
    // Decodes one picture; false when the picture names something the buffer does not hold.
    [[nodiscard]] bool decode(PicturePlan const& plan) {
        if (plan.kind == PictureKind::ClosedKey) {
            flush(std::nullopt);
            slots_.fill({});
            open_key_.reset();
        } else if (open_key_ && plan.kind == PictureKind::Inter && !plan.leading) {
            // The first regular frame after an open key (flush_implicit_output_frames(1)).
            auto const key = *open_key_;
            flush(key.display_order);
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (i != key.slot) {
                    slots_[i] = {};
                }
            }
            open_key_.reset();
        }
        bool ok = plan.references.size() == plan.reference_slots.size();
        for (size_t i = 0; ok && i < plan.references.size(); ++i) {
            Slot const& slot = slots_[plan.reference_slots[i]];
            ok = slot.valid && slot.display_order == plan.references[i];
        }
        if (plan.leading && open_key_ && std::cmp_equal(plan.refresh_slot, open_key_->slot)) {
            ok = false; // a leading frame overwrote the open key
        }
        if (!plan.implicit_output) {
            output_current(plan.display_order);
        }
        if (plan.kind == PictureKind::ClosedKey) {
            slots_.fill({.valid = true, .display_order = plan.display_order});
        } else if (plan.refresh_slot >= 0) {
            auto const index = static_cast<size_t>(plan.refresh_slot);
            if (eligible(slots_[index])) {
                output_slot(index);
            }
            slots_[index] = {
                .valid = true,
                .display_order = plan.display_order,
                .implicit = plan.implicit_output,
            };
            if (plan.kind == PictureKind::OpenKey) {
                open_key_ = OpenKey{.display_order = plan.display_order, .slot = index};
            }
        } else if (plan.implicit_output) {
            ok = false; // never output
        }
        return ok;
    }

    // The end of the stream.
    [[nodiscard]] std::vector<int64_t> finish() {
        flush(std::nullopt);
        return output_;
    }

  private:
    struct Slot {
        bool valid = false;
        int64_t display_order = -1;
        bool implicit = false;
        bool output = false;
    };

    struct OpenKey {
        int64_t display_order;
        size_t slot;
    };

    [[nodiscard]] static bool eligible(Slot const& slot) {
        return slot.valid && slot.implicit && !slot.output;
    }

    void mark_output(int64_t display_order) {
        output_.push_back(display_order);
        for (Slot& slot : slots_) {
            if (slot.valid && slot.display_order == display_order) {
                slot.output = true;
            }
        }
    }

    // Output frame buffers (7.21.6): eligible frames with lower order hints first, then this
    // one, then the frames that follow it without a gap (7.21.3).
    void output_lower(int64_t hint) {
        for (;;) {
            std::optional<int64_t> lowest;
            for (Slot const& slot : slots_) {
                if (eligible(slot) && slot.display_order < hint
                    && (!lowest || slot.display_order < *lowest)) {
                    lowest = slot.display_order;
                }
            }
            if (!lowest) {
                return;
            }
            mark_output(*lowest);
        }
    }

    void output_successive(int64_t hint) {
        for (int k = 1; k <= nyav2::reference_slot_count; ++k) {
            bool made = false;
            for (Slot const& slot : slots_) {
                if (eligible(slot) && slot.display_order == hint + k) {
                    mark_output(slot.display_order);
                    made = true;
                    break;
                }
            }
            if (!made) {
                return;
            }
        }
    }

    void output_current(int64_t hint) {
        output_lower(hint);
        output_.push_back(hint);
        output_successive(hint);
    }

    void output_slot(size_t index) {
        int64_t const hint = slots_[index].display_order;
        output_lower(hint);
        mark_output(hint);
        output_successive(hint);
    }

    // Flush implicit output frames (7.21.5), below `limit` when there is one.
    void flush(std::optional<int64_t> limit) {
        for (;;) {
            std::optional<int64_t> lowest;
            for (Slot const& slot : slots_) {
                if (eligible(slot) && (!limit || slot.display_order < *limit)
                    && (!lowest || slot.display_order < *lowest)) {
                    lowest = slot.display_order;
                }
            }
            if (!lowest) {
                return;
            }
            mark_output(*lowest);
        }
    }

    std::array<Slot, nyav2::reference_slot_count> slots_{};
    std::optional<OpenKey> open_key_;
    std::vector<int64_t> output_;
};

// Every property of a stream's plan the decoder and the rest of the encoder rely on.
void check_plan(StructureConfig const& config, int64_t pictures, std::set<int64_t> const& keys) {
    std::vector<PicturePlan> const plans = plan_stream(config, pictures, keys);
    bool ok = std::cmp_equal(plans.size(), pictures);
    DecoderModel decoder;
    std::vector<int64_t> decoded;
    std::optional<int64_t> last_key;
    for (size_t i = 0; ok && i < plans.size(); ++i) {
        PicturePlan const& plan = plans[i];
        ok = std::cmp_equal(plan.decode_order, i) && plan.display_order >= 0
             && plan.display_order < pictures;
        ok = ok && std::cmp_less(plan.temporal_layer, config.levels);
        ok = ok && std::cmp_less_equal(plan.references.size(), config.max_references);
        // Keys are where the configuration puts them and nowhere else.
        bool const due =
            !last_key || keys.contains(plan.display_order)
            || (config.key_interval > 0 && plan.display_order - *last_key >= config.key_interval);
        // Leading pictures of an open key come after the key in decode order.
        if (plan.is_key()) {
            ok = ok && due && plan.temporal_layer == 0 && plan.references.empty();
            ok = ok && (plan.kind == PictureKind::ClosedKey) == (!config.open_gop || !last_key);
            last_key = plan.display_order;
        } else {
            ok = ok && (plan.leading || !due);
        }
        // The top layer is not a reference; a picture that is not one is output at once.
        if (config.levels > 1 && plan.temporal_layer == config.levels - 1) {
            ok = ok && !plan.is_reference;
        }
        ok = ok && (plan.is_reference || (!plan.implicit_output && plan.refresh_slot < 0));
        ok = ok && (plan.kind != PictureKind::OpenKey || plan.implicit_output);
        // References were decoded before, closest first.
        for (size_t r = 0; ok && r < plan.references.size(); ++r) {
            int64_t const reference = plan.references[r];
            ok = std::ranges::contains(decoded, reference);
            if (r > 0) {
                ok = ok
                     && std::abs(plan.references[r - 1] - plan.display_order)
                            <= std::abs(reference - plan.display_order);
            }
        }
        // Low delay codes in display order.
        if (config.kind == StructureKind::LowDelay) {
            ok = ok && std::cmp_equal(plan.display_order, i);
        }
        ok = ok && decoder.decode(plan);
        decoded.push_back(plan.display_order);
    }
    // Every picture is coded once, and comes out in display order.
    std::vector<int64_t> const output = decoder.finish();
    ok = ok && std::cmp_equal(output.size(), pictures);
    for (size_t i = 0; ok && i < output.size(); ++i) {
        ok = std::cmp_equal(output[i], i);
    }
    if (!ok) {
        std::println(
            stderr,
            "plan fails: kind {} levels {} key interval {} open {} references {} pictures {}",
            static_cast<int>(config.kind),
            config.levels,
            config.key_interval,
            config.open_gop,
            config.max_references,
            pictures
        );
    }
    CHECK(ok);
}

void every_structure_decodes_in_display_order() {
    for (int const levels : {1, 2, 3, 4, 5, 6}) {
        for (int const interval : {0, 1, 5, 8, 16, 17, 32}) {
            for (int const references : {1, 2, 4, 7}) {
                for (int64_t const pictures : {1, 2, 7, 9, 31, 33, 70}) {
                    for (bool const open : {false, true}) {
                        StructureConfig const config{
                            .kind = StructureKind::RandomAccess,
                            .levels = levels,
                            .key_interval = interval,
                            .open_gop = open,
                            .max_references = references,
                        };
                        check_plan(config, pictures, {});
                        check_plan(config, pictures, {3, 20, 21});
                    }
                    if (levels <= 4) {
                        StructureConfig const config{
                            .kind = StructureKind::LowDelay,
                            .levels = levels,
                            .key_interval = interval,
                            .max_references = references,
                        };
                        check_plan(config, pictures, {});
                        check_plan(config, pictures, {3, 20});
                    }
                }
            }
        }
    }
}

[[nodiscard]] std::vector<int64_t> display_orders(std::vector<PicturePlan> const& plans) {
    std::vector<int64_t> out;
    out.reserve(plans.size());
    for (PicturePlan const& plan : plans) {
        out.push_back(plan.display_order);
    }
    return out;
}

void shapes_of_the_structures() {
    StructureConfig const ra{.levels = 4, .max_references = 4};
    std::vector<PicturePlan> const plans = plan_stream(ra, 17);
    CHECK(
        (display_orders(plans)
         == std::vector<int64_t>{0, 8, 4, 2, 1, 3, 6, 5, 7, 16, 12, 10, 9, 11, 14, 13, 15})
    );
    CHECK(plans[0].kind == PictureKind::ClosedKey);
    // The base picture refers to the key, the middle one to both ends, the top layer to its
    // neighbours first.
    CHECK((plans[1].references == std::inplace_vector<int64_t, nyav2::max_references>{0}));
    CHECK(plans[2].temporal_layer == 1);
    CHECK((plans[2].references == std::inplace_vector<int64_t, nyav2::max_references>{0, 8}));
    CHECK(plans[4].display_order == 1);
    CHECK(plans[4].temporal_layer == 3);
    CHECK(!plans[4].is_reference);
    CHECK(
        (plans[4].references == std::inplace_vector<int64_t, nyav2::max_references>{0, 2, 4, 8})
    );
    // Pictures ahead of a gap are output when the gap closes.
    CHECK(plans[1].implicit_output);
    CHECK(plans[2].implicit_output);
    CHECK(!plans[4].implicit_output);
    // The second base picture refers to the two latest base pictures.
    CHECK((plans[9].references == std::inplace_vector<int64_t, nyav2::max_references>{8, 0}));

    // A closed GOP ends the mini-GOP before the key with a short one; an open GOP codes the key
    // first and the pictures before it as its leading pictures.
    StructureConfig closed{.levels = 4, .key_interval = 8, .max_references = 4};
    CHECK(
        (display_orders(plan_stream(closed, 10))
         == std::vector<int64_t>{0, 7, 3, 1, 2, 5, 4, 6, 8, 9})
    );
    StructureConfig open = closed;
    open.open_gop = true;
    std::vector<PicturePlan> const open_plans = plan_stream(open, 10);
    CHECK((display_orders(open_plans) == std::vector<int64_t>{0, 8, 4, 2, 1, 3, 6, 5, 7, 9}));
    CHECK(open_plans[1].kind == PictureKind::OpenKey);
    CHECK(open_plans[1].implicit_output);
    CHECK(open_plans[2].leading);
    CHECK(open_plans[8].leading);
    CHECK(!open_plans[9].leading);
    // After the leading pictures only the open key is left to refer to.
    CHECK((open_plans[9].references == std::inplace_vector<int64_t, nyav2::max_references>{8}));

    // Low delay: display order, layers repeating, the latest references first.
    StructureConfig const ld{.kind = StructureKind::LowDelay, .levels = 3, .max_references = 2};
    std::vector<PicturePlan> const ld_plans = plan_stream(ld, 6);
    CHECK((display_orders(ld_plans) == std::vector<int64_t>{0, 1, 2, 3, 4, 5}));
    std::vector<int> layers;
    for (PicturePlan const& plan : ld_plans) {
        layers.push_back(plan.temporal_layer);
        CHECK(!plan.implicit_output);
    }
    CHECK((layers == std::vector<int>{0, 2, 1, 2, 0, 2}));
    CHECK((ld_plans[4].references == std::inplace_vector<int64_t, nyav2::max_references>{2, 0}));

    // A forced key (a scene cut) restarts the key interval.
    StructureConfig cut{.levels = 1, .key_interval = 4, .max_references = 1};
    std::vector<int64_t> key_displays;
    for (PicturePlan const& plan : plan_stream(cut, 12, {2})) {
        if (plan.is_key()) {
            key_displays.push_back(plan.display_order);
        }
    }
    CHECK((key_displays == std::vector<int64_t>{0, 2, 6, 10}));
}

// A broken plan fails the decoder model: a refresh that overwrites a slot still needed.
void a_wrong_refresh_is_caught() {
    std::vector<PicturePlan> plans = plan_stream({.levels = 3, .max_references = 2}, 5);
    // Decode order 0, 4, 2, 1, 3: picture 2 overwrites the key, which 1 still needs.
    CHECK(plans[2].display_order == 2);
    plans[2].refresh_slot = plans[1].reference_slots[0];
    DecoderModel decoder;
    bool ok = true;
    for (PicturePlan const& plan : plans) {
        ok = ok && decoder.decode(plan);
    }
    CHECK(!ok);
}

} // namespace

int main() {
    every_structure_decodes_in_display_order();
    shapes_of_the_structures();
    a_wrong_refresh_is_caught();
    return check_result();
}
