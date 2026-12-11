#include "Codec/first_pass.hpp"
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

using nyav2::KeyRequest;
using nyav2::PictureKind;
using nyav2::PicturePlan;
using nyav2::StructureConfig;
using nyav2::StructureKind;
using nyav2::StructurePlanner;

[[nodiscard]] std::vector<PicturePlan> plan_stream(
    StructureConfig const& config,
    int64_t pictures,
    std::set<int64_t> const& forced_keys = {},
    std::set<int64_t> const& scene_cuts = {}
) {
    StructurePlanner planner(config);
    std::vector<PicturePlan> plans;
    for (int64_t display = 0; display < pictures; ++display) {
        KeyRequest request = KeyRequest::None;
        if (forced_keys.contains(display)) {
            request = KeyRequest::Forced;
        } else if (scene_cuts.contains(display)) {
            request = KeyRequest::SceneCut;
        }
        planner.push(display, request, plans);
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
void check_plan(
    StructureConfig const& config,
    int64_t pictures,
    std::set<int64_t> const& keys,
    std::set<int64_t> const& cuts = {}
) {
    std::vector<PicturePlan> const plans = plan_stream(config, pictures, keys, cuts);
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
        // A scene cut places a closed key once the minimum interval has passed.
        bool const cut_key = last_key && !keys.contains(plan.display_order)
                             && cuts.contains(plan.display_order)
                             && plan.display_order - *last_key >= config.min_key_interval;
        bool const due =
            !last_key || keys.contains(plan.display_order) || cut_key
            || (config.key_interval > 0 && plan.display_order - *last_key >= config.key_interval);
        // Leading pictures of an open key come after the key in decode order.
        if (plan.is_key()) {
            ok = ok && due && plan.temporal_layer == 0 && plan.references.empty();
            ok = ok
                 && (plan.kind == PictureKind::ClosedKey)
                        == (!config.open_gop || !last_key || cut_key);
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
            "plan fails: kind {} levels {} key interval {} min {} open {} references {} pictures "
            "{}",
            static_cast<int>(config.kind),
            config.levels,
            config.key_interval,
            config.min_key_interval,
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

[[nodiscard]] std::vector<int64_t> key_displays(std::vector<PicturePlan> const& plans) {
    std::vector<int64_t> keys;
    for (PicturePlan const& plan : plans) {
        if (plan.is_key()) {
            keys.push_back(plan.display_order);
        }
    }
    std::ranges::sort(keys);
    return keys;
}

[[nodiscard]] PicturePlan const& plan_of(std::vector<PicturePlan> const& plans, int64_t display) {
    return *std::ranges::find(plans, display, &PicturePlan::display_order);
}

// True when every picture before `cut` is decoded before every picture at or after it.
[[nodiscard]] bool ends_before(std::vector<PicturePlan> const& plans, int64_t cut) {
    bool past = false;
    for (PicturePlan const& plan : plans) {
        if (plan.display_order >= cut) {
            past = true;
        } else if (past) {
            return false;
        }
    }
    return true;
}

// True when no picture before `cut` names a picture at or after it.
[[nodiscard]] bool looks_ahead_past(std::vector<PicturePlan> const& plans, int64_t cut) {
    return std::ranges::none_of(plans, [&](PicturePlan const& plan) {
        return plan.display_order < cut
               && std::ranges::any_of(
                   plan.references,
                   [&](int64_t r) {
                       return r >= cut;
                   }
               );
    });
}

// True when no picture at or after `cut` names a picture before it.
[[nodiscard]] bool looks_back_past(std::vector<PicturePlan> const& plans, int64_t cut) {
    return std::ranges::none_of(plans, [&](PicturePlan const& plan) {
        return plan.display_order >= cut && std::ranges::any_of(plan.references, [&](int64_t r) {
                   return r < cut;
               });
    });
}

// Scene cuts, with any minimum key interval, give plans the decoder model accepts: pictures
// decode, come out in display order, and keys are only where the cut rules put them.
void scene_cuts_decode_in_display_order() {
    for (int const levels : {1, 2, 3, 4, 5}) {
        for (int const interval : {0, 12}) {
            for (int const min_interval : {0, 1, 6}) {
                for (int const references : {2, 4}) {
                    for (bool const open : {false, true}) {
                        StructureConfig const config{
                            .kind = StructureKind::RandomAccess,
                            .levels = levels,
                            .key_interval = interval,
                            .open_gop = open,
                            .max_references = references,
                            .min_key_interval = min_interval,
                        };
                        check_plan(config, 40, {}, {1, 5, 9, 10, 23, 24});
                        check_plan(config, 40, {16}, {1, 5, 9, 10, 23, 24});
                    }
                }
                if (levels <= 3) {
                    StructureConfig const config{
                        .kind = StructureKind::LowDelay,
                        .levels = levels,
                        .key_interval = interval,
                        .max_references = 2,
                        .min_key_interval = min_interval,
                    };
                    check_plan(config, 40, {}, {1, 5, 9, 10, 23});
                    check_plan(config, 40, {16}, {1, 5, 9, 10, 23});
                }
            }
        }
    }
}

// A scene cut inside a mini-GOP places a closed key, also in an open GOP, and no reference
// crosses the cut: the pictures before it end their own mini-GOP.
void a_scene_cut_places_a_closed_key() {
    for (int const levels : {2, 3, 4, 5}) {
        int const mini_gop = nyav2::mini_gop_size({.levels = levels});
        for (bool const open : {false, true}) {
            StructureConfig const config{.levels = levels, .open_gop = open, .max_references = 4};
            int64_t const pictures = (int64_t{4} * mini_gop) + 3;
            for (int64_t cut = 2; cut < int64_t{3} * mini_gop; ++cut) {
                if ((cut - 1) % mini_gop == 0) {
                    continue; // the first picture of a mini-GOP: nothing straddles
                }
                // Without the cut the mini-GOP codes pictures on both sides of it.
                CHECK(!ends_before(plan_stream(config, pictures), cut));

                std::vector<PicturePlan> const plans = plan_stream(config, pictures, {}, {cut});
                CHECK(std::cmp_equal(plans.size(), pictures));
                CHECK((key_displays(plans) == std::vector<int64_t>{0, cut}));
                PicturePlan const& key = plan_of(plans, cut);
                CHECK(key.kind == PictureKind::ClosedKey);
                CHECK(key.temporal_layer == 0);
                CHECK(key.references.empty());
                CHECK(ends_before(plans, cut));
                CHECK(looks_ahead_past(plans, cut));
                CHECK(looks_back_past(plans, cut));
                check_plan(config, pictures, {}, {cut});
            }
        }
    }
}

// A scene cut within `min_key_interval` of the last key places none, but the pictures before it
// still end their mini-GOP; a cut at the interval or past it places a key.
void a_scene_cut_close_to_a_key_places_none() {
    for (int const levels : {2, 3, 4, 5}) {
        int const mini_gop = nyav2::mini_gop_size({.levels = levels});
        StructureConfig config{.levels = levels, .max_references = 4};
        config.min_key_interval = 2 * mini_gop;
        int64_t const pictures = (int64_t{4} * mini_gop) + 3;
        for (int64_t cut = 2; cut < config.min_key_interval; ++cut) {
            if ((cut - 1) % mini_gop == 0) {
                continue;
            }
            CHECK(!ends_before(plan_stream(config, pictures), cut));
            std::vector<PicturePlan> const plans = plan_stream(config, pictures, {}, {cut});
            CHECK(std::cmp_equal(plans.size(), pictures));
            CHECK((key_displays(plans) == std::vector<int64_t>{0}));
            CHECK(ends_before(plans, cut));
            CHECK(looks_ahead_past(plans, cut));
            check_plan(config, pictures, {}, {cut});
        }
        // The interval counts from the last key: at it the cut places a key, one before it not.
        for (int64_t const cut : {config.min_key_interval, config.min_key_interval + 1}) {
            std::vector<PicturePlan> const plans = plan_stream(config, pictures, {}, {cut});
            CHECK((key_displays(plans) == std::vector<int64_t>{0, cut}));
            CHECK(plan_of(plans, cut).kind == PictureKind::ClosedKey);
            CHECK(ends_before(plans, cut));
            CHECK(looks_ahead_past(plans, cut));
            CHECK(looks_back_past(plans, cut));
        }
        CHECK(
            (key_displays(plan_stream(config, pictures, {}, {config.min_key_interval - 1}))
             == std::vector<int64_t>{0})
        );
    }
    // Without a minimum a cut one picture after a key places a key.
    StructureConfig const none{.levels = 3, .max_references = 4};
    CHECK((key_displays(plan_stream(none, 12, {}, {1})) == std::vector<int64_t>{0, 1}));
    // A cut that placed no key does not count as one: the interval runs from the last key.
    StructureConfig const eight{.levels = 3, .max_references = 4, .min_key_interval = 8};
    CHECK((key_displays(plan_stream(eight, 24, {}, {5, 9})) == std::vector<int64_t>{0, 9}));
    CHECK(
        (key_displays(plan_stream(eight, 24, {}, {9, 12, 17})) == std::vector<int64_t>{0, 9, 17})
    );
}

// A forced key is placed whatever `min_key_interval` says, like a key of the interval: open in
// an open GOP, where a scene cut places a closed one.
void a_forced_key_ignores_the_minimum_interval() {
    for (bool const open : {false, true}) {
        StructureConfig const config{
            .levels = 3,
            .open_gop = open,
            .max_references = 4,
            .min_key_interval = 100,
        };
        std::vector<PicturePlan> const forced = plan_stream(config, 20, {5});
        CHECK((key_displays(forced) == std::vector<int64_t>{0, 5}));
        CHECK(plan_of(forced, 5).kind == (open ? PictureKind::OpenKey : PictureKind::ClosedKey));
        check_plan(config, 20, {5});
        // The same position as a scene cut places none.
        CHECK((key_displays(plan_stream(config, 20, {}, {5})) == std::vector<int64_t>{0}));
    }
    // An open GOP's scene cut is closed: the cut is not an open key.
    StructureConfig const open{.levels = 3, .open_gop = true, .max_references = 4};
    CHECK(plan_of(plan_stream(open, 20, {}, {5}), 5).kind == PictureKind::ClosedKey);
}

// Low delay: a scene cut places a closed key at the cut and the pictures after it refer to it
// and not to what came before; a cut within the minimum interval changes nothing.
void a_scene_cut_in_low_delay() {
    StructureConfig config{.kind = StructureKind::LowDelay, .levels = 3, .max_references = 3};
    for (int64_t const cut : {1, 2, 5, 9}) {
        std::vector<PicturePlan> const plans = plan_stream(config, 16, {}, {cut});
        CHECK((display_orders(plans) == display_orders(plan_stream(config, 16))));
        CHECK((key_displays(plans) == std::vector<int64_t>{0, cut}));
        PicturePlan const& key = plan_of(plans, cut);
        CHECK(key.kind == PictureKind::ClosedKey);
        CHECK(key.temporal_layer == 0);
        CHECK(key.references.empty());
        CHECK(looks_back_past(plans, cut));
        check_plan(config, 16, {}, {cut});
    }
    config.min_key_interval = 6;
    std::vector<PicturePlan> const baseline = plan_stream(config, 16);
    for (int64_t const cut : {1, 3, 5}) {
        std::vector<PicturePlan> const plans = plan_stream(config, 16, {}, {cut});
        CHECK((key_displays(plans) == std::vector<int64_t>{0}));
        CHECK(plans.size() == baseline.size());
        for (size_t i = 0; i < plans.size() && i < baseline.size(); ++i) {
            CHECK(plans[i].display_order == baseline[i].display_order);
            CHECK(plans[i].temporal_layer == baseline[i].temporal_layer);
            CHECK(plans[i].references == baseline[i].references);
        }
    }
    CHECK((key_displays(plan_stream(config, 16, {}, {6})) == std::vector<int64_t>{0, 6}));
    // A forced key still places one.
    CHECK((key_displays(plan_stream(config, 16, {3})) == std::vector<int64_t>{0, 3}));
}

// The key interval counts from a key a scene cut places, as from a forced key, and not from a
// cut that placed none.
void a_scene_cut_key_restarts_the_key_interval() {
    StructureConfig cut{.levels = 1, .key_interval = 4, .max_references = 1};
    CHECK((key_displays(plan_stream(cut, 12, {}, {2})) == std::vector<int64_t>{0, 2, 6, 10}));
    CHECK((key_displays(plan_stream(cut, 12, {2})) == std::vector<int64_t>{0, 2, 6, 10}));
    cut.min_key_interval = 3;
    CHECK((key_displays(plan_stream(cut, 12, {}, {2})) == std::vector<int64_t>{0, 4, 8}));
    CHECK((key_displays(plan_stream(cut, 12, {}, {3})) == std::vector<int64_t>{0, 3, 7, 11}));

    StructureConfig ra{.levels = 3, .key_interval = 10, .max_references = 4};
    CHECK((key_displays(plan_stream(ra, 30, {}, {6})) == std::vector<int64_t>{0, 6, 16, 26}));
    ra.kind = StructureKind::LowDelay;
    CHECK((key_displays(plan_stream(ra, 30, {}, {6})) == std::vector<int64_t>{0, 6, 16, 26}));
}

// A negative minimum key interval is not a configuration.
void a_negative_minimum_key_interval_is_invalid() {
    StructureConfig config{.levels = 3};
    CHECK(nyav2::is_valid(config));
    config.min_key_interval = 1000;
    CHECK(nyav2::is_valid(config));
    config.min_key_interval = -1;
    CHECK(!nyav2::is_valid(config));
}

// Pictures coded after an open key still end their mini-GOP before a scene cut, which places a
// closed key; the plan stays a valid stream.
void a_scene_cut_after_an_open_key() {
    StructureConfig const config{
        .levels = 4,
        .key_interval = 16,
        .open_gop = true,
        .max_references = 4,
    };
    std::vector<PicturePlan> const plans = plan_stream(config, 40, {}, {23});
    CHECK((key_displays(plans) == std::vector<int64_t>{0, 16, 23, 39}));
    CHECK(plan_of(plans, 16).kind == PictureKind::OpenKey);
    CHECK(plan_of(plans, 23).kind == PictureKind::ClosedKey);
    CHECK(ends_before(plans, 23));
    CHECK(looks_back_past(plans, 23));
    check_plan(config, 40, {}, {23});
}

// A still run fills all 16 positions. Large vectors shorten the next group to four,
// a cut ends another early, then still pictures fill the hierarchy again.
void motion_shortens_the_hierarchy() {
    StructurePlanner planner({.levels = 5, .adaptive_mini_gop = true});
    std::vector<PicturePlan> plans;
    nyav2::FirstPassPicture analysis;
    analysis.stats.blocks = 16;
    analysis.stats.intra_cost = 100;
    for (int display = 0; display <= 40; ++display) {
        analysis.fast_blocks = display > 16 && display <= 20 ? 8 : 0;
        planner.push(
            display,
            display == 24 ? KeyRequest::SceneCut : KeyRequest::None,
            plans,
            &analysis
        );
    }
    planner.finish(plans);
    DecoderModel decoder;
    std::vector<int64_t> bases;
    for (PicturePlan const& plan : plans) {
        CHECK(decoder.decode(plan));
        if (plan.temporal_layer == 0) {
            bases.push_back(plan.display_order);
        }
    }
    CHECK((bases == std::vector<int64_t>{0, 16, 20, 23, 24, 40}));
    CHECK(decoder.finish().size() == 41);
}

void flashes_never_refresh_a_slot() {
    for (StructureKind const kind : {StructureKind::RandomAccess, StructureKind::LowDelay}) {
        for (int levels = 1; levels <= nyav2::max_hierarchical_levels; ++levels) {
            for (int flash = 1; flash <= 17; ++flash) {
                StructurePlanner planner({
                    .kind = kind,
                    .levels = levels,
                    .key_interval = 8,
                    .open_gop = kind == StructureKind::RandomAccess,
                });
                std::vector<PicturePlan> plans;
                for (int i = 0; i < 33; ++i) {
                    planner.push(i, i == flash ? KeyRequest::Flash : KeyRequest::None, plans);
                }
                planner.finish(plans);
                DecoderModel decoder;
                for (PicturePlan const& plan : plans) {
                    CHECK(decoder.decode(plan));
                    CHECK(!std::ranges::contains(plan.references, flash));
                    if (plan.display_order == flash) {
                        CHECK(!plan.is_key());
                        CHECK(!plan.is_reference);
                        CHECK(plan.refresh_slot == -1);
                    }
                }
                auto const output = decoder.finish();
                CHECK(output.size() == 33);
                CHECK(std::ranges::is_sorted(output));
            }
        }
    }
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
    motion_shortens_the_hierarchy();
    flashes_never_refresh_a_slot();
    shapes_of_the_structures();
    scene_cuts_decode_in_display_order();
    a_scene_cut_places_a_closed_key();
    a_scene_cut_close_to_a_key_places_none();
    a_forced_key_ignores_the_minimum_interval();
    a_scene_cut_in_low_delay();
    a_scene_cut_key_restarts_the_key_interval();
    a_negative_minimum_key_interval_is_invalid();
    a_wrong_refresh_is_caught();
    // Last: a contract violation in the planner aborts the process.
    a_scene_cut_after_an_open_key();
    return check_result();
}
