#include "Codec/prediction_structure.hpp"
#include "Codec/reference_manager.hpp"
#include "Codec/sequence_control.hpp"
#include "Codec/stream_headers.hpp"
#include "Common/picture.hpp"
#include "Runtime/object_pool.hpp"
#include "check.hpp"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <format>
#include <memory>
#include <print>
#include <string>
#include <utility>
#include <vector>

namespace {

using nyav2::EncoderConfig;
using nyav2::FrameHeader;
using nyav2::ObjectPool;
using nyav2::Picture;
using nyav2::PictureControl;
using nyav2::PictureKind;
using nyav2::PicturePlan;
using nyav2::ReferenceEntry;
using nyav2::ReferenceManager;
using nyav2::SequenceControl;
using nyav2::StructureConfig;
using nyav2::StructureKind;
using nyav2::StructurePlanner;

struct Case {
    StructureKind kind = StructureKind::RandomAccess;
    int levels = 1;
    int key_interval = 0;
    bool open_gop = false;
    int max_references = 4;
    int pictures = 40;
    // GCC's -Wmissing-field-initializers wants the initializer: the cases leave it out.
    std::vector<int64_t> forced_keys{}; // NOLINT(readability-redundant-member-init)
    nyav2::CdfAveraging averaging = nyav2::CdfAveraging::Tiles;

    [[nodiscard]] std::string name() const {
        return std::format(
            "{} levels {} keyint {} {} refs {} pictures {}",
            kind == StructureKind::LowDelay ? "LD" : "RA",
            levels,
            key_interval,
            open_gop ? "open" : "closed",
            max_references,
            pictures
        );
    }
};

[[nodiscard]] EncoderConfig config_of(Case const& c, int threads) {
    EncoderConfig config;
    config.width = 64;
    config.height = 64;
    config.preset = 8;
    config.thread_count = threads;
    config.prediction_structure = c.kind;
    config.hierarchical_levels = c.levels;
    config.intra_period = c.key_interval;
    config.open_gop = c.open_gop;
    config.max_references = c.max_references;
    config.cdf_averaging = c.averaging;
    return config;
}

[[nodiscard]] std::vector<PicturePlan> plan(Case const& c, StructureConfig const& structure) {
    StructurePlanner planner(structure);
    std::vector<PicturePlan> plans;
    for (int64_t display = 0; display < c.pictures; ++display) {
        planner.push(
            display,
            std::ranges::contains(c.forced_keys, display) ? nyav2::KeyRequest::Forced
                                                          : nyav2::KeyRequest::None,
            plans
        );
    }
    planner.finish(plans);
    return plans;
}

// Checks what `manager.start` set up for the picture `p` against the plan: the OrderHint, the
// references and the slots and order hints the decoder derives, and the CDF sources.
void check_picture(
    Case const& c,
    nyav2::SequenceHeader const& header,
    PicturePlan const& p,
    PictureControl const& picture,
    bool inter,
    int64_t key_display
) {
    // OrderHint counts display order from the last closed key, in its low bits.
    uint32_t const mask = (1U << header.inter.order_hint_bits) - 1;
    CHECK((picture.frame.order_hint & mask) == (static_cast<uint64_t>(p.display_order) & mask));
    CHECK(
        std::cmp_equal(
            picture.frame.order_hint - (static_cast<uint64_t>(key_display) & mask),
            p.display_order - key_display
        )
    );

    // The references are the plan's, in its order, and the decoder derives the same slots
    // and order hints.
    CHECK(picture.references.size() == p.references.size());
    for (size_t i = 0; i < p.references.size(); ++i) {
        CHECK(picture.references[i]->display_order == p.references[i]);
    }
    if (inter) {
        nyav2::DerivedReferences const& derived = picture.frame.derived;
        CHECK(derived.num_total_refs == p.references.size());
        for (size_t i = 0; i < p.references.size(); ++i) {
            CHECK(derived.ref_frame_idx[i] == p.reference_slots[i]);
            CHECK(
                derived.order_hints[i] - static_cast<int64_t>(picture.frame.order_hint)
                == p.references[i] - p.display_order
            );
        }
        // The CDFs come from the primary reference the decoder chooses, an inter frame;
        // without one they are the defaults.
        CHECK(derived.primary_ref_frame == derived.derived_primary_ref_frame);
        if (derived.primary_ref_frame == nyav2::primary_ref_none) {
            CHECK(picture.frame.cdf_sources.empty());
        } else {
            // Averaging across frames blends in the secondary reference (7.5).
            bool const blend = c.averaging == nyav2::CdfAveraging::Frames
                               && derived.derived_secondary_ref_frame != nyav2::primary_ref_none;
            CHECK(picture.frame.cdf_sources.size() == (blend ? 2U : 1U));
            for (uint8_t const source : picture.frame.cdf_sources) {
                // An empty slot gives a key frame's values.
                CHECK(
                    picture.frame.context.slots[p.reference_slots[source]]
                        .value_or(nyav2::ReferenceFrame{})
                        .frame_type
                    == nyav2::FrameType::Inter
                );
            }
            if (!picture.frame.cdf_sources.empty()) {
                CHECK(picture.frame.cdf_sources[0] == derived.primary_ref_frame);
            }
            if (blend && picture.frame.cdf_sources.size() == 2) {
                CHECK(picture.frame.cdf_sources[1] == derived.derived_secondary_ref_frame);
            }
        }
    } else {
        CHECK(picture.frame.cdf_sources.empty());
    }
}

// The pipeline in miniature, with every picture as slow as the window allows: the picture
// manager takes pictures in while fewer than `decode_window` are in flight, and the earliest
// one finishes only when the window is full. Each picture takes its reconstruction when it is
// taken in. Checks that every frame header is one a decoder accepts with the slots it is read
// with, that each picture refers to the pictures its plan names, and that the pools suffice
// and are whole again at the end.
void run_case(Case const& c, int threads) {
    auto const sequence = SequenceControl::create(config_of(c, threads));
    CHECK(sequence.has_value());
    if (!sequence) {
        std::println(stderr, "{}: rejected", c.name());
        return;
    }
    SequenceControl const& seq = *sequence;
    nyav2::SequenceHeader const header =
        nyav2::make_sequence_header(seq, false, nyav2::CflFilter::Default, {});
    ObjectPool<ReferenceEntry> entries(seq.reference_entry_count, [&](size_t) {
        return ReferenceEntry(seq);
    });
    ObjectPool<Picture> reconstructions(seq.reconstruction_count, [&](size_t) {
        return std::move(*Picture::create(seq.width, seq.height, seq.format, 0));
    });
    ReferenceManager manager(seq);
    std::deque<std::unique_ptr<PictureControl>> in_flight;
    size_t most_entries = 0;
    size_t most_reconstructions = 0;
    int64_t key_display = 0;

    auto const finish_front = [&] {
        PictureControl& picture = *in_flight.front();
        picture.reference->publish_reconstruction(std::move(picture.reconstruction), 0, {});
        picture.references.clear();
        picture.reference->publish_entropy();
        picture.reference.reset();
        in_flight.pop_front();
    };

    for (PicturePlan const& p : plan(c, seq.structure)) {
        if (in_flight.size() == seq.decode_window) {
            finish_front();
        }
        auto picture = std::make_unique<PictureControl>(
            seq,
            std::move(*Picture::create(seq.width, seq.height, seq.format, 0)),
            0
        );
        picture->display_order = p.display_order;
        picture->decode_order = p.decode_order;
        picture->plan = p;
        picture->type = p.is_key() ? nyav2::FrameType::Key : nyav2::FrameType::Inter;
        picture->temporal_layer = p.temporal_layer;
        nyav2::PoolPtr<ReferenceEntry> entry = entries.try_acquire();
        CHECK(static_cast<bool>(entry));
        if (!entry) {
            return;
        }
        manager.start(*picture, std::move(entry));
        picture->reconstruction = reconstructions.try_acquire();
        CHECK(static_cast<bool>(picture->reconstruction));
        if (!picture->reconstruction) {
            return;
        }
        most_entries = std::max(most_entries, entries.capacity() - entries.free_count());
        most_reconstructions = std::max(
            most_reconstructions,
            reconstructions.capacity() - reconstructions.free_count()
        );

        // The header a decoder reads with the slots as the picture found them.
        FrameHeader const frame = nyav2::make_frame_header(seq, header, *picture, {});
        auto const valid = validate(header, picture->frame.context, frame);
        CHECK(valid.has_value());
        if (!valid) {
            std::println(
                stderr,
                "{}: picture {} (decode {}): {}",
                c.name(),
                p.display_order,
                p.decode_order,
                valid.error()
            );
            return;
        }

        // OrderHint counts display order from the last closed key.
        if (p.kind == PictureKind::ClosedKey) {
            key_display = p.display_order;
        }
        check_picture(c, header, p, *picture, frame.inter.has_value(), key_display);
        in_flight.push_back(std::move(picture));
    }
    while (!in_flight.empty()) {
        finish_front();
    }
    manager.finish();
    CHECK(entries.free_count() == entries.capacity());
    CHECK(reconstructions.free_count() == reconstructions.capacity());
    // What a picture in flight can hold: the slots before the earliest one, and the window.
    CHECK(most_entries <= nyav2::reference_slot_count + seq.decode_window);
    CHECK(most_reconstructions <= nyav2::reference_slot_count + seq.decode_window);
}

void every_structure_gives_valid_headers() {
    std::vector<Case> cases;
    for (int levels = 1; levels <= 5; ++levels) {
        for (int const key_interval : {0, 1, 7, 16, 17}) {
            for (bool const open_gop : {false, true}) {
                if (open_gop && key_interval == 1) {
                    continue;
                }
                cases.push_back({
                    .levels = levels,
                    .key_interval = key_interval,
                    .open_gop = open_gop,
                    .pictures = 45,
                });
            }
        }
        cases.push_back({.kind = StructureKind::LowDelay, .levels = levels, .pictures = 33});
        cases.push_back(
            {.kind = StructureKind::LowDelay, .levels = levels, .key_interval = 10, .pictures = 33}
        );
    }
    for (int const references : {1, 2, 7}) {
        cases.push_back({.levels = 4, .key_interval = 16, .max_references = references});
        cases.push_back({.levels = 4, .open_gop = true, .max_references = references});
    }
    cases.push_back({.levels = 4, .key_interval = 0, .pictures = 41, .forced_keys = {5, 6, 23}});
    cases.push_back({.levels = 5, .open_gop = true, .pictures = 70, .forced_keys = {20, 21}});
    for (auto const averaging : {nyav2::CdfAveraging::Off, nyav2::CdfAveraging::Frames}) {
        cases.push_back({.levels = 4, .key_interval = 16, .averaging = averaging});
        cases.push_back({.kind = StructureKind::LowDelay, .levels = 2, .averaging = averaging});
    }
    for (Case const& c : cases) {
        for (int const threads : {1, 2, 32}) {
            run_case(c, threads);
        }
    }
}

// A picture's references stay alive while it holds them, after the slots have let go.
void references_outlive_their_slots() {
    Case const c{.levels = 3, .key_interval = 4, .pictures = 9};
    auto const sequence = SequenceControl::create(config_of(c, 1));
    CHECK(sequence.has_value());
    if (!sequence) {
        return;
    }
    ObjectPool<ReferenceEntry> entries(sequence->reference_entry_count, [&](size_t) {
        return ReferenceEntry(*sequence);
    });
    ReferenceManager manager(*sequence);
    std::vector<std::unique_ptr<PictureControl>> pictures;
    for (PicturePlan const& p : plan(c, sequence->structure)) {
        auto picture = std::make_unique<PictureControl>(
            *sequence,
            std::move(*Picture::create(64, 64, sequence->format, 0)),
            0
        );
        picture->display_order = p.display_order;
        picture->plan = p;
        picture->type = p.is_key() ? nyav2::FrameType::Key : nyav2::FrameType::Inter;
        manager.start(*picture, entries.try_acquire());
        pictures.push_back(std::move(picture));
    }
    manager.finish();
    // Every picture still holds its own entry.
    CHECK(entries.capacity() - entries.free_count() == pictures.size());
    // Once the key's own picture is gone, its entry lives on in a picture that refers to it.
    auto const refers_to_key = [](std::unique_ptr<PictureControl> const& p) {
        return std::ranges::any_of(p->references, [](auto const& r) {
            return r->display_order == 0;
        });
    };
    auto const referrer = std::ranges::find_if(pictures, refers_to_key);
    CHECK(referrer != pictures.end());
    CHECK(pictures.front()->display_order == 0);
    pictures.front().reset();
    CHECK(entries.capacity() - entries.free_count() == pictures.size());
    if (referrer != pictures.end()) {
        CHECK(refers_to_key(*referrer));
    }
    pictures.clear();
    CHECK(entries.free_count() == entries.capacity());
}

} // namespace

int main() {
    every_structure_gives_valid_headers();
    references_outlive_their_slots();
    return check_result();
}
