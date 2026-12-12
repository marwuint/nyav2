#include "Codec/rate_control.hpp"
#include "Codec/reference_manager.hpp"
#include "Codec/tpl.hpp"
#include "Pipeline/stages.hpp"
#include "Runtime/worker_trace.hpp"

#include <algorithm>
#include <deque>
#include <utility>
#include <vector>

namespace nyav2 {

namespace {

// Takes pictures in in decode order and starts each one when the pictures it refers to are
// published: their reconstructions after the in-loop filters, and the saved CDFs of those its
// entropy state starts from after entropy coding. It is the only stage that waits for anything
// but its own input.
//
// Taking a picture in applies its decoded picture buffer update (`ReferenceManager`), in decode
// order, so what a picture refers to never depends on timing. Only the moment it starts does,
// and a picture may start before pictures that precede it in decode order.
//
// The manager takes a picture in only while fewer than `SequenceControl::decode_window`
// pictures are in flight from the earliest one not finished on. Everything a picture in flight
// can hold then comes from the slots before the earliest one or from the window itself, which
// bounds the reference entries and reconstructions in use (see `SequenceControl`), so starting
// a picture never finds either pool empty.
//
// It also runs the rate controller (Codec/rate_control.hpp), in decode order: each picture taken
// in gets its quantizer base, and each finished picture's size goes back to the controller.
// Where the controller decides from the sizes of the pictures before, the manager takes the
// picture in only once all of them are coded, so the decision does not depend on timing.
class PictureManager final : public OrderedStage {
  public:
    PictureManager(SequenceControl const& sequence, EncoderPools& pools)
        : window_(sequence.decode_window)
        , pools_(pools)
        , references_(sequence)
        , rate_(sequence.rate_control, sequence.bit_depth) {}

    [[nodiscard]] StageOrder order() const override {
        return StageOrder::Decode;
    }

    void process(PicturePtr picture, Emitter& out) override {
        arrived_.push_back(std::move(picture));
        advance(out);
    }

    void wake(Emitter& out) override {
        advance(out);
    }

    void flush(Emitter& out) override {
        ended_ = true;
        advance(out);
    }

  private:
    void advance(Emitter& out) {
        // Entropy coding publishes a picture's saved CDFs after it lets go of its references.
        while (!in_flight_.empty() && in_flight_.front()->entropy_ready()) {
            rate_.finish(in_flight_.front()->coded_bits());
            in_flight_.pop_front();
        }
        while (!arrived_.empty() && in_flight_.size() < window_) {
            if (!arrived_.front()->rate_horizon.empty() && !in_flight_.empty()) {
                // The controller decides here, from the sizes of every picture before.
                break;
            }
            PicturePtr picture = std::move(arrived_.front());
            arrived_.pop_front();
            PoolPtr<ReferenceEntry> entry = pools_.reference_entries.try_acquire();
            // The window bounds the entries in use. Not a contract: with contracts ignored the
            // compiler would see a null dereference.
            if (!entry) {
                std::unreachable();
            }
            picture->base_qp = rate_.start(
                {
                    .decode_order = picture->decode_order,
                    .display_order = picture->display_order,
                    .type = picture->type,
                    .temporal_layer = picture->temporal_layer,
                    .intra_cost = picture->first_pass.stats.intra_cost,
                    .inter_cost = picture->first_pass.stats.inter_cost,
                    .scene_cut = picture->scene_cut,
                },
                picture->rate_horizon,
                tpl_retained_q16(picture->tpl)
            );
            references_.start(*picture, std::move(entry));
#ifdef NYAV2_TRACE
            NY_TRACE(
                "admit",
                picture->display_order,
                picture->decode_order,
                picture->temporal_layer
            );
            for (auto const& ref : picture->references) {
                NY_TRACE("ref", picture->display_order, ref->display_order);
            }
            for (auto const source : picture->frame.cdf_sources) {
                NY_TRACE(
                    "cdf",
                    picture->display_order,
                    picture->references[source]->display_order
                );
            }
            for (auto const& alternative : picture->frame.primary_alternatives) {
                for (auto const source : alternative.cdf_sources) {
                    NY_TRACE(
                        "cdf",
                        picture->display_order,
                        picture->references[source]->display_order
                    );
                }
            }
#endif
            in_flight_.emplace_back(picture->reference);
            waiting_.push_back(std::move(picture));
        }
        if (ended_ && arrived_.empty()) {
            // Nothing will look up a slot again.
            references_.finish();
        }
        start_ready(out);
    }

    void start_ready(Emitter& out) {
        for (auto it = waiting_.begin(); it != waiting_.end();) {
            PictureControl& picture = **it;
            bool const filtered = !picture.filter_neighbours.empty();
            if (!ready(picture)) {
                NY_TRACE("blocked", picture.display_order);
                ++it;
                continue;
            }
            if (pools_.coding_states.free_count() == 0
                || (filtered && pools_.filter_buffers.free_count() == 0)) {
                NY_TRACE("pool", picture.display_order);
                ++it;
                continue;
            }
            NY_TRACE("start", picture.display_order);
            if (filtered) {
                picture.filter_buffer = pools_.filter_buffers.try_acquire();
                NY_ASSERT(static_cast<bool>(picture.filter_buffer));
            }
            picture.coding = pools_.coding_states.try_acquire();
            picture.reconstruction = pools_.reconstructions.try_acquire();
            NY_ASSERT(static_cast<bool>(picture.coding));
            // The window bounds the reconstructions in use.
            NY_ASSERT(static_cast<bool>(picture.reconstruction));
            out.emit(std::move(*it));
            it = waiting_.erase(it);
        }
    }

    [[nodiscard]] static bool ready(PictureControl const& picture) {
        bool const reconstructions = std::ranges::all_of(picture.references, [](auto const& r) {
            return r->reconstruction_ready();
        });
        auto const coded = [&](uint8_t source) {
            return picture.references[source]->entropy_ready();
        };
        // The CDFs it starts from, and those entropy coding compares them with.
        bool const cdfs = std::ranges::all_of(picture.frame.cdf_sources, coded);
        bool const alternatives = std::ranges::all_of(
            picture.frame.primary_alternatives,
            [&](PrimaryAlternative const& alternative) {
                return std::ranges::all_of(alternative.cdf_sources, coded);
            }
        );
        return reconstructions && cdfs && alternatives;
    }

    size_t window_;
    EncoderPools& pools_;
    ReferenceManager references_;
    RateController rate_;
    bool ended_ = false;
    // In decode order: pictures not taken in yet, the entries of the pictures in flight from the
    // earliest one not finished on, and the pictures taken in that have not started.
    std::deque<PicturePtr> arrived_;
    std::deque<PoolRef<ReferenceEntry const>> in_flight_;
    std::vector<PicturePtr> waiting_;
};

} // namespace

void install_picture_manager(StageContext const& context) {
    context.pipeline.set_stage(
        StageId::PictureManager,
        std::make_unique<PictureManager>(context.sequence, context.pools)
    );
}

} // namespace nyav2
