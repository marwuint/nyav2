#include "Codec/reference_manager.hpp"
#include "Pipeline/stages.hpp"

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
class PictureManager final : public OrderedStage {
  public:
    PictureManager(SequenceControl const& sequence, EncoderPools& pools)
        : window_(sequence.decode_window)
        , pools_(pools)
        , references_(sequence) {}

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
            in_flight_.pop_front();
        }
        while (!arrived_.empty() && in_flight_.size() < window_) {
            PicturePtr picture = std::move(arrived_.front());
            arrived_.pop_front();
            PoolPtr<ReferenceEntry> entry = pools_.reference_entries.try_acquire();
            // The window bounds the entries in use. Not a contract: with contracts ignored the
            // compiler would see a null dereference.
            if (!entry) {
                std::unreachable();
            }
            references_.start(*picture, std::move(entry));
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
            if (!ready(picture) || pools_.coding_states.free_count() == 0
                || (filtered && pools_.filter_buffers.free_count() == 0)) {
                ++it;
                continue;
            }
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
        bool const cdfs = std::ranges::all_of(picture.frame.cdf_sources, [&](uint8_t source) {
            return picture.references[source]->entropy_ready();
        });
        return reconstructions && cdfs;
    }

    size_t window_;
    EncoderPools& pools_;
    ReferenceManager references_;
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
