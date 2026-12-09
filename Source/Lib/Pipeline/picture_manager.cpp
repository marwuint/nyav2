#include "Pipeline/stages.hpp"

#include <algorithm>
#include <array>
#include <utility>
#include <vector>

namespace nyav2 {

namespace {

// Starts each picture when the pictures it refers to are reconstructed and a coding state and
// a reconstruction buffer are free. It is the only stage that waits for anything but its own
// input, and the only one that takes from those two pools.
//
// Pictures arrive in decode order, and the manager applies the decoded-picture-buffer updates
// in that order. So which pictures a picture refers to never depends on timing. Only the
// moment a picture starts does.
//
// A picture may start before pictures that precede it in decode order: the base-layer picture
// of the next mini-GOP needs only the previous base-layer picture. To keep such a start from
// taking the last buffer, each waiting picture ahead of it has one buffer reserved. The
// earliest waiting picture can therefore always start once its references are ready.
class PictureManager final : public OrderedStage {
  public:
    explicit PictureManager(EncoderPools& pools)
        : pools_(pools) {}

    [[nodiscard]] StageOrder order() const override {
        return StageOrder::Decode;
    }

    void process(PicturePtr picture, Emitter& out) override {
        if (picture->type == FrameType::Key) {
            slots_ = {};
        }
        for (int64_t const display_order : picture->reference_display_orders) {
            picture->references.emplace_back(find(display_order));
        }
        PoolPtr<ReferenceEntry> entry = pools_.reference_entries.try_acquire();
        // `SequenceControl` sizes the pool for every picture in flight plus the reference slots.
        // Not a contract: with contracts ignored the compiler would see a null dereference.
        if (!entry) {
            std::unreachable();
        }
        entry->display_order = picture->display_order;
        picture->reference = std::move(entry).share();
        if (picture->refresh_slot >= 0) {
            slots_[static_cast<size_t>(picture->refresh_slot)] = picture->reference;
        }
        waiting_.push_back(std::move(picture));
        start_ready(out);
    }

    void wake(Emitter& out) override {
        start_ready(out);
    }

    // No picture follows, so nothing will look up a slot again.
    void flush(Emitter& /*out*/) override {
        slots_ = {};
    }

  private:
    [[nodiscard]] PoolRef<ReferenceEntry> const& find(int64_t display_order) const {
        auto const* const slot = std::ranges::find_if(slots_, [&](auto const& entry) {
            return static_cast<bool>(entry) && entry->display_order == display_order;
        });
        // The prediction structure named a picture that is not in the buffer.
        NY_ASSERT(slot != slots_.end());
        return *slot;
    }

    void start_ready(Emitter& out) {
        // Waiting pictures that precede the one under test in decode order.
        size_t ahead = 0;
        for (auto it = waiting_.begin(); it != waiting_.end();) {
            PictureControl& picture = **it;
            bool const references_ready =
                std::ranges::all_of(picture.references, [](auto const& reference) {
                    return reference->ready();
                });
            if (references_ready && pools_.coding_states.free_count() > ahead
                && pools_.reconstructions.free_count() > ahead) {
                picture.coding = pools_.coding_states.try_acquire();
                picture.reconstruction = pools_.reconstructions.try_acquire();
                NY_ASSERT(static_cast<bool>(picture.coding));
                NY_ASSERT(static_cast<bool>(picture.reconstruction));
                out.emit(std::move(*it));
                it = waiting_.erase(it);
            } else {
                ++ahead;
                ++it;
            }
        }
    }

    EncoderPools& pools_;
    // The decoded picture buffer as of the latest picture that arrived.
    std::array<PoolRef<ReferenceEntry>, reference_slot_count> slots_;
    // In decode order.
    std::vector<PicturePtr> waiting_;
};

} // namespace

void install_picture_manager(StageContext const& context) {
    context.pipeline.set_stage(
        StageId::PictureManager,
        std::make_unique<PictureManager>(context.pools)
    );
}

} // namespace nyav2
