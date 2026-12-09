#include "Codec/intra_coder.hpp"
#include "Pipeline/digest.hpp"
#include "Pipeline/stages.hpp"

#include <array>
#include <deque>
#include <utility>
#include <vector>

// The stages that work on source pictures, before a picture is coded. They are stubs: each
// does the bookkeeping the pipeline needs and a token amount of work on the samples.

namespace nyav2 {

namespace {

constexpr int probe_size = 8;
constexpr int probe_step = 16;

// Receives pictures in input order and fills the coded area of each source picture beyond its
// visible area. Later this stage owns everything that changes with the input stream: the
// first picture's sequence header and configuration changes.
class ResourceCoordination final : public OrderedStage {
  public:
    [[nodiscard]] StageOrder order() const override {
        return StageOrder::Display;
    }

    void process(PicturePtr picture, Emitter& out) override {
        fill_coded_area(picture->source);
        picture->digest = digest_mix(0, static_cast<uint64_t>(picture->display_order));
        out.emit(std::move(picture));
    }
};

// Statistics of the source picture, one superblock row per unit.
class PictureAnalysis final : public ParallelStage {
  public:
    explicit PictureAnalysis(SequenceControl const& sequence)
        : sequence_(sequence) {}

    [[nodiscard]] WorkShape shape(PictureControl const& /*picture*/) const override {
        return {.rows = sequence_.sb_rows, .cols = 1, .dependency = UnitDependency::None};
    }

    void run_unit(PictureControl& picture, int row, int /*col*/) const override {
        static constexpr std::array<Sample, static_cast<size_t>(probe_size) * probe_size> flat{};
        ConstPlaneView const flat_view(flat.data(), probe_size, probe_size, probe_size);
        ConstPlaneView const luma = std::as_const(picture.source).coded_plane(0);
        for (int col = 0; col < sequence_.sb_cols; ++col) {
            PlaneRect const rect = sequence_.superblock_rect(0, row, col);
            uint32_t activity = 0;
            for (int y = 0; y < rect.height; y += probe_step) {
                for (int x = 0; x < rect.width; x += probe_step) {
                    ConstPlaneView const block =
                        luma.subview(rect.x + x, rect.y + y, probe_size, probe_size);
                    activity +=
                        sequence_.kernels->variance(block, flat_view, sequence_.bit_depth).variance;
                }
            }
            picture.sb_activity[static_cast<size_t>(sequence_.superblock_index(row, col))] =
                activity;
        }
    }

    void finish(PictureControl& picture) const override {
        for (uint32_t const activity : picture.sb_activity) {
            picture.digest = digest_mix(picture.digest, activity);
        }
    }

  private:
    SequenceControl const& sequence_;
};

// Turns display order into decode order: picks each picture's type, temporal layer and
// references, and releases a mini-GOP once all of its pictures have arrived.
class PictureDecision final : public OrderedStage {
  public:
    explicit PictureDecision(SequenceControl const& sequence)
        : sequence_(sequence) {}

    [[nodiscard]] StageOrder order() const override {
        return StageOrder::Display;
    }

    void process(PicturePtr picture, Emitter& out) override {
        int64_t const display = picture->display_order;
        bool const key =
            display == 0 || (sequence_.intra_period > 0 && display % sequence_.intra_period == 0);
        if (key) {
            emit_chain(out);
            base_parity_ = 0;
            assign(*picture, FrameType::Key, 0, true);
            last_base_display_ = display;
            out.emit(std::move(picture));
            return;
        }
        pending_.push_back(std::move(picture));
        if (std::cmp_equal(pending_.size(), sequence_.structure.size())) {
            emit_mini_gop(out);
        }
    }

    void flush(Emitter& out) override {
        emit_chain(out);
    }

  private:
    void assign(PictureControl& picture, FrameType type, uint8_t layer, bool is_reference) {
        picture.decode_order = next_decode_order_++;
        picture.type = type;
        picture.temporal_layer = layer;
        picture.is_reference = is_reference;
        picture.refresh_slot = -1;
        if (is_reference) {
            picture.refresh_slot = reference_slot(layer, base_parity_);
            if (layer == 0) {
                base_parity_ = 1 - base_parity_;
            }
        }
        picture.features = sequence_.picture_features({
            .is_intra = type == FrameType::Key,
            .is_reference = is_reference,
            .temporal_layer = layer,
        });
    }

    // A complete mini-GOP, in the decode order of the prediction structure.
    void emit_mini_gop(Emitter& out) {
        for (MiniGopEntry const& entry : sequence_.structure.entries()) {
            PicturePtr picture = std::move(pending_[static_cast<size_t>(entry.offset - 1)]);
            for (int const offset : entry.reference_offsets) {
                picture->reference_display_orders.push_back(last_base_display_ + offset);
            }
            assign(*picture, FrameType::Inter, entry.temporal_layer, entry.is_reference);
            out.emit(std::move(picture));
        }
        last_base_display_ += sequence_.structure.size();
        pending_.clear();
    }

    // Pictures that do not fill a mini-GOP, before a key picture or at the end of the stream:
    // each one refers to the picture before it.
    void emit_chain(Emitter& out) {
        for (PicturePtr& picture : pending_) {
            picture->reference_display_orders.push_back(last_base_display_);
            assign(*picture, FrameType::Inter, 0, true);
            last_base_display_ = picture->display_order;
            out.emit(std::move(picture));
        }
        pending_.clear();
    }

    SequenceControl const& sequence_;
    std::vector<PicturePtr> pending_;
    int64_t next_decode_order_ = 0;
    int64_t last_base_display_ = 0;
    int base_parity_ = 0;
};

// Open-loop motion search on source pictures, one superblock row per unit. The stub compares
// each superblock's first block with the block beside it.
class MotionEstimation final : public ParallelStage {
  public:
    explicit MotionEstimation(SequenceControl const& sequence)
        : sequence_(sequence) {}

    [[nodiscard]] WorkShape shape(PictureControl const& /*picture*/) const override {
        return {.rows = sequence_.sb_rows, .cols = 1, .dependency = UnitDependency::None};
    }

    void run_unit(PictureControl& picture, int row, int /*col*/) const override {
        ConstPlaneView const luma = std::as_const(picture.source).coded_plane(0);
        for (int col = 0; col < sequence_.sb_cols; ++col) {
            PlaneRect const rect = sequence_.superblock_rect(0, row, col);
            int const shift = rect.width >= 2 * probe_size ? probe_size : 0;
            picture.sb_motion[static_cast<size_t>(sequence_.superblock_index(row, col))] =
                sequence_.kernels->sad(
                    luma.subview(rect.x, rect.y, probe_size, probe_size),
                    luma.subview(rect.x + shift, rect.y, probe_size, probe_size)
                );
        }
    }

    void finish(PictureControl& picture) const override {
        for (uint32_t const cost : picture.sb_motion) {
            picture.digest = digest_mix(picture.digest, cost);
        }
    }

  private:
    SequenceControl const& sequence_;
};

// Holds each picture until the lookahead behind it has arrived, in decode order. ExactRate control
// and the temporal dependency model read that window.
class InitialRateControl final : public OrderedStage {
  public:
    explicit InitialRateControl(SequenceControl const& sequence)
        : lookahead_(static_cast<size_t>(sequence.lookahead)) {}

    [[nodiscard]] StageOrder order() const override {
        return StageOrder::Decode;
    }

    void process(PicturePtr picture, Emitter& out) override {
        window_.push_back(std::move(picture));
        while (window_.size() > lookahead_) {
            release_front(out);
        }
    }

    void flush(Emitter& out) override {
        while (!window_.empty()) {
            release_front(out);
        }
    }

  private:
    void release_front(Emitter& out) {
        PicturePtr picture = std::move(window_.front());
        window_.pop_front();
        // The number of pictures visible behind this one. It depends on the stream alone.
        picture->digest = digest_mix(picture->digest, window_.size());
        out.emit(std::move(picture));
    }

    size_t lookahead_;
    std::deque<PicturePtr> window_;
};

// Temporal dependency model and other statistics computed from source pictures.
class SourceBasedOperations final : public ParallelStage {
  public:
    void run_unit(PictureControl& picture, int /*row*/, int /*col*/) const override {
        picture.digest = digest_mix(picture.digest, static_cast<uint64_t>(picture.decode_order));
        picture.digest = digest_mix(picture.digest, picture.temporal_layer);
    }
};

} // namespace

void install_analysis_stages(StageContext const& context) {
    Pipeline& pipeline = context.pipeline;
    SequenceControl const& sequence = context.sequence;
    pipeline.set_stage(StageId::ResourceCoordination, std::make_unique<ResourceCoordination>());
    pipeline.set_stage(StageId::PictureAnalysis, std::make_unique<PictureAnalysis>(sequence));
    pipeline.set_stage(StageId::PictureDecision, std::make_unique<PictureDecision>(sequence));
    pipeline.set_stage(StageId::MotionEstimation, std::make_unique<MotionEstimation>(sequence));
    pipeline.set_stage(StageId::InitialRateControl, std::make_unique<InitialRateControl>(sequence));
    pipeline.set_stage(StageId::SourceBasedOperations, std::make_unique<SourceBasedOperations>());
}

} // namespace nyav2
