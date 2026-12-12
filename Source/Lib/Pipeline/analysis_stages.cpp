#include "Codec/adaptive_quantization.hpp"
#include "Codec/first_pass.hpp"
#include "Codec/intra_coder.hpp"
#include "Codec/motion_estimation.hpp"
#include "Codec/scene_detection.hpp"
#include "Codec/temporal_filter.hpp"
#include "Codec/tpl.hpp"
#include "Pipeline/digest.hpp"
#include "Pipeline/stages.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <inplace_vector>
#include <span>
#include <utility>
#include <vector>

// The stages that work on source pictures, before a picture is coded. They are stubs: each
// does the bookkeeping the pipeline needs and a token amount of work on the samples.

namespace nyav2 {

namespace {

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

// The plane of `picture` that the first pass analyses. The source's pyramid must be built.
[[nodiscard]] SearchPlane first_pass_plane(PictureControl const& picture) {
    return first_pass_plane(picture.source_pyramid, search_plane(picture.source, 0));
}

// Statistics of the source picture, one superblock row per unit; then the source's borders and
// its luma pyramid, which motion estimation and the lookahead read, and the first pass's
// measurement of the picture by itself.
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
        picture.screen_content =
            sequence_.screen_content == ScreenContent::Force
            || (sequence_.screen_content == ScreenContent::Auto
                && detect_screen_content(picture.source.plane(0), sequence_.bit_depth));
        extend_borders(picture.source);
        picture.source_pyramid.build(
            std::as_const(picture.source).coded_plane(0),
            motion_kernels(*sequence_.kernels)
        );
        first_pass_intra(
            first_pass_plane(picture),
            sequence_.bit_depth,
            *sequence_.kernels,
            picture.first_pass
        );
    }

  private:
    SequenceControl const& sequence_;
};

// Turns display order into decode order with the prediction structure: holds pictures until
// the structure plans them, then releases each with its plan, frame type and temporal layer.
//
// Each arrival finishes the first pass of the newest picture. The detector
// judges the oldest picture once the following window is available. The
// window is in display order, independent of the coding lookahead.
class PictureDecision final : public OrderedStage {
  public:
    explicit PictureDecision(SequenceControl const& sequence)
        : sequence_(sequence)
        , planner_(sequence.structure)
        , detector_(sequence.scene)
        , lookahead_(tpl_enabled(sequence) ? sequence.lookahead : 0) {
        released_.reserve(static_cast<size_t>(lookahead_) + 1);
        batch_.reserve(rate_horizon_capacity(sequence));
    }

    [[nodiscard]] StageOrder order() const override {
        return StageOrder::Display;
    }

    void process(PicturePtr picture, Emitter& out) override {
        if (!pending_.empty()) {
            measure(*picture);
        }
        // A forced key closes the preceding window. Include it as a successor
        // and keep it for the first decision of the new group.
        size_t const keep = picture->force_key ? 1 : static_cast<size_t>(sequence_.scene.horizon);
        pending_.push_back(std::move(picture));
        while (pending_.size() > keep) {
            plan(out);
        }
    }

    void flush(Emitter& out) override {
        while (!pending_.empty()) {
            plan(out);
        }
        planner_.finish(plans_);
        release(out);
        NY_ASSERT(held_.empty());
    }

  private:
    void measure(PictureControl& picture) {
        PictureControl const& previous = *pending_.back();
        SearchPlane const plane = first_pass_plane(picture);
        bool const older = pending_.size() >= 2;
        first_pass_inter(
            plane,
            first_pass_plane(previous),
            *sequence_.kernels,
            picture.first_pass,
            motion_,
            older || !second_.samples.empty() ? &second_ : nullptr
        );
        // A live window with at least two predecessors already owns both
        // pyramids. We now know whether either prediction deserves a search.
        if (older
            && detector_.needs_reference(previous.first_pass.stats, &picture.first_pass.stats)) {
            second_.compare(
                plane,
                first_pass_plane(*pending_[pending_.size() - 2]),
                *sequence_.kernels,
                picture.first_pass,
                motion_
            );
        }
        // If we release the previous input now, keep just its coarsest level
        // when needed on the next arrival. Saved records reveal the next cost.
        if (sequence_.scene.horizon == 1 || picture.force_key) {
            auto const records = sequence_.rate_control.first_pass;
            size_t const after = static_cast<size_t>(picture.display_order) + 1;
            if (detector_.needs_reference(
                    picture.first_pass.stats,
                    after < records.size() ? &records[after].stats : nullptr
                )) {
                second_.save(first_pass_plane(previous));
            }
        }
    }

    [[nodiscard]] SceneChange detect() {
        PictureControl const& picture = *pending_.front();
        std::inplace_vector<PassRecord, max_scene_horizon> live;
        std::span<PassRecord const> following;
        PictureControl const* next = nullptr;
        if (pending_.size() > 1) {
            next = pending_[1].get();
            auto const records = sequence_.rate_control.first_pass;
            auto const start = static_cast<size_t>(next->display_order);
            if (start < records.size()) {
                following = records.subspan(
                    start,
                    std::min<size_t>(max_scene_horizon, records.size() - start)
                );
            } else {
                for (auto const& input : std::span(pending_).subspan(1)) {
                    live.emplace_back().stats = input->first_pass.stats;
                }
                following = live;
            }
        }
        return detector_.judge(
            picture.first_pass,
            next != nullptr ? &next->first_pass : nullptr,
            {
                .distance = picture.display_order - planner_.last_key(),
                .min_key_interval = sequence_.structure.min_key_interval,
                .key_interval = sequence_.structure.key_interval,
            },
            following
        );
    }

    void plan(Emitter& out) {
        SceneChange const change = sequence_.scene.enabled ? detect() : SceneChange::None;
        PicturePtr picture = std::move(pending_.front());
        pending_.erase(pending_.begin());
        if (!picture) {
            std::unreachable();
        }
        picture->scene_cut = change == SceneChange::Cut;
        FirstPassStats const& stats = picture->first_pass.stats;
        for (int64_t const value : {stats.intra_cost, stats.inter_cost}) {
            picture->digest = digest_mix(picture->digest, static_cast<uint64_t>(value));
        }
        picture->digest = digest_mix(picture->digest, picture->scene_cut ? 1 : 0);
        KeyRequest request = KeyRequest::None;
        if (picture->force_key) {
            request = KeyRequest::Forced;
        } else if (picture->scene_cut) {
            request = KeyRequest::SceneCut;
        } else if (
            sequence_.scene.enabled && sequence_.scene.transitions && change == SceneChange::Flash
        ) {
            request = KeyRequest::Flash;
        }
        int64_t const display_order = picture->display_order;
        held_.push_back(std::move(picture));
        planner_.push(display_order, request, plans_, &held_.back()->first_pass);
        release(out);
    }

    [[nodiscard]] PicturePtr& held(int64_t display_order) {
        auto const found = std::ranges::find(held_, display_order, [](auto const& p) {
            return p->display_order;
        });
        NY_ASSERT(found != held_.end());
        return *found;
    }

    // Whether the rate controller chooses a quantizer base at the picture of `plan`.
    [[nodiscard]] bool decides_at(PicturePlan const& plan) const {
        return rate_decision_at(sequence_.rate_control, plan.temporal_layer);
    }

    void release(Emitter& out) {
        FollowingSources const following = following_sources();
        // What the rate controller knows of the pictures planned together.
        batch_.clear();
        if (sequence_.rate_control.mode != RateControlMode::Crf) {
            for (PicturePlan const& plan : plans_) {
                PictureControl const& picture = *held(plan.display_order);
                FirstPassStats const& stats = picture.first_pass.stats;
                batch_.push_back({
                    .decode_order = plan.decode_order,
                    .display_order = plan.display_order,
                    .type = plan.is_key() ? FrameType::Key : FrameType::Inter,
                    .temporal_layer = plan.temporal_layer,
                    .intra_cost = stats.intra_cost,
                    .inter_cost = stats.inter_cost,
                    .scene_cut = picture.scene_cut,
                });
            }
        }
        for (size_t index = 0; index < plans_.size(); ++index) {
            PicturePlan const& plan = plans_[index];
            auto const held = std::ranges::find(held_, plan.display_order, [](auto const& p) {
                return p->display_order;
            });
            NY_ASSERT(held != held_.end());
            PicturePtr picture = std::move(*held);
            held_.erase(held);
            // Not a contract: with contracts ignored the compiler would see a null dereference.
            if (!picture) {
                std::unreachable();
            }
            NY_ASSERT(batch_.empty() || batch_[index].scene_cut == picture->scene_cut);
            picture->decode_order = plan.decode_order;
            picture->plan = plan;
            picture->type = plan.is_key() ? FrameType::Key : FrameType::Inter;
            picture->temporal_layer = plan.temporal_layer;
            picture->features = sequence_.picture_features({
                .is_intra = plan.is_key(),
                .is_reference = plan.is_reference,
                .temporal_layer = plan.temporal_layer,
            });
            attach_sources(*picture);
            if (index == 0) {
                picture->following = following;
            }
            if (decides_at(plan)) {
                picture->rate_horizon.assign(
                    batch_.begin() + static_cast<ptrdiff_t>(index),
                    batch_.end()
                );
            }
            out.emit(std::move(picture));
        }
        plans_.clear();
    }

    // The first pictures in display order of the plans about to be released, for the filter of
    // the picture before them (`PictureControl::following`): those that are not filtered
    // themselves and that refer to that picture or to one already taken, so that none is coded,
    // and its source recycled, before that picture is. None where they start another scene.
    // All are still held here.
    [[nodiscard]] FollowingSources following_sources() const {
        FollowingSources following;
        if (plans_.empty()) {
            return following;
        }
        int64_t const first =
            std::ranges::min(plans_, {}, &PicturePlan::display_order).display_order;
        following.after = first - 1;
        for (int64_t wanted = first; wanted < first + filter_base_reach; ++wanted) {
            auto const plan = std::ranges::find(plans_, wanted, &PicturePlan::display_order);
            if (plan == plans_.end()
                || filter_reach(
                       plan->is_key() ? FrameType::Key : FrameType::Inter,
                       plan->temporal_layer,
                       sequence_.structure.levels
                   ) > 0) {
                break;
            }
            bool const depends = std::ranges::any_of(plan->references, [&](int64_t reference) {
                return reference >= following.after && reference < wanted;
            });
            auto const held = std::ranges::find(held_, wanted, [](auto const& p) {
                return p->display_order;
            });
            if (!depends || held == held_.end() || (*held)->scene_cut) {
                break;
            }
            following.sources.push_back({.display_order = wanted, .picture = held->get()});
        }
        return following;
    }

    // The nearest references whose sources the window rule of Codec/tpl.hpp lets the
    // picture's analysis read: those at most `lookahead_` pictures before it in decode order.
    void attach_sources(PictureControl& picture) {
        int64_t const decode_order = picture.plan.decode_order;
        auto const kept = std::ranges::find_if(released_, [&](Released const& earlier) {
            return earlier.decode_order >= decode_order - lookahead_;
        });
        released_.erase(released_.begin(), kept);
        for (int64_t const display_order : picture.plan.references) {
            if (picture.lookahead_sources.size() == max_tpl_references) {
                break;
            }
            auto const found =
                std::ranges::find(released_, display_order, &Released::display_order);
            if (found != released_.end()) {
                picture.lookahead_sources.push_back(
                    {.display_order = display_order, .picture = found->picture}
                );
                picture.tpl.references.push_back(display_order);
            }
        }
        if (lookahead_ > 0) {
            released_.push_back({
                .display_order = picture.display_order,
                .decode_order = decode_order,
                .picture = &picture,
            });
        }
    }

    struct Released {
        int64_t display_order = 0;
        int64_t decode_order = 0;
        PictureControl const* picture = nullptr;
    };

    SequenceControl const& sequence_;
    StructurePlanner planner_;
    SceneDetector detector_;
    // Pictures not yet judged, including the newest arrival during process().
    std::inplace_vector<PicturePtr, max_scene_horizon + 1> pending_;
    std::vector<int8_t> motion_;
    FirstPassReference second_;
    // Pictures the structure has not planned yet, in display order.
    std::vector<PicturePtr> held_;
    std::vector<PicturePlan> plans_;
    std::vector<RatePicture> batch_;
    // The pictures released within the last `lookahead_` in decode order, oldest first.
    int64_t lookahead_;
    // At most `lookahead_` + 1 entries, so it never grows past its first reservation.
    std::vector<Released> released_;
};

// The lookahead's analysis of each source picture against its references' sources
// (Codec/tpl.hpp), one strip of 64 luma rows per unit.
class MotionEstimation final : public ParallelStage {
  public:
    explicit MotionEstimation(SequenceControl const& sequence)
        : sequence_(sequence)
        , enabled_(tpl_enabled(sequence))
        // One per worker, and one for a caller that helps.
        , scratch_(static_cast<size_t>(sequence.thread_count) + 1, [](size_t) {
            return SuperblockMotion();
        }) {}

    [[nodiscard]] WorkShape shape(PictureControl const& /*picture*/) const override {
        return {
            .rows = enabled_ ? tpl_strip_count(sequence_) : 1,
            .cols = 1,
            .dependency = UnitDependency::None,
        };
    }

    void run_unit(PictureControl& picture, int row, int /*col*/) const override {
        if (enabled_) {
            PoolPtr<SuperblockMotion> scratch = scratch_.try_acquire();
            NY_ASSERT(static_cast<bool>(scratch));
            analyse_tpl_strip(sequence_, picture, row, *scratch);
        }
    }

    void finish(PictureControl& picture) const override {
        picture.tpl.analysed = enabled_;
        if (enabled_) {
            for (TplBlock const& block : picture.tpl.blocks) {
                picture.digest = digest_mix(picture.digest, block.intra_cost);
                picture.digest = digest_mix(picture.digest, block.inter_cost);
                picture.digest =
                    digest_mix(picture.digest, static_cast<uint64_t>(block.reference) + 1);
                // Each component as a 32-bit word.
                for (int32_t const component : {block.mv.row, block.mv.col}) {
                    picture.digest = digest_mix(picture.digest, static_cast<uint32_t>(component));
                }
            }
        }
    }

  private:
    SequenceControl const& sequence_;
    bool enabled_;
    // Taking a scratch is the only thing a unit shares with the others.
    mutable ObjectPool<SuperblockMotion> scratch_;
};

// Holds each picture until the lookahead behind it has arrived, in decode order, and then
// propagates the temporal dependency model over that window (Codec/tpl.hpp) and picks the
// neighbours a key or base-layer picture is filtered with (Codec/temporal_filter.hpp).
class InitialRateControl final : public OrderedStage {
  public:
    explicit InitialRateControl(SequenceControl const& sequence)
        : lookahead_(
              static_cast<size_t>(std::max(sequence.lookahead, sequence.rate_control.lookahead))
          )
        , analysis_lookahead_(static_cast<size_t>(sequence.lookahead))
        , levels_(sequence.structure.levels)
        , tpl_(tpl_enabled(sequence))
        , filter_(temporal_filter_enabled(sequence)) {
        // Every container here reaches its largest size with the first full window.
        window_.reserve(lookahead_ + 1);
        if (tpl_) {
            tpl_window_.reserve(analysis_lookahead_ + 1);
            tpl_workspace_.reserve(analysis_lookahead_ * tpl_block_count(sequence));
        }
    }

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
        window_.erase(window_.begin());
        if (tpl_) {
            tpl_window_.clear();
            tpl_window_.push_back(
                {.display_order = picture->display_order, .stats = &picture->tpl}
            );
            for (PicturePtr const& later : analysed()) {
                tpl_window_.push_back(
                    {.display_order = later->display_order, .stats = &later->tpl}
                );
            }
            propagate_tpl(tpl_window_, tpl_workspace_, picture->tpl.inherited);
            if (picture->temporal_layer == 0 && !picture->tpl.filter_error.empty()) {
                propagate_tpl(tpl_window_, tpl_workspace_, picture->tpl.damped, true);
            }
        }
        if (filter_) {
            choose_filter_neighbours(*picture);
        }
        if (!picture->rate_horizon.empty()) {
            extend_horizon(picture->rate_horizon);
        }
        // The number of pictures visible behind this one. It depends on the stream alone.
        picture->digest = digest_mix(picture->digest, window_.size());
        out.emit(std::move(picture));
    }

    // The held pictures the temporal dependency model and the filter read: those the
    // sequence's lookahead covers. The rate controller's window may be longer.
    [[nodiscard]] std::span<PicturePtr const> analysed() const {
        return std::span(window_).first(std::min(window_.size(), analysis_lookahead_));
    }

    // Adds the held pictures after those picture decision listed, in decode order.
    void extend_horizon(std::vector<RatePicture>& horizon) const {
        for (PicturePtr const& later : window_) {
            if (later->decode_order > horizon.back().decode_order
                && horizon.size() < horizon.capacity()) {
                horizon.push_back({
                    .decode_order = later->decode_order,
                    .display_order = later->display_order,
                    .type = later->type,
                    .temporal_layer = later->temporal_layer,
                    .intra_cost = later->first_pass.stats.intra_cost,
                    .inter_cost = later->first_pass.stats.inter_cost,
                    .scene_cut = later->scene_cut,
                });
            }
        }
    }

    // The neighbours of `picture`'s filter: the pictures within its reach (`filter_reach`) on
    // each side in display order, nearest first, that the lookahead covers or that follow it
    // in the next mini-GOP, short of the next filtered picture each way. The key of an open GOP
    // has pictures on both sides and takes the nearest of them that the filter's weights hold.
    void choose_filter_neighbours(PictureControl& picture) const {
        int64_t const centre = picture.display_order;
        int const reach = filter_reach(picture.type, picture.temporal_layer, levels_);
        for (int distance = 1; distance <= reach; ++distance) {
            for (int64_t const side : {int64_t{-1}, int64_t{1}}) {
                int64_t const wanted = centre + (side * distance);
                bool const filtered_between =
                    std::ranges::any_of(analysed(), [&](PicturePtr const& later) {
                        int64_t const offset = (later->display_order - centre) * side;
                        return filter_reach(later->type, later->temporal_layer, levels_) > 0
                               && offset > 0 && offset <= distance;
                    });
                PictureControl const* const held = find_source(centre, wanted);
                if (held != nullptr && !filtered_between
                    && picture.filter_neighbours.size() < max_filter_neighbours) {
                    picture.filter_neighbours.push_back({.display_order = wanted, .picture = held});
                }
            }
        }
    }

    // The analysed picture shown at `wanted`, or the one an analysed picture names as
    // following `centre` (`PictureControl::following`); null for neither.
    [[nodiscard]] PictureControl const* find_source(
        int64_t const centre,
        int64_t const wanted
    ) const {
        std::span<PicturePtr const> const window = analysed();
        for (PicturePtr const& later : window) {
            if (later->display_order == wanted) {
                return later.get();
            }
        }
        for (PicturePtr const& later : window) {
            if (later->following.after != centre) {
                continue;
            }
            for (SourceReference const& source : later->following.sources) {
                if (source.display_order == wanted) {
                    return source.picture;
                }
            }
        }
        return nullptr;
    }

    size_t lookahead_;
    size_t analysis_lookahead_;
    int levels_;
    bool tpl_;
    bool filter_;
    // At most `lookahead_` pictures; one more while one is released.
    std::vector<PicturePtr> window_;
    std::vector<TplWindowPicture> tpl_window_;
    std::vector<int64_t> tpl_workspace_;
};

// Statistics computed from source pictures: the noise level of a picture the temporal filter
// filters.
class SourceBasedOperations final : public ParallelStage {
  public:
    explicit SourceBasedOperations(SequenceControl const& sequence)
        : sequence_(sequence) {}

    void run_unit(PictureControl& picture, int /*row*/, int /*col*/) const override {
        picture.digest = digest_mix(picture.digest, static_cast<uint64_t>(picture.decode_order));
        picture.digest = digest_mix(picture.digest, picture.temporal_layer);
        if (!picture.filter_neighbours.empty()) {
            picture.noise_q8 = estimate_noise_q8(
                std::as_const(picture.source).coded_plane(0),
                sequence_.bit_depth
            );
            picture.digest =
                digest_mix(picture.digest, static_cast<uint64_t>(picture.noise_q8) + 1);
            // The encoder's filter leaves a source without noise alone; a caller's filter
            // decides for itself.
            if (sequence_.lookahead_tools.prefilter == nullptr && picture.noise_q8 >= 0
                && picture.noise_q8 < filter_noise_floor_q8) {
                picture.filter_neighbours.clear();
            }
        }
    }

  private:
    SequenceControl const& sequence_;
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
    pipeline.set_stage(
        StageId::SourceBasedOperations,
        std::make_unique<SourceBasedOperations>(sequence)
    );
}

} // namespace nyav2
