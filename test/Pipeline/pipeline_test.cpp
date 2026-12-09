#include "Pipeline/pipeline.hpp"
#include "Pipeline/stages.hpp"
#include "check.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

// Tests of the stage graph itself, with stages written for the test.

namespace {

using nyav2::Emitter;
using nyav2::EncoderPools;
using nyav2::OrderedStage;
using nyav2::ParallelStage;
using nyav2::PictureControl;
using nyav2::PicturePtr;
using nyav2::Pipeline;
using nyav2::SequenceControl;
using nyav2::StageId;
using nyav2::StageOrder;
using nyav2::TaskPool;
using nyav2::UnitDependency;
using nyav2::WorkShape;

constexpr int rows = 6;
constexpr int cols = 9;

class PassThrough final : public ParallelStage {
  public:
    void run_unit(PictureControl& /*picture*/, int /*row*/, int /*col*/) const override {}
};

// Pictures that entered later finish sooner, so they reach the next stage out of order.
class Scramble final : public ParallelStage {
  public:
    explicit Scramble(int picture_count)
        : picture_count_(picture_count) {}

    void run_unit(PictureControl& picture, int /*row*/, int /*col*/) const override {
        auto const late = picture_count_ - picture.display_order;
        std::this_thread::sleep_for(std::chrono::microseconds(late * 40));
    }

  private:
    int64_t picture_count_;
};

// Checks, inside every unit, that the units it depends on under `dependency` are done.
class Dependencies final : public ParallelStage {
  public:
    Dependencies(size_t picture_capacity, UnitDependency dependency, int unit_cols)
        : dependency_(dependency)
        , cols_(unit_cols)
        , done_(picture_capacity * rows * static_cast<size_t>(unit_cols)) {}

    [[nodiscard]] WorkShape shape(PictureControl const& /*picture*/) const override {
        return {.rows = rows, .cols = cols_, .dependency = dependency_};
    }

    void run_unit(PictureControl& picture, int row, int col) const override {
        switch (dependency_) {
        case UnitDependency::None:
            break;
        case UnitDependency::Wavefront:
            if (col > 0) {
                CHECK(done(picture, row, col - 1).load());
            }
            if (row > 0) {
                CHECK(done(picture, row - 1, col + 1 < cols_ ? col + 1 : col).load());
            }
            break;
        case UnitDependency::TwoPass:
            if (col == 1) {
                CHECK(done(picture, row, 0).load());
                if (row > 0) {
                    CHECK(done(picture, row - 1, 0).load());
                }
            }
            break;
        }
        CHECK(!done(picture, row, col).exchange(true));
        units_.fetch_add(1);
    }

    void finish(PictureControl& picture) const override {
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < cols_; ++col) {
                CHECK(done(picture, row, col).exchange(false));
            }
        }
        finishes_.fetch_add(1);
    }

    [[nodiscard]] int units() const {
        return units_.load();
    }

    [[nodiscard]] int finishes() const {
        return finishes_.load();
    }

  private:
    [[nodiscard]] std::atomic<bool>& done(PictureControl const& picture, int row, int col) const {
        auto const stride = static_cast<size_t>(cols_);
        return done_
            [(((static_cast<size_t>(picture.slot) * rows) + static_cast<size_t>(row)) * stride)
             + static_cast<size_t>(col)];
    }

    UnitDependency dependency_;
    int cols_;
    mutable std::vector<std::atomic<bool>> done_;
    mutable std::atomic<int> units_ = 0;
    mutable std::atomic<int> finishes_ = 0;
};

// Records the order pictures arrive in, and when the graph called `wake` and `flush`.
class Sink final : public OrderedStage {
  public:
    [[nodiscard]] StageOrder order() const override {
        return StageOrder::Display;
    }

    void process(PicturePtr picture, Emitter& /*out*/) override {
        CHECK(!flushed.load());
        seen.push_back(picture->display_order);
    }

    void wake(Emitter& /*out*/) override {
        wakes.fetch_add(1);
        wakes.notify_all();
    }

    void flush(Emitter& /*out*/) override {
        CHECK(!flushed.exchange(true));
        flushed.notify_all();
    }

    // Written by the one task that runs this stage; read after `flushed`.
    std::vector<int64_t> seen;
    std::atomic<int> wakes = 0;
    std::atomic<bool> flushed = false;
};

void run(int threads, int picture_count) {
    auto const sequence =
        SequenceControl::create({.width = 64, .height = 64, .thread_count = threads});
    CHECK(sequence.has_value());
    auto pools = EncoderPools::create(*sequence);
    CHECK(pools.has_value());
    size_t const capacity = sequence->picture_count;

    TaskPool tasks(threads);
    Pipeline pipeline(tasks, capacity);
    for (size_t stage = 0; stage + 1 < nyav2::stage_count; ++stage) {
        pipeline.set_stage(static_cast<StageId>(stage), std::make_unique<PassThrough>());
    }
    auto wavefront = std::make_unique<Dependencies>(capacity, UnitDependency::Wavefront, cols);
    Dependencies const& wavefront_ref = *wavefront;
    auto two_pass = std::make_unique<Dependencies>(capacity, UnitDependency::TwoPass, 2);
    Dependencies const& two_pass_ref = *two_pass;
    auto sink = std::make_unique<Sink>();
    Sink& sink_ref = *sink;
    pipeline.set_stage(StageId::PictureAnalysis, std::make_unique<Scramble>(picture_count));
    pipeline.set_stage(StageId::EncDec, std::move(wavefront));
    pipeline.set_stage(StageId::Deblock, std::move(two_pass));
    pipeline.set_stage(StageId::Packetization, std::move(sink));

    // `wake` reaches the stage even when no picture is on its way.
    pipeline.wake(StageId::Packetization);
    for (int wakes = sink_ref.wakes.load(); wakes == 0; wakes = sink_ref.wakes.load()) {
        sink_ref.wakes.wait(wakes);
    }

    for (int i = 0; i < picture_count; ++i) {
        PicturePtr picture = (*pools)->pictures.acquire();
        picture->display_order = i;
        pipeline.push(std::move(picture));
    }
    pipeline.end_of_stream(picture_count);
    sink_ref.flushed.wait(false);
    tasks.shutdown();

    // In order, each picture once, whatever order the parallel stages finished them in.
    CHECK(std::cmp_equal(sink_ref.seen.size(), picture_count));
    for (size_t i = 0; i < sink_ref.seen.size(); ++i) {
        CHECK(std::cmp_equal(sink_ref.seen[i], i));
    }
    CHECK(wavefront_ref.units() == picture_count * rows * cols);
    CHECK(wavefront_ref.finishes() == picture_count);
    CHECK(two_pass_ref.units() == picture_count * rows * 2);
    CHECK(two_pass_ref.finishes() == picture_count);
    // Every picture went back to its pool.
    CHECK((*pools)->pictures.free_count() == capacity);
}

} // namespace

int main() {
    for (int const threads : {1, 2, 3, 8}) {
        run(threads, 40);
    }
    // An empty stream still flushes.
    run(2, 0);
    return check_result();
}
