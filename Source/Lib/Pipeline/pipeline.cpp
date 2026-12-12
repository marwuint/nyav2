#include "Pipeline/pipeline.hpp"

#include "Runtime/worker_trace.hpp"

#include <utility>

namespace nyav2 {

std::string_view stage_name(StageId stage) {
    constexpr std::array<std::string_view, stage_count> names{
        "resource coordination",
        "picture analysis",
        "picture decision",
        "motion estimation",
        "initial rate control",
        "source-based operations",
        "picture manager",
        "rate control",
        "mode decision configuration",
        "encode-decode",
        "deblock search",
        "deblock",
        "cdef search",
        "cdef",
        "ccso search",
        "ccso",
        "loop restoration search",
        "loop restoration",
        "gdf search",
        "gdf",
        "entropy coding",
        "packetization",
    };
    return names[static_cast<size_t>(stage)];
}

void OrderedStage::wake(Emitter& /*out*/) {}

void OrderedStage::flush(Emitter& /*out*/) {}

WorkShape ParallelStage::shape(PictureControl const& /*picture*/) const {
    return {};
}

void ParallelStage::finish(PictureControl& /*picture*/) const {}

namespace {

// Keep the manager and preparation of newly released pictures from waiting
// behind all the superblocks of an older picture. Lower layers unlock more
// pictures. Within a layer, advance the least advanced wavefront first.
[[nodiscard]] TaskPriority priority(int workers, size_t stage, int64_t order, int layer, int step) {
    // Small pools can stay busy draining older pictures first. Spreading
    // eight workers across all eight coding states touched 217 MiB more
    // at 1080p without a measurable improvement in throughput.
    if (workers <= 8) {
        return {.stage = static_cast<int32_t>(stage), .order = order};
    }
    auto const id = static_cast<StageId>(stage);
    if (id == StageId::PictureManager) {
        return {.stage = static_cast<int32_t>(StageId::EncDec), .order = -1};
    }
    if (id >= StageId::RateControl && id <= StageId::EncDec) {
        return {
            .stage = static_cast<int32_t>(StageId::EncDec),
            .step = id == StageId::EncDec ? step : -1,
            .order = layer,
        };
    }
    return {.stage = static_cast<int32_t>(stage), .order = order};
}

// Units that become ready when `unit` finishes. Wavefront: the one to its right and the one
// below and to its left; in the last column the unit below waits for it too, having no unit
// above right. TwoPass: a first pass unit releases the second pass of its row and of the row
// below.
template<typename Visit>
void for_each_dependent(WorkShape shape, int unit, Visit visit) {
    int const row = unit / shape.cols;
    int const col = unit % shape.cols;
    switch (shape.dependency) {
    case UnitDependency::None:
        return;
    case UnitDependency::Wavefront:
        if (col + 1 < shape.cols) {
            visit(unit + 1);
        }
        if (row + 1 < shape.rows) {
            if (col > 0) {
                visit(unit + shape.cols - 1);
            }
            if (col == shape.cols - 1) {
                visit(unit + shape.cols);
            }
        }
        return;
    case UnitDependency::TwoPass:
        if (col == 0) {
            visit(unit + 1);
            if (row + 1 < shape.rows) {
                visit(unit + shape.cols + 1);
            }
        }
        return;
    }
}

[[nodiscard]] uint8_t dependency_count(WorkShape shape, int unit) {
    int const row = unit / shape.cols;
    int const col = unit % shape.cols;
    switch (shape.dependency) {
    case UnitDependency::None:
        return 0;
    case UnitDependency::Wavefront:
        return static_cast<uint8_t>((col > 0 ? 1 : 0) + (row > 0 ? 1 : 0));
    case UnitDependency::TwoPass:
        if (col == 0) {
            return 0;
        }
        return static_cast<uint8_t>(row > 0 ? 2 : 1);
    }
    return 0;
}

} // namespace

class Pipeline::StageEmitter final : public Emitter {
  public:
    StageEmitter(Pipeline& pipeline, size_t stage)
        : pipeline_(pipeline)
        , stage_(stage) {}

    void emit(PicturePtr picture) override {
        NY_TRACE("emit", picture->display_order, static_cast<int64_t>(stage_));
        pipeline_.deliver(stage_ + 1, std::move(picture));
    }

  private:
    Pipeline& pipeline_;
    size_t stage_;
};

Pipeline::Pipeline(TaskPool& tasks, size_t picture_capacity)
    : tasks_(tasks)
    , jobs_(picture_capacity) {}

void Pipeline::set_stage(StageId id, std::unique_ptr<OrderedStage> stage) {
    nodes_[static_cast<size_t>(id)].ordered = std::move(stage);
}

void Pipeline::set_stage(StageId id, std::unique_ptr<ParallelStage> stage) {
    nodes_[static_cast<size_t>(id)].parallel = std::move(stage);
}

void Pipeline::push(PicturePtr picture) {
    NY_TRACE("input", picture->display_order);
    deliver(0, std::move(picture));
}

void Pipeline::end_of_stream(int64_t picture_count) {
    NY_TRACE("eos", picture_count);
    total_.store(picture_count);
    // A stage that already consumed every picture is idle and would never notice.
    for (size_t stage = 0; stage < stage_count; ++stage) {
        Node& node = nodes_[stage];
        if (node.ordered != nullptr) {
            std::scoped_lock const lock(node.mutex);
            schedule_locked(stage);
        }
    }
#ifdef NYAV2_TRACE
    worker_trace::flush();
#endif
}

void Pipeline::wake(StageId id) {
    auto const stage = static_cast<size_t>(id);
    Node& node = nodes_[stage];
    NY_ASSERT(node.ordered != nullptr);
    std::scoped_lock const lock(node.mutex);
    node.wake_requested = true;
    schedule_locked(stage);
}

void Pipeline::deliver(size_t stage, PicturePtr picture) {
    NY_ASSERT(stage < stage_count);
    Node& node = nodes_[stage];
    if (node.parallel != nullptr) {
        start_job(stage, std::move(picture));
        return;
    }
    NY_ASSERT(node.ordered != nullptr);
    int64_t const key = node.ordered->order() == StageOrder::Display ? picture->display_order
                                                                     : picture->decode_order;
    std::scoped_lock const lock(node.mutex);
    NY_ASSERT(key >= node.next_key);
    node.inbox.emplace(key, std::move(picture));
    schedule_locked(stage);
}

void Pipeline::schedule_locked(size_t stage) {
    Node& node = nodes_[stage];
    if (node.running) {
        return;
    }
    node.running = true;
    tasks_.submit(
        priority(tasks_.thread_count(), stage, node.next_key, 0, 0),
        {
            .run =
                [](
                    void* self,
                    int32_t index,
                    int32_t /*unused*/
                ) {
                    static_cast<Pipeline*>(self)->drain(static_cast<size_t>(index));
                },
            .target = this,
            .a = static_cast<int32_t>(stage),
            .b = 0,
        }
    );
}

// Runs an ordered stage until it has nothing to do. `running` keeps a second drain of the same
// stage from starting, so the stage needs no lock of its own. Stage code runs unlocked.
void Pipeline::drain(size_t stage) {
    Node& node = nodes_[stage];
    StageEmitter out(*this, stage);
    while (true) {
        std::unique_lock lock(node.mutex);
        if (auto const next = node.inbox.find(node.next_key); next != node.inbox.end()) {
            PicturePtr picture = std::move(next->second);
            node.inbox.erase(next);
            ++node.next_key;
            lock.unlock();
            NY_TRACE("begin", picture->display_order, static_cast<int64_t>(stage));
            node.ordered->process(std::move(picture), out);
            NY_TRACE("end");
        } else if (node.wake_requested) {
            node.wake_requested = false;
            lock.unlock();
            NY_TRACE("begin", -1, static_cast<int64_t>(stage), -2);
            node.ordered->wake(out);
            NY_TRACE("end");
        } else if (!node.flushed && node.next_key == total_.load()) {
            node.flushed = true;
            lock.unlock();
            NY_TRACE("begin", -1, static_cast<int64_t>(stage), -3);
            node.ordered->flush(out);
            NY_TRACE("end");
        } else {
            node.running = false;
            return;
        }
    }
}

void Pipeline::start_job(size_t stage, PicturePtr picture) {
    ParallelStage const& worker = *nodes_[stage].parallel;
    Job& job = jobs_[static_cast<size_t>(picture->slot)];
    NY_ASSERT(!job.picture);
    job.picture = std::move(picture);
    job.stage = stage;
    job.shape = worker.shape(*job.picture);
    NY_ASSERT(job.shape.rows >= 1 && job.shape.cols >= 1);
    NY_ASSERT(job.shape.dependency != UnitDependency::TwoPass || job.shape.cols == 2);
    auto const units = static_cast<size_t>(job.shape.rows) * static_cast<size_t>(job.shape.cols);
    if (units > job.pending.size()) {
        job.pending = std::vector<std::atomic<uint8_t>>(units);
    }
    for (size_t unit = 0; unit < units; ++unit) {
        job.pending[unit].store(dependency_count(job.shape, static_cast<int>(unit)));
    }
    job.finished.store(0);
    // A unit task may finish the job and move the picture on before this loop ends, so the
    // loop reads only what it copied.
    WorkShape const shape = job.shape;
    for (int unit = 0; std::cmp_less(unit, units); ++unit) {
        if (dependency_count(shape, unit) == 0) {
            submit_unit(job, unit);
        }
    }
}

void Pipeline::submit_unit(Job const& job, int unit, bool continuation) {
    PictureControl const& picture = *job.picture;
    int64_t const order = picture.decode_order >= 0 ? picture.decode_order : picture.display_order;
    int const step = (2 * (unit / job.shape.cols)) + (unit % job.shape.cols);
    tasks_.submit(
        priority(tasks_.thread_count(), job.stage, order, picture.temporal_layer, step),
        {
            .run =
                [](void* self, int32_t slot, int32_t index) {
                    auto* const pipeline = static_cast<Pipeline*>(self);
                    pipeline->run_unit(pipeline->jobs_[static_cast<size_t>(slot)], index);
                },
            .target = this,
            .a = job.picture->slot,
            .b = unit,
        },
        continuation
    );
}

void Pipeline::run_unit(Job& job, int unit) {
    ParallelStage const& worker = *nodes_[job.stage].parallel;
    NY_TRACE(
        "begin",
        job.picture->display_order,
        static_cast<int64_t>(job.stage),
        unit / job.shape.cols,
        unit % job.shape.cols
    );
    worker.run_unit(*job.picture, unit / job.shape.cols, unit % job.shape.cols);
    NY_TRACE("end");
    release_unit(job, unit);
    // After the count reaches the total, only the task that got it there may touch the job.
    int const units = job.shape.rows * job.shape.cols;
    if (job.finished.fetch_add(1) + 1 == units) {
        complete_job(job);
    }
}

void Pipeline::release_unit(Job& job, int unit) {
    for_each_dependent(job.shape, unit, [&](int dependent) {
        if (job.pending[static_cast<size_t>(dependent)].fetch_sub(1) == 1) {
            // The dependent still counts against the job, so we are
            // returning to the queue unless another worker takes it.
            submit_unit(job, dependent, true);
        }
    });
}

void Pipeline::complete_job(Job& job) {
    NY_TRACE("begin", job.picture->display_order, static_cast<int64_t>(job.stage), -2);
    nodes_[job.stage].parallel->finish(*job.picture);
    NY_TRACE("end");
    size_t const stage = job.stage;
    // The job is free for the next stage before the picture reaches it.
    PicturePtr picture = std::move(job.picture);
    deliver(stage + 1, std::move(picture));
}

} // namespace nyav2
