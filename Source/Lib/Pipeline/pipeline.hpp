#pragma once

#include "Globals/contracts.hpp"
#include "Pipeline/stage.hpp"
#include "Runtime/task_pool.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace nyav2 {

// The stage graph: a chain of stages and the rules that move a picture along it.
//
// Nothing here blocks. A picture that reaches an ordered stage waits in that stage's inbox
// until its number is next; a picture that reaches a parallel stage becomes a set of unit
// tasks. Each step is a task on the `TaskPool`, so the number of threads decides only how many
// steps run at once, never what a step computes.
class Pipeline {
  public:
    // `picture_capacity` is the size of the pool the pictures come from.
    Pipeline(TaskPool& tasks, size_t picture_capacity);

    Pipeline(Pipeline const&) = delete;
    Pipeline& operator=(Pipeline const&) = delete;
    Pipeline(Pipeline&&) = delete;
    Pipeline& operator=(Pipeline&&) = delete;
    ~Pipeline() = default;

    // Installs a stage. Every stage must be set before the first `push`.
    void set_stage(StageId id, std::unique_ptr<OrderedStage> stage);
    void set_stage(StageId id, std::unique_ptr<ParallelStage> stage);

    // Hands a picture to the first stage. `display_order` must be set and count from 0.
    void push(PicturePtr picture) NY_PRE(static_cast<bool>(picture));

    // Declares that exactly `picture_count` pictures were pushed and no more follow.
    void end_of_stream(int64_t picture_count) NY_PRE(picture_count >= 0);

    // Asks an ordered stage to run its `wake`. Safe from any thread, any number of times.
    void wake(StageId id);

  private:
    // Per-stage state. An ordered stage uses the inbox; a parallel stage uses none of it.
    struct Node {
        std::unique_ptr<OrderedStage> ordered;
        std::unique_ptr<ParallelStage> parallel;
        std::mutex mutex;
        std::map<int64_t, PicturePtr> inbox;
        int64_t next_key = 0;
        bool running = false;
        bool wake_requested = false;
        bool flushed = false;
    };

    // The units of one picture in one parallel stage. There is one job per pool slot, because
    // a picture is in one stage at a time.
    struct Job {
        PicturePtr picture;
        size_t stage = 0;
        WorkShape shape;
        // Dependencies each unit still waits for.
        std::vector<std::atomic<uint8_t>> pending;
        std::atomic<int32_t> finished = 0;
    };

    class StageEmitter;

    void deliver(size_t stage, PicturePtr picture);
    void schedule_locked(size_t stage);
    void drain(size_t stage);
    void start_job(size_t stage, PicturePtr picture);
    void submit_unit(Job const& job, int unit, bool continuation = false);
    void run_unit(Job& job, int unit);
    void release_unit(Job& job, int unit);
    void complete_job(Job& job);

    TaskPool& tasks_;
    std::array<Node, stage_count> nodes_;
    std::vector<Job> jobs_;
    // Pictures in the stream; -1 until the end of the stream is known.
    std::atomic<int64_t> total_ = -1;
};

} // namespace nyav2
