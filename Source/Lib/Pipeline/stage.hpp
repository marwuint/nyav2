#pragma once

#include "Codec/picture_control.hpp"
#include "Runtime/object_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace nyav2 {

using PicturePtr = PoolPtr<PictureControl>;

// The stages in pipeline order. A picture visits every stage once, in this order. The scheduler
// groups the picture manager through encode-decode at one priority.
enum class StageId : uint8_t {
    ResourceCoordination,
    PictureAnalysis,
    PictureDecision,
    MotionEstimation,
    InitialRateControl,
    SourceBasedOperations,
    PictureManager,
    RateControl,
    ModeDecisionConfiguration,
    EncDec,
    DeblockSearch,
    Deblock,
    CdefSearch,
    Cdef,
    CcsoSearch,
    Ccso,
    LoopRestorationSearch,
    LoopRestoration,
    GdfSearch,
    Gdf,
    EntropyCoding,
    Packetization,
};

inline constexpr size_t stage_count = 22;

[[nodiscard]] std::string_view stage_name(StageId stage);

// Where a stage sends a picture it is done with.
class Emitter {
  public:
    virtual void emit(PicturePtr picture) = 0;

  protected:
    ~Emitter() = default;
};

// Which picture number an ordered stage consumes in sequence.
enum class StageOrder : uint8_t {
    Display,
    Decode,
};

// A stage with state that spans pictures. The pipeline runs it on one thread at a time and
// feeds it pictures in display or decode order, whatever order they arrive in. Its output is
// therefore the same for every thread count.
//
// `process` may keep the picture and emit it later, emit several, or emit none.
class OrderedStage {
  public:
    OrderedStage() = default;
    OrderedStage(OrderedStage const&) = delete;
    OrderedStage& operator=(OrderedStage const&) = delete;
    OrderedStage(OrderedStage&&) = delete;
    OrderedStage& operator=(OrderedStage&&) = delete;
    virtual ~OrderedStage() = default;

    [[nodiscard]] virtual StageOrder order() const = 0;

    virtual void process(PicturePtr picture, Emitter& out) = 0;

    // Runs after `Pipeline::wake` named this stage. Only a stage that waits for something
    // other than pictures needs it.
    virtual void wake(Emitter& out);

    // Runs once, after the last picture of the stream was processed.
    virtual void flush(Emitter& out);
};

// How the units of a parallel stage depend on each other.
enum class UnitDependency : uint8_t {
    // Every unit is independent.
    None,
    // Unit (row, col) needs (row, col - 1) and (row - 1, col + 1), as superblocks do.
    Wavefront,
    // Two columns, a first and a second pass over each row: unit (row, 0) is independent, and
    // unit (row, 1) needs (row, 0) and (row - 1, 0), as deblocking's horizontal edges need the
    // vertical edges of their row and of the row above.
    TwoPass,
};

// A stage's work on one picture, cut into a grid of units.
struct WorkShape {
    int rows = 1;
    int cols = 1;
    UnitDependency dependency = UnitDependency::None;
};

// A stage without state of its own: what it does to a picture depends on that picture only.
// Its member functions are const, and the pipeline runs any number of pictures and any number
// of units of one picture at the same time.
//
// Units of one picture must write disjoint data. `finish` runs alone, after the last unit.
class ParallelStage {
  public:
    ParallelStage() = default;
    ParallelStage(ParallelStage const&) = delete;
    ParallelStage& operator=(ParallelStage const&) = delete;
    ParallelStage(ParallelStage&&) = delete;
    ParallelStage& operator=(ParallelStage&&) = delete;
    virtual ~ParallelStage() = default;

    [[nodiscard]] virtual WorkShape shape(PictureControl const& picture) const;

    virtual void run_unit(PictureControl& picture, int row, int col) const = 0;

    virtual void finish(PictureControl& picture) const;
};

} // namespace nyav2
