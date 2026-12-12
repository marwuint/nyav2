#pragma once

#include "Codec/picture_control.hpp"
#include "Runtime/object_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace nyav2 {

using PicturePtr = PoolPtr<PictureControl>;

// Pipeline order; a picture visits each stage once. The scheduler groups the picture manager
// through encode-decode at one priority.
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

// State spans pictures: one thread at a time, in display or decode order, so thread count does
// not change the output. `process` may keep the picture, emit several, or emit none.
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

    // Runs after `Pipeline::wake` named this stage. Only a stage that waits for something other
    // than pictures needs it.
    virtual void wake(Emitter& out);

    // Runs once, after the last picture of the stream was processed.
    virtual void flush(Emitter& out);
};

enum class UnitDependency : uint8_t {
    None,
    // Unit (row, col) needs (row, col - 1) and (row - 1, col + 1).
    Wavefront,
    // Unit (row, 0) is independent; unit (row, 1) needs (row, 0) and (row - 1, 0), as
    // deblocking's horizontal edges need the vertical edges of their row and of the row above.
    TwoPass,
};

struct WorkShape {
    int rows = 1;
    int cols = 1;
    UnitDependency dependency = UnitDependency::None;
};

// No state of its own: any number of pictures and units run at once, and units of one picture
// must write disjoint data. `finish` runs alone, after the last unit.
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
