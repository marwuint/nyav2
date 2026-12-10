#pragma once

#include "Codec/decision_log.hpp"
#include "Codec/decision_map.hpp"
#include "Codec/loop_filter.hpp"
#include "Codec/mode_info.hpp"
#include "Codec/prediction_structure.hpp"
#include "Codec/sequence_control.hpp"
#include "Codec/speed_features.hpp"
#include "Common/block_size.hpp"
#include "Common/picture.hpp"
#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/frame_context.hpp"
#include "Globals/contracts.hpp"
#include "Quant/quantize.hpp"
#include "Runtime/object_pool.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <inplace_vector>
#include <vector>

namespace nyav2 {

// A reconstructed picture as other pictures see it: an entry of the decoded picture buffer.
//
// The entry exists from the moment its picture reaches the picture manager, so later pictures
// can name it before it is coded. The picture that owns it writes the reconstruction into a
// buffer of its own and publishes the buffer here when the last in-loop filter is done. From
// then on nobody writes it.
class ReferenceEntry {
  public:
    // Hands over the finished reconstruction. Called once per use, by the owning picture.
    void publish(PoolPtr<Picture> reconstruction, uint64_t digest) NY_PRE(!ready()) NY_PRE(
        static_cast<bool>(reconstruction)
    ) {
        reconstruction_ = std::move(reconstruction);
        digest_ = digest;
        ready_.store(true, std::memory_order_release);
    }

    [[nodiscard]] bool ready() const {
        return ready_.load(std::memory_order_acquire);
    }

    [[nodiscard]] Picture const& reconstruction() const NY_PRE(ready()) {
        return *reconstruction_;
    }

    // Skeleton only: a hash of everything the owning picture's stages computed.
    [[nodiscard]] uint64_t digest() const NY_PRE(ready()) {
        return digest_;
    }

    void recycle() {
        reconstruction_.reset();
        ready_.store(false, std::memory_order_relaxed);
        display_order = -1;
    }

    int64_t display_order = -1;

  private:
    std::atomic<bool> ready_ = false;
    PoolPtr<Picture> reconstruction_;
    uint64_t digest_ = 0;
};

// Per-superblock results that later stages of the same picture read.
struct SuperblockState {
    // Mode decision, for entropy coding: the partition of every block of the superblock's
    // tree in the order `walk_partition` visits them, and the quantized coefficients of every
    // transform block in the order `for_each_tx_block` visits them, each block's coded size
    // in raster order. Capacity is reserved once, so coding a picture does not allocate.
    std::vector<PartitionType> partitions;
    std::vector<Coeff> coefficients;
    // The primary transform type of every luma transform block, in coding order; DCT_DCT for
    // a block without coefficients.
    std::vector<TxType> tx_types;
    // What mode decision measured: the cost of the chosen tree, its rate as the search
    // estimated it (with the entropy state the superblock started from), and its rate with the
    // entropy state adapting symbol by symbol, as the tile writer codes it, filter syntax
    // left out, and (when reported) its rate with the exact rate model. The tile writer adds
    // what it wrote, filter syntax included.
    RdCost cost = 0;
    Rate estimated_rate;
    Rate committed_rate;
    Rate exact_rate;
    Rate written_rate;
    // Skeleton only: a hash of what each stage did to this superblock.
    uint64_t digest = 0;
};

// Mode decision's state between superblocks of one picture (see Codec/mode_decision.cpp). Each
// value is written by the superblock that finishes it before any superblock reads it, so it
// needs no clearing between pictures.
struct DecisionContexts {
    explicit DecisionContexts(SequenceControl const& sequence);

    // The partition sizes (AboveMiSizes) and coefficient context bytes of each plane above
    // each 4x4 column, and left of each 4x4 row of each superblock row, as the tile writer
    // will see them when it reaches the next superblock.
    std::vector<BlockSize> above_sizes;
    std::array<std::vector<uint8_t>, 3> above_coefficients;
    std::vector<BlockSize> left_sizes;
    std::array<std::vector<uint8_t>, 3> left_coefficients;
    // Two entropy states per superblock row and tile column: the one the row's next
    // superblock searches with, and the one the next row starts from.
    std::vector<FrameContext> entropy;
};

// The state of a picture while it is being coded (SVT-AV1's child PictureControlSet): block
// modes, per-superblock results and, later, coefficients and entropy contexts. It is large,
// so there are few of them; the picture manager lends one to a picture when the picture
// starts, and entropy coding gives it back.
struct CodingState {
    // `cdef_frame` has the sequence's size and format, and any border.
    CodingState(SequenceControl const& sequence, Picture cdef_frame);

    void recycle();

    ModeInfoGrid mode_info;
    std::vector<SuperblockState> superblocks;
    // The coded data of each tile, in tile order (AV2 spec 5.20.1 tile data without the size).
    std::vector<std::vector<uint8_t>> tiles;
    // The in-loop filters: block facts, parameters and the buffers besides the reconstruction.
    LoopFilterState filters;
    DecisionContexts decisions;
};

// One picture on its way through the pipeline (SVT-AV1's PictureParentControlSet). Exactly one
// stage holds it at a time, and only that stage writes it.
struct PictureControl {
    PictureControl(SequenceControl const& sequence, Picture source_in, int slot_in);

    // Clears everything a previous use left behind, so reuse cannot change the output.
    void recycle();

    [[nodiscard]] bool is_intra() const {
        return type == FrameType::Key;
    }

    // Index of this object in its pool. Fixed for the object's lifetime.
    int slot;

    // Input.
    Picture source;
    int64_t display_order = -1;

    // Picture analysis: activity of each superblock.
    std::vector<uint32_t> sb_activity;
    // Motion estimation: open-loop cost of each superblock.
    std::vector<uint32_t> sb_motion;

    // Picture decision.
    int64_t decode_order = -1;
    FrameType type = FrameType::Key;
    uint8_t temporal_layer = 0;
    bool is_reference = true;
    // Slot of the decoded picture buffer this picture is stored in. -1 for none.
    int refresh_slot = -1;
    // Display order of each picture this one refers to.
    std::inplace_vector<int64_t, max_references> reference_display_orders;
    PictureFeatures features;

    // Picture manager: what the picture needs to be coded.
    PoolPtr<CodingState> coding;
    // The reconstruction while this picture writes it.
    PoolPtr<Picture> reconstruction;
    PoolRef<ReferenceEntry> reference;
    std::inplace_vector<PoolRef<ReferenceEntry const>, max_references> references;

    // Rate control.
    int qindex = 0;
    // Mode decision configuration: the quantizer and lambda of `qindex`, and the picture's
    // decision map, null for none.
    QuantizerTables quantizer;
    int64_t rdmult = 0;
    DecisionMap const* decision_map = nullptr;
    // Mode decision, per superblock, when the configuration collects them: the decision log
    // and the policy's answers. Packetization hands them to the sink.
    std::vector<std::vector<DecisionRecord>> decision_log;
    std::vector<std::vector<DecisionEntry>> recorded_answers;
    // What mode decision and the tile writer measured of each superblock, kept from the coding
    // state when a sink takes the decisions.
    std::vector<SuperblockRates> superblock_rates;

    // Entropy coding: the picture's temporal unit, OBUs ready for the output.
    std::vector<uint8_t> temporal_unit;

    // A hash of what every stage computed and wrote, which the determinism test compares.
    uint64_t digest = 0;
};

} // namespace nyav2
