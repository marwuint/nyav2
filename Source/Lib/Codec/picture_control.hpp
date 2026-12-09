#pragma once

#include "Codec/mode_info.hpp"
#include "Codec/prediction_structure.hpp"
#include "Codec/sequence_control.hpp"
#include "Codec/speed_features.hpp"
#include "Common/block_size.hpp"
#include "Common/picture.hpp"
#include "Common/sample.hpp"
#include "Globals/contracts.hpp"
#include "Quant/quantize.hpp"
#include "Runtime/object_pool.hpp"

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
    // Parameters the in-loop filter searches choose for this superblock. Raw numbers until the
    // filter syntax is ported.
    uint8_t cdef_strength = 0;
    uint8_t ccso_mode = 0;
    uint8_t restoration_type = 0;
    uint8_t gdf_mode = 0;
    // Skeleton only: a hash of what each stage did to this superblock.
    uint64_t digest = 0;
};

// The state of a picture while it is being coded (SVT-AV1's child PictureControlSet): block
// modes, per-superblock results and, later, coefficients and entropy contexts. It is large,
// so there are few of them; the picture manager lends one to a picture when the picture
// starts, and entropy coding gives it back.
struct CodingState {
    explicit CodingState(SequenceControl const& sequence);

    void recycle();

    ModeInfoGrid mode_info;
    std::vector<SuperblockState> superblocks;
    // The coded data of each tile, in tile order (AV2 spec 5.20.1 tile data without the size).
    std::vector<std::vector<uint8_t>> tiles;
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
    // Mode decision configuration: the quantizer of `qindex`.
    QuantizerTables quantizer;

    // Entropy coding: the picture's temporal unit, OBUs ready for the output.
    std::vector<uint8_t> temporal_unit;

    // A hash of what every stage computed and wrote, which the determinism test compares.
    uint64_t digest = 0;
};

} // namespace nyav2
