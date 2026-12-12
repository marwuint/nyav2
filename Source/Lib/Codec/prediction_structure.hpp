#pragma once

#include "Globals/contracts.hpp"

#include <array>
#include <cstdint>
#include <inplace_vector>
#include <optional>
#include <vector>

// The prediction structure as plain data: which pictures are keys, the order pictures are coded
// in, and for each picture its temporal layer, how it is output, the slot it refreshes and the
// pictures it refers to. Nothing here knows about bitstream syntax; `Codec/reference_manager`
// turns a plan into frame headers.

namespace nyav2 {

struct FirstPassPicture;

inline constexpr int max_hierarchical_levels = 6;
// Slots of the decoded picture buffer the encoder uses (NumRefFrames).
inline constexpr int reference_slot_count = 8;
// References one picture may name (REFS_PER_FRAME).
inline constexpr int max_references = 7;

enum class StructureKind : uint8_t {
    // Hierarchical mini-GOPs: each mini-GOP codes its last picture first, then bisects.
    RandomAccess,
    // Every picture is coded in display order and refers only to earlier pictures.
    LowDelay,
};

struct StructureConfig {
    StructureKind kind = StructureKind::RandomAccess;
    // Temporal layers, 1 to 6. A random access mini-GOP has 2^(levels - 1) pictures; with low
    // delay the layers repeat with that period. The top layer of a structure with more than one
    // layer is not a reference.
    int levels = 1;
    // Pictures from one key to the next. 0: only the first picture (and forced ones) are keys.
    int key_interval = 0;
    // Keys after the first are open loop keys: the pictures before a key that come after the
    // previous base picture are coded after the key, as its leading pictures.
    bool open_gop = false;
    // References a picture names at most, 1 to 7.
    int max_references = 4;
    // Pictures from a key to the earliest key a scene cut may place. 0: a cut always places one.
    int min_key_interval = 0;
    // The configured hierarchy is an upper bound. Motion may shorten a mini-GOP.
    bool adaptive_mini_gop = false;
};

[[nodiscard]] bool is_valid(StructureConfig const& config);

// Pictures the structure holds back at most before it can plan them: a random access mini-GOP.
[[nodiscard]] int mini_gop_size(StructureConfig const& config) NY_PRE(is_valid(config));

// What the caller asks of a picture, beyond its place in the structure.
enum class KeyRequest : uint8_t {
    None,
    // A key here, placed like a key of the interval: an open key in an open GOP.
    Forced,
    // A scene starts here. No mini-GOP reaches across the cut: the pictures before it end their
    // own. The picture is a closed key, or, within `min_key_interval` of the last key, an
    // ordinary picture of the mini-GOP the cut starts.
    SceneCut,
    // Code the picture immediately and keep the last reference across it.
    Flash,
};

enum class PictureKind : uint8_t {
    // Starts a coded video sequence: every slot holds it afterwards.
    ClosedKey,
    // A key frame later pictures in display order may not see past.
    OpenKey,
    Inter,
};

// One picture of the plan.
struct PicturePlan {
    int64_t display_order = 0;
    int64_t decode_order = 0;
    PictureKind kind = PictureKind::ClosedKey;
    // Coded after an open key it precedes in display order (a leading frame).
    bool leading = false;
    uint8_t temporal_layer = 0;
    // Some later picture refers to it, or it is a base or key picture kept for the next ones.
    bool is_reference = true;
    // Output when every picture before it in display order is (implicit_output_frame) instead
    // of when it is decoded (immediate_output_frame). Always for an open key; never for a
    // picture that is not a reference.
    bool implicit_output = false;
    // The slot the picture is stored in, -1 for none. A closed key is stored in every slot.
    int refresh_slot = -1;
    // The pictures it refers to, by display order, closest first, with the slot each is in.
    std::inplace_vector<int64_t, max_references> references;
    std::inplace_vector<uint8_t, max_references> reference_slots;

    [[nodiscard]] bool is_key() const {
        return kind != PictureKind::Inter;
    }
};

// Turns pictures in display order into plans in decode order. Each picture is planned once the
// pictures it is coded with have arrived; `finish` plans the rest.
class StructurePlanner {
  public:
    explicit StructurePlanner(StructureConfig const& config) NY_PRE(is_valid(config));

    // Display order of the last key actually placed, or -1 before the first picture.
    [[nodiscard]] int64_t last_key() const {
        return last_key_;
    }

    // The next picture in display order. The key interval counts from a key the request
    // places. Appends the pictures that can now be planned to `out`.
    void push(
        int64_t display_order,
        KeyRequest request,
        std::vector<PicturePlan>& out,
        FirstPassPicture const* analysis = nullptr
    );

    // No picture follows.
    void finish(std::vector<PicturePlan>& out);

  private:
    struct Slot {
        int64_t display_order = -1;
        // An implicit output picture that is not output yet: overwriting it would output it.
        bool awaiting_output = false;
    };

    void plan_key(int64_t display_order, bool closed, std::vector<PicturePlan>& out);
    // Codes `pending_` as the mini-GOP after `anchor_`. Without `right` the last pending picture
    // is the new base picture; with it the pictures lead the open key `right`.
    void plan_mini_gop(std::optional<int64_t> right, std::vector<PicturePlan>& out);
    void plan_low_delay(int64_t display_order, std::vector<PicturePlan>& out);
    // Fills in decode order, slots and output, then appends the picture.
    void emit(PicturePlan plan, std::vector<PicturePlan>& out);
    // A slot nothing still needs: not a reference of a picture still to be emitted, not kept
    // for later pictures, not awaiting output.
    [[nodiscard]] int free_slot() const;
    [[nodiscard]] int slot_of(int64_t display_order) const;
    [[nodiscard]] bool needed(int64_t display_order) const;
    void output_ready();

    StructureConfig config_;
    int64_t next_decode_order_ = 0;
    int64_t last_key_ = -1;
    // Display position just before the next mini-GOP. After a flash the reference
    // at its left end is older than this position.
    int64_t anchor_ = -1;
    // Pictures after `anchor_` waiting for their mini-GOP.
    std::vector<int64_t> pending_;
    int active_pictures_ = 0;
    // Reference pictures kept for later mini-GOPs, newest last: the latest base pictures, or
    // with low delay the latest reference pictures.
    std::vector<int64_t> kept_;
    // References of the pictures of the batch being emitted that are not emitted yet.
    std::vector<int64_t> batch_references_;
    // An open key whose leading pictures are coded: the next regular picture leaves only the
    // key's slot valid.
    bool open_key_pending_ = false;
    std::array<Slot, reference_slot_count> slots_{};
    // Output model: the next display order to output, and the pictures decoded ahead of it.
    int64_t next_output_ = 0;
    std::vector<int64_t> decoded_ahead_;
};

} // namespace nyav2
