#pragma once

#include "Globals/contracts.hpp"

#include <cstdint>

namespace nyav2 {

// Speed preset, 0 (slowest, best compression) to 13 (fastest), numbered as in SVT-AV1.
//
// Only `speed_features.cpp` and the code that parses the user's configuration may name this
// type; `lint` enforces it. Everything else reads the feature levels derived from it, so
// tuning a preset never means editing search code.
struct Preset {
    int value = 8;
};

inline constexpr int min_preset = 0;
inline constexpr int max_preset = 13;

[[nodiscard]] constexpr bool is_valid(Preset preset) {
    return preset.value >= min_preset && preset.value <= max_preset;
}

// The intra coding tools the sequence header turns on. A tool that is off here is off for
// every picture, whatever the picture features say.
struct IntraToolSet {
    bool cfl = false; // enable_cfl_intra: chroma from luma
    bool mhccp = false; // enable_mhccp: multi-hypothesis chroma from luma
    bool mrls = false; // enable_mrls: multiple reference lines for directional luma modes
    bool ist = false; // enable_intra_ist: secondary transforms of intra luma blocks

    friend constexpr bool operator==(IntraToolSet const&, IntraToolSet const&) = default;
};

// Choices that hold for the whole sequence.
struct SequenceFeatures {
    // Temporal layers of the prediction structure; the mini-GOP has 2^(levels-1) pictures.
    uint8_t hierarchical_levels = 1;
    // Pictures the encoder may look at beyond the current one, in decode order.
    uint8_t lookahead = 0;
    // Superblock width in samples: 64, 128 or 256.
    uint16_t superblock_size = 128;
    // Coding tools the sequence header turns on. A tool that is off here is off for every
    // picture, whatever the picture features say.
    bool ext_partitions = false; // enable_ext_partitions: the 3-way and 4-way partitions
    bool uneven_4way_partitions = false; // enable_uneven_4way_partitions (needs the above)
    IntraToolSet intra_tools{};
};

// What mode decision and the filter searches need to know about a picture's place in the
// prediction structure. This is the whole input of the per-picture derivation.
struct PictureTraits {
    bool is_intra = true;
    bool is_reference = true;
    uint8_t temporal_layer = 0;
};

// Feature levels of one picture. 0 turns a tool off. A higher level searches more. The
// meaning of each level belongs to the code that reads it: the pruning knobs (`intra_*`,
// `tx_*`, `*_partition_*`) are read only by the `preset` candidate policy
// (`Codec/candidate_policy.cpp`), never by the search itself.
struct PictureFeatures {
    // Extended partition types to test: 0 none, 1 adds the 3-way types, 2 adds the 4-way types.
    // Only where the sequence turns them on.
    uint8_t ext_partition_level = 0;
    // HORZ and VERT, the only way down the tree below 128x128. 0: a quadtree (a square is
    // coded whole or split by HORZ into rectangles that split into squares). From 1 a
    // rectangle may be coded whole, and the split that makes it thinner is tried 1 never, 2
    // one level below a square block, 3 two levels, 4 at every level.
    uint8_t rect_partition_level = 1;
    // 1: stop trying partitions of a block once PARTITION_NONE codes no coefficient.
    uint8_t partition_early_exit = 0;
    // Luma angle deltas: 0 none, 1 +-1 on the directional modes the source gradients favour,
    // 2 every delta of every directional mode.
    uint8_t intra_angle_delta_level = 1;
    // Drop directional luma modes whose direction carries little source gradient energy: 0 off,
    // 1 to 3 from mild to strong.
    uint8_t intra_gradient_pruning = 1;
    // Luma modes that reach the exact stage after the prediction-cost stage; 255 for all.
    uint8_t intra_luma_exact_count = 4;
    // Of those, the modes that search transform partitions and types after the plain
    // transform ranked them; 255 for all.
    uint8_t intra_luma_refine_count = 2;
    // Chroma modes: 0 DC and the luma mode, 1 adds V, H, SMOOTH and PAETH, 2 every mode.
    uint8_t intra_chroma_level = 1;
    // Chroma modes that reach the exact stage; 255 for all.
    uint8_t intra_chroma_exact_count = 2;
    // Chroma from luma, where the sequence turns it on: 0 off; 1 the derived alpha and the
    // explicit alphas within 1 of the alpha fitted to the source on each plane, 2 within 2, 3
    // every explicit alpha.
    uint8_t intra_cfl_level = 1;
    // Chroma from luma alphas that reach the exact stage after the prediction-cost stage; 255
    // for all.
    uint8_t intra_cfl_exact_count = 2;
    // Multi-hypothesis chroma from luma, where the sequence turns it on: 0 off; 1 the direction
    // of the co-located luma sample; 2 all three directions.
    uint8_t intra_mhccp_level = 1;
    // Reference lines for the best directional luma mode, where the sequence turns MRLS on: 0
    // line 0 only; 1 also line 1; 2 lines 1 to 3.
    uint8_t intra_mrl_level = 1;
    // Secondary transforms of intra luma blocks, where the sequence turns IST on: 0 none; 1 the
    // three kernels of the most probable set; 2 of the three most probable sets; 3 of every set.
    uint8_t intra_ist_level = 1;
    // Intra blocks of inter pictures (SVT-AV1's intra levels by picture type and its mode
    // decision class and candidate thresholds). The intra levels above take their own ladders
    // in inter pictures.
    // 1: the search tries a block's inter candidates before its intra modes, so the intra search
    // is bounded by the best inter cost, which also competes in its plain-transform stage.
    uint8_t intra_after_inter = 0;
    // Luma modes: 0 every mode the levels above allow; 1 DC, SMOOTH, V and H; 2 DC only.
    uint8_t intra_mode_reduction = 0;
    // The margin, in percent above the best plain-transform cost (the best inter cost among
    // them with `intra_after_inter`), beyond which a luma mode is not refined
    // (`Candidates::refine_margin`); 255 for none.
    uint8_t intra_refine_margin = 255;
    // The margin, in percent above the least prediction cost, beyond which an inter candidate
    // does not reach the exact stage (`Candidates::exact_margin`); 255 for none.
    uint8_t inter_exact_margin = 255;
    // Transform partitions: 0 none, 1 adds SPLIT, 2 adds HORZ and VERT, 3 every partition.
    uint8_t tx_partition_level = 1;
    // Primary transform types: 0 DCT_DCT only, 1 two, 2 four, 3 every type of the set.
    uint8_t tx_type_level = 1;
    // 1: stop trying transform types of a block once one codes no coefficient.
    uint8_t tx_type_early_exit = 1;
    // Of the transform types tried, those (best first by their cost with plain rounding) that
    // the trellis quantizes again; 255 for all.
    uint8_t tx_type_trellis_count = 1;
    // How the search chooses levels: 0 plain rounding, 1 the trellis with its fast options,
    // 2 with its full options (Codec/rdoq.hpp).
    uint8_t quantizer_level = 2;
    // Motion estimation ahead of mode decision (Codec/motion_estimation.hpp): 0 none (intra
    // pictures); from 1 the hierarchical search and the window search of every aligned block,
    // with the window radius `motion_search_radius` around each of the hierarchical search's
    // best `motion_search_level` centres.
    uint8_t motion_search_level = 1;
    // Half the side of the full-sample window around each motion estimation centre.
    uint8_t motion_search_radius = 8;
    // The references motion estimation searches and the inter search tries, nearest first
    // (the policy ranks them).
    uint8_t inter_reference_count = 2;
    // Vector predictors (DRL entries) the inter search tries per reference: NEARMV takes each,
    // NEWMV refines around each.
    uint8_t inter_predictor_count = 2;
    // Inter candidates that reach the exact stage (transform search on the residual) after
    // the prediction-cost stage; 255 for all.
    uint8_t inter_exact_count = 3;
    // Pairs of the ranked references the inter search tries as compounds (the plain average);
    // 0 turns reference_select off.
    uint8_t inter_compound_count = 2;
    // 1: skip_mode_present, and the search tries skip mode for each block that can code it.
    uint8_t inter_skip_mode = 1;
    // 1: use_ref_frame_mvs, the references' saved motion projected onto the frame for the
    // temporal candidates of the vector stacks.
    uint8_t inter_ref_frame_mvs = 1;
    // FrameMvPrecision: 0 one sample, 1 half, 2 quarter, 3 eighth.
    uint8_t inter_mv_precision = 2;
    uint8_t cdef_level = 1;
    uint8_t ccso_level = 1;
    uint8_t restoration_level = 1;
    uint8_t gdf_level = 1;

    friend constexpr bool operator==(PictureFeatures const&, PictureFeatures const&) = default;
};

[[nodiscard]] SequenceFeatures derive_sequence_features(Preset preset) NY_PRE(is_valid(preset));

// The levels of a tool the sequence turns off are 0; those of a tool it turns on are at least
// 1 (the user may turn on a tool the preset leaves off).
[[nodiscard]] PictureFeatures derive_picture_features(
    Preset preset,
    PictureTraits traits,
    IntraToolSet const& tools
) NY_PRE(is_valid(preset));

} // namespace nyav2
