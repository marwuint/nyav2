#pragma once

// Limits of the AV2 syntax that the headers (Bitstream) and the block syntax (Entropy) share.
// Each is defined once here, so a file may include both modules.

namespace nyav2 {

// MAX_SEGMENTS (AV2 spec, section 3).
inline constexpr int max_segments = 16;
// The most CdefStrengths, cdef_strengths_minus_1 + 1 (AV2 spec 5.18.7.10). AVM sizes its
// strength arrays with CDEF_MAX_STRENGTHS, which is 16.
inline constexpr int max_cdef_strengths = 8;

// MI_SIZE: samples per side of a mode info unit.
inline constexpr int mi_size = 4;
// MAX_REF_MV_STACK_SIZE.
inline constexpr int max_ref_mv_stack_size = 6;
// MAX_REF_BV_STACK_SIZE.
inline constexpr int max_ref_bv_stack_size = 4;
// Segmentation_Feature_Bits[SEG_LVL_ALT_Q].
inline constexpr int alt_q_bits = 9;
// RESTORATION_TILESIZE_MAX.
inline constexpr int restoration_tilesize_max = 512;
// CCSO_INPUT_INTERVAL: classes per neighbour.
inline constexpr int ccso_input_interval = 3;
// QUANT_TABLE_BITS.
inline constexpr int quant_table_bits = 3;
// The size of the CfL alpha alphabet.
inline constexpr int cfl_alphabet_size = 8;
// The intra secondary transform: DCT_DCT sets and 4x4 ADST_ADST sets, 8x8 ADST_ADST sets, and
// the heights of the kernels (IST_SET_SIZE, IST_REDUCED_SET_SIZE, IST_4x4_HEIGHT, IST_8x8_HEIGHT,
// IST_8x8_HEIGHT_RED).
inline constexpr int ist_set_size = 7;
inline constexpr int ist_reduced_set_size = 4;
inline constexpr int ist_4x4_height = 8;
inline constexpr int ist_8x8_height = 32;
inline constexpr int ist_8x8_height_red = 20;

} // namespace nyav2
