#pragma once

// Limits of the AV2 syntax that the headers (Bitstream) and the block syntax (Entropy) share.
// Each is defined once here, so a file may include both modules.

namespace nyav2 {

// MAX_SEGMENTS (AV2 spec, section 3).
inline constexpr int max_segments = 16;
// The most CdefStrengths, cdef_strengths_minus_1 + 1 (AV2 spec 5.18.7.10). AVM sizes its
// strength arrays with CDEF_MAX_STRENGTHS, which is 16.
inline constexpr int max_cdef_strengths = 8;

} // namespace nyav2
