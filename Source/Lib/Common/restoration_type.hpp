#pragma once

#include <cstdint>

namespace nyav2 {

// FrameRestorationType and LrType (AV2 spec 6.17.7.7), with the values of RESTORE_*. A
// restoration unit is never Switchable.
enum class RestorationType : uint8_t {
    None = 0,
    PcWiener = 1,
    WienerNonsep = 2,
    Switchable = 3,
};

} // namespace nyav2
