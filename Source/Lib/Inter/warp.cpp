// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/warped_motion.c (av2_warped_filter, av2_ext_warped_filter)

#include "Inter/warp.hpp"

#include "Common/block_size.hpp"
#include "Common/mv.hpp"
#include "Common/sample.hpp"
#include "Globals/contracts.hpp"
#include "Inter/inter_types.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>

namespace nyav2 {

using detail::warp::clip3;
using detail::warp::Divisor;
using detail::warp::resolve_divisor;

// The spec's tables are external headers that our copy of the specification lacks; these are
// AVM's, which the oracle compares entry by entry. Every row sums to 128.
// clang-format off
std::array<std::array<int16_t, 8>, warped_filter_count> const warped_filters{{
    // [-3, -2)
    {127, 1, 0, 0, 0, 0, 0, 0},
    {126, 2, 0, 0, 0, 0, 0, 0},
    {124, 4, 0, 0, 0, 0, 0, 0},
    {122, 6, 0, 0, 0, 0, 0, 0},
    {120, 8, 0, 0, 0, 0, 0, 0},
    {118, 10, 0, 0, 0, 0, 0, 0},
    {116, 12, 0, 0, 0, 0, 0, 0},
    {114, 14, 0, 0, 0, 0, 0, 0},
    {112, 16, 0, 0, 0, 0, 0, 0},
    {110, 18, 0, 0, 0, 0, 0, 0},
    {108, 20, 0, 0, 0, 0, 0, 0},
    {106, 22, 0, 0, 0, 0, 0, 0},
    {104, 24, 0, 0, 0, 0, 0, 0},
    {102, 26, 0, 0, 0, 0, 0, 0},
    {100, 28, 0, 0, 0, 0, 0, 0},
    {98, 30, 0, 0, 0, 0, 0, 0},
    {96, 32, 0, 0, 0, 0, 0, 0},
    {94, 34, 0, 0, 0, 0, 0, 0},
    {92, 36, 0, 0, 0, 0, 0, 0},
    {90, 38, 0, 0, 0, 0, 0, 0},
    {88, 40, 0, 0, 0, 0, 0, 0},
    {86, 42, 0, 0, 0, 0, 0, 0},
    {84, 44, 0, 0, 0, 0, 0, 0},
    {82, 46, 0, 0, 0, 0, 0, 0},
    {80, 48, 0, 0, 0, 0, 0, 0},
    {78, 50, 0, 0, 0, 0, 0, 0},
    {76, 52, 0, 0, 0, 0, 0, 0},
    {74, 54, 0, 0, 0, 0, 0, 0},
    {72, 56, 0, 0, 0, 0, 0, 0},
    {70, 58, 0, 0, 0, 0, 0, 0},
    {68, 60, 0, 0, 0, 0, 0, 0},
    {66, 62, 0, 0, 0, 0, 0, 0},
    {64, 64, 0, 0, 0, 0, 0, 0},
    {62, 66, 0, 0, 0, 0, 0, 0},
    {60, 68, 0, 0, 0, 0, 0, 0},
    {58, 70, 0, 0, 0, 0, 0, 0},
    {56, 72, 0, 0, 0, 0, 0, 0},
    {54, 74, 0, 0, 0, 0, 0, 0},
    {52, 76, 0, 0, 0, 0, 0, 0},
    {50, 78, 0, 0, 0, 0, 0, 0},
    {48, 80, 0, 0, 0, 0, 0, 0},
    {46, 82, 0, 0, 0, 0, 0, 0},
    {44, 84, 0, 0, 0, 0, 0, 0},
    {42, 86, 0, 0, 0, 0, 0, 0},
    {40, 88, 0, 0, 0, 0, 0, 0},
    {38, 90, 0, 0, 0, 0, 0, 0},
    {36, 92, 0, 0, 0, 0, 0, 0},
    {34, 94, 0, 0, 0, 0, 0, 0},
    {32, 96, 0, 0, 0, 0, 0, 0},
    {30, 98, 0, 0, 0, 0, 0, 0},
    {28, 100, 0, 0, 0, 0, 0, 0},
    {26, 102, 0, 0, 0, 0, 0, 0},
    {24, 104, 0, 0, 0, 0, 0, 0},
    {22, 106, 0, 0, 0, 0, 0, 0},
    {20, 108, 0, 0, 0, 0, 0, 0},
    {18, 110, 0, 0, 0, 0, 0, 0},
    {16, 112, 0, 0, 0, 0, 0, 0},
    {14, 114, 0, 0, 0, 0, 0, 0},
    {12, 116, 0, 0, 0, 0, 0, 0},
    {10, 118, 0, 0, 0, 0, 0, 0},
    {8, 120, 0, 0, 0, 0, 0, 0},
    {6, 122, 0, 0, 0, 0, 0, 0},
    {4, 124, 0, 0, 0, 0, 0, 0},
    {2, 126, 0, 0, 0, 0, 0, 0},
    // [-2, -1)
    {0, 127, 1, 0, 0, 0, 0, 0},
    {-1, 127, 2, 0, 0, 0, 0, 0},
    {-2, 127, 4, -1, 0, 0, 0, 0},
    {-3, 126, 6, -1, 0, 0, 0, 0},
    {-3, 125, 8, -2, 0, 0, 0, 0},
    {-4, 124, 11, -3, 0, 0, 0, 0},
    {-5, 123, 13, -3, 0, 0, 0, 0},
    {-5, 121, 15, -3, 0, 0, 0, 0},
    {-6, 120, 18, -4, 0, 0, 0, 0},
    {-7, 119, 20, -4, 0, 0, 0, 0},
    {-7, 118, 22, -5, 0, 0, 0, 0},
    {-8, 116, 25, -5, 0, 0, 0, 0},
    {-8, 115, 27, -6, 0, 0, 0, 0},
    {-9, 113, 30, -6, 0, 0, 0, 0},
    {-9, 112, 32, -7, 0, 0, 0, 0},
    {-9, 110, 34, -7, 0, 0, 0, 0},
    {-10, 108, 37, -7, 0, 0, 0, 0},
    {-10, 107, 39, -8, 0, 0, 0, 0},
    {-10, 105, 41, -8, 0, 0, 0, 0},
    {-11, 103, 44, -8, 0, 0, 0, 0},
    {-11, 101, 47, -9, 0, 0, 0, 0},
    {-11, 99, 49, -9, 0, 0, 0, 0},
    {-11, 97, 51, -9, 0, 0, 0, 0},
    {-11, 95, 54, -10, 0, 0, 0, 0},
    {-11, 93, 56, -10, 0, 0, 0, 0},
    {-12, 91, 59, -10, 0, 0, 0, 0},
    {-12, 89, 61, -10, 0, 0, 0, 0},
    {-12, 87, 64, -11, 0, 0, 0, 0},
    {-12, 85, 66, -11, 0, 0, 0, 0},
    {-12, 82, 69, -11, 0, 0, 0, 0},
    {-12, 80, 71, -11, 0, 0, 0, 0},
    {-12, 78, 73, -11, 0, 0, 0, 0},
    {-11, 75, 75, -11, 0, 0, 0, 0},
    {-11, 73, 78, -12, 0, 0, 0, 0},
    {-11, 71, 80, -12, 0, 0, 0, 0},
    {-11, 69, 82, -12, 0, 0, 0, 0},
    {-11, 66, 85, -12, 0, 0, 0, 0},
    {-11, 64, 87, -12, 0, 0, 0, 0},
    {-10, 61, 89, -12, 0, 0, 0, 0},
    {-10, 59, 91, -12, 0, 0, 0, 0},
    {-10, 56, 93, -11, 0, 0, 0, 0},
    {-10, 54, 95, -11, 0, 0, 0, 0},
    {-9, 51, 97, -11, 0, 0, 0, 0},
    {-9, 49, 99, -11, 0, 0, 0, 0},
    {-9, 47, 101, -11, 0, 0, 0, 0},
    {-8, 44, 103, -11, 0, 0, 0, 0},
    {-8, 41, 105, -10, 0, 0, 0, 0},
    {-8, 39, 107, -10, 0, 0, 0, 0},
    {-7, 37, 108, -10, 0, 0, 0, 0},
    {-7, 34, 110, -9, 0, 0, 0, 0},
    {-7, 32, 112, -9, 0, 0, 0, 0},
    {-6, 30, 113, -9, 0, 0, 0, 0},
    {-6, 27, 115, -8, 0, 0, 0, 0},
    {-5, 25, 116, -8, 0, 0, 0, 0},
    {-5, 22, 118, -7, 0, 0, 0, 0},
    {-4, 20, 119, -7, 0, 0, 0, 0},
    {-4, 18, 120, -6, 0, 0, 0, 0},
    {-3, 15, 121, -5, 0, 0, 0, 0},
    {-3, 13, 123, -5, 0, 0, 0, 0},
    {-3, 11, 124, -4, 0, 0, 0, 0},
    {-2, 8, 125, -3, 0, 0, 0, 0},
    {-1, 6, 126, -3, 0, 0, 0, 0},
    {-1, 4, 127, -2, 0, 0, 0, 0},
    {0, 2, 127, -1, 0, 0, 0, 0},
    // [-1, 0)
    {0, 0, 127, 1, 0, 0, 0, 0},
    {0, -1, 127, 2, 0, 0, 0, 0},
    {1, -3, 127, 4, -1, 0, 0, 0},
    {1, -4, 126, 6, -2, 1, 0, 0},
    {1, -5, 126, 8, -3, 1, 0, 0},
    {1, -6, 125, 11, -4, 1, 0, 0},
    {1, -7, 124, 13, -4, 1, 0, 0},
    {2, -8, 123, 15, -5, 1, 0, 0},
    {2, -9, 122, 18, -6, 1, 0, 0},
    {2, -10, 121, 20, -6, 1, 0, 0},
    {2, -11, 120, 22, -7, 2, 0, 0},
    {2, -12, 119, 25, -8, 2, 0, 0},
    {3, -13, 117, 27, -8, 2, 0, 0},
    {3, -13, 116, 29, -9, 2, 0, 0},
    {3, -14, 114, 32, -10, 3, 0, 0},
    {3, -15, 113, 35, -10, 2, 0, 0},
    {3, -15, 111, 37, -11, 3, 0, 0},
    {3, -16, 109, 40, -11, 3, 0, 0},
    {3, -16, 108, 42, -12, 3, 0, 0},
    {4, -17, 106, 45, -13, 3, 0, 0},
    {4, -17, 104, 47, -13, 3, 0, 0},
    {4, -17, 102, 50, -14, 3, 0, 0},
    {4, -17, 100, 52, -14, 3, 0, 0},
    {4, -18, 98, 55, -15, 4, 0, 0},
    {4, -18, 96, 58, -15, 3, 0, 0},
    {4, -18, 94, 60, -16, 4, 0, 0},
    {4, -18, 91, 63, -16, 4, 0, 0},
    {4, -18, 89, 65, -16, 4, 0, 0},
    {4, -18, 87, 68, -17, 4, 0, 0},
    {4, -18, 85, 70, -17, 4, 0, 0},
    {4, -18, 82, 73, -17, 4, 0, 0},
    {4, -18, 80, 75, -17, 4, 0, 0},
    {4, -18, 78, 78, -18, 4, 0, 0},
    {4, -17, 75, 80, -18, 4, 0, 0},
    {4, -17, 73, 82, -18, 4, 0, 0},
    {4, -17, 70, 85, -18, 4, 0, 0},
    {4, -17, 68, 87, -18, 4, 0, 0},
    {4, -16, 65, 89, -18, 4, 0, 0},
    {4, -16, 63, 91, -18, 4, 0, 0},
    {4, -16, 60, 94, -18, 4, 0, 0},
    {3, -15, 58, 96, -18, 4, 0, 0},
    {4, -15, 55, 98, -18, 4, 0, 0},
    {3, -14, 52, 100, -17, 4, 0, 0},
    {3, -14, 50, 102, -17, 4, 0, 0},
    {3, -13, 47, 104, -17, 4, 0, 0},
    {3, -13, 45, 106, -17, 4, 0, 0},
    {3, -12, 42, 108, -16, 3, 0, 0},
    {3, -11, 40, 109, -16, 3, 0, 0},
    {3, -11, 37, 111, -15, 3, 0, 0},
    {2, -10, 35, 113, -15, 3, 0, 0},
    {3, -10, 32, 114, -14, 3, 0, 0},
    {2, -9, 29, 116, -13, 3, 0, 0},
    {2, -8, 27, 117, -13, 3, 0, 0},
    {2, -8, 25, 119, -12, 2, 0, 0},
    {2, -7, 22, 120, -11, 2, 0, 0},
    {1, -6, 20, 121, -10, 2, 0, 0},
    {1, -6, 18, 122, -9, 2, 0, 0},
    {1, -5, 15, 123, -8, 2, 0, 0},
    {1, -4, 13, 124, -7, 1, 0, 0},
    {1, -4, 11, 125, -6, 1, 0, 0},
    {1, -3, 8, 126, -5, 1, 0, 0},
    {1, -2, 6, 126, -4, 1, 0, 0},
    {0, -1, 4, 127, -3, 1, 0, 0},
    {0, 0, 2, 127, -1, 0, 0, 0},
    // [0, 1)
    {0, 0, 0, 127, 1, 0, 0, 0},
    {0, 0, -1, 127, 2, 0, 0, 0},
    {0, 1, -3, 127, 4, -2, 1, 0},
    {0, 1, -5, 127, 6, -2, 1, 0},
    {0, 2, -6, 126, 8, -3, 1, 0},
    {-1, 2, -7, 126, 11, -4, 2, -1},
    {-1, 3, -8, 125, 13, -5, 2, -1},
    {-1, 3, -10, 124, 16, -6, 3, -1},
    {-1, 4, -11, 123, 18, -7, 3, -1},
    {-1, 4, -12, 122, 20, -7, 3, -1},
    {-1, 4, -13, 121, 23, -8, 3, -1},
    {-2, 5, -14, 120, 25, -9, 4, -1},
    {-1, 5, -15, 119, 27, -10, 4, -1},
    {-1, 5, -16, 118, 30, -11, 4, -1},
    {-2, 6, -17, 116, 33, -12, 5, -1},
    {-2, 6, -17, 114, 35, -12, 5, -1},
    {-2, 6, -18, 113, 38, -13, 5, -1},
    {-2, 7, -19, 111, 41, -14, 6, -2},
    {-2, 7, -19, 110, 43, -15, 6, -2},
    {-2, 7, -20, 108, 46, -15, 6, -2},
    {-2, 7, -20, 106, 49, -16, 6, -2},
    {-2, 7, -21, 104, 51, -16, 7, -2},
    {-2, 7, -21, 102, 54, -17, 7, -2},
    {-2, 8, -21, 100, 56, -18, 7, -2},
    {-2, 8, -22, 98, 59, -18, 7, -2},
    {-2, 8, -22, 96, 62, -19, 7, -2},
    {-2, 8, -22, 94, 64, -19, 7, -2},
    {-2, 8, -22, 91, 67, -20, 8, -2},
    {-2, 8, -22, 89, 69, -20, 8, -2},
    {-2, 8, -22, 87, 72, -21, 8, -2},
    {-2, 8, -21, 84, 74, -21, 8, -2},
    {-2, 8, -22, 82, 77, -21, 8, -2},
    {-2, 8, -21, 79, 79, -21, 8, -2},
    {-2, 8, -21, 77, 82, -22, 8, -2},
    {-2, 8, -21, 74, 84, -21, 8, -2},
    {-2, 8, -21, 72, 87, -22, 8, -2},
    {-2, 8, -20, 69, 89, -22, 8, -2},
    {-2, 8, -20, 67, 91, -22, 8, -2},
    {-2, 7, -19, 64, 94, -22, 8, -2},
    {-2, 7, -19, 62, 96, -22, 8, -2},
    {-2, 7, -18, 59, 98, -22, 8, -2},
    {-2, 7, -18, 56, 100, -21, 8, -2},
    {-2, 7, -17, 54, 102, -21, 7, -2},
    {-2, 7, -16, 51, 104, -21, 7, -2},
    {-2, 6, -16, 49, 106, -20, 7, -2},
    {-2, 6, -15, 46, 108, -20, 7, -2},
    {-2, 6, -15, 43, 110, -19, 7, -2},
    {-2, 6, -14, 41, 111, -19, 7, -2},
    {-1, 5, -13, 38, 113, -18, 6, -2},
    {-1, 5, -12, 35, 114, -17, 6, -2},
    {-1, 5, -12, 33, 116, -17, 6, -2},
    {-1, 4, -11, 30, 118, -16, 5, -1},
    {-1, 4, -10, 27, 119, -15, 5, -1},
    {-1, 4, -9, 25, 120, -14, 5, -2},
    {-1, 3, -8, 23, 121, -13, 4, -1},
    {-1, 3, -7, 20, 122, -12, 4, -1},
    {-1, 3, -7, 18, 123, -11, 4, -1},
    {-1, 3, -6, 16, 124, -10, 3, -1},
    {-1, 2, -5, 13, 125, -8, 3, -1},
    {-1, 2, -4, 11, 126, -7, 2, -1},
    {0, 1, -3, 8, 126, -6, 2, 0},
    {0, 1, -2, 6, 127, -5, 1, 0},
    {0, 1, -2, 4, 127, -3, 1, 0},
    {0, 0, 0, 2, 127, -1, 0, 0},
    // [1, 2)
    {0, 0, 0, 1, 127, 0, 0, 0},
    {0, 0, 0, -1, 127, 2, 0, 0},
    {0, 0, 1, -3, 127, 4, -1, 0},
    {0, 0, 1, -4, 126, 6, -2, 1},
    {0, 0, 1, -5, 126, 8, -3, 1},
    {0, 0, 1, -6, 125, 11, -4, 1},
    {0, 0, 1, -7, 124, 13, -4, 1},
    {0, 0, 2, -8, 123, 15, -5, 1},
    {0, 0, 2, -9, 122, 18, -6, 1},
    {0, 0, 2, -10, 121, 20, -6, 1},
    {0, 0, 2, -11, 120, 22, -7, 2},
    {0, 0, 2, -12, 119, 25, -8, 2},
    {0, 0, 3, -13, 117, 27, -8, 2},
    {0, 0, 3, -13, 116, 29, -9, 2},
    {0, 0, 3, -14, 114, 32, -10, 3},
    {0, 0, 3, -15, 113, 35, -10, 2},
    {0, 0, 3, -15, 111, 37, -11, 3},
    {0, 0, 3, -16, 109, 40, -11, 3},
    {0, 0, 3, -16, 108, 42, -12, 3},
    {0, 0, 4, -17, 106, 45, -13, 3},
    {0, 0, 4, -17, 104, 47, -13, 3},
    {0, 0, 4, -17, 102, 50, -14, 3},
    {0, 0, 4, -17, 100, 52, -14, 3},
    {0, 0, 4, -18, 98, 55, -15, 4},
    {0, 0, 4, -18, 96, 58, -15, 3},
    {0, 0, 4, -18, 94, 60, -16, 4},
    {0, 0, 4, -18, 91, 63, -16, 4},
    {0, 0, 4, -18, 89, 65, -16, 4},
    {0, 0, 4, -18, 87, 68, -17, 4},
    {0, 0, 4, -18, 85, 70, -17, 4},
    {0, 0, 4, -18, 82, 73, -17, 4},
    {0, 0, 4, -18, 80, 75, -17, 4},
    {0, 0, 4, -18, 78, 78, -18, 4},
    {0, 0, 4, -17, 75, 80, -18, 4},
    {0, 0, 4, -17, 73, 82, -18, 4},
    {0, 0, 4, -17, 70, 85, -18, 4},
    {0, 0, 4, -17, 68, 87, -18, 4},
    {0, 0, 4, -16, 65, 89, -18, 4},
    {0, 0, 4, -16, 63, 91, -18, 4},
    {0, 0, 4, -16, 60, 94, -18, 4},
    {0, 0, 3, -15, 58, 96, -18, 4},
    {0, 0, 4, -15, 55, 98, -18, 4},
    {0, 0, 3, -14, 52, 100, -17, 4},
    {0, 0, 3, -14, 50, 102, -17, 4},
    {0, 0, 3, -13, 47, 104, -17, 4},
    {0, 0, 3, -13, 45, 106, -17, 4},
    {0, 0, 3, -12, 42, 108, -16, 3},
    {0, 0, 3, -11, 40, 109, -16, 3},
    {0, 0, 3, -11, 37, 111, -15, 3},
    {0, 0, 2, -10, 35, 113, -15, 3},
    {0, 0, 3, -10, 32, 114, -14, 3},
    {0, 0, 2, -9, 29, 116, -13, 3},
    {0, 0, 2, -8, 27, 117, -13, 3},
    {0, 0, 2, -8, 25, 119, -12, 2},
    {0, 0, 2, -7, 22, 120, -11, 2},
    {0, 0, 1, -6, 20, 121, -10, 2},
    {0, 0, 1, -6, 18, 122, -9, 2},
    {0, 0, 1, -5, 15, 123, -8, 2},
    {0, 0, 1, -4, 13, 124, -7, 1},
    {0, 0, 1, -4, 11, 125, -6, 1},
    {0, 0, 1, -3, 8, 126, -5, 1},
    {0, 0, 1, -2, 6, 126, -4, 1},
    {0, 0, 0, -1, 4, 127, -3, 1},
    {0, 0, 0, 0, 2, 127, -1, 0},
    // [2, 3)
    {0, 0, 0, 0, 0, 127, 1, 0},
    {0, 0, 0, 0, -1, 127, 2, 0},
    {0, 0, 0, 0, -2, 127, 4, -1},
    {0, 0, 0, 0, -3, 126, 6, -1},
    {0, 0, 0, 0, -3, 125, 8, -2},
    {0, 0, 0, 0, -4, 124, 11, -3},
    {0, 0, 0, 0, -5, 123, 13, -3},
    {0, 0, 0, 0, -5, 121, 15, -3},
    {0, 0, 0, 0, -6, 120, 18, -4},
    {0, 0, 0, 0, -7, 119, 20, -4},
    {0, 0, 0, 0, -7, 118, 22, -5},
    {0, 0, 0, 0, -8, 116, 25, -5},
    {0, 0, 0, 0, -8, 115, 27, -6},
    {0, 0, 0, 0, -9, 113, 30, -6},
    {0, 0, 0, 0, -9, 112, 32, -7},
    {0, 0, 0, 0, -9, 110, 34, -7},
    {0, 0, 0, 0, -10, 108, 37, -7},
    {0, 0, 0, 0, -10, 107, 39, -8},
    {0, 0, 0, 0, -10, 105, 41, -8},
    {0, 0, 0, 0, -11, 103, 44, -8},
    {0, 0, 0, 0, -11, 101, 47, -9},
    {0, 0, 0, 0, -11, 99, 49, -9},
    {0, 0, 0, 0, -11, 97, 51, -9},
    {0, 0, 0, 0, -11, 95, 54, -10},
    {0, 0, 0, 0, -11, 93, 56, -10},
    {0, 0, 0, 0, -12, 91, 59, -10},
    {0, 0, 0, 0, -12, 89, 61, -10},
    {0, 0, 0, 0, -12, 87, 64, -11},
    {0, 0, 0, 0, -12, 85, 66, -11},
    {0, 0, 0, 0, -12, 82, 69, -11},
    {0, 0, 0, 0, -12, 80, 71, -11},
    {0, 0, 0, 0, -12, 78, 73, -11},
    {0, 0, 0, 0, -11, 75, 75, -11},
    {0, 0, 0, 0, -11, 73, 78, -12},
    {0, 0, 0, 0, -11, 71, 80, -12},
    {0, 0, 0, 0, -11, 69, 82, -12},
    {0, 0, 0, 0, -11, 66, 85, -12},
    {0, 0, 0, 0, -11, 64, 87, -12},
    {0, 0, 0, 0, -10, 61, 89, -12},
    {0, 0, 0, 0, -10, 59, 91, -12},
    {0, 0, 0, 0, -10, 56, 93, -11},
    {0, 0, 0, 0, -10, 54, 95, -11},
    {0, 0, 0, 0, -9, 51, 97, -11},
    {0, 0, 0, 0, -9, 49, 99, -11},
    {0, 0, 0, 0, -9, 47, 101, -11},
    {0, 0, 0, 0, -8, 44, 103, -11},
    {0, 0, 0, 0, -8, 41, 105, -10},
    {0, 0, 0, 0, -8, 39, 107, -10},
    {0, 0, 0, 0, -7, 37, 108, -10},
    {0, 0, 0, 0, -7, 34, 110, -9},
    {0, 0, 0, 0, -7, 32, 112, -9},
    {0, 0, 0, 0, -6, 30, 113, -9},
    {0, 0, 0, 0, -6, 27, 115, -8},
    {0, 0, 0, 0, -5, 25, 116, -8},
    {0, 0, 0, 0, -5, 22, 118, -7},
    {0, 0, 0, 0, -4, 20, 119, -7},
    {0, 0, 0, 0, -4, 18, 120, -6},
    {0, 0, 0, 0, -3, 15, 121, -5},
    {0, 0, 0, 0, -3, 13, 123, -5},
    {0, 0, 0, 0, -3, 11, 124, -4},
    {0, 0, 0, 0, -2, 8, 125, -3},
    {0, 0, 0, 0, -1, 6, 126, -3},
    {0, 0, 0, 0, -1, 4, 127, -2},
    {0, 0, 0, 0, 0, 2, 127, -1},
    // [3, 4)
    {0, 0, 0, 0, 0, 0, 127, 1},
    {0, 0, 0, 0, 0, 0, 126, 2},
    {0, 0, 0, 0, 0, 0, 124, 4},
    {0, 0, 0, 0, 0, 0, 122, 6},
    {0, 0, 0, 0, 0, 0, 120, 8},
    {0, 0, 0, 0, 0, 0, 118, 10},
    {0, 0, 0, 0, 0, 0, 116, 12},
    {0, 0, 0, 0, 0, 0, 114, 14},
    {0, 0, 0, 0, 0, 0, 112, 16},
    {0, 0, 0, 0, 0, 0, 110, 18},
    {0, 0, 0, 0, 0, 0, 108, 20},
    {0, 0, 0, 0, 0, 0, 106, 22},
    {0, 0, 0, 0, 0, 0, 104, 24},
    {0, 0, 0, 0, 0, 0, 102, 26},
    {0, 0, 0, 0, 0, 0, 100, 28},
    {0, 0, 0, 0, 0, 0, 98, 30},
    {0, 0, 0, 0, 0, 0, 96, 32},
    {0, 0, 0, 0, 0, 0, 94, 34},
    {0, 0, 0, 0, 0, 0, 92, 36},
    {0, 0, 0, 0, 0, 0, 90, 38},
    {0, 0, 0, 0, 0, 0, 88, 40},
    {0, 0, 0, 0, 0, 0, 86, 42},
    {0, 0, 0, 0, 0, 0, 84, 44},
    {0, 0, 0, 0, 0, 0, 82, 46},
    {0, 0, 0, 0, 0, 0, 80, 48},
    {0, 0, 0, 0, 0, 0, 78, 50},
    {0, 0, 0, 0, 0, 0, 76, 52},
    {0, 0, 0, 0, 0, 0, 74, 54},
    {0, 0, 0, 0, 0, 0, 72, 56},
    {0, 0, 0, 0, 0, 0, 70, 58},
    {0, 0, 0, 0, 0, 0, 68, 60},
    {0, 0, 0, 0, 0, 0, 66, 62},
    {0, 0, 0, 0, 0, 0, 64, 64},
    {0, 0, 0, 0, 0, 0, 62, 66},
    {0, 0, 0, 0, 0, 0, 60, 68},
    {0, 0, 0, 0, 0, 0, 58, 70},
    {0, 0, 0, 0, 0, 0, 56, 72},
    {0, 0, 0, 0, 0, 0, 54, 74},
    {0, 0, 0, 0, 0, 0, 52, 76},
    {0, 0, 0, 0, 0, 0, 50, 78},
    {0, 0, 0, 0, 0, 0, 48, 80},
    {0, 0, 0, 0, 0, 0, 46, 82},
    {0, 0, 0, 0, 0, 0, 44, 84},
    {0, 0, 0, 0, 0, 0, 42, 86},
    {0, 0, 0, 0, 0, 0, 40, 88},
    {0, 0, 0, 0, 0, 0, 38, 90},
    {0, 0, 0, 0, 0, 0, 36, 92},
    {0, 0, 0, 0, 0, 0, 34, 94},
    {0, 0, 0, 0, 0, 0, 32, 96},
    {0, 0, 0, 0, 0, 0, 30, 98},
    {0, 0, 0, 0, 0, 0, 28, 100},
    {0, 0, 0, 0, 0, 0, 26, 102},
    {0, 0, 0, 0, 0, 0, 24, 104},
    {0, 0, 0, 0, 0, 0, 22, 106},
    {0, 0, 0, 0, 0, 0, 20, 108},
    {0, 0, 0, 0, 0, 0, 18, 110},
    {0, 0, 0, 0, 0, 0, 16, 112},
    {0, 0, 0, 0, 0, 0, 14, 114},
    {0, 0, 0, 0, 0, 0, 12, 116},
    {0, 0, 0, 0, 0, 0, 10, 118},
    {0, 0, 0, 0, 0, 0, 8, 120},
    {0, 0, 0, 0, 0, 0, 6, 122},
    {0, 0, 0, 0, 0, 0, 4, 124},
    {0, 0, 0, 0, 0, 0, 2, 126},
    // dummy (replicate row index 447)
    {0, 0, 0, 0, 0, 0, 2, 126},
},};

std::array<std::array<int16_t, ext_warp_taps>, ext_warped_filter_count> const ext_warped_filters{{
    {0, 0, 128, 0, 0, 0},
    {0, -1, 127, 2, 0, 0},
    {0, -2, 127, 4, -1, 0},
    {0, -3, 126, 6, -1, 0},
    {1, -4, 125, 8, -2, 0},
    {1, -5, 124, 11, -3, 0},
    {1, -6, 123, 13, -3, 0},
    {1, -6, 122, 15, -4, 0},
    {1, -7, 120, 17, -4, 1},
    {1, -8, 119, 20, -5, 1},
    {1, -9, 118, 22, -5, 1},
    {1, -9, 117, 24, -6, 1},
    {1, -10, 115, 27, -6, 1},
    {1, -10, 114, 29, -7, 1},
    {1, -11, 112, 32, -7, 1},
    {1, -11, 111, 34, -8, 1},
    {1, -11, 109, 36, -8, 1},
    {2, -12, 107, 39, -9, 1},
    {2, -12, 105, 41, -9, 1},
    {2, -12, 103, 44, -10, 1},
    {2, -13, 102, 46, -10, 1},
    {2, -13, 99, 49, -10, 1},
    {2, -13, 98, 51, -11, 1},
    {2, -13, 95, 54, -11, 1},
    {2, -14, 93, 56, -11, 2},
    {2, -14, 91, 59, -12, 2},
    {2, -14, 89, 61, -12, 2},
    {2, -14, 87, 63, -12, 2},
    {2, -14, 85, 66, -13, 2},
    {2, -14, 83, 68, -13, 2},
    {2, -14, 80, 71, -13, 2},
    {2, -14, 78, 73, -13, 2},
    {2, -13, 75, 75, -13, 2},
    {2, -13, 73, 78, -14, 2},
    {2, -13, 71, 80, -14, 2},
    {2, -13, 68, 83, -14, 2},
    {2, -13, 66, 85, -14, 2},
    {2, -12, 63, 87, -14, 2},
    {2, -12, 61, 89, -14, 2},
    {2, -12, 59, 91, -14, 2},
    {2, -11, 56, 93, -14, 2},
    {1, -11, 54, 95, -13, 2},
    {1, -11, 51, 98, -13, 2},
    {1, -10, 49, 99, -13, 2},
    {1, -10, 46, 102, -13, 2},
    {1, -10, 44, 103, -12, 2},
    {1, -9, 41, 105, -12, 2},
    {1, -9, 39, 107, -12, 2},
    {1, -8, 36, 109, -11, 1},
    {1, -8, 34, 111, -11, 1},
    {1, -7, 32, 112, -11, 1},
    {1, -7, 29, 114, -10, 1},
    {1, -6, 27, 115, -10, 1},
    {1, -6, 24, 117, -9, 1},
    {1, -5, 22, 118, -9, 1},
    {1, -5, 20, 119, -8, 1},
    {1, -4, 17, 120, -7, 1},
    {0, -4, 15, 122, -6, 1},
    {0, -3, 13, 123, -6, 1},
    {0, -3, 11, 124, -5, 1},
    {0, -2, 8, 125, -4, 1},
    {0, -1, 6, 126, -3, 0},
    {0, -1, 4, 127, -2, 0},
    {0, 0, 2, 127, -1, 0},
    {0, 0, 0, 128, 0, 0},
},};
// clang-format on

// The spec's arithmetic shifts signed values (arithmetic right shifts, Round2 of negative
// sums); C++20 defines both.
// NOLINTBEGIN(bugprone-signed-bitwise)
namespace {

using Params64 = std::array<int64_t, 6>;

constexpr int32_t identity_param(size_t i) {
    return (i == 2 || i == 5) ? warpedmodel_one : 0;
}

// Spec reduce_warp_model on exact values; the result fits 32 bits.
WarpModel reduce_params(Params64 const& params) {
    int64_t const max_value =
        (int64_t{1} << (warpedmodel_prec_bits - 1)) - (int64_t{1} << warp_param_reduce_bits);
    WarpModel reduced;
    reduced.params[0] = static_cast<int32_t>(params[0]);
    reduced.params[1] = static_cast<int32_t>(params[1]);
    for (size_t i = 2; i < 6; ++i) {
        int64_t const offset = identity_param(i);
        int64_t const clamped = clip3(-max_value, max_value, params[i] - offset);
        int64_t const rounded =
            round2_signed(clamped, warp_param_reduce_bits) * (int64_t{1} << warp_param_reduce_bits);
        reduced.params[i] = static_cast<int32_t>(rounded + offset);
    }
    return reduced;
}

// The centre of the block in luma samples (spec midX, midY).
struct BlockCentre {
    int64_t x = 0;
    int64_t y = 0;
};

BlockCentre block_centre(WarpBlock block) {
    return BlockCentre{
        .x = (int64_t{block.mi_col} * 4) + (int64_t{block_width_mi(block.size)} * 2) - 1,
        .y = (int64_t{block.mi_row} * 4) + (int64_t{block_height_mi(block.size)} * 2) - 1,
    };
}

constexpr int64_t ls_product(int64_t a, int64_t b) {
    return ((a * b) >> 2) + (a + b);
}

// Spec Clip3 to the plane, or to a box.
constexpr int clamp_to(int value, int low, int high) {
    return std::clamp(value, low, high);
}

// The model's projection of luma position (src_x, src_y), then back to the plane's units:
// returns the spec's x4 and y4.
struct Projection {
    int64_t x4 = 0;
    int64_t y4 = 0;
};

Projection project(WarpModel const& model, int64_t src_x, int64_t src_y, PlaneSubsampling sub) {
    auto const& p = model.params;
    int64_t const dst_x = (int64_t{p[2]} * src_x) + (int64_t{p[3]} * src_y) + p[0];
    int64_t const dst_y = (int64_t{p[4]} * src_x) + (int64_t{p[5]} * src_y) + p[1];
    return Projection{.x4 = dst_x >> sub.x, .y4 = dst_y >> sub.y};
}

constexpr int64_t fraction_mask = (int64_t{1} << warpedmodel_prec_bits) - 1;

int32_t round_to(int64_t sum, int bits) {
    return static_cast<int32_t>(round2(sum, bits));
}

} // namespace

// AV2 spec 7.13.3.21, setup_shear. AVM: av2_get_shear_params.
ShearParams setup_shear(WarpModel const& model) {
    using namespace detail::warp;
    auto const& p = model.params;
    int64_t const max_value = 32767 - (1 << (warp_param_reduce_bits - 1));
    int64_t const alpha0 = clip3(-32768, max_value, int64_t{p[2]} - warpedmodel_one);
    int64_t const beta0 = clip3(-32768, max_value, p[3]);
    Divisor const divisor = resolve_divisor(p[2]);
    int64_t const v = int64_t{p[4]} * warpedmodel_one;
    int64_t const gamma0 =
        clip3(-32768, max_value, round2_signed(v * divisor.factor, divisor.shift));
    int64_t const w = int64_t{p[3]} * p[4];
    int64_t const delta0 = clip3(
        -32768,
        max_value,
        int64_t{p[5]} - round2_signed(w * divisor.factor, divisor.shift) - warpedmodel_one
    );
    auto const reduce = [](int64_t value) {
        return static_cast<int32_t>(
            round2_signed(value, warp_param_reduce_bits) * (1 << warp_param_reduce_bits)
        );
    };
    ShearParams shear{
        .valid = true,
        .alpha = reduce(alpha0),
        .beta = reduce(beta0),
        .gamma = reduce(gamma0),
        .delta = reduce(delta0),
    };
    auto const magnitude = [](int32_t value) {
        return int64_t{value < 0 ? -value : value};
    };
    int64_t const limit = int64_t{3} << warpedmodel_prec_bits;
    if ((4 * magnitude(shear.alpha)) + (7 * magnitude(shear.beta)) >= limit
        || (4 * magnitude(shear.gamma)) + (4 * magnitude(shear.delta)) >= limit) {
        shear.valid = false;
    }
    return shear;
}

WarpModel reduce_warp_model(WarpModel const& model) {
    Params64 params{};
    std::ranges::copy(model.params, params.begin());
    return reduce_params(params);
}

// AV2 spec 7.13.3.23, get_warp_translation.
WarpModel set_warp_translation(WarpModel const& model, WarpBlock block, Mv mv) {
    auto const& p = model.params;
    BlockCentre const mid = block_centre(block);
    int64_t const vx = (int64_t{mv.col} * (1 << (warpedmodel_prec_bits - 3)))
                       - ((mid.x * (int64_t{p[2]} - warpedmodel_one)) + (mid.y * p[3]));
    int64_t const vy = (int64_t{mv.row} * (1 << (warpedmodel_prec_bits - 3)))
                       - ((mid.x * p[4]) + (mid.y * (int64_t{p[5]} - warpedmodel_one)));
    int64_t const high = warpedmodel_trans_clamp - (1 << warp_param_reduce_bits);
    WarpModel result = model;
    result.params[0] = static_cast<int32_t>(clip3(-warpedmodel_trans_clamp, high, vx));
    result.params[1] = static_cast<int32_t>(clip3(-warpedmodel_trans_clamp, high, vy));
    return result;
}

// AV2 spec 7.13.3.23, warp estimation, from the matrix A on.
WarpModel estimate_local_warp(std::span<WarpSample const> samples, WarpBlock block, Mv mv) {
    int64_t a00 = 0;
    int64_t a01 = 0;
    int64_t a11 = 0;
    std::array<int64_t, 2> bx{};
    std::array<int64_t, 2> by{};
    BlockCentre const mid = block_centre(block);
    int64_t const suy = mid.y * 8;
    int64_t const sux = mid.x * 8;
    int64_t const duy = suy + mv.row;
    int64_t const dux = sux + mv.col;
    for (WarpSample const& sample : samples) {
        int64_t const sy = sample.src_row - suy;
        int64_t const sx = sample.src_col - sux;
        int64_t const dy = sample.dst_row - duy;
        int64_t const dx = sample.dst_col - dux;
        if (std::abs(sx - dx) < ls_mv_max && std::abs(sy - dy) < ls_mv_max) {
            a00 += ls_product(sx, sx) + 8;
            a01 += ls_product(sx, sy) + 4;
            a11 += ls_product(sy, sy) + 8;
            bx[0] += ls_product(sx, dx) + 8;
            bx[1] += ls_product(sy, dx) + 4;
            by[0] += ls_product(sx, dy) + 4;
            by[1] += ls_product(sy, dy) + 8;
        }
    }

    int64_t const det = (a00 * a11) - (a01 * a01);
    if (det == 0) {
        return set_warp_translation(default_warp_model, block, mv);
    }

    Divisor divisor = resolve_divisor(det);
    divisor.shift -= warpedmodel_prec_bits;
    if (divisor.shift < 0) {
        divisor.factor *= int64_t{1} << -divisor.shift;
        divisor.shift = 0;
    }
    auto const diag = [&divisor](int64_t v) {
        return clip3(
            std::numeric_limits<int32_t>::min(),
            std::numeric_limits<int32_t>::max(),
            round2_signed(v * divisor.factor, divisor.shift)
        );
    };
    Params64 params{};
    params[2] = diag((a11 * bx[0]) - (a01 * bx[1]));
    params[3] = diag((-a01 * bx[0]) + (a00 * bx[1]));
    params[4] = diag((a11 * by[0]) - (a01 * by[1]));
    params[5] = diag((-a01 * by[0]) + (a00 * by[1]));
    return set_warp_translation(reduce_params(params), block, mv);
}

// AV2 spec 7.13.3.24, extend warp estimation, from projMidX on.
WarpModel extend_warp_model(
    WarpModel const& neighbour,
    bool neighbour_is_above,
    WarpBlock block,
    Mv mv
) {
    auto const& p = neighbour.params;
    BlockCentre const mid = block_centre(block);
    int64_t const proj_mid_x =
        (mid.x * warpedmodel_one) + (int64_t{mv.col} * (1 << (warpedmodel_prec_bits - 3)));
    int64_t const proj_mid_y =
        (mid.y * warpedmodel_one) + (int64_t{mv.row} * (1 << (warpedmodel_prec_bits - 3)));
    auto const project_x = [&p](int64_t x, int64_t y) {
        return (int64_t{p[2]} * x) + (int64_t{p[3]} * y) + p[0];
    };
    auto const project_y = [&p](int64_t x, int64_t y) {
        return (int64_t{p[4]} * x) + (int64_t{p[5]} * y) + p[1];
    };
    Params64 extended{};
    if (neighbour_is_above) {
        int const shift = block_height_mi_log2(block.size) + 2 - 1;
        int64_t const above_x = mid.x;
        int64_t const above_y = (int64_t{block.mi_row} * 4) - 1;
        extended[2] = p[2];
        extended[4] = p[4];
        extended[3] = round2(proj_mid_x - project_x(above_x, above_y), shift);
        extended[5] = round2(proj_mid_y - project_y(above_x, above_y), shift);
    } else {
        int const shift = block_width_mi_log2(block.size) + 2 - 1;
        int64_t const left_x = (int64_t{block.mi_col} * 4) - 1;
        int64_t const left_y = mid.y;
        extended[3] = p[3];
        extended[5] = p[5];
        extended[2] = round2(proj_mid_x - project_x(left_x, left_y), shift);
        extended[4] = round2(proj_mid_y - project_y(left_x, left_y), shift);
    }
    return set_warp_translation(reduce_params(extended), block, mv);
}

namespace {

constexpr size_t at(int index) {
    return static_cast<size_t>(index);
}

// One 8-tap filter of the block warp process: the phase `position` (1/65536 of a sample,
// shifted by the shear) selects the taps.
int64_t warp_filter(int32_t position, auto const& sample_at) {
    int const offs =
        static_cast<int>(round2(position, warpeddiff_prec_bits)) + (3 * warpedpixel_prec_shifts);
    NY_ASSERT(offs >= 0 && offs < static_cast<int>(warped_filter_count));
    auto const& taps = warped_filters[at(offs)];
    int64_t s = 0;
    for (int i3 = 0; i3 < 8; ++i3) {
        s += int64_t{taps[at(i3)]} * sample_at(i3);
    }
    return s;
}

// The 8x8 (or smaller, at the block's edge) unit `unit` of a block warp, centred at `pos`.
void affine_unit(
    ConstPlaneView ref,
    Projection pos,
    ShearParams shear,
    InterPredView unit,
    int round0,
    int round1
) {
    int const last_x = ref.width - 1;
    int const last_y = ref.height - 1;
    auto const ix4 = static_cast<int>(pos.x4 >> warpedmodel_prec_bits);
    auto const sx4 = static_cast<int32_t>(pos.x4 & fraction_mask);
    auto const iy4 = static_cast<int>(pos.y4 >> warpedmodel_prec_bits);
    auto const sy4 = static_cast<int32_t>(pos.y4 & fraction_mask);

    std::array<std::array<int32_t, 8>, 15> intermediate{};
    for (int i1 = -7; i1 < 8; ++i1) {
        std::span<Sample const> const row = ref.row(clamp_to(iy4 + i1, 0, last_y));
        for (int i2 = -4; i2 < 4; ++i2) {
            int32_t const sx = sx4 + (shear.alpha * i2) + (shear.beta * i1);
            int64_t const s = warp_filter(sx, [&](int i3) {
                return row[at(clamp_to(ix4 + i2 - 3 + i3, 0, last_x))];
            });
            intermediate[at(i1 + 7)][at(i2 + 4)] = round_to(s, round0);
        }
    }

    for (int i1 = -4; i1 < unit.height - 4; ++i1) {
        std::span<InterPred> const out = unit.row(i1 + 4);
        for (int i2 = -4; i2 < unit.width - 4; ++i2) {
            int32_t const sy = sy4 + (shear.gamma * i2) + (shear.delta * i1);
            int64_t const s = warp_filter(sy, [&](int i3) {
                return intermediate[at(i1 + i3 + 4)][at(i2 + 4)];
            });
            out[at(i2 + 4)] = round_to(s, round1);
        }
    }
}

} // namespace

// AV2 spec 7.13.3.19, from "The sub-sample interpolation" on, for each 8x8 unit.
void warp_affine(
    ConstPlaneView ref,
    WarpModel const& model,
    WarpTarget const& target,
    InterRounding rounding
) {
    ShearParams const shear = setup_shear(model);
    InterPredView const pred = target.pred;
    for (int i8 = 0; i8 * 8 < pred.height; ++i8) {
        for (int j8 = 0; j8 * 8 < pred.width; ++j8) {
            int64_t const src_x = int64_t{target.x + (j8 * 8) + 4} << target.sub.x;
            int64_t const src_y = int64_t{target.y + (i8 * 8) + 4} << target.sub.y;
            InterPredView const unit = pred.subview(
                j8 * 8,
                i8 * 8,
                std::min(8, pred.width - (j8 * 8)),
                std::min(8, pred.height - (i8 * 8))
            );
            affine_unit(
                ref,
                project(model, src_x, src_y, target.sub),
                shear,
                unit,
                rounding.round0,
                rounding.round1
            );
        }
    }
}

namespace {

// One 6-tap pass over the samples of `row` at columns from - 2 + m, each clamped to the box.
int64_t ext_horizontal(std::span<Sample const> row, int from, WarpBox const& box, int offs) {
    auto const& taps = ext_warped_filters[at(offs)];
    int64_t s = 0;
    for (int m = 0; m < ext_warp_taps; ++m) {
        s += int64_t{taps[at(m)]} * row[at(clamp_to(from - 2 + m, box.first_x, box.last_x))];
    }
    return s;
}

int phase_of(int64_t fraction) {
    return static_cast<int>(round2(fraction, ext_warp_round_bits));
}

// The unscaled branch of spec 7.13.3.20 for one 4x4 unit, `unit`.
void ext_unit(
    ConstPlaneView ref,
    Projection pos,
    WarpBox const& box,
    InterPredView unit,
    InterRounding rounding
) {
    auto const ix4 = static_cast<int>(pos.x4 >> warpedmodel_prec_bits);
    auto const iy4 = static_cast<int>(pos.y4 >> warpedmodel_prec_bits);
    int const offs_x = phase_of(pos.x4 & fraction_mask);
    std::array<std::array<int32_t, 4>, 9> intermediate{};
    for (int k = -4; k < 5; ++k) {
        std::span<Sample const> const row = ref.row(clamp_to(iy4 + k, box.first_y, box.last_y));
        for (int l = -2; l < 2; ++l) {
            intermediate[at(k + 4)][at(l + 2)] =
                round_to(ext_horizontal(row, ix4 + l, box, offs_x), rounding.round0);
        }
    }
    auto const& taps = ext_warped_filters[at(phase_of(pos.y4 & fraction_mask))];
    for (int k = -2; k < 2; ++k) {
        std::span<InterPred> const out = unit.row(k + 2);
        for (int l = -2; l < 2; ++l) {
            int64_t s = 0;
            for (int m = 0; m < ext_warp_taps; ++m) {
                s += int64_t{taps[at(m)]} * intermediate[at(k + m + 2)][at(l + 2)];
            }
            out[at(l + 2)] = round_to(s, rounding.round1);
        }
    }
}

// The scaled branch of spec 7.13.3.20 for one 4x4 unit, `unit`.
void ext_unit_scaled(
    ConstPlaneView ref,
    Projection pos,
    RefScale scale,
    WarpBox const& box,
    InterPredView unit,
    InterRounding rounding
) {
    int64_t const two = int64_t{2} << warpedmodel_prec_bits;
    int64_t const x4 = round2_signed((pos.x4 - two) * scale.x, ref_scale_shift);
    int64_t const y4 = round2_signed((pos.y4 - two) * scale.y, ref_scale_shift);
    int const step_bits = warpedmodel_prec_bits - scale_subpel_bits;
    int64_t const step_x = round2_signed(scale.x, ref_scale_shift - scale_subpel_bits) << step_bits;
    int64_t const step_y = round2_signed(scale.y, ref_scale_shift - scale_subpel_bits) << step_bits;
    int64_t const iy4 = y4 >> warpedmodel_prec_bits;
    // A factor of at most 2 moves at most 2 samples per step, so 3 steps and 6 taps cover 13
    // rows.
    int const height =
        static_cast<int>(((y4 + (step_y * 3)) >> warpedmodel_prec_bits) - iy4) + ext_warp_taps;
    NY_ASSERT(height <= 13);
    std::array<std::array<int32_t, 4>, 13> intermediate{};
    for (int k = 0; k < height; ++k) {
        int const int_y = static_cast<int>(iy4) + k - 2;
        std::span<Sample const> const row = ref.row(clamp_to(int_y, box.first_y, box.last_y));
        for (int l = 0; l < 4; ++l) {
            int64_t const pos_x = x4 + (step_x * l);
            auto const ix4 = static_cast<int>(pos_x >> warpedmodel_prec_bits);
            intermediate[at(k)][at(l)] = round_to(
                ext_horizontal(row, ix4, box, phase_of(pos_x & fraction_mask)),
                rounding.round0
            );
        }
    }
    for (int l = 0; l < 4; ++l) {
        for (int k = 0; k < 4; ++k) {
            int64_t const pos_y = y4 + (step_y * k);
            auto const iy4off = static_cast<int>((pos_y >> warpedmodel_prec_bits) - iy4);
            auto const& taps = ext_warped_filters[at(phase_of(pos_y & fraction_mask))];
            int64_t s = 0;
            for (int m = 0; m < ext_warp_taps; ++m) {
                s += int64_t{taps[at(m)]} * intermediate[at(iy4off + m)][at(l)];
            }
            unit.row(k)[at(l)] = round_to(s, rounding.round1);
        }
    }
}

} // namespace

// AV2 spec 7.13.3.20, from srcX on; the bounding box comes from the caller.
void warp_extended(
    ConstPlaneView ref,
    WarpModel const& model,
    WarpTarget const& target,
    RefScale scale,
    std::span<WarpBox const> boxes,
    InterRounding rounding
) {
    InterPredView const pred = target.pred;
    bool const scaled = is_scaled(scale);
    int const boxes_per_row = (pred.width + 7) / 8;
    for (int i4 = 0; i4 < pred.height / 4; ++i4) {
        for (int j4 = 0; j4 < pred.width / 4; ++j4) {
            WarpBox const& box = boxes[at(((i4 >> 1) * boxes_per_row) + (j4 >> 1))];
            NY_ASSERT(box.first_x >= 0 && box.first_x <= box.last_x && box.last_x < ref.width);
            NY_ASSERT(box.first_y >= 0 && box.first_y <= box.last_y && box.last_y < ref.height);
            int64_t const src_x = int64_t{target.x + (j4 * 4) + 2} << target.sub.x;
            int64_t const src_y = int64_t{target.y + (i4 * 4) + 2} << target.sub.y;
            Projection const pos = project(model, src_x, src_y, target.sub);
            InterPredView const unit = pred.subview(j4 * 4, i4 * 4, 4, 4);
            if (scaled) {
                ext_unit_scaled(ref, pos, scale, box, unit, rounding);
            } else {
                ext_unit(ref, pos, box, unit, rounding);
            }
        }
    }
}

// NOLINTNEXTLINE(readability-function-size): the kernels follow the six arguments of the call.
void warp_predict(
    ConstPlaneView ref,
    WarpModel const& model,
    WarpTarget const& target,
    RefScale scale,
    std::span<WarpBox const> boxes,
    InterRounding rounding,
    WarpKernels const& kernels
) {
    if (uses_extended_warp(model, target.pred.width, target.pred.height, scale)) {
        kernels.extended(ref, model, target, scale, boxes, rounding);
    } else {
        kernels.affine(ref, model, target, rounding);
    }
}

// NOLINTEND(bugprone-signed-bitwise)

} // namespace nyav2
