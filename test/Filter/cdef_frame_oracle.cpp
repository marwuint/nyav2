#include "Filter/cdef_frame.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <print>
#include <random>
#include <set>
#include <span>
#include <utility>
#include <vector>

extern "C" {
#include "av2/common/av2_common_int.h"
#include "av2/common/cdef.h"
#include "av2/common/cdef_block.h"
#include "config/av2_rtcd.h"
}

// AVM's cdef.o reaches the SIMD dispatch pointers, and defining them here keeps the linker from
// pulling in av2_rtcd.o and with it every optional AVM dependency (tflite). The test calls only
// the `_c` functions, so the pointers are never used.
extern "C" {
// NOLINTBEGIN(readability-identifier-naming)
decltype(&av2_cdef_copy_rect8_16bit_to_16bit_c) av2_cdef_copy_rect8_16bit_to_16bit =
    av2_cdef_copy_rect8_16bit_to_16bit_c;
decltype(&av2_cdef_filter_16_0_c) av2_cdef_filter_16_0 = av2_cdef_filter_16_0_c;
decltype(&av2_cdef_filter_16_1_c) av2_cdef_filter_16_1 = av2_cdef_filter_16_1_c;
decltype(&av2_cdef_filter_16_2_c) av2_cdef_filter_16_2 = av2_cdef_filter_16_2_c;
decltype(&av2_cdef_filter_16_3_c) av2_cdef_filter_16_3 = av2_cdef_filter_16_3_c;
decltype(&av2_cdef_find_dir_c) av2_cdef_find_dir = av2_cdef_find_dir_c;
decltype(&av2_cdef_find_dir_dual_c) av2_cdef_find_dir_dual = av2_cdef_find_dir_dual_c;
// NOLINTEND(readability-identifier-naming)
}

namespace {

using nyav2::BitDepth;
using nyav2::CdefFrameInput;
using nyav2::CdefFrameParams;
using nyav2::CdefMiFacts;
using nyav2::CdefRowRange;
using nyav2::CdefStrengths;
using nyav2::Sample;

constexpr std::array<BitDepth, 3> depths{BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};
constexpr Sample poison = 0xFFFF;

// Chroma format: subsampling and whether the stream has chroma at all.
struct Format {
    int sub_x = 1;
    int sub_y = 1;
    int num_planes = 3;
};

constexpr std::array<Format, 5> formats{{
    {.sub_x = 1, .sub_y = 1, .num_planes = 3}, // 4:2:0
    {.sub_x = 0, .sub_y = 0, .num_planes = 3}, // 4:4:4
    {.sub_x = 1, .sub_y = 0, .num_planes = 3}, // 4:2:2
    {.sub_x = 0, .sub_y = 1, .num_planes = 3}, // 4:4:0
    {.sub_x = 1, .sub_y = 1, .num_planes = 1}, // monochrome
}};

// Branches of the process that the random frames must reach. The test fails when one stays at
// zero, so a change to the generator cannot silently stop covering it.
struct Coverage {
    long no_idx = 0; // unit with cdef_idx -1
    long skipped = 0; // 8x8 block left alone because every 4x4 is skip
    long skip_filtered = 0; // all-skip block filtered because of cdef_on_skip_txfm
    long lossless_luma = 0; // block left alone because a 4x4 is lossless
    long lossless_chroma_only = 0; // luma filtered, chroma copied
    long var_zero = 0; // variance 0: no primary taps
    long var_small = 0; // variance non-zero but below 64
    long var_clamped = 0; // variance index limited to 12
    long var_mid = 0; // variance index in 1..11
    long dir_forced_zero = 0; // primary strength 0 with secondary strength > 0
    long uv_dir_mapped = 0; // chroma direction mapped for a mixed subsampling
    long tile_cut = 0; // a block whose window a tile boundary shortens
    long edge_block = 0; // a block in a unit that the picture edge cuts short
    long changed_samples = 0; // samples AVM changed, so the frames are not all copies
    long read_above_needed = 0; // replacing the row above a range changed the result
    long read_below_needed = 0; // replacing the row below a range changed the result
    long cross_row_chunks = 0; // chunks that start below the first unit row
    long frames = 0; // frames checked
    long searched_sums = 0; // sums of a strength search compared with the filter's error
    long searched_skip_sums = 0; // of those, sums over all-skip blocks that are not zero
    std::array<long, 4> luma_kinds{};
    std::array<long, 4> chroma_kinds{};
    std::array<std::array<std::array<long, 4>, 16>, 2> strength_hits{}; // [uv][pri][sec index]
    std::array<std::array<std::array<long, 4>, 3>, 5> damping_hits{}; // [format][depth][damping-3]
};

[[nodiscard]] constexpr size_t sec_index(int sec) {
    return static_cast<size_t>(sec == 4 ? 3 : sec);
}

// A plane the test owns. The stride is wider than the plane so that a kernel that confuses
// width and stride fails.
struct Plane {
    int width = 0;
    int height = 0;
    ptrdiff_t stride = 0;
    std::vector<Sample> data;

    Plane(int w, int h)
        : width(w)
        , height(h)
        , stride(w + 7)
        , data(static_cast<size_t>(stride) * static_cast<size_t>(h), poison) {}

    [[nodiscard]] nyav2::PlaneView view() {
        return {data.data(), stride, width, height};
    }

    [[nodiscard]] nyav2::ConstPlaneView cview() const {
        return {data.data(), stride, width, height};
    }

    [[nodiscard]] Sample& at(int x, int y) {
        return data[static_cast<size_t>((y * stride) + x)];
    }

    [[nodiscard]] Sample at(int x, int y) const {
        return data[static_cast<size_t>((y * stride) + x)];
    }
};

// A frame the test builds for each case.
struct Spec {
    BitDepth depth = BitDepth::Ten;
    Format format;
    int pic_width = 0;
    int pic_height = 0;
    int damping = 3;
    bool on_skip_txfm = false;
    int strength_count = 1;
    std::array<CdefStrengths, nyav2::cdef_max_strengths> strengths{};
    double idx_none = 0.0; // chance that a unit has no cdef_idx
    double skip_chance = 0.0;
    double lossless_chance = 0.0;
    bool sdp = false; // chroma has its own mode info tree
    int sb_mi = 16; // superblock size in mode info units
    bool tiles = false;
    bool sequential_idx = false; // unit i uses strength i modulo strength_count
    size_t format_index = 0;
};

[[nodiscard]] int aligned_mi(int size) {
    return ((size + 7) & ~7) / 4;
}

// ----- Sample generator ---------------------------------------------------------------------

// Regions of 16x16 samples, each with its own texture: flat, noise, stripes in the four
// directions, extreme values, gradients. Together they give every direction and a wide range of
// variances.
void fill_texture(std::mt19937& rng, Plane& plane, BitDepth depth) {
    int const max = nyav2::max_sample(depth);
    int const bits = nyav2::bit_count(depth);
    for (int ry = 0; ry < plane.height; ry += 16) {
        for (int rx = 0; rx < plane.width; rx += 16) {
            int const style = static_cast<int>(rng() % 8U);
            int const level = static_cast<int>(rng() % static_cast<unsigned>(max + 1));
            int const amp = 1 << (rng() % static_cast<unsigned>(bits));
            int const period = 1 + static_cast<int>(rng() % 4U);
            int const noise = static_cast<int>(rng() % 3U) == 0 ? 1 << (rng() % 4U) : 0;
            for (int y = ry; y < std::min(ry + 16, plane.height); ++y) {
                for (int x = rx; x < std::min(rx + 16, plane.width); ++x) {
                    int value = level;
                    switch (style) {
                    case 1:
                        value += static_cast<int>(rng() % static_cast<unsigned>(amp + 1));
                        break;
                    case 2:
                        value += (y / period) % 2 != 0 ? amp : 0;
                        break;
                    case 3:
                        value += (x / period) % 2 != 0 ? amp : 0;
                        break;
                    case 4:
                        value += ((x + y) / period) % 2 != 0 ? amp : 0;
                        break;
                    case 5:
                        value += ((x - y + 64) / period) % 2 != 0 ? amp : 0;
                        break;
                    case 6:
                        value = (rng() & 1U) != 0 ? max : 0;
                        break;
                    case 7:
                        value += (x * amp / 16) + (y * amp / 32);
                        break;
                    default:
                        break;
                    }
                    if (noise != 0) {
                        value += static_cast<int>(rng() % static_cast<unsigned>(noise + 1));
                    }
                    plane.at(x, y) = static_cast<Sample>(std::clamp(value, 0, max));
                }
            }
        }
    }
}

// ----- Mode info shared by AVM and our code -------------------------------------------------

struct ModeInfo {
    int mi_rows = 0;
    int mi_cols = 0;
    std::vector<uint8_t> segment;
    std::vector<uint8_t> chroma_segment;
    std::vector<bool> skip;
    std::array<bool, MAX_SEGMENTS> lossless_segment{};
    std::vector<int8_t> unit_idx;
    std::vector<int> tile_row_starts;
    std::vector<int> tile_col_starts;
};

ModeInfo make_mode_info(std::mt19937& rng, Spec const& spec) {
    ModeInfo mode;
    mode.mi_rows = aligned_mi(spec.pic_height);
    mode.mi_cols = aligned_mi(spec.pic_width);
    auto const count = static_cast<size_t>(mode.mi_rows) * static_cast<size_t>(mode.mi_cols);
    std::uniform_real_distribution<double> chance(0.0, 1.0);
    for (bool& lossless : mode.lossless_segment) {
        lossless = chance(rng) < spec.lossless_chance;
    }
    // Skip flags come in blobs, so that whole 8x8 blocks are skipped as often as single 4x4s.
    mode.segment.resize(count);
    mode.chroma_segment.resize(count);
    mode.skip.resize(count);
    for (int r = 0; r < mode.mi_rows; ++r) {
        for (int c = 0; c < mode.mi_cols; ++c) {
            auto const i = (static_cast<size_t>(r) * static_cast<size_t>(mode.mi_cols))
                           + static_cast<size_t>(c);
            mode.segment[i] = static_cast<uint8_t>(rng() % MAX_SEGMENTS);
            bool const block_skip = chance(rng) < spec.skip_chance;
            mode.skip[i] = chance(rng) < 0.9 ? block_skip : !block_skip;
            mode.chroma_segment[i] = mode.segment[i];
        }
    }
    if (spec.sdp) {
        for (size_t i = 0; i < count; ++i) {
            mode.chroma_segment[i] = mode.segment[rng() % count];
        }
    }
    auto const units = static_cast<size_t>(nyav2::cdef_unit_rows(mode.mi_rows))
                       * static_cast<size_t>(nyav2::cdef_unit_cols(mode.mi_cols));
    mode.unit_idx.resize(units);
    for (int8_t& idx : mode.unit_idx) {
        idx = chance(rng) < spec.idx_none
                  ? int8_t{-1}
                  : static_cast<int8_t>(rng() % static_cast<unsigned>(spec.strength_count));
    }
    if (spec.sequential_idx) {
        for (size_t i = 0; i < mode.unit_idx.size(); ++i) {
            mode.unit_idx[i] = static_cast<int8_t>(i % static_cast<size_t>(spec.strength_count));
        }
    }
    if (spec.tiles) {
        auto const starts = [&](int mi_size, std::vector<int>& out) {
            out.push_back(0);
            for (int sb = spec.sb_mi; sb < mi_size; sb += spec.sb_mi) {
                if ((rng() & 1U) != 0) {
                    out.push_back(sb);
                }
            }
        };
        starts(mode.mi_rows, mode.tile_row_starts);
        starts(mode.mi_cols, mode.tile_col_starts);
    }
    return mode;
}

[[nodiscard]] bool lossless_luma(ModeInfo const& mode, size_t i) {
    return mode.lossless_segment[mode.segment[i]];
}

[[nodiscard]] bool lossless_chroma(ModeInfo const& mode, size_t i) {
    return mode.lossless_segment[mode.chroma_segment[i]];
}

std::vector<CdefMiFacts> make_facts(ModeInfo const& mode) {
    std::vector<CdefMiFacts> facts(mode.skip.size());
    for (size_t i = 0; i < facts.size(); ++i) {
        facts[i] = {
            .skip_txfm = mode.skip[i],
            .lossless_luma = lossless_luma(mode, i),
            .lossless_chroma = lossless_chroma(mode, i),
        };
    }
    return facts;
}

// ----- AVM side -----------------------------------------------------------------------------

// The AV2_COMMON, mode info grid, frame buffers and CDEF scratch buffers that `av2_cdef_frame`
// reads and writes.
struct AvmFrame {
    std::unique_ptr<AV2_COMMON> cm = std::make_unique<AV2_COMMON>();
    std::unique_ptr<MACROBLOCKD> xd = std::make_unique<MACROBLOCKD>();
    std::vector<MB_MODE_INFO> infos;
    std::vector<MB_MODE_INFO*> grid;
    std::array<std::vector<uint16_t>, 3> planes;
    std::array<std::vector<uint16_t>, 3> linebuf;
    std::array<std::vector<uint16_t>, 3> colbuf;
    std::vector<uint16_t> srcbuf;
    YV12_BUFFER_CONFIG frame{};
};

void setup_mode_info(AvmFrame& avm, Spec const& spec, ModeInfo const& mode) {
    AV2_COMMON& cm = *avm.cm;
    auto const count = static_cast<size_t>(mode.mi_rows) * static_cast<size_t>(mode.mi_cols);
    avm.infos.assign(count, MB_MODE_INFO{});
    avm.grid.resize(count);
    for (int r = 0; r < mode.mi_rows; ++r) {
        for (int c = 0; c < mode.mi_cols; ++c) {
            auto const i = (static_cast<size_t>(r) * static_cast<size_t>(mode.mi_cols))
                           + static_cast<size_t>(c);
            MB_MODE_INFO& info = avm.infos[i];
            info.segment_id = mode.segment[i] & 0xFU;
            info.skip_txfm[PLANE_TYPE_Y] = mode.skip[i] ? 1 : 0;
            info.chroma_ref_info.is_chroma_ref = 1;
            info.region_type = INTRA_REGION;
            // The unit's index lives at its top left mode info; the others hold junk that a
            // reader of the wrong unit would trip on.
            info.cdef_strength = static_cast<int>(i) & 7;
            avm.grid[i] = &info;
        }
    }
    if (spec.sdp) {
        // With a separate chroma tree, chroma takes the segment of the mode info that its
        // `chroma_mi_row_start`/`col_start` name. Point each mode info at the one whose segment
        // the test picked for it.
        std::vector<size_t> by_segment[MAX_SEGMENTS];
        for (size_t i = 0; i < count; ++i) {
            by_segment[mode.segment[i]].push_back(i);
        }
        for (size_t i = 0; i < count; ++i) {
            std::vector<size_t> const& options = by_segment[mode.chroma_segment[i]];
            size_t const chosen = options[i % options.size()];
            avm.infos[i].chroma_mi_row_start = static_cast<int>(chosen) / mode.mi_cols;
            avm.infos[i].chroma_mi_col_start = static_cast<int>(chosen) % mode.mi_cols;
        }
    }
    int const units_cols = nyav2::cdef_unit_cols(mode.mi_cols);
    for (int ur = 0; ur < nyav2::cdef_unit_rows(mode.mi_rows); ++ur) {
        for (int uc = 0; uc < units_cols; ++uc) {
            size_t const corner = (static_cast<size_t>(ur * nyav2::cdef_unit_mi)
                                   * static_cast<size_t>(mode.mi_cols))
                                  + static_cast<size_t>(uc * nyav2::cdef_unit_mi);
            int const idx = mode.unit_idx
                                [(static_cast<size_t>(ur) * static_cast<size_t>(units_cols))
                                 + static_cast<size_t>(uc)];
            avm.infos[corner].cdef_strength = idx < 0 ? -1 : (idx & 7);
        }
    }
    cm.mi_params.mi_grid_base = avm.grid.data();
    cm.mi_params.mi_stride = mode.mi_cols;
    cm.mi_params.mi_rows = mode.mi_rows;
    cm.mi_params.mi_cols = mode.mi_cols;
}

void setup_sequence(AvmFrame& avm, Spec const& spec, ModeInfo const& mode) {
    AV2_COMMON& cm = *avm.cm;
    cm.seq_params.bit_depth = static_cast<avm_bit_depth_t>(nyav2::bit_count(spec.depth));
    cm.seq_params.subsampling_x = spec.format.sub_x;
    cm.seq_params.subsampling_y = spec.format.sub_y;
    cm.seq_params.monochrome = spec.format.num_planes == 1 ? 1 : 0;
    cm.seq_params.enable_sdp = spec.sdp ? 1 : 0;
    cm.seq_params.disable_loopfilters_across_tiles = spec.tiles ? 1 : 0;
    cm.features.has_lossless_segment = false;
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        cm.features.lossless_segment[s] = mode.lossless_segment[static_cast<size_t>(s)];
        cm.features.has_lossless_segment =
            cm.features.has_lossless_segment || cm.features.lossless_segment[s];
    }
    cm.cdef_info.cdef_damping = spec.damping;
    cm.cdef_info.cdef_on_skip_txfm_frame_enable = spec.on_skip_txfm ? 1 : 0;
    cm.cdef_info.nb_cdef_strengths = spec.strength_count;
    for (size_t i = 0; i < static_cast<size_t>(spec.strength_count); ++i) {
        CdefStrengths const& s = spec.strengths[i];
        // AVM keeps the coded secondary value 0 to 3 and maps 3 to 4 when it filters.
        cm.cdef_info.cdef_strengths[i] =
            (s.y_pri * CDEF_SEC_STRENGTHS) + (s.y_sec == 4 ? 3 : s.y_sec);
        cm.cdef_info.cdef_uv_strengths[i] =
            (s.uv_pri * CDEF_SEC_STRENGTHS) + (s.uv_sec == 4 ? 3 : s.uv_sec);
    }
    cm.tiles.mib_size_log2 = spec.sb_mi == 16 ? 4 : (spec.sb_mi == 32 ? 5 : 6);
    cm.tiles.rows = static_cast<int>(mode.tile_row_starts.size());
    cm.tiles.cols = static_cast<int>(mode.tile_col_starts.size());
    for (size_t i = 0; i < mode.tile_row_starts.size(); ++i) {
        cm.tiles.row_start_sb[i] = mode.tile_row_starts[i] / spec.sb_mi;
    }
    for (size_t i = 0; i < mode.tile_col_starts.size(); ++i) {
        cm.tiles.col_start_sb[i] = mode.tile_col_starts[i] / spec.sb_mi;
    }
    if (!spec.tiles) {
        // No tile table is read, but a single tile is what a stream without tiles has.
        cm.tiles.rows = 1;
        cm.tiles.cols = 1;
    }
    for (int plane = 0; plane < 3; ++plane) {
        avm.xd->plane[plane].subsampling_x = plane == 0 ? 0 : spec.format.sub_x;
        avm.xd->plane[plane].subsampling_y = plane == 0 ? 0 : spec.format.sub_y;
    }
}

// Copies `planes` into AVM's frame buffers, whose rows are padded to the 16-sample alignment
// that AVM's line buffers copy, and runs `av2_cdef_frame`. Returns the filtered planes.
std::array<Plane, 3> run_avm(
    Spec const& spec,
    ModeInfo const& mode,
    std::array<Plane, 3> const& src
) {
    AvmFrame avm;
    setup_mode_info(avm, spec, mode);
    setup_sequence(avm, spec, mode);
    AV2_COMMON& cm = *avm.cm;
    int const luma_stride = ALIGN_POWER_OF_TWO(mode.mi_cols << MI_SIZE_LOG2, 4);
    std::array<Plane, 3> out{src[0], src[1], src[2]};
    for (int plane = 0; plane < spec.format.num_planes; ++plane) {
        auto const i = static_cast<size_t>(plane);
        int const shift_x = plane == 0 ? 0 : spec.format.sub_x;
        int const shift_y = plane == 0 ? 0 : spec.format.sub_y;
        int const stride = (luma_stride >> shift_x) + 32;
        int const rows = ((mode.mi_rows * 4) >> shift_y) + 8;
        avm.planes[i].assign(static_cast<size_t>(stride) * static_cast<size_t>(rows), 0x0123);
        for (int y = 0; y < src[i].height; ++y) {
            for (int x = 0; x < src[i].width; ++x) {
                avm.planes[i][static_cast<size_t>((y * stride) + x)] = src[i].at(x, y);
            }
        }
        int const is_uv = plane == 0 ? 0 : 1;
        avm.frame.buffers[plane] = avm.planes[i].data();
        avm.frame.strides[is_uv] = stride;
        avm.frame.widths[is_uv] = src[i].width;
        avm.frame.heights[is_uv] = src[i].height;
        avm.frame.crop_widths[is_uv] = src[i].width;
        avm.frame.crop_heights[is_uv] = src[i].height;
        // The sizes `av2_alloc_cdef_buffers` gives them.
        avm.linebuf[i].assign(
            static_cast<size_t>(3) * 2 * CDEF_VBORDER * static_cast<size_t>(luma_stride >> shift_x),
            0
        );
        avm.colbuf[i].assign(
            static_cast<size_t>(CDEF_BLOCKSIZE) * 4 * 2 * CDEF_VBORDER * CDEF_HBORDER,
            0
        );
        cm.cdef_info.linebuf[plane] = avm.linebuf[i].data();
        cm.cdef_info.colbuf[plane] = avm.colbuf[i].data();
    }
    avm.srcbuf.assign(CDEF_INBUF_SIZE, 0);
    cm.cdef_info.srcbuf = avm.srcbuf.data();
    av2_cdef_frame(&avm.frame, &cm, avm.xd.get(), av2_cdef_init_fb_row);
    for (int plane = 0; plane < spec.format.num_planes; ++plane) {
        auto const i = static_cast<size_t>(plane);
        int const stride = avm.frame.strides[plane == 0 ? 0 : 1];
        for (int y = 0; y < out[i].height; ++y) {
            for (int x = 0; x < out[i].width; ++x) {
                out[i].at(x, y) = avm.planes[i][static_cast<size_t>((y * stride) + x)];
            }
        }
    }
    return out;
}

// ----- Our side -----------------------------------------------------------------------------

struct Ours {
    std::vector<CdefMiFacts> facts;
    CdefFrameInput input;

    Ours(Spec const& spec, ModeInfo const& mode)
        : facts(make_facts(mode)) {
        CdefFrameParams& p = input.params;
        p.depth = spec.depth;
        p.num_planes = spec.format.num_planes;
        p.sub_x = spec.format.sub_x;
        p.sub_y = spec.format.sub_y;
        p.mi_rows = mode.mi_rows;
        p.mi_cols = mode.mi_cols;
        p.damping = spec.damping;
        p.on_skip_txfm = spec.on_skip_txfm;
        p.strength_count = spec.strength_count;
        p.strengths = spec.strengths;
        p.tile_mi_row_starts = mode.tile_row_starts;
        p.tile_mi_col_starts = mode.tile_col_starts;
        input.mi = facts;
        input.unit_idx = mode.unit_idx;
    }
};

std::array<Plane, 3> make_planes(std::mt19937& rng, Spec const& spec, ModeInfo const& mode) {
    std::array<Plane, 3> planes{
        Plane{mode.mi_cols * 4, mode.mi_rows * 4},
        Plane{(mode.mi_cols * 4) >> spec.format.sub_x, (mode.mi_rows * 4) >> spec.format.sub_y},
        Plane{(mode.mi_cols * 4) >> spec.format.sub_x, (mode.mi_rows * 4) >> spec.format.sub_y},
    };
    for (int plane = 0; plane < spec.format.num_planes; ++plane) {
        fill_texture(rng, planes[static_cast<size_t>(plane)], spec.depth);
    }
    return planes;
}

nyav2::CdefSource source_of(std::array<Plane, 3> const& planes) {
    return {planes[0].cview(), planes[1].cview(), planes[2].cview()};
}

nyav2::CdefDestination destination_of(std::array<Plane, 3>& planes) {
    return {planes[0].view(), planes[1].view(), planes[2].view()};
}

[[nodiscard]] bool rows_equal(Plane const& a, Plane const& b, CdefRowRange rows) {
    for (int y = rows.begin; y < rows.end; ++y) {
        for (int x = 0; x < a.width; ++x) {
            if (a.at(x, y) != b.at(x, y)) {
                std::println(
                    stderr,
                    "  mismatch at x={} y={}: {} vs {}",
                    x,
                    y,
                    a.at(x, y),
                    b.at(x, y)
                );
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] bool rows_equal_quiet(Plane const& a, Plane const& b, CdefRowRange rows) {
    for (int y = rows.begin; y < rows.end; ++y) {
        for (int x = 0; x < a.width; ++x) {
            if (a.at(x, y) != b.at(x, y)) {
                return false;
            }
        }
    }
    return true;
}

struct ChunkRows {
    int first = 0;
    int count = 0;
};

struct BlockPos {
    int r = 0;
    int c = 0;
};

// Rows outside `written` of a destination that started as poison must still be poison.
[[nodiscard]] bool untouched_outside(Plane const& plane, CdefRowRange written) {
    for (int y = 0; y < plane.height; ++y) {
        if (y >= written.begin && y < written.end) {
            continue;
        }
        for (int x = 0; x < plane.width; ++x) {
            if (plane.at(x, y) != poison) {
                return false;
            }
        }
    }
    return true;
}

// ----- Coverage -----------------------------------------------------------------------------

// The primary strength after the variance adjustment, written from the spec's text.
int spec_adjusted_primary(int pri, int var) {
    int var_str = 0;
    if ((var >> 6) != 0) {
        int log = 0;
        while (((var >> 6) >> (log + 1)) != 0) {
            ++log;
        }
        var_str = std::min(log, 12);
    }
    return var != 0 ? ((pri * (4 + var_str)) + 8) >> 4 : 0;
}

struct BlockFacts {
    bool all_skip = true;
    bool any_luma = false;
    bool any_chroma = false;
};

BlockFacts block_facts(ModeInfo const& mode, int r, int c) {
    BlockFacts facts;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            auto const k = (static_cast<size_t>(r + i) * static_cast<size_t>(mode.mi_cols))
                           + static_cast<size_t>(c + j);
            facts.all_skip = facts.all_skip && mode.skip[k];
            facts.any_luma = facts.any_luma || lossless_luma(mode, k);
            facts.any_chroma = facts.any_chroma || lossless_chroma(mode, k);
        }
    }
    return facts;
}

[[nodiscard]] bool tile_edge_near(ModeInfo const& mode, int r, int c) {
    auto const near = [](std::vector<int> const& starts, int pos) {
        return std::ranges::any_of(starts, [&](int start) {
            return start > 0 && (start == pos || start == pos + 2);
        });
    };
    return near(mode.tile_row_starts, r) || near(mode.tile_col_starts, c);
}

void count_filtered_block(
    Spec const& spec,
    std::array<Plane, 3> const& src,
    CdefStrengths const& s,
    BlockFacts const& facts,
    BlockPos pos,
    Coverage& cov
) {
    int const coeff_shift = nyav2::bit_count(spec.depth) - 8;
    nyav2::CdefDirection const d =
        nyav2::cdef_find_dir(src[0].cview().subview(pos.c * 4, pos.r * 4, 8, 8), spec.depth);
    int const var_shift = d.var >> 6;
    cov.var_zero += d.var == 0 ? 1 : 0;
    cov.var_small += (d.var != 0 && var_shift == 0) ? 1 : 0;
    cov.var_clamped += var_shift >= (1 << 12) ? 1 : 0;
    cov.var_mid += (var_shift >= 2 && var_shift < (1 << 12)) ? 1 : 0;
    cov.dir_forced_zero += (s.y_pri == 0 && s.y_sec > 0) ? 1 : 0;
    cov.strength_hits[0][static_cast<size_t>(s.y_pri)][sec_index(s.y_sec)] += 1;
    cov.damping_hits[spec.format_index][static_cast<size_t>(coeff_shift / 2)]
                    [static_cast<size_t>(spec.damping - 3)] += 1;
    int const adjusted = spec_adjusted_primary(s.y_pri << coeff_shift, d.var);
    cov.luma_kinds[static_cast<size_t>(
        nyav2::cdef_filter_kind(adjusted, s.y_sec << coeff_shift)
    )] += 1;
    if (spec.format.num_planes == 1) {
        return;
    }
    if (facts.any_chroma) {
        ++cov.lossless_chroma_only;
        return;
    }
    cov.strength_hits[1][static_cast<size_t>(s.uv_pri)][sec_index(s.uv_sec)] += 1;
    cov.chroma_kinds[static_cast<size_t>(
        nyav2::cdef_filter_kind(s.uv_pri << coeff_shift, s.uv_sec << coeff_shift)
    )] += 1;
    cov.uv_dir_mapped += (spec.format.sub_x != spec.format.sub_y && s.uv_pri > 0) ? 1 : 0;
}

// Re-derives which branches the frame took, from the same facts, to count them.
void count_coverage(
    Spec const& spec,
    ModeInfo const& mode,
    std::array<Plane, 3> const& src,
    Coverage& cov
) {
    int const units_cols = nyav2::cdef_unit_cols(mode.mi_cols);
    int const unit_rows = nyav2::cdef_unit_rows(mode.mi_rows);
    for (int r = 0; r < mode.mi_rows; r += 2) {
        for (int c = 0; c < mode.mi_cols; c += 2) {
            int8_t const idx = mode.unit_idx
                                   [(static_cast<size_t>(r / 16) * static_cast<size_t>(units_cols))
                                    + static_cast<size_t>(c / 16)];
            bool const cut_unit = (mode.mi_cols % 16 != 0 && c / 16 == units_cols - 1)
                                  || (mode.mi_rows % 16 != 0 && r / 16 == unit_rows - 1);
            cov.edge_block += cut_unit ? 1 : 0;
            if (idx < 0) {
                ++cov.no_idx;
                continue;
            }
            BlockFacts const facts = block_facts(mode, r, c);
            if (facts.any_luma) {
                ++cov.lossless_luma;
            } else if (facts.all_skip && !spec.on_skip_txfm) {
                ++cov.skipped;
            } else {
                cov.skip_filtered += facts.all_skip ? 1 : 0;
                cov.tile_cut += tile_edge_near(mode, r, c) ? 1 : 0;
                count_filtered_block(
                    spec,
                    src,
                    spec.strengths[static_cast<size_t>(idx)],
                    facts,
                    {.r = r, .c = c},
                    cov
                );
            }
        }
    }
}

// ----- One frame ----------------------------------------------------------------------------

// Runs a chunk of unit rows into a poisoned destination. The source holds random samples
// outside the rows the chunk may read, so a read from anywhere else changes the result.
std::array<Plane, 3> run_chunk(
    std::mt19937& rng,
    Spec const& spec,
    Ours const& ours,
    std::array<Plane, 3> const& src,
    ChunkRows chunk_rows
) {
    std::array<Plane, 3> masked{src[0], src[1], src[2]};
    std::array<Plane, 3> chunk{src[0], src[1], src[2]};
    for (int plane = 0; plane < spec.format.num_planes; ++plane) {
        auto const i = static_cast<size_t>(plane);
        CdefRowRange const reads =
            nyav2::cdef_read_rows(ours.input.params, plane, chunk_rows.first, chunk_rows.count);
        for (int y = 0; y < masked[i].height; ++y) {
            if (y >= reads.begin && y < reads.end) {
                continue;
            }
            for (int x = 0; x < masked[i].width; ++x) {
                masked[i].at(x, y) = static_cast<Sample>(rng() & nyav2::max_sample(spec.depth));
            }
        }
        std::ranges::fill(chunk[i].data, poison);
    }
    nyav2::cdef_filter_unit_rows(
        ours.input,
        source_of(masked),
        destination_of(chunk),
        chunk_rows.first,
        chunk_rows.count
    );
    return chunk;
}

// The rows next to the written rows are read: replace them and the result must change. Only
// counted, because a given frame may filter nothing next to the edge.
void count_edge_reads(
    std::mt19937& rng,
    Spec const& spec,
    Ours const& ours,
    std::array<Plane, 3> const& src,
    ChunkRows chunk_rows,
    Coverage& cov
) {
    CdefRowRange const reads =
        nyav2::cdef_read_rows(ours.input.params, 0, chunk_rows.first, chunk_rows.count);
    CdefRowRange const writes =
        nyav2::cdef_written_rows(ours.input.params, 0, chunk_rows.first, chunk_rows.count);
    std::array<Plane, 3> const base = run_chunk(rng, spec, ours, src, chunk_rows);
    for (int const row : {reads.begin, reads.end - 1}) {
        if (row >= writes.begin && row < writes.end) {
            continue;
        }
        std::array<Plane, 3> changed{src[0], src[1], src[2]};
        for (int x = 0; x < changed[0].width; ++x) {
            changed[0].at(x, row) = static_cast<Sample>(rng() & nyav2::max_sample(spec.depth));
        }
        std::array<Plane, 3> out{src[0], src[1], src[2]};
        for (Plane& plane : out) {
            std::ranges::fill(plane.data, poison);
        }
        nyav2::cdef_filter_unit_rows(
            ours.input,
            source_of(changed),
            destination_of(out),
            chunk_rows.first,
            chunk_rows.count
        );
        if (!rows_equal_quiet(out[0], base[0], writes)) {
            ++(row < writes.begin ? cov.read_above_needed : cov.read_below_needed);
        }
    }
}

constexpr std::array<int, 4> sec_values{0, 1, 2, 4};

CdefStrengths random_strength(std::mt19937& rng) {
    auto const pri = [&] {
        return rng() % 4U == 0 ? 0 : static_cast<int>(rng() % 16U);
    };
    auto const sec = [&] {
        return sec_values[rng() % 4U];
    };
    return {.y_pri = pri(), .y_sec = sec(), .uv_pri = pri(), .uv_sec = sec()};
}

// The squared error of a `width` by `height` block at (x, y) of two planes.
[[nodiscard]] uint64_t block_error(
    Plane const& a,
    Plane const& b,
    int x,
    int y,
    int width,
    int height
) {
    uint64_t sum = 0;
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            int const diff = a.at(x + j, y + i) - b.at(x + j, y + i);
            sum += static_cast<uint64_t>(diff * diff);
        }
    }
    return sum;
}

// A strength search measures what the filter would leave. For each candidate strength, the sums
// `cdef_search_unit` writes for a unit are the squared errors, against a second picture, of the
// frame filtered with that one strength in every unit and on skipped blocks too, added up over
// the unit's blocks of each class. The direction search it saves gives the filter the output
// it has without it (`whole`).
void check_search(
    Spec const& spec,
    ModeInfo const& mode,
    Ours const& ours,
    std::array<Plane, 3> const& src,
    std::array<Plane, 3> const& whole,
    Coverage& cov
) {
    for (size_t i = 0; i < mode.skip.size(); ++i) {
        if (lossless_luma(mode, i) || lossless_chroma(mode, i)) {
            return;
        }
    }
    // A generator of its own, so that the frames the other checks see stay what they were.
    std::mt19937 rng(static_cast<uint32_t>((mode.mi_rows * 977) + mode.mi_cols + src[0].at(0, 0)));
    std::array<Plane, 3> const target = make_planes(rng, spec, mode);
    std::vector<nyav2::CdefStrengthPair> luma(1);
    std::vector<nyav2::CdefStrengthPair> chroma(1);
    for (int i = 0; i < 3; ++i) {
        CdefStrengths const s = random_strength(rng);
        luma.push_back({static_cast<uint8_t>(s.y_pri), static_cast<uint8_t>(s.y_sec)});
        if (i < 2) {
            chroma.push_back({static_cast<uint8_t>(s.uv_pri), static_cast<uint8_t>(s.uv_sec)});
        }
    }
    bool const has_chroma = spec.format.num_planes > 1;
    nyav2::CdefSearchInput const search{
        .params = ours.input.params,
        .deblocked = source_of(src),
        .source = source_of(target),
        .mi = ours.facts,
        .luma = luma,
        .chroma = has_chroma ? std::span<nyav2::CdefStrengthPair const>(chroma)
                             : std::span<nyav2::CdefStrengthPair const>(),
        .block_step = 1,
    };
    int const unit_rows = nyav2::cdef_unit_rows(mode.mi_rows);
    int const unit_cols = nyav2::cdef_unit_cols(mode.mi_cols);
    size_t const units = static_cast<size_t>(unit_rows) * static_cast<size_t>(unit_cols);
    size_t const class_size = luma.size() + search.chroma.size();
    size_t const size = nyav2::cdef_unit_stats_size(luma.size(), search.chroma.size());
    std::vector<nyav2::CdefBlockAnalysis> analysis(
        nyav2::cdef_block_count(mode.mi_rows, mode.mi_cols)
    );
    std::vector<uint64_t> stats(units * size, ~uint64_t{0});
    for (int row = 0; row < unit_rows; ++row) {
        for (int col = 0; col < unit_cols; ++col) {
            size_t const unit = (static_cast<size_t>(row) * static_cast<size_t>(unit_cols))
                                + static_cast<size_t>(col);
            nyav2::cdef_search_unit(
                search,
                row,
                col,
                analysis,
                std::span(stats).subspan(unit * size, size)
            );
        }
    }

    CdefFrameInput reusing = ours.input;
    reusing.analysis = analysis;
    std::array<Plane, 3> reused{src[0], src[1], src[2]};
    nyav2::cdef_filter_unit_rows(reusing, source_of(src), destination_of(reused), 0, unit_rows);
    for (int plane = 0; plane < spec.format.num_planes; ++plane) {
        auto const i = static_cast<size_t>(plane);
        CHECK(rows_equal(reused[i], whole[i], {0, whole[i].height}));
    }

    std::vector<int8_t> const first(units, 0);
    for (size_t j = 0; j < luma.size(); ++j) {
        size_t const k = j % chroma.size();
        CdefFrameInput one = ours.input;
        one.params.on_skip_txfm = true;
        one.params.strength_count = 1;
        one.params.strengths[0] = {
            .y_pri = luma[j].primary,
            .y_sec = luma[j].secondary,
            .uv_pri = chroma[k].primary,
            .uv_sec = chroma[k].secondary,
        };
        one.unit_idx = first;
        std::array<Plane, 3> filtered{src[0], src[1], src[2]};
        nyav2::cdef_filter_unit_rows(one, source_of(src), destination_of(filtered), 0, unit_rows);
        std::vector<uint64_t> want_luma(units * nyav2::cdef_block_classes, 0);
        std::vector<uint64_t> want_chroma(units * nyav2::cdef_block_classes, 0);
        for (int r = 0; r < mode.mi_rows; r += 2) {
            for (int c = 0; c < mode.mi_cols; c += 2) {
                size_t const unit = (static_cast<size_t>(r / nyav2::cdef_unit_mi)
                                     * static_cast<size_t>(unit_cols))
                                    + static_cast<size_t>(c / nyav2::cdef_unit_mi);
                size_t const slot = (unit * nyav2::cdef_block_classes)
                                    + (block_facts(mode, r, c).all_skip ? 1U : 0U);
                want_luma[slot] += block_error(filtered[0], target[0], c * 4, r * 4, 8, 8);
                for (size_t plane = 1; has_chroma && plane < 3; ++plane) {
                    want_chroma[slot] += block_error(
                        filtered[plane],
                        target[plane],
                        (c * 4) >> spec.format.sub_x,
                        (r * 4) >> spec.format.sub_y,
                        8 >> spec.format.sub_x,
                        8 >> spec.format.sub_y
                    );
                }
            }
        }
        for (size_t slot = 0; slot < want_luma.size(); ++slot) {
            size_t const base = ((slot / nyav2::cdef_block_classes) * size)
                                + ((slot % nyav2::cdef_block_classes) * class_size);
            CHECK(stats[base + j] == want_luma[slot]);
            if (has_chroma) {
                CHECK(stats[base + luma.size() + k] == want_chroma[slot]);
            }
            ++cov.searched_sums;
            cov.searched_skip_sums += slot % 2 == 1 && want_luma[slot] != 0 ? 1 : 0;
        }
    }
}

void check_frame(std::mt19937& rng, Spec const& spec, Coverage& cov) {
    ModeInfo const mode = make_mode_info(rng, spec);
    std::array<Plane, 3> const src = make_planes(rng, spec, mode);
    std::array<Plane, 3> const expected = run_avm(spec, mode, src);
    Ours const ours(spec, mode);
    count_coverage(spec, mode, src, cov);
    for (size_t i = 0; i < 3; ++i) {
        for (size_t k = 0; k < expected[i].data.size(); ++k) {
            cov.changed_samples += expected[i].data[k] != src[i].data[k] ? 1 : 0;
        }
    }
    int const unit_rows = nyav2::cdef_unit_rows(mode.mi_rows);

    // The whole frame in one call.
    std::array<Plane, 3> whole{src[0], src[1], src[2]};
    for (Plane& plane : whole) {
        std::ranges::fill(plane.data, poison);
    }
    nyav2::cdef_filter_unit_rows(ours.input, source_of(src), destination_of(whole), 0, unit_rows);
    for (int plane = 0; plane < spec.format.num_planes; ++plane) {
        auto const i = static_cast<size_t>(plane);
        CHECK(rows_equal(whole[i], expected[i], {0, whole[i].height}));
    }
    // One frame in three: the check filters the frame once per candidate strength.
    if (cov.frames++ % 3 == 0) {
        check_search(spec, mode, ours, src, whole, cov);
    }

    // Chunks of unit rows: written rows match, nothing else is written, nothing but the read
    // rows is read.
    int first = 0;
    while (first < unit_rows) {
        ChunkRows const chunk_rows{
            .first = first,
            .count = std::min(1 + static_cast<int>(rng() % 3U), unit_rows - first),
        };
        std::array<Plane, 3> const chunk = run_chunk(rng, spec, ours, src, chunk_rows);
        for (int plane = 0; plane < spec.format.num_planes; ++plane) {
            auto const i = static_cast<size_t>(plane);
            CdefRowRange const writes = nyav2::cdef_written_rows(
                ours.input.params,
                plane,
                chunk_rows.first,
                chunk_rows.count
            );
            CHECK(rows_equal(chunk[i], expected[i], writes));
            CHECK(untouched_outside(chunk[i], writes));
        }
        if (first > 0) {
            ++cov.cross_row_chunks;
        }
        count_edge_reads(rng, spec, ours, src, chunk_rows, cov);
        first += chunk_rows.count;
    }
}

// ----- Frame generators ---------------------------------------------------------------------

// A frame of random size with random strengths and mode info. With `tiles`, it is large enough
// for several superblocks and carries a random tile layout.
Spec random_spec(std::mt19937& rng, BitDepth depth, size_t format_index, bool tiles) {
    Spec spec;
    spec.depth = depth;
    spec.format_index = format_index;
    spec.format = formats[format_index];
    spec.tiles = tiles;
    spec.sb_mi = std::array<int, 3>{16, 32, 64}[rng() % 3U];
    int const max_size = tiles ? spec.sb_mi * 4 * 3 : 150;
    int const min_size = tiles ? (spec.sb_mi * 4) + 1 : 1;
    auto const size = [&] {
        return min_size + static_cast<int>(rng() % static_cast<unsigned>(max_size - min_size + 1));
    };
    spec.pic_width = size();
    spec.pic_height = tiles ? std::min(size(), 280) : size();
    spec.damping = 3 + static_cast<int>(rng() % 4U);
    spec.on_skip_txfm = (rng() & 1U) != 0;
    spec.strength_count = 1 + static_cast<int>(rng() % 8U);
    for (CdefStrengths& strength : spec.strengths) {
        strength = random_strength(rng);
    }
    spec.idx_none = std::array<double, 3>{0.0, 0.2, 0.7}[rng() % 3U];
    spec.skip_chance = std::array<double, 4>{0.0, 0.3, 0.8, 1.0}[rng() % 4U];
    spec.lossless_chance = std::array<double, 3>{0.0, 0.1, 0.5}[rng() % 3U];
    spec.sdp = (rng() & 1U) != 0;
    return spec;
}

// A frame in which every one of the 64 strength combinations of `base` .. `base + 7` is used by
// several units, for each plane type. Over the eight bases every pair of primary and secondary
// strength is used at each damping value.
Spec sweep_spec(BitDepth depth, size_t format_index, int damping, int base) {
    Spec spec;
    spec.depth = depth;
    spec.format_index = format_index;
    spec.format = formats[format_index];
    spec.pic_width = 192;
    spec.pic_height = 192;
    spec.damping = damping;
    spec.on_skip_txfm = true;
    spec.strength_count = nyav2::cdef_max_strengths;
    spec.skip_chance = 0.1;
    spec.sequential_idx = true;
    spec.sdp = true;
    for (int k = 0; k < nyav2::cdef_max_strengths; ++k) {
        int const y = ((base * 8) + k) % 64;
        int const uv = ((y * 13) + 7) % 64;
        spec.strengths[static_cast<size_t>(k)] = {
            .y_pri = y / 4,
            .y_sec = sec_values[static_cast<size_t>(y % 4)],
            .uv_pri = uv / 4,
            .uv_sec = sec_values[static_cast<size_t>(uv % 4)],
        };
    }
    return spec;
}

// ----- Checks of the interface itself -------------------------------------------------------

void check_args_valid() {
    ModeInfo const mode = [] {
        std::mt19937 rng(1);
        Spec spec;
        spec.pic_width = 64;
        spec.pic_height = 128;
        spec.format = formats[0];
        spec.strength_count = 1;
        return make_mode_info(rng, spec);
    }();
    Spec spec;
    spec.pic_width = 64;
    spec.pic_height = 128;
    spec.format = formats[0];
    spec.strength_count = 1;
    Ours const ours(spec, mode);
    std::mt19937 rng(2);
    std::array<Plane, 3> src = make_planes(rng, spec, mode);
    std::array<Plane, 3> dst = make_planes(rng, spec, mode);
    auto const valid = [&](CdefFrameInput const& input, int first, int count) {
        return nyav2::cdef_args_valid(input, source_of(src), destination_of(dst), first, count);
    };
    CHECK(valid(ours.input, 0, 1));
    CHECK(valid(ours.input, 0, 2));
    CHECK(!valid(ours.input, 0, 3));
    CHECK(!valid(ours.input, -1, 1));
    CHECK(nyav2::cdef_args_valid(ours.input, source_of(src), destination_of(src), 0, 1) == false);
    CdefFrameInput bad = ours.input;
    bad.params.strength_count = 9;
    CHECK(!valid(bad, 0, 1));
    bad = ours.input;
    bad.params.damping = 7;
    CHECK(!valid(bad, 0, 1));
    bad = ours.input;
    bad.params.mi_rows = 15;
    CHECK(!valid(bad, 0, 1));
    bad = ours.input;
    bad.unit_idx = bad.unit_idx.first(0);
    CHECK(!valid(bad, 0, 1));
    std::array<int, 1> const starts{0};
    bad = ours.input;
    bad.params.tile_mi_row_starts = starts;
    CHECK(!valid(bad, 0, 1));
    // Row ranges of the schedule: consecutive ranges write disjoint rows and together cover the
    // plane, and the reach is two rows.
    CdefFrameParams const& p = ours.input.params;
    CHECK(nyav2::cdef_written_rows(p, 0, 0, 1) == CdefRowRange(0, 64));
    CHECK(nyav2::cdef_read_rows(p, 0, 0, 1) == CdefRowRange(0, 66));
    CHECK(nyav2::cdef_written_rows(p, 1, 0, 1) == CdefRowRange(0, 32));
    CHECK(nyav2::cdef_read_rows(p, 1, 0, 1) == CdefRowRange(0, 34));
    CHECK(nyav2::cdef_written_rows(p, 0, 1, 1) == CdefRowRange(64, 128));
    CHECK(nyav2::cdef_read_rows(p, 0, 1, 1) == CdefRowRange(62, 128));
    CHECK(nyav2::cdef_read_rows(p, 1, 1, 1) == CdefRowRange(30, 64));
}

void check_coverage(Coverage const& cov) {
    auto const hit = [](long count, char const* what) {
        if (count == 0) {
            std::println(stderr, "coverage: never reached: {}", what);
        }
        CHECK(count > 0);
    };
    hit(cov.changed_samples, "samples changed by CDEF");
    hit(cov.no_idx, "unit without cdef_idx");
    hit(cov.skipped, "all-skip block left alone");
    hit(cov.skip_filtered, "all-skip block filtered with cdef_on_skip_txfm");
    hit(cov.lossless_luma, "lossless luma block");
    hit(cov.lossless_chroma_only, "lossless chroma, filtered luma");
    hit(cov.var_zero, "variance 0");
    hit(cov.var_small, "variance below 64");
    hit(cov.var_mid, "variance index 1 to 11");
    hit(cov.var_clamped, "variance index clamped to 12");
    hit(cov.dir_forced_zero, "direction forced to 0");
    hit(cov.uv_dir_mapped, "chroma direction mapped");
    hit(cov.tile_cut, "block next to a tile boundary");
    hit(cov.edge_block, "block in a cut unit");
    hit(cov.read_above_needed, "row above a range changes the result");
    hit(cov.read_below_needed, "row below a range changes the result");
    hit(cov.cross_row_chunks, "chunk that does not start at the top");
    hit(cov.searched_sums, "sum of a strength search");
    hit(cov.searched_skip_sums, "sum of a strength search over all-skip blocks");
    for (size_t k = 0; k < 4; ++k) {
        hit(cov.luma_kinds[k], "luma filter kind");
        hit(cov.chroma_kinds[k], "chroma filter kind");
    }
    for (size_t uv = 0; uv < 2; ++uv) {
        for (size_t pri = 0; pri < 16; ++pri) {
            for (size_t sec = 0; sec < 4; ++sec) {
                hit(cov.strength_hits[uv][pri][sec], "strength pair");
            }
        }
    }
    for (auto const& per_format : cov.damping_hits) {
        for (auto const& per_depth : per_format) {
            for (long const count : per_depth) {
                hit(count, "damping value per format and depth");
            }
        }
    }
}

} // namespace

int main() {
    std::mt19937 rng(20260909);
    Coverage cov;
    check_args_valid();
    for (BitDepth const depth : depths) {
        for (size_t format = 0; format < formats.size(); ++format) {
            for (int round = 0; round < 30; ++round) {
                check_frame(rng, random_spec(rng, depth, format, false), cov);
            }
            for (int round = 0; round < 6; ++round) {
                check_frame(rng, random_spec(rng, depth, format, true), cov);
            }
            for (int damping = 3; damping <= 6; ++damping) {
                for (int base = 0; base < 8; ++base) {
                    check_frame(rng, sweep_spec(depth, format, damping, base), cov);
                }
            }
        }
    }
    check_coverage(cov);
    return check_result();
}
