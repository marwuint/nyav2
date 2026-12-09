#include "Bitstream/frame_header.hpp"
#include "Filter/ccso_frame.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <vector>

extern "C" {
#include "av2/common/av2_common_int.h"
#include "av2/common/ccso.h"
#include "config/av2_rtcd.h"
}

// AVM's ccso.o reaches the SIMD dispatch pointers; defining them here keeps the linker from
// pulling in av2_rtcd.o and with it every optional AVM dependency (tflite). They point at the C
// kernels, which is what `ccso_frame` should run for the comparison.
extern "C" {
// NOLINTBEGIN(readability-identifier-naming)
decltype(&ccso_filter_block_hbd_wo_buf_c) ccso_filter_block_hbd_wo_buf =
    ccso_filter_block_hbd_wo_buf_c;
decltype(&ccso_filter_block_hbd_wo_buf_bo_only_c) ccso_filter_block_hbd_wo_buf_bo_only =
    ccso_filter_block_hbd_wo_buf_bo_only_c;
// NOLINTEND(readability-identifier-naming)
}

namespace {

using nyav2::BitDepth;
using nyav2::CcsoPlaneParams;
using nyav2::Sample;

constexpr std::array<BitDepth, 3> depths{BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};

enum class Format : uint8_t {
    Mono,
    Yuv420,
    Yuv422,
    Yuv444,
};
constexpr std::array<Format, 4>
    formats{Format::Mono, Format::Yuv420, Format::Yuv422, Format::Yuv444};

int sub_x_of(Format format) {
    return format == Format::Yuv420 || format == Format::Yuv422 ? 1 : 0;
}

int sub_y_of(Format format) {
    return format == Format::Yuv420 ? 1 : 0;
}

int plane_count(Format format) {
    return format == Format::Mono ? 1 : 3;
}

// What the random scenarios reached. The test fails when a branch of the frame process was
// never exercised, which would mean the generator stopped reaching it.
struct Coverage {
    std::array<int, 7> support_modified{}; // samples changed, by ccso_ext_filter
    std::array<int, 7> band_log2_scenarios{}; // by ccso_max_band_log2
    std::array<int, 2> bo_only_scenarios{};
    std::array<int, 2> edge_clf_scenarios{};
    std::array<int, 3> depth_scenarios{};
    std::array<int, 4> format_scenarios{};
    std::array<int, 3> sb_log2_scenarios{}; // 6, 7, 8
    std::array<int, 3> unit_log2_scenarios{}; // 6, 7, 8
    int unit_larger_than_sb = 0;
    int unit_equals_sb = 0;
    int multi_tile = 0;
    int tile_changes_output = 0;
    int tiles_off_multi_tile = 0;
    int lossless_scenarios = 0;
    int lossless_changes_output = 0;
    int chroma_lossless_differs = 0; // a chroma map that is not the luma map
    int bru_scenarios = 0;
    int bru_changes_output = 0;
    int flags_change_output = 0;
    int flags_mixed = 0; // some units on, some off, in one plane
    int unaligned_width = 0; // picture width not a multiple of 8
    int unaligned_height = 0;
    int partial_superblock = 0;
    int row_extent_checks = 0;
    int shuffled_rows_checks = 0;
    int plane_off_scenarios = 0;
};

Coverage coverage;

// ----- Scenarios ----------------------------------------------------------------------------

struct PlaneScenario {
    CcsoPlaneParams params;
    std::vector<uint8_t> unit_flags; // unit_cols * unit_rows
    std::vector<uint8_t> lossless; // mi_cols * mi_rows
};

// One random picture with everything CCSO reads, in the form both implementations take.
struct Scenario {
    BitDepth depth = BitDepth::Ten;
    Format format = Format::Yuv420;
    int width = 0; // cropped luma size
    int height = 0;
    int mi_cols = 0;
    int mi_rows = 0;
    int sb_log2 = 6;
    bool unit_matches_sb = false;
    bool across_tiles_off = false; // disable_loopfilters_across_tiles
    int unit_log2 = 8;
    std::vector<int> col_starts_sb; // tile starts in superblocks, ending with the superblock count
    std::vector<int> row_starts_sb;
    std::vector<int> col_starts_mi;
    std::vector<int> row_starts_mi;
    bool use_sdp = false;
    bool use_lossless = false;
    std::array<bool, MAX_SEGMENTS> lossless_segment{};
    std::vector<uint8_t> segment_ids; // per mode info unit
    std::vector<int> chroma_start; // per mode info unit: index of the unit that holds its chroma
    bool use_bru = false;
    std::vector<uint8_t> sb_active; // sb_cols * sb_rows
    std::array<std::optional<PlaneScenario>, 3> planes;
    std::vector<uint16_t> luma; // CurrFrame[0], mi_cols * 4 by mi_rows * 4
    std::array<std::vector<uint16_t>, 3> cdef; // CdefFrame
    std::array<int, 3> widths{};
    std::array<int, 3> heights{};

    [[nodiscard]] int luma_width() const {
        return mi_cols * 4;
    }

    [[nodiscard]] int luma_height() const {
        return mi_rows * 4;
    }

    [[nodiscard]] int sb_mi_log2() const {
        return sb_log2 - 2;
    }

    [[nodiscard]] int sb_cols() const {
        return col_starts_sb.back();
    }

    [[nodiscard]] int sb_rows() const {
        return row_starts_sb.back();
    }

    [[nodiscard]] int unit_cols() const {
        return ((luma_width()) + (1 << unit_log2) - 1) >> unit_log2;
    }

    [[nodiscard]] int unit_rows() const {
        return ((luma_height()) + (1 << unit_log2) - 1) >> unit_log2;
    }
};

enum class Kind : uint8_t {
    Uniform,
    Narrow,
    Flat,
    Extremes,
    Count,
};

void fill(std::mt19937& rng, Kind kind, int max, int spread, std::vector<uint16_t>& samples) {
    std::uniform_int_distribution<int> any(0, max);
    int const base = any(rng);
    std::uniform_int_distribution<int> near(-spread, spread);
    for (uint16_t& sample : samples) {
        switch (kind) {
        case Kind::Uniform:
            sample = static_cast<uint16_t>(any(rng));
            break;
        case Kind::Narrow:
            sample = static_cast<uint16_t>(std::clamp(base + near(rng), 0, max));
            break;
        case Kind::Flat:
            sample = static_cast<uint16_t>(base);
            break;
        case Kind::Extremes:
            sample = static_cast<uint16_t>(any(rng) % 2 == 0 ? 0 : max);
            break;
        case Kind::Count:
            break;
        }
    }
}

int pick(std::mt19937& rng, int low, int high) {
    return std::uniform_int_distribution<int>(low, high)(rng);
}

bool chance(std::mt19937& rng, int percent) {
    return pick(rng, 0, 99) < percent;
}

// Random tile starts in superblocks: `count` tiles over `sbs` superblocks.
std::vector<int> random_tile_starts(std::mt19937& rng, int sbs, bool several = false) {
    int const tiles = !several && chance(rng, 40)
                          ? 1
                          : pick(rng, several ? std::min(sbs, 2) : 1, std::min(sbs, 5));
    std::vector<int> starts{0};
    if (tiles > 1) {
        std::vector<int> cuts(static_cast<size_t>(sbs - 1));
        std::iota(cuts.begin(), cuts.end(), 1);
        std::shuffle(cuts.begin(), cuts.end(), rng);
        cuts.resize(static_cast<size_t>(tiles - 1));
        std::sort(cuts.begin(), cuts.end());
        starts.insert(starts.end(), cuts.begin(), cuts.end());
    }
    starts.push_back(sbs);
    return starts;
}

// CcsoPlaneParams the way the frame header holds them, randomly legal, with the fields the
// caller pins left alone: a negative argument means random.
CcsoPlaneParams random_params(
    std::mt19937& rng,
    int bo_only,
    int scale_idx,
    int quant_idx,
    int ext_filter,
    int edge_clf,
    int max_band_log2
) {
    CcsoPlaneParams params;
    params.bo_only = bo_only < 0 ? chance(rng, 25) : bo_only != 0;
    params.scale_idx = static_cast<uint8_t>(scale_idx < 0 ? pick(rng, 0, 3) : scale_idx);
    if (!params.bo_only) {
        params.quant_idx = static_cast<uint8_t>(quant_idx < 0 ? pick(rng, 0, 3) : quant_idx);
        params.ext_filter = static_cast<uint8_t>(ext_filter < 0 ? pick(rng, 0, 6) : ext_filter);
        if (nyav2::ccso_quant_sz[params.scale_idx][params.quant_idx] != 0) {
            params.edge_clf = edge_clf < 0 ? chance(rng, 50) : edge_clf != 0;
        }
    }
    int const band_limit = params.bo_only ? 6 : 3;
    params.max_band_log2 =
        static_cast<uint8_t>(max_band_log2 < 0 ? pick(rng, 0, band_limit) : max_band_log2);
    nyav2::CcsoPlaneSyntax const syntax{
        .bo_only = params.bo_only,
        .scale_idx = params.scale_idx,
        .quant_idx = params.quant_idx,
        .ext_filter = params.ext_filter,
        .edge_clf = params.edge_clf,
        .max_band_log2 = params.max_band_log2,
        .offset_idx = {},
    };
    size_t const count = nyav2::ccso_coded_offset_count(syntax);
    for (size_t i = 0; i < count; ++i) {
        // Mostly large offsets, so a clipped sample is common.
        params.offset_idx[i] = static_cast<uint8_t>(pick(rng, 0, 7));
    }
    return params;
}

nyav2::CcsoPlaneSyntax syntax_of(CcsoPlaneParams const& params) {
    return {
        .bo_only = params.bo_only,
        .scale_idx = params.scale_idx,
        .quant_idx = params.quant_idx,
        .ext_filter = params.ext_filter,
        .edge_clf = params.edge_clf,
        .max_band_log2 = params.max_band_log2,
        .offset_idx = params.offset_idx,
    };
}

// What a scenario's generator may pin.
struct Pins {
    int bo_only = -1;
    int scale_idx = -1;
    int quant_idx = -1;
    int ext_filter = -1;
    int edge_clf = -1;
    int max_band_log2 = -1;
    int size_class = -1; // 0 small, 1 medium, 2 large
    int sb_log2 = -1;
    bool tiles = false; // loop filters stop at tile edges, with several tiles where the size allows
};

Scenario make_scenario(std::mt19937& rng, BitDepth depth, Format format, Pins const& pins) {
    Scenario s;
    s.depth = depth;
    s.format = format;
    int const size_class = pins.size_class < 0 ? pick(rng, 0, 2) : pins.size_class;
    auto const size = [&]() {
        switch (size_class) {
        case 0:
            return pick(rng, 1, 40);
        case 1:
            return pick(rng, 41, 150);
        default:
            return pick(rng, 151, 330);
        }
    };
    s.width = size();
    s.height = size();
    // MiCols and MiRows of 5.9: the picture rounded up to 8 luma samples.
    s.mi_cols = 2 * ((s.width + 7) >> 3);
    s.mi_rows = 2 * ((s.height + 7) >> 3);
    s.sb_log2 = pins.sb_log2 < 0 ? pick(rng, 6, 8) : pins.sb_log2;
    s.unit_matches_sb = chance(rng, 30);
    s.across_tiles_off = pins.tiles || chance(rng, 50);
    int const sb_mi = 1 << s.sb_mi_log2();
    s.col_starts_sb = random_tile_starts(rng, (s.mi_cols + sb_mi - 1) / sb_mi, pins.tiles);
    s.row_starts_sb = random_tile_starts(rng, (s.mi_rows + sb_mi - 1) / sb_mi, pins.tiles);
    for (int start : s.col_starts_sb) {
        s.col_starts_mi.push_back(std::min(start << s.sb_mi_log2(), s.mi_cols));
    }
    for (int start : s.row_starts_sb) {
        s.row_starts_mi.push_back(std::min(start << s.sb_mi_log2(), s.mi_rows));
    }

    int const sub_x = sub_x_of(format);
    int const sub_y = sub_y_of(format);
    for (int plane = 0; plane < 3; ++plane) {
        s.widths[static_cast<size_t>(plane)] = (s.luma_width()) >> (plane == 0 ? 0 : sub_x);
        s.heights[static_cast<size_t>(plane)] = (s.luma_height()) >> (plane == 0 ? 0 : sub_y);
    }

    // The unit size: ours against AVM's, below, once AVM's common struct exists. Here ours
    // decides, and `check_unit_size` makes AVM agree.
    s.unit_log2 = nyav2::ccso_luma_size_log2(
        s.sb_log2,
        s.unit_matches_sb,
        s.col_starts_mi,
        s.row_starts_mi
    );

    size_t const mi_count = static_cast<size_t>(s.mi_cols) * static_cast<size_t>(s.mi_rows);
    s.use_sdp = chance(rng, 50);
    s.use_lossless = chance(rng, 35);
    s.segment_ids.resize(mi_count);
    s.chroma_start.resize(mi_count);
    for (bool& lossless : s.lossless_segment) {
        lossless = s.use_lossless && chance(rng, 50);
    }
    for (size_t i = 0; i < mi_count; ++i) {
        s.segment_ids[i] = static_cast<uint8_t>(pick(rng, 0, MAX_SEGMENTS - 1));
        s.chroma_start[i] = pick(rng, 0, static_cast<int>(mi_count) - 1);
    }
    s.use_bru = chance(rng, 30);
    s.sb_active.resize(static_cast<size_t>(s.sb_cols()) * static_cast<size_t>(s.sb_rows()));
    for (uint8_t& active : s.sb_active) {
        active = chance(rng, 70) ? 1 : 0;
    }

    int const flag_density = std::array{50, 90, 10, 100}[static_cast<size_t>(pick(rng, 0, 3))];
    for (int plane = 0; plane < plane_count(format); ++plane) {
        // A chroma plane is occasionally off, which leaves it alone.
        if (chance(rng, 15)) {
            continue;
        }
        PlaneScenario p;
        p.params = random_params(
            rng,
            pins.bo_only,
            pins.scale_idx,
            pins.quant_idx,
            pins.ext_filter,
            pins.edge_clf,
            pins.max_band_log2
        );
        p.unit_flags.resize(
            static_cast<size_t>(s.unit_cols()) * static_cast<size_t>(s.unit_rows())
        );
        for (uint8_t& flag : p.unit_flags) {
            flag = chance(rng, flag_density) ? 1 : 0;
        }
        p.lossless.assign(mi_count, 0);
        for (size_t i = 0; i < mi_count; ++i) {
            size_t const source =
                plane > 0 && s.use_sdp ? static_cast<size_t>(s.chroma_start[i]) : i;
            p.lossless[i] = s.lossless_segment[s.segment_ids[source]] ? 1 : 0;
        }
        s.planes[static_cast<size_t>(plane)] = std::move(p);
    }

    int const max = nyav2::max_sample(depth);
    int const quant_step =
        s.planes[0]
            ? nyav2::ccso_quant_sz[s.planes[0]->params.scale_idx][s.planes[0]->params.quant_idx]
            : 40;
    auto const luma_kind = static_cast<Kind>(pick(rng, 0, static_cast<int>(Kind::Count) - 1));
    s.luma.resize(mi_count * 16);
    fill(rng, luma_kind, max, (2 * quant_step) + 3, s.luma);
    for (size_t plane = 0; plane < 3; ++plane) {
        s.cdef[plane].resize(
            static_cast<size_t>(s.widths[plane]) * static_cast<size_t>(s.heights[plane])
        );
        auto const kind = static_cast<Kind>(pick(rng, 0, static_cast<int>(Kind::Count) - 1));
        fill(rng, kind, max, 40, s.cdef[plane]);
    }
    return s;
}

// ----- AVM -----------------------------------------------------------------------------------

// ccso_offset and ccso_scale of `setup_ccso` in av2/decoder/decodeframe.c.
constexpr std::array<int, 8> avm_offset{0, 1, -1, 3, -3, 7, -7, -10};
constexpr std::array<int, 4> avm_scale{1, 2, 3, 4};

struct AvmFrame {
    std::unique_ptr<AV2_COMMON> cm = std::make_unique<AV2_COMMON>();
    std::unique_ptr<MACROBLOCKD> xd = std::make_unique<MACROBLOCKD>();
    std::vector<MB_MODE_INFO> infos;
    std::vector<MB_MODE_INFO*> grid;
};

// Sets up the parts of AV2_COMMON that `ccso_frame` reads. `setup_ccso` is static, so the
// offset table is filled by the same loop as the decoder's, from the syntax elements.
void setup_avm(AvmFrame& avm, Scenario const& s) {
    AV2_COMMON& cm = *avm.cm;
    int const sub_x = sub_x_of(s.format);
    int const sub_y = sub_y_of(s.format);
    cm.seq_params.bit_depth = static_cast<avm_bit_depth_t>(nyav2::bit_count(s.depth));
    cm.seq_params.monochrome = s.format == Format::Mono ? 1 : 0;
    cm.seq_params.subsampling_x = sub_x;
    cm.seq_params.subsampling_y = sub_y;
    cm.seq_params.enable_sdp = s.use_sdp ? 1 : 0;
    cm.seq_params.disable_loopfilters_across_tiles = s.across_tiles_off ? 1 : 0;
    cm.seq_params.ccso_unit_matches_sb_size = s.unit_matches_sb ? 1 : 0;
    cm.mib_size_log2 = s.sb_mi_log2();
    cm.mi_params.mi_cols = s.mi_cols;
    cm.mi_params.mi_rows = s.mi_rows;
    cm.mi_params.mi_stride = s.mi_cols;
    cm.tiles.cols = static_cast<int>(s.col_starts_sb.size()) - 1;
    cm.tiles.rows = static_cast<int>(s.row_starts_sb.size()) - 1;
    for (size_t i = 0; i < s.col_starts_sb.size(); ++i) {
        cm.tiles.col_start_sb[i] = s.col_starts_sb[i];
    }
    for (size_t i = 0; i < s.row_starts_sb.size(); ++i) {
        cm.tiles.row_start_sb[i] = s.row_starts_sb[i];
    }
    cm.bru.enabled = s.use_bru ? 1 : 0;
    cm.bridge_frame_info.is_bridge_frame = 0;
    bool any_lossless = false;
    for (int segment = 0; segment < MAX_SEGMENTS; ++segment) {
        cm.features.lossless_segment[segment] = s.lossless_segment[static_cast<size_t>(segment)];
        any_lossless = any_lossless || s.lossless_segment[static_cast<size_t>(segment)];
    }
    cm.features.has_lossless_segment = any_lossless;

    size_t const mi_count = static_cast<size_t>(s.mi_cols) * static_cast<size_t>(s.mi_rows);
    avm.infos.assign(mi_count, MB_MODE_INFO{});
    avm.grid.assign(mi_count, nullptr);
    for (int row = 0; row < s.mi_rows; ++row) {
        for (int col = 0; col < s.mi_cols; ++col) {
            auto const i = static_cast<size_t>((row * s.mi_cols) + col);
            MB_MODE_INFO& info = avm.infos[i];
            info.segment_id = s.segment_ids[i] & 15U;
            info.region_type = INTRA_REGION;
            info.chroma_ref_info.is_chroma_ref = 1;
            info.chroma_mi_row_start = s.chroma_start[i] / s.mi_cols;
            info.chroma_mi_col_start = s.chroma_start[i] % s.mi_cols;
            int const sb_row = row >> s.sb_mi_log2();
            int const sb_col = col >> s.sb_mi_log2();
            bool const active =
                !s.use_bru
                || s.sb_active[static_cast<size_t>((sb_row * s.sb_cols()) + sb_col)] != 0;
            info.sb_active_mode = active ? BRU_ACTIVE_SB : BRU_INACTIVE_SB;
            info.local_ccso_blk_flag = active ? 1 : 0;
            avm.grid[i] = &info;
        }
    }
    cm.mi_params.mi_grid_base = avm.grid.data();

    // The CCSO flag lives in the mode info at the corner of its unit.
    int const unit_mi = 1 << (s.unit_log2 - 2);
    for (size_t plane = 0; plane < 3; ++plane) {
        if (!s.planes[plane]) {
            continue;
        }
        PlaneScenario const& p = *s.planes[plane];
        for (int unit_row = 0; unit_row < s.unit_rows(); ++unit_row) {
            for (int unit_col = 0; unit_col < s.unit_cols(); ++unit_col) {
                MB_MODE_INFO& info = avm.infos[static_cast<size_t>(
                    (unit_row * unit_mi * s.mi_cols) + (unit_col * unit_mi)
                )];
                uint8_t const flag =
                    p.unit_flags[static_cast<size_t>((unit_row * s.unit_cols()) + unit_col)];
                if (plane == 0) {
                    info.ccso_blk_y = flag & 1U;
                } else if (plane == 1) {
                    info.ccso_blk_u = flag & 1U;
                } else {
                    info.ccso_blk_v = flag & 1U;
                }
            }
        }
        CcsoInfo& ccso = cm.ccso_info;
        CcsoPlaneParams const& params = p.params;
        ccso.ccso_enable[plane] = true;
        ccso.ccso_bo_only[plane] = params.bo_only ? 1 : 0;
        ccso.scale_idx[plane] = params.scale_idx;
        ccso.quant_idx[plane] = params.quant_idx;
        ccso.ext_filter_support[plane] = params.ext_filter;
        ccso.edge_clf[plane] = params.edge_clf ? 1 : 0;
        ccso.max_band_log2[plane] = params.max_band_log2;
        // The loops of setup_ccso.
        int const max_band = 1 << params.max_band_log2;
        int const edge_intervals = edge_clf_to_edge_interval[params.edge_clf ? 1 : 0];
        int const intervals = params.bo_only ? 1 : edge_intervals;
        size_t next = 0;
        for (int d0 = 0; d0 < intervals; ++d0) {
            for (int d1 = 0; d1 < intervals; ++d1) {
                for (int band = 0; band < max_band; ++band) {
                    int const lut = (band << 4) + (d0 << 2) + d1;
                    ccso.filter_offset[plane][lut] = static_cast<int8_t>(
                        avm_offset[params.offset_idx[next]] * avm_scale[params.scale_idx]
                    );
                    ++next;
                }
            }
        }
    }
    for (int plane = 0; plane < 3; ++plane) {
        avm.xd->plane[plane].subsampling_x = plane == 0 ? 0 : sub_x;
        avm.xd->plane[plane].subsampling_y = plane == 0 ? 0 : sub_y;
    }
}

// AVM's `ccso_frame` on the picture. `planes` holds CdefFrame and is modified.
void run_avm(Scenario const& s, std::array<std::vector<uint16_t>, 3>& planes) {
    AvmFrame avm;
    setup_avm(avm, s);
    // The unit size AVM derives is the one the scenario assumed, from the same tile layout.
    CHECK(
        get_ccso_unit_size_log2_adaptive_tile(avm.cm.get(), s.sb_log2, CCSO_BLK_SIZE) == s.unit_log2
    );

    YV12_BUFFER_CONFIG frame{};
    frame.y_width = s.luma_width();
    frame.y_height = s.luma_height();
    frame.y_crop_width = s.width;
    frame.y_crop_height = s.height;
    frame.uv_width = s.widths[1];
    frame.uv_height = s.heights[1];
    frame.uv_crop_width = (s.width + sub_x_of(s.format)) >> sub_x_of(s.format);
    frame.uv_crop_height = (s.height + sub_y_of(s.format)) >> sub_y_of(s.format);
    // A stride larger than the width, so a wrong stride shows.
    frame.y_stride = s.luma_width() + 16;
    frame.uv_stride = s.widths[1] + 16;
    std::array<std::vector<uint16_t>, 3> padded;
    for (size_t plane = 0; plane < 3; ++plane) {
        int const stride = plane == 0 ? frame.y_stride : frame.uv_stride;
        padded[plane].assign(
            static_cast<size_t>(stride) * static_cast<size_t>(s.heights[plane]),
            0xBEEF
        );
        for (int y = 0; y < s.heights[plane]; ++y) {
            std::copy_n(
                planes[plane].data()
                    + (static_cast<size_t>(y) * static_cast<size_t>(s.widths[plane])),
                s.widths[plane],
                padded[plane].data() + (static_cast<size_t>(y) * static_cast<size_t>(stride))
            );
        }
        frame.buffers[plane] = padded[plane].data();
    }

    // The decoder copies the luma it saved before CDEF into a buffer with a border of
    // CCSO_PADDING_SIZE and replicates the edge samples (decodeframe.c).
    int const stride_ext = s.luma_width() + (CCSO_PADDING_SIZE << 1);
    std::vector<uint16_t> ext_rec_y(
        static_cast<size_t>(stride_ext)
        * static_cast<size_t>(s.luma_height() + (CCSO_PADDING_SIZE << 1))
    );
    for (int y = 0; y < s.luma_height(); ++y) {
        std::copy_n(
            s.luma.data() + (static_cast<size_t>(y) * static_cast<size_t>(s.luma_width())),
            s.luma_width(),
            ext_rec_y.data()
                + (static_cast<size_t>(y + CCSO_PADDING_SIZE) * static_cast<size_t>(stride_ext))
                + CCSO_PADDING_SIZE
        );
    }
    extend_ccso_border(&frame, ext_rec_y.data(), CCSO_PADDING_SIZE);

    ccso_frame(&frame, avm.cm.get(), avm.xd.get(), ext_rec_y.data());

    for (size_t plane = 0; plane < 3; ++plane) {
        int const stride = plane == 0 ? frame.y_stride : frame.uv_stride;
        for (int y = 0; y < s.heights[plane]; ++y) {
            std::copy_n(
                padded[plane].data() + (static_cast<size_t>(y) * static_cast<size_t>(stride)),
                s.widths[plane],
                planes[plane].data()
                    + (static_cast<size_t>(y) * static_cast<size_t>(s.widths[plane]))
            );
        }
    }
}

// ----- Ours ----------------------------------------------------------------------------------

// Knobs that switch a part of the scenario off, to measure what each part changes.
struct Variant {
    bool tiles = true;
    bool lossless = true;
    bool bru = true;
    bool flags = true;
};

// Runs `ccso_filter_rows` over `rows` (one call per entry, in that order) on `planes`, with
// `luma` as CurrFrame.
void run_ours(
    Scenario const& s,
    std::array<std::vector<uint16_t>, 3>& planes,
    std::vector<uint16_t> const& luma,
    std::span<int const> rows,
    Variant const variant = {}
) {
    nyav2::CcsoFrame frame;
    nyav2::CcsoGeometry& g = frame.geometry;
    g.mi_cols = s.mi_cols;
    g.mi_rows = s.mi_rows;
    g.sb_log2 = s.sb_log2;
    g.unit_log2 = s.unit_log2;
    g.sub_x = sub_x_of(s.format);
    g.sub_y = sub_y_of(s.format);
    g.depth = s.depth;
    if (s.across_tiles_off && variant.tiles) {
        g.tile_col_starts = s.col_starts_mi;
        g.tile_row_starts = s.row_starts_mi;
    }
    frame.luma =
        nyav2::ConstPlaneView(luma.data(), s.luma_width(), s.luma_width(), s.luma_height());
    std::vector<uint8_t> const all_flags(
        static_cast<size_t>(s.unit_cols()) * static_cast<size_t>(s.unit_rows()),
        1
    );
    if (s.use_bru && variant.bru) {
        frame.sb_active = nyav2::BasicPlaneView<uint8_t const>(
            s.sb_active.data(),
            s.sb_cols(),
            s.sb_cols(),
            s.sb_rows()
        );
    }
    bool const any_lossless = std::ranges::any_of(s.lossless_segment, std::identity{});
    for (size_t plane = 0; plane < 3; ++plane) {
        if (!s.planes[plane]) {
            continue;
        }
        PlaneScenario const& p = *s.planes[plane];
        int const sub_x = plane == 0 ? 0 : g.sub_x;
        int const sub_y = plane == 0 ? 0 : g.sub_y;
        nyav2::CcsoPlane out{
            .filter = nyav2::ccso_plane_filter(syntax_of(p.params), s.depth, sub_x, sub_y),
            .unit_flags = nyav2::BasicPlaneView<uint8_t const>(
                (variant.flags ? p.unit_flags : all_flags).data(),
                s.unit_cols(),
                s.unit_cols(),
                s.unit_rows()
            ),
            .lossless = std::nullopt,
        };
        if (any_lossless && variant.lossless) {
            out.lossless = nyav2::BasicPlaneView<uint8_t const>(
                p.lossless.data(),
                s.mi_cols,
                s.mi_cols,
                s.mi_rows
            );
        }
        frame.planes[plane] = out;
    }
    std::array<nyav2::PlaneView, 3> views;
    for (size_t plane = 0; plane < 3; ++plane) {
        views[plane] = nyav2::PlaneView(
            planes[plane].data(),
            s.widths[plane],
            s.widths[plane],
            s.heights[plane]
        );
    }
    std::vector<Sample> scratch(nyav2::ccso_scratch_size(s.sb_log2), 0xDEAD);
    for (int row : rows) {
        nyav2::ccso_filter_rows(frame, views, row, row + 1, scratch);
    }
}

std::vector<int> all_rows(Scenario const& s) {
    std::vector<int> rows(static_cast<size_t>(s.sb_rows()));
    std::iota(rows.begin(), rows.end(), 0);
    return rows;
}

// ----- Checks --------------------------------------------------------------------------------

// Rows `r` of the plane `plane` that superblock row `sb_row` covers.
std::array<int, 2> plane_rows(Scenario const& s, int sb_row, size_t plane) {
    int const sub_y = plane == 0 ? 0 : sub_y_of(s.format);
    int const lo = sb_row << s.sb_log2;
    int const hi = std::min(lo + (1 << s.sb_log2), s.luma_height());
    return {lo >> sub_y, hi >> sub_y};
}

// One superblock row alone writes only its own rows, reads only its own rows of CdefFrame, and
// reads luma only on [lo - 1, hi + 1) clamped to the tile: poison everything else.
void check_row_extent(std::mt19937& rng, Scenario const& s) {
    int const sb_row = pick(rng, 0, s.sb_rows() - 1);
    int const lo = sb_row << s.sb_log2;
    int const hi = std::min(lo + (1 << s.sb_log2), s.luma_height());
    int first_row = std::max(lo - 1, 0);
    int last_row = std::min(hi + 1, s.luma_height());
    if (s.across_tiles_off) {
        for (size_t tile = 0; tile + 1 < s.row_starts_mi.size(); ++tile) {
            if (lo >> 2 >= s.row_starts_mi[tile] && lo >> 2 < s.row_starts_mi[tile + 1]) {
                first_row = std::max(first_row, s.row_starts_mi[tile] * 4);
                last_row = std::min(last_row, s.row_starts_mi[tile + 1] * 4);
            }
        }
    }
    int const max = nyav2::max_sample(s.depth);
    std::vector<uint16_t> poisoned_luma = s.luma;
    for (int y = 0; y < s.luma_height(); ++y) {
        if (y >= first_row && y < last_row) {
            continue;
        }
        for (int x = 0; x < s.luma_width(); ++x) {
            poisoned_luma
                [(static_cast<size_t>(y) * static_cast<size_t>(s.luma_width()))
                 + static_cast<size_t>(x)] = static_cast<uint16_t>(pick(rng, 0, max));
        }
    }
    std::array<std::vector<uint16_t>, 3> reference = s.cdef;
    std::array<std::vector<uint16_t>, 3> poisoned = s.cdef;
    for (size_t plane = 0; plane < 3; ++plane) {
        auto const [row_begin, row_end] = plane_rows(s, sb_row, plane);
        for (int y = 0; y < s.heights[plane]; ++y) {
            if (y >= row_begin && y < row_end) {
                continue;
            }
            for (int x = 0; x < s.widths[plane]; ++x) {
                poisoned[plane]
                        [(static_cast<size_t>(y) * static_cast<size_t>(s.widths[plane]))
                         + static_cast<size_t>(x)] = static_cast<uint16_t>(pick(rng, 0, max));
            }
        }
    }
    std::array<std::vector<uint16_t>, 3> const poison_input = poisoned;
    std::array<int, 1> const row{sb_row};
    run_ours(s, reference, s.luma, row);
    run_ours(s, poisoned, poisoned_luma, row);
    for (size_t plane = 0; plane < 3; ++plane) {
        auto const [row_begin, row_end] = plane_rows(s, sb_row, plane);
        for (int y = 0; y < s.heights[plane]; ++y) {
            auto const offset = static_cast<size_t>(y) * static_cast<size_t>(s.widths[plane]);
            for (int x = 0; x < s.widths[plane]; ++x) {
                auto const at = offset + static_cast<size_t>(x);
                if (y >= row_begin && y < row_end) {
                    // Own rows: the same result with the rest of CdefFrame and luma replaced.
                    // CdefFrame inside the rows is the same in both runs.
                    CHECK(poisoned[plane][at] == reference[plane][at]);
                } else {
                    // Other rows are untouched.
                    CHECK(reference[plane][at] == s.cdef[plane][at]);
                    CHECK(poisoned[plane][at] == poison_input[plane][at]);
                }
            }
        }
    }
    ++coverage.row_extent_checks;
}

void track(Scenario const& s) {
    ++coverage.depth_scenarios[static_cast<size_t>((nyav2::bit_count(s.depth) - 8) / 2)];
    ++coverage.format_scenarios[static_cast<size_t>(s.format)];
    ++coverage.sb_log2_scenarios[static_cast<size_t>(s.sb_log2 - 6)];
    ++coverage.unit_log2_scenarios[static_cast<size_t>(s.unit_log2 - 6)];
    if (s.unit_log2 > s.sb_log2) {
        ++coverage.unit_larger_than_sb;
    } else {
        ++coverage.unit_equals_sb;
    }
    for (std::optional<PlaneScenario> const& plane : s.planes) {
        if (!plane) {
            continue;
        }
        ++coverage.band_log2_scenarios[plane->params.max_band_log2];
        ++coverage.bo_only_scenarios[plane->params.bo_only ? 1 : 0];
        if (!plane->params.bo_only) {
            ++coverage.edge_clf_scenarios[plane->params.edge_clf ? 1 : 0];
        }
        size_t on = 0;
        for (uint8_t flag : plane->unit_flags) {
            on += flag;
        }
        if (on != 0 && on != plane->unit_flags.size()) {
            ++coverage.flags_mixed;
        }
    }
    for (int plane = 1; plane < plane_count(s.format); ++plane) {
        if (!s.planes[static_cast<size_t>(plane)]) {
            ++coverage.plane_off_scenarios;
            break;
        }
    }
    if (s.width % 8 != 0) {
        ++coverage.unaligned_width;
    }
    if (s.height % 8 != 0) {
        ++coverage.unaligned_height;
    }
    if (s.luma_width() % (1 << s.sb_log2) != 0 || s.luma_height() % (1 << s.sb_log2) != 0) {
        ++coverage.partial_superblock;
    }
}

void check_scenario(std::mt19937& rng, Scenario const& s) {
    track(s);

    std::array<std::vector<uint16_t>, 3> theirs = s.cdef;
    run_avm(s, theirs);

    std::array<std::vector<uint16_t>, 3> ours = s.cdef;
    run_ours(s, ours, s.luma, all_rows(s));
    for (size_t plane = 0; plane < 3; ++plane) {
        CHECK(ours[plane] == theirs[plane]);
        if (!s.planes[plane]) {
            CHECK(ours[plane] == s.cdef[plane]);
        } else if (ours[plane] != s.cdef[plane]) {
            ++coverage.support_modified[s.planes[plane]->params.ext_filter];
        }
    }

    // Row ranges have no order: one row per call, in a random order, gives the same picture.
    std::vector<int> rows = all_rows(s);
    std::shuffle(rows.begin(), rows.end(), rng);
    std::array<std::vector<uint16_t>, 3> shuffled = s.cdef;
    run_ours(s, shuffled, s.luma, rows);
    CHECK(shuffled == ours);
    ++coverage.shuffled_rows_checks;

    // What each part of the scenario changes, so the counters show the generator reaches it.
    auto const differs = [&](Variant variant) {
        std::array<std::vector<uint16_t>, 3> other = s.cdef;
        run_ours(s, other, s.luma, all_rows(s), variant);
        return other != ours;
    };
    bool const multi_tile = s.col_starts_sb.size() > 2 || s.row_starts_sb.size() > 2;
    if (multi_tile) {
        ++(s.across_tiles_off ? coverage.multi_tile : coverage.tiles_off_multi_tile);
    }
    if (multi_tile && s.across_tiles_off && differs({.tiles = false})) {
        ++coverage.tile_changes_output;
    }
    if (std::ranges::any_of(s.lossless_segment, std::identity{})) {
        ++coverage.lossless_scenarios;
        if (differs({.lossless = false})) {
            ++coverage.lossless_changes_output;
        }
        std::vector<uint8_t> luma_map(s.segment_ids.size());
        for (size_t i = 0; i < luma_map.size(); ++i) {
            luma_map[i] = s.lossless_segment[s.segment_ids[i]] ? 1 : 0;
        }
        for (size_t plane = 1; plane < 3; ++plane) {
            if (s.planes[plane] && s.planes[plane]->lossless != luma_map) {
                ++coverage.chroma_lossless_differs;
                break;
            }
        }
    }
    if (s.use_bru) {
        ++coverage.bru_scenarios;
        if (differs({.bru = false})) {
            ++coverage.bru_changes_output;
        }
    }
    if (differs({.flags = false})) {
        ++coverage.flags_change_output;
    }

    if (pick(rng, 0, 3) == 0) {
        check_row_extent(rng, s);
    }
}

// ----- Parts that stand alone ----------------------------------------------------------------

// The offset table against the spec's formula and against `setup_ccso`'s loops: every index of
// every plane shape.
void check_offsets(std::mt19937& rng) {
    for (int bo_only = 0; bo_only < 2; ++bo_only) {
        for (int scale = 0; scale < 4; ++scale) {
            for (int edge_clf = 0; edge_clf < 2; ++edge_clf) {
                for (int band = 0; band <= (bo_only != 0 ? 6 : 3); ++band) {
                    CcsoPlaneParams const params = random_params(
                        rng,
                        bo_only,
                        scale,
                        bo_only != 0 ? 0 : 1,
                        bo_only != 0 ? 0 : 2,
                        bo_only != 0 ? 0 : edge_clf,
                        band
                    );
                    nyav2::CcsoPlaneSyntax const syntax = syntax_of(params);
                    CHECK(nyav2::ccso_plane_syntax_valid(syntax));
                    nyav2::CcsoOffsets const offsets = nyav2::ccso_offsets(syntax);
                    // The spec: CcsoFilterOffset[band][d0][d1] is the k-th offset read, with
                    // d0 outermost and band innermost.
                    int const intervals = syntax.bo_only ? 1 : 3 - (syntax.edge_clf ? 1 : 0);
                    CHECK(intervals == nyav2::ccso_edge_intervals(syntax));
                    std::vector<int> expected(offsets.size(), 0);
                    size_t k = 0;
                    for (int d0 = 0; d0 < intervals; ++d0) {
                        for (int d1 = 0; d1 < intervals; ++d1) {
                            for (int b = 0; b < (1 << band); ++b) {
                                expected[static_cast<size_t>((b << 4) + (d0 << 2) + d1)] =
                                    avm_offset[params.offset_idx[k]] * (scale + 1);
                                ++k;
                            }
                        }
                    }
                    CHECK(k == nyav2::ccso_coded_offset_count(syntax));
                    for (size_t i = 0; i < offsets.size(); ++i) {
                        CHECK(offsets[i] == expected[i]);
                    }
                }
            }
        }
    }
    for (size_t i = 0; i < 8; ++i) {
        CHECK(nyav2::ccso_offset_table[i] == avm_offset[i]);
    }
}

void check_syntax_rules() {
    std::array<uint8_t, 72> idx{};
    nyav2::CcsoPlaneSyntax base{.offset_idx = idx};
    CHECK(nyav2::ccso_plane_syntax_valid(base));
    auto bad = [&](auto edit) {
        nyav2::CcsoPlaneSyntax copy = base;
        edit(copy);
        return !nyav2::ccso_plane_syntax_valid(copy);
    };
    CHECK(bad([](auto& p) {
        p.scale_idx = 4;
    }));
    CHECK(bad([](auto& p) {
        p.quant_idx = 4;
    }));
    CHECK(bad([](auto& p) {
        p.ext_filter = 7;
    })); // the spec forbids 7
    CHECK(bad([](auto& p) {
        p.max_band_log2 = 4;
    })); // f(2) without band offset only
    CHECK(bad([](auto& p) {
        p.edge_clf = true;
        p.scale_idx = 0;
        p.quant_idx = 3;
    })); // step 0
    CHECK(bad([](auto& p) {
        p.bo_only = true;
        p.ext_filter = 1;
    }));
    CHECK(bad([](auto& p) {
        p.bo_only = true;
        p.max_band_log2 = 7;
    }));
    CHECK(bad([](auto& p) {
        p.offset_idx = p.offset_idx.first(0);
    }));
    std::array<uint8_t, 72> big{};
    big[0] = 8;
    CHECK(bad([&](auto& p) {
        p.offset_idx = big;
    }));
    nyav2::CcsoPlaneSyntax edge = base;
    edge.bo_only = true;
    edge.max_band_log2 = 6;
    CHECK(nyav2::ccso_plane_syntax_valid(edge));
    CHECK(nyav2::ccso_coded_offset_count(edge) == 64);
    edge.bo_only = false;
    edge.max_band_log2 = 3;
    CHECK(nyav2::ccso_coded_offset_count(edge) == 72);
}

// CcsoLumaSizeLog2 against AVM's get_ccso_unit_size_log2_adaptive_tile over random tile layouts.
void check_unit_size(std::mt19937& rng) {
    for (int iteration = 0; iteration < 4000; ++iteration) {
        int const sb_log2 = pick(rng, 6, 8);
        int const sb_mi = 1 << (sb_log2 - 2);
        // Frames up to a few superblocks, as AVM's own tile code limits tiles to MAX_TILE_COLS.
        int const sb_cols = pick(rng, 1, 12);
        int const sb_rows = pick(rng, 1, 12);
        std::vector<int> const cols = random_tile_starts(rng, sb_cols);
        std::vector<int> const rows = random_tile_starts(rng, sb_rows);
        std::vector<int> cols_mi;
        std::vector<int> rows_mi;
        for (int c : cols) {
            cols_mi.push_back(c * sb_mi);
        }
        for (int r : rows) {
            rows_mi.push_back(r * sb_mi);
        }
        auto cm = std::make_unique<AV2_COMMON>();
        bool const matches = chance(rng, 30);
        cm->seq_params.ccso_unit_matches_sb_size = matches ? 1 : 0;
        cm->tiles.cols = static_cast<int>(cols.size()) - 1;
        cm->tiles.rows = static_cast<int>(rows.size()) - 1;
        for (size_t i = 0; i < cols.size(); ++i) {
            cm->tiles.col_start_sb[i] = cols[i];
        }
        for (size_t i = 0; i < rows.size(); ++i) {
            cm->tiles.row_start_sb[i] = rows[i];
        }
        int const theirs = get_ccso_unit_size_log2_adaptive_tile(cm.get(), sb_log2, CCSO_BLK_SIZE);
        int const ours = nyav2::ccso_luma_size_log2(sb_log2, matches, cols_mi, rows_mi);
        CHECK(ours == theirs);
        // A unit is never smaller than a superblock, which the driver relies on.
        CHECK(ours >= sb_log2);
    }
}

// The argument predicate of `ccso_filter_rows` refuses what the driver cannot read safely.
void check_args_valid() {
    constexpr int mi = 18; // 72 samples, so two superblocks of 64 across and down
    std::vector<uint16_t> const luma(static_cast<size_t>(mi * 4 * mi * 4), 100);
    std::array<std::vector<uint16_t>, 3> planes;
    std::array<nyav2::PlaneView, 3> views;
    for (size_t plane = 0; plane < 3; ++plane) {
        int const side = plane == 0 ? mi * 4 : mi * 2;
        planes[plane].assign(static_cast<size_t>(side * side), 0);
        views[plane] = nyav2::PlaneView(planes[plane].data(), side, side, side);
    }
    std::vector<uint8_t> const flags(4, 1);
    std::vector<uint8_t> const lossless(static_cast<size_t>(mi * mi), 0);
    std::array<uint8_t, 72> const idx{};
    nyav2::CcsoPlaneSyntax const syntax{.offset_idx = idx};
    auto const make = [&]() {
        nyav2::CcsoFrame frame;
        frame.geometry = {
            .mi_cols = mi,
            .mi_rows = mi,
            .sb_log2 = 6,
            .unit_log2 = 7,
            .sub_x = 1,
            .sub_y = 1,
            .depth = BitDepth::Ten,
            .tile_col_starts = {},
            .tile_row_starts = {},
        };
        frame.luma = nyav2::ConstPlaneView(luma.data(), mi * 4, mi * 4, mi * 4);
        for (size_t plane = 0; plane < 3; ++plane) {
            frame.planes[plane] = nyav2::CcsoPlane{
                .filter = nyav2::ccso_plane_filter(
                    syntax,
                    BitDepth::Ten,
                    plane == 0 ? 0 : 1,
                    plane == 0 ? 0 : 1
                ),
                .unit_flags = nyav2::BasicPlaneView<uint8_t const>(flags.data(), 1, 1, 1),
                .lossless = std::nullopt,
            };
        }
        return frame;
    };
    size_t const scratch = nyav2::ccso_scratch_size(6);
    CHECK(nyav2::ccso_rows_args_valid(make(), views, 0, 2, scratch));
    CHECK(nyav2::ccso_rows_args_valid(make(), views, 1, 1, scratch));
    CHECK(!nyav2::ccso_rows_args_valid(make(), views, 0, 3, scratch)); // past the last row
    CHECK(!nyav2::ccso_rows_args_valid(make(), views, 2, 1, scratch)); // empty and reversed
    CHECK(!nyav2::ccso_rows_args_valid(make(), views, -1, 1, scratch));
    CHECK(!nyav2::ccso_rows_args_valid(make(), views, 0, 2, scratch - 1));
    {
        nyav2::CcsoFrame frame = make();
        frame.planes[1]->unit_flags = nyav2::BasicPlaneView<uint8_t const>(flags.data(), 2, 2, 2);
        CHECK(!nyav2::ccso_rows_args_valid(frame, views, 0, 2, scratch)); // 2 x 2 units needed
    }
    {
        nyav2::CcsoFrame frame = make();
        frame.planes[2]->lossless =
            nyav2::BasicPlaneView<uint8_t const>(lossless.data(), mi, mi, mi - 1);
        CHECK(!nyav2::ccso_rows_args_valid(frame, views, 0, 2, scratch));
    }
    {
        nyav2::CcsoFrame frame = make();
        frame.sb_active = nyav2::BasicPlaneView<uint8_t const>(flags.data(), 2, 2, 2);
        CHECK(nyav2::ccso_rows_args_valid(frame, views, 0, 2, scratch));
        frame.sb_active = nyav2::BasicPlaneView<uint8_t const>(flags.data(), 1, 1, 1);
        CHECK(!nyav2::ccso_rows_args_valid(frame, views, 0, 2, scratch));
    }
    {
        nyav2::CcsoFrame frame = make();
        frame.planes[0] = std::nullopt; // chroma without luma is legal in the syntax
        CHECK(nyav2::ccso_rows_args_valid(frame, views, 0, 2, scratch));
    }
    {
        nyav2::CcsoFrame frame = make();
        frame.planes[1]->filter.params.sub_x = 0; // the plane's subsampling must match
        CHECK(!nyav2::ccso_rows_args_valid(frame, views, 0, 2, scratch));
    }
    {
        nyav2::CcsoFrame frame = make();
        frame.geometry.unit_log2 = 5; // a unit smaller than a superblock
        CHECK(!nyav2::ccso_rows_args_valid(frame, views, 0, 2, scratch));
        frame = make();
        std::array<int, 3> const cols{0, 16, mi};
        frame.geometry.tile_col_starts = cols; // rows missing
        CHECK(!nyav2::ccso_rows_args_valid(frame, views, 0, 2, scratch));
    }
}

void print_coverage() {
    auto const list = [](char const* name, auto const& counts) {
        std::print("{}:", name);
        for (auto count : counts) {
            std::print(" {}", count);
        }
        std::println("");
    };
    list("support_modified", coverage.support_modified);
    list("band_log2_scenarios", coverage.band_log2_scenarios);
    list("bo_only_scenarios", coverage.bo_only_scenarios);
    list("edge_clf_scenarios", coverage.edge_clf_scenarios);
    list("depth_scenarios", coverage.depth_scenarios);
    list("format_scenarios", coverage.format_scenarios);
    list("sb_log2_scenarios", coverage.sb_log2_scenarios);
    list("unit_log2_scenarios", coverage.unit_log2_scenarios);
    std::println("unit_larger_than_sb {}", coverage.unit_larger_than_sb);
    std::println("unit_equals_sb {}", coverage.unit_equals_sb);
    std::println("multi_tile {}", coverage.multi_tile);
    std::println("tile_changes_output {}", coverage.tile_changes_output);
    std::println("tiles_off_multi_tile {}", coverage.tiles_off_multi_tile);
    std::println("lossless_scenarios {}", coverage.lossless_scenarios);
    std::println("lossless_changes_output {}", coverage.lossless_changes_output);
    std::println("chroma_lossless_differs {}", coverage.chroma_lossless_differs);
    std::println("bru_scenarios {}", coverage.bru_scenarios);
    std::println("bru_changes_output {}", coverage.bru_changes_output);
    std::println("flags_change_output {}", coverage.flags_change_output);
    std::println("flags_mixed {}", coverage.flags_mixed);
    std::println("unaligned_width {}", coverage.unaligned_width);
    std::println("unaligned_height {}", coverage.unaligned_height);
    std::println("partial_superblock {}", coverage.partial_superblock);
    std::println("row_extent_checks {}", coverage.row_extent_checks);
    std::println("shuffled_rows_checks {}", coverage.shuffled_rows_checks);
    std::println("plane_off_scenarios {}", coverage.plane_off_scenarios);
}

void check_coverage() {
    auto const all_reached = [](auto const& counts, int minimum, char const* name) {
        for (size_t i = 0; i < counts.size(); ++i) {
            if (counts[i] < minimum) {
                std::println(stderr, "coverage: {}[{}] = {}", name, i, counts[i]);
                CHECK(counts[i] >= minimum);
            }
        }
    };
    auto const reached = [](int count, int minimum, char const* name) {
        if (count < minimum) {
            std::println(stderr, "coverage: {} = {}", name, count);
            CHECK(count >= minimum);
        }
    };
    all_reached(coverage.support_modified, 50, "support_modified");
    all_reached(coverage.band_log2_scenarios, 50, "band_log2_scenarios");
    all_reached(coverage.bo_only_scenarios, 100, "bo_only_scenarios");
    all_reached(coverage.edge_clf_scenarios, 100, "edge_clf_scenarios");
    all_reached(coverage.depth_scenarios, 300, "depth_scenarios");
    all_reached(coverage.format_scenarios, 300, "format_scenarios");
    all_reached(coverage.sb_log2_scenarios, 300, "sb_log2_scenarios");
    all_reached(coverage.unit_log2_scenarios, 100, "unit_log2_scenarios");
    reached(coverage.unit_larger_than_sb, 300, "unit_larger_than_sb");
    reached(coverage.unit_equals_sb, 300, "unit_equals_sb");
    reached(coverage.multi_tile, 200, "multi_tile");
    reached(coverage.tile_changes_output, 100, "tile_changes_output");
    reached(coverage.tiles_off_multi_tile, 100, "tiles_off_multi_tile");
    reached(coverage.lossless_scenarios, 200, "lossless_scenarios");
    reached(coverage.lossless_changes_output, 100, "lossless_changes_output");
    reached(coverage.chroma_lossless_differs, 50, "chroma_lossless_differs");
    reached(coverage.bru_scenarios, 200, "bru_scenarios");
    reached(coverage.bru_changes_output, 100, "bru_changes_output");
    reached(coverage.flags_change_output, 500, "flags_change_output");
    reached(coverage.flags_mixed, 500, "flags_mixed");
    reached(coverage.unaligned_width, 500, "unaligned_width");
    reached(coverage.unaligned_height, 500, "unaligned_height");
    reached(coverage.partial_superblock, 500, "partial_superblock");
    reached(coverage.row_extent_checks, 300, "row_extent_checks");
    reached(coverage.shuffled_rows_checks, 1000, "shuffled_rows_checks");
    reached(coverage.plane_off_scenarios, 100, "plane_off_scenarios");
}

} // namespace

int main() {
    std::mt19937 rng(20261209);
    check_offsets(rng);
    check_syntax_rules();
    check_unit_size(rng);
    check_args_valid();

    // Every filter shape and quantizer step, for each bit depth and chroma format, on small
    // and medium pictures with random everything else.
    for (BitDepth depth : depths) {
        for (Format format : formats) {
            for (int support = 0; support < nyav2::ccso_filter_support_count; ++support) {
                for (int scale = 0; scale < 4; ++scale) {
                    for (int quant = 0; quant < 4; ++quant) {
                        Pins pins;
                        pins.bo_only = 0;
                        pins.scale_idx = scale;
                        pins.quant_idx = quant;
                        pins.ext_filter = support;
                        pins.size_class = pick(rng, 0, 1);
                        check_scenario(rng, make_scenario(rng, depth, format, pins));
                    }
                }
            }
            // Band offset only, for each band count.
            for (int band = 0; band <= 6; ++band) {
                for (int scale = 0; scale < 4; ++scale) {
                    Pins pins;
                    pins.bo_only = 1;
                    pins.scale_idx = scale;
                    pins.max_band_log2 = band;
                    pins.size_class = pick(rng, 0, 1);
                    check_scenario(rng, make_scenario(rng, depth, format, pins));
                }
            }
        }
    }
    // Tiles: large pictures of small superblocks, so tile edges cut the picture often.
    for (int iteration = 0; iteration < 400; ++iteration) {
        Pins pins;
        pins.size_class = 2;
        pins.sb_log2 = pick(rng, 6, 7);
        pins.tiles = true;
        BitDepth const depth = depths[static_cast<size_t>(pick(rng, 0, 2))];
        Format const format = formats[static_cast<size_t>(pick(rng, 0, 3))];
        check_scenario(rng, make_scenario(rng, depth, format, pins));
    }
    // Everything random, all sizes.
    for (int iteration = 0; iteration < 1200; ++iteration) {
        BitDepth const depth = depths[static_cast<size_t>(pick(rng, 0, 2))];
        Format const format = formats[static_cast<size_t>(pick(rng, 0, 3))];
        check_scenario(rng, make_scenario(rng, depth, format, {}));
    }
    if (std::getenv("NY_CCSO_COVERAGE") != nullptr) {
        print_coverage();
    }
    check_coverage();
    return check_result();
}
