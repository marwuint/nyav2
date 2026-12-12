#include "Common/picture.hpp"
#include "Common/qindex.hpp"
#include "Filter/restoration_frame.hpp"
#include "Filter/restoration_kernels.hpp"
#include "Quant/quantizer.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <print>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

extern "C" {
#include "av2/common/alloccommon.h"
#include "av2/common/av2_common_int.h"
#include "av2/common/restoration.h"
#include "avm_mem/avm_mem.h"
#include "avm_scale/yv12config.h"
#include "config/av2_rtcd.h"
#include "config/avm_dsp_rtcd.h"
}

namespace {

using nyav2::BitDepth;
using nyav2::ChromaFormat;
using nyav2::LrFrameParams;
using nyav2::LrUnit;
using nyav2::Picture;
using nyav2::PlaneView;
using nyav2::RestorationType;
using nyav2::Sample;

// Branches and cases the oracle must reach; each counter must end above zero.
std::map<std::string, int>& coverage() {
    static std::map<std::string, int> counters;
    return counters;
}

void hit(std::string const& name) {
    ++coverage()[name];
}

std::string format_name(ChromaFormat format) {
    switch (format) {
    case ChromaFormat::Yuv400:
        return "400";
    case ChromaFormat::Yuv420:
        return "420";
    case ChromaFormat::Yuv422:
        return "422";
    case ChromaFormat::Yuv444:
        return "444";
    }
    return "?";
}

std::string type_name(RestorationType type) {
    switch (type) {
    case RestorationType::None:
        return "none";
    case RestorationType::PcWiener:
        return "pc";
    case RestorationType::WienerNonsep:
        return "nonsep";
    case RestorationType::Switchable:
        return "switchable";
    }
    return "?";
}

enum class Content : uint8_t {
    Noise, // random samples over the whole range
    Smooth, // a gradient with a little noise, which spreads the pixel classes
    Extremes, // only 0 and the maximum
};

struct Config {
    int width = 64;
    int height = 64;
    ChromaFormat format = ChromaFormat::Yuv420;
    BitDepth depth = BitDepth::Eight;
    int sb_log2 = 4; // superblock of the stream in 4x4 units: 4 (64), 5 (128) or 6 (256)
    std::vector<int> tile_sb_rows{0}; // tile starts in superblocks, the end added later
    std::vector<int> tile_sb_cols{0};
    bool disable_across_tiles = false;
    std::array<RestorationType, 3> types{};
    std::array<int, 3> unit_sizes{64, 32, 32};
    std::array<bool, 3> frame_filters{};
    int num_classes = 1;
    int cfl_ds = 0;
    int base_q_idx = 100;
    bool lossless = false;
    Content content = Content::Noise;
    bool cdef_is_deblocked = false; // AVM then takes its optimized path
};

int sub_y(ChromaFormat format, int plane) {
    return plane == 0 ? 0 : nyav2::subsampling_y(format);
}

void fill(Picture& picture, Content content, BitDepth depth, std::mt19937& rng) {
    int const max = nyav2::max_sample(depth);
    std::uniform_int_distribution<int> any(0, max);
    std::uniform_int_distribution<int> noise(-max / 16, max / 16);
    std::uniform_int_distribution<int> bit(0, 1);
    for (int plane = 0; plane < picture.plane_count(); ++plane) {
        PlaneView const view = picture.coded_plane(plane);
        int const phase = any(rng);
        for (int y = 0; y < view.height; ++y) {
            for (int x = 0; x < view.width; ++x) {
                int value = 0;
                switch (content) {
                case Content::Noise:
                    value = any(rng);
                    break;
                case Content::Smooth:
                    value =
                        std::clamp(((phase + (x * 7) + (y * 3)) % (max + 1)) + noise(rng), 0, max);
                    break;
                case Content::Extremes:
                    value = bit(rng) != 0 ? max : 0;
                    break;
                }
                view.data[(y * view.stride) + x] = static_cast<Sample>(value);
            }
        }
    }
}

// CDEF output that differs from the deblocked picture in most samples.
void perturb(Picture& picture, Picture const& source, BitDepth depth, std::mt19937& rng) {
    int const max = nyav2::max_sample(depth);
    std::uniform_int_distribution<int> delta(-6, 6);
    for (int plane = 0; plane < picture.plane_count(); ++plane) {
        PlaneView const dst = picture.coded_plane(plane);
        nyav2::ConstPlaneView const src = source.coded_plane(plane);
        for (int y = 0; y < dst.height; ++y) {
            for (int x = 0; x < dst.width; ++x) {
                dst.data[(y * dst.stride) + x] = static_cast<Sample>(
                    std::clamp(src.data[(y * src.stride) + x] + delta(rng), 0, max)
                );
            }
        }
    }
}

void copy_picture(Picture& dst, Picture const& src) {
    for (int plane = 0; plane < src.plane_count(); ++plane) {
        PlaneView const d = dst.coded_plane(plane);
        nyav2::ConstPlaneView const s = src.coded_plane(plane);
        for (int y = 0; y < d.height; ++y) {
            std::ranges::copy(s.row(y), d.row(y).begin());
        }
    }
}

nyav2::WienerNsFilter random_filter(bool is_uv, std::mt19937& rng) {
    nyav2::WienerNsFilter filter{};
    auto const ranges = nyav2::wienerns_coeff_ranges(is_uv);
    std::uniform_int_distribution<int> extreme(0, 7);
    for (size_t i = 0; i < ranges.size(); ++i) {
        int const count = 1 << ranges[i].bits;
        std::uniform_int_distribution<int> pick(0, count - 1);
        int const choice = extreme(rng);
        int const offset = choice == 0 ? 0 : (choice == 1 ? count - 1 : pick(rng));
        filter[i] = static_cast<int16_t>(ranges[i].min + offset);
    }
    return filter;
}

// ---------------------------------------------------------------------------------------
// AVM

struct AvmFrame {
    std::unique_ptr<AV2_COMMON> cm = std::make_unique<AV2_COMMON>();
    RefCntBuffer buffer{};
    std::vector<MB_MODE_INFO> infos;
    std::vector<MB_MODE_INFO*> grid;
    std::array<std::vector<uint8_t>, 3> tx_skip;
    std::array<std::vector<uint8_t>, 3> class_id;
    AV2LrStruct lr_ctxt{};

    AvmFrame() = default;
    AvmFrame(AvmFrame const&) = delete;
    AvmFrame& operator=(AvmFrame const&) = delete;
    AvmFrame(AvmFrame&&) = delete;
    AvmFrame& operator=(AvmFrame&&) = delete;

    ~AvmFrame() {
        for (int p = 0; p < 3; ++p) {
            av2_free_restoration_struct(&cm->rst_info[p]);
            avm_free(cm->rst_info[p].boundaries.stripe_boundary_above);
            avm_free(cm->rst_info[p].boundaries.stripe_boundary_below);
        }
        avm_free(cm->rlbs);
        avm_free(cm->lru_stripe_buf);
        avm_free_frame_buffer(&cm->rst_frame);
        avm_free_frame_buffer(&buffer.buf);
    }
};

void copy_into_avm(YV12_BUFFER_CONFIG& buf, Picture const& picture) {
    for (int plane = 0; plane < picture.plane_count(); ++plane) {
        nyav2::ConstPlaneView const src = picture.coded_plane(plane);
        int const is_uv = plane > 0 ? 1 : 0;
        CHECK(buf.widths[is_uv] == src.width && buf.heights[is_uv] == src.height);
        for (int y = 0; y < src.height; ++y) {
            std::memcpy(
                buf.buffers[plane] + (static_cast<ptrdiff_t>(y) * buf.strides[is_uv]),
                src.row(y).data(),
                static_cast<size_t>(src.width) * sizeof(Sample)
            );
        }
    }
}

// Runs av2_loop_restoration_filter_frame as AVM's decoder does: boundary lines saved from the
// deblocked frame and from the CDEF output, frame filters copied into the units, then the frame.
// The result is left in `avm.buffer.buf`.
void run_avm(
    AvmFrame& avm,
    Config const& config,
    LrFrameParams const& params,
    Picture const& deblocked,
    Picture const& cdef,
    std::vector<uint8_t> const& tx_skip,
    std::vector<uint8_t> const& segments
) {
    AV2_COMMON& cm = *avm.cm;
    int const ss_x = nyav2::subsampling_x(config.format);
    int const ss_y = nyav2::subsampling_y(config.format);
    int const planes = nyav2::plane_count(config.format);
    CHECK(
        avm_alloc_frame_buffer(
            &avm.buffer.buf,
            config.width,
            config.height,
            ss_x,
            ss_y,
            64,
            0,
            false
        )
        == 0
    );
    cm.cur_frame = &avm.buffer;

    cm.seq_params.bit_depth = static_cast<avm_bit_depth_t>(nyav2::bit_count(config.depth));
    cm.seq_params.subsampling_x = ss_x;
    cm.seq_params.subsampling_y = ss_y;
    cm.seq_params.monochrome = planes == 1 ? 1 : 0;
    cm.seq_params.disable_loopfilters_across_tiles = config.disable_across_tiles ? 1 : 0;
    cm.seq_params.cfl_ds_filter_index = static_cast<uint8_t>(config.cfl_ds);
    cm.seq_params.enable_sdp = 0;
    cm.mib_size_log2 = config.sb_log2;
    cm.mib_size = 1 << config.sb_log2;
    cm.quant_params.base_qindex = config.base_q_idx;

    int const mi_rows = avm.buffer.buf.y_height / 4;
    int const mi_cols = avm.buffer.buf.y_width / 4;
    cm.mi_params.mi_rows = mi_rows;
    cm.mi_params.mi_cols = mi_cols;
    cm.mi_params.mi_stride = mi_cols;
    avm.infos.assign(static_cast<size_t>(mi_rows * mi_cols), MB_MODE_INFO{});
    avm.grid.resize(avm.infos.size());
    for (size_t i = 0; i < avm.infos.size(); ++i) {
        avm.infos[i].local_rest_type = 1;
        avm.infos[i].sb_active_mode = BRU_ACTIVE_SB;
        avm.infos[i].segment_id = segments[i] & 1U;
        avm.infos[i].chroma_ref_info.is_chroma_ref = 1;
        avm.grid[i] = &avm.infos[i];
    }
    cm.mi_params.mi_grid_base = avm.grid.data();
    cm.features.has_lossless_segment = config.lossless;
    cm.features.lossless_segment[1] = config.lossless;
    for (int p = 0; p < 3; ++p) {
        // Luma 4x4 units at the size AVM allocates (whole 256 superblocks).
        int const stride = (((mi_cols * 4) + 255) / 256) * 64;
        int const rows = (((mi_rows * 4) + 255) / 256) * 64;
        avm.tx_skip[static_cast<size_t>(p)].assign(static_cast<size_t>(stride * rows), 0);
        avm.class_id[static_cast<size_t>(p)].assign(static_cast<size_t>(stride * rows), 0);
        if (p == 0) {
            for (int r = 0; r < mi_rows; ++r) {
                for (int c = 0; c < mi_cols; ++c) {
                    avm.tx_skip[0][static_cast<size_t>((r * stride) + c)] =
                        tx_skip[static_cast<size_t>((r * mi_cols) + c)];
                }
            }
        }
        cm.mi_params.tx_skip[p] = avm.tx_skip[static_cast<size_t>(p)].data();
        cm.mi_params.tx_skip_stride[p] = static_cast<uint32_t>(stride);
        cm.mi_params.wiener_class_id[p] = avm.class_id[static_cast<size_t>(p)].data();
        cm.mi_params.wiener_class_id_stride[p] = static_cast<uint32_t>(stride);
    }

    cm.tiles.mib_size_log2 = config.sb_log2;
    cm.tiles.rows = static_cast<int>(config.tile_sb_rows.size());
    cm.tiles.cols = static_cast<int>(config.tile_sb_cols.size());
    int const sb = 1 << config.sb_log2;
    for (size_t i = 0; i < config.tile_sb_rows.size(); ++i) {
        cm.tiles.row_start_sb[i] = config.tile_sb_rows[i];
    }
    cm.tiles.row_start_sb[config.tile_sb_rows.size()] = (mi_rows + sb - 1) / sb;
    for (size_t i = 0; i < config.tile_sb_cols.size(); ++i) {
        cm.tiles.col_start_sb[i] = config.tile_sb_cols[i];
    }
    cm.tiles.col_start_sb[config.tile_sb_cols.size()] = (mi_cols + sb - 1) / sb;

    for (int p = 0; p < planes; ++p) {
        nyav2::LrPlaneParams const& mine = params.planes[static_cast<size_t>(p)];
        RestorationInfo& rsi = cm.rst_info[p];
        rsi.frame_restoration_type = static_cast<::RestorationType>(mine.frame_type);
        rsi.restoration_unit_size = mine.unit_size;
        av2_alloc_restoration_struct(&cm, &rsi, p > 0 ? 1 : 0);
        rsi.frame_filters_on = mine.frame_filters_on ? 1 : 0;
        rsi.num_filter_classes = p == 0 ? params.num_filter_classes : 1;
        if (mine.frame_type == RestorationType::None) {
            continue;
        }
        CHECK(rsi.vert_units_per_frame == mine.unit_rows);
        CHECK(rsi.horz_units_per_frame == mine.unit_cols);
        bool const is_uv = p > 0;
        int const coeffs = is_uv ? nyav2::wienerns_coeffs_chroma : nyav2::wienerns_coeffs_luma;
        for (int i = 0; i < mine.unit_rows * mine.unit_cols; ++i) {
            LrUnit const& unit = mine.units[static_cast<size_t>(i)];
            RestorationUnitInfo& rui = rsi.unit_info[i];
            rui = RestorationUnitInfo{};
            rui.restoration_type = static_cast<::RestorationType>(unit.type);
            // What copy_frame_filters_to_runits_if_needed leaves in a unit.
            rui.wienerns_info.num_classes = mine.frame_filters_on ? rsi.num_filter_classes : 1;
            for (int c = 0; c < rui.wienerns_info.num_classes; ++c) {
                nyav2::WienerNsFilter const& filter =
                    mine.frame_filters_on ? mine.frame_filters[static_cast<size_t>(c)]
                                          : unit.filter;
                for (int k = 0; k < coeffs; ++k) {
                    rui.wienerns_info.allfiltertaps[(c * WIENERNS_TAPS_MAX) + k] =
                        filter[static_cast<size_t>(k)];
                }
            }
        }
    }
    av2_alloc_restoration_boundary_buffers(&cm, planes);
    cm.rlbs = static_cast<RestorationLineBuffers*>(avm_malloc(sizeof(RestorationLineBuffers)));
    cm.lru_stripe_buf =
        static_cast<uint16_t*>(avm_malloc(MAX_LRU_STRIPE_BUF_SIZE * sizeof(*cm.lru_stripe_buf)));

    int const optimized = config.cdef_is_deblocked && !config.disable_across_tiles ? 1 : 0;
    if (optimized == 0) {
        copy_into_avm(avm.buffer.buf, deblocked);
        av2_loop_restoration_save_boundary_lines(&avm.buffer.buf, &cm, 0);
    }
    copy_into_avm(avm.buffer.buf, cdef);
    if (optimized == 0) {
        av2_loop_restoration_save_boundary_lines(&avm.buffer.buf, &cm, 1);
    }
    av2_loop_restoration_filter_frame(&avm.buffer.buf, &cm, optimized, &avm.lr_ctxt);
}

// ---------------------------------------------------------------------------------------
// The test

constexpr Sample sentinel = 0xBEEF;

void record(Config const& config, LrFrameParams const& params) {
    hit("format " + format_name(config.format));
    hit("depth " + std::to_string(nyav2::bit_count(config.depth)));
    if (config.width % 8 != 0 && config.height % 8 != 0) {
        hit("odd size");
    }
    if (config.tile_sb_rows.size() > 1) {
        hit(config.disable_across_tiles ? "tile rows within tiles" : "tile rows across tiles");
    }
    if (config.tile_sb_cols.size() > 1) {
        hit(config.disable_across_tiles ? "tile cols within tiles" : "tile cols across tiles");
    }
    if (config.lossless) {
        hit("lossless");
    }
    if (config.cdef_is_deblocked) {
        hit("avm optimized path");
    }
    hit("cfl_ds " + std::to_string(config.cfl_ds));
    hit("filter set " + std::to_string(nyav2::pc_wiener_filter_set_index(config.base_q_idx)));
    for (int p = 0; p < nyav2::plane_count(config.format); ++p) {
        nyav2::LrPlaneParams const& plane = params.planes[static_cast<size_t>(p)];
        std::string const kind = p == 0 ? "luma" : "chroma";
        hit(kind + " frame " + type_name(plane.frame_type));
        if (plane.frame_type == RestorationType::None) {
            continue;
        }
        hit(kind + " unit size " + std::to_string(plane.unit_size));
        for (LrUnit const& unit : plane.units) {
            hit(kind + " unit " + type_name(unit.type)
                + (plane.frame_filters_on ? " frame filters" : ""));
        }
        if (p == 0 && plane.frame_filters_on && params.num_filter_classes > 1) {
            hit("classes " + std::to_string(params.num_filter_classes));
        }
        if (plane.unit_rows > 1 && plane.unit_cols > 1) {
            hit(kind + " several units");
        }
    }
}

LrFrameParams make_params(Config const& config, int mi_rows, int mi_cols, std::mt19937& rng) {
    LrFrameParams params;
    params.depth = config.depth;
    params.base_q_idx = config.base_q_idx;
    params.ac_qstep = nyav2::ac_quant(config.base_q_idx, 0, 0, config.depth);
    params.num_filter_classes = config.num_classes;
    params.cfl_ds_filter_index = static_cast<uint8_t>(config.cfl_ds);
    params.disable_loopfilters_across_tiles = config.disable_across_tiles;
    for (int start : config.tile_sb_rows) {
        params.tile_mi_row_starts.push_back(start << config.sb_log2);
    }
    params.tile_mi_row_starts.push_back(mi_rows);
    for (int start : config.tile_sb_cols) {
        params.tile_mi_col_starts.push_back(start << config.sb_log2);
    }
    params.tile_mi_col_starts.push_back(mi_cols);
    for (int p = 0; p < nyav2::plane_count(config.format); ++p) {
        nyav2::LrPlaneParams& plane = params.planes[static_cast<size_t>(p)];
        plane.frame_type = config.types[static_cast<size_t>(p)];
        plane.unit_size = config.unit_sizes[static_cast<size_t>(p)];
        plane.frame_filters_on = config.frame_filters[static_cast<size_t>(p)];
        for (auto& filter : plane.frame_filters) {
            filter = random_filter(p > 0, rng);
        }
    }
    nyav2::init_lr_units(params, config.format);
    for (int p = 0; p < nyav2::plane_count(config.format); ++p) {
        nyav2::LrPlaneParams& plane = params.planes[static_cast<size_t>(p)];
        std::uniform_int_distribution<int> choice(0, 5);
        for (LrUnit& unit : plane.units) {
            int const pick = choice(rng);
            switch (plane.frame_type) {
            case RestorationType::PcWiener:
                unit.type = pick == 0 ? RestorationType::None : RestorationType::PcWiener;
                break;
            case RestorationType::WienerNonsep:
                unit.type = pick == 0 ? RestorationType::None : RestorationType::WienerNonsep;
                break;
            default: // Switchable; chroma has no pixel classified filter
                if (p == 0) {
                    unit.type = static_cast<RestorationType>(pick % 3);
                } else {
                    unit.type =
                        pick % 2 == 0 ? RestorationType::None : RestorationType::WienerNonsep;
                }
                break;
            }
            unit.filter = random_filter(p > 0, rng);
        }
    }
    return params;
}

// Splits the superblock rows of `sb_size` into consecutive ranges of random length.
std::vector<std::pair<int, int>> sb_ranges(int luma_height, int sb_size, std::mt19937& rng) {
    int const rows = (luma_height + sb_size - 1) / sb_size;
    std::vector<std::pair<int, int>> ranges;
    std::uniform_int_distribution<int> length(1, 3);
    for (int begin = 0; begin < rows;) {
        int const end = std::min(rows, begin + length(rng));
        ranges.emplace_back(begin, end);
        begin = end;
    }
    return ranges;
}

void run(Config const& config, std::mt19937& rng) {
    auto deblocked_or = Picture::create(config.width, config.height, config.format, 32);
    auto cdef_or = Picture::create(config.width, config.height, config.format, 32);
    auto lr_or = Picture::create(config.width, config.height, config.format, 32);
    auto poisoned_or = Picture::create(config.width, config.height, config.format, 32);
    CHECK(deblocked_or && cdef_or && lr_or && poisoned_or);
    Picture& deblocked = *deblocked_or;
    Picture& cdef = *cdef_or;
    Picture& lr = *lr_or;
    Picture& poisoned = *poisoned_or;
    fill(deblocked, config.content, config.depth, rng);
    if (config.cdef_is_deblocked) {
        copy_picture(cdef, deblocked);
    } else {
        perturb(cdef, deblocked, config.depth, rng);
    }

    nyav2::ConstPlaneView const luma = cdef.coded_plane(0);
    int const mi_rows = luma.height / 4;
    int const mi_cols = luma.width / 4;
    LrFrameParams const params = make_params(config, mi_rows, mi_cols, rng);
    CHECK(nyav2::lr_frame_params_valid(params, config.format, mi_rows, mi_cols));
    record(config, params);

    // Transform skip at random; lossless segments in 8x8 luma blocks, so that a chroma 4x4 block
    // of 4:2:0 is lossless or not as a whole (AVM reads its top left 4x4 luma block).
    std::vector<uint8_t> tx_skip(static_cast<size_t>(mi_rows * mi_cols));
    std::vector<uint8_t> segments(tx_skip.size());
    std::vector<uint8_t> lossless(tx_skip.size());
    std::uniform_int_distribution<int> bit(0, 1);
    std::uniform_int_distribution<int> rare(0, 9);
    for (int r = 0; r < mi_rows; ++r) {
        for (int c = 0; c < mi_cols; ++c) {
            size_t const i = static_cast<size_t>((r * mi_cols) + c);
            tx_skip[i] = static_cast<uint8_t>(bit(rng));
            size_t const corner = static_cast<size_t>(((r & ~1) * mi_cols) + (c & ~1));
            segments[i] = (r % 2 == 0 && c % 2 == 0)
                              ? static_cast<uint8_t>(config.lossless && rare(rng) == 0)
                              : segments[corner];
            lossless[i] = segments[i];
        }
    }
    nyav2::ConstByteView const lossless_view{lossless.data(), mi_cols, mi_cols, mi_rows};
    nyav2::LrBlockInfo const blocks{
        .tx_skip = {tx_skip.data(), mi_cols, mi_cols, mi_rows},
        .luma_lossless = config.lossless ? lossless_view : nyav2::ConstByteView{},
        .chroma_lossless = config.lossless ? lossless_view : nyav2::ConstByteView{},
    };

    // Ours, one range of superblock rows at a time, each reading a copy of the CDEF output that
    // holds only the rows the range may read and boundaries saved only around them.
    for (int p = 0; p < lr.plane_count(); ++p) {
        PlaneView const view = lr.coded_plane(p);
        for (int y = 0; y < view.height; ++y) {
            std::ranges::fill(view.row(y), sentinel);
        }
    }
    int const luma_h = luma.height;
    std::array<int, 3> const sb_sizes{64, 128, 256};
    int const sb_size = sb_sizes[static_cast<size_t>(rng() % 3)];
    for (auto const [sb_begin, sb_end] : sb_ranges(luma_h, sb_size, rng)) {
        int const y1 = std::min(sb_end * sb_size, luma_h);
        int const row_begin = sb_begin == 0 ? 0 : (sb_begin * sb_size) - 8;
        int const row_end = y1 == luma_h ? luma_h : y1 - 8;
        fill(poisoned, Content::Noise, config.depth, rng);
        for (int p = 0; p < cdef.plane_count(); ++p) {
            int const sy = sub_y(config.format, p);
            for (int y = row_begin >> sy; y < row_end >> sy; ++y) {
                std::ranges::copy(
                    cdef.coded_plane(p).row(y),
                    poisoned.coded_plane(p).row(y).begin()
                );
            }
        }
        nyav2::LrStripeBoundaries boundaries(config.format, luma.width, luma_h);
        boundaries.save(deblocked, std::max(0, row_begin - 8), row_end + 8);
        nyav2::loop_restore_sb_rows(
            lr,
            poisoned,
            boundaries,
            params,
            blocks,
            {.sb_size = sb_size, .begin = sb_begin, .end = sb_end}
        );
        // Nothing below the range is written yet.
        for (int p = 0; p < lr.plane_count(); ++p) {
            PlaneView const view = lr.coded_plane(p);
            int const sy = sub_y(config.format, p);
            for (int y = row_end >> sy; y < view.height; ++y) {
                CHECK(std::ranges::all_of(view.row(y), [](Sample s) {
                    return s == sentinel;
                }));
            }
        }
        hit("sb ranges");
    }

    AvmFrame avm;
    run_avm(avm, config, params, deblocked, cdef, tx_skip, segments);
    YV12_BUFFER_CONFIG const& out = avm.buffer.buf;
    int mismatches = 0;
    for (int p = 0; p < lr.plane_count(); ++p) {
        nyav2::ConstPlaneView const mine = lr.coded_plane(p);
        int const is_uv = p > 0 ? 1 : 0;
        for (int y = 0; y < mine.height; ++y) {
            for (int x = 0; x < mine.width; ++x) {
                Sample const theirs =
                    out.buffers[p][(static_cast<ptrdiff_t>(y) * out.strides[is_uv]) + x];
                Sample const ours = mine.data[(y * mine.stride) + x];
                if (ours != cdef.coded_plane(p).data[(y * cdef.coded_plane(p).stride) + x]) {
                    hit(p == 0 ? "luma filtered" : "chroma filtered");
                }
                if (ours != theirs) {
                    if (mismatches < 5) {
                        std::println(
                            stderr,
                            "plane {} ({}, {}): ours {} AVM {}",
                            p,
                            x,
                            y,
                            ours,
                            theirs
                        );
                    }
                    ++mismatches;
                }
            }
        }
    }
    CHECK(mismatches == 0);
    if (mismatches != 0) {
        std::println(
            stderr,
            "config: {}x{} {} depth {} sb {} tiles {}x{} within {} types {} {} {} sizes {} {} {} "
            "ff {} {} {} classes {} cfl {} q {} lossless {} same {}",
            config.width,
            config.height,
            format_name(config.format),
            nyav2::bit_count(config.depth),
            4 << config.sb_log2,
            config.tile_sb_rows.size(),
            config.tile_sb_cols.size(),
            config.disable_across_tiles,
            type_name(config.types[0]),
            type_name(config.types[1]),
            type_name(config.types[2]),
            config.unit_sizes[0],
            config.unit_sizes[1],
            config.unit_sizes[2],
            config.frame_filters[0],
            config.frame_filters[1],
            config.frame_filters[2],
            config.num_classes,
            config.cfl_ds,
            config.base_q_idx,
            config.lossless,
            config.cdef_is_deblocked
        );
    }
}

// A random legal configuration.
Config random_config(std::mt19937& rng) {
    Config config;
    auto pick = [&](int count) {
        return static_cast<int>(rng() % static_cast<unsigned>(count));
    };
    constexpr std::array<ChromaFormat, 4> formats{
        ChromaFormat::Yuv420,
        ChromaFormat::Yuv422,
        ChromaFormat::Yuv444,
        ChromaFormat::Yuv400,
    };
    constexpr std::array<BitDepth, 3> depths{BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};
    config.format = formats[static_cast<size_t>(pick(4))];
    config.depth = depths[static_cast<size_t>(pick(5) < 2 ? pick(2) : pick(3))];
    config.width = 8 + pick(400);
    config.height = 8 + pick(300);
    config.sb_log2 = 4 + pick(2);
    int const max_sub =
        std::max(nyav2::subsampling_x(config.format), nyav2::subsampling_y(config.format));
    constexpr std::array<RestorationType, 4> types{
        RestorationType::None,
        RestorationType::PcWiener,
        RestorationType::WienerNonsep,
        RestorationType::Switchable,
    };
    config.types[0] = types[static_cast<size_t>(pick(4))];
    for (int p = 1; p < 3; ++p) {
        constexpr std::array<RestorationType, 3> chroma{
            RestorationType::None,
            RestorationType::WienerNonsep,
            RestorationType::Switchable,
        };
        config.types[static_cast<size_t>(p)] = chroma[static_cast<size_t>(pick(3))];
    }
    config.unit_sizes[0] = 64 << pick(4);
    int const chroma_min =
        std::max(512 >> (3 + max_sub), 64 >> nyav2::subsampling_y(config.format));
    int const chroma_max = 512 >> max_sub;
    int chroma = chroma_min;
    for (int steps = pick(4); steps > 0 && chroma < chroma_max; --steps) {
        chroma *= 2;
    }
    config.unit_sizes[1] = chroma;
    config.unit_sizes[2] = chroma;
    // Tiles of whole units of every plane.
    int const max_unit = std::max(config.unit_sizes[0], config.unit_sizes[1] << max_sub);
    int const sb = 4 << config.sb_log2;
    int const tile_step = std::max(max_unit, sb) / sb;
    int const sb_rows = (((config.height + 7) & ~7) + sb - 1) / sb;
    int const sb_cols = (((config.width + 7) & ~7) + sb - 1) / sb;
    for (int start = tile_step; start < sb_rows; start += tile_step) {
        if (pick(2) == 0) {
            config.tile_sb_rows.push_back(start);
        }
    }
    for (int start = tile_step; start < sb_cols; start += tile_step) {
        if (pick(2) == 0) {
            config.tile_sb_cols.push_back(start);
        }
    }
    config.disable_across_tiles = pick(2) == 0;
    for (int p = 0; p < 3; ++p) {
        config.frame_filters[static_cast<size_t>(p)] = pick(3) == 0;
    }
    constexpr std::array<int, 8> classes{1, 2, 3, 4, 6, 8, 12, 16};
    config.num_classes = classes[static_cast<size_t>(pick(8))];
    config.cfl_ds = pick(4);
    config.base_q_idx = pick(nyav2::max_qindex(config.depth) + 1);
    config.lossless = pick(4) == 0;
    config.content = static_cast<Content>(pick(5) < 3 ? 1 : pick(3));
    config.cdef_is_deblocked = pick(8) == 0;
    return config;
}

void check_unit_counts() {
    CHECK(nyav2::lr_count_units(64, 16) == 1);
    CHECK(nyav2::lr_count_units(64, 95) == 1);
    CHECK(nyav2::lr_count_units(64, 96) == 2);
    for (int unit : {32, 64, 128, 256, 512}) {
        for (int size = 1; size < 2000; size += 7) {
            CHECK(nyav2::lr_count_units(unit, size) == av2_lr_count_units_in_tile(unit, size));
        }
    }
}

} // namespace

int main() {
    using nyav2::RestorationType;
    av2_rtcd();
    avm_dsp_rtcd();
    check_unit_counts();
    std::mt19937 rng(42);

    // Cases the random ones may miss: every type per plane, every unit size, odd sizes,
    // several tiles both ways, extreme content.
    std::vector<Config> fixed;
    for (ChromaFormat format : {ChromaFormat::Yuv420, ChromaFormat::Yuv422, ChromaFormat::Yuv444}) {
        for (BitDepth depth : {BitDepth::Eight, BitDepth::Ten}) {
            for (int luma_unit : {64, 128, 256, 512}) {
                Config config;
                config.format = format;
                config.depth = depth;
                config.width = 333;
                config.height = 217;
                config.types = {
                    RestorationType::Switchable,
                    RestorationType::Switchable,
                    RestorationType::WienerNonsep
                };
                config.unit_sizes[0] = luma_unit;
                int const max_sub =
                    std::max(nyav2::subsampling_x(format), nyav2::subsampling_y(format));
                int const chroma =
                    std::max(luma_unit >> max_sub, 64 >> nyav2::subsampling_y(format));
                config.unit_sizes[1] = std::min(chroma, 512 >> max_sub);
                config.unit_sizes[2] = config.unit_sizes[1];
                config.content = Content::Smooth;
                fixed.push_back(config);
                config.types = {
                    RestorationType::PcWiener,
                    RestorationType::WienerNonsep,
                    RestorationType::Switchable
                };
                config.content = Content::Extremes;
                fixed.push_back(config);
                config.types = {
                    RestorationType::WienerNonsep,
                    RestorationType::None,
                    RestorationType::WienerNonsep
                };
                config.frame_filters = {true, true, false};
                config.num_classes = 16;
                config.content = Content::Smooth;
                fixed.push_back(config);
            }
            // Smallest chroma units and tiles of 128 both ways.
            Config tiles;
            tiles.format = format;
            tiles.depth = depth;
            tiles.width = 391;
            tiles.height = 301;
            tiles.types = {
                RestorationType::Switchable,
                RestorationType::Switchable,
                RestorationType::Switchable
            };
            int const max_sub =
                std::max(nyav2::subsampling_x(format), nyav2::subsampling_y(format));
            tiles.unit_sizes =
                {64, std::max(512 >> (3 + max_sub), 64 >> nyav2::subsampling_y(format)), 0};
            tiles.unit_sizes[2] = tiles.unit_sizes[1];
            tiles.tile_sb_rows = {0, 2, 4};
            tiles.tile_sb_cols = {0, 2, 4};
            tiles.lossless = true;
            tiles.content = Content::Smooth;
            for (bool within : {false, true}) {
                tiles.disable_across_tiles = within;
                fixed.push_back(tiles);
            }
        }
    }
    for (Config const& config : fixed) {
        run(config, rng);
    }
    for (int i = 0; i < 300; ++i) {
        run(random_config(rng), rng);
    }

    std::vector<std::string> required{
        "format 420",
        "format 422",
        "format 444",
        "format 400",
        "depth 8",
        "depth 10",
        "odd size",
        "tile rows within tiles",
        "tile rows across tiles",
        "tile cols within tiles",
        "tile cols across tiles",
        "lossless",
        "avm optimized path",
        "sb ranges",
        "luma filtered",
        "chroma filtered",
        "luma several units",
        "chroma several units",
    };
    for (std::string const kind : {"luma", "chroma"}) {
        for (std::string const type : {"none", "nonsep", "switchable"}) {
            required.push_back(kind + " frame " + type);
        }
        required.push_back(kind + " unit none");
        required.push_back(kind + " unit nonsep");
        required.push_back(kind + " unit nonsep frame filters");
    }
    required.emplace_back("luma frame pc");
    required.emplace_back("luma unit pc");
    for (int size : {64, 128, 256, 512}) {
        required.push_back("luma unit size " + std::to_string(size));
    }
    for (int size : {32, 64, 128, 256}) {
        required.push_back("chroma unit size " + std::to_string(size));
    }
    for (int classes : {2, 3, 4, 6, 8, 12, 16}) {
        required.push_back("classes " + std::to_string(classes));
    }
    for (int i = 0; i < 4; ++i) {
        required.push_back("cfl_ds " + std::to_string(i));
        required.push_back("filter set " + std::to_string(i));
    }
    if (std::getenv("NY_LR_COVERAGE") != nullptr) {
        for (auto const& [name, count] : coverage()) {
            std::println("{}: {}", name, count);
        }
    }
    for (std::string const& name : required) {
        if (coverage()[name] == 0) {
            std::println(stderr, "never reached: {}", name);
            CHECK(false);
        }
    }
    return check_result();
}
