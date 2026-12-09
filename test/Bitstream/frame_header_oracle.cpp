#include "Bitstream/frame_header.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <print>
#include <random>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

extern "C" {
#include "av2/common/alloccommon.h"
#include "av2/common/frame_buffers.h"
#include "av2/common/level.h"
#include "av2/common/obu_util.h"
#include "av2/common/restoration.h"
#include "av2/common/tile_common.h"
#include "av2/decoder/decodeframe.h"
#include "av2/decoder/decoder.h"
#include "av2/decoder/obu.h"
#include "avm_mem/avm_mem.h"
}

namespace {

using nyav2::BitDepth;
using nyav2::CdefOnSkipTxfm;
using nyav2::CdfAveraging;
using nyav2::ChromaFormat;
using nyav2::FrameType;
using nyav2::InterTools;
using nyav2::ObuType;
using nyav2::Profile;
using nyav2::RestorationType;
using nyav2::SeqForce;
using nyav2::SuperblockSize;
using nyav2::TcqMode;
using nyav2::TxMode;

using Sequence = nyav2::SequenceHeader;
using Frame = nyav2::FrameHeader;

// Syntax branches the random headers reached; every name in `expected_branches` must be hit.
std::map<std::string_view, int>& coverage() {
    static std::map<std::string_view, int> hits;
    return hits;
}

void hit(std::string_view const branch, bool const reached = true) {
    if (reached) {
        ++coverage()[branch];
    }
}

class Random {
  public:
    explicit Random(uint32_t const seed)
        : rng_(seed) {}

    bool coin() {
        return (rng_() & 1U) != 0;
    }

    // One in `n`.
    bool one_in(uint32_t const n) {
        return rng_() % n == 0;
    }

    // Uniform in [lo, hi].
    int range(int const lo, int const hi) {
        return lo + static_cast<int>(rng_() % static_cast<uint32_t>(hi - lo + 1));
    }

    uint32_t u32() {
        return static_cast<uint32_t>(rng_());
    }

    template<typename T>
    T pick(std::span<T const> const values) {
        return values[rng_() % values.size()];
    }

  private:
    std::mt19937 rng_;
};

template<typename T>
T narrow(int const value) {
    return static_cast<T>(value);
}

bool is_monochrome(Sequence const& s) {
    return s.chroma_format == ChromaFormat::Yuv400;
}

int num_planes(Sequence const& s) {
    return is_monochrome(s) ? 1 : 3;
}

int max_segment_count(Sequence const& s) {
    return s.segment.enable_ext_seg ? nyav2::max_segments : nyav2::max_segments / 2;
}

int seq_mib_size_log2(Sequence const& s) {
    return 4 + static_cast<int>(s.partition.sb_size);
}

// SbSize of an intra frame, AV2 spec 5.18.2.
int frame_mib_size_log2(Sequence const& s) {
    return std::min(seq_mib_size_log2(s), 5);
}

int mi_count(uint32_t const samples) {
    return static_cast<int>(2 * ((samples + 7) >> 3U));
}

// --- Random legal sequence headers ------------------------------------------------------------

// AV2 spec 5.4.6 with a single picture header, plus the values AVM asserts for the rest.
InterTools single_picture_inter(InterTools const& signaled) {
    InterTools t;
    t.enabled_motion_modes = {
        .interintra = false,
        .local_warp = false,
        .delta_warp = false,
        .extend_warp = false,
    };
    t.frame_motion_modes_present = false;
    t.enable_six_param_warp_delta = false;
    t.enable_masked_compound = false;
    t.enable_ref_frame_mvs = false;
    t.reduced_ref_frame_mvs_mode = false;
    t.order_hint_bits = 0;
    t.enable_refmvbank = signaled.enable_refmvbank;
    t.drl_reorder = signaled.drl_reorder;
    t.explicit_ref_frame_map = false;
    t.num_ref_frames = 2;
    t.long_term_frame_id_bits = 0;
    t.max_drl_bits = 1;
    t.allow_frame_max_drl_bits = false;
    t.max_bvp_drl_bits = signaled.max_bvp_drl_bits;
    t.allow_frame_max_bvp_drl_bits = signaled.allow_frame_max_bvp_drl_bits;
    t.num_same_ref_compound = 0;
    t.tip = nyav2::TipMode::Disabled;
    t.enable_tip_hole_fill = false;
    t.enable_mv_traj = false;
    t.enable_bawp = signaled.enable_bawp;
    t.enable_cwp = false;
    t.enable_imp_msk_bld = false;
    t.enable_df_sub_pu = false;
    t.enable_tip_explicit_qp = false;
    t.opfl_refine = nyav2::OpflRefine::None;
    t.enable_refinemv = false;
    t.enable_tip_refinemv = false;
    t.enable_bru = false;
    t.enable_adaptive_mvd = false;
    t.enable_mvd_sign_derive = false;
    t.enable_flex_mvres = false;
    t.enable_global_motion = false;
    t.enable_short_refresh_frame_flags = false;
    return t;
}

void random_general(Random& r, Sequence& s) {
    s.seq_header_id = narrow<uint8_t>(r.range(0, 15));
    s.single_picture_header = r.one_in(5);
    constexpr std::array formats{
        ChromaFormat::Yuv400,
        ChromaFormat::Yuv420,
        ChromaFormat::Yuv422,
        ChromaFormat::Yuv444,
    };
    s.chroma_format = r.pick<ChromaFormat>(formats);
    switch (s.chroma_format) {
    case ChromaFormat::Yuv422:
        s.profile = Profile::Main422Ip1;
        break;
    case ChromaFormat::Yuv444:
        s.profile = Profile::Main444Ip1;
        break;
    default:
        s.profile = Profile::Main420Ip2;
        break;
    }
    s.bit_depth = r.coin() ? BitDepth::Eight : BitDepth::Ten;
    s.level_idx = narrow<uint8_t>(r.one_in(4) ? nyav2::max_parameters_level : r.range(0, 21));
    s.tier = s.level_idx > 3 && !s.single_picture_header && r.coin() ? nyav2::Tier::High
                                                                     : nyav2::Tier::Main;
    if (s.single_picture_header) {
        s.layers = {
            .lcr_id = 0,
            .still_picture = true,
            .max_tlayer_id = 0,
            .max_mlayer_id = 0,
            .max_mlayer_count = 1,
            .monotonic_output_order = true,
            .mlayer_dependency = std::nullopt,
            .tlayer_dependency = std::nullopt,
        };
    } else {
        s.layers.still_picture = r.one_in(6);
        s.layers.max_tlayer_id = narrow<uint8_t>(r.coin() ? 0 : r.range(1, nyav2::max_tlayer_id));
        s.layers.max_mlayer_id = narrow<uint8_t>(r.coin() ? 0 : r.range(1, 2));
        s.layers.monotonic_output_order = r.coin();
    }

    // Mostly small frames; some wider than one 4096 sample tile to reach the level limits.
    bool const wide = r.one_in(10);
    bool const tiny = r.one_in(3);
    int width = wide ? r.range(4097, 9000) : tiny ? r.range(1, 72) : r.range(1, 1100);
    int height = wide ? r.range(1, 72) : tiny ? r.range(1, 72) : r.range(1, 700);
    if (s.level_idx != nyav2::max_parameters_level) {
        int const max_picture = av2_level_defs[s.level_idx].max_picture_size;
        height = std::max(1, std::min(height, max_picture / width));
    }
    s.max_frame_width = static_cast<uint32_t>(width);
    s.max_frame_height = static_cast<uint32_t>(height);
    auto const bits_for = [&](int const size) {
        int const needed = std::max(1, std::bit_width(static_cast<uint32_t>(size - 1)));
        return narrow<uint8_t>(r.one_in(4) ? r.range(needed, 16) : needed);
    };
    s.frame_width_bits = bits_for(width);
    s.frame_height_bits = bits_for(height);
    if (r.one_in(4)) {
        // A window inside the frame whose left and top edges sit on chroma samples at the
        // maximum size (spec 6.17.5); smaller frames scale it and may break that.
        bool const mono = s.chroma_format == ChromaFormat::Yuv400;
        bool const odd_x = mono || s.chroma_format == ChromaFormat::Yuv444;
        bool const odd_y = mono || s.chroma_format != ChromaFormat::Yuv420;
        auto const offsets = [&](int const size, bool const odd) {
            int const first = r.range(0, std::min(size - 1, 9));
            int const aligned = odd ? first : first & ~1;
            int const second = r.range(0, std::min(size - 1 - aligned, 9));
            return std::pair{static_cast<uint32_t>(aligned), static_cast<uint32_t>(second)};
        };
        auto const [left, right] = offsets(width, odd_x);
        auto const [top, bottom] = offsets(height, odd_y);
        s.cropping_window = nyav2::CroppingWindow{
            .left = left,
            .right = right,
            .top = top,
            .bottom = bottom,
        };
    }
}

void random_tools(Random& r, Sequence& s) {
    bool const mono = is_monochrome(s);
    bool const sph = s.single_picture_header;
    constexpr std::array sb_sizes{
        SuperblockSize::Sb64,
        SuperblockSize::Sb128,
        SuperblockSize::Sb256
    };
    s.partition.sb_size = r.pick<SuperblockSize>(sb_sizes);
    s.partition.enable_sdp = !mono && r.coin();
    s.partition.enable_extended_sdp = s.partition.enable_sdp && !sph && r.coin();

    s.segment.enable_ext_seg = r.coin();
    if (r.one_in(3)) {
        nyav2::SegmentationInfo info{.allow_seg_info_change = r.coin()};
        for (int i = 0; i < max_segment_count(s); ++i) {
            nyav2::SegmentFeatures& features = info.segments[static_cast<size_t>(i)];
            if (r.one_in(3)) {
                features.alt_q = narrow<int16_t>(r.range(-351, 351));
            }
            features.skip = r.one_in(4);
            features.global_mv = r.one_in(4);
        }
        s.segment.seg_info = info;
    }

    InterTools& t = s.inter;
    t.order_hint_bits = narrow<uint8_t>(r.range(1, 16));
    t.num_ref_frames = narrow<uint8_t>(r.one_in(3) ? 8 : r.range(1, 16));
    t.long_term_frame_id_bits = narrow<uint8_t>(r.range(0, 7));
    t.max_bvp_drl_bits = narrow<uint8_t>(r.range(1, 3));
    t.allow_frame_max_bvp_drl_bits = r.coin();
    t.enable_short_refresh_frame_flags = r.coin();
    if (s.level_idx != nyav2::max_parameters_level) {
        // av2_get_max_level_ref_frames(), with room for a second decode of the frame.
        int64_t const max_picture = av2_level_defs[s.level_idx].max_picture_size;
        int64_t const limit =
            (max_picture * 8 / (int64_t{s.max_frame_width} * s.max_frame_height)) - 1;
        t.num_ref_frames =
            narrow<uint8_t>(static_cast<int>(std::min<int64_t>(t.num_ref_frames, limit)));
    }
    if (sph) {
        t = single_picture_inter(t);
    }

    constexpr std::array forces{SeqForce::Off, SeqForce::On, SeqForce::PerFrame};
    s.screen_content.screen_content_tools = sph ? SeqForce::PerFrame : r.pick<SeqForce>(forces);
    bool const choose_imv = sph || s.screen_content.screen_content_tools == SeqForce::Off;
    s.screen_content.integer_mv = choose_imv ? SeqForce::PerFrame : r.pick<SeqForce>(forces);

    auto const random_delta_q = [&] {
        return narrow<int8_t>(r.coin() ? 0 : r.range(-23, 8));
    };
    nyav2::TransformQuantEntropyTools& q = s.transform_quant_entropy;
    q.enable_chroma_dctonly = false;
    q.enable_cctx = !mono && r.coin();
    q.enable_inter_ddt = !sph && r.coin();
    constexpr std::array tcqs{TcqMode::Disabled, TcqMode::Enabled, TcqMode::PerFrame};
    q.tcq = r.pick<TcqMode>(std::span{tcqs}.first(sph ? 2 : 3));
    q.enable_parity_hiding = q.tcq != TcqMode::Enabled && r.coin();
    constexpr std::array averagings{CdfAveraging::Off, CdfAveraging::Frames, CdfAveraging::Tiles};
    q.cdf_averaging = sph ? CdfAveraging::Tiles : r.pick<CdfAveraging>(averagings);
    q.separate_uv_delta_q = !mono && r.coin();
    q.equal_ac_dc_q = r.coin();
    q.base_y_dc_delta_q = q.equal_ac_dc_q ? int8_t{0} : random_delta_q();
    q.y_dc_delta_q_enabled = !q.equal_ac_dc_q && r.coin();
    q.base_uv_ac_delta_q = mono ? int8_t{0} : random_delta_q();
    q.uv_ac_delta_q_enabled = !mono && r.coin();
    q.base_uv_dc_delta_q = mono              ? int8_t{0}
                           : q.equal_ac_dc_q ? q.base_uv_ac_delta_q
                                             : random_delta_q();
    q.uv_dc_delta_q_enabled = !mono && !q.equal_ac_dc_q && r.coin();

    nyav2::FilterTools& f = s.filter;
    f.disable_loopfilters_across_tiles = r.coin();
    f.enable_cdef = r.coin();
    f.enable_gdf = r.coin();
    f.gdf_unit_matches_sb_size =
        f.enable_gdf && s.partition.sb_size == SuperblockSize::Sb64 && r.coin();
    f.restoration = std::nullopt;
    if (r.coin()) {
        f.restoration = nyav2::LoopRestorationTools{
            .disable_pc_wiener = r.one_in(3),
            .disable_wiener_nonsep = r.one_in(3),
            .disable_chroma_wiener_nonsep = r.one_in(3),
        };
    }
    f.enable_ccso = r.coin();
    f.ccso_unit_matches_sb_size = f.enable_ccso && r.coin();
    constexpr std::array skips{
        CdefOnSkipTxfm::Disabled,
        CdefOnSkipTxfm::AlwaysOn,
        CdefOnSkipTxfm::Adaptive,
    };
    f.cdef_on_skip_txfm = sph ? CdefOnSkipTxfm::Adaptive : r.pick<CdefOnSkipTxfm>(skips);
    f.df_par_bits = narrow<uint8_t>(r.range(2, 5));
    s.film_grain_params_present = r.coin();
}

Sequence random_sequence(Random& r) {
    for (;;) {
        Sequence s;
        random_general(r, s);
        random_tools(r, s);
        if (validate(s)) {
            return s;
        }
    }
}

// --- Random legal frame headers -------------------------------------------------------------

// LosslessArray[segmentId], AV2 spec 5.18.2.
bool segment_lossless(Sequence const& s, Frame const& f, int const id) {
    int qindex = f.quantization.base_q_idx;
    if (f.segmentation) {
        auto const alt_q = f.segmentation->segments[static_cast<size_t>(id)].alt_q;
        if (alt_q) {
            int const max_q = s.bit_depth == BitDepth::Eight ? 255 : 303;
            qindex = std::clamp(qindex + *alt_q, 0, max_q);
        }
    }
    nyav2::QuantizationParams const& q = f.quantization;
    nyav2::TransformQuantEntropyTools const& t = s.transform_quant_entropy;
    return qindex == 0 && !f.delta_q_res && q.delta_q_y_dc + t.base_y_dc_delta_q <= 0
           && q.delta_q_u_dc + t.base_uv_dc_delta_q <= 0
           && q.delta_q_v_dc + t.base_uv_dc_delta_q <= 0
           && q.delta_q_u_ac + t.base_uv_ac_delta_q <= 0
           && q.delta_q_v_ac + t.base_uv_ac_delta_q <= 0;
}

bool coded_lossless(Sequence const& s, Frame const& f) {
    for (int id = 0; id < max_segment_count(s); ++id) {
        if (!segment_lossless(s, f, id)) {
            return false;
        }
    }
    return true;
}

// AVM's tile limits for the frame, before any tile syntax.
CommonTileParams avm_tile_limits(Sequence const& s, Frame const& f) {
    CommonTileParams tiles{};
    av2_get_tile_limits(
        &tiles,
        mi_count(f.frame_height),
        mi_count(f.frame_width),
        frame_mib_size_log2(s),
        seq_mib_size_log2(s),
        s.level_idx,
        s.tier == nyav2::Tier::High ? 1 : 0
    );
    return tiles;
}

// AVM's tile grid for the tile info in `f`.
CommonTileParams avm_tile_grid(Sequence const& s, Frame const& f) {
    CommonTileParams tiles = avm_tile_limits(s, f);
    if (auto const* uniform = std::get_if<nyav2::UniformTileSpacing>(&f.tile_info.spacing)) {
        tiles.uniform_spacing = 1;
        tiles.log2_cols = uniform->cols_log2;
        av2_calculate_tile_cols(&tiles);
        tiles.log2_rows = uniform->rows_log2;
        av2_calculate_tile_rows(&tiles);
        return tiles;
    }
    auto const& spacing = std::get<nyav2::ExplicitTileSpacing>(f.tile_info.spacing);
    tiles.uniform_spacing = 0;
    int start = 0;
    tiles.cols = static_cast<int>(spacing.col_widths_sb.size());
    for (size_t i = 0; i < spacing.col_widths_sb.size(); ++i) {
        tiles.col_start_sb[i] = start;
        start += static_cast<int>(spacing.col_widths_sb[i]);
    }
    tiles.col_start_sb[spacing.col_widths_sb.size()] = start;
    av2_calculate_tile_cols(&tiles);
    start = 0;
    tiles.rows = static_cast<int>(spacing.row_heights_sb.size());
    for (size_t i = 0; i < spacing.row_heights_sb.size(); ++i) {
        tiles.row_start_sb[i] = start;
        start += static_cast<int>(spacing.row_heights_sb[i]);
    }
    tiles.row_start_sb[spacing.row_heights_sb.size()] = start;
    av2_calculate_tile_rows(&tiles);
    return tiles;
}

std::vector<uint32_t> random_explicit_sizes(Random& r, int const total_sb, int const max_sb) {
    std::vector<uint32_t> sizes;
    int remaining = total_sb;
    bool const narrow_tiles = r.coin();
    while (remaining > 0 && sizes.size() < nyav2::max_tile_cols) {
        int const limit = std::min({remaining, max_sb, narrow_tiles ? 2 : max_sb});
        int const size = r.range(1, limit);
        sizes.push_back(static_cast<uint32_t>(size));
        remaining -= size;
    }
    return sizes;
}

void random_tile_info(Random& r, Sequence const& s, Frame& f) {
    CommonTileParams tiles = avm_tile_limits(s, f);
    if (r.coin()) {
        auto const pick_log2 = [&](int const min, int const max) {
            return narrow<uint8_t>(r.coin() ? min : r.range(min, std::max(min, max)));
        };
        uint8_t const cols_log2 = pick_log2(tiles.min_log2_cols, tiles.max_log2_cols);
        tiles.uniform_spacing = 1;
        tiles.log2_cols = cols_log2;
        av2_calculate_tile_cols(&tiles);
        f.tile_info.spacing = nyav2::UniformTileSpacing{
            .cols_log2 = cols_log2,
            .rows_log2 = pick_log2(tiles.min_log2_rows, tiles.max_log2_rows),
        };
    } else {
        nyav2::ExplicitTileSpacing spacing;
        spacing.col_widths_sb = random_explicit_sizes(r, tiles.sb_cols, tiles.max_width_sb);
        f.tile_info.spacing = spacing;
        tiles = avm_tile_grid(s, f);
        spacing.row_heights_sb = random_explicit_sizes(r, tiles.sb_rows, tiles.max_height_sb);
        f.tile_info.spacing = spacing;
    }
    CommonTileParams const grid = avm_tile_grid(s, f);
    int const count = grid.cols * grid.rows;
    if (count > 1) {
        if (s.transform_quant_entropy.cdf_averaging != CdfAveraging::Tiles) {
            f.tile_info.context_update_tile_id = static_cast<uint32_t>(r.range(0, count - 1));
        }
        f.tile_info.tile_size_bytes = narrow<uint8_t>(r.range(1, 4));
    }
}

int8_t random_delta_q(Random& r, int const base, bool const lossless) {
    if (lossless) {
        return narrow<int8_t>(r.range(-64, std::min(63, -base)));
    }
    return narrow<int8_t>(r.coin() ? 0 : r.range(-64, 63));
}

void random_quantization(Random& r, Sequence const& s, Frame& f) {
    nyav2::TransformQuantEntropyTools const& t = s.transform_quant_entropy;
    bool const lossless = r.one_in(6);
    int const max_q = s.bit_depth == BitDepth::Eight ? 255 : 303;
    nyav2::QuantizationParams& q = f.quantization;
    q.base_q_idx = static_cast<uint16_t>(lossless ? 0 : r.range(0, max_q));
    if (t.y_dc_delta_q_enabled) {
        q.delta_q_y_dc = random_delta_q(r, t.base_y_dc_delta_q, lossless);
    }
    if (!is_monochrome(s)) {
        if (t.uv_ac_delta_q_enabled) {
            q.delta_q_u_ac = random_delta_q(r, t.base_uv_ac_delta_q, lossless);
        }
        if (t.equal_ac_dc_q) {
            q.delta_q_u_dc = q.delta_q_u_ac;
        } else if (t.uv_dc_delta_q_enabled) {
            q.delta_q_u_dc = random_delta_q(r, t.base_uv_dc_delta_q, lossless);
        }
        q.delta_q_v_ac = q.delta_q_u_ac;
        q.delta_q_v_dc = q.delta_q_u_dc;
        if (t.separate_uv_delta_q && r.coin()) {
            if (t.uv_ac_delta_q_enabled) {
                q.delta_q_v_ac = random_delta_q(r, t.base_uv_ac_delta_q, lossless);
            }
            if (t.equal_ac_dc_q) {
                q.delta_q_v_dc = q.delta_q_v_ac;
            } else if (t.uv_dc_delta_q_enabled) {
                q.delta_q_v_dc = random_delta_q(r, t.base_uv_dc_delta_q, lossless);
            }
        }
    }

    if (r.coin()) {
        nyav2::SegmentationParams seg;
        auto const& seq_info = s.segment.seg_info;
        if (seq_info && (!seq_info->allow_seg_info_change || r.coin())) {
            seg.segments = seq_info->segments;
        } else {
            for (int i = 0; i < max_segment_count(s); ++i) {
                nyav2::SegmentFeatures& features = seg.segments[static_cast<size_t>(i)];
                if (r.one_in(3)) {
                    features.alt_q = narrow<int16_t>(
                        lossless && r.coin() ? r.range(-351, 0) : r.range(-351, 351)
                    );
                }
                features.skip = r.one_in(4);
                features.global_mv = r.one_in(4);
            }
        }
        f.segmentation = seg;
    }
    if (q.base_q_idx > 0 && r.coin()) {
        f.delta_q_res = narrow<uint8_t>(r.range(0, 3));
    }
    if (r.coin()) {
        nyav2::QmParams qm;
        qm.count = narrow<uint8_t>(f.segmentation ? r.range(1, nyav2::max_qm_count) : 1);
        for (size_t i = 0; i < qm.count; ++i) {
            nyav2::QmLevels& levels = qm.levels[i];
            levels.y = narrow<uint8_t>(r.range(0, 15));
            levels.u = levels.y;
            levels.v = levels.y;
            if (!is_monochrome(s) && r.coin()) {
                levels.u = narrow<uint8_t>(r.range(0, 15));
                levels.v = t.separate_uv_delta_q ? narrow<uint8_t>(r.range(0, 15)) : levels.u;
            }
        }
        f.qm = qm;
        for (int id = 0; id < max_segment_count(s); ++id) {
            if (!segment_lossless(s, f, id)) {
                f.qm->segment_index[static_cast<size_t>(id)] =
                    narrow<uint8_t>(r.range(0, qm.count - 1));
            }
        }
    }
}

// indexToTool of lr_params() for one plane.
std::vector<RestorationType> restoration_tools(
    nyav2::LoopRestorationTools const& disable,
    int const plane
) {
    std::vector<RestorationType> tools{RestorationType::None};
    if (plane == 0 && !disable.disable_pc_wiener) {
        tools.push_back(RestorationType::PcWiener);
    }
    if (!(plane == 0 ? disable.disable_wiener_nonsep : disable.disable_chroma_wiener_nonsep)) {
        tools.push_back(RestorationType::WienerNonsep);
    }
    if (tools.size() > 2) {
        tools.push_back(RestorationType::Switchable);
    }
    return tools;
}

// AVM's translate_pcwiener_filters_to_wienerns: the 64 pixel classified filters of set 0 as
// Wiener coefficients, by filter number.
std::array<nyav2::WienerNsCoeffs, 64> const& avm_translated_pc_wiener() {
    static auto const table = [] {
        std::array<nyav2::WienerNsCoeffs, 64> filters{};
        auto const cm = std::make_unique<AV2_COMMON>();
        allocate_frame_filter_dictionary(cm.get());
        translate_pcwiener_filters_to_wienerns(cm.get());
        for (size_t f = 0; f < filters.size(); ++f) {
            for (size_t j = 0; j < 12; ++j) {
                filters[f][j] = cm->translated_pcwiener_filters[(f * MAX_NUM_DICTIONARY_TAPS) + j];
            }
        }
        free_frame_filter_dictionary(cm.get());
        return filters;
    }();
    return table;
}

// Shuffled_Index (spec 5.20.10.6; the local table of AVM's set_frame_filter_dictionary).
constexpr std::array<int, 64> shuffled_index{
    16, 7,  58, 21, 12, 61, 26, 38, 18, 30, 50, 45, 23, 49, 43, 62, 42, 54, 27, 36, 17, 44,
    32, 34, 4,  24, 52, 31, 37, 11, 33, 19, 35, 6,  22, 53, 63, 25, 41, 47, 1,  59, 0,  28,
    40, 55, 48, 8,  5,  51, 9,  46, 56, 60, 15, 2,  13, 14, 57, 29, 3,  20, 39, 10,
};

// The filter class c is predicted from (fill_first_slot_of_bank_with_filter_match), from AVM's
// translated filters.
nyav2::WienerNsCoeffs predicted_frame_filter(
    nyav2::WienerNsFrameFilters const& filters,
    int const match
) {
    if (match == 0) {
        return {};
    }
    if (match < filters.num_classes) {
        return filters.classes[static_cast<size_t>(match - 1)].coeffs;
    }
    return avm_translated_pc_wiener()[static_cast<size_t>(
        shuffled_index[static_cast<size_t>(match - filters.num_classes)]
    )];
}

nyav2::WienerNsCoeffs random_wiener_coeffs(Random& r, bool const chroma) {
    nyav2::WienerNsCoeffs c{};
    int const style = r.range(0, 4);
    for (int j = 0; j < nyav2::wiener_ns_coeff_count(chroma); ++j) {
        int const min = nyav2::wiener_ns_min(chroma, j);
        int const max = min + (1 << nyav2::wiener_ns_k(chroma, j)) - 1;
        int v = r.range(min, max);
        if (style == 1) {
            v = r.coin() ? min : max;
        }
        c[static_cast<size_t>(j)] = narrow<int16_t>(v);
    }
    if (style >= 3) {
        int const subset = r.range(0, nyav2::wiener_ns_subset_count(chroma) - 1);
        auto const& present =
            nyav2::wiener_ns_taps_present[chroma ? 1U : 0U][static_cast<size_t>(subset)];
        for (size_t j = 0; j < c.size(); ++j) {
            c[j] = present[j] != 0 ? c[j] : int16_t{0};
        }
    }
    if (chroma && r.coin()) {
        for (size_t j = nyav2::wiener_ns_short_coeffs; j < c.size(); j += 2) {
            c[j + 1] = c[j];
        }
    }
    return c;
}

// frame_filters_on with random classes, match indices and coefficients.
nyav2::WienerNsFrameFilters random_frame_filters(Random& r, Sequence const& s, int const plane) {
    constexpr std::array<int, 8> class_counts{1, 2, 3, 4, 6, 8, 12, 16};
    bool const chroma = plane > 0;
    nyav2::WienerNsFrameFilters filters;
    filters.num_classes = narrow<uint8_t>(chroma ? 1 : r.pick<int>(class_counts));
    int const pc_filters =
        chroma || s.filter.restoration->disable_pc_wiener ? 0 : 64 - filters.num_classes;
    for (int c = 0; c < filters.num_classes; ++c) {
        nyav2::WienerNsFrameClass& cls = filters.classes[static_cast<size_t>(c)];
        int const match = pc_filters > 0 && r.coin()
                              ? filters.num_classes + r.range(0, pc_filters - 1)
                              : r.range(0, c);
        cls.match_index = narrow<uint8_t>(match);
        cls.coeffs =
            r.one_in(3) ? predicted_frame_filter(filters, match) : random_wiener_coeffs(r, chroma);
    }
    return filters;
}

void random_restoration(Random& r, Sequence const& s, Frame& f) {
    nyav2::RestorationParams& lr = f.restoration;
    for (int plane = 0; plane < num_planes(s); ++plane) {
        std::vector<RestorationType> const tools = restoration_tools(*s.filter.restoration, plane);
        auto const p = static_cast<size_t>(plane);
        lr.types[p] = r.coin() ? RestorationType::None : r.pick<RestorationType>(tools);
        if ((lr.types[p] == RestorationType::WienerNonsep
             || lr.types[p] == RestorationType::Switchable)
            && r.coin()) {
            lr.frame_filters[p] = random_frame_filters(r, s, plane);
        }
    }
    int const max_shift = frame_mib_size_log2(s) == 4 ? 3 : 2;
    if (lr.types[0] != RestorationType::None) {
        lr.luma_unit_shift = narrow<uint8_t>(r.range(0, max_shift));
    }
    if (lr.types[1] != RestorationType::None || lr.types[2] != RestorationType::None) {
        lr.chroma_unit_shift = narrow<uint8_t>(r.range(0, max_shift));
    }
}

void random_ccso(Random& r, Sequence const& s, Frame& f) {
    constexpr std::array<std::array<int, 4>, 4> quant_size{{
        {16, 8, 32, 0},
        {56, 40, 64, 128},
        {48, 24, 96, 192},
        {80, 112, 160, 256},
    }};
    nyav2::CcsoParams ccso;
    for (int plane = 0; plane < num_planes(s); ++plane) {
        if (r.coin()) {
            continue;
        }
        nyav2::CcsoPlaneParams p;
        p.bo_only = r.coin();
        p.scale_idx = narrow<uint8_t>(r.range(0, 3));
        if (!p.bo_only) {
            p.quant_idx = narrow<uint8_t>(r.range(0, 3));
            p.ext_filter = narrow<uint8_t>(r.range(0, 6));
            p.edge_clf = quant_size[p.scale_idx][p.quant_idx] != 0 && r.coin();
        }
        p.max_band_log2 = narrow<uint8_t>(r.range(0, p.bo_only ? 6 : 3));
        int const intervals = p.bo_only ? 1 : 3 - (p.edge_clf ? 1 : 0);
        int const count = intervals * intervals * (1 << p.max_band_log2);
        for (size_t i = 0; std::cmp_less(i, count); ++i) {
            p.offset_idx[i] = narrow<uint8_t>(r.range(0, 7));
        }
        ccso.planes[static_cast<size_t>(plane)] = p;
    }
    f.ccso = ccso;
}

void random_filters(Random& r, Sequence const& s, Frame& f, bool const lossless) {
    bool const sph = s.single_picture_header;
    if (lossless) {
        return;
    }
    nyav2::DeblockingParams& df = f.deblocking;
    df.apply[0] = r.coin();
    df.apply[1] = r.coin();
    if (num_planes(s) > 1 && (df.apply[0] || df.apply[1])) {
        df.apply[2] = r.coin();
        df.apply[3] = r.coin();
    }
    int const half = 1 << (s.filter.df_par_bits - 1);
    for (size_t i = 0; i < 4; ++i) {
        if (df.apply[i]) {
            df.delta_q[i] = r.coin() ? narrow<int8_t>(r.range(-half, half - 1))
                            : i == 1 ? df.delta_q[0]
                                     : int8_t{0};
        }
    }
    CommonTileParams const grid = avm_tile_grid(s, f);
    if (s.filter.enable_gdf && (sph || r.coin())) {
        bool const many_blocks =
            f.frame_width > 256 || f.frame_height > 256 || grid.cols * grid.rows > 1;
        f.gdf = nyav2::GdfParams{
            .per_block = many_blocks && r.coin(),
            .pic_qc_idx = narrow<uint8_t>(r.range(0, 3)),
            .pic_scale_idx = narrow<uint8_t>(r.range(0, 3)),
        };
    }
    if (s.filter.enable_cdef && (sph || r.coin())) {
        nyav2::CdefParams cdef;
        cdef.damping = narrow<uint8_t>(r.range(3, 6));
        cdef.strength_count = narrow<uint8_t>(r.range(1, nyav2::max_cdef_strengths));
        CdefOnSkipTxfm const on_skip = s.filter.cdef_on_skip_txfm;
        cdef.on_skip_txfm =
            on_skip == CdefOnSkipTxfm::Adaptive ? r.coin() : on_skip == CdefOnSkipTxfm::AlwaysOn;
        auto const strength = [&] {
            constexpr std::array<uint8_t, 4> secondaries{0, 1, 2, 4};
            return nyav2::CdefStrength{
                .primary = narrow<uint8_t>(r.coin() ? 0 : r.range(0, 15)),
                .secondary = r.pick<uint8_t>(secondaries),
            };
        };
        for (size_t i = 0; i < cdef.strength_count; ++i) {
            cdef.luma[i] = strength();
            if (num_planes(s) > 1) {
                cdef.chroma[i] = strength();
            }
        }
        f.cdef = cdef;
    }
    if (s.filter.restoration) {
        random_restoration(r, s, f);
    }
    if (s.filter.enable_ccso && (sph || r.coin())) {
        random_ccso(r, s, f);
    }
}

Frame random_frame(Random& r, Sequence const& s) {
    Frame f;
    bool const sph = s.single_picture_header;
    constexpr std::array types{
        ObuType::ClosedLoopKey,
        ObuType::OpenLoopKey,
        ObuType::RegularTileGroup,
        ObuType::LeadingTileGroup,
    };
    f.obu_type = sph || s.layers.still_picture ? ObuType::ClosedLoopKey : r.pick<ObuType>(types);
    bool const key = f.obu_type == ObuType::ClosedLoopKey || f.obu_type == ObuType::OpenLoopKey;
    f.frame_type = key ? FrameType::Key : FrameType::IntraOnly;
    int const lt_bits = s.inter.long_term_frame_id_bits;
    int const lt_limit = (1 << lt_bits) - 1;
    if (key && lt_limit > 0 && r.coin()) {
        f.long_term_id = narrow<uint8_t>(r.range(0, lt_limit - 1));
    }
    if (f.obu_type == ObuType::OpenLoopKey && lt_bits != 0) {
        // AVM rejects ids that name no frame in its DPB, so the oracle stores one frame per
        // distinct id: at most NumRefFrames of them.
        std::vector<uint8_t> ids;
        int const distinct = r.range(1, std::min({int{s.inter.num_ref_frames}, lt_limit, 7}));
        for (int i = 0; i < distinct; ++i) {
            ids.push_back(narrow<uint8_t>(r.range(0, lt_limit - 1)));
        }
        int const count = r.range(0, 7);
        for (int i = 0; i < count; ++i) {
            f.ref_long_term_ids.push_back(r.pick<uint8_t>(ids));
        }
    }
    f.immediate_output =
        sph || s.layers.still_picture || (f.obu_type != ObuType::OpenLoopKey && r.coin());
    f.implicit_output = !f.immediate_output && !s.layers.monotonic_output_order && r.coin();
    f.order_hint = r.u32() & ((1U << s.inter.order_hint_bits) - 1);

    int const ref_frames = s.inter.num_ref_frames;
    uint32_t const all = (1U << ref_frames) - 1;
    auto const one_frame = [&] {
        return 1U << r.range(0, ref_frames - 1);
    };
    if (f.obu_type == ObuType::ClosedLoopKey && s.layers.max_mlayer_id == 0) {
        f.refresh_frame_flags = all;
    } else if (s.inter.enable_short_refresh_frame_flags) {
        f.refresh_frame_flags = !key && r.one_in(3) ? 0 : one_frame();
    } else {
        f.refresh_frame_flags = r.u32() & all;
        if (!key && ref_frames > 1 && f.refresh_frame_flags == all) {
            f.refresh_frame_flags &= ~one_frame();
        }
    }
    if (!f.immediate_output && f.refresh_frame_flags == 0) {
        f.refresh_frame_flags = one_frame();
    }

    f.frame_width = s.max_frame_width;
    f.frame_height = s.max_frame_height;
    if (!sph && r.coin()) {
        f.frame_width = static_cast<uint32_t>(r.range(1, static_cast<int>(s.max_frame_width)));
        f.frame_height = static_cast<uint32_t>(r.range(1, static_cast<int>(s.max_frame_height)));
    }
    SeqForce const scc = s.screen_content.screen_content_tools;
    f.allow_screen_content_tools = scc == SeqForce::PerFrame ? r.coin() : scc == SeqForce::On;
    SeqForce const imv = s.screen_content.integer_mv;
    f.force_integer_mv = f.allow_screen_content_tools
                         && (imv == SeqForce::PerFrame ? r.coin() : imv == SeqForce::On);
    if (r.coin()) {
        bool const global = r.coin();
        f.intrabc = nyav2::IntraBcParams{
            .allow_global = global,
            .allow_local = !global || r.coin(),
            .max_bvp_drl_bits = s.inter.allow_frame_max_bvp_drl_bits
                                    ? narrow<uint8_t>(r.range(1, 3))
                                    : s.inter.max_bvp_drl_bits,
        };
    }
    f.disable_cdf_update = r.coin();
    random_tile_info(r, s, f);
    random_quantization(r, s, f);

    bool const lossless = coded_lossless(s, f);
    TcqMode const tcq = s.transform_quant_entropy.tcq;
    f.allow_tcq = !lossless && (tcq == TcqMode::PerFrame ? r.coin() : tcq == TcqMode::Enabled);
    f.allow_parity_hiding =
        !lossless && s.transform_quant_entropy.enable_parity_hiding && !f.allow_tcq && r.coin();
    random_filters(r, s, f, lossless);
    f.tx_mode = lossless ? TxMode::Only4x4 : r.coin() ? TxMode::Select : TxMode::Largest;
    f.reduced_tx_set = narrow<uint8_t>(r.range(0, 3));
    if (s.film_grain_params_present && (f.immediate_output || f.implicit_output)
        && (sph || r.coin())) {
        f.film_grain = nyav2::FilmGrainConfig{
            .model_id = narrow<uint8_t>(r.range(0, 7)),
            .grain_seed = static_cast<uint16_t>(r.u32()),
        };
    }
    return f;
}

// --- AVM's decoder reads back what we write ---------------------------------------------------

std::vector<uint8_t> sequence_obu(Sequence const& s, uint8_t const xlayer) {
    std::vector<uint8_t> obu;
    nyav2::write_sequence_header_obu(obu, s, xlayer);
    return obu;
}

// av2_read_tilegroup_header() under AVM's error handler. Returns the bytes AVM consumed, or -1
// when AVM raised an error. `bits` receives the read position.
int32_t read_tile_group_header(
    AV2Decoder* const pbi,
    std::span<uint8_t const> const payload,
    OBU_TYPE const type,
    int const xlayer,
    uint32_t* const bits
) {
    AV2_COMMON* const cm = &pbi->common;
    avm_read_bit_buffer rb{};
    av2_init_read_bit_buffer(pbi, &rb, payload.data(), payload.data() + payload.size());
    uint8_t const* end = nullptr;
    int first_tile_group = 0;
    int start_tile = 0;
    int end_tile = 0;
    if (setjmp(cm->error.jmp) != 0) {
        cm->error.setjmp = 0;
        return -1;
    }
    cm->error.setjmp = 1;
    int32_t const size = av2_read_tilegroup_header(
        pbi,
        &rb,
        payload.data(),
        &end,
        &first_tile_group,
        &start_tile,
        &end_tile,
        type,
        xlayer
    );
    cm->error.setjmp = 0;
    *bits = rb.bit_offset;
    return size;
}

class AvmDecoder {
  public:
    AvmDecoder()
        : pool_(static_cast<BufferPool*>(avm_calloc(1, sizeof(BufferPool)))) {
        CHECK(pool_ != nullptr);
        CHECK(pthread_mutex_init(&pool_->pool_mutex, nullptr) == 0);
        pool_->get_fb_cb = av2_get_frame_buffer;
        pool_->release_fb_cb = av2_release_frame_buffer;
        CHECK(av2_alloc_internal_frame_buffers(&pool_->int_frame_buffers) == 0);
        pool_->cb_priv = &pool_->int_frame_buffers;
        decoder_ = av2_decoder_create(pool_);
        CHECK(decoder_ != nullptr);
        std::ranges::fill(std::as_writable_bytes(std::span{obu_list_}), std::byte{0xFF});
        decoder_->obu_list = obu_list_.data();
    }

    ~AvmDecoder() {
        AV2_COMMON* const cm = &decoder_->common;
        release_frames();
        decoder_->obu_list = nullptr;
        av2_remove_common(cm);
        av2_free_restoration_buffers(cm);
        av2_decoder_remove(decoder_);
        av2_free_ref_frame_buffers(pool_);
        av2_free_internal_frame_buffers(&pool_->int_frame_buffers);
        pthread_mutex_destroy(&pool_->pool_mutex);
        avm_free(pool_);
    }

    AvmDecoder(AvmDecoder const&) = delete;
    AvmDecoder& operator=(AvmDecoder const&) = delete;

    AV2Decoder const& state() const {
        return *decoder_;
    }

    // Decodes the sequence header OBU and makes it the active one, as a key frame would.
    bool load_sequence(Sequence const& s, uint8_t const xlayer) {
        std::vector<uint8_t> const obu = sequence_obu(s, xlayer);
        AV2_COMMON* const cm = &decoder_->common;
        cm->error.error_code = AVM_CODEC_OK;
        uint8_t const* end = nullptr;
        int const status =
            avm_decode_frame_from_obus(decoder_, obu.data(), obu.data() + obu.size(), &end);
        if (status < 0 || cm->error.error_code != AVM_CODEC_OK) {
            std::println(
                stderr,
                "AVM sequence header: {}",
                cm->error.has_detail != 0 ? cm->error.detail : "error"
            );
            return false;
        }
        decoder_->active_seq[xlayer] = decoder_->seq_list[xlayer][s.seq_header_id];
        return true;
    }

    // Reads the tile group OBU `obu` as the first VCL OBU of a temporal unit. Returns false
    // when AVM rejects it.
    bool read_frame(
        Sequence const& s,
        Frame const& f,
        std::span<uint8_t const> const obu,
        uint8_t const xlayer
    ) {
        ::ObuHeader header{};
        size_t payload_size = 0;
        size_t header_size = 0;
        if (avm_read_obu_header_and_size(
                obu.data(),
                obu.size(),
                &header,
                &payload_size,
                &header_size
            )
            != AVM_CODEC_OK) {
            return false;
        }
        CHECK(header.type == static_cast<OBU_TYPE>(f.obu_type));
        CHECK(header_size + payload_size == obu.size());
        AV2Decoder* const pbi = decoder_;
        AV2_COMMON* const cm = &pbi->common;
        cm->error.error_code = AVM_CODEC_OK;
        cm->error.has_detail = 0;

        // Each header starts a coded video sequence of its own: drop what the previous one left.
        release_frames();
        pbi->need_resync = 0; // would drop the DPB set up below
        pbi->olk_encountered = 0;
        for (int layer = 0; layer < MAX_NUM_MLAYERS; ++layer) {
            cm->olk_refresh_frame_flags[layer] = -1;
            cm->olk_co_vcl_refresh_frame_flags[layer] = -1;
            cm->prev_olk_co_vcl_refresh_frame_flags[layer] = -1;
        }

        // The state avm_decode_frame_from_obus() sets up before read_tilegroup_obu().
        CHECK(assign_cur_frame_new_fb(cm) != nullptr);
        pbi->obu_type = header.type;
        cm->tlayer_id = header.obu_tlayer_id;
        cm->mlayer_id = header.obu_mlayer_id;
        cm->xlayer_id = header.obu_xlayer_id;
        cm->is_leading_picture = av2_is_leading_vcl_obu(header.type) ? 1 : 0;
        cm->bridge_frame_info.is_bridge_frame = 0;
        pbi->this_is_first_vcl_obu_in_tu = 1;
        pbi->seen_vcl_obu_in_this_tu = 1;
        pbi->decoding_first_frame = f.frame_type == FrameType::Key ? 1 : 0;

        // A long-term frame in the DPB for each id an open loop key lists (AVM's
        // check_long_term_ids_exist; see Docs/avm-spec-divergences.md).
        std::array<bool, 128> stored{};
        size_t slot = 0;
        for (uint8_t const id : f.ref_long_term_ids) {
            if (stored[id]) {
                continue;
            }
            stored[id] = true;
            int const index = get_free_fb(cm);
            CHECK(index != INVALID_IDX && slot < s.inter.num_ref_frames);
            RefCntBuffer* const reference = &cm->buffer_pool->frame_bufs[index];
            reference->long_term_id = id;
            cm->ref_frame_map[slot++] = reference;
        }

        // Predefined quantizer matrices and a film grain model under every id: their availability
        // is a cross-OBU requirement outside the frame header.
        for (int i = 0; i < NUM_CUSTOM_QMS; ++i) {
            quantization_matrix_set& qm = pbi->qm_list[i];
            qm.qm_id = i;
            qm.qm_mlayer_id = -1;
            qm.qm_tlayer_id = -1;
            qm.quantizer_matrix_num_planes = num_planes(s);
            qm.is_user_defined_qm = false;
        }
        int const chroma_idc = s.chroma_format == ChromaFormat::Yuv400   ? CHROMA_FORMAT_400
                               : s.chroma_format == ChromaFormat::Yuv420 ? CHROMA_FORMAT_420
                               : s.chroma_format == ChromaFormat::Yuv444 ? CHROMA_FORMAT_444
                                                                         : CHROMA_FORMAT_422;
        for (int i = 0; i < MAX_FGM_NUM; ++i) {
            pbi->fgm_list[i].fgm_id = i;
            pbi->fgm_list[i].fgm_mlayer_id = 0;
            pbi->fgm_list[i].fgm_tlayer_id = 0;
            pbi->fgm_list[i].fgm_chroma_idc = chroma_idc;
        }

        std::span<uint8_t const> const payload = obu.subspan(header_size, payload_size);
        uint32_t bits = 0;
        int32_t const size = read_tile_group_header(pbi, payload, header.type, xlayer, &bits);
        if (size < 0 || cm->error.error_code != AVM_CODEC_OK) {
            std::println(
                stderr,
                "AVM frame header: {}",
                cm->error.has_detail != 0 ? cm->error.detail : "error"
            );
            return false;
        }
        // The rest of the payload is the (empty) tile data; everything before is the header.
        CHECK(std::cmp_equal(size, payload_size));
        CHECK(bits == 8 * payload_size || (bits + 7) / 8 == payload_size);
        return true;
    }

  private:
    // Returns the current frame and every DPB frame to the pool.
    void release_frames() {
        AV2_COMMON* const cm = &decoder_->common;
        decrease_ref_count(cm->cur_frame, pool_);
        cm->cur_frame = nullptr;
        for (RefCntBuffer*& reference : cm->ref_frame_map) {
            decrease_ref_count(reference, pool_);
            reference = nullptr;
        }
    }

    BufferPool* pool_;
    AV2Decoder* decoder_ = nullptr;
    std::array<obu_info, 4> obu_list_{};
};

template<typename T, typename U>
void same(std::string_view const field, T const& expected, U const& decoded) {
    bool const equal = std::cmp_equal(expected, decoded);
    CHECK(equal);
    if (!equal) {
        std::println(stderr, "decoded {} differs: expected {}, AVM {}", field, expected, decoded);
    }
}

void same_flag(std::string_view const field, bool const expected, int const decoded) {
    same(field, expected ? 1 : 0, decoded != 0 ? 1 : 0);
}

void compare_frame(Sequence const& s, Frame const& f, AV2Decoder const& pbi) {
    AV2_COMMON const& cm = pbi.common;
    same(
        "frame_type",
        static_cast<int>(f.frame_type),
        static_cast<int>(cm.current_frame.frame_type)
    );
    // A single picture header leaves LongTermId unassigned (spec 5.18.2); AVM keeps its old value.
    if (!s.single_picture_header) {
        same(
            "long_term_id",
            f.long_term_id ? int{*f.long_term_id} : -1,
            cm.current_frame.long_term_id
        );
    }
    if (f.obu_type == ObuType::OpenLoopKey) {
        same("num_ref_key_frames", f.ref_long_term_ids.size(), cm.num_ref_key_frames);
        for (size_t i = 0; i < f.ref_long_term_ids.size(); ++i) {
            same("ref_long_term_ids", f.ref_long_term_ids[i], cm.ref_long_term_ids[i]);
        }
    }
    same_flag("immediate_output", f.immediate_output, cm.immediate_output_picture);
    same_flag("implicit_output", f.implicit_output, cm.implicit_output_picture);
    if (!s.single_picture_header) {
        same("order_hint", f.order_hint, cm.current_frame.order_hint);
    }
    same("refresh_frame_flags", f.refresh_frame_flags, cm.current_frame.refresh_frame_flags);
    same("frame_width", f.frame_width, cm.width);
    same("frame_height", f.frame_height, cm.height);

    FeatureFlags const& features = cm.features;
    same_flag(
        "allow_screen_content_tools",
        f.allow_screen_content_tools,
        features.allow_screen_content_tools
    );
    same_flag("force_integer_mv", f.force_integer_mv, features.cur_frame_force_integer_mv);
    same_flag("allow_intrabc", f.intrabc.has_value(), features.allow_intrabc);
    if (f.intrabc) {
        same_flag("allow_global_intrabc", f.intrabc->allow_global, features.allow_global_intrabc);
        same_flag("allow_local_intrabc", f.intrabc->allow_local, features.allow_local_intrabc);
        same("max_bvp_drl_bits", f.intrabc->max_bvp_drl_bits, features.max_bvp_drl_bits);
    }
    same_flag("disable_cdf_update", f.disable_cdf_update, features.disable_cdf_update);

    CommonTileParams const tiles = avm_tile_grid(s, f);
    same("tile_cols", tiles.cols, cm.tiles.cols);
    same("tile_rows", tiles.rows, cm.tiles.rows);
    for (int i = 0; i <= std::min(tiles.cols, cm.tiles.cols); ++i) {
        same("col_start_sb", tiles.col_start_sb[i], cm.tiles.col_start_sb[i]);
    }
    for (int i = 0; i <= std::min(tiles.rows, cm.tiles.rows); ++i) {
        same("row_start_sb", tiles.row_start_sb[i], cm.tiles.row_start_sb[i]);
    }
    same_flag(
        "uniform_tile_spacing",
        std::holds_alternative<nyav2::UniformTileSpacing>(f.tile_info.spacing),
        cm.tiles.uniform_spacing
    );
    same("context_update_tile_id", f.tile_info.context_update_tile_id, pbi.context_update_tile_id);
    if (tiles.cols * tiles.rows > 1) {
        same("tile_size_bytes", f.tile_info.tile_size_bytes, pbi.tile_size_bytes);
    }

    CommonQuantParams const& q = cm.quant_params;
    same("base_q_idx", f.quantization.base_q_idx, q.base_qindex);
    same("delta_q_y_dc", f.quantization.delta_q_y_dc, q.y_dc_delta_q);
    same("delta_q_u_dc", f.quantization.delta_q_u_dc, q.u_dc_delta_q);
    same("delta_q_u_ac", f.quantization.delta_q_u_ac, q.u_ac_delta_q);
    same("delta_q_v_dc", f.quantization.delta_q_v_dc, q.v_dc_delta_q);
    same("delta_q_v_ac", f.quantization.delta_q_v_ac, q.v_ac_delta_q);

    same_flag("segmentation_enabled", f.segmentation.has_value(), cm.seg.enabled);
    if (f.segmentation) {
        same_flag("segmentation_update_map", f.segmentation->update_map, cm.seg.update_map);
        same_flag(
            "segmentation_temporal_update",
            f.segmentation->temporal_update,
            cm.seg.temporal_update
        );
        for (int i = 0; i < max_segment_count(s); ++i) {
            nyav2::SegmentFeatures const& e = f.segmentation->segments[static_cast<size_t>(i)];
            unsigned const mask = (e.alt_q ? 1U << SEG_LVL_ALT_Q : 0U)
                                  | (e.skip ? 1U << SEG_LVL_SKIP : 0U)
                                  | (e.global_mv ? 1U << SEG_LVL_GLOBALMV : 0U);
            same("feature_mask", mask, cm.seg.feature_mask[i]);
            if (e.alt_q) {
                same("feature_data", *e.alt_q, cm.seg.feature_data[i][SEG_LVL_ALT_Q]);
            }
        }
    }
    same_flag("using_qmatrix", f.qm.has_value(), q.using_qmatrix);
    if (f.qm) {
        same("pic_qm_num", f.qm->count, q.pic_qm_num);
        for (size_t i = 0; i < f.qm->count; ++i) {
            same("qm_y", f.qm->levels[i].y, q.qm_y[i]);
            if (num_planes(s) > 1) {
                same("qm_u", f.qm->levels[i].u, q.qm_u[i]);
                same("qm_v", f.qm->levels[i].v, q.qm_v[i]);
            }
        }
        for (int id = 0; id < max_segment_count(s); ++id) {
            if (!segment_lossless(s, f, id)) {
                same("qm_index", f.qm->segment_index[static_cast<size_t>(id)], q.qm_index[id]);
            }
        }
    }
    same_flag("delta_q_present", f.delta_q_res.has_value(), cm.delta_q_info.delta_q_present_flag);
    if (f.delta_q_res) {
        same("delta_q_res", 1 << *f.delta_q_res, cm.delta_q_info.delta_q_res);
    }
    bool const lossless = coded_lossless(s, f);
    same_flag("coded_lossless", lossless, features.coded_lossless);
    same_flag("allow_tcq", f.allow_tcq, features.tcq_mode);
    same_flag("allow_parity_hiding", f.allow_parity_hiding, features.allow_parity_hiding);

    auto const& lf = cm.lf;
    same_flag("apply_deblocking_filter[0]", f.deblocking.apply[0], lf.apply_deblocking_filter[0]);
    same_flag("apply_deblocking_filter[1]", f.deblocking.apply[1], lf.apply_deblocking_filter[1]);
    // AVM leaves the chroma flags of a coded lossless frame as they were; it deblocks no plane
    // when both luma flags are 0, so the stale values have no effect.
    if (!lossless) {
        same_flag(
            "apply_deblocking_filter[2]",
            f.deblocking.apply[2],
            lf.apply_deblocking_filter_u
        );
        same_flag(
            "apply_deblocking_filter[3]",
            f.deblocking.apply[3],
            lf.apply_deblocking_filter_v
        );
        same("df_delta_q[0]", f.deblocking.delta_q[0], lf.delta_q_luma[0]);
        same("df_delta_q[1]", f.deblocking.delta_q[1], lf.delta_q_luma[1]);
        same("df_delta_q[2]", f.deblocking.delta_q[2], lf.delta_q_u);
        same("df_delta_q[3]", f.deblocking.delta_q[3], lf.delta_q_v);
    }

    int const gdf_mode = !f.gdf ? 0 : f.gdf->per_block ? 2 : 1;
    same("gdf_mode", gdf_mode, cm.gdf_info.gdf_mode);
    if (f.gdf) {
        same("gdf_pic_qc_idx", f.gdf->pic_qc_idx, cm.gdf_info.gdf_pic_qp_idx);
        same("gdf_pic_scale_idx", f.gdf->pic_scale_idx, cm.gdf_info.gdf_pic_scale_idx);
    }
    if (!lossless && s.filter.enable_cdef) {
        same_flag("cdef_frame_enable", f.cdef.has_value(), cm.cdef_info.cdef_frame_enable);
    }
    if (f.cdef) {
        CdefInfo const& cdef = cm.cdef_info;
        same("cdef_damping", f.cdef->damping, cdef.cdef_damping);
        same("cdef_strengths", f.cdef->strength_count, cdef.nb_cdef_strengths);
        same_flag("cdef_on_skip_txfm", f.cdef->on_skip_txfm, cdef.cdef_on_skip_txfm_frame_enable);
        auto const code = [](nyav2::CdefStrength const& strength) {
            return (strength.primary * CDEF_SEC_STRENGTHS)
                   + (strength.secondary == 4 ? 3 : strength.secondary);
        };
        for (size_t i = 0; i < f.cdef->strength_count; ++i) {
            same("cdef_y_strength", code(f.cdef->luma[i]), cdef.cdef_strengths[i]);
            same("cdef_uv_strength", code(f.cdef->chroma[i]), cdef.cdef_uv_strengths[i]);
        }
    }

    if (!lossless && s.filter.restoration) {
        int const subsampling = s.chroma_format == ChromaFormat::Yuv444 ? 0 : 1;
        for (int plane = 0; plane < num_planes(s); ++plane) {
            RestorationInfo const& rst = cm.rst_info[plane];
            same(
                "frame_restoration_type",
                static_cast<int>(f.restoration.types[static_cast<size_t>(plane)]),
                static_cast<int>(rst.frame_restoration_type)
            );
            auto const& filters = f.restoration.frame_filters[static_cast<size_t>(plane)];
            same_flag("frame_filters_on", filters.has_value(), rst.frame_filters_on);
            if (filters && rst.frame_filters_on) {
                same("num_filter_classes", filters->num_classes, rst.num_filter_classes);
                same("temporal_pred_flag", 0, rst.temporal_pred_flag);
                int const count = nyav2::wiener_ns_coeff_count(plane > 0);
                for (int c = 0; c < std::min<int>(filters->num_classes, rst.num_filter_classes);
                     ++c) {
                    nyav2::WienerNsFrameClass const& cls =
                        filters->classes[static_cast<size_t>(c)];
                    same(
                        "frame filter match index",
                        cls.match_index,
                        rst.frame_filters.match_indices[c]
                    );
                    int16_t const* const taps = const_nsfilter_taps(&rst.frame_filters, c);
                    for (int j = 0; j < count; ++j) {
                        same(
                            "frame filter coefficient",
                            cls.coeffs[static_cast<size_t>(j)],
                            taps[j]
                        );
                    }
                }
            }
            int const expected_size =
                plane == 0
                    ? RESTORATION_UNITSIZE_MAX >> f.restoration.luma_unit_shift
                    : (RESTORATION_UNITSIZE_MAX >> subsampling) >> f.restoration.chroma_unit_shift;
            same("restoration_unit_size", expected_size, rst.restoration_unit_size);
        }
    }

    if (!lossless && s.filter.enable_ccso) {
        same_flag("ccso_frame_flag", f.ccso.has_value(), cm.ccso_info.ccso_frame_flag);
    }
    if (f.ccso) {
        CcsoInfo const& ccso = cm.ccso_info;
        constexpr std::array<int, 8> offsets{0, 1, -1, 3, -3, 7, -7, -10};
        for (int plane = 0; plane < num_planes(s); ++plane) {
            auto const& params = f.ccso->planes[static_cast<size_t>(plane)];
            same_flag("ccso_planes", params.has_value(), ccso.ccso_enable[plane]);
            if (!params) {
                continue;
            }
            same_flag("ccso_bo_only", params->bo_only, ccso.ccso_bo_only[plane]);
            same("ccso_scale_idx", params->scale_idx, ccso.scale_idx[plane]);
            same("ccso_quant_idx", params->quant_idx, ccso.quant_idx[plane]);
            same("ccso_ext_filter", params->ext_filter, ccso.ext_filter_support[plane]);
            same_flag("ccso_edge_clf", params->edge_clf, ccso.edge_clf[plane]);
            same("ccso_max_band_log2", params->max_band_log2, ccso.max_band_log2[plane]);
            int const intervals = params->bo_only ? 1 : 3 - (params->edge_clf ? 1 : 0);
            size_t i = 0;
            for (int d0 = 0; d0 < intervals; ++d0) {
                for (int d1 = 0; d1 < intervals; ++d1) {
                    for (int band = 0; band < 1 << params->max_band_log2; ++band) {
                        int const expected =
                            offsets[params->offset_idx[i++]] * (params->scale_idx + 1);
                        same(
                            "ccso_offset",
                            expected,
                            ccso.filter_offset[plane][(band << 4) + (d0 << 2) + d1]
                        );
                    }
                }
            }
        }
    }

    TX_MODE const tx_mode = f.tx_mode == TxMode::Only4x4   ? ONLY_4X4
                            : f.tx_mode == TxMode::Largest ? TX_MODE_LARGEST
                                                           : TX_MODE_SELECT;
    same("tx_mode", static_cast<int>(tx_mode), static_cast<int>(features.tx_mode));
    same("reduced_tx_set", f.reduced_tx_set, features.reduced_tx_set_used);
    same_flag("apply_grain", f.film_grain.has_value(), cm.film_grain_params.apply_grain);
    if (f.film_grain) {
        same("fgm_id", f.film_grain->model_id, cm.fgm_id);
        same("grain_seed", f.film_grain->grain_seed, cm.film_grain_params.random_seed);
    }
}

// --- Coverage ---------------------------------------------------------------------------------

void record(Sequence const& s, Frame const& f) {
    bool const sph = s.single_picture_header;
    hit("closed_loop_key", f.obu_type == ObuType::ClosedLoopKey && !sph);
    hit("open_loop_key", f.obu_type == ObuType::OpenLoopKey);
    hit("regular_intra_only", f.obu_type == ObuType::RegularTileGroup);
    hit("leading_intra_only", f.obu_type == ObuType::LeadingTileGroup);
    hit("single_picture_header", sph);
    hit("bit_depth_8", s.bit_depth == BitDepth::Eight);
    hit("bit_depth_10", s.bit_depth == BitDepth::Ten);
    hit("chroma_400", s.chroma_format == ChromaFormat::Yuv400);
    hit("chroma_422", s.chroma_format == ChromaFormat::Yuv422);
    hit("chroma_444", s.chroma_format == ChromaFormat::Yuv444);
    hit("sb64", s.partition.sb_size == SuperblockSize::Sb64);
    hit("sb256_intra_as_128", s.partition.sb_size == SuperblockSize::Sb256);
    hit("long_term_id", f.long_term_id.has_value());
    hit("ref_long_term_ids", !f.ref_long_term_ids.empty());
    hit("implicit_output_signaled", !f.immediate_output && !s.layers.monotonic_output_order);
    hit("implicit_output", f.implicit_output);
    hit("frame_size_override",
        f.frame_width != s.max_frame_width || f.frame_height != s.max_frame_height);
    bool const refresh_all = f.obu_type == ObuType::ClosedLoopKey && s.layers.max_mlayer_id == 0;
    hit("refresh_inferred", refresh_all);
    hit("refresh_short",
        !refresh_all && s.inter.enable_short_refresh_frame_flags && f.refresh_frame_flags != 0);
    hit("refresh_short_none", f.refresh_frame_flags == 0);
    hit("refresh_full", !refresh_all && !s.inter.enable_short_refresh_frame_flags);
    hit("screen_content_signaled", s.screen_content.screen_content_tools == SeqForce::PerFrame);
    hit("integer_mv_signaled",
        f.allow_screen_content_tools && s.screen_content.integer_mv == SeqForce::PerFrame);
    hit("intrabc_global", f.intrabc && f.intrabc->allow_global);
    hit("intrabc_global_and_local", f.intrabc && f.intrabc->allow_global && f.intrabc->allow_local);
    hit("intrabc_drl_bits_changed",
        f.intrabc && f.intrabc->max_bvp_drl_bits != s.inter.max_bvp_drl_bits);

    CommonTileParams const tiles = avm_tile_grid(s, f);
    int const tile_count = tiles.cols * tiles.rows;
    bool const uniform = std::holds_alternative<nyav2::UniformTileSpacing>(f.tile_info.spacing);
    hit("tiles_uniform_many", uniform && tile_count > 1);
    hit("tiles_explicit_many", !uniform && tile_count > 1);
    hit("tiles_explicit_one", !uniform && tile_count == 1);
    hit("tiles_min_log2_cols", avm_tile_limits(s, f).min_log2_cols > 0);
    hit("context_update_tile_id",
        tile_count > 1 && s.transform_quant_entropy.cdf_averaging != CdfAveraging::Tiles);

    nyav2::QuantizationParams const& q = f.quantization;
    hit("delta_q_y_dc", q.delta_q_y_dc != 0);
    hit("delta_q_uv_differ", q.delta_q_u_ac != q.delta_q_v_ac || q.delta_q_u_dc != q.delta_q_v_dc);
    hit("delta_q_u_dc_signaled",
        q.delta_q_u_dc != 0 && s.transform_quant_entropy.uv_dc_delta_q_enabled);
    hit("delta_q_equal_ac_dc", q.delta_q_u_dc != 0 && s.transform_quant_entropy.equal_ac_dc_q);
    bool const lossless = coded_lossless(s, f);
    hit("coded_lossless", lossless);
    hit("lossless_segment_in_lossy_frame",
        !lossless && f.segmentation
            && std::ranges::any_of(std::views::iota(0, max_segment_count(s)), [&](int const id) {
                   return segment_lossless(s, f, id);
               }));
    auto const& seq_info = s.segment.seg_info;
    hit("segmentation_reuse_signaled",
        f.segmentation && seq_info && seq_info->allow_seg_info_change);
    hit("segmentation_reuse_inferred",
        f.segmentation && seq_info && !seq_info->allow_seg_info_change);
    hit("segmentation_explicit", f.segmentation && !seq_info);
    hit("qm", f.qm.has_value());
    hit("qm_many", f.qm && f.qm->count > 1);
    hit("qm_uv_differ", f.qm && f.qm->levels[0].u != f.qm->levels[0].y);
    hit("qm_v_differs", f.qm && f.qm->levels[0].v != f.qm->levels[0].u);
    hit("delta_q_present", f.delta_q_res.has_value());
    hit("tcq_signaled", !lossless && s.transform_quant_entropy.tcq == TcqMode::PerFrame);
    hit("parity_hiding", f.allow_parity_hiding);
    hit("deblocking_luma", f.deblocking.apply[0] || f.deblocking.apply[1]);
    hit("deblocking_chroma", f.deblocking.apply[2] || f.deblocking.apply[3]);
    hit("deblocking_delta_q_1_explicit",
        f.deblocking.apply[1] && f.deblocking.delta_q[1] != f.deblocking.delta_q[0]);
    hit("gdf", f.gdf.has_value());
    hit("gdf_per_block", f.gdf && f.gdf->per_block);
    // Spec 5.18.7.9 reads gdf_per_block for a second tile only with
    // disable_loopfilters_across_tiles; AVM whenever there are two tiles. These headers show the
    // frame size condition covers it.
    hit("gdf_many_tiles_filtered_across",
        f.gdf && tile_count > 1 && !s.filter.disable_loopfilters_across_tiles);
    hit("gdf_one_block", f.gdf && f.frame_width <= 64 && f.frame_height <= 64);
    hit("cdef", f.cdef.has_value());
    hit("cdef_on_skip_signaled", f.cdef && s.filter.cdef_on_skip_txfm == CdefOnSkipTxfm::Adaptive);
    hit("cdef_secondary_4", f.cdef && f.cdef->luma[0].secondary == 4);
    hit("lr_pc_wiener", f.restoration.types[0] == RestorationType::PcWiener);
    hit("lr_wiener_nonsep", f.restoration.types[0] == RestorationType::WienerNonsep);
    hit("lr_switchable", f.restoration.types[0] == RestorationType::Switchable);
    hit("lr_chroma", f.restoration.types[1] != RestorationType::None);
    hit("lr_luma_shift_0",
        f.restoration.types[0] != RestorationType::None && f.restoration.luma_unit_shift == 0);
    hit("lr_luma_shift_3",
        f.restoration.types[0] != RestorationType::None && f.restoration.luma_unit_shift == 3);
    hit("lr_chroma_shift_2",
        f.restoration.types[1] != RestorationType::None && f.restoration.chroma_unit_shift == 2);
    for (size_t plane = 0; plane < 3; ++plane) {
        auto const& filters = f.restoration.frame_filters[plane];
        if (!filters) {
            continue;
        }
        bool const chroma = plane > 0;
        bool const nopcw = s.filter.restoration->disable_pc_wiener;
        hit(chroma ? "lr_frame_filters_chroma" : "lr_frame_filters_luma");
        hit("lr_frame_filters_switchable",
            f.restoration.types[plane] == RestorationType::Switchable);
        hit("lr_frame_filters_16_classes", filters->num_classes == 16);
        hit("lr_frame_filters_luma_nopcw", !chroma && nopcw);
        std::array<int, 3> groups{};
        for (int c = 0; c < filters->num_classes; ++c) {
            nyav2::WienerNsFrameClass const& cls = filters->classes[static_cast<size_t>(c)];
            int const group = cls.match_index == 0                     ? 0
                              : cls.match_index < filters->num_classes ? 1
                                                                       : 2;
            hit("lr_match_zero", group == 0);
            hit("lr_match_earlier_class", group == 1);
            hit("lr_match_pc_wiener", group == 2);
            // A class whose match leaves the group most earlier classes used: use_alt_group 1.
            int const majority = groups[2] > std::max(groups[0], groups[1]) ? 2 : 0;
            hit("lr_match_alt_group", c > 0 && (group == 2) != (majority == 2));
            ++groups[static_cast<size_t>(group == 2 ? 2 : 0)];
            bool const merged = cls.coeffs == predicted_frame_filter(*filters, cls.match_index);
            hit("lr_frame_filter_merged", merged);
            hit("lr_frame_filter_merged_pc_wiener", merged && group == 2);
            if (merged) {
                continue;
            }
            int const subset = nyav2::wiener_ns_subset(chroma, cls.coeffs);
            hit(chroma ? "lr_frame_filter_chroma_subset_0" : "lr_frame_filter_luma_subset_0",
                subset == 0);
            hit(chroma ? "lr_frame_filter_chroma_subset_2" : "lr_frame_filter_luma_subset_3",
                subset == nyav2::wiener_ns_subset_count(chroma) - 1);
            hit("lr_frame_filter_uv_sym",
                chroma && subset > 0 && nyav2::wiener_ns_symmetric(cls.coeffs));
            hit("lr_frame_filter_uv_asym",
                chroma && subset > 0 && !nyav2::wiener_ns_symmetric(cls.coeffs));
        }
    }
    bool const any_ccso = f.ccso && std::ranges::any_of(f.ccso->planes, [](auto const& p) {
                              return p.has_value();
                          });
    hit("ccso", any_ccso);
    hit("ccso_bo_only", f.ccso && f.ccso->planes[0] && f.ccso->planes[0]->bo_only);
    hit("ccso_edge_clf", f.ccso && f.ccso->planes[0] && f.ccso->planes[0]->edge_clf);
    hit("ccso_chroma", f.ccso && f.ccso->planes[1].has_value());
    hit("tx_mode_largest", f.tx_mode == TxMode::Largest);
    hit("film_grain", f.film_grain.has_value());
    hit("film_grain_inferred", f.film_grain && sph);
}

// --- Checks -----------------------------------------------------------------------------------

// Writes `f` in a tile group OBU, reads it with AVM after `s`, and compares every field the
// decoder reconstructs and the length of the header.
bool decodes_back(Sequence const& s, Frame const& f, uint8_t const xlayer, uint8_t const mlayer) {
    // One decoder for every header: creating one costs more than reading a header.
    static AvmDecoder decoder;
    if (!decoder.load_sequence(s, xlayer)) {
        CHECK(false);
        return false;
    }
    std::vector<uint8_t> obu;
    nyav2::write_frame_header_obu(obu, s, f, {.mlayer_id = mlayer, .xlayer_id = xlayer}, {});
    int const failures = check_failures();
    bool const read = decoder.read_frame(s, f, obu, xlayer);
    CHECK(read);
    if (read) {
        compare_frame(s, f, decoder.state());
        nyav2::BitWriter header;
        nyav2::write_frame_header(header, s, f);
        same("header bits", header.bit_count(), decoder.state().uncomp_hdr_size_in_bits);
    }
    return check_failures() == failures;
}

void check_random_headers() {
    constexpr int sequences = 1500;
    constexpr int frames_per_sequence = 3;
    constexpr int max_attempts = 200;
    Random r(0xF4A3'0000U);
    int decoded = 0;
    int attempts = 0;
    int accepted = 0;
    for (int i = 0; i < sequences; ++i) {
        Sequence const s = random_sequence(r);
        for (int j = 0; j < frames_per_sequence; ++j) {
            std::optional<Frame> frame;
            for (int attempt = 0; attempt < max_attempts && !frame; ++attempt) {
                Frame candidate = random_frame(r, s);
                ++attempts;
                if (validate(s, candidate)) {
                    frame = std::move(candidate);
                    ++accepted;
                }
            }
            CHECK(frame.has_value());
            if (!frame) {
                continue;
            }
            record(s, *frame);
            auto const xlayer = static_cast<uint8_t>(i % 2 == 0 ? 0 : r.range(1, 30));
            auto const mlayer = static_cast<uint8_t>(r.range(0, s.layers.max_mlayer_id));
            if (decodes_back(s, *frame, xlayer, mlayer)) {
                ++decoded;
            } else {
                std::println(stderr, "sequence {} frame {}: AVM decodes different values", i, j);
            }
        }
    }
    CHECK(decoded == sequences * frames_per_sequence);
    // The generator mostly builds legal headers; a high rejection rate means `validate` is too
    // strict.
    CHECK(accepted * 4 > attempts);

    constexpr auto expected_branches = std::to_array<std::string_view>({
        "closed_loop_key",
        "open_loop_key",
        "regular_intra_only",
        "leading_intra_only",
        "single_picture_header",
        "bit_depth_8",
        "bit_depth_10",
        "chroma_400",
        "chroma_422",
        "chroma_444",
        "sb64",
        "sb256_intra_as_128",
        "long_term_id",
        "ref_long_term_ids",
        "implicit_output_signaled",
        "implicit_output",
        "frame_size_override",
        "refresh_inferred",
        "refresh_short",
        "refresh_short_none",
        "refresh_full",
        "screen_content_signaled",
        "integer_mv_signaled",
        "intrabc_global",
        "intrabc_global_and_local",
        "intrabc_drl_bits_changed",
        "tiles_uniform_many",
        "tiles_explicit_many",
        "tiles_explicit_one",
        "tiles_min_log2_cols",
        "context_update_tile_id",
        "delta_q_y_dc",
        "delta_q_uv_differ",
        "delta_q_u_dc_signaled",
        "delta_q_equal_ac_dc",
        "coded_lossless",
        "lossless_segment_in_lossy_frame",
        "segmentation_reuse_signaled",
        "segmentation_reuse_inferred",
        "segmentation_explicit",
        "qm",
        "qm_many",
        "qm_uv_differ",
        "qm_v_differs",
        "delta_q_present",
        "tcq_signaled",
        "parity_hiding",
        "deblocking_luma",
        "deblocking_chroma",
        "deblocking_delta_q_1_explicit",
        "gdf",
        "gdf_per_block",
        "gdf_many_tiles_filtered_across",
        "gdf_one_block",
        "cdef",
        "cdef_on_skip_signaled",
        "cdef_secondary_4",
        "lr_pc_wiener",
        "lr_wiener_nonsep",
        "lr_switchable",
        "lr_chroma",
        "lr_luma_shift_0",
        "lr_luma_shift_3",
        "lr_chroma_shift_2",
        "lr_frame_filters_luma",
        "lr_frame_filters_chroma",
        "lr_frame_filters_switchable",
        "lr_frame_filters_16_classes",
        "lr_frame_filters_luma_nopcw",
        "lr_match_zero",
        "lr_match_earlier_class",
        "lr_match_pc_wiener",
        "lr_match_alt_group",
        "lr_frame_filter_merged",
        "lr_frame_filter_merged_pc_wiener",
        "lr_frame_filter_luma_subset_0",
        "lr_frame_filter_luma_subset_3",
        "lr_frame_filter_chroma_subset_0",
        "lr_frame_filter_chroma_subset_2",
        "lr_frame_filter_uv_sym",
        "lr_frame_filter_uv_asym",
        "ccso",
        "ccso_bo_only",
        "ccso_edge_clf",
        "ccso_chroma",
        "tx_mode_largest",
        "film_grain",
        "film_grain_inferred",
    });
    for (std::string_view const branch : expected_branches) {
        bool const reached = coverage().contains(branch);
        CHECK(reached);
        if (!reached) {
            std::println(stderr, "branch never reached: {}", branch);
        }
    }
    std::println(
        "{} frame headers decoded by AVM ({} of {} random candidates legal); branch hits:",
        decoded,
        accepted,
        attempts
    );
    for (auto const& [branch, count] : coverage()) {
        std::println("  {} {}", branch, count);
    }
}

// The default frame header is legal after the default sequence header, and the OBU wrapper
// frames the header and the tile data as AVM's OBU parser expects.
void check_obu() {
    Sequence const s;
    Frame const f;
    CHECK(validate(s, f).has_value());
    CHECK(decodes_back(s, f, 0, 0));

    Random r(2029);
    for (int i = 0; i < 300; ++i) {
        Sequence sequence = random_sequence(r);
        Frame frame = random_frame(r, sequence);
        if (!validate(sequence, frame)) {
            continue;
        }
        std::vector<uint8_t> tiles(static_cast<size_t>(r.range(0, 300)));
        std::ranges::generate(tiles, [&] {
            return static_cast<uint8_t>(r.u32());
        });
        auto const tlayer = static_cast<uint8_t>(r.range(0, sequence.layers.max_tlayer_id));
        auto const mlayer = static_cast<uint8_t>(r.range(0, sequence.layers.max_mlayer_id));
        auto const xlayer = static_cast<uint8_t>(r.range(0, 30));
        std::vector<uint8_t> stream{0x42};
        nyav2::write_frame_header_obu(
            stream,
            sequence,
            frame,
            {.tlayer_id = tlayer, .mlayer_id = mlayer, .xlayer_id = xlayer},
            tiles
        );
        CHECK(stream[0] == 0x42);
        std::span<uint8_t const> const obu = std::span{stream}.subspan(1);

        ::ObuHeader parsed{};
        size_t payload_size = 0;
        size_t bytes_read = 0;
        avm_codec_err_t const status = avm_read_obu_header_and_size(
            obu.data(),
            obu.size(),
            &parsed,
            &payload_size,
            &bytes_read
        );
        CHECK(status == AVM_CODEC_OK);
        if (status != AVM_CODEC_OK) {
            continue;
        }
        CHECK(parsed.type == static_cast<OBU_TYPE>(frame.obu_type));
        CHECK(parsed.obu_tlayer_id == tlayer);
        CHECK(parsed.obu_mlayer_id == mlayer);
        CHECK(parsed.obu_xlayer_id == xlayer);
        CHECK(bytes_read + payload_size == obu.size());

        // is_first_tile_group, the header, tile_start_and_end_present_flag with more than one
        // tile, zero bits to the byte boundary, then the tile data.
        nyav2::BitWriter header;
        header.put_bit(true);
        nyav2::write_frame_header(header, sequence, frame);
        CommonTileParams const grid = avm_tile_grid(sequence, frame);
        if (grid.cols * grid.rows > 1) {
            header.put_bit(false);
        }
        header.put_byte_alignment();
        std::span<uint8_t const> const payload = obu.subspan(bytes_read);
        CHECK(payload.size() == header.byte_count() + tiles.size());
        CHECK(std::ranges::equal(payload.first(header.byte_count()), header.bytes()));
        CHECK(std::ranges::equal(payload.last(tiles.size()), tiles));
    }
}

// Each mutation breaks one rule that the spec or AVM states; `validate` must reject it.
void check_validate_rejects() {
    Sequence base_sequence;
    base_sequence.inter.long_term_frame_id_bits = 3;
    base_sequence.layers.monotonic_output_order = false;
    Frame base;
    CHECK(validate(base_sequence, base).has_value());

    using FrameMutation = void (*)(Sequence&, Frame&);
    constexpr auto mutations = std::to_array<std::pair<std::string_view, FrameMutation>>({
        {"intra only in a key OBU", [](Sequence&, Frame& f) { f.frame_type = FrameType::IntraOnly; }},
        {"key frame in a tile group",
         [](Sequence&, Frame& f) { f.obu_type = ObuType::RegularTileGroup; }},
        {"switch OBU", [](Sequence&, Frame& f) { f.obu_type = ObuType::Switch; }},
        {"long term id 2^bits - 1", [](Sequence&, Frame& f) { f.long_term_id = 7; }},
        {"long term id without bits",
         [](Sequence& s, Frame& f) {
             s.inter.long_term_frame_id_bits = 0;
             f.long_term_id = 0;
         }},
        {"ref long term ids in a closed loop key", [](Sequence&, Frame& f) { f.ref_long_term_ids = {1}; }},
        {"eight ref long term ids",
         [](Sequence&, Frame& f) {
             f.obu_type = ObuType::OpenLoopKey;
             f.immediate_output = false;
             f.ref_long_term_ids.assign(8, 1);
         }},
        {"open loop key output immediately",
         [](Sequence&, Frame& f) { f.obu_type = ObuType::OpenLoopKey; }},
        {"implicit output with immediate output", [](Sequence&, Frame& f) { f.implicit_output = true; }},
        {"implicit output with monotonic order",
         [](Sequence& s, Frame& f) {
             s.layers.monotonic_output_order = true;
             f.immediate_output = false;
             f.implicit_output = true;
         }},
        {"order hint beyond OrderHintBits", [](Sequence&, Frame& f) { f.order_hint = 128; }},
        {"refresh beyond NumRefFrames", [](Sequence&, Frame& f) { f.refresh_frame_flags = 0x1FF; }},
        {"closed loop key refreshing part of the DPB",
         [](Sequence&, Frame& f) { f.refresh_frame_flags = 0x7F; }},
        {"short refresh of two frames",
         [](Sequence& s, Frame& f) {
             s.layers.max_mlayer_id = 1;
             s.layers.max_mlayer_count = 2;
             s.profile = Profile::Main420Ip1;
             f.refresh_frame_flags = 3;
         }},
        {"intra only frame refreshing every frame",
         [](Sequence& s, Frame& f) {
             s.inter.enable_short_refresh_frame_flags = false;
             f.obu_type = ObuType::RegularTileGroup;
             f.frame_type = FrameType::IntraOnly;
             f.long_term_id.reset();
         }},
        {"hidden frame refreshing nothing",
         [](Sequence&, Frame& f) {
             f.obu_type = ObuType::RegularTileGroup;
             f.frame_type = FrameType::IntraOnly;
             f.immediate_output = false;
             f.refresh_frame_flags = 0;
         }},
        {"zero width", [](Sequence&, Frame& f) { f.frame_width = 0; }},
        {"width beyond the maximum", [](Sequence&, Frame& f) { f.frame_width = 1921; }},
        {"odd crop left at 4:2:0",
         [](Sequence& s, Frame&) {
             s.cropping_window = nyav2::CroppingWindow{.left = 1, .right = 0, .top = 0, .bottom = 0};
         }},
        {"empty crop window",
         [](Sequence& s, Frame&) {
             s.cropping_window = nyav2::CroppingWindow{.left = 1000, .right = 920, .top = 0, .bottom = 0};
         }},
        {"screen content tools against the sequence",
         [](Sequence& s, Frame&) { s.screen_content.screen_content_tools = SeqForce::Off; }},
        {"integer mv without screen content tools",
         [](Sequence&, Frame& f) {
             f.allow_screen_content_tools = false;
             f.force_integer_mv = true;
         }},
        {"intrabc without global or local",
         [](Sequence&, Frame& f) {
             f.intrabc = nyav2::IntraBcParams{.allow_global = false, .allow_local = false, .max_bvp_drl_bits = 3};
         }},
        {"intrabc drl bits not chosen per frame",
         [](Sequence&, Frame& f) {
             f.intrabc = nyav2::IntraBcParams{.allow_global = true, .allow_local = true, .max_bvp_drl_bits = 2};
         }},
        {"uniform tile columns beyond the maximum",
         [](Sequence&, Frame& f) { f.tile_info.spacing = nyav2::UniformTileSpacing{.cols_log2 = 5, .rows_log2 = 0}; }},
        {"explicit tiles short of the frame",
         [](Sequence&, Frame& f) {
             f.tile_info.spacing = nyav2::ExplicitTileSpacing{.col_widths_sb = {14}, .row_heights_sb = {9}};
         }},
        {"explicit tile wider than the frame",
         [](Sequence&, Frame& f) {
             f.tile_info.spacing = nyav2::ExplicitTileSpacing{.col_widths_sb = {16}, .row_heights_sb = {9}};
         }},
        {"context update tile beyond the tiles",
         [](Sequence& s, Frame& f) {
             s.transform_quant_entropy.cdf_averaging = CdfAveraging::Off;
             f.tile_info.spacing = nyav2::UniformTileSpacing{.cols_log2 = 1, .rows_log2 = 0};
             f.tile_info.context_update_tile_id = 2;
         }},
        {"context update tile with averaged CDFs",
         [](Sequence&, Frame& f) {
             f.tile_info.spacing = nyav2::UniformTileSpacing{.cols_log2 = 1, .rows_log2 = 0};
             f.tile_info.context_update_tile_id = 1;
         }},
        {"zero tile size bytes", [](Sequence&, Frame& f) { f.tile_info.tile_size_bytes = 0; }},
        {"9 bit base q at 8 bits",
         [](Sequence& s, Frame& f) {
             s.bit_depth = BitDepth::Eight;
             f.quantization.base_q_idx = 256;
         }},
        {"y dc delta q not enabled", [](Sequence&, Frame& f) { f.quantization.delta_q_y_dc = 1; }},
        {"delta q beyond su(7)",
         [](Sequence& s, Frame& f) {
             s.transform_quant_entropy.uv_ac_delta_q_enabled = true;
             s.transform_quant_entropy.separate_uv_delta_q = true;
             f.quantization.delta_q_u_ac = 64;
             f.quantization.delta_q_u_dc = 64;
         }},
        {"dc unlike ac with equal_ac_dc_q",
         [](Sequence& s, Frame& f) {
             s.transform_quant_entropy.uv_ac_delta_q_enabled = true;
             f.quantization.delta_q_u_ac = 3;
             f.quantization.delta_q_v_ac = 3;
         }},
        {"v unlike u without separate delta q",
         [](Sequence& s, Frame& f) {
             s.transform_quant_entropy.uv_ac_delta_q_enabled = true;
             f.quantization.delta_q_u_ac = 3;
             f.quantization.delta_q_u_dc = 3;
         }},
        {"delta q res at base q 0",
         [](Sequence&, Frame& f) {
             f.quantization.base_q_idx = 0;
             f.delta_q_res = 1;
         }},
        {"segmentation without update map",
         [](Sequence&, Frame& f) { f.segmentation = nyav2::SegmentationParams{.segments = {}, .update_map = false, .temporal_update = false}; }},
        {"alt q beyond MAXQ_BITS",
         [](Sequence&, Frame& f) {
             nyav2::SegmentationParams seg;
             seg.segments[0].alt_q = 352;
             f.segmentation = seg;
         }},
        {"features beyond MaxSegments",
         [](Sequence&, Frame& f) {
             nyav2::SegmentationParams seg;
             seg.segments[8].skip = true;
             f.segmentation = seg;
         }},
        {"segment info unlike the fixed sequence info",
         [](Sequence& s, Frame& f) {
             s.segment.seg_info = nyav2::SegmentationInfo{.allow_seg_info_change = false, .segments = {}};
             nyav2::SegmentationParams seg;
             seg.segments[0].global_mv = true;
             f.segmentation = seg;
         }},
        {"two quantizer matrices without segmentation",
         [](Sequence&, Frame& f) { f.qm = nyav2::QmParams{.count = 2, .levels = {}, .segment_index = {}}; }},
        {"quantizer matrix level 16",
         [](Sequence&, Frame& f) {
             nyav2::QmParams qm;
             qm.levels[0].y = 16;
             f.qm = qm;
         }},
        {"quantizer matrix index beyond the count",
         [](Sequence&, Frame& f) {
             nyav2::QmParams qm;
             qm.segment_index[0] = 1;
             f.qm = qm;
         }},
        {"tcq off per sequence",
         [](Sequence& s, Frame&) { s.transform_quant_entropy.tcq = TcqMode::Disabled; }},
        {"parity hiding with tcq", [](Sequence&, Frame& f) { f.allow_parity_hiding = true; }},
        {"lossless frame with TX_MODE_SELECT",
         [](Sequence&, Frame& f) {
             f.quantization.base_q_idx = 0;
             f.allow_tcq = false;
         }},
        {"lossy frame with ONLY_4X4", [](Sequence&, Frame& f) { f.tx_mode = TxMode::Only4x4; }},
        {"reduced tx set 4", [](Sequence&, Frame& f) { f.reduced_tx_set = 4; }},
        {"chroma deblocking without luma", [](Sequence&, Frame& f) { f.deblocking.apply[2] = true; }},
        {"deblocking delta for an unfiltered plane", [](Sequence&, Frame& f) { f.deblocking.delta_q[0] = 1; }},
        {"deblocking delta beyond df_par_bits",
         [](Sequence&, Frame& f) {
             f.deblocking.apply[0] = true;
             f.deblocking.delta_q[0] = 2;
         }},
        {"GDF without the sequence tool",
         [](Sequence& s, Frame& f) {
             s.filter.enable_gdf = false;
             f.gdf = nyav2::GdfParams{};
         }},
        {"CDEF damping 7",
         [](Sequence&, Frame& f) {
             nyav2::CdefParams cdef;
             cdef.damping = 7;
             f.cdef = cdef;
         }},
        {"CDEF secondary strength 3",
         [](Sequence&, Frame& f) {
             nyav2::CdefParams cdef;
             cdef.luma[0].secondary = 3;
             f.cdef = cdef;
         }},
        {"CDEF strength beyond the count",
         [](Sequence&, Frame& f) {
             nyav2::CdefParams cdef;
             cdef.luma[1].primary = 1;
             f.cdef = cdef;
         }},
        {"CDEF on skip against the sequence",
         [](Sequence&, Frame& f) {
             nyav2::CdefParams cdef;
             cdef.on_skip_txfm = false;
             f.cdef = cdef;
         }},
        {"PC Wiener on chroma",
         [](Sequence&, Frame& f) { f.restoration.types[1] = RestorationType::PcWiener; }},
        {"disabled restoration tool",
         [](Sequence& s, Frame& f) {
             s.filter.restoration->disable_wiener_nonsep = true;
             f.restoration.types[0] = RestorationType::WienerNonsep;
         }},
        {"restoration size shift 3 at 128x128",
         [](Sequence&, Frame& f) { f.restoration.types[0] = RestorationType::PcWiener; }},
        {"frame filters on a PC Wiener plane",
         [](Sequence&, Frame& f) {
             f.restoration.types[0] = RestorationType::PcWiener;
             f.restoration.frame_filters[0] = nyav2::WienerNsFrameFilters{};
         }},
        {"frame filters with 5 classes",
         [](Sequence&, Frame& f) {
             f.restoration.types[0] = RestorationType::WienerNonsep;
             f.restoration.frame_filters[0] = nyav2::WienerNsFrameFilters{.num_classes = 5};
         }},
        {"chroma frame filters with 2 classes",
         [](Sequence&, Frame& f) {
             f.restoration.types[1] = RestorationType::WienerNonsep;
             f.restoration.chroma_unit_shift = 2;
             f.restoration.frame_filters[1] = nyav2::WienerNsFrameFilters{.num_classes = 2};
         }},
        {"frame filter match of a later class",
         [](Sequence&, Frame& f) {
             f.restoration.types[0] = RestorationType::WienerNonsep;
             nyav2::WienerNsFrameFilters filters{.num_classes = 4};
             filters.classes[0].match_index = 2;
             f.restoration.frame_filters[0] = filters;
         }},
        {"frame filter match of a PC Wiener filter without PC Wiener",
         [](Sequence& s, Frame& f) {
             s.filter.restoration->disable_pc_wiener = true;
             f.restoration.types[0] = RestorationType::WienerNonsep;
             nyav2::WienerNsFrameFilters filters{};
             filters.classes[0].match_index = 1;
             f.restoration.frame_filters[0] = filters;
         }},
        {"chroma frame filter match of a PC Wiener filter",
         [](Sequence&, Frame& f) {
             f.restoration.types[1] = RestorationType::WienerNonsep;
             f.restoration.chroma_unit_shift = 2;
             nyav2::WienerNsFrameFilters filters{};
             filters.classes[0].match_index = 1;
             f.restoration.frame_filters[1] = filters;
         }},
        {"frame filter match index 64",
         [](Sequence&, Frame& f) {
             f.restoration.types[0] = RestorationType::WienerNonsep;
             nyav2::WienerNsFrameFilters filters{};
             filters.classes[0].match_index = 64;
             f.restoration.frame_filters[0] = filters;
         }},
        {"frame filter coefficient above its range",
         [](Sequence&, Frame& f) {
             f.restoration.types[0] = RestorationType::WienerNonsep;
             nyav2::WienerNsFrameFilters filters{};
             filters.classes[0].coeffs[6] = 8;
             f.restoration.frame_filters[0] = filters;
         }},
        {"luma frame filter coefficient 16",
         [](Sequence&, Frame& f) {
             f.restoration.types[0] = RestorationType::WienerNonsep;
             nyav2::WienerNsFrameFilters filters{};
             filters.classes[0].coeffs[16] = 1;
             f.restoration.frame_filters[0] = filters;
         }},
        {"frame filter class past the count",
         [](Sequence&, Frame& f) {
             f.restoration.types[0] = RestorationType::WienerNonsep;
             nyav2::WienerNsFrameFilters filters{};
             filters.classes[1].match_index = 1;
             f.restoration.frame_filters[0] = filters;
         }},
        {"restoration size shift without restoration",
         [](Sequence&, Frame& f) { f.restoration.luma_unit_shift = 2; }},
        {"restoration unit across a tile edge",
         [](Sequence&, Frame& f) {
             f.tile_info.spacing = nyav2::ExplicitTileSpacing{.col_widths_sb = {1, 14}, .row_heights_sb = {9}};
             f.restoration.types[0] = RestorationType::PcWiener;
             f.restoration.luma_unit_shift = 0;
         }},
        {"CCSO ext filter 7",
         [](Sequence&, Frame& f) {
             nyav2::CcsoPlaneParams plane;
             plane.ext_filter = 7;
             f.ccso = nyav2::CcsoParams{.planes = {plane, std::nullopt, std::nullopt}};
         }},
        {"CCSO band offset with a quantizer",
         [](Sequence&, Frame& f) {
             nyav2::CcsoPlaneParams plane;
             plane.bo_only = true;
             plane.quant_idx = 1;
             f.ccso = nyav2::CcsoParams{.planes = {plane, std::nullopt, std::nullopt}};
         }},
        {"CCSO edge classifier at a zero quantizer step",
         [](Sequence&, Frame& f) {
             nyav2::CcsoPlaneParams plane;
             plane.quant_idx = 3;
             plane.edge_clf = true;
             f.ccso = nyav2::CcsoParams{.planes = {plane, std::nullopt, std::nullopt}};
         }},
        {"CCSO offset index 8",
         [](Sequence&, Frame& f) {
             nyav2::CcsoPlaneParams plane;
             plane.offset_idx[0] = 8;
             f.ccso = nyav2::CcsoParams{.planes = {plane, std::nullopt, std::nullopt}};
         }},
        {"CCSO offset beyond the coded ones",
         [](Sequence&, Frame& f) {
             nyav2::CcsoPlaneParams plane;
             plane.offset_idx[9] = 1;
             f.ccso = nyav2::CcsoParams{.planes = {plane, std::nullopt, std::nullopt}};
         }},
        {"CCSO chroma plane of a monochrome frame",
         [](Sequence& s, Frame& f) {
             s.chroma_format = ChromaFormat::Yuv400;
             s.transform_quant_entropy.enable_cctx = false;
             s.partition.enable_sdp = false;
             s.partition.enable_extended_sdp = false;
             f.ccso = nyav2::CcsoParams{.planes = {std::nullopt, nyav2::CcsoPlaneParams{}, std::nullopt}};
         }},
        {"film grain without the sequence flag",
         [](Sequence&, Frame& f) { f.film_grain = nyav2::FilmGrainConfig{}; }},
        {"film grain model id 8",
         [](Sequence& s, Frame& f) {
             s.film_grain_params_present = true;
             f.film_grain = nyav2::FilmGrainConfig{.model_id = 8, .grain_seed = 0};
         }},
    });
    for (auto const& [rule, mutate] : mutations) {
        Sequence s = base_sequence;
        Frame f = base;
        mutate(s, f);
        bool const rejected = validate(s).has_value() && !validate(s, f).has_value();
        CHECK(rejected);
        if (!rejected) {
            std::println(stderr, "validate accepts: {}", rule);
        }
    }
}

// A legal single picture header and its frame, with each rule the flag adds broken in turn.
void check_single_picture_rejects() {
    Sequence s;
    s.single_picture_header = true;
    s.layers = {
        .lcr_id = 0,
        .still_picture = true,
        .max_tlayer_id = 0,
        .max_mlayer_id = 0,
        .max_mlayer_count = 1,
        .monotonic_output_order = true,
        .mlayer_dependency = std::nullopt,
        .tlayer_dependency = std::nullopt,
    };
    s.inter = single_picture_inter(s.inter);
    s.partition.enable_extended_sdp = false;
    s.transform_quant_entropy.enable_inter_ddt = false;
    s.transform_quant_entropy.tcq = TcqMode::Enabled;
    s.transform_quant_entropy.enable_parity_hiding = false;
    s.filter.cdef_on_skip_txfm = CdefOnSkipTxfm::Adaptive;
    CHECK(validate(s).has_value());
    Frame base;
    base.refresh_frame_flags = 3;
    base.gdf = nyav2::GdfParams{};
    base.cdef = nyav2::CdefParams{};
    base.ccso = nyav2::CcsoParams{};
    CHECK(validate(s, base).has_value());
    CHECK(decodes_back(s, base, 0, 0));

    using FrameMutation = void (*)(Frame&);
    constexpr auto mutations = std::to_array<std::pair<std::string_view, FrameMutation>>({
        {"open loop key",
         [](Frame& f) {
             f.obu_type = ObuType::OpenLoopKey;
             f.immediate_output = false;
         }},
        {"smaller size",
         [](Frame& f) {
             f.frame_height = 1000;
         }},
        {"order hint",
         [](Frame& f) {
             f.order_hint = 1;
         }},
        {"no GDF",
         [](Frame& f) {
             f.gdf.reset();
         }},
        {"no CDEF",
         [](Frame& f) {
             f.cdef.reset();
         }},
        {"no CCSO", [](Frame& f) {
             f.ccso.reset();
         }},
    });
    for (auto const& [rule, mutate] : mutations) {
        Frame f = base;
        mutate(f);
        bool const rejected = !validate(s, f).has_value();
        CHECK(rejected);
        if (!rejected) {
            std::println(stderr, "validate accepts a single picture with {}", rule);
        }
    }
}

} // namespace

// Each pixel classified filter a match index can name, as the prediction of a merged luma frame
// filter and of a coded one: AVM reconstructs the class only if our prediction equals its own.
// With one class the PC Wiener group holds 63 filters, Shuffled_Index[0] to [62]; no class count
// reaches Shuffled_Index[63] (filter 10), so it is never a prediction.
void check_pc_wiener_predictions() {
    Sequence const s;
    for (int m = 0; m < 63; ++m) {
        for (bool const merged : {true, false}) {
            Frame f;
            f.restoration.types[0] = nyav2::RestorationType::WienerNonsep;
            f.restoration.luma_unit_shift = 2;
            nyav2::WienerNsFrameFilters filters;
            filters.classes[0].match_index = narrow<uint8_t>(1 + m);
            filters.classes[0].coeffs = predicted_frame_filter(filters, 1 + m);
            if (!merged) {
                filters.classes[0].coeffs[0] =
                    narrow<int16_t>(filters.classes[0].coeffs[0] == 0 ? 1 : 0);
            }
            f.restoration.frame_filters[0] = filters;
            auto const valid = validate(s, f);
            CHECK(valid.has_value());
            if (!valid) {
                std::println(stderr, "PC Wiener prediction {}: {}", m, valid.error());
                return;
            }
            CHECK(decodes_back(s, f, 0, 0));
        }
    }
}

int main() {
    check_pc_wiener_predictions();
    check_random_headers();
    check_obu();
    check_validate_rejects();
    check_single_picture_rejects();
    return check_result();
}
