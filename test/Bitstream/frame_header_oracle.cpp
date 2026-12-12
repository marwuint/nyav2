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
#include <set>
#include <span>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

extern "C" {
#include "av2/common/alloccommon.h"
#include "av2/common/frame_buffers.h"
#include "av2/common/level.h"
#include "av2/common/mvref_common.h"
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
using nyav2::DerivedReferences;
using nyav2::FrameType;
using nyav2::GlobalMotionType;
using nyav2::InterFrameParams;
using nyav2::InterpolationFilter;
using nyav2::InterTools;
using nyav2::ObuType;
using nyav2::OpflRefine;
using nyav2::Profile;
using nyav2::ReferenceFrame;
using nyav2::RestorationType;
using nyav2::SeqForce;
using nyav2::SuperblockSize;
using nyav2::TcqMode;
using nyav2::TipFrameMode;
using nyav2::TipMode;
using nyav2::TxMode;

using Sequence = nyav2::SequenceHeader;
using Frame = nyav2::FrameHeader;
using Context = nyav2::FrameHeaderContext;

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

bool frame_is_intra(Frame const& f) {
    return f.frame_type == FrameType::Key || f.frame_type == FrameType::IntraOnly;
}

// SbSize, AV2 spec 5.18.2: intra frames use at most 128x128 superblocks.
int frame_mib_size_log2(Sequence const& s, Frame const& f) {
    return frame_is_intra(f) ? std::min(seq_mib_size_log2(s), 5) : seq_mib_size_log2(s);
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
    t.explicit_ref_frame_map = r.coin();
    t.enable_ref_frame_mvs = !r.one_in(4);
    t.reduced_ref_frame_mvs_mode = t.enable_ref_frame_mvs && r.one_in(4);
    t.enabled_motion_modes = {
        .interintra = r.coin(),
        .local_warp = r.coin(),
        .delta_warp = r.coin(),
        .extend_warp = r.coin(),
    };
    t.frame_motion_modes_present = t.enabled_motion_modes.any() && r.coin();
    t.enable_six_param_warp_delta = t.enabled_motion_modes.delta_warp && r.coin();
    t.max_drl_bits = narrow<uint8_t>(r.range(1, 5));
    t.allow_frame_max_drl_bits = r.coin();
    constexpr std::array tips{TipMode::Enabled, TipMode::Enabled, TipMode::EnabledWithoutOutput};
    t.tip = r.one_in(5) ? TipMode::Disabled : r.pick<TipMode>(tips);
    t.enable_tip_hole_fill = t.tip != TipMode::Disabled && r.coin();
    t.enable_bawp = r.coin();
    t.enable_df_sub_pu = r.coin();
    t.enable_tip_explicit_qp = t.tip == TipMode::Enabled && t.enable_df_sub_pu && r.coin();
    constexpr std::array opfls{
        OpflRefine::None,
        OpflRefine::Switchable,
        OpflRefine::All,
        OpflRefine::Auto,
    };
    t.opfl_refine = r.pick<OpflRefine>(opfls);
    t.enable_refinemv = r.coin();
    t.enable_tip_refinemv = t.tip != TipMode::Disabled
                            && (t.opfl_refine != OpflRefine::None || t.enable_refinemv) && r.coin();
    t.enable_bru = r.coin();
    t.enable_global_motion = r.coin();
    t.enable_flex_mvres = r.coin();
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
        frame_mib_size_log2(s, f),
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

constexpr std::array<int, 8> luma_class_counts{1, 2, 3, 4, 6, 8, 12, 16};

// The match index groups of a plane's frame filters: its own classes, the reference filters
// (capped at maxRefFilters) and the pixel classified filters.
struct FilterSources {
    int num_classes = 1;
    std::vector<nyav2::WienerNsCoeffs> ref_filters;
    int pc_filters = 0;
};

FilterSources filter_sources(
    Sequence const& s,
    int const plane,
    int const num_classes,
    std::vector<nyav2::WienerNsCoeffs> ref_filters
) {
    bool const nopcw = s.filter.restoration->disable_pc_wiener;
    int const min_pc = plane > 0 || nopcw ? 0 : 16;
    int const max_ref = (nopcw ? 16 : 64) - num_classes - min_pc;
    if (std::cmp_greater(ref_filters.size(), max_ref)) {
        ref_filters.resize(static_cast<size_t>(max_ref));
    }
    int const refs = static_cast<int>(ref_filters.size());
    return FilterSources{
        .num_classes = num_classes,
        .ref_filters = std::move(ref_filters),
        .pc_filters = plane > 0 || nopcw ? 0 : 64 - num_classes - refs,
    };
}

nyav2::WienerNsCoeffs predicted_frame_filter(
    nyav2::WienerNsFrameFilters const& filters,
    FilterSources const& sources,
    int const match
) {
    int const refs = static_cast<int>(sources.ref_filters.size());
    if (match == 0) {
        return {};
    }
    if (match < filters.num_classes) {
        return filters.classes[static_cast<size_t>(match - 1)].coeffs;
    }
    if (match < filters.num_classes + refs) {
        return sources.ref_filters[static_cast<size_t>(match - filters.num_classes)];
    }
    return avm_translated_pc_wiener()[static_cast<size_t>(
        shuffled_index[static_cast<size_t>(match - filters.num_classes - refs)]
    )];
}

// The group of a match index: 0 the zero filter or an earlier class, 1 a reference filter, 2 a
// pixel classified filter.
int match_group(FilterSources const& sources, int const match) {
    if (match < sources.num_classes) {
        return 0;
    }
    return match < sources.num_classes + static_cast<int>(sources.ref_filters.size()) ? 1 : 2;
}

// frame_filters_on with random classes, match indices into every group and coefficients.
nyav2::WienerNsFrameFilters random_frame_filters(
    Random& r,
    Sequence const& s,
    int const plane,
    std::vector<nyav2::WienerNsCoeffs> const& ref_filters
) {
    bool const chroma = plane > 0;
    nyav2::WienerNsFrameFilters filters;
    filters.num_classes = narrow<uint8_t>(chroma ? 1 : r.pick<int>(luma_class_counts));
    FilterSources const sources = filter_sources(s, plane, filters.num_classes, ref_filters);
    int const refs = static_cast<int>(sources.ref_filters.size());
    for (int c = 0; c < filters.num_classes; ++c) {
        nyav2::WienerNsFrameClass& cls = filters.classes[static_cast<size_t>(c)];
        int const group = r.range(0, 2);
        int const match = group == 2 && sources.pc_filters > 0
                              ? filters.num_classes + refs + r.range(0, sources.pc_filters - 1)
                          : group == 1 && refs > 0 ? filters.num_classes + r.range(0, refs - 1)
                                                   : r.range(0, c);
        cls.match_index = narrow<uint8_t>(match);
        cls.coeffs = r.one_in(3) ? predicted_frame_filter(filters, sources, match)
                                 : random_wiener_coeffs(r, chroma);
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
            lr.frame_filters[p] = random_frame_filters(r, s, plane, {});
        }
    }
    int const max_shift = frame_mib_size_log2(s, f) == 4 ? 3 : 2;
    if (lr.types[0] != RestorationType::None) {
        lr.luma_unit_shift = narrow<uint8_t>(r.range(0, max_shift));
    }
    if (lr.types[1] != RestorationType::None || lr.types[2] != RestorationType::None) {
        lr.chroma_unit_shift = narrow<uint8_t>(r.range(0, max_shift));
    }
}

nyav2::CcsoPlaneParams random_ccso_plane(Random& r) {
    constexpr std::array<std::array<int, 4>, 4> quant_size{{
        {16, 8, 32, 0},
        {56, 40, 64, 128},
        {48, 24, 96, 192},
        {80, 112, 160, 256},
    }};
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
    return p;
}

void random_ccso(Random& r, Sequence const& s, Frame& f) {
    nyav2::CcsoParams ccso;
    for (int plane = 0; plane < num_planes(s); ++plane) {
        if (r.coin()) {
            continue;
        }
        ccso.planes[static_cast<size_t>(plane)] = random_ccso_plane(r);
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

// --- Random reference states and inter frame headers ------------------------------------------

constexpr int32_t max_display_order_hint = 1 << 29; // 1 << (DISPLAY_ORDER_HINT_BITS - 1)

int max_q_index(Sequence const& s) {
    return s.bit_depth == BitDepth::Eight ? 255 : 303;
}

uint32_t order_hint_mask(Sequence const& s) {
    return (1U << s.inter.order_hint_bits) - 1;
}

bool is_tip_obu(ObuType const type) {
    return type == ObuType::RegularTip || type == ObuType::LeadingTip;
}

bool is_leading(ObuType const type) {
    return type == ObuType::LeadingTileGroup || type == ObuType::LeadingTip
           || type == ObuType::LeadingSef;
}

bool header_only(Frame const& f) {
    return is_tip_obu(f.obu_type) || (f.inter && f.inter->bru && f.inter->bru->inactive);
}

// Without dependency maps, an OBU depends on the layers at or below its own.
bool depends_on(Context const& ctx, ReferenceFrame const& ref) {
    return ref.tlayer_id <= ctx.layers.tlayer_id && ref.mlayer_id <= ctx.layers.mlayer_id;
}

// get_disp_order_hint() in AVM's form: step the lsbs up by 2^OrderHintBits until they are
// within half of that range of the largest output order hint the OBU depends on.
uint32_t display_order_hint(Sequence const& s, Context const& ctx, uint32_t const lsbs) {
    int64_t max_disp = 0;
    for (int i = 0; i < s.inter.num_ref_frames; ++i) {
        auto const& slot = ctx.slots[static_cast<size_t>(i)];
        if (slot && depends_on(ctx, *slot) && (slot->immediate_output || slot->implicit_output)) {
            max_disp = std::max<int64_t>(max_disp, slot->order_hint);
        }
    }
    int64_t const factor = int64_t{1} << s.inter.order_hint_bits;
    int64_t disp = lsbs;
    while (std::abs(max_disp - disp) >= factor / 2 && disp <= max_disp) {
        disp += factor;
    }
    return static_cast<uint32_t>(disp);
}

// A global motion model a frame header can have read: identity, or each coded parameter on its
// grid within GM_TRANS_MAX or GM_ALPHA_MAX steps of the identity.
nyav2::GlobalMotionModel random_gm_model(Random& r) {
    nyav2::GlobalMotionModel m;
    int const kind = r.range(0, 2);
    if (kind == 0) {
        return m;
    }
    m.type = kind == 1 ? GlobalMotionType::RotZoom : GlobalMotionType::Affine;
    auto const coded = [&](size_t const idx) {
        bool const translation = idx < 2;
        int const max = translation ? (1 << 14) - 1 : (1 << 9) - 1;
        int const step = 1 << (translation ? 13 : 6);
        int const k = r.one_in(6)   ? (r.coin() ? max : -max)
                      : r.one_in(3) ? 0
                                    : r.range(-max, max) / (r.coin() ? 1 : 32);
        return nyav2::default_warp_params[idx] + (k * step);
    };
    for (size_t idx = 0; idx < 4; ++idx) {
        m.params[idx] = coded(idx);
    }
    if (m.type == GlobalMotionType::Affine) {
        m.params[4] = coded(4);
        m.params[5] = coded(5);
    } else {
        m.params[4] = -m.params[3];
        m.params[5] = m.params[2];
    }
    return m;
}

// A decoded frame around order hint `center`. `tip_friendly` favours what a TIP output frame
// interpolates between: inter frames of the maximum size.
ReferenceFrame random_reference(
    Random& r,
    Sequence const& s,
    uint32_t const counter,
    int32_t const center,
    bool const tip_friendly
) {
    ReferenceFrame ref;
    ref.counter = counter;
    constexpr std::array types{
        FrameType::Key,
        FrameType::Inter,
        FrameType::Inter,
        FrameType::Inter,
        FrameType::IntraOnly,
        FrameType::Switch,
    };
    ref.frame_type = tip_friendly && !r.one_in(4) ? FrameType::Inter : r.pick<FrameType>(types);
    int const spread = r.one_in(5) ? 300 : 10;
    ref.order_hint = std::clamp(center + r.range(-spread, spread), 0, max_display_order_hint - 1);
    auto const size = [&](uint32_t const max) {
        int const m = static_cast<int>(max);
        bool const smaller = tip_friendly ? r.one_in(16) : r.one_in(4);
        return smaller ? static_cast<uint32_t>(r.range(std::max(1, m / 2), m)) : max;
    };
    ref.frame_width = size(s.max_frame_width);
    ref.frame_height = size(s.max_frame_height);
    ref.immediate_output = r.coin();
    ref.implicit_output = !ref.immediate_output && !s.layers.monotonic_output_order && r.coin();
    ref.shown = r.one_in(4);
    ref.tlayer_id = narrow<uint8_t>(r.coin() ? 0 : r.range(0, s.layers.max_tlayer_id));
    ref.mlayer_id = narrow<uint8_t>(r.coin() ? 0 : r.range(0, s.layers.max_mlayer_id));
    ref.base_q_idx = static_cast<uint16_t>(r.range(0, max_q_index(s)));
    nyav2::TransformQuantEntropyTools const& t = s.transform_quant_entropy;
    if (!is_monochrome(s) && t.uv_ac_delta_q_enabled) {
        ref.delta_q_u_ac = narrow<int8_t>(r.coin() ? 0 : r.range(-64, 63));
        ref.delta_q_v_ac =
            t.separate_uv_delta_q && r.coin() ? narrow<int8_t>(r.range(-64, 63)) : ref.delta_q_u_ac;
    }
    if (ref.frame_type == FrameType::Inter || ref.frame_type == FrameType::Switch) {
        ref.num_total_refs = narrow<uint8_t>(r.range(0, nyav2::refs_per_frame));
        for (size_t i = 0; i < ref.num_total_refs; ++i) {
            ref.saved_order_hints[i] =
                r.one_in(8)
                    ? nyav2::restricted_order_hint
                    : std::clamp(ref.order_hint + r.range(-20, 20), 0, max_display_order_hint - 1);
            ref.saved_gm_params[i] = random_gm_model(r).params;
        }
    }
    for (int plane = 0; plane < num_planes(s); ++plane) {
        auto const p = static_cast<size_t>(plane);
        if (r.coin()) {
            nyav2::WienerNsFrameFilters filters;
            filters.num_classes = narrow<uint8_t>(plane == 0 ? r.pick<int>(luma_class_counts) : 1);
            for (size_t c = 0; c < filters.num_classes; ++c) {
                filters.classes[c].coeffs = random_wiener_coeffs(r, plane > 0);
            }
            ref.frame_filters[p] = filters;
        }
        if (r.coin()) {
            ref.ccso[p] = random_ccso_plane(r);
        }
    }
    ref.ccso_luma_size_log2 = narrow<uint8_t>(r.one_in(3) ? r.range(6, 8) : 8);
    return ref;
}

// Reference slots holding `decoded` frames around order hint `center`, some of them restricted
// by an earlier switch frame, and the open loop key state.
Context random_context(
    Random& r,
    Sequence const& s,
    nyav2::FrameLayerIds const& layers,
    int32_t const center,
    bool const tip_friendly = false
) {
    Context ctx;
    ctx.layers = layers;
    int const n = s.inter.num_ref_frames;
    std::vector<ReferenceFrame> frames;
    int const decoded = r.one_in(3) ? n : r.range(1, n);
    for (int i = 0; i < decoded; ++i) {
        frames.push_back(
            random_reference(r, s, static_cast<uint32_t>(i + 1), center, tip_friendly)
        );
    }
    if (r.one_in(4)) {
        // Quantizers one apart: get_unmapped_ref's threshold rounds their midpoint up.
        int const q = r.range(0, max_q_index(s) - 1);
        for (ReferenceFrame& frame : frames) {
            frame.base_q_idx = static_cast<uint16_t>(q + r.range(0, 1));
        }
    }
    if (r.one_in(5)) {
        for (ReferenceFrame& frame : frames) {
            if (r.coin()) {
                frame.order_hint = nyav2::restricted_order_hint;
            }
        }
    }
    for (int slot = 0; slot < n; ++slot) {
        if (slot > 0 && r.one_in(6)) {
            continue;
        }
        ctx.slots[static_cast<size_t>(slot)] = frames[static_cast<size_t>(r.range(0, decoded - 1))];
    }
    if (r.one_in(5)) {
        // A refresh stores a frame in all of its slots: the open loop key refresh holds all of
        // them or none.
        ctx.in_olk_temporal_unit = r.coin();
        uint32_t const refreshed_frames = r.u32();
        for (int slot = 0; slot < n; ++slot) {
            auto const& ref = ctx.slots[static_cast<size_t>(slot)];
            if (ref && ((refreshed_frames >> (ref->counter % 32)) & 1U) != 0) {
                ctx.olk_refresh |= 1U << slot;
            }
        }
    }
    return ctx;
}

// The reference filters search_frame_filters() finds for `plane` of a frame with references
// `d`, in match index order and before the maxRefFilters cap.
std::vector<nyav2::WienerNsCoeffs> reference_frame_filters(
    Context const& ctx,
    Frame const& f,
    DerivedReferences const& d,
    int const plane
) {
    std::vector<nyav2::WienerNsCoeffs> filters;
    if (f.frame_type == FrameType::Switch) {
        return filters;
    }
    for (size_t ref = 0; ref < d.num_total_refs; ++ref) {
        if (d.order_hints[ref] == nyav2::restricted_order_hint) {
            continue;
        }
        ReferenceFrame const& frame = *ctx.slots[d.ref_frame_idx[ref]];
        int const checks = plane > 0 ? 2 : 1;
        for (int check = 0; check < checks; ++check) {
            int const check_plane = check == 0 ? plane : plane == 1 ? 2 : 1;
            auto const& saved = frame.frame_filters[static_cast<size_t>(check_plane)];
            if (!saved) {
                continue;
            }
            int const classes = plane == 0 ? saved->num_classes : 1;
            for (size_t c = 0; std::cmp_less(c, classes); ++c) {
                filters.push_back(saved->classes[c].coeffs);
            }
        }
    }
    return filters;
}

// Stage one of an inter header: the OBU, output, order hint, refresh, reference and size
// syntax, with every tool off. Often illegal; the caller retries.
std::pair<Context, Frame> random_inter_references(Random& r, Sequence const& s) {
    int const kind = r.range(0, 9);
    bool const sw = kind == 0;
    bool const tip =
        kind <= 3 && !sw && s.inter.tip == TipMode::Enabled && s.inter.enable_ref_frame_mvs;
    nyav2::FrameLayerIds layers{
        .tlayer_id = narrow<uint8_t>(sw || r.coin() ? 0 : r.range(0, s.layers.max_tlayer_id)),
        .mlayer_id = narrow<uint8_t>(sw || r.coin() ? 0 : r.range(0, s.layers.max_mlayer_id)),
        .xlayer_id = narrow<uint8_t>(r.coin() ? 0 : r.range(1, 30)),
    };
    int32_t const center = r.one_in(8)   ? max_display_order_hint - 1 - r.range(0, 600)
                           : r.one_in(3) ? r.range(0, 40)
                                         : r.range(0, 5000);
    Context ctx = random_context(r, s, layers, center, tip);
    Frame f;
    bool const leading = r.one_in(4);
    f.obu_type = sw    ? ObuType::Switch
                 : tip ? (leading ? ObuType::LeadingTip : ObuType::RegularTip)
                       : (leading ? ObuType::LeadingTileGroup : ObuType::RegularTileGroup);
    f.frame_type = sw ? FrameType::Switch : FrameType::Inter;
    InterFrameParams inter;
    inter.restricted_prediction_switch = sw && r.coin();
    f.immediate_output = r.coin();
    f.implicit_output = !f.immediate_output && !s.layers.monotonic_output_order && r.coin();
    uint32_t const desired = static_cast<uint32_t>(std::max(0, center + r.range(-12, 12)));
    uint32_t const lsbs = desired & order_hint_mask(s);
    f.order_hint = inter.restricted_prediction_switch ? lsbs : display_order_hint(s, ctx, lsbs);

    int const n = s.inter.num_ref_frames;
    uint32_t const all = (1U << n) - 1;
    if (sw || !s.inter.enable_short_refresh_frame_flags) {
        f.refresh_frame_flags = r.u32() & all;
    } else {
        f.refresh_frame_flags = r.one_in(3) ? 0 : 1U << r.range(0, n - 1);
    }
    if (leading) {
        f.refresh_frame_flags &= ~ctx.olk_refresh;
    }
    if (!f.immediate_output && f.refresh_frame_flags == 0) {
        f.refresh_frame_flags = 1U << r.range(0, n - 1);
    }

    inter.primary_ref_frame = sw            ? nyav2::primary_ref_none
                              : r.coin()    ? nyav2::primary_ref_choose
                              : r.one_in(3) ? nyav2::primary_ref_none
                                            : narrow<uint8_t>(r.range(0, 6));
    inter.disable_cross_frame_cdf_init = !sw && !tip && r.coin();
    // Slots an explicit map can name: valid, of a layer the OBU depends on and, in the temporal
    // unit of an open loop key, refreshed in it.
    std::vector<uint8_t> candidates;
    for (int slot = 0; slot < n; ++slot) {
        auto const& ref = ctx.slots[static_cast<size_t>(slot)];
        bool const allowed = !ctx.in_olk_temporal_unit || is_leading(f.obu_type)
                             || ((ctx.olk_refresh >> static_cast<unsigned>(slot)) & 1U) != 0;
        if (ref && depends_on(ctx, *ref) && allowed) {
            candidates.push_back(narrow<uint8_t>(slot));
        }
    }
    if (sw || (s.inter.explicit_ref_frame_map && r.coin())) {
        std::vector<uint8_t> slots;
        int const count = candidates.empty() || r.one_in(12)
                              ? 0
                              : r.range(1, std::min(nyav2::refs_per_frame, n));
        for (int i = 0; i < count; ++i) {
            slots.push_back(r.pick<uint8_t>(candidates));
        }
        inter.ref_frame_idx = slots;
    }
    // Mostly the size of a reference, which frame_size_with_refs then signals by found_ref.
    if (tip && !r.one_in(8)) {
        f.frame_width = s.max_frame_width;
        f.frame_height = s.max_frame_height;
    } else if (!candidates.empty() && !r.one_in(4)) {
        ReferenceFrame const& ref = *ctx.slots[r.pick<uint8_t>(candidates)];
        f.frame_width = ref.frame_width;
        f.frame_height = ref.frame_height;
    } else {
        f.frame_width = s.max_frame_width;
        f.frame_height = s.max_frame_height;
        if (r.coin()) {
            f.frame_width = static_cast<uint32_t>(r.range(1, static_cast<int>(s.max_frame_width)));
            f.frame_height =
                static_cast<uint32_t>(r.range(1, static_cast<int>(s.max_frame_height)));
        }
    }
    // Tools off: what a frame reads without TIP, BRU, global motion or per frame choices.
    inter.max_drl_bits = s.inter.max_drl_bits;
    inter.mv_precision = nyav2::MvPrecision::OnePel;
    inter.interpolation_filter = InterpolationFilter::EightTap;
    inter.motion_modes = s.inter.frame_motion_modes_present ? nyav2::MotionModes{
        .interintra = false,
        .local_warp = false,
        .delta_warp = false,
        .extend_warp = false,
    } : s.inter.enabled_motion_modes;
    inter.opfl_refine =
        s.inter.opfl_refine == OpflRefine::Auto ? OpflRefine::None : s.inter.opfl_refine;
    f.inter = inter;
    f.allow_screen_content_tools = s.screen_content.screen_content_tools == SeqForce::On;
    f.force_integer_mv =
        f.allow_screen_content_tools && s.screen_content.integer_mv == SeqForce::On;
    if (f.force_integer_mv) {
        f.inter->mv_precision = nyav2::MvPrecision::OnePel;
    } else {
        f.inter->mv_precision = nyav2::MvPrecision::QuarterPel;
    }
    f.allow_tcq = s.transform_quant_entropy.tcq == TcqMode::Enabled;
    return {std::move(ctx), std::move(f)};
}

// The tile group OBU of the same kind as a TIP OBU, which stage one validates instead.
ObuType tile_group_of(ObuType const type) {
    switch (type) {
    case ObuType::RegularTip:
        return ObuType::RegularTileGroup;
    case ObuType::LeadingTip:
        return ObuType::LeadingTileGroup;
    default:
        return type;
    }
}

bool restricted(DerivedReferences const& d, int const ref) {
    return d.order_hints[static_cast<size_t>(ref)] == nyav2::restricted_order_hint;
}

// A reference below NumTotalRefs that is not restricted, if there is one.
std::optional<uint8_t> random_unrestricted_ref(Random& r, DerivedReferences const& d) {
    std::vector<uint8_t> refs;
    for (int i = 0; i < d.num_total_refs; ++i) {
        if (!restricted(d, i)) {
            refs.push_back(narrow<uint8_t>(i));
        }
    }
    if (refs.empty()) {
        return std::nullopt;
    }
    return r.pick<uint8_t>(refs);
}

// TIP_FRAME_AS_REF or TIP_FRAME_AS_OUTPUT parameters.
nyav2::TipParams random_tip(Random& r, Sequence const& s, bool const as_output) {
    nyav2::TipParams tip;
    tip.mode = as_output ? TipFrameMode::AsOutput : TipFrameMode::AsRef;
    tip.allow_hole_fill = s.inter.enable_tip_hole_fill && r.coin();
    tip.global_wtd_index = narrow<uint8_t>(r.coin() ? 0 : r.range(0, 7));
    if (as_output) {
        if (r.coin()) {
            for (int8_t& mv : tip.global_mv) {
                mv = narrow<int8_t>(r.one_in(4) ? (r.coin() ? 15 : -15) : r.range(-15, 15));
            }
        }
        constexpr std::array filters{
            InterpolationFilter::EightTap,
            InterpolationFilter::Smooth,
            InterpolationFilter::Sharp,
        };
        tip.interp_filter = r.pick<InterpolationFilter>(filters);
    }
    return tip;
}

// The quantizer of a TIP output frame with enable_tip_explicit_qp: base_q_idx and the chroma AC
// deltas, DC deltas following them with equal_ac_dc_q.
nyav2::QuantizationParams random_tip_quantization(Random& r, Sequence const& s) {
    nyav2::TransformQuantEntropyTools const& t = s.transform_quant_entropy;
    nyav2::QuantizationParams q;
    q.base_q_idx = static_cast<uint16_t>(r.range(0, max_q_index(s)));
    if (!is_monochrome(s) && t.uv_ac_delta_q_enabled) {
        q.delta_q_u_ac = narrow<int8_t>(r.coin() ? 0 : r.range(-64, 63));
        q.delta_q_v_ac =
            t.separate_uv_delta_q && r.coin() ? narrow<int8_t>(r.range(-64, 63)) : q.delta_q_u_ac;
    }
    if (!is_monochrome(s) && t.equal_ac_dc_q) {
        q.delta_q_u_dc = q.delta_q_u_ac;
        q.delta_q_v_dc = q.delta_q_v_ac;
    }
    return q;
}

// The quantizer a header-only frame derives: bru_ref's, or the average of the references TIP
// interpolates between.
nyav2::QuantizationParams derived_quantizer(
    Context const& ctx,
    Frame const& f,
    DerivedReferences const& d
) {
    nyav2::QuantizationParams q;
    auto const ref = [&](int const i) -> ReferenceFrame const& {
        return *ctx.slots[d.ref_frame_idx[static_cast<size_t>(i)]];
    };
    if (f.inter->bru) {
        ReferenceFrame const& bru = ref(f.inter->bru->ref);
        q.base_q_idx = bru.base_q_idx;
        q.delta_q_u_ac = bru.delta_q_u_ac;
        q.delta_q_v_ac = bru.delta_q_v_ac;
        return q;
    }
    ReferenceFrame const& past = ref(d.tip_past);
    ReferenceFrame const& future = ref(d.tip_future);
    q.base_q_idx = static_cast<uint16_t>((past.base_q_idx + future.base_q_idx + 1) >> 1U);
    q.delta_q_u_ac = narrow<int8_t>((past.delta_q_u_ac + future.delta_q_u_ac + 1) >> 1);
    q.delta_q_v_ac = narrow<int8_t>((past.delta_q_v_ac + future.delta_q_v_ac + 1) >> 1);
    return q;
}

// global_motion_params(): our_ref, their_ref and a model per reference that reads one.
nyav2::GlobalMotionParams random_global_motion(
    Random& r,
    Context const& ctx,
    Frame const& f,
    DerivedReferences const& d
) {
    nyav2::GlobalMotionParams gm;
    int const total = d.num_total_refs;
    gm.our_ref = narrow<uint8_t>(total);
    if (f.frame_type != FrameType::Switch && !r.one_in(4)) {
        if (auto const ref = random_unrestricted_ref(r, d)) {
            gm.our_ref = *ref;
        }
    }
    if (gm.our_ref < total) {
        ReferenceFrame const& ref = *ctx.slots[d.ref_frame_idx[gm.our_ref]];
        if (ref.num_total_refs > 0) {
            gm.their_ref = narrow<uint8_t>(r.range(0, ref.num_total_refs - 1));
        }
    }
    for (int i = 0; i < total; ++i) {
        int32_t const hint = d.order_hints[static_cast<size_t>(i)];
        if (hint != nyav2::restricted_order_hint && std::cmp_not_equal(hint, f.order_hint)
            && !r.one_in(4)) {
            gm.models[static_cast<size_t>(i)] = random_gm_model(r);
        }
    }
    return gm;
}

// The references of `f` when it is legal.
std::optional<DerivedReferences> try_derive(Sequence const& s, Context const& ctx, Frame const& f) {
    if (!validate(s, ctx, f)) {
        return std::nullopt;
    }
    return nyav2::derive_references(s, ctx, f);
}

// Restoration frame filters predicted from the references, or copied from one with
// temporal_pred_flag.
void random_inter_restoration(
    Random& r,
    Sequence const& s,
    Context const& ctx,
    Frame& f,
    DerivedReferences const& d
) {
    nyav2::RestorationParams& lr = f.restoration;
    for (int plane = 0; plane < num_planes(s); ++plane) {
        auto const p = static_cast<size_t>(plane);
        if (!lr.frame_filters[p]) {
            continue;
        }
        lr.frame_filters[p] =
            random_frame_filters(r, s, plane, reference_frame_filters(ctx, f, d, plane));
        if (f.frame_type == FrameType::Switch || d.num_total_refs == 0 || r.coin()) {
            continue;
        }
        int const ref = r.range(0, d.num_total_refs - 1);
        ReferenceFrame const& frame = *ctx.slots[d.ref_frame_idx[static_cast<size_t>(ref)]];
        auto saved = frame.frame_filters[p];
        if (!saved && plane > 0) {
            saved = frame.frame_filters[plane == 1 ? 2 : 1];
        }
        if (!saved || restricted(d, ref)) {
            continue;
        }
        nyav2::WienerNsFrameFilters copy;
        copy.num_classes = plane == 0 ? saved->num_classes : uint8_t{1};
        for (size_t c = 0; c < copy.num_classes; ++c) {
            copy.classes[c].coeffs = saved->classes[c].coeffs;
        }
        lr.frame_filters[p] = copy;
        lr.temporal_ref[p] = narrow<uint8_t>(ref);
    }
}

// reuse_ccso and sb_reuse_ccso of the planes with CCSO.
void random_ccso_reuse(Random& r, Context const& ctx, Frame& f, DerivedReferences const& d) {
    if (!f.ccso || f.frame_type == FrameType::Switch || d.num_total_refs == 0) {
        return;
    }
    for (size_t plane = 0; plane < 3; ++plane) {
        if (!f.ccso->planes[plane] || r.coin()) {
            continue;
        }
        int const ref = r.range(0, d.num_total_refs - 1);
        auto const& saved = ctx.slots[d.ref_frame_idx[static_cast<size_t>(ref)]]->ccso[plane];
        if (!saved || restricted(d, ref)) {
            continue;
        }
        nyav2::CcsoReuse& reuse = f.ccso->reuse[plane];
        int const kind = r.range(0, 2);
        reuse.params = kind != 1;
        reuse.blocks = kind != 0;
        reuse.ref = narrow<uint8_t>(ref);
        if (reuse.params) {
            f.ccso->planes[plane] = saved;
        }
    }
}

// Stage two: the rest of an inter header for references `d` of the stage one frame `f`. Often
// illegal; the caller retries.
Frame random_inter_tools(
    Random& r,
    Sequence const& s,
    Context const& ctx,
    Frame f,
    ObuType const obu_type,
    DerivedReferences const& d
) {
    f.obu_type = obu_type;
    bool const tip_obu = is_tip_obu(obu_type);
    bool const sw = f.frame_type == FrameType::Switch;
    nyav2::InterTools const& t = s.inter;
    InterFrameParams& inter = *f.inter;
    int const total = d.num_total_refs;

    if (t.enable_bru && !sw && !tip_obu && r.one_in(3)) {
        std::vector<uint8_t> refs;
        for (int i = 0; i < total; ++i) {
            ReferenceFrame const& ref = *ctx.slots[d.ref_frame_idx[static_cast<size_t>(i)]];
            if (!restricted(d, i) && ref.frame_width == f.frame_width
                && ref.frame_height == f.frame_height) {
                refs.push_back(narrow<uint8_t>(i));
            }
        }
        if (!refs.empty()) {
            uint8_t const ref = r.pick<uint8_t>(refs);
            inter.bru = nyav2::BruParams{.ref = ref, .inactive = r.coin(), .tile_active = {}};
            f.immediate_output = true;
            f.implicit_output = false;
            uint32_t const bru_slot = 1U << d.ref_frame_idx[ref];
            f.refresh_frame_flags =
                t.enable_short_refresh_frame_flags ? bru_slot : f.refresh_frame_flags | bru_slot;
        }
    }
    bool const inactive = inter.bru && inter.bru->inactive;
    inter.use_ref_frame_mvs =
        !sw && t.enable_ref_frame_mvs && !inactive && (tip_obu || !r.one_in(3));
    if (inter.use_ref_frame_mvs && total > 1 && s.partition.sb_size != SuperblockSize::Sb64) {
        inter.tmvp_sample_step = narrow<uint8_t>(r.range(1, 2));
    }
    Frame probe = f;
    probe.obu_type = tile_group_of(obu_type);
    probe.inter->bru.reset();
    DerivedReferences const dt = try_derive(s, ctx, probe).value_or(d);

    if (tip_obu) {
        inter.opfl_refine = t.opfl_refine == OpflRefine::None || !t.enable_tip_refinemv
                                ? OpflRefine::None
                                : OpflRefine::All;
    } else if (inactive) {
        inter.opfl_refine = OpflRefine::None;
    } else if (t.opfl_refine == OpflRefine::Auto) {
        constexpr std::array opfls{OpflRefine::None, OpflRefine::Switchable, OpflRefine::All};
        inter.opfl_refine = r.pick<OpflRefine>(opfls);
    } else {
        inter.opfl_refine = t.opfl_refine;
    }
    bool const tip_read = t.tip != TipMode::Disabled && inter.use_ref_frame_mvs && total >= 2;
    if (tip_obu || (tip_read && dt.tip_past >= 0 && !r.one_in(3))) {
        inter.tip = random_tip(r, s, tip_obu);
        bool const equal_weight = t.enable_tip_refinemv && dt.num_future_refs > 0
                                  && dt.num_past_refs > 0
                                  && (inter.opfl_refine != OpflRefine::None || t.enable_refinemv);
        if (equal_weight) {
            inter.tip->global_wtd_index = 0;
        }
    }

    if (tip_obu || inactive) {
        f.allow_screen_content_tools = false;
        f.force_integer_mv = false;
        f.intrabc.reset();
        inter.max_drl_bits = t.max_drl_bits;
        inter.mv_precision = nyav2::MvPrecision::OnePel;
        inter.interpolation_filter = InterpolationFilter::EightTap;
        inter.motion_modes = {
            .interintra = false,
            .local_warp = false,
            .delta_warp = false,
            .extend_warp = false,
        };
        f.allow_tcq = false;
        if (tip_obu) {
            inter.allow_df_sub_pu = t.enable_df_sub_pu && r.coin();
            inter.tip->apply_deblocking = inter.allow_df_sub_pu && r.coin();
            if (inter.tip->apply_deblocking) {
                random_tile_info(r, s, f);
                f.tile_info.context_update_tile_id = 0;
            }
        }
        if (tip_obu && t.enable_tip_explicit_qp) {
            f.quantization = random_tip_quantization(r, s);
        } else if (inactive || (dt.tip_past >= 0 && dt.tip_future >= 0)) {
            f.quantization = derived_quantizer(ctx, f, dt);
        }
    } else {
        SeqForce const scc = s.screen_content.screen_content_tools;
        f.allow_screen_content_tools = scc == SeqForce::PerFrame ? r.coin() : scc == SeqForce::On;
        SeqForce const imv = s.screen_content.integer_mv;
        f.force_integer_mv = f.allow_screen_content_tools
                             && (imv == SeqForce::PerFrame ? r.coin() : imv == SeqForce::On);
        if (r.one_in(3)) {
            f.intrabc = nyav2::IntraBcParams{
                .allow_global = false,
                .allow_local = true,
                .max_bvp_drl_bits = t.allow_frame_max_bvp_drl_bits ? narrow<uint8_t>(r.range(1, 3))
                                                                   : t.max_bvp_drl_bits,
            };
        }
        inter.max_drl_bits =
            t.allow_frame_max_drl_bits ? narrow<uint8_t>(r.range(1, 5)) : t.max_drl_bits;
        constexpr std::array precisions{
            nyav2::MvPrecision::HalfPel,
            nyav2::MvPrecision::QuarterPel,
            nyav2::MvPrecision::EighthPel,
        };
        inter.mv_precision = f.force_integer_mv ? nyav2::MvPrecision::OnePel
                                                : r.pick<nyav2::MvPrecision>(precisions);
        inter.interpolation_filter = static_cast<InterpolationFilter>(r.range(0, 4));
        nyav2::MotionModes const& modes = t.enabled_motion_modes;
        inter.motion_modes = modes;
        if (t.frame_motion_modes_present) {
            inter.motion_modes = {
                .interintra = modes.interintra && r.coin(),
                .local_warp = modes.local_warp && r.coin(),
                .delta_warp = modes.delta_warp && r.coin(),
                .extend_warp = modes.extend_warp && r.coin(),
            };
        }
        f.disable_cdf_update = r.coin();
        random_tile_info(r, s, f);
        random_quantization(r, s, f);
        // The primary reference depends on base_q_idx.
        Frame quantized = f;
        quantized.obu_type = tile_group_of(obu_type);
        quantized.inter->tip.reset();
        quantized.inter->bru.reset();
        quantized.segmentation.reset();
        quantized.qm.reset();
        quantized.delta_q_res.reset();
        quantized.quantization.delta_q_y_dc = 0;
        quantized.allow_tcq =
            !coded_lossless(s, quantized) && s.transform_quant_entropy.tcq == TcqMode::Enabled;
        quantized.allow_parity_hiding = false;
        quantized.tx_mode = coded_lossless(s, quantized) ? TxMode::Only4x4 : TxMode::Select;
        DerivedReferences const dq = try_derive(s, ctx, quantized).value_or(dt);
        if (f.segmentation && dq.derived_primary_ref_frame != nyav2::primary_ref_none) {
            f.segmentation->update_map = r.coin();
            f.segmentation->temporal_update = f.segmentation->update_map && !sw && r.coin();
        }
        bool const lossless = coded_lossless(s, f);
        TcqMode const tcq = s.transform_quant_entropy.tcq;
        f.allow_tcq = !lossless && (tcq == TcqMode::PerFrame ? r.coin() : tcq == TcqMode::Enabled);
        f.allow_parity_hiding =
            !lossless && s.transform_quant_entropy.enable_parity_hiding && !f.allow_tcq && r.coin();
        inter.allow_df_sub_pu = t.enable_df_sub_pu && !sw && !lossless && r.coin();
        random_filters(r, s, f, lossless);
        random_inter_restoration(r, s, ctx, f, dq);
        random_ccso_reuse(r, ctx, f, dq);
        f.tx_mode = lossless ? TxMode::Only4x4 : r.coin() ? TxMode::Select : TxMode::Largest;
        f.reduced_tx_set = narrow<uint8_t>(r.range(0, 3));
        inter.reference_select = r.coin();
        inter.skip_mode_present = !sw && r.coin();
        inter.allow_bawp = t.enable_bawp && r.coin();
        inter.allow_warpmv_mode = inter.motion_modes.delta_warp && r.coin();
        if (t.enable_global_motion && r.coin()) {
            inter.global_motion = random_global_motion(r, ctx, f, dq);
        }
        if (inter.bru) {
            CommonTileParams const grid = avm_tile_grid(s, f);
            int const tiles = grid.cols * grid.rows;
            for (int i = 0; tiles > 1 && i < tiles; ++i) {
                inter.bru->tile_active.push_back(r.coin());
            }
        }
    }
    f.film_grain.reset();
    if (s.film_grain_params_present && (f.immediate_output || f.implicit_output) && r.coin()) {
        f.film_grain = nyav2::FilmGrainConfig{
            .model_id = narrow<uint8_t>(r.range(0, 7)),
            .grain_seed = static_cast<uint16_t>(r.u32()),
        };
    }
    return f;
}

// A legal inter header with its reference state, or nothing when the attempts ran out.
std::optional<std::pair<Context, Frame>> random_inter_frame(
    Random& r,
    Sequence const& s,
    int& attempts
) {
    for (int base_attempt = 0; base_attempt < 40; ++base_attempt) {
        auto [ctx, base] = random_inter_references(r, s);
        ObuType const obu_type = base.obu_type;
        base.obu_type = tile_group_of(obu_type);
        ++attempts;
        std::optional<DerivedReferences> const d = try_derive(s, ctx, base);
        if (!d) {
            continue;
        }
        for (int tool_attempt = 0; tool_attempt < 12; ++tool_attempt) {
            Frame f = random_inter_tools(r, s, ctx, base, obu_type, *d);
            ++attempts;
            auto const valid = validate(s, ctx, f);
            if (valid) {
                return std::pair{std::move(ctx), std::move(f)};
            }
            // The generator derives a header-only frame's quantizer as AVM does, which the
            // oracle checks: validate disagreeing is a bug, not a reason to retry.
            bool const quantizer_disagrees =
                valid.error() == "a quantizer that is not read is derived from the references";
            CHECK(!quantizer_disagrees);
        }
        if (!is_tip_obu(obu_type)) {
            return std::pair{std::move(ctx), std::move(base)};
        }
    }
    return std::nullopt;
}

// A legal show existing frame with its reference state, or nothing when the attempts ran out.
std::optional<std::pair<Context, nyav2::ShowExistingFrameHeader>> random_sef(
    Random& r,
    Sequence const& s
) {
    for (int attempt = 0; attempt < 40; ++attempt) {
        nyav2::FrameLayerIds const layers{
            .tlayer_id = narrow<uint8_t>(r.coin() ? 0 : r.range(0, s.layers.max_tlayer_id)),
            .mlayer_id = narrow<uint8_t>(r.coin() ? 0 : r.range(0, s.layers.max_mlayer_id)),
            .xlayer_id = narrow<uint8_t>(r.coin() ? 0 : r.range(1, 30)),
        };
        int32_t const center = r.one_in(8)   ? max_display_order_hint - 1 - r.range(0, 600)
                               : r.one_in(3) ? r.range(0, 40)
                                             : r.range(0, 5000);
        Context ctx = random_context(r, s, layers, center);
        std::vector<uint8_t> slots;
        for (int i = 0; i < s.inter.num_ref_frames; ++i) {
            auto const& slot = ctx.slots[static_cast<size_t>(i)];
            if (slot && slot->order_hint != nyav2::restricted_order_hint
                && depends_on(ctx, *slot)) {
                slots.push_back(narrow<uint8_t>(i));
            }
        }
        if (slots.empty()) {
            continue;
        }
        nyav2::ShowExistingFrameHeader sef;
        sef.obu_type = r.one_in(4) ? ObuType::LeadingSef : ObuType::RegularSef;
        sef.frame_to_show_map_idx = r.pick<uint8_t>(slots);
        if (r.coin()) {
            // derive_sef_order_hint: a frame neither output nor marked for output.
            uint32_t const counter = ctx.slots[sef.frame_to_show_map_idx]->counter;
            for (auto& slot : ctx.slots) {
                if (slot && slot->counter == counter) {
                    slot->immediate_output = false;
                    slot->implicit_output = false;
                    slot->shown = false;
                }
            }
        } else {
            uint32_t const desired = static_cast<uint32_t>(std::max(0, center + r.range(-12, 12)));
            sef.order_hint = display_order_hint(s, ctx, desired & order_hint_mask(s));
        }
        if (s.film_grain_params_present && r.coin()) {
            sef.film_grain = nyav2::FilmGrainConfig{
                .model_id = narrow<uint8_t>(r.range(0, 7)),
                .grain_seed = static_cast<uint16_t>(r.u32()),
            };
        }
        if (validate(s, ctx, sef)) {
            return std::pair{std::move(ctx), sef};
        }
    }
    return std::nullopt;
}

// --- AVM's decoder reads back what we write ---------------------------------------------------

std::vector<uint8_t> sequence_obu(Sequence const& s, uint8_t const xlayer) {
    std::vector<uint8_t> obu;
    nyav2::write_sequence_header_obu(obu, s, xlayer);
    return obu;
}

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

// av2_read_tilegroup_header() calls setup_mi right after the uncompressed header, with
// uncomp_hdr_size_in_bits set; setup_frame_size() calls it mid-header too. Everything after
// it in an inter frame (motion field projection, the TIP frame, the entropy contexts) needs
// decoded reference frames, so for those the oracle stops there and reads the rest of the tile
// group OBU itself.
constexpr uint32_t header_unread = UINT32_MAX;

struct HeaderStop {
    AV2Decoder* pbi = nullptr;
    avm_read_bit_buffer const* rb = nullptr;
    void (*setup_mi)(CommonModeInfoParams*) = nullptr; // AVM's dec_setup_mi
    bool armed = false;
    bool stopped = false;
    uint32_t bits = 0; // the read position at the stop
};

HeaderStop& header_stop() {
    static HeaderStop stop;
    return stop;
}

void stop_after_header(CommonModeInfoParams* const mi_params) {
    HeaderStop& stop = header_stop();
    if (stop.armed && stop.pbi->uncomp_hdr_size_in_bits != header_unread) {
        stop.stopped = true;
        stop.bits = stop.rb->bit_offset;
        longjmp(stop.pbi->common.error.jmp, 1);
    }
    stop.setup_mi(mi_params);
}

struct HeaderRead {
    bool ok = false; // AVM raised no error
    bool stopped = false; // at the setup_mi call after the uncompressed header
    int32_t size = 0; // the bytes av2_read_tilegroup_header() reports, when it ran to the end
    uint32_t bits = 0; // the read position
};

// av2_read_tilegroup_header() under AVM's error handler, stopping after the uncompressed header
// when `stop_after` is set.
HeaderRead read_tile_group_header(
    AV2Decoder* const pbi,
    std::span<uint8_t const> const payload,
    OBU_TYPE const type,
    int const xlayer,
    bool const stop_after
) {
    AV2_COMMON* const cm = &pbi->common;
    static avm_read_bit_buffer rb; // outlives the longjmp
    rb = {};
    av2_init_read_bit_buffer(pbi, &rb, payload.data(), payload.data() + payload.size());
    uint8_t const* end = nullptr;
    int first_tile_group = 0;
    int start_tile = 0;
    int end_tile = 0;
    HeaderStop& stop = header_stop();
    stop.pbi = pbi;
    stop.rb = &rb;
    stop.armed = stop_after;
    stop.stopped = false;
    pbi->uncomp_hdr_size_in_bits = header_unread;
    if (setjmp(cm->error.jmp) != 0) {
        cm->error.setjmp = 0;
        stop.armed = false;
        return HeaderRead{
            .ok = stop.stopped,
            .stopped = stop.stopped,
            .size = 0,
            .bits = stop.bits
        };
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
    stop.armed = false;
    return HeaderRead{.ok = true, .stopped = false, .size = size, .bits = rb.bit_offset};
}

int avm_mi_count(uint32_t const samples) {
    return static_cast<int>(((samples + 7) >> 3) << 1);
}

// tip_mode_legal_check() of AVM's decodeframe.c, which runs after the point the oracle stops
// at, on the state av2_setup_motion_field() leaves.
bool avm_tip_mode_legal(AV2_COMMON const& cm, OBU_TYPE const type) {
    bool const tip_obu = type == OBU_LEADING_TIP || type == OBU_REGULAR_TIP;
    TIP_FRAME_MODE const mode = cm.features.tip_frame_mode;
    if (tip_obu && (mode != TIP_FRAME_AS_OUTPUT || cm.seq_params.enable_tip != 1)) {
        return false;
    }
    if (mode == TIP_FRAME_DISABLED) {
        return true;
    }
    FRAME_TYPE const frame_type = cm.current_frame.frame_type;
    if (frame_type == KEY_FRAME || frame_type == INTRA_ONLY_FRAME || frame_type == S_FRAME
        || !cm.features.allow_ref_frame_mvs || !cm.seq_params.enable_tip) {
        return false;
    }
    if (!cm.has_both_sides_refs && cm.ref_frames_info.num_past_refs < 2) {
        return false;
    }
    std::array<MV_REFERENCE_FRAME, 2> const refs{cm.tip_ref.ref_frame[0], cm.tip_ref.ref_frame[1]};
    if (refs[0] == NONE_FRAME || refs[1] == NONE_FRAME) {
        return false;
    }
    RefCntBuffer const* const a = get_ref_frame_buf(&cm, refs[0]);
    RefCntBuffer const* const b = get_ref_frame_buf(&cm, refs[1]);
    return is_ref_motion_field_eligible_by_frame_size(&cm, a)
           && is_ref_motion_field_eligible_by_frame_size(&cm, b)
           && (is_ref_motion_field_eligible_by_frame_type(a)
               || is_ref_motion_field_eligible_by_frame_type(b));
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
        header_stop().setup_mi = decoder_->common.mi_params.setup_mi;
        decoder_->common.mi_params.setup_mi = stop_after_header;
    }

    ~AvmDecoder() {
        AV2_COMMON* const cm = &decoder_->common;
        release_frames();
        cm->mi_params.setup_mi = header_stop().setup_mi;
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

    // Reads the tile group or TIP OBU `obu` carrying `f` as the first VCL OBU of a temporal
    // unit (or a later one, with the open loop key state of `ctx`), with the reference slots of
    // `ctx`. Returns false when AVM rejects it.
    bool read_frame(
        Sequence const& s,
        Context const& ctx,
        Frame const& f,
        std::span<uint8_t const> const obu
    ) {
        std::optional<ObuParts> const parts = split(obu, f.obu_type);
        if (!parts) {
            return false;
        }
        AV2Decoder* const pbi = decoder_;
        AV2_COMMON* const cm = &pbi->common;
        bool const restricted_switch = f.inter && f.inter->restricted_prediction_switch;
        begin(s, ctx, parts->header, restricted_switch);
        pbi->decoding_first_frame = f.frame_type == FrameType::Key ? 1 : 0;

        // A long-term frame in a free slot for each id an open loop key lists (AVM's
        // check_long_term_ids_exist; see Docs/avm-spec-divergences.md).
        std::array<bool, 128> stored{};
        int slot = 0;
        for (uint8_t const id : f.ref_long_term_ids) {
            if (stored[id]) {
                continue;
            }
            stored[id] = true;
            while (cm->ref_frame_map[slot] != nullptr) {
                ++slot;
            }
            CHECK(slot < s.inter.num_ref_frames);
            ReferenceFrame hidden;
            hidden.immediate_output = false;
            RefCntBuffer* const reference = new_reference(s, hidden, false);
            reference->long_term_id = id;
            cm->ref_frame_map[slot] = reference;
        }

        HeaderRead const read = read_tile_group_header(
            pbi,
            parts->payload,
            parts->header.type,
            ctx.layers.xlayer_id,
            f.inter.has_value()
        );
        if (!read.ok || cm->error.error_code != AVM_CODEC_OK) {
            report("AVM frame header");
            return false;
        }
        if (!read.stopped) {
            // The rest of the payload is the (empty) tile data; everything before is the header.
            CHECK(std::cmp_equal(read.size, parts->payload.size()));
            CHECK(
                read.bits == 8 * parts->payload.size()
                || (read.bits + 7) / 8 == parts->payload.size()
            );
            return true;
        }
        check_tail(s, f, parts->payload, read.bits);
        if (cm->features.allow_ref_frame_mvs) {
            project_motion_field(cm);
        }
        return true;
    }

    // Reads the show existing frame OBU `obu` with the reference slots of `ctx`.
    bool read_show_existing(
        Sequence const& s,
        Context const& ctx,
        nyav2::ShowExistingFrameHeader const& sef,
        std::span<uint8_t const> const obu
    ) {
        std::optional<ObuParts> const parts = split(obu, sef.obu_type);
        if (!parts) {
            return false;
        }
        AV2Decoder* const pbi = decoder_;
        AV2_COMMON* const cm = &pbi->common;
        begin(s, ctx, parts->header, false);
        if (sef.order_hint) {
            // AVM copies the shown frame's samples.
            RefCntBuffer* const shown = cm->ref_frame_map[sef.frame_to_show_map_idx];
            CHECK(
                avm_realloc_frame_buffer(
                    &shown->buf,
                    shown->width,
                    shown->height,
                    cm->seq_params.subsampling_x,
                    cm->seq_params.subsampling_y,
                    AVM_DEC_BORDER_IN_PIXELS,
                    cm->features.byte_alignment,
                    &shown->raw_frame_buffer,
                    pool_->get_fb_cb,
                    pool_->cb_priv,
                    false
                )
                == 0
            );
            shown->buf.bit_depth = cm->seq_params.bit_depth;
        }
        HeaderRead const read = read_tile_group_header(
            pbi,
            parts->payload,
            parts->header.type,
            ctx.layers.xlayer_id,
            false
        );
        if (!read.ok || cm->error.error_code != AVM_CODEC_OK) {
            report("AVM show existing frame");
            return false;
        }
        // The trailing bits end the payload.
        check_trailing_bits(parts->payload, read.bits);
        return true;
    }

  private:
    struct ObuParts {
        ::ObuHeader header;
        std::span<uint8_t const> payload;
    };

    static std::optional<ObuParts> split(std::span<uint8_t const> const obu, ObuType const type) {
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
            return std::nullopt;
        }
        CHECK(header.type == static_cast<OBU_TYPE>(type));
        CHECK(header_size + payload_size == obu.size());
        return ObuParts{.header = header, .payload = obu.subspan(header_size, payload_size)};
    }

    void report(std::string_view const what) const {
        AV2_COMMON const& cm = decoder_->common;
        std::println(stderr, "{}: {}", what, cm.error.has_detail != 0 ? cm.error.detail : "error");
    }

    // The state avm_decode_frame_from_obus() sets up before read_tilegroup_obu(), with the
    // reference slots and open loop key state of `ctx`.
    void begin(
        Sequence const& s,
        Context const& ctx,
        ::ObuHeader const& header,
        bool const restricted_switch
    ) {
        AV2Decoder* const pbi = decoder_;
        AV2_COMMON* const cm = &pbi->common;
        cm->error.error_code = AVM_CODEC_OK;
        cm->error.has_detail = 0;

        // Each header starts from the state of its own context: drop what the previous left.
        release_frames();
        pbi->need_resync = 0; // would drop the DPB set up below
        bool const olk = ctx.in_olk_temporal_unit || ctx.olk_refresh != 0;
        pbi->olk_encountered = ctx.in_olk_temporal_unit ? 1 : 0;
        for (int layer = 0; layer < MAX_NUM_MLAYERS; ++layer) {
            cm->olk_refresh_frame_flags[layer] =
                layer == 0 && olk ? static_cast<int>(ctx.olk_refresh) : -1;
            cm->olk_co_vcl_refresh_frame_flags[layer] = -1;
            cm->prev_olk_co_vcl_refresh_frame_flags[layer] = -1;
        }
        pbi->last_olk_tu_display_order_hint = -1;
        pbi->this_is_first_vcl_obu_in_tu = ctx.in_olk_temporal_unit ? 0 : 1;
        pbi->seen_vcl_obu_in_this_tu = 1;
        pbi->next_start_tile = 0;
        cm->tip_ref.ref_frame[0] = NONE_FRAME;
        cm->tip_ref.ref_frame[1] = NONE_FRAME;
        pbi->decoding_first_frame = 0;

        // Default entropy contexts, which every reference saves.
        av2_set_default_frame_contexts(cm);
        load_references(s, ctx, restricted_switch);
        CHECK(assign_cur_frame_new_fb(cm) != nullptr);
        pbi->obu_type = header.type;
        cm->tlayer_id = header.obu_tlayer_id;
        cm->mlayer_id = header.obu_mlayer_id;
        cm->xlayer_id = header.obu_xlayer_id;
        cm->is_leading_picture = av2_is_leading_vcl_obu(header.type) ? 1 : 0;
        cm->bridge_frame_info.is_bridge_frame = 0;

        // Predefined quantizer matrices and a film grain model under every id: their
        // availability is a cross-OBU requirement outside the frame header.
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
    }

    // One frame buffer per decoded frame of `ctx`, in every slot that holds it. A restricted
    // switch frame outputs the frames still waiting for implicit output; the oracle marks
    // them output already, which keeps AVM's output queue out of the header read.
    void load_references(Sequence const& s, Context const& ctx, bool const restricted_switch) {
        AV2Decoder* const pbi = decoder_;
        AV2_COMMON* const cm = &pbi->common;
        std::map<uint32_t, RefCntBuffer*> by_counter;
        for (int slot = 0; slot < s.inter.num_ref_frames; ++slot) {
            auto const& ref = ctx.slots[static_cast<size_t>(slot)];
            pbi->valid_for_referencing[slot] = 1;
            if (!ref) {
                continue;
            }
            auto const [it, inserted] = by_counter.try_emplace(ref->counter, nullptr);
            if (inserted) {
                it->second = new_reference(s, *ref, restricted_switch);
            } else {
                ++it->second->ref_count;
            }
            cm->ref_frame_map[slot] = it->second;
        }
    }

    RefCntBuffer* new_reference(
        Sequence const& s,
        ReferenceFrame const& ref,
        bool const output_done
    ) {
        AV2_COMMON* const cm = &decoder_->common;
        int const index = get_free_fb(cm);
        CHECK(index != INVALID_IDX);
        RefCntBuffer* const buf = &cm->buffer_pool->frame_bufs[index];
        bool const restricted = ref.order_hint == nyav2::restricted_order_hint;
        buf->frame_type = static_cast<FRAME_TYPE>(ref.frame_type);
        buf->is_restricted = restricted;
        buf->display_order_hint =
            restricted ? REF_RESTRICTED_DOH : static_cast<unsigned>(ref.order_hint);
        buf->display_order_hint_restricted = buf->display_order_hint;
        buf->order_hint = buf->display_order_hint & order_hint_mask(s);
        buf->long_term_id = -1;
        buf->pyramid_level = 1;
        buf->width = static_cast<int>(ref.frame_width);
        buf->height = static_cast<int>(ref.frame_height);
        buf->buf.y_crop_width = buf->width;
        buf->buf.y_crop_height = buf->height;
        buf->buf.render_width = buf->width;
        buf->buf.render_height = buf->height;
        buf->buf.bit_depth = cm->seq_params.bit_depth;
        buf->buf.subsampling_x = cm->seq_params.subsampling_x;
        buf->buf.subsampling_y = cm->seq_params.subsampling_y;
        buf->immediate_output_picture = ref.immediate_output ? 1 : 0;
        buf->implicit_output_picture = ref.implicit_output ? 1 : 0;
        buf->frame_output_done = ref.shown || output_done ? 1 : 0;
        buf->tlayer_id = ref.tlayer_id;
        buf->mlayer_id = ref.mlayer_id;
        buf->base_qindex = ref.base_q_idx;
        buf->u_ac_delta_q = ref.delta_q_u_ac;
        buf->v_ac_delta_q = ref.delta_q_v_ac;

        buf->frame_context = *cm->fc;
        buf->num_ref_frames = ref.num_total_refs;
        for (size_t i = 0; i < INTER_REFS_PER_FRAME; ++i) {
            int32_t const hint =
                i < ref.num_total_refs ? ref.saved_order_hints[i] : nyav2::restricted_order_hint;
            bool const saved_restricted = hint == nyav2::restricted_order_hint;
            buf->ref_display_order_hint[i] = saved_restricted ? -1 : hint;
            buf->ref_order_hints[i] =
                saved_restricted
                    ? -1
                    : static_cast<int>(static_cast<uint32_t>(hint) & order_hint_mask(s));
            buf->refs_restricted_status[i] = saved_restricted ? 1 : 0;
            WarpedMotionParams& gm = buf->global_motion[i];
            gm = default_warp_params;
            nyav2::WarpParams const& params = ref.saved_gm_params[i];
            std::ranges::copy(params, gm.wmmat);
            gm.wmtype = params == nyav2::default_warp_params              ? IDENTITY
                        : params[2] == params[5] && params[3] == -params[4] ? ROTZOOM
                                                                            : AFFINE;
            gm.invalid = 0;
        }

        for (int plane = 0; plane < MAX_MB_PLANE; ++plane) {
            auto const p = static_cast<size_t>(plane);
            RestorationInfo& rst = buf->rst_info[plane];
            auto const& filters = ref.frame_filters[p];
            rst.frame_filters_on = filters.has_value() ? 1 : 0;
            rst.num_filter_classes = filters ? filters->num_classes : 1;
            rst.temporal_pred_flag = 0;
            if (filters) {
                for (int c = 0; c < filters->num_classes; ++c) {
                    rst.frame_filters.match_indices[c] = 0;
                    int16_t* const taps = nsfilter_taps(&rst.frame_filters, c);
                    auto const& coeffs = filters->classes[static_cast<size_t>(c)].coeffs;
                    std::ranges::copy(coeffs, taps);
                }
            }

            CcsoInfo& ccso = buf->ccso_info;
            auto const& params = ref.ccso[p];
            ccso.ccso_enable[plane] = params.has_value() ? 1 : 0;
            ccso.subsampling_x[plane] = plane > 0 ? cm->seq_params.subsampling_x : 0;
            ccso.subsampling_y[plane] = plane > 0 ? cm->seq_params.subsampling_y : 0;
            if (params) {
                constexpr std::array<int, 8> offsets{0, 1, -1, 3, -3, 7, -7, -10};
                ccso.ccso_bo_only[plane] = params->bo_only;
                ccso.scale_idx[plane] = params->scale_idx;
                ccso.quant_idx[plane] = params->quant_idx;
                ccso.ext_filter_support[plane] = params->ext_filter;
                ccso.edge_clf[plane] = params->edge_clf ? 1 : 0;
                ccso.max_band_log2[plane] = params->max_band_log2;
                int const intervals = params->bo_only ? 1 : 3 - (params->edge_clf ? 1 : 0);
                size_t i = 0;
                for (int d0 = 0; d0 < intervals; ++d0) {
                    for (int d1 = 0; d1 < intervals; ++d1) {
                        for (int band = 0; band < 1 << params->max_band_log2; ++band) {
                            ccso.filter_offset[plane][(band << 4) + (d0 << 2) + d1] =
                                narrow<int8_t>(
                                    offsets[params->offset_idx[i++]] * (params->scale_idx + 1)
                                );
                        }
                    }
                }
            }
            ccso.ccso_blk_size = ref.ccso_luma_size_log2;
        }

        // Motion field projection reads the saved motion vectors: none here. The buffers
        // ensure_mv_buffer() sizes with mi_rows and mi_cols get those sizes, so that a later
        // frame decoded into this buffer finds them consistent.
        buf->mi_rows = avm_mi_count(ref.frame_height);
        buf->mi_cols = avm_mi_count(ref.frame_width);
        int const mvs = ROUND_POWER_OF_TWO(buf->mi_rows, TMVP_SHIFT_BITS)
                        * ROUND_POWER_OF_TWO(buf->mi_cols, TMVP_SHIFT_BITS);
        avm_free(buf->mvs);
        buf->mvs = static_cast<MV_REF*>(avm_calloc(static_cast<size_t>(mvs), sizeof(MV_REF)));
        CHECK(buf->mvs != nullptr);
        avm_free(buf->seg_map);
        buf->seg_map = static_cast<uint8_t*>(
            avm_calloc(static_cast<size_t>(buf->mi_rows) * static_cast<size_t>(buf->mi_cols), 1)
        );
        CHECK(buf->seg_map != nullptr);
        for (bool*& control : buf->ccso_info.sb_filter_control) {
            avm_free(control);
            control = nullptr;
        }
        for (MV_REF& mv : std::span{buf->mvs, static_cast<size_t>(mvs)}) {
            mv.ref_frame[0] = NONE_FRAME;
            mv.ref_frame[1] = NONE_FRAME;
        }
        return buf;
    }

    // What av2_read_tilegroup_header() reads after the uncompressed header: nothing in a TIP
    // OBU or a frame with bru_inactive (their payload ends with trailing bits), and the tile
    // indices with bru_tile_active otherwise.
    static void check_tail(
        Sequence const& s,
        Frame const& f,
        std::span<uint8_t const> const payload,
        uint32_t const bits
    ) {
        if (header_only(f)) {
            check_trailing_bits(payload, bits);
            return;
        }
        avm_read_bit_buffer rb{};
        rb.bit_buffer = payload.data();
        rb.bit_buffer_end = payload.data() + payload.size();
        rb.bit_offset = bits;
        CommonTileParams const grid = avm_tile_grid(s, f);
        int const tiles = grid.cols * grid.rows;
        if (tiles > 1) {
            same("tile_start_and_end_present_flag", 0, avm_rb_read_bit(&rb));
        }
        if (f.inter->bru && tiles > 1) {
            for (int tile = 0; tile < tiles; ++tile) {
                bool const expected = f.inter->bru->tile_active[static_cast<size_t>(tile)];
                same_flag("bru_tile_active", expected, avm_rb_read_bit(&rb));
            }
        }
        while (rb.bit_offset % 8 != 0) {
            same("byte_alignment", 0, avm_rb_read_bit(&rb));
        }
        same("tile group header size", payload.size(), rb.bit_offset / 8);
    }

    static void check_trailing_bits(std::span<uint8_t const> const payload, uint32_t const bits) {
        avm_read_bit_buffer rb{};
        rb.bit_buffer = payload.data();
        rb.bit_buffer_end = payload.data() + payload.size();
        rb.bit_offset = bits;
        same("trailing_one_bit", 1, avm_rb_read_bit(&rb));
        while (rb.bit_offset % 8 != 0) {
            same("trailing_zero_bit", 0, avm_rb_read_bit(&rb));
        }
        same("payload size", payload.size(), rb.bit_offset / 8);
    }

    // av2_setup_motion_field(), which picks the TIP references, over references without
    // motion vectors.
    static void project_motion_field(AV2_COMMON* const cm) {
        for (int i = 0; i < cm->ref_frames_info.num_total_refs; ++i) {
            RefCntBuffer const* const ref =
                get_ref_frame_buf(cm, static_cast<MV_REFERENCE_FRAME>(i));
            CHECK(ref != nullptr && ref->mvs != nullptr);
        }
        av2_setup_motion_field(cm);
    }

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

// The references, TIP and inter tool syntax of an inter frame against what AVM read.
void compare_inter(
    Sequence const& s,
    Frame const& f,
    DerivedReferences const& d,
    AV2Decoder const& pbi
) {
    AV2_COMMON const& cm = pbi.common;
    InterFrameParams const& inter = *f.inter;
    FeatureFlags const& features = cm.features;
    bool const tip_out = is_tip_obu(f.obu_type);
    bool const inactive = inter.bru && inter.bru->inactive;
    bool const header_read_only = tip_out || inactive;

    same_flag(
        "restricted_prediction_switch",
        inter.restricted_prediction_switch,
        f.frame_type == FrameType::Switch ? cm.restricted_prediction_switch : 0
    );
    same("num_total_refs", d.num_total_refs, cm.ref_frames_info.num_total_refs);
    for (size_t i = 0; i < d.num_total_refs; ++i) {
        same("ref_frame_idx", d.ref_frame_idx[i], cm.remapped_ref_idx[i]);
    }
    same("num_past_refs", d.num_past_refs, cm.ref_frames_info.num_past_refs);
    same("num_future_refs", d.num_future_refs, cm.ref_frames_info.num_future_refs);
    if (!tip_out) {
        // AVM sets these for a TIP OBU after the point the oracle stops at.
        same("primary_ref_frame", d.primary_ref_frame, features.primary_ref_frame);
        same(
            "derived_primary_ref_frame",
            d.derived_primary_ref_frame,
            features.derived_primary_ref_frame
        );
        same_flag(
            "disable_cross_frame_cdf_init",
            d.disable_cross_frame_cdf_init,
            features.cross_frame_context == CROSS_FRAME_CONTEXT_DISABLED
        );
    }

    same_flag("use_bru", inter.bru.has_value(), cm.bru.enabled);
    if (inter.bru) {
        same("bru_ref", inter.bru->ref, cm.bru.update_ref_idx);
        same_flag("bru_inactive", inter.bru->inactive, cm.bru.frame_inactive_flag);
    }
    same_flag("use_ref_frame_mvs", inter.use_ref_frame_mvs, features.allow_ref_frame_mvs);
    same("tmvp_sample_step", inter.tmvp_sample_step, cm.tmvp_sample_step);
    int const tip_mode = inter.tip ? static_cast<int>(inter.tip->mode) : 0;
    same("tip_frame_mode", tip_mode, static_cast<int>(features.tip_frame_mode));
    if (inter.tip) {
        nyav2::TipParams const& tip = *inter.tip;
        same_flag("allow_tip_hole_fill", tip.allow_hole_fill, features.allow_tip_hole_fill);
        same("tip_global_wtd_index", tip.global_wtd_index, cm.tip_global_wtd_index);
        same("tip_global_mv_row", tip.global_mv[0], cm.tip_global_motion.as_mv.row);
        same("tip_global_mv_col", tip.global_mv[1], cm.tip_global_motion.as_mv.col);
        same(
            "tip_interp_filter",
            static_cast<int>(tip.interp_filter),
            static_cast<int>(cm.tip_interp_filter)
        );
    }
    if (!inactive) {
        // AVM leaves opfl_refine_type as it was in a frame with bru_inactive.
        same(
            "opfl_refine_type",
            static_cast<int>(inter.opfl_refine),
            static_cast<int>(features.opfl_refine_type)
        );
    }
    if (!header_read_only) {
        same("max_drl_bits", inter.max_drl_bits, features.max_drl_bits);
        same(
            "mv_precision",
            static_cast<int>(inter.mv_precision),
            static_cast<int>(features.fr_mv_precision)
        );
        same(
            "interpolation_filter",
            static_cast<int>(inter.interpolation_filter),
            static_cast<int>(features.interp_filter)
        );
        nyav2::MotionModes const& modes = inter.motion_modes;
        int const mask = (1 << SIMPLE_TRANSLATION) | (modes.interintra ? 1 << INTERINTRA : 0)
                         | (modes.local_warp ? 1 << WARP_CAUSAL : 0)
                         | (modes.delta_warp ? 1 << WARP_DELTA : 0)
                         | (modes.extend_warp ? 1 << WARP_EXTEND : 0);
        same("enabled_motion_modes", mask, features.enabled_motion_modes);
        same(
            "reference_select",
            static_cast<int>(inter.reference_select ? REFERENCE_MODE_SELECT : SINGLE_REFERENCE),
            static_cast<int>(cm.current_frame.reference_mode)
        );
        same_flag(
            "skip_mode_present",
            inter.skip_mode_present,
            cm.current_frame.skip_mode_info.skip_mode_flag
        );
        same_flag("allow_bawp", inter.allow_bawp, features.enable_bawp);
        same_flag("allow_warpmv_mode", inter.allow_warpmv_mode, features.allow_warpmv_mode);
        for (size_t i = 0; i < nyav2::refs_per_frame; ++i) {
            nyav2::GlobalMotionModel const model =
                inter.global_motion ? inter.global_motion->models[i] : nyav2::GlobalMotionModel{};
            WarpedMotionParams const& gm = cm.global_motion[i];
            same("gm_type", static_cast<int>(model.type), static_cast<int>(gm.wmtype));
            for (size_t j = 0; j < model.params.size(); ++j) {
                same("gm_params", model.params[j], gm.wmmat[j]);
            }
        }
    }
    same_flag("allow_df_sub_pu", inter.allow_df_sub_pu, features.allow_lf_sub_pu);
    if (tip_out && inter.allow_df_sub_pu) {
        same_flag(
            "apply_deblocking_filter_tip",
            inter.tip->apply_deblocking,
            cm.lf.apply_deblocking_filter_tip
        );
    }

    // av2_setup_motion_field() ran for a frame with use_ref_frame_mvs: the TIP references, and
    // the TIP checks AVM makes after it.
    if (inter.use_ref_frame_mvs) {
        // motion_field_estimation picks TIP references only with references on both sides or
        // two in the past; AVM leaves them NONE otherwise.
        bool const tip_refs =
            (d.num_past_refs > 0 && d.num_future_refs > 0) || d.num_past_refs >= 2;
        if (s.inter.tip != TipMode::Disabled && tip_refs) {
            same("tip_past", d.tip_past, cm.tip_ref.ref_frame[0]);
            same("tip_future", d.tip_future, cm.tip_ref.ref_frame[1]);
        }
        CHECK(avm_tip_mode_legal(cm, static_cast<OBU_TYPE>(f.obu_type)));
        if (tip_out && !s.inter.enable_tip_explicit_qp) {
            // av2_dec_setup_tip_frame() averages the quantizers of the TIP references.
            RefCntBuffer const* const a = get_ref_frame_buf(&cm, cm.tip_ref.ref_frame[0]);
            RefCntBuffer const* const b = get_ref_frame_buf(&cm, cm.tip_ref.ref_frame[1]);
            CHECK(a != nullptr && b != nullptr);
            if (a == nullptr || b == nullptr) {
                return;
            }
            same(
                "tip base_q_idx",
                f.quantization.base_q_idx,
                (a->base_qindex + b->base_qindex + 1) >> 1
            );
            same(
                "tip delta_q_u_ac",
                f.quantization.delta_q_u_ac,
                (a->u_ac_delta_q + b->u_ac_delta_q + 1) >> 1
            );
            same(
                "tip delta_q_v_ac",
                f.quantization.delta_q_v_ac,
                (a->v_ac_delta_q + b->v_ac_delta_q + 1) >> 1
            );
        }
    }
}

// What AVM sets for a TIP output frame or a frame with bru_inactive: the quantizer it reads or
// takes from the BRU reference, and every filter off.
void compare_partial(Sequence const& s, Frame const& f, AV2Decoder const& pbi) {
    AV2_COMMON const& cm = pbi.common;
    bool const tip_out = is_tip_obu(f.obu_type);
    if (tip_out && f.inter->tip->apply_deblocking) {
        CommonTileParams const tiles = avm_tile_grid(s, f);
        same("tile_cols", tiles.cols, cm.tiles.cols);
        same("tile_rows", tiles.rows, cm.tiles.rows);
    }
    CommonQuantParams const& q = cm.quant_params;
    if (!tip_out || s.inter.enable_tip_explicit_qp) {
        same("base_q_idx", f.quantization.base_q_idx, q.base_qindex);
        same("delta_q_u_ac", f.quantization.delta_q_u_ac, q.u_ac_delta_q);
        same("delta_q_v_ac", f.quantization.delta_q_v_ac, q.v_ac_delta_q);
    }
    if (tip_out) {
        same_flag("coded_lossless", false, cm.features.coded_lossless);
    }
    same_flag("apply_deblocking_filter[0]", false, cm.lf.apply_deblocking_filter[0]);
    same_flag("apply_deblocking_filter[1]", false, cm.lf.apply_deblocking_filter[1]);
    same("gdf_mode", 0, cm.gdf_info.gdf_mode);
    same_flag("cdef_frame_enable", false, cm.cdef_info.cdef_frame_enable);
    for (int plane = 0; plane < num_planes(s); ++plane) {
        same(
            "frame_restoration_type",
            static_cast<int>(RESTORE_NONE),
            static_cast<int>(cm.rst_info[plane].frame_restoration_type)
        );
        same_flag("ccso_planes", false, cm.ccso_info.ccso_enable[plane]);
    }
    same_flag("apply_grain", f.film_grain.has_value(), cm.film_grain_params.apply_grain);
    if (f.film_grain) {
        same("fgm_id", f.film_grain->model_id, cm.fgm_id);
        same("grain_seed", f.film_grain->grain_seed, cm.film_grain_params.random_seed);
    }
}

void compare_frame(Sequence const& s, Context const& ctx, Frame const& f, AV2Decoder const& pbi) {
    AV2_COMMON const& cm = pbi.common;
    // TIP output frames and frames with bru_inactive read only part of the header; AVM leaves
    // much of the rest as it was.
    bool const partial = header_only(f);
    same(
        "frame_type",
        static_cast<int>(f.frame_type),
        static_cast<int>(cm.current_frame.frame_type)
    );
    // A single picture header leaves LongTermId unassigned (spec 5.18.2); AVM keeps its old value.
    if (!s.single_picture_header && !f.inter) {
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
        same("order_hint", f.order_hint & order_hint_mask(s), cm.current_frame.order_hint);
        same("display_order_hint", f.order_hint, cm.current_frame.display_order_hint);
    }
    same("refresh_frame_flags", f.refresh_frame_flags, cm.current_frame.refresh_frame_flags);
    same("frame_width", f.frame_width, cm.width);
    same("frame_height", f.frame_height, cm.height);

    FeatureFlags const& features = cm.features;
    if (f.inter) {
        compare_inter(s, f, derive_references(s, ctx, f), pbi);
    }
    if (partial) {
        compare_partial(s, f, pbi);
        return;
    }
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
                auto const& temporal = f.restoration.temporal_ref[static_cast<size_t>(plane)];
                same_flag("temporal_pred_flag", temporal.has_value(), rst.temporal_pred_flag);
                if (temporal) {
                    same("rst_ref_pic_idx", *temporal, rst.rst_ref_pic_idx);
                }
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
            nyav2::CcsoReuse const& reuse = f.ccso->reuse[static_cast<size_t>(plane)];
            same_flag("reuse_ccso", reuse.params, ccso.reuse_ccso[plane]);
            same_flag("sb_reuse_ccso", reuse.blocks, ccso.sb_reuse_ccso[plane]);
            if (reuse.params || reuse.blocks) {
                same("ccso_ref_idx", reuse.ref, ccso.ccso_ref_idx[plane]);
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
            bool const merged =
                cls.coeffs == predicted_frame_filter(*filters, FilterSources{}, cls.match_index);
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

// The inter syntax branches a legal inter header with its reference state reached.
void record_inter(Sequence const& s, Context const& ctx, Frame const& f) {
    DerivedReferences const d = nyav2::derive_references(s, ctx, f);
    InterFrameParams const& inter = *f.inter;
    bool const sw = f.frame_type == FrameType::Switch;
    bool const tip_out = is_tip_obu(f.obu_type);
    hit("inter_regular", f.obu_type == ObuType::RegularTileGroup);
    hit("inter_leading", f.obu_type == ObuType::LeadingTileGroup);
    hit("inter_bit_depth_10", s.bit_depth == BitDepth::Ten);
    std::set<uint32_t> frames;
    for (auto const& slot : ctx.slots) {
        if (slot && slot->order_hint != nyav2::restricted_order_hint) {
            frames.insert(slot->counter);
        }
    }
    hit("more_frames_than_references", frames.size() > nyav2::refs_per_frame);
    hit("switch", sw && !inter.restricted_prediction_switch);
    hit("switch_restricted", inter.restricted_prediction_switch);
    hit("tip_output", f.obu_type == ObuType::RegularTip);
    hit("tip_output_leading", f.obu_type == ObuType::LeadingTip);
    hit("inter_hidden", !f.immediate_output && !f.implicit_output);
    hit("inter_implicit_output", f.implicit_output);
    hit("inter_refresh_none", f.refresh_frame_flags == 0);

    std::map<uint32_t, int> holders;
    for (auto const& slot : ctx.slots) {
        if (slot) {
            ++holders[slot->counter];
        }
    }
    hit("dpb_duplicate_slots", std::ranges::any_of(holders, [](auto const& h) {
            return h.second > 1;
        }));
    hit("dpb_empty_slot",
        std::ranges::any_of(std::views::iota(0, int{s.inter.num_ref_frames}), [&](int const i) {
            return !ctx.slots[static_cast<size_t>(i)].has_value();
        }));
    hit("olk_temporal_unit", ctx.in_olk_temporal_unit);
    hit("olk_refresh_leading", ctx.olk_refresh != 0 && is_leading(f.obu_type));
    hit("display_order_hint_wraps", f.order_hint >= (1U << s.inter.order_hint_bits));

    bool const any_restricted =
        std::ranges::any_of(std::views::iota(0, int{d.num_total_refs}), [&](int const i) {
            return restricted(d, i);
        });
    hit("restricted_ref", !sw && any_restricted);
    hit("explicit_ref_map", inter.ref_frame_idx.has_value() && !sw);
    hit("implicit_ref_map", !inter.ref_frame_idx.has_value());
    hit("num_total_refs_1", d.num_total_refs == 1);
    hit("num_total_refs_7", d.num_total_refs == nyav2::refs_per_frame);
    hit("refs_both_sides", d.num_past_refs > 0 && d.num_future_refs > 0);
    hit("refs_past_only", d.num_past_refs >= 2 && d.num_future_refs == 0);
    hit("inter_size_differs",
        f.frame_width != s.max_frame_width || f.frame_height != s.max_frame_height);
    hit("primary_ref_signaled", inter.primary_ref_frame < nyav2::primary_ref_none);
    hit("primary_ref_none", d.primary_ref_frame == nyav2::primary_ref_none);
    hit("primary_ref_chosen",
        inter.primary_ref_frame == nyav2::primary_ref_choose
            && d.primary_ref_frame != nyav2::primary_ref_none);
    hit("cross_frame_cdf_init_disabled", inter.disable_cross_frame_cdf_init);

    hit("bru_active", inter.bru && !inter.bru->inactive);
    hit("bru_inactive", inter.bru && inter.bru->inactive);
    hit("bru_tile_active", inter.bru && !inter.bru->tile_active.empty());
    hit("use_ref_frame_mvs", inter.use_ref_frame_mvs);
    hit("tmvp_sample_step_2", inter.tmvp_sample_step == 2);
    hit("tip_as_ref", inter.tip && inter.tip->mode == nyav2::TipFrameMode::AsRef);
    hit("tip_past_only", inter.tip && d.num_future_refs == 0);
    hit("tip_hole_fill", inter.tip && inter.tip->allow_hole_fill);
    hit("tip_weighted", inter.tip && inter.tip->global_wtd_index != 0);
    hit("tip_global_mv", tip_out && (inter.tip->global_mv[0] != 0 || inter.tip->global_mv[1] != 0));
    hit("tip_interp_smooth", tip_out && inter.tip->interp_filter == InterpolationFilter::Smooth);
    hit("tip_interp_eight_tap",
        tip_out && inter.tip->interp_filter == InterpolationFilter::EightTap);
    hit("tip_explicit_qp", tip_out && s.inter.enable_tip_explicit_qp);
    hit("tip_derived_qp", tip_out && !s.inter.enable_tip_explicit_qp);
    hit("tip_deblocking", tip_out && inter.tip->apply_deblocking);
    hit("tip_deblocking_tiles",
        tip_out && inter.tip->apply_deblocking
            && avm_tile_grid(s, f).cols * avm_tile_grid(s, f).rows > 1);
    if (header_only(f)) {
        return;
    }

    hit("opfl_signaled", s.inter.opfl_refine == OpflRefine::Auto);
    hit("opfl_switchable", inter.opfl_refine == OpflRefine::Switchable);
    hit("drl_bits_signaled", s.inter.allow_frame_max_drl_bits);
    hit("mv_precision_half", inter.mv_precision == nyav2::MvPrecision::HalfPel);
    hit("mv_precision_eighth", inter.mv_precision == nyav2::MvPrecision::EighthPel);
    hit("mv_precision_one_pel", inter.mv_precision == nyav2::MvPrecision::OnePel);
    hit("interp_switchable", inter.interpolation_filter == InterpolationFilter::Switchable);
    hit("interp_bilinear", inter.interpolation_filter == InterpolationFilter::Bilinear);
    hit("frame_motion_modes", s.inter.frame_motion_modes_present);
    hit("inter_intrabc", f.intrabc.has_value());
    hit("df_sub_pu", inter.allow_df_sub_pu);
    hit("reference_select", inter.reference_select);
    hit("skip_mode", inter.skip_mode_present);
    hit("bawp", inter.allow_bawp);
    hit("warpmv", inter.allow_warpmv_mode);
    hit("inter_lossless", coded_lossless(s, f));
    hit("segmentation_update_map_0", f.segmentation && !f.segmentation->update_map);
    hit("segmentation_temporal_update", f.segmentation && f.segmentation->temporal_update);
    if (inter.global_motion) {
        nyav2::GlobalMotionParams const& gm = *inter.global_motion;
        hit("gm_default_base", gm.our_ref == d.num_total_refs);
        bool const their = gm.our_ref < d.num_total_refs
                           && ctx.slots[d.ref_frame_idx[gm.our_ref]]->num_total_refs > 0;
        hit("gm_their_ref", their);
        hit("gm_rotzoom", std::ranges::any_of(gm.models, [](auto const& m) {
                return m.type == nyav2::GlobalMotionType::RotZoom;
            }));
        hit("gm_affine", std::ranges::any_of(gm.models, [](auto const& m) {
                return m.type == nyav2::GlobalMotionType::Affine;
            }));
        hit("gm_restricted_ref", any_restricted);
    }
    for (int plane = 0; plane < num_planes(s); ++plane) {
        auto const p = static_cast<size_t>(plane);
        auto const& filters = f.restoration.frame_filters[p];
        if (!filters) {
            continue;
        }
        if (auto const& temporal = f.restoration.temporal_ref[p]) {
            hit("lr_temporal");
            ReferenceFrame const& ref = *ctx.slots[d.ref_frame_idx[*temporal]];
            hit("lr_temporal_other_chroma", plane > 0 && !ref.frame_filters[p]);
            continue;
        }
        FilterSources const sources = filter_sources(
            s,
            plane,
            filters->num_classes,
            reference_frame_filters(ctx, f, d, plane)
        );
        for (int c = 0; c < filters->num_classes; ++c) {
            int const match = filters->classes[static_cast<size_t>(c)].match_index;
            hit("lr_match_ref_filter", match_group(sources, match) == 1);
            hit("lr_match_pc_wiener_after_refs",
                match_group(sources, match) == 2 && !sources.ref_filters.empty());
        }
    }
    if (f.ccso) {
        for (nyav2::CcsoReuse const& reuse : f.ccso->reuse) {
            hit("ccso_reuse", reuse.params);
            hit("ccso_sb_reuse", reuse.blocks);
            hit("ccso_sb_reuse_only", reuse.blocks && !reuse.params);
        }
    }
    hit("inter_film_grain", f.film_grain.has_value());
}

void record_sef(Sequence const& s, nyav2::ShowExistingFrameHeader const& sef) {
    hit("sef_regular", sef.obu_type == ObuType::RegularSef);
    hit("sef_leading", sef.obu_type == ObuType::LeadingSef);
    hit("sef_derive", !sef.order_hint.has_value());
    hit("sef_order_hint", sef.order_hint.has_value());
    hit("sef_order_hint_wraps",
        sef.order_hint && *sef.order_hint >= (1U << s.inter.order_hint_bits));
    hit("sef_film_grain", sef.film_grain.has_value());
}

// --- Checks -----------------------------------------------------------------------------------

// Writes `f` in a tile group OBU, reads it with AVM after `s`, and compares every field the
// decoder reconstructs and the length of the header.
// The reference state of `ctx`, for a failure report.
void print_context(Context const& ctx) {
    std::println(
        stderr,
        "  layers t{} m{} x{}, olk_refresh {:#x}, in olk unit {}",
        ctx.layers.tlayer_id,
        ctx.layers.mlayer_id,
        ctx.layers.xlayer_id,
        ctx.olk_refresh,
        ctx.in_olk_temporal_unit
    );
    for (size_t i = 0; i < ctx.slots.size(); ++i) {
        if (auto const& ref = ctx.slots[i]) {
            std::println(
                stderr,
                "  slot {}: frame {} type {} hint {} {}x{} out {}{}{} t{} m{} q {} refs {}",
                i,
                ref->counter,
                static_cast<int>(ref->frame_type),
                ref->order_hint,
                ref->frame_width,
                ref->frame_height,
                ref->immediate_output ? "i" : "-",
                ref->implicit_output ? "m" : "-",
                ref->shown ? "s" : "-",
                ref->tlayer_id,
                ref->mlayer_id,
                ref->base_q_idx,
                ref->num_total_refs
            );
        }
    }
}

// One decoder for every header: creating one costs more than reading a header.
AvmDecoder& avm_decoder() {
    static AvmDecoder decoder;
    return decoder;
}

bool decodes_back(Sequence const& s, Context const& ctx, Frame const& f) {
    AvmDecoder& decoder = avm_decoder();
    uint8_t const xlayer = ctx.layers.xlayer_id;
    if (!decoder.load_sequence(s, xlayer)) {
        CHECK(false);
        return false;
    }
    std::vector<uint8_t> obu;
    nyav2::write_frame_header_obu(obu, s, ctx, f, {});
    int const failures = check_failures();
    bool const read = decoder.read_frame(s, ctx, f, obu);
    CHECK(read);
    if (read) {
        compare_frame(s, ctx, f, decoder.state());
        nyav2::BitWriter header;
        nyav2::write_frame_header(header, s, ctx, f);
        same("header bits", header.bit_count(), decoder.state().uncomp_hdr_size_in_bits);
    }
    if (check_failures() != failures && f.inter) {
        print_context(ctx);
        DerivedReferences const d = nyav2::derive_references(s, ctx, f);
        std::println(
            stderr,
            "  frame obu {} type {} hint {} {}x{} refs {} past {} future {} tip {} {} mvs {} tip "
            "{}",
            static_cast<int>(f.obu_type),
            static_cast<int>(f.frame_type),
            f.order_hint,
            f.frame_width,
            f.frame_height,
            std::span{d.ref_frame_idx}.first(d.num_total_refs),
            d.num_past_refs,
            d.num_future_refs,
            d.tip_past,
            d.tip_future,
            f.inter->use_ref_frame_mvs,
            f.inter->tip.has_value()
        );
    }
    return check_failures() == failures;
}

// Writes `sef` in its OBU and reads it with AVM after `s`, with the reference state of `ctx`.
bool sef_decodes_back(
    Sequence const& s,
    Context const& ctx,
    nyav2::ShowExistingFrameHeader const& sef
) {
    AvmDecoder& decoder = avm_decoder();
    if (!decoder.load_sequence(s, ctx.layers.xlayer_id)) {
        CHECK(false);
        return false;
    }
    std::vector<uint8_t> obu;
    nyav2::write_show_existing_frame_obu(obu, s, ctx, sef);
    int const failures = check_failures();
    bool const read = decoder.read_show_existing(s, ctx, sef, obu);
    CHECK(read);
    if (read) {
        AV2_COMMON const& cm = decoder.state().common;
        same("frame_to_show_map_idx", sef.frame_to_show_map_idx, cm.sef_ref_fb_idx);
        same_flag("derive_sef_order_hint", !sef.order_hint.has_value(), cm.derive_sef_order_hint);
        int32_t const shown = ctx.slots[sef.frame_to_show_map_idx]->order_hint;
        uint32_t const hint = sef.order_hint.value_or(static_cast<uint32_t>(shown));
        same("display_order_hint", hint, cm.current_frame.display_order_hint);
        same("order_hint", hint & order_hint_mask(s), cm.current_frame.order_hint);
        same_flag("immediate_output", true, cm.immediate_output_picture);
        same("refresh_frame_flags", 0, cm.current_frame.refresh_frame_flags);
        same_flag("apply_grain", sef.film_grain.has_value(), cm.film_grain_params.apply_grain);
        if (sef.film_grain) {
            same("fgm_id", sef.film_grain->model_id, cm.fgm_id);
            same("grain_seed", sef.film_grain->grain_seed, cm.film_grain_params.random_seed);
        }
    }
    if (check_failures() != failures) {
        print_context(ctx);
        std::println(
            stderr,
            "  show slot {} hint {}",
            sef.frame_to_show_map_idx,
            sef.order_hint.value_or(0)
        );
    }
    return check_failures() == failures;
}

void check_random_headers() {
    // The seeded generator's rarest tracked branch was hit 9 times in 1500 sequences.
    // Half of that still reaches every tracked branch; the test fails if one is missed.
    constexpr int sequences = 750;
    constexpr int frames_per_sequence = 3;
    constexpr int inter_per_sequence = 4;
    constexpr int max_attempts = 200;
    Random r(0xF4A3'0000U);
    int decoded = 0;
    int attempts = 0;
    int accepted = 0;
    int inter_sequences = 0;
    int inter_frames = 0;
    int inter_decoded = 0;
    int inter_attempts = 0;
    int sef_frames = 0;
    int sef_decoded = 0;
    for (int i = 0; i < sequences; ++i) {
        Sequence const s = random_sequence(r);
        for (int j = 0; j < frames_per_sequence; ++j) {
            Context ctx;
            ctx.layers.xlayer_id = static_cast<uint8_t>(i % 2 == 0 ? 0 : r.range(1, 30));
            ctx.layers.mlayer_id = static_cast<uint8_t>(r.range(0, s.layers.max_mlayer_id));
            std::optional<Frame> frame;
            for (int attempt = 0; attempt < max_attempts && !frame; ++attempt) {
                Frame candidate = random_frame(r, s);
                ++attempts;
                if (validate(s, ctx, candidate)) {
                    frame = std::move(candidate);
                    ++accepted;
                }
            }
            CHECK(frame.has_value());
            if (!frame) {
                continue;
            }
            record(s, *frame);
            if (decodes_back(s, ctx, *frame)) {
                ++decoded;
            } else {
                std::println(stderr, "sequence {} frame {}: AVM decodes different values", i, j);
            }
        }
        if (s.single_picture_header || s.layers.still_picture) {
            continue;
        }
        ++inter_sequences;
        for (int j = 0; j < inter_per_sequence; ++j) {
            auto const inter = random_inter_frame(r, s, inter_attempts);
            if (!inter) {
                continue;
            }
            ++inter_frames;
            record_inter(s, inter->first, inter->second);
            if (decodes_back(s, inter->first, inter->second)) {
                ++inter_decoded;
            } else {
                std::println(
                    stderr,
                    "sequence {} inter frame {}: AVM decodes different values",
                    i,
                    j
                );
            }
        }
        if (auto const sef = random_sef(r, s)) {
            ++sef_frames;
            record_sef(s, sef->second);
            if (sef_decodes_back(s, sef->first, sef->second)) {
                ++sef_decoded;
            } else {
                std::println(stderr, "sequence {}: AVM decodes a different show existing frame", i);
            }
        }
    }
    CHECK(decoded == sequences * frames_per_sequence);
    CHECK(inter_decoded == inter_frames);
    CHECK(sef_decoded == sef_frames);
    // The generator mostly builds legal headers; a high rejection rate means `validate` is too
    // strict.
    CHECK(accepted * 4 > attempts);
    CHECK(inter_frames * 10 > inter_sequences * inter_per_sequence * 9);
    CHECK(sef_frames * 10 > inter_sequences * 9);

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
        "inter_regular",
        "inter_leading",
        "inter_bit_depth_10",
        "more_frames_than_references",
        "switch",
        "switch_restricted",
        "tip_output",
        "tip_output_leading",
        "inter_hidden",
        "inter_implicit_output",
        "inter_refresh_none",
        "dpb_duplicate_slots",
        "dpb_empty_slot",
        "olk_temporal_unit",
        "olk_refresh_leading",
        "display_order_hint_wraps",
        "restricted_ref",
        "explicit_ref_map",
        "implicit_ref_map",
        "num_total_refs_1",
        "num_total_refs_7",
        "refs_both_sides",
        "refs_past_only",
        "inter_size_differs",
        "primary_ref_signaled",
        "primary_ref_none",
        "primary_ref_chosen",
        "cross_frame_cdf_init_disabled",
        "bru_active",
        "bru_inactive",
        "bru_tile_active",
        "use_ref_frame_mvs",
        "tmvp_sample_step_2",
        "tip_as_ref",
        "tip_past_only",
        "tip_hole_fill",
        "tip_weighted",
        "tip_global_mv",
        "tip_interp_smooth",
        "tip_interp_eight_tap",
        "tip_explicit_qp",
        "tip_derived_qp",
        "tip_deblocking",
        "tip_deblocking_tiles",
        "opfl_signaled",
        "opfl_switchable",
        "drl_bits_signaled",
        "mv_precision_half",
        "mv_precision_eighth",
        "mv_precision_one_pel",
        "interp_switchable",
        "interp_bilinear",
        "frame_motion_modes",
        "inter_intrabc",
        "df_sub_pu",
        "reference_select",
        "skip_mode",
        "bawp",
        "warpmv",
        "inter_lossless",
        "segmentation_update_map_0",
        "segmentation_temporal_update",
        "gm_default_base",
        "gm_their_ref",
        "gm_rotzoom",
        "gm_affine",
        "gm_restricted_ref",
        "lr_temporal",
        "lr_temporal_other_chroma",
        "lr_match_ref_filter",
        "lr_match_pc_wiener_after_refs",
        "ccso_reuse",
        "ccso_sb_reuse",
        "ccso_sb_reuse_only",
        "inter_film_grain",
        "sef_regular",
        "sef_leading",
        "sef_derive",
        "sef_order_hint",
        "sef_order_hint_wraps",
        "sef_film_grain",
    });
    for (std::string_view const branch : expected_branches) {
        bool const reached = coverage().contains(branch);
        CHECK(reached);
        if (!reached) {
            std::println(stderr, "branch never reached: {}", branch);
        }
    }
    std::println(
        "{} intra frame headers decoded by AVM ({} of {} random candidates legal), {} inter ({} "
        "candidates), {} show existing; branch hits:",
        decoded,
        accepted,
        attempts,
        inter_decoded,
        inter_attempts,
        sef_decoded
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
    CHECK(validate(s, Context{}, f).has_value());
    CHECK(decodes_back(s, Context{}, f));

    Random r(2029);
    int inter_attempts = 0;
    int inter_checked = 0;
    for (int i = 0; i < 600; ++i) {
        Sequence const sequence = random_sequence(r);
        Context ctx;
        Frame frame;
        if (i % 2 == 1 && !sequence.single_picture_header && !sequence.layers.still_picture) {
            auto generated = random_inter_frame(r, sequence, inter_attempts);
            if (!generated) {
                continue;
            }
            ctx = std::move(generated->first);
            frame = std::move(generated->second);
            ++inter_checked;
        } else {
            frame = random_frame(r, sequence);
            ctx.layers = {
                .tlayer_id = static_cast<uint8_t>(
                    frame.frame_type == FrameType::Key ? 0
                                                       : r.range(0, sequence.layers.max_tlayer_id)
                ),
                .mlayer_id = static_cast<uint8_t>(r.range(0, sequence.layers.max_mlayer_id)),
                .xlayer_id = static_cast<uint8_t>(r.range(0, 30)),
            };
            if (!validate(sequence, ctx, frame)) {
                continue;
            }
        }
        std::vector<uint8_t> tiles(static_cast<size_t>(r.range(0, 300)));
        std::ranges::generate(tiles, [&] {
            return static_cast<uint8_t>(r.u32());
        });
        std::vector<uint8_t> stream{0x42};
        nyav2::write_frame_header_obu(stream, sequence, ctx, frame, tiles);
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
        CHECK(parsed.obu_tlayer_id == ctx.layers.tlayer_id);
        CHECK(parsed.obu_mlayer_id == ctx.layers.mlayer_id);
        CHECK(parsed.obu_xlayer_id == ctx.layers.xlayer_id);
        CHECK(bytes_read + payload_size == obu.size());

        // is_first_tile_group (not in a TIP OBU) and the header. A TIP OBU or a frame with
        // bru_inactive ends there with trailing bits and carries no tile data; otherwise come
        // tile_start_and_end_present_flag and bru_tile_active with more than one tile, zero
        // bits to the byte boundary, then the tile data.
        nyav2::BitWriter header;
        if (!is_tip_obu(frame.obu_type)) {
            header.put_bit(true);
        }
        nyav2::write_frame_header(header, sequence, ctx, frame);
        std::span<uint8_t const> const payload = obu.subspan(bytes_read);
        if (header_only(frame)) {
            header.put_trailing_bits();
            CHECK(std::ranges::equal(payload, header.bytes()));
            continue;
        }
        CommonTileParams const grid = avm_tile_grid(sequence, frame);
        if (grid.cols * grid.rows > 1) {
            header.put_bit(false);
            if (frame.inter && frame.inter->bru) {
                CHECK(std::cmp_equal(frame.inter->bru->tile_active.size(), grid.cols * grid.rows));
                for (bool const active : frame.inter->bru->tile_active) {
                    header.put_bit(active);
                }
            }
        }
        header.put_byte_alignment();
        CHECK(payload.size() == header.byte_count() + tiles.size());
        CHECK(std::ranges::equal(payload.first(header.byte_count()), header.bytes()));
        CHECK(std::ranges::equal(payload.last(tiles.size()), tiles));
    }
    CHECK(inter_checked > 200);
}

// Each mutation breaks one rule that the spec or AVM states; `validate` must reject it.
void check_validate_rejects() {
    Sequence base_sequence;
    base_sequence.inter.long_term_frame_id_bits = 3;
    base_sequence.layers.monotonic_output_order = false;
    Frame base;
    CHECK(validate(base_sequence, Context{}, base).has_value());

    using FrameMutation = void (*)(Sequence&, Context&, Frame&);
    constexpr auto mutations = std::to_array<std::pair<std::string_view, FrameMutation>>({
        {"intra only in a key OBU", [](Sequence&, Context&, Frame& f) { f.frame_type = FrameType::IntraOnly; }},
        {"key frame in a tile group",
         [](Sequence&, Context&, Frame& f) { f.obu_type = ObuType::RegularTileGroup; }},
        {"switch OBU", [](Sequence&, Context&, Frame& f) { f.obu_type = ObuType::Switch; }},
        {"key OBU with obu_tlayer_id 1",
         [](Sequence& s, Context& ctx, Frame&) {
             s.layers.max_tlayer_id = 1;
             ctx.layers.tlayer_id = 1;
         }},
        {"long term id 2^bits - 1", [](Sequence&, Context&, Frame& f) { f.long_term_id = 7; }},
        {"long term id without bits",
         [](Sequence& s, Context&, Frame& f) {
             s.inter.long_term_frame_id_bits = 0;
             f.long_term_id = 0;
         }},
        {"ref long term ids in a closed loop key", [](Sequence&, Context&, Frame& f) { f.ref_long_term_ids = {1}; }},
        {"eight ref long term ids",
         [](Sequence&, Context&, Frame& f) {
             f.obu_type = ObuType::OpenLoopKey;
             f.immediate_output = false;
             f.ref_long_term_ids.assign(8, 1);
         }},
        {"open loop key output immediately",
         [](Sequence&, Context&, Frame& f) { f.obu_type = ObuType::OpenLoopKey; }},
        {"implicit output with immediate output", [](Sequence&, Context&, Frame& f) { f.implicit_output = true; }},
        {"implicit output with monotonic order",
         [](Sequence& s, Context&, Frame& f) {
             s.layers.monotonic_output_order = true;
             f.immediate_output = false;
             f.implicit_output = true;
         }},
        {"order hint beyond OrderHintBits", [](Sequence&, Context&, Frame& f) { f.order_hint = 128; }},
        {"refresh beyond NumRefFrames", [](Sequence&, Context&, Frame& f) { f.refresh_frame_flags = 0x1FF; }},
        {"closed loop key refreshing part of the DPB",
         [](Sequence&, Context&, Frame& f) { f.refresh_frame_flags = 0x7F; }},
        {"short refresh of two frames",
         [](Sequence& s, Context&, Frame& f) {
             s.layers.max_mlayer_id = 1;
             s.layers.max_mlayer_count = 2;
             s.profile = Profile::Main420Ip1;
             f.refresh_frame_flags = 3;
         }},
        {"intra only frame refreshing every frame",
         [](Sequence& s, Context&, Frame& f) {
             s.inter.enable_short_refresh_frame_flags = false;
             f.obu_type = ObuType::RegularTileGroup;
             f.frame_type = FrameType::IntraOnly;
             f.long_term_id.reset();
         }},
        {"hidden frame refreshing nothing",
         [](Sequence&, Context&, Frame& f) {
             f.obu_type = ObuType::RegularTileGroup;
             f.frame_type = FrameType::IntraOnly;
             f.immediate_output = false;
             f.refresh_frame_flags = 0;
         }},
        {"zero width", [](Sequence&, Context&, Frame& f) { f.frame_width = 0; }},
        {"width beyond the maximum", [](Sequence&, Context&, Frame& f) { f.frame_width = 1921; }},
        {"odd crop left at 4:2:0",
         [](Sequence& s, Context&, Frame&) {
             s.cropping_window = nyav2::CroppingWindow{.left = 1, .right = 0, .top = 0, .bottom = 0};
         }},
        {"empty crop window",
         [](Sequence& s, Context&, Frame&) {
             s.cropping_window = nyav2::CroppingWindow{.left = 1000, .right = 920, .top = 0, .bottom = 0};
         }},
        {"screen content tools against the sequence",
         [](Sequence& s, Context&, Frame&) { s.screen_content.screen_content_tools = SeqForce::Off; }},
        {"integer mv without screen content tools",
         [](Sequence&, Context&, Frame& f) {
             f.allow_screen_content_tools = false;
             f.force_integer_mv = true;
         }},
        {"intrabc without global or local",
         [](Sequence&, Context&, Frame& f) {
             f.intrabc = nyav2::IntraBcParams{.allow_global = false, .allow_local = false, .max_bvp_drl_bits = 3};
         }},
        {"intrabc drl bits not chosen per frame",
         [](Sequence&, Context&, Frame& f) {
             f.intrabc = nyav2::IntraBcParams{.allow_global = true, .allow_local = true, .max_bvp_drl_bits = 2};
         }},
        {"uniform tile columns beyond the maximum",
         [](Sequence&, Context&, Frame& f) { f.tile_info.spacing = nyav2::UniformTileSpacing{.cols_log2 = 5, .rows_log2 = 0}; }},
        {"explicit tiles short of the frame",
         [](Sequence&, Context&, Frame& f) {
             f.tile_info.spacing = nyav2::ExplicitTileSpacing{.col_widths_sb = {14}, .row_heights_sb = {9}};
         }},
        {"explicit tile wider than the frame",
         [](Sequence&, Context&, Frame& f) {
             f.tile_info.spacing = nyav2::ExplicitTileSpacing{.col_widths_sb = {16}, .row_heights_sb = {9}};
         }},
        {"context update tile beyond the tiles",
         [](Sequence& s, Context&, Frame& f) {
             s.transform_quant_entropy.cdf_averaging = CdfAveraging::Off;
             f.tile_info.spacing = nyav2::UniformTileSpacing{.cols_log2 = 1, .rows_log2 = 0};
             f.tile_info.context_update_tile_id = 2;
         }},
        {"context update tile with averaged CDFs",
         [](Sequence&, Context&, Frame& f) {
             f.tile_info.spacing = nyav2::UniformTileSpacing{.cols_log2 = 1, .rows_log2 = 0};
             f.tile_info.context_update_tile_id = 1;
         }},
        {"zero tile size bytes", [](Sequence&, Context&, Frame& f) { f.tile_info.tile_size_bytes = 0; }},
        {"9 bit base q at 8 bits",
         [](Sequence& s, Context&, Frame& f) {
             s.bit_depth = BitDepth::Eight;
             f.quantization.base_q_idx = 256;
         }},
        {"y dc delta q not enabled", [](Sequence&, Context&, Frame& f) { f.quantization.delta_q_y_dc = 1; }},
        {"delta q beyond su(7)",
         [](Sequence& s, Context&, Frame& f) {
             s.transform_quant_entropy.uv_ac_delta_q_enabled = true;
             s.transform_quant_entropy.separate_uv_delta_q = true;
             f.quantization.delta_q_u_ac = 64;
             f.quantization.delta_q_u_dc = 64;
         }},
        {"dc unlike ac with equal_ac_dc_q",
         [](Sequence& s, Context&, Frame& f) {
             s.transform_quant_entropy.uv_ac_delta_q_enabled = true;
             f.quantization.delta_q_u_ac = 3;
             f.quantization.delta_q_v_ac = 3;
         }},
        {"v unlike u without separate delta q",
         [](Sequence& s, Context&, Frame& f) {
             s.transform_quant_entropy.uv_ac_delta_q_enabled = true;
             f.quantization.delta_q_u_ac = 3;
             f.quantization.delta_q_u_dc = 3;
         }},
        {"delta q res at base q 0",
         [](Sequence&, Context&, Frame& f) {
             f.quantization.base_q_idx = 0;
             f.delta_q_res = 1;
         }},
        {"segmentation without update map",
         [](Sequence&, Context&, Frame& f) { f.segmentation = nyav2::SegmentationParams{.segments = {}, .update_map = false, .temporal_update = false}; }},
        {"alt q beyond MAXQ_BITS",
         [](Sequence&, Context&, Frame& f) {
             nyav2::SegmentationParams seg;
             seg.segments[0].alt_q = 352;
             f.segmentation = seg;
         }},
        {"features beyond MaxSegments",
         [](Sequence&, Context&, Frame& f) {
             nyav2::SegmentationParams seg;
             seg.segments[8].skip = true;
             f.segmentation = seg;
         }},
        {"segment info unlike the fixed sequence info",
         [](Sequence& s, Context&, Frame& f) {
             s.segment.seg_info = nyav2::SegmentationInfo{.allow_seg_info_change = false, .segments = {}};
             nyav2::SegmentationParams seg;
             seg.segments[0].global_mv = true;
             f.segmentation = seg;
         }},
        {"two quantizer matrices without segmentation",
         [](Sequence&, Context&, Frame& f) { f.qm = nyav2::QmParams{.count = 2, .levels = {}, .segment_index = {}}; }},
        {"quantizer matrix level 16",
         [](Sequence&, Context&, Frame& f) {
             nyav2::QmParams qm;
             qm.levels[0].y = 16;
             f.qm = qm;
         }},
        {"quantizer matrix index beyond the count",
         [](Sequence&, Context&, Frame& f) {
             nyav2::QmParams qm;
             qm.segment_index[0] = 1;
             f.qm = qm;
         }},
        {"tcq off per sequence",
         [](Sequence& s, Context&, Frame&) { s.transform_quant_entropy.tcq = TcqMode::Disabled; }},
        {"parity hiding with tcq", [](Sequence&, Context&, Frame& f) { f.allow_parity_hiding = true; }},
        {"lossless frame with TX_MODE_SELECT",
         [](Sequence&, Context&, Frame& f) {
             f.quantization.base_q_idx = 0;
             f.allow_tcq = false;
         }},
        {"lossy frame with ONLY_4X4", [](Sequence&, Context&, Frame& f) { f.tx_mode = TxMode::Only4x4; }},
        {"reduced tx set 4", [](Sequence&, Context&, Frame& f) { f.reduced_tx_set = 4; }},
        {"chroma deblocking without luma", [](Sequence&, Context&, Frame& f) { f.deblocking.apply[2] = true; }},
        {"deblocking delta for an unfiltered plane", [](Sequence&, Context&, Frame& f) { f.deblocking.delta_q[0] = 1; }},
        {"deblocking delta beyond df_par_bits",
         [](Sequence&, Context&, Frame& f) {
             f.deblocking.apply[0] = true;
             f.deblocking.delta_q[0] = 2;
         }},
        {"GDF without the sequence tool",
         [](Sequence& s, Context&, Frame& f) {
             s.filter.enable_gdf = false;
             f.gdf = nyav2::GdfParams{};
         }},
        {"CDEF damping 7",
         [](Sequence&, Context&, Frame& f) {
             nyav2::CdefParams cdef;
             cdef.damping = 7;
             f.cdef = cdef;
         }},
        {"CDEF secondary strength 3",
         [](Sequence&, Context&, Frame& f) {
             nyav2::CdefParams cdef;
             cdef.luma[0].secondary = 3;
             f.cdef = cdef;
         }},
        {"CDEF strength beyond the count",
         [](Sequence&, Context&, Frame& f) {
             nyav2::CdefParams cdef;
             cdef.luma[1].primary = 1;
             f.cdef = cdef;
         }},
        {"CDEF on skip against the sequence",
         [](Sequence&, Context&, Frame& f) {
             nyav2::CdefParams cdef;
             cdef.on_skip_txfm = false;
             f.cdef = cdef;
         }},
        {"PC Wiener on chroma",
         [](Sequence&, Context&, Frame& f) { f.restoration.types[1] = RestorationType::PcWiener; }},
        {"disabled restoration tool",
         [](Sequence& s, Context&, Frame& f) {
             s.filter.restoration->disable_wiener_nonsep = true;
             f.restoration.types[0] = RestorationType::WienerNonsep;
         }},
        {"restoration size shift 3 at 128x128",
         [](Sequence&, Context&, Frame& f) { f.restoration.types[0] = RestorationType::PcWiener; }},
        {"frame filters on a PC Wiener plane",
         [](Sequence&, Context&, Frame& f) {
             f.restoration.types[0] = RestorationType::PcWiener;
             f.restoration.frame_filters[0] = nyav2::WienerNsFrameFilters{};
         }},
        {"frame filters with 5 classes",
         [](Sequence&, Context&, Frame& f) {
             f.restoration.types[0] = RestorationType::WienerNonsep;
             f.restoration.frame_filters[0] = nyav2::WienerNsFrameFilters{.num_classes = 5};
         }},
        {"chroma frame filters with 2 classes",
         [](Sequence&, Context&, Frame& f) {
             f.restoration.types[1] = RestorationType::WienerNonsep;
             f.restoration.chroma_unit_shift = 2;
             f.restoration.frame_filters[1] = nyav2::WienerNsFrameFilters{.num_classes = 2};
         }},
        {"frame filter match of a later class",
         [](Sequence&, Context&, Frame& f) {
             f.restoration.types[0] = RestorationType::WienerNonsep;
             nyav2::WienerNsFrameFilters filters{.num_classes = 4};
             filters.classes[0].match_index = 2;
             f.restoration.frame_filters[0] = filters;
         }},
        {"frame filter match of a PC Wiener filter without PC Wiener",
         [](Sequence& s, Context&, Frame& f) {
             s.filter.restoration->disable_pc_wiener = true;
             f.restoration.types[0] = RestorationType::WienerNonsep;
             nyav2::WienerNsFrameFilters filters{};
             filters.classes[0].match_index = 1;
             f.restoration.frame_filters[0] = filters;
         }},
        {"chroma frame filter match of a PC Wiener filter",
         [](Sequence&, Context&, Frame& f) {
             f.restoration.types[1] = RestorationType::WienerNonsep;
             f.restoration.chroma_unit_shift = 2;
             nyav2::WienerNsFrameFilters filters{};
             filters.classes[0].match_index = 1;
             f.restoration.frame_filters[1] = filters;
         }},
        {"frame filter match index 64",
         [](Sequence&, Context&, Frame& f) {
             f.restoration.types[0] = RestorationType::WienerNonsep;
             nyav2::WienerNsFrameFilters filters{};
             filters.classes[0].match_index = 64;
             f.restoration.frame_filters[0] = filters;
         }},
        {"frame filter coefficient above its range",
         [](Sequence&, Context&, Frame& f) {
             f.restoration.types[0] = RestorationType::WienerNonsep;
             nyav2::WienerNsFrameFilters filters{};
             filters.classes[0].coeffs[6] = 8;
             f.restoration.frame_filters[0] = filters;
         }},
        {"luma frame filter coefficient 16",
         [](Sequence&, Context&, Frame& f) {
             f.restoration.types[0] = RestorationType::WienerNonsep;
             nyav2::WienerNsFrameFilters filters{};
             filters.classes[0].coeffs[16] = 1;
             f.restoration.frame_filters[0] = filters;
         }},
        {"frame filter class past the count",
         [](Sequence&, Context&, Frame& f) {
             f.restoration.types[0] = RestorationType::WienerNonsep;
             nyav2::WienerNsFrameFilters filters{};
             filters.classes[1].match_index = 1;
             f.restoration.frame_filters[0] = filters;
         }},
        {"restoration size shift without restoration",
         [](Sequence&, Context&, Frame& f) { f.restoration.luma_unit_shift = 2; }},
        {"restoration unit across a tile edge",
         [](Sequence&, Context&, Frame& f) {
             f.tile_info.spacing = nyav2::ExplicitTileSpacing{.col_widths_sb = {1, 14}, .row_heights_sb = {9}};
             f.restoration.types[0] = RestorationType::PcWiener;
             f.restoration.luma_unit_shift = 0;
         }},
        {"CCSO ext filter 7",
         [](Sequence&, Context&, Frame& f) {
             nyav2::CcsoPlaneParams plane;
             plane.ext_filter = 7;
             f.ccso = nyav2::CcsoParams{.planes = {plane, std::nullopt, std::nullopt}};
         }},
        {"CCSO band offset with a quantizer",
         [](Sequence&, Context&, Frame& f) {
             nyav2::CcsoPlaneParams plane;
             plane.bo_only = true;
             plane.quant_idx = 1;
             f.ccso = nyav2::CcsoParams{.planes = {plane, std::nullopt, std::nullopt}};
         }},
        {"CCSO edge classifier at a zero quantizer step",
         [](Sequence&, Context&, Frame& f) {
             nyav2::CcsoPlaneParams plane;
             plane.quant_idx = 3;
             plane.edge_clf = true;
             f.ccso = nyav2::CcsoParams{.planes = {plane, std::nullopt, std::nullopt}};
         }},
        {"CCSO offset index 8",
         [](Sequence&, Context&, Frame& f) {
             nyav2::CcsoPlaneParams plane;
             plane.offset_idx[0] = 8;
             f.ccso = nyav2::CcsoParams{.planes = {plane, std::nullopt, std::nullopt}};
         }},
        {"CCSO offset beyond the coded ones",
         [](Sequence&, Context&, Frame& f) {
             nyav2::CcsoPlaneParams plane;
             plane.offset_idx[9] = 1;
             f.ccso = nyav2::CcsoParams{.planes = {plane, std::nullopt, std::nullopt}};
         }},
        {"CCSO chroma plane of a monochrome frame",
         [](Sequence& s, Context&, Frame& f) {
             s.chroma_format = ChromaFormat::Yuv400;
             s.transform_quant_entropy.enable_cctx = false;
             s.partition.enable_sdp = false;
             s.partition.enable_extended_sdp = false;
             f.ccso = nyav2::CcsoParams{.planes = {std::nullopt, nyav2::CcsoPlaneParams{}, std::nullopt}};
         }},
        {"film grain without the sequence flag",
         [](Sequence&, Context&, Frame& f) { f.film_grain = nyav2::FilmGrainConfig{}; }},
        {"film grain model id 8",
         [](Sequence& s, Context&, Frame& f) {
             s.film_grain_params_present = true;
             f.film_grain = nyav2::FilmGrainConfig{.model_id = 8, .grain_seed = 0};
         }},
    });
    for (auto const& [rule, mutate] : mutations) {
        Sequence s = base_sequence;
        Context ctx;
        Frame f = base;
        mutate(s, ctx, f);
        bool const rejected = validate(s).has_value() && !validate(s, ctx, f).has_value();
        CHECK(rejected);
        if (!rejected) {
            std::println(stderr, "validate accepts: {}", rule);
        }
    }
}

// A legal INTER_FRAME at order hint 16 after the default sequence header, between a key frame
// (8) and an inter frame (12) already output and two hidden inter frames (20, 24), all of the
// maximum size, in slots 0 to 3.
void inter_base(Sequence& s, Context& ctx, Frame& f) {
    constexpr std::array<std::pair<FrameType, int32_t>, 4> decoded{{
        {FrameType::Key, 8},
        {FrameType::Inter, 12},
        {FrameType::Inter, 20},
        {FrameType::Inter, 24},
    }};
    for (size_t i = 0; i < decoded.size(); ++i) {
        ReferenceFrame ref;
        ref.counter = static_cast<uint32_t>(i + 1);
        ref.frame_type = decoded[i].first;
        ref.order_hint = decoded[i].second;
        ref.frame_width = s.max_frame_width;
        ref.frame_height = s.max_frame_height;
        ref.immediate_output = ref.order_hint < 16;
        if (ref.frame_type == FrameType::Inter) {
            ref.num_total_refs = 1;
            ref.saved_order_hints[0] = 8;
        }
        ctx.slots[i] = ref;
    }
    f = Frame{};
    f.obu_type = ObuType::RegularTileGroup;
    f.frame_type = FrameType::Inter;
    f.order_hint = 16;
    f.refresh_frame_flags = 1U << 4;
    f.frame_width = s.max_frame_width;
    f.frame_height = s.max_frame_height;
    InterFrameParams inter;
    inter.max_drl_bits = s.inter.max_drl_bits;
    inter.mv_precision = nyav2::MvPrecision::QuarterPel;
    inter.motion_modes = s.inter.enabled_motion_modes;
    inter.opfl_refine = s.inter.opfl_refine;
    f.inter = inter;
}

// The base with TIP_FRAME_AS_REF between 12 and 20.
void tip_as_ref(Sequence& s, Context& ctx, Frame& f) {
    inter_base(s, ctx, f);
    f.inter->use_ref_frame_mvs = true;
    f.inter->tip = nyav2::TipParams{};
}

// A TIP OBU interpolating between 12 and 20, with the quantizer it derives from them, which
// rounds their average up.
void tip_output(Sequence& s, Context& ctx, Frame& f) {
    inter_base(s, ctx, f);
    f.obu_type = ObuType::RegularTip;
    f.allow_screen_content_tools = false;
    f.allow_tcq = false;
    InterFrameParams& inter = *f.inter;
    inter.use_ref_frame_mvs = true;
    inter.tip = nyav2::TipParams{.mode = TipFrameMode::AsOutput};
    inter.opfl_refine = OpflRefine::All;
    inter.mv_precision = nyav2::MvPrecision::OnePel;
    inter.interpolation_filter = InterpolationFilter::EightTap;
    inter.motion_modes = {
        .interintra = false,
        .local_warp = false,
        .delta_warp = false,
        .extend_warp = false,
    };
    ctx.slots[1]->base_q_idx = 100;
    ctx.slots[2]->base_q_idx = 51;
    f.quantization = nyav2::QuantizationParams{};
    f.quantization.base_q_idx = 76; // (100 + 51 + 1) >> 1
}

// BRU on the inter frame at 12, with the current frame at 30 after every reference.
void with_bru(Sequence& s, Context& ctx, Frame& f) {
    s.inter.enable_bru = true;
    inter_base(s, ctx, f);
    ctx.slots[2].reset();
    ctx.slots[3].reset();
    f.order_hint = 30;
    f.refresh_frame_flags = 1U << 1;
    f.inter->bru = nyav2::BruParams{.ref = 0, .inactive = false, .tile_active = {}};
}

// BRU inactive on the inter frame at 12: the header stops after the BRU syntax, so the frame
// holds the defaults of what it skips and the quantizer of its BRU reference.
void bru_inactive(Sequence& s, Context& ctx, Frame& f) {
    with_bru(s, ctx, f);
    InterFrameParams& inter = *f.inter;
    inter.bru->inactive = true;
    inter.opfl_refine = OpflRefine::None;
    inter.mv_precision = nyav2::MvPrecision::OnePel;
    inter.interpolation_filter = InterpolationFilter::EightTap;
    inter.motion_modes = {
        .interintra = false,
        .local_warp = false,
        .delta_warp = false,
        .extend_warp = false,
    };
    f.allow_screen_content_tools = false;
    f.allow_tcq = false;
    std::optional<DerivedReferences> const derived = try_derive(s, ctx, f);
    CHECK(derived.has_value());
    if (derived) {
        f.quantization = derived_quantizer(ctx, f, *derived);
    }
}

// Global motion predicted from the inter frame at 12, whose model for 8 is saved.
void with_global_motion(Sequence& s, Context& ctx, Frame& f) {
    s.inter.enable_global_motion = true;
    inter_base(s, ctx, f);
    f.inter->global_motion =
        nyav2::GlobalMotionParams{.our_ref = 0, .their_ref = 0, .models = {}};
}

// Luma frame filters copied from the inter frame at 12.
void with_temporal_lr(Sequence& s, Context& ctx, Frame& f) {
    inter_base(s, ctx, f);
    nyav2::WienerNsFrameFilters filters;
    filters.classes[0].coeffs[0] = 1;
    ctx.slots[1]->frame_filters[0] = filters;
    f.restoration.types[0] = RestorationType::WienerNonsep;
    f.restoration.luma_unit_shift = 1;
    f.restoration.frame_filters[0] = filters;
    f.restoration.temporal_ref[0] = 0;
}

// Luma CCSO parameters reused from the inter frame at 12.
void with_ccso_reuse(Sequence& s, Context& ctx, Frame& f) {
    inter_base(s, ctx, f);
    nyav2::CcsoPlaneParams const plane;
    ctx.slots[1]->ccso[0] = plane;
    f.ccso = nyav2::CcsoParams{
        .planes = {plane, std::nullopt, std::nullopt},
        .reuse = {nyav2::CcsoReuse{.params = true, .blocks = false, .ref = 0}, {}, {}},
    };
}

// A show existing frame of the frame at 12, with an explicit order hint of 13.
void sef_base(Sequence& s, Context& ctx, nyav2::ShowExistingFrameHeader& sef) {
    Frame f;
    inter_base(s, ctx, f);
    sef.frame_to_show_map_idx = 1;
    sef.order_hint = 13;
}

using InterMutation = void (*)(Sequence&, Context&, Frame&);

// Builders of legal inter frames, each the starting point of mutations below.
constexpr auto inter_variants = std::to_array<std::pair<std::string_view, InterMutation>>({
    {"inter base", inter_base},
    {"TIP as ref", tip_as_ref},
    {"TIP output", tip_output},
    {"BRU", with_bru},
    {"BRU inactive", bru_inactive},
    {"global motion", with_global_motion},
    {"temporal restoration filters", with_temporal_lr},
    {"CCSO reuse", with_ccso_reuse},
});

// Each mutation breaks one rule of an inter frame or its reference state that the spec or AVM
// states; `validate` must reject it, while every variant it starts from is accepted.
void check_inter_validate_rejects() {
    for (auto const& [name, build] : inter_variants) {
        Sequence s;
        Context ctx;
        Frame f;
        build(s, ctx, f);
        auto const valid = validate(s, ctx, f);
        CHECK(valid.has_value());
        if (!valid) {
            std::println(stderr, "validate rejects the {} variant: {}", name, valid.error());
        }
    }
    {
        Sequence s;
        Context ctx;
        nyav2::ShowExistingFrameHeader sef;
        sef_base(s, ctx, sef);
        auto const valid = validate(s, ctx, sef);
        CHECK(valid.has_value());
        if (!valid) {
            std::println(stderr, "validate rejects the show existing frame: {}", valid.error());
        }
    }

    constexpr auto mutations = std::to_array<std::pair<std::string_view, InterMutation>>({
        {"inter frame in a key OBU",
         [](Sequence& s, Context& ctx, Frame& f) {
             inter_base(s, ctx, f);
             f.obu_type = ObuType::ClosedLoopKey;
         }},
        {"switch OBU with obu_tlayer_id 1",
         [](Sequence& s, Context& ctx, Frame& f) {
             inter_base(s, ctx, f);
             s.layers.max_tlayer_id = 1;
             ctx.layers.tlayer_id = 1;
             f.obu_type = ObuType::Switch;
             f.frame_type = FrameType::Switch;
             f.inter->primary_ref_frame = nyav2::primary_ref_none;
             f.inter->ref_frame_idx = std::vector<uint8_t>{0, 1, 2, 3};
         }},
        {"order hint not what get_disp_order_hint gives",
         [](Sequence& s, Context& ctx, Frame& f) {
             inter_base(s, ctx, f);
             f.order_hint += 1U << s.inter.order_hint_bits;
         }},
        {"duplicate slots that disagree",
         [](Sequence& s, Context& ctx, Frame& f) {
             inter_base(s, ctx, f);
             ctx.slots[5] = ctx.slots[1];
             ctx.slots[5]->base_q_idx = 7;
         }},
        {"open loop key refresh holding part of a frame's slots",
         [](Sequence& s, Context& ctx, Frame& f) {
             inter_base(s, ctx, f);
             ctx.slots[5] = ctx.slots[1];
             ctx.olk_refresh = 1U << 5;
         }},
        {"leading frame refreshing an open loop key's slot",
         [](Sequence& s, Context& ctx, Frame& f) {
             inter_base(s, ctx, f);
             ctx.olk_refresh = 1U << 4;
             f.obu_type = ObuType::LeadingTileGroup;
         }},
        {"explicit reference map without the sequence flag",
         [](Sequence& s, Context& ctx, Frame& f) {
             inter_base(s, ctx, f);
             f.inter->ref_frame_idx = std::vector<uint8_t>{1};
         }},
        {"explicit reference to an empty slot",
         [](Sequence& s, Context& ctx, Frame& f) {
             s.inter.explicit_ref_frame_map = true;
             inter_base(s, ctx, f);
             f.inter->ref_frame_idx = std::vector<uint8_t>{1, 6};
         }},
        {"explicit reference on a higher temporal layer",
         [](Sequence& s, Context& ctx, Frame& f) {
             s.inter.explicit_ref_frame_map = true;
             s.layers.max_tlayer_id = 1;
             inter_base(s, ctx, f);
             ctx.slots[1]->tlayer_id = 1;
             f.inter->ref_frame_idx = std::vector<uint8_t>{1};
         }},
        {"explicit reference outside OlkRefresh in an open loop key's unit",
         [](Sequence& s, Context& ctx, Frame& f) {
             s.inter.explicit_ref_frame_map = true;
             inter_base(s, ctx, f);
             ctx.in_olk_temporal_unit = true;
             ctx.olk_refresh = 1U << 0;
             f.inter->ref_frame_idx = std::vector<uint8_t>{1};
         }},
        {"frame less than half an explicit reference's width",
         [](Sequence& s, Context& ctx, Frame& f) {
             s.inter.explicit_ref_frame_map = true;
             inter_base(s, ctx, f);
             f.inter->ref_frame_idx = std::vector<uint8_t>{1};
             f.frame_width = s.max_frame_width / 2 - 8;
         }},
        {"primary_ref_frame beyond NumTotalRefs",
         [](Sequence& s, Context& ctx, Frame& f) {
             inter_base(s, ctx, f);
             f.inter->primary_ref_frame = 5;
         }},
        {"primary_ref_frame naming a restricted reference",
         [](Sequence& s, Context& ctx, Frame& f) {
             inter_base(s, ctx, f);
             ctx.slots[0]->order_hint = nyav2::restricted_order_hint;
             f.inter->primary_ref_frame = 3;
         }},
        {"use_ref_frame_mvs without the sequence tool",
         [](Sequence& s, Context& ctx, Frame& f) {
             s.inter.enable_ref_frame_mvs = false;
             s.inter.reduced_ref_frame_mvs_mode = false;
             s.inter.tip = TipMode::Disabled;
             s.inter.enable_tip_hole_fill = false;
             s.inter.enable_tip_explicit_qp = false;
             s.inter.enable_tip_refinemv = false;
             inter_base(s, ctx, f);
             f.inter->use_ref_frame_mvs = true;
         }},
        {"ProjStep 2 with 64x64 superblocks",
         [](Sequence& s, Context& ctx, Frame& f) {
             s.partition.sb_size = SuperblockSize::Sb64;
             inter_base(s, ctx, f);
             f.inter->use_ref_frame_mvs = true;
             f.inter->tmvp_sample_step = 2;
         }},
        {"TIP without use_ref_frame_mvs",
         [](Sequence& s, Context& ctx, Frame& f) {
             tip_as_ref(s, ctx, f);
             f.inter->use_ref_frame_mvs = false;
         }},
        {"TIP with future references only",
         [](Sequence& s, Context& ctx, Frame& f) {
             tip_as_ref(s, ctx, f);
             ctx.slots[0].reset();
             ctx.slots[1].reset();
         }},
        {"TIP with one reference",
         [](Sequence& s, Context& ctx, Frame& f) {
             tip_as_ref(s, ctx, f);
             ctx.slots[0].reset();
             ctx.slots[2].reset();
             ctx.slots[3].reset();
         }},
        {"TIP between two intra frames",
         [](Sequence& s, Context& ctx, Frame& f) {
             tip_as_ref(s, ctx, f);
             ctx.slots[1]->frame_type = FrameType::IntraOnly;
             ctx.slots[1]->num_total_refs = 0;
             ctx.slots[2]->frame_type = FrameType::Key;
             ctx.slots[2]->num_total_refs = 0;
         }},
        {"TIP from a reference of another size",
         [](Sequence& s, Context& ctx, Frame& f) {
             tip_as_ref(s, ctx, f);
             ctx.slots[2]->frame_width -= 8;
         }},
        {"TIP as ref with a global MV",
         [](Sequence& s, Context& ctx, Frame& f) {
             tip_as_ref(s, ctx, f);
             f.inter->tip->global_mv = {1, 0};
         }},
        {"TIP weight index with equal weights",
         [](Sequence& s, Context& ctx, Frame& f) {
             tip_as_ref(s, ctx, f);
             f.inter->tip->global_wtd_index = 1;
         }},
        {"TIP hole fill without the sequence tool",
         [](Sequence& s, Context& ctx, Frame& f) {
             s.inter.enable_tip_hole_fill = false;
             tip_as_ref(s, ctx, f);
             f.inter->tip->allow_hole_fill = true;
         }},
        {"TIP frame mode in a tile group OBU of a TIP output frame",
         [](Sequence& s, Context& ctx, Frame& f) {
             tip_as_ref(s, ctx, f);
             f.inter->tip->mode = TipFrameMode::AsOutput;
         }},
        {"TIP OBU with TIP as ref",
         [](Sequence& s, Context& ctx, Frame& f) {
             tip_output(s, ctx, f);
             f.inter->tip->mode = TipFrameMode::AsRef;
         }},
        {"TIP OBU without the output tool",
         [](Sequence& s, Context& ctx, Frame& f) {
             s.inter.tip = TipMode::EnabledWithoutOutput;
             tip_output(s, ctx, f);
         }},
        {"TIP output quantizer rounding its references' average down",
         [](Sequence& s, Context& ctx, Frame& f) {
             tip_output(s, ctx, f);
             f.quantization.base_q_idx = 75;
         }},
        {"TIP output with motion modes",
         [](Sequence& s, Context& ctx, Frame& f) {
             tip_output(s, ctx, f);
             f.inter->motion_modes.interintra = true;
         }},
        {"TIP output with segmentation",
         [](Sequence& s, Context& ctx, Frame& f) {
             tip_output(s, ctx, f);
             f.segmentation = nyav2::SegmentationParams{};
         }},
        {"TIP global MV of 16",
         [](Sequence& s, Context& ctx, Frame& f) {
             tip_output(s, ctx, f);
             f.inter->tip->global_mv = {16, 0};
         }},
        {"BRU without the sequence tool",
         [](Sequence& s, Context& ctx, Frame& f) {
             with_bru(s, ctx, f);
             s.inter.enable_bru = false;
         }},
        {"BRU before a reference",
         [](Sequence& s, Context& ctx, Frame& f) {
             with_bru(s, ctx, f);
             ctx.slots[2] = ReferenceFrame{};
             ctx.slots[2]->counter = 9;
             ctx.slots[2]->frame_type = FrameType::Inter;
             ctx.slots[2]->order_hint = 40;
             ctx.slots[2]->immediate_output = false;
         }},
        {"BRU frame not refreshing its reference's slot",
         [](Sequence& s, Context& ctx, Frame& f) {
             with_bru(s, ctx, f);
             f.refresh_frame_flags = 1U << 4;
         }},
        {"BRU frame not output",
         [](Sequence& s, Context& ctx, Frame& f) {
             with_bru(s, ctx, f);
             f.immediate_output = false;
         }},
        {"BRU on a frame another reference also holds",
         [](Sequence& s, Context& ctx, Frame& f) {
             s.inter.explicit_ref_frame_map = true;
             with_bru(s, ctx, f);
             ctx.slots[5] = ctx.slots[1];
             f.inter->ref_frame_idx = std::vector<uint8_t>{1, 5};
         }},
        {"BRU of another size",
         [](Sequence& s, Context& ctx, Frame& f) {
             with_bru(s, ctx, f);
             ctx.slots[1]->frame_height -= 8;
         }},
        {"BRU inactive with tile_active flags",
         [](Sequence& s, Context& ctx, Frame& f) {
             bru_inactive(s, ctx, f);
             f.inter->bru->tile_active = {true, false};
         }},
        {"BRU inactive with interintra",
         [](Sequence& s, Context& ctx, Frame& f) {
             bru_inactive(s, ctx, f);
             f.inter->motion_modes.interintra = true;
         }},
        {"BRU inactive with CDEF",
         [](Sequence& s, Context& ctx, Frame& f) {
             bru_inactive(s, ctx, f);
             f.cdef = nyav2::CdefParams{};
         }},
        {"BRU inactive quantizer not its reference's",
         [](Sequence& s, Context& ctx, Frame& f) {
             bru_inactive(s, ctx, f);
             f.quantization.base_q_idx += 1;
         }},
        {"opfl_refine_type not the sequence's",
         [](Sequence& s, Context& ctx, Frame& f) {
             inter_base(s, ctx, f);
             f.inter->opfl_refine = OpflRefine::All;
         }},
        {"max_drl_bits without allow_frame_max_drl_bits",
         [](Sequence& s, Context& ctx, Frame& f) {
             inter_base(s, ctx, f);
             f.inter->max_drl_bits = 3;
         }},
        {"one pel MVs without force_integer_mv",
         [](Sequence& s, Context& ctx, Frame& f) {
             inter_base(s, ctx, f);
             f.inter->mv_precision = nyav2::MvPrecision::OnePel;
         }},
        {"motion modes differing without frame_motion_modes_present",
         [](Sequence& s, Context& ctx, Frame& f) {
             inter_base(s, ctx, f);
             f.inter->motion_modes.local_warp = false;
         }},
        {"skip mode in a switch frame",
         [](Sequence& s, Context& ctx, Frame& f) {
             inter_base(s, ctx, f);
             f.obu_type = ObuType::Switch;
             f.frame_type = FrameType::Switch;
             f.refresh_frame_flags = 0xFF;
             f.inter->primary_ref_frame = nyav2::primary_ref_none;
             f.inter->ref_frame_idx = std::vector<uint8_t>{0, 1, 2, 3};
             f.inter->skip_mode_present = true;
         }},
        {"BAWP without the sequence tool",
         [](Sequence& s, Context& ctx, Frame& f) {
             s.inter.enable_bawp = false;
             inter_base(s, ctx, f);
             f.inter->allow_bawp = true;
         }},
        {"WARPMV without delta warp",
         [](Sequence& s, Context& ctx, Frame& f) {
             s.inter.enabled_motion_modes.delta_warp = false;
             s.inter.enable_six_param_warp_delta = false;
             inter_base(s, ctx, f);
             f.inter->allow_warpmv_mode = true;
         }},
        {"global motion without the sequence tool",
         [](Sequence& s, Context& ctx, Frame& f) {
             with_global_motion(s, ctx, f);
             s.inter.enable_global_motion = false;
         }},
        {"global motion predicted from a restricted reference",
         [](Sequence& s, Context& ctx, Frame& f) {
             with_global_motion(s, ctx, f);
             ctx.slots[1]->order_hint = nyav2::restricted_order_hint;
             f.inter->global_motion->our_ref = 3;
         }},
        {"global motion from a restricted saved reference",
         [](Sequence& s, Context& ctx, Frame& f) {
             with_global_motion(s, ctx, f);
             for (auto& slot : ctx.slots) {
                 if (slot && slot->frame_type == FrameType::Inter) {
                     slot->saved_order_hints[0] = nyav2::restricted_order_hint;
                 }
             }
         }},
        {"their_ref beyond RefNumTotalRefs",
         [](Sequence& s, Context& ctx, Frame& f) {
             with_global_motion(s, ctx, f);
             f.inter->global_motion->their_ref = 1;
         }},
        {"global motion parameter off its grid",
         [](Sequence& s, Context& ctx, Frame& f) {
             with_global_motion(s, ctx, f);
             auto& model = f.inter->global_motion->models[1];
             model.type = GlobalMotionType::Affine;
             model.params[0] = 1;
         }},
        {"segmentation update_map 0 without a primary reference",
         [](Sequence& s, Context& ctx, Frame& f) {
             inter_base(s, ctx, f);
             f.inter->primary_ref_frame = nyav2::primary_ref_none;
             f.segmentation = nyav2::SegmentationParams{};
             f.segmentation->update_map = false;
         }},
        {"segmentation temporal update without update_map",
         [](Sequence& s, Context& ctx, Frame& f) {
             inter_base(s, ctx, f);
             f.segmentation = nyav2::SegmentationParams{};
             f.segmentation->update_map = false;
             f.segmentation->temporal_update = true;
         }},
        {"temporal restoration filters from a restricted reference",
         [](Sequence& s, Context& ctx, Frame& f) {
             with_temporal_lr(s, ctx, f);
             ctx.slots[1]->order_hint = nyav2::restricted_order_hint;
             f.restoration.temporal_ref[0] = 3;
         }},
        {"temporal restoration filters from a reference without them",
         [](Sequence& s, Context& ctx, Frame& f) {
             with_temporal_lr(s, ctx, f);
             ctx.slots[1]->frame_filters[0].reset();
         }},
        {"temporal restoration filters differing from the reference's",
         [](Sequence& s, Context& ctx, Frame& f) {
             with_temporal_lr(s, ctx, f);
             f.restoration.frame_filters[0]->classes[0].coeffs[0] = 2;
         }},
        {"CCSO reuse from a reference without CCSO",
         [](Sequence& s, Context& ctx, Frame& f) {
             with_ccso_reuse(s, ctx, f);
             ctx.slots[1]->ccso[0].reset();
         }},
        {"CCSO reuse from a restricted reference",
         [](Sequence& s, Context& ctx, Frame& f) {
             with_ccso_reuse(s, ctx, f);
             ctx.slots[1]->order_hint = nyav2::restricted_order_hint;
             f.ccso->reuse[0].ref = 3;
         }},
        {"CCSO block reuse with other CCSO block sizes",
         [](Sequence& s, Context& ctx, Frame& f) {
             with_ccso_reuse(s, ctx, f);
             ctx.slots[1]->ccso_luma_size_log2 = 7;
             f.ccso->reuse[0].blocks = true;
         }},
        {"CCSO reuse in a switch frame",
         [](Sequence& s, Context& ctx, Frame& f) {
             with_ccso_reuse(s, ctx, f);
             f.obu_type = ObuType::Switch;
             f.frame_type = FrameType::Switch;
             f.refresh_frame_flags = 0xFF;
             f.inter->primary_ref_frame = nyav2::primary_ref_none;
             f.inter->ref_frame_idx = std::vector<uint8_t>{0, 1, 2, 3};
         }},
    });
    for (auto const& [rule, mutate] : mutations) {
        Sequence s;
        Context ctx;
        Frame f;
        mutate(s, ctx, f);
        bool const rejected = validate(s).has_value() && !validate(s, ctx, f).has_value();
        CHECK(rejected);
        if (!rejected) {
            std::println(stderr, "validate accepts: {}", rule);
        }
    }

    using SefMutation = void (*)(Sequence&, Context&, nyav2::ShowExistingFrameHeader&);
    constexpr auto sef_mutations = std::to_array<std::pair<std::string_view, SefMutation>>({
        {"show existing frame of an empty slot",
         [](Sequence&, Context&, nyav2::ShowExistingFrameHeader& sef) {
             sef.frame_to_show_map_idx = 6;
         }},
        {"show existing frame of a restricted frame",
         [](Sequence&, Context& ctx, nyav2::ShowExistingFrameHeader&) {
             ctx.slots[1]->order_hint = nyav2::restricted_order_hint;
         }},
        {"derived show existing frame of an output frame",
         [](Sequence&, Context&, nyav2::ShowExistingFrameHeader& sef) {
             sef.order_hint.reset();
         }},
        {"derived show existing frame shown before",
         [](Sequence&, Context& ctx, nyav2::ShowExistingFrameHeader& sef) {
             sef.frame_to_show_map_idx = 2;
             ctx.slots[2]->shown = true;
             sef.order_hint.reset();
         }},
        {"show existing frame order hint not what get_disp_order_hint gives",
         [](Sequence& s, Context&, nyav2::ShowExistingFrameHeader& sef) {
             *sef.order_hint += 1U << s.inter.order_hint_bits;
         }},
        {"show existing frame in a tile group OBU",
         [](Sequence&, Context&, nyav2::ShowExistingFrameHeader& sef) {
             sef.obu_type = ObuType::RegularTileGroup;
         }},
    });
    for (auto const& [rule, mutate] : sef_mutations) {
        Sequence s;
        Context ctx;
        nyav2::ShowExistingFrameHeader sef;
        sef_base(s, ctx, sef);
        mutate(s, ctx, sef);
        bool const rejected = !validate(s, ctx, sef).has_value();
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
    CHECK(validate(s, Context{}, base).has_value());
    CHECK(decodes_back(s, Context{}, base));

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
        bool const rejected = !validate(s, Context{}, f).has_value();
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
            filters.classes[0].coeffs = predicted_frame_filter(filters, FilterSources{}, 1 + m);
            if (!merged) {
                filters.classes[0].coeffs[0] =
                    narrow<int16_t>(filters.classes[0].coeffs[0] == 0 ? 1 : 0);
            }
            f.restoration.frame_filters[0] = filters;
            auto const valid = validate(s, Context{}, f);
            CHECK(valid.has_value());
            if (!valid) {
                std::println(stderr, "PC Wiener prediction {}: {}", m, valid.error());
                return;
            }
            CHECK(decodes_back(s, Context{}, f));
        }
    }
}

int main() {
    check_pc_wiener_predictions();
    check_random_headers();
    check_obu();
    check_validate_rejects();
    check_inter_validate_rejects();
    check_single_picture_rejects();
    return check_result();
}
