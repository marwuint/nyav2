#include "Bitstream/sequence_header.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <print>
#include <random>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

extern "C" {
#include "av2/common/obu_util.h"
#include "av2/decoder/decoder.h"
#include "av2/decoder/obu.h"
#include "avm_mem/avm_mem.h"

// av2/encoder/bitstream.h, which cannot be included next to the decoder headers.
uint32_t av2_write_sequence_header_obu(SequenceHeader const* seq_params, uint8_t* dst);
}

namespace {

using nyav2::BitDepth;
using nyav2::CdefOnSkipTxfm;
using nyav2::CdfAveraging;
using nyav2::ChromaFormat;
using nyav2::DrlReorder;
using nyav2::InterTools;
using nyav2::MaxPbAspectRatio;
using nyav2::OpflRefine;
using nyav2::Profile;
using nyav2::SeqForce;
using nyav2::SuperblockSize;
using nyav2::TcqMode;
using nyav2::TipMode;

using Header = nyav2::SequenceHeader;

constexpr nyav2::MotionModes no_motion_modes{
    .interintra = false,
    .local_warp = false,
    .delta_warp = false,
    .extend_warp = false,
};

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

bool is_monochrome(Header const& h) {
    return h.chroma_format == ChromaFormat::Yuv400;
}

// --- Random legal headers, built from the rules of AV2 spec 5.4 and 6.4 ------------------------

// Table A.1 and Table A.3.
bool profile_allows(Profile const profile, ChromaFormat const format, int const mlayer_count) {
    bool const basic = format == ChromaFormat::Yuv400 || format == ChromaFormat::Yuv420;
    switch (profile) {
    case Profile::Main420Ip0:
        return basic && mlayer_count <= 1;
    case Profile::Main420Ip1:
        return basic && mlayer_count <= 2;
    case Profile::Main420Ip2:
        return basic && mlayer_count <= 3;
    case Profile::Main422Ip1:
        return (basic || format == ChromaFormat::Yuv422) && mlayer_count <= 2;
    case Profile::Main444Ip1:
        return (basic || format == ChromaFormat::Yuv444) && mlayer_count <= 2;
    case Profile::Configurable:
        return true;
    }
    return false;
}

void random_layer_dependencies(Random& r, nyav2::LayerConfig& layers) {
    size_t const max_m = layers.max_mlayer_id;
    size_t const max_t = layers.max_tlayer_id;
    if (max_m > 0 && r.coin()) {
        nyav2::MlayerDependencyMap map{};
        for (size_t curr = 0; curr <= max_m; ++curr) {
            for (size_t ref = 0; ref <= curr; ++ref) {
                map[curr][ref] = curr == 0 || r.coin();
            }
        }
        layers.mlayer_dependency = map;
    }
    if (max_t > 0 && r.coin()) {
        nyav2::TlayerDependency dependency;
        dependency.per_mlayer = max_m > 0 && r.coin();
        for (size_t m = 0; m <= max_m; ++m) {
            for (size_t curr = 0; curr <= max_t; ++curr) {
                for (size_t ref = 0; ref <= curr; ++ref) {
                    bool const signaled = curr > 0 && (m == 0 || dependency.per_mlayer);
                    bool const copied = curr > 0 && !signaled;
                    dependency.map[m][curr][ref] = signaled ? r.coin()
                                                   : copied ? dependency.map[0][curr][ref]
                                                            : true;
                }
            }
        }
        layers.tlayer_dependency = dependency;
    }
}

void random_layers(Random& r, Header& h) {
    if (h.single_picture_header) {
        h.layers = nyav2::LayerConfig{
            .lcr_id = 0,
            .still_picture = true,
            .max_tlayer_id = 0,
            .max_mlayer_id = 0,
            .max_mlayer_count = 1,
            .monotonic_output_order = true,
            .mlayer_dependency = std::nullopt,
            .tlayer_dependency = std::nullopt,
        };
        return;
    }
    nyav2::LayerConfig& layers = h.layers;
    layers.lcr_id = static_cast<uint8_t>(r.range(0, 7));
    layers.still_picture = r.coin();
    layers.max_tlayer_id = static_cast<uint8_t>(r.one_in(3) ? 0 : r.range(0, 3));
    layers.max_mlayer_id = static_cast<uint8_t>(r.one_in(3) ? 0 : r.range(0, 7));
    layers.max_mlayer_count = static_cast<uint8_t>(r.range(1, layers.max_mlayer_id + 1));
    layers.monotonic_output_order = r.coin();
    random_layer_dependencies(r, layers);
}

uint32_t random_uvlc(Random& r) {
    constexpr std::array<uint32_t, 6> edges{0, 1, 2, 65535, 0x7FFFFFFF, UINT32_MAX - 1};
    return r.coin() ? r.pick<uint32_t>(edges) : r.u32() >> r.range(0, 31);
}

void random_general(Random& r, Header& h) {
    h.seq_header_id = static_cast<uint8_t>(r.range(0, 15));
    h.single_picture_header = r.one_in(4);
    constexpr std::array formats{
        ChromaFormat::Yuv400,
        ChromaFormat::Yuv420,
        ChromaFormat::Yuv422,
        ChromaFormat::Yuv444,
    };
    h.chroma_format = r.pick<ChromaFormat>(formats);
    h.bit_depth = r.coin() ? BitDepth::Eight : BitDepth::Ten;
    random_layers(r, h);

    constexpr std::array profiles{
        Profile::Main420Ip0,
        Profile::Main420Ip1,
        Profile::Main420Ip2,
        Profile::Main422Ip1,
        Profile::Main444Ip1,
        Profile::Configurable,
    };
    do {
        h.profile = r.pick<Profile>(profiles);
    } while (!profile_allows(h.profile, h.chroma_format, h.layers.max_mlayer_count));
    h.level_idx =
        static_cast<uint8_t>(r.one_in(8) ? nyav2::max_parameters_level : r.range(0, 21));
    bool const tier_signaled = h.level_idx > 3 && !h.single_picture_header;
    h.tier = tier_signaled && r.coin() ? nyav2::Tier::High : nyav2::Tier::Main;

    h.frame_width_bits = static_cast<uint8_t>(r.range(1, 16));
    h.frame_height_bits = static_cast<uint8_t>(r.range(1, 16));
    uint32_t const width_limit = 1U << h.frame_width_bits;
    uint32_t const height_limit = 1U << h.frame_height_bits;
    h.max_frame_width = r.one_in(4) ? width_limit : 1 + (r.u32() % width_limit);
    h.max_frame_height = r.one_in(4) ? height_limit : 1 + (r.u32() % height_limit);
    if (r.coin()) {
        auto const offset = [&](uint32_t const size) {
            return r.one_in(4) ? size - 1 : r.u32() % size;
        };
        h.cropping_window = nyav2::CroppingWindow{
            .left = offset(h.max_frame_width),
            .right = offset(h.max_frame_width),
            .top = offset(h.max_frame_height),
            .bottom = offset(h.max_frame_height),
        };
    }
    if (!h.single_picture_header && r.coin()) {
        h.initial_display_delay_minus_1 = static_cast<uint8_t>(r.range(0, 15));
    }
    if (!h.single_picture_header && r.coin()) {
        nyav2::DecoderModelInfo info{
            .num_units_in_decoding_tick = r.coin() ? UINT32_MAX : 1 + (r.u32() >> 1),
            .seq_decoder_model = std::nullopt,
        };
        if (r.coin()) {
            info.seq_decoder_model = nyav2::SeqDecoderModel{
                .decoder_buffer_delay = random_uvlc(r),
                .encoder_buffer_delay = random_uvlc(r),
                .low_delay_mode = r.coin(),
            };
        }
        h.decoder_model_info = info;
    }
}

void random_partition_segment_intra(Random& r, Header& h) {
    constexpr std::array sb_sizes{
        SuperblockSize::Sb64,
        SuperblockSize::Sb128,
        SuperblockSize::Sb256
    };
    constexpr std::array ratios{
        MaxPbAspectRatio::Two,
        MaxPbAspectRatio::Four,
        MaxPbAspectRatio::Eight
    };
    nyav2::PartitionTools& partition = h.partition;
    partition.sb_size = r.pick<SuperblockSize>(sb_sizes);
    partition.enable_sdp = !is_monochrome(h) && r.coin();
    partition.enable_extended_sdp = partition.enable_sdp && !h.single_picture_header && r.coin();
    partition.enable_ext_partitions = r.coin();
    partition.enable_uneven_4way_partitions = partition.enable_ext_partitions && r.coin();
    partition.max_pb_aspect_ratio = r.pick<MaxPbAspectRatio>(ratios);

    h.segment.enable_ext_seg = r.coin();
    if (r.coin()) {
        nyav2::SegmentationInfo info{.allow_seg_info_change = r.coin()};
        int const count = h.segment.enable_ext_seg ? 16 : 8;
        bool const flags = r.coin();
        for (int i = 0; i < count; ++i) {
            nyav2::SegmentFeatures& features = info.segments[static_cast<size_t>(i)];
            if (r.one_in(3)) {
                constexpr std::array<int16_t, 5> edges{-351, -1, 0, 1, 351};
                features.alt_q =
                    r.coin() ? r.pick<int16_t>(edges) : static_cast<int16_t>(r.range(-351, 351));
            }
            features.skip = flags && r.one_in(3);
            features.global_mv = flags && r.one_in(3);
        }
        h.segment.seg_info = info;
    }

    nyav2::IntraTools& intra = h.intra;
    intra.enable_dip = r.coin();
    intra.enable_intra_edge_filter = r.coin();
    intra.enable_mrls = r.coin();
    intra.enable_cfl_intra = r.coin();
    intra.cfl_ds_filter_index = static_cast<uint8_t>(is_monochrome(h) ? 0 : r.range(0, 3));
    intra.enable_mhccp = r.coin();
    intra.enable_ibp = r.coin();
}

// AV2 spec 5.4.6 with a single picture header, plus the values AVM asserts for the rest.
InterTools single_picture_inter(InterTools const& signaled) {
    InterTools t;
    t.enabled_motion_modes = no_motion_modes;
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
    t.tip = TipMode::Disabled;
    t.enable_tip_hole_fill = false;
    t.enable_mv_traj = false;
    t.enable_bawp = signaled.enable_bawp;
    t.enable_cwp = false;
    t.enable_imp_msk_bld = false;
    t.enable_df_sub_pu = false;
    t.enable_tip_explicit_qp = false;
    t.opfl_refine = OpflRefine::None;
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

void random_inter(Random& r, Header& h) {
    constexpr std::array reorders{
        DrlReorder::Disabled,
        DrlReorder::Constrained,
        DrlReorder::Always
    };
    constexpr std::array tips{TipMode::Disabled, TipMode::Enabled, TipMode::EnabledWithoutOutput};
    constexpr std::array
        opfls{OpflRefine::None, OpflRefine::Switchable, OpflRefine::All, OpflRefine::Auto};
    InterTools& t = h.inter;
    t.enabled_motion_modes = {
        .interintra = r.coin(),
        .local_warp = r.coin(),
        .delta_warp = r.coin(),
        .extend_warp = r.coin(),
    };
    bool const any_mode = t.enabled_motion_modes.any();
    t.frame_motion_modes_present = any_mode && r.coin();
    t.enable_six_param_warp_delta = t.enabled_motion_modes.delta_warp && r.coin();
    t.enable_masked_compound = r.coin();
    t.enable_ref_frame_mvs = r.coin();
    t.reduced_ref_frame_mvs_mode = t.enable_ref_frame_mvs && r.coin();
    t.order_hint_bits = static_cast<uint8_t>(r.range(1, 16));
    t.enable_refmvbank = r.coin();
    t.drl_reorder = r.pick<DrlReorder>(reorders);
    t.explicit_ref_frame_map = r.coin();
    t.num_ref_frames = static_cast<uint8_t>(r.one_in(3) ? 8 : r.range(1, 16));
    t.long_term_frame_id_bits = static_cast<uint8_t>(r.range(0, 7));
    t.max_drl_bits = static_cast<uint8_t>(r.range(1, 5));
    t.allow_frame_max_drl_bits = r.coin();
    t.max_bvp_drl_bits = static_cast<uint8_t>(r.range(1, 3));
    t.allow_frame_max_bvp_drl_bits = r.coin();
    t.num_same_ref_compound = static_cast<uint8_t>(r.range(0, 3));
    t.tip = r.pick<TipMode>(tips);
    t.enable_tip_hole_fill = t.tip != TipMode::Disabled && r.coin();
    t.enable_mv_traj = r.coin();
    t.enable_bawp = r.coin();
    t.enable_cwp = r.coin();
    t.enable_imp_msk_bld = r.coin();
    t.enable_df_sub_pu = r.coin();
    t.enable_tip_explicit_qp = t.tip == TipMode::Enabled && t.enable_df_sub_pu && r.coin();
    t.opfl_refine = r.pick<OpflRefine>(opfls);
    t.enable_refinemv = r.coin();
    bool const refinement = t.opfl_refine != OpflRefine::None || t.enable_refinemv;
    t.enable_tip_refinemv = t.tip != TipMode::Disabled && refinement && r.coin();
    t.enable_bru = r.coin();
    t.enable_adaptive_mvd = r.coin();
    t.enable_mvd_sign_derive = r.coin();
    t.enable_flex_mvres = r.coin();
    t.enable_global_motion = r.coin();
    t.enable_short_refresh_frame_flags = r.coin();
    if (h.single_picture_header) {
        t = single_picture_inter(t);
    }

    constexpr std::array forces{SeqForce::Off, SeqForce::On, SeqForce::PerFrame};
    h.screen_content.screen_content_tools =
        h.single_picture_header ? SeqForce::PerFrame : r.pick<SeqForce>(forces);
    bool const choose_imv =
        h.single_picture_header || h.screen_content.screen_content_tools == SeqForce::Off;
    h.screen_content.integer_mv = choose_imv ? SeqForce::PerFrame : r.pick<SeqForce>(forces);
}

int8_t random_delta_q(Random& r) {
    constexpr std::array<int8_t, 4> edges{-23, -1, 0, 8};
    return r.coin() ? r.pick<int8_t>(edges) : static_cast<int8_t>(r.range(-23, 8));
}

void random_transform_quant_entropy(Random& r, Header& h) {
    bool const mono = is_monochrome(h);
    bool const sph = h.single_picture_header;
    nyav2::TransformQuantEntropyTools& t = h.transform_quant_entropy;
    t.enable_fsc = r.coin();
    t.enable_idtx_intra = t.enable_fsc || r.coin();
    t.enable_intra_ist = r.coin();
    t.enable_inter_ist = r.coin();
    t.enable_chroma_dctonly = !mono && r.coin();
    t.enable_inter_ddt = !sph && r.coin();
    t.reduced_tx_part_set = r.coin();
    t.enable_cctx = !mono && r.coin();
    constexpr std::array tcqs{TcqMode::Disabled, TcqMode::Enabled, TcqMode::PerFrame};
    t.tcq = r.pick<TcqMode>(std::span{tcqs}.first(sph ? 2 : 3));
    t.enable_parity_hiding = t.tcq != TcqMode::Enabled && r.coin();
    constexpr std::array averagings{CdfAveraging::Off, CdfAveraging::Frames, CdfAveraging::Tiles};
    t.cdf_averaging = sph ? CdfAveraging::Tiles : r.pick<CdfAveraging>(averagings);
    t.separate_uv_delta_q = !mono && r.coin();
    t.equal_ac_dc_q = r.coin();
    t.base_y_dc_delta_q = t.equal_ac_dc_q ? int8_t{0} : random_delta_q(r);
    t.y_dc_delta_q_enabled = !t.equal_ac_dc_q && r.coin();
    t.base_uv_ac_delta_q = mono ? int8_t{0} : random_delta_q(r);
    t.uv_ac_delta_q_enabled = !mono && r.coin();
    t.base_uv_dc_delta_q = mono              ? int8_t{0}
                           : t.equal_ac_dc_q ? t.base_uv_ac_delta_q
                                             : random_delta_q(r);
    t.uv_dc_delta_q_enabled = !mono && !t.equal_ac_dc_q && r.coin();
}

void random_filter(Random& r, Header& h) {
    nyav2::FilterTools& f = h.filter;
    f.disable_loopfilters_across_tiles = r.coin();
    f.enable_cdef = r.coin();
    f.enable_gdf = r.coin();
    f.gdf_unit_matches_sb_size =
        f.enable_gdf && h.partition.sb_size == SuperblockSize::Sb64 && r.coin();
    f.restoration = std::nullopt;
    if (r.coin()) {
        f.restoration = nyav2::LoopRestorationTools{
            .disable_pc_wiener = r.coin(),
            .disable_wiener_nonsep = r.coin(),
            .disable_chroma_wiener_nonsep = r.coin(),
        };
    }
    f.enable_ccso = r.coin();
    f.ccso_unit_matches_sb_size = f.enable_ccso && r.coin();
    constexpr std::array skips{
        CdefOnSkipTxfm::Disabled,
        CdefOnSkipTxfm::AlwaysOn,
        CdefOnSkipTxfm::Adaptive
    };
    f.cdef_on_skip_txfm =
        h.single_picture_header ? CdefOnSkipTxfm::Adaptive : r.pick<CdefOnSkipTxfm>(skips);
    f.df_par_bits = static_cast<uint8_t>(r.range(2, 5));
    h.film_grain_params_present = r.coin();
}

Header random_header(Random& r) {
    Header h;
    random_general(r, h);
    random_partition_segment_intra(r, h);
    random_inter(r, h);
    random_transform_quant_entropy(r, h);
    random_filter(r, h);
    return h;
}

// --- AVM's SequenceHeader from ours -----------------------------------------------------------

void fill_avm_layers(Header const& h, ::SequenceHeader& a) {
    nyav2::LayerConfig const& layers = h.layers;
    a.seq_lcr_id = layers.lcr_id;
    a.still_picture = layers.still_picture ? 1 : 0;
    a.max_tlayer_id = layers.max_tlayer_id;
    a.max_mlayer_id = layers.max_mlayer_id;
    a.seq_max_mlayer_cnt = layers.max_mlayer_count;
    a.monotonic_output_order_flag = layers.monotonic_output_order ? 1 : 0;
    a.mlayer_dependency_present_flag = layers.mlayer_dependency ? 1 : 0;
    if (layers.mlayer_dependency) {
        for (size_t curr = 0; curr < 8; ++curr) {
            for (size_t ref = 0; ref < 8; ++ref) {
                a.mlayer_dependency_map[curr][ref] = (*layers.mlayer_dependency)[curr][ref] ? 1 : 0;
            }
        }
    }
    a.tlayer_dependency_present_flag = layers.tlayer_dependency ? 1 : 0;
    if (layers.tlayer_dependency) {
        a.multi_tlayer_dependency_map_present_flag = layers.tlayer_dependency->per_mlayer ? 1 : 0;
        for (size_t m = 0; m < 8; ++m) {
            for (size_t curr = 0; curr < 4; ++curr) {
                for (size_t ref = 0; ref < 4; ++ref) {
                    a.tlayer_dependency_map[m][curr][ref] =
                        layers.tlayer_dependency->map[m][curr][ref] ? 1 : 0;
                }
            }
        }
    }
}

void fill_avm_general(Header const& h, ::SequenceHeader& a) {
    a.seq_header_id = h.seq_header_id;
    a.seq_profile_idc = static_cast<BITSTREAM_PROFILE>(h.profile);
    a.single_picture_header_flag = h.single_picture_header ? 1 : 0;
    a.seq_max_level_idx = static_cast<AV2_LEVEL>(h.level_idx);
    a.seq_tier = h.tier == nyav2::Tier::High ? 1 : 0;
    a.monochrome = is_monochrome(h) ? 1 : 0;
    a.subsampling_x = h.chroma_format == ChromaFormat::Yuv444 ? 0 : 1;
    a.subsampling_y =
        h.chroma_format == ChromaFormat::Yuv444 || h.chroma_format == ChromaFormat::Yuv422 ? 0 : 1;
    a.bit_depth = h.bit_depth == BitDepth::Eight ? AVM_BITS_8 : AVM_BITS_10;
    fill_avm_layers(h, a);
    a.num_bits_width = h.frame_width_bits;
    a.num_bits_height = h.frame_height_bits;
    a.max_frame_width = static_cast<int>(h.max_frame_width);
    a.max_frame_height = static_cast<int>(h.max_frame_height);
    a.conf.conf_win_enabled_flag = h.cropping_window.has_value();
    if (h.cropping_window) {
        a.conf.conf_win_left_offset = static_cast<int>(h.cropping_window->left);
        a.conf.conf_win_right_offset = static_cast<int>(h.cropping_window->right);
        a.conf.conf_win_top_offset = static_cast<int>(h.cropping_window->top);
        a.conf.conf_win_bottom_offset = static_cast<int>(h.cropping_window->bottom);
    }
    a.seq_max_display_model_info_present_flag = h.initial_display_delay_minus_1 ? 1 : 0;
    a.seq_max_initial_display_delay_minus_1 = h.initial_display_delay_minus_1.value_or(0);
    a.decoder_model_info_present_flag = h.decoder_model_info ? 1 : 0;
    if (h.decoder_model_info) {
        a.decoder_model_info.num_units_in_decoding_tick =
            h.decoder_model_info->num_units_in_decoding_tick;
        auto const& model = h.decoder_model_info->seq_decoder_model;
        a.seq_max_decoder_model_present_flag = model ? 1 : 0;
        if (model) {
            // AVM keeps the uvlc values in int; the bits round-trip through the conversion.
            a.seq_max_decoder_buffer_delay = static_cast<int>(model->decoder_buffer_delay);
            a.seq_max_encoder_buffer_delay = static_cast<int>(model->encoder_buffer_delay);
            a.seq_max_low_delay_mode_flag = model->low_delay_mode ? 1 : 0;
        }
    }
}

void fill_avm_partition_segment_intra(Header const& h, ::SequenceHeader& a) {
    switch (h.partition.sb_size) {
    case SuperblockSize::Sb64:
        a.sb_size = BLOCK_64X64;
        break;
    case SuperblockSize::Sb128:
        a.sb_size = BLOCK_128X128;
        break;
    case SuperblockSize::Sb256:
        a.sb_size = BLOCK_256X256;
        break;
    }
    a.mib_size_log2 = 4 + static_cast<int>(h.partition.sb_size);
    a.mib_size = 1 << a.mib_size_log2;
    a.enable_sdp = h.partition.enable_sdp ? 1 : 0;
    a.enable_extended_sdp = h.partition.enable_extended_sdp ? 1 : 0;
    a.enable_ext_partitions = h.partition.enable_ext_partitions ? 1 : 0;
    a.enable_uneven_4way_partitions = h.partition.enable_uneven_4way_partitions ? 1 : 0;
    a.max_pb_aspect_ratio_log2_m1 = static_cast<uint8_t>(h.partition.max_pb_aspect_ratio);

    a.enable_ext_seg = h.segment.enable_ext_seg ? 1 : 0;
    a.seq_seg_info_present_flag = h.segment.seg_info ? 1 : 0;
    a.seg_params.enable_ext_seg = a.enable_ext_seg;
    if (h.segment.seg_info) {
        a.seg_params.allow_seg_info_change = h.segment.seg_info->allow_seg_info_change ? 1 : 0;
        for (size_t i = 0; i < 16; ++i) {
            nyav2::SegmentFeatures const& features = h.segment.seg_info->segments[i];
            unsigned mask = 0;
            if (features.alt_q) {
                mask |= 1U << SEG_LVL_ALT_Q;
                a.seg_params.feature_data[i][SEG_LVL_ALT_Q] = *features.alt_q;
            }
            mask |= features.skip ? 1U << SEG_LVL_SKIP : 0U;
            mask |= features.global_mv ? 1U << SEG_LVL_GLOBALMV : 0U;
            a.seg_params.feature_mask[i] = mask;
        }
    }

    a.enable_intra_dip = h.intra.enable_dip ? 1 : 0;
    a.enable_intra_edge_filter = h.intra.enable_intra_edge_filter ? 1 : 0;
    a.enable_mrls = h.intra.enable_mrls ? 1 : 0;
    a.enable_cfl_intra = h.intra.enable_cfl_intra ? 1 : 0;
    a.cfl_ds_filter_index = h.intra.cfl_ds_filter_index;
    a.enable_mhccp = h.intra.enable_mhccp ? 1 : 0;
    a.enable_ibp = h.intra.enable_ibp ? 1 : 0;
}

void fill_avm_inter(Header const& h, ::SequenceHeader& a) {
    InterTools const& t = h.inter;
    a.seq_enabled_motion_modes = (1 << SIMPLE_TRANSLATION)
                                 | (t.enabled_motion_modes.interintra ? 1 << INTERINTRA : 0)
                                 | (t.enabled_motion_modes.local_warp ? 1 << WARP_CAUSAL : 0)
                                 | (t.enabled_motion_modes.delta_warp ? 1 << WARP_DELTA : 0)
                                 | (t.enabled_motion_modes.extend_warp ? 1 << WARP_EXTEND : 0);
    a.seq_frame_motion_modes_present_flag = t.frame_motion_modes_present ? 1 : 0;
    a.enable_six_param_warp_delta = t.enable_six_param_warp_delta ? 1 : 0;
    a.enable_masked_compound = t.enable_masked_compound ? 1 : 0;
    a.order_hint_info.enable_ref_frame_mvs = t.enable_ref_frame_mvs ? 1 : 0;
    a.order_hint_info.reduced_ref_frame_mvs_mode = t.reduced_ref_frame_mvs_mode ? 1 : 0;
    a.order_hint_info.order_hint_bits_minus_1 = std::max(0, t.order_hint_bits - 1);
    a.enable_refmvbank = t.enable_refmvbank ? 1 : 0;
    a.enable_drl_reorder = t.drl_reorder == DrlReorder::Disabled      ? DRL_REORDER_DISABLED
                           : t.drl_reorder == DrlReorder::Constrained ? DRL_REORDER_CONSTRAINT
                                                                      : DRL_REORDER_ALWAYS;
    a.enable_explicit_ref_frame_map = t.explicit_ref_frame_map ? 1 : 0;
    a.ref_frames = t.num_ref_frames;
    a.number_of_bits_for_lt_frame_id = t.long_term_frame_id_bits;
    a.def_max_drl_bits = t.max_drl_bits;
    a.allow_frame_max_drl_bits = t.allow_frame_max_drl_bits ? 1 : 0;
    a.def_max_bvp_drl_bits = t.max_bvp_drl_bits;
    a.allow_frame_max_bvp_drl_bits = t.allow_frame_max_bvp_drl_bits ? 1 : 0;
    a.num_same_ref_compound = t.num_same_ref_compound;
    a.enable_tip = t.tip == TipMode::Disabled ? 0 : t.tip == TipMode::Enabled ? 1 : 2;
    a.enable_tip_hole_fill = t.enable_tip_hole_fill ? 1 : 0;
    a.enable_mv_traj = t.enable_mv_traj ? 1 : 0;
    a.enable_bawp = t.enable_bawp ? 1 : 0;
    a.enable_cwp = t.enable_cwp ? 1 : 0;
    a.enable_imp_msk_bld = t.enable_imp_msk_bld ? 1 : 0;
    a.enable_lf_sub_pu = t.enable_df_sub_pu ? 1 : 0;
    a.enable_tip_explicit_qp = t.enable_tip_explicit_qp ? 1 : 0;
    a.enable_opfl_refine = static_cast<avm_opfl_refine_type>(t.opfl_refine);
    a.enable_refinemv = t.enable_refinemv ? 1 : 0;
    a.enable_tip_refinemv = t.enable_tip_refinemv ? 1 : 0;
    a.enable_bru = t.enable_bru ? 1 : 0;
    a.enable_adaptive_mvd = t.enable_adaptive_mvd ? 1 : 0;
    a.enable_mvd_sign_derive = t.enable_mvd_sign_derive ? 1 : 0;
    a.enable_flex_mvres = t.enable_flex_mvres ? 1 : 0;
    a.enable_global_motion = t.enable_global_motion;
    a.enable_short_refresh_frame_flags = t.enable_short_refresh_frame_flags ? 1 : 0;

    auto const force = [](SeqForce const value) -> uint8_t {
        return value == SeqForce::Off ? 0 : value == SeqForce::On ? 1 : 2;
    };
    a.force_screen_content_tools = force(h.screen_content.screen_content_tools);
    a.force_integer_mv = force(h.screen_content.integer_mv);
}

void fill_avm_transform_filter(Header const& h, ::SequenceHeader& a) {
    nyav2::TransformQuantEntropyTools const& t = h.transform_quant_entropy;
    a.enable_fsc = t.enable_fsc ? 1 : 0;
    a.enable_idtx_intra = t.enable_idtx_intra ? 1 : 0;
    a.enable_ist = t.enable_intra_ist ? 1 : 0;
    a.enable_inter_ist = t.enable_inter_ist ? 1 : 0;
    a.enable_chroma_dctonly = t.enable_chroma_dctonly ? 1 : 0;
    a.enable_inter_ddt = t.enable_inter_ddt ? 1 : 0;
    a.reduced_tx_part_set = t.reduced_tx_part_set ? 1 : 0;
    a.enable_cctx = t.enable_cctx ? 1 : 0;
    a.enable_tcq = t.tcq == TcqMode::Disabled  ? TCQ_DISABLE
                   : t.tcq == TcqMode::Enabled ? TCQ_8ST
                                               : TCQ_8ST_FR;
    a.enable_parity_hiding = t.enable_parity_hiding ? 1 : 0;
    a.enable_avg_cdf = t.cdf_averaging != CdfAveraging::Off ? 1 : 0;
    a.avg_cdf_type = t.cdf_averaging == CdfAveraging::Tiles ? 1 : 0;
    a.separate_uv_delta_q = t.separate_uv_delta_q ? 1 : 0;
    a.equal_ac_dc_q = t.equal_ac_dc_q ? 1 : 0;
    a.base_y_dc_delta_q = t.base_y_dc_delta_q;
    a.y_dc_delta_q_enabled = t.y_dc_delta_q_enabled ? 1 : 0;
    a.base_uv_dc_delta_q = t.base_uv_dc_delta_q;
    a.uv_dc_delta_q_enabled = t.uv_dc_delta_q_enabled ? 1 : 0;
    a.base_uv_ac_delta_q = t.base_uv_ac_delta_q;
    a.uv_ac_delta_q_enabled = t.uv_ac_delta_q_enabled ? 1 : 0;

    nyav2::FilterTools const& f = h.filter;
    a.disable_loopfilters_across_tiles = f.disable_loopfilters_across_tiles ? 1 : 0;
    a.enable_cdef = f.enable_cdef ? 1 : 0;
    a.enable_gdf = f.enable_gdf ? 1 : 0;
    a.gdf_unit_matches_sb_size = f.gdf_unit_matches_sb_size ? 1 : 0;
    a.enable_restoration = f.restoration ? 1 : 0;
    if (f.restoration) {
        a.lr_tools_disable_mask[0] = static_cast<uint8_t>(
            (f.restoration->disable_pc_wiener ? 1 << RESTORE_PC_WIENER : 0)
            | (f.restoration->disable_wiener_nonsep ? 1 << RESTORE_WIENER_NONSEP : 0)
        );
        a.lr_tools_disable_mask[1] = static_cast<uint8_t>(
            DEF_UV_LR_TOOLS_DISABLE_MASK
            | (f.restoration->disable_chroma_wiener_nonsep ? 1 << RESTORE_WIENER_NONSEP : 0)
        );
    }
    a.enable_ccso = f.enable_ccso ? 1 : 0;
    a.ccso_unit_matches_sb_size = f.ccso_unit_matches_sb_size ? 1 : 0;
    a.enable_cdef_on_skip_txfm =
        f.cdef_on_skip_txfm == CdefOnSkipTxfm::Disabled   ? CDEF_ON_SKIP_TXFM_DISABLED
        : f.cdef_on_skip_txfm == CdefOnSkipTxfm::AlwaysOn ? CDEF_ON_SKIP_TXFM_ALWAYS_ON
                                                          : CDEF_ON_SKIP_TXFM_ADAPTIVE;
    a.df_par_bits_minus2 = static_cast<uint8_t>(f.df_par_bits - 2);
    a.seq_tile_info_present_flag = 0;
    a.film_grain_params_present = h.film_grain_params_present ? 1 : 0;
    a.seq_extension_present_flag = 0;
}

// --- AVM's decoder reads back what we write ---------------------------------------------------

class AvmDecoder {
  public:
    AvmDecoder()
        : pool_(static_cast<BufferPool*>(avm_calloc(1, sizeof(BufferPool)))) {
        CHECK(pool_ != nullptr);
        CHECK(pthread_mutex_init(&pool_->pool_mutex, nullptr) == 0);
        decoder_ = av2_decoder_create(pool_);
        CHECK(decoder_ != nullptr);
        // av2_dx_iface.c allocates this list per call; one OBU needs one entry.
        std::ranges::fill(std::as_writable_bytes(std::span{obu_list_}), std::byte{0xFF});
        decoder_->obu_list = obu_list_.data();
    }

    ~AvmDecoder() {
        decoder_->obu_list = nullptr;
        av2_decoder_remove(decoder_);
        pthread_mutex_destroy(&pool_->pool_mutex);
        avm_free(pool_);
    }

    AvmDecoder(AvmDecoder const&) = delete;
    AvmDecoder& operator=(AvmDecoder const&) = delete;

    // The sequence header AVM decodes from one OBU, or null when AVM rejects it.
    ::SequenceHeader const* decode(
        std::span<uint8_t const> const obu,
        uint8_t const xlayer,
        uint8_t const id
    ) {
        avm_internal_error_info& error = decoder_->common.error;
        error.error_code = AVM_CODEC_OK;
        error.has_detail = 0;
        uint8_t const* end = nullptr;
        int const status =
            avm_decode_frame_from_obus(decoder_, obu.data(), obu.data() + obu.size(), &end);
        if (status < 0 || error.error_code != AVM_CODEC_OK) {
            std::println(stderr, "AVM decoder: {}", error.has_detail != 0 ? error.detail : "error");
            return nullptr;
        }
        CHECK(end == obu.data() + obu.size());
        return &decoder_->seq_list[xlayer][id];
    }

  private:
    BufferPool* pool_;
    AV2Decoder* decoder_ = nullptr;
    std::array<obu_info, 4> obu_list_{};
};

template<typename T, typename U>
void same(std::string_view const field, T const& expected, U const& decoded) {
    bool const equal = expected == decoded;
    CHECK(equal);
    if (!equal) {
        std::println(stderr, "decoded {} differs", field);
    }
}

#define SAME(field) same(#field, e.field, d.field)

bool effective_mlayer(nyav2::LayerConfig const& l, size_t const curr, size_t const ref) {
    return l.mlayer_dependency ? (*l.mlayer_dependency)[curr][ref]
                               : ref <= curr && curr <= l.max_mlayer_id;
}

bool effective_tlayer(
    nyav2::LayerConfig const& l,
    size_t const m,
    size_t const curr,
    size_t const ref
) {
    if (l.tlayer_dependency) {
        return l.tlayer_dependency->map[m][curr][ref];
    }
    return ref <= curr && curr <= l.max_tlayer_id && m <= l.max_mlayer_id;
}

// Every value a decoder reconstructs, signaled or inferred, matches `h`. `e` is `h` in AVM's
// struct, `d` what AVM decoded.
void compare_general(Header const& h, ::SequenceHeader const& e, ::SequenceHeader const& d) {
    SAME(seq_header_id);
    SAME(seq_profile_idc);
    SAME(single_picture_header_flag);
    SAME(seq_max_level_idx);
    SAME(seq_tier);
    SAME(monochrome);
    SAME(subsampling_x);
    SAME(subsampling_y);
    SAME(bit_depth);
    SAME(seq_lcr_id);
    SAME(still_picture);
    SAME(max_tlayer_id);
    SAME(max_mlayer_id);
    SAME(seq_max_mlayer_cnt);
    SAME(monotonic_output_order_flag);
    SAME(num_bits_width);
    SAME(num_bits_height);
    SAME(max_frame_width);
    SAME(max_frame_height);
    SAME(conf.conf_win_enabled_flag);
    SAME(conf.conf_win_left_offset);
    SAME(conf.conf_win_right_offset);
    SAME(conf.conf_win_top_offset);
    SAME(conf.conf_win_bottom_offset);
    // With a single picture header AVM's decoder sets display_model_info_present_flag instead.
    if (!h.single_picture_header) {
        SAME(seq_max_display_model_info_present_flag);
    }
    if (h.initial_display_delay_minus_1) {
        SAME(seq_max_initial_display_delay_minus_1);
    }
    SAME(decoder_model_info_present_flag);
    if (h.decoder_model_info) {
        SAME(decoder_model_info.num_units_in_decoding_tick);
        SAME(seq_max_decoder_model_present_flag);
        if (h.decoder_model_info->seq_decoder_model) {
            SAME(seq_max_decoder_buffer_delay);
            SAME(seq_max_encoder_buffer_delay);
            SAME(seq_max_low_delay_mode_flag);
        }
    }
    SAME(mlayer_dependency_present_flag);
    SAME(tlayer_dependency_present_flag);
    if (h.layers.tlayer_dependency) {
        SAME(multi_tlayer_dependency_map_present_flag);
    }
    for (size_t curr = 0; curr < 8; ++curr) {
        for (size_t ref = 0; ref < 8; ++ref) {
            same(
                "mlayer_dependency_map",
                effective_mlayer(h.layers, curr, ref),
                d.mlayer_dependency_map[curr][ref] != 0
            );
        }
    }
    for (size_t m = 0; m < 8; ++m) {
        for (size_t curr = 0; curr < 4; ++curr) {
            for (size_t ref = 0; ref < 4; ++ref) {
                same(
                    "tlayer_dependency_map",
                    effective_tlayer(h.layers, m, curr, ref),
                    d.tlayer_dependency_map[m][curr][ref] != 0
                );
            }
        }
    }
    SAME(film_grain_params_present);
    SAME(seq_tile_info_present_flag);
    SAME(seq_extension_present_flag);
}

void compare_partition_segment_intra(
    Header const& h,
    ::SequenceHeader const& e,
    ::SequenceHeader const& d
) {
    SAME(sb_size);
    SAME(enable_sdp);
    SAME(enable_extended_sdp);
    SAME(enable_ext_partitions);
    SAME(enable_uneven_4way_partitions);
    SAME(max_pb_aspect_ratio_log2_m1);
    SAME(enable_ext_seg);
    SAME(seq_seg_info_present_flag);
    if (h.segment.seg_info) {
        SAME(seg_params.allow_seg_info_change);
        for (size_t i = 0; i < (h.segment.enable_ext_seg ? 16U : 8U); ++i) {
            SAME(seg_params.feature_mask[i]);
            if (h.segment.seg_info->segments[i].alt_q) {
                SAME(seg_params.feature_data[i][SEG_LVL_ALT_Q]);
            }
        }
    }
    SAME(enable_intra_dip);
    SAME(enable_intra_edge_filter);
    SAME(enable_mrls);
    SAME(enable_cfl_intra);
    SAME(cfl_ds_filter_index);
    SAME(enable_mhccp);
    SAME(enable_ibp);
}

void compare_inter(Header const& h, ::SequenceHeader const& e, ::SequenceHeader const& d) {
    SAME(seq_enabled_motion_modes);
    SAME(seq_frame_motion_modes_present_flag);
    SAME(enable_six_param_warp_delta);
    SAME(enable_masked_compound);
    SAME(order_hint_info.enable_ref_frame_mvs);
    // AVM's decoder leaves both unassigned with a single picture header; the spec infers 0.
    if (!h.single_picture_header) {
        SAME(order_hint_info.reduced_ref_frame_mvs_mode);
        SAME(order_hint_info.order_hint_bits_minus_1);
    }
    SAME(enable_refmvbank);
    SAME(enable_drl_reorder);
    SAME(enable_explicit_ref_frame_map);
    SAME(ref_frames);
    SAME(number_of_bits_for_lt_frame_id);
    SAME(def_max_drl_bits);
    SAME(allow_frame_max_drl_bits);
    SAME(def_max_bvp_drl_bits);
    SAME(allow_frame_max_bvp_drl_bits);
    SAME(num_same_ref_compound);
    SAME(enable_tip);
    SAME(enable_tip_hole_fill);
    SAME(enable_mv_traj);
    SAME(enable_bawp);
    SAME(enable_cwp);
    SAME(enable_imp_msk_bld);
    SAME(enable_lf_sub_pu);
    SAME(enable_tip_explicit_qp);
    SAME(enable_opfl_refine);
    SAME(enable_refinemv);
    SAME(enable_tip_refinemv);
    SAME(enable_bru);
    SAME(enable_adaptive_mvd);
    SAME(enable_mvd_sign_derive);
    SAME(enable_flex_mvres);
    SAME(enable_global_motion);
    SAME(enable_short_refresh_frame_flags);
    SAME(force_screen_content_tools);
    SAME(force_integer_mv);
}

void compare_transform_filter(
    Header const& h,
    ::SequenceHeader const& e,
    ::SequenceHeader const& d
) {
    SAME(enable_fsc);
    SAME(enable_idtx_intra);
    SAME(enable_ist);
    SAME(enable_inter_ist);
    SAME(enable_chroma_dctonly);
    SAME(enable_inter_ddt);
    SAME(reduced_tx_part_set);
    SAME(enable_cctx);
    SAME(enable_tcq);
    SAME(enable_parity_hiding);
    SAME(enable_avg_cdf);
    if (h.transform_quant_entropy.cdf_averaging != CdfAveraging::Off) {
        SAME(avg_cdf_type);
    }
    SAME(separate_uv_delta_q);
    SAME(equal_ac_dc_q);
    SAME(base_y_dc_delta_q);
    SAME(y_dc_delta_q_enabled);
    SAME(base_uv_dc_delta_q);
    SAME(uv_dc_delta_q_enabled);
    SAME(base_uv_ac_delta_q);
    SAME(uv_ac_delta_q_enabled);
    SAME(disable_loopfilters_across_tiles);
    SAME(enable_cdef);
    SAME(enable_gdf);
    SAME(gdf_unit_matches_sb_size);
    SAME(enable_restoration);
    if (h.filter.restoration) {
        SAME(lr_tools_disable_mask[0]);
        SAME(lr_tools_disable_mask[1]);
    }
    SAME(enable_ccso);
    SAME(ccso_unit_matches_sb_size);
    SAME(enable_cdef_on_skip_txfm);
    SAME(df_par_bits_minus2);
}

#undef SAME

std::unique_ptr<::SequenceHeader> to_avm(Header const& h) {
    auto a = std::make_unique<::SequenceHeader>();
    fill_avm_general(h, *a);
    fill_avm_partition_segment_intra(h, *a);
    fill_avm_inter(h, *a);
    fill_avm_transform_filter(h, *a);
    return a;
}

// Writes `h` as an OBU on `xlayer`, decodes it with AVM and compares every field.
bool decodes_back(AvmDecoder& decoder, Header const& h, uint8_t const xlayer) {
    std::vector<uint8_t> obu;
    nyav2::write_sequence_header_obu(obu, h, xlayer);
    ::SequenceHeader const* const decoded = decoder.decode(obu, xlayer, h.seq_header_id);
    CHECK(decoded != nullptr);
    if (decoded == nullptr) {
        return false;
    }
    auto const expected = to_avm(h);
    int const failures = check_failures();
    compare_general(h, *expected, *decoded);
    compare_partition_segment_intra(h, *expected, *decoded);
    compare_inter(h, *expected, *decoded);
    compare_transform_filter(h, *expected, *decoded);
    return check_failures() == failures;
}

bool has_seq_skip_or_global_mv(Header const& h) {
    return h.segment.seg_info
           && std::ranges::any_of(h.segment.seg_info->segments, [](auto const& s) {
                  return s.skip || s.global_mv;
              });
}

std::vector<uint8_t> avm_payload(Header const& h) {
    auto const a = to_avm(h);
    std::vector<uint8_t> buffer(1024, 0);
    uint32_t const size = av2_write_sequence_header_obu(a.get(), buffer.data());
    CHECK(size <= buffer.size());
    buffer.resize(size);
    return buffer;
}

std::vector<uint8_t> our_payload(Header const& h) {
    nyav2::BitWriter writer;
    nyav2::write_sequence_header(writer, h);
    CHECK(writer.byte_aligned());
    std::span<uint8_t const> const bytes = writer.bytes();
    return {bytes.begin(), bytes.end()};
}

size_t first_differing_bit(std::span<uint8_t const> const a, std::span<uint8_t const> const b) {
    for (size_t bit = 0; bit < 8 * std::min(a.size(), b.size()); ++bit) {
        if (((static_cast<unsigned>(a[bit / 8] ^ b[bit / 8]) >> (7 - bit % 8)) & 1U) != 0) {
            return bit;
        }
    }
    return 8 * std::min(a.size(), b.size());
}

// --- Coverage ---------------------------------------------------------------------------------

void record_general(Header const& h) {
    bool const sph = h.single_picture_header;
    hit("single_picture_header", sph);
    hit("full_header", !sph);
    hit("tier_signaled", h.level_idx > 3 && !sph);
    hit("tier_high", h.tier == nyav2::Tier::High);
    hit("level_max_parameters", h.level_idx == nyav2::max_parameters_level);
    hit("chroma_400", h.chroma_format == ChromaFormat::Yuv400);
    hit("chroma_420", h.chroma_format == ChromaFormat::Yuv420);
    hit("chroma_422", h.chroma_format == ChromaFormat::Yuv422);
    hit("chroma_444", h.chroma_format == ChromaFormat::Yuv444);
    hit("bit_depth_8", h.bit_depth == BitDepth::Eight);
    hit("bit_depth_10", h.bit_depth == BitDepth::Ten);
    hit("profile_configurable", h.profile == Profile::Configurable);
    hit("profile_422", h.profile == Profile::Main422Ip1);
    hit("profile_444", h.profile == Profile::Main444Ip1);
    hit("mlayer_count_signaled", h.layers.max_mlayer_id > 0);
    hit("max_mlayer_id_7", h.layers.max_mlayer_id == 7);
    hit("max_tlayer_id_3", h.layers.max_tlayer_id == 3);
    hit("mlayer_map", h.layers.mlayer_dependency.has_value());
    auto const& tlayer = h.layers.tlayer_dependency;
    hit("tlayer_map", tlayer.has_value());
    hit("tlayer_map_per_mlayer", tlayer && tlayer->per_mlayer);
    hit("tlayer_map_shared", tlayer && !tlayer->per_mlayer && h.layers.max_mlayer_id > 0);
    hit("frame_size_16_bits", h.frame_width_bits == 16 && h.max_frame_width == 65536);
    hit("cropping_window", h.cropping_window.has_value());
    hit("initial_display_delay", h.initial_display_delay_minus_1.has_value());
    hit("decoder_model", h.decoder_model_info.has_value());
    hit("seq_decoder_model", h.decoder_model_info && h.decoder_model_info->seq_decoder_model);
    hit("uvlc_32_bit",
        h.decoder_model_info && h.decoder_model_info->seq_decoder_model
            && h.decoder_model_info->seq_decoder_model->decoder_buffer_delay == UINT32_MAX - 1);
    hit("film_grain", h.film_grain_params_present);
}

void record_tools(Header const& h) {
    bool const sph = h.single_picture_header;
    hit("sb64", h.partition.sb_size == SuperblockSize::Sb64);
    hit("sb128", h.partition.sb_size == SuperblockSize::Sb128);
    hit("sb256", h.partition.sb_size == SuperblockSize::Sb256);
    hit("extended_sdp_signaled", h.partition.enable_sdp && !sph);
    hit("uneven_4way_signaled", h.partition.enable_ext_partitions);
    hit("aspect_ratio_2", h.partition.max_pb_aspect_ratio == MaxPbAspectRatio::Two);
    hit("aspect_ratio_4", h.partition.max_pb_aspect_ratio == MaxPbAspectRatio::Four);
    auto const& seg = h.segment.seg_info;
    hit("seg_info_8", seg && !h.segment.enable_ext_seg);
    hit("seg_info_16", seg && h.segment.enable_ext_seg);
    hit("seg_alt_q_negative", seg && std::ranges::any_of(seg->segments, [](auto const& s) {
                                  return s.alt_q && *s.alt_q < 0;
                              }));
    InterTools const& t = h.inter;
    hit("frame_motion_modes_signaled", !sph && t.enabled_motion_modes.any());
    hit("six_param_signaled", !sph && t.enabled_motion_modes.delta_warp);
    hit("reduced_mvs_signaled", !sph && t.enable_ref_frame_mvs);
    hit("explicit_num_ref_frames", !sph && t.num_ref_frames != 8);
    hit("default_num_ref_frames", !sph && t.num_ref_frames == 8);
    hit("drl_disabled", t.drl_reorder == DrlReorder::Disabled);
    hit("drl_constrained", t.drl_reorder == DrlReorder::Constrained);
    hit("drl_always", t.drl_reorder == DrlReorder::Always);
    hit("tip_enabled", t.tip == TipMode::Enabled);
    hit("tip_without_output", t.tip == TipMode::EnabledWithoutOutput);
    hit("tip_explicit_qp_signaled", t.tip == TipMode::Enabled && t.enable_df_sub_pu);
    hit("tip_refinemv_signaled",
        t.tip != TipMode::Disabled && (t.opfl_refine != OpflRefine::None || t.enable_refinemv));
    hit("opfl_auto", t.opfl_refine == OpflRefine::Auto);
    hit("scc_off", !sph && h.screen_content.screen_content_tools == SeqForce::Off);
    hit("scc_on", !sph && h.screen_content.screen_content_tools == SeqForce::On);
    hit("scc_per_frame", !sph && h.screen_content.screen_content_tools == SeqForce::PerFrame);
    hit("imv_off", h.screen_content.integer_mv == SeqForce::Off);
    hit("imv_on", h.screen_content.integer_mv == SeqForce::On);
    hit("imv_per_frame_signaled",
        !sph && h.screen_content.screen_content_tools != SeqForce::Off
            && h.screen_content.integer_mv == SeqForce::PerFrame);
    auto const& q = h.transform_quant_entropy;
    hit("idtx_signaled", !q.enable_fsc);
    hit("tcq_enabled", q.tcq == TcqMode::Enabled);
    hit("tcq_per_frame", q.tcq == TcqMode::PerFrame);
    hit("tcq_single_picture", sph && q.tcq == TcqMode::Enabled);
    hit("parity_hiding_signaled", q.tcq != TcqMode::Enabled);
    hit("cdf_off", !sph && q.cdf_averaging == CdfAveraging::Off);
    hit("cdf_frames", !sph && q.cdf_averaging == CdfAveraging::Frames);
    hit("dc_deltas_signaled", !q.equal_ac_dc_q && !is_monochrome(h));
    hit("dc_delta_min", q.base_y_dc_delta_q == nyav2::min_dc_delta_q);
    hit("gdf_unit_signaled", h.filter.enable_gdf && h.partition.sb_size == SuperblockSize::Sb64);
    hit("restoration", h.filter.restoration.has_value());
    hit("lr_uv_present",
        h.filter.restoration
            && h.filter.restoration->disable_chroma_wiener_nonsep
                   != h.filter.restoration->disable_wiener_nonsep);
    hit("ccso_unit_signaled", h.filter.enable_ccso);
    hit("cdef_skip_always", !sph && h.filter.cdef_on_skip_txfm == CdefOnSkipTxfm::AlwaysOn);
    hit("cdef_skip_disabled", h.filter.cdef_on_skip_txfm == CdefOnSkipTxfm::Disabled);
    hit("cdef_skip_adaptive_signaled",
        !sph && h.filter.cdef_on_skip_txfm == CdefOnSkipTxfm::Adaptive);
}

// --- Checks -----------------------------------------------------------------------------------

void check_random_headers() {
    constexpr int seeds = 64;
    constexpr int headers_per_seed = 500;
    AvmDecoder decoder;
    int compared = 0;
    int decoded = 0;
    for (uint32_t seed = 0; seed < seeds; ++seed) {
        Random r(0x5E0'0000U + seed);
        for (int i = 0; i < headers_per_seed; ++i) {
            Header const h = random_header(r);
            auto const valid = validate(h);
            CHECK(valid.has_value());
            if (!valid) {
                std::println(stderr, "seed {} header {}: {}", seed, i, valid.error());
                continue;
            }
            record_general(h);
            record_tools(h);
            auto const xlayer = static_cast<uint8_t>(i % 31);
            if (decodes_back(decoder, h, xlayer)) {
                ++decoded;
            } else {
                std::println(stderr, "seed {} header {}: AVM decodes different values", seed, i);
            }
            // AVM's writer cannot write a sequence-level SKIP or GLOBALMV feature (see
            // Docs/avm-spec-divergences.md); the decoder check above covers those headers.
            if (has_seq_skip_or_global_mv(h)) {
                hit("seg_skip_or_global_mv");
                continue;
            }
            std::vector<uint8_t> const expected = avm_payload(h);
            std::vector<uint8_t> const got = our_payload(h);
            CHECK(got == expected);
            if (got != expected) {
                std::println(
                    stderr,
                    "seed {} header {}: {} bytes, AVM {}, first differing bit {}",
                    seed,
                    i,
                    got.size(),
                    expected.size(),
                    first_differing_bit(got, expected)
                );
            }
            ++compared;
        }
    }
    CHECK(decoded == seeds * headers_per_seed);
    CHECK(compared > seeds * headers_per_seed / 2);

    constexpr auto expected_branches = std::to_array<std::string_view>({
        "single_picture_header",
        "full_header",
        "tier_signaled",
        "tier_high",
        "level_max_parameters",
        "chroma_400",
        "chroma_420",
        "chroma_422",
        "chroma_444",
        "bit_depth_8",
        "bit_depth_10",
        "profile_configurable",
        "profile_422",
        "profile_444",
        "mlayer_count_signaled",
        "max_mlayer_id_7",
        "max_tlayer_id_3",
        "mlayer_map",
        "tlayer_map",
        "tlayer_map_per_mlayer",
        "tlayer_map_shared",
        "frame_size_16_bits",
        "cropping_window",
        "initial_display_delay",
        "decoder_model",
        "seq_decoder_model",
        "uvlc_32_bit",
        "film_grain",
        "sb64",
        "sb128",
        "sb256",
        "extended_sdp_signaled",
        "uneven_4way_signaled",
        "aspect_ratio_2",
        "aspect_ratio_4",
        "seg_info_8",
        "seg_info_16",
        "seg_alt_q_negative",
        "frame_motion_modes_signaled",
        "six_param_signaled",
        "reduced_mvs_signaled",
        "explicit_num_ref_frames",
        "default_num_ref_frames",
        "drl_disabled",
        "drl_constrained",
        "drl_always",
        "tip_enabled",
        "tip_without_output",
        "tip_explicit_qp_signaled",
        "tip_refinemv_signaled",
        "opfl_auto",
        "scc_off",
        "scc_on",
        "scc_per_frame",
        "imv_off",
        "imv_on",
        "imv_per_frame_signaled",
        "idtx_signaled",
        "tcq_enabled",
        "tcq_per_frame",
        "tcq_single_picture",
        "parity_hiding_signaled",
        "cdf_off",
        "cdf_frames",
        "dc_deltas_signaled",
        "dc_delta_min",
        "gdf_unit_signaled",
        "restoration",
        "lr_uv_present",
        "ccso_unit_signaled",
        "cdef_skip_always",
        "cdef_skip_disabled",
        "cdef_skip_adaptive_signaled",
        "seg_skip_or_global_mv",
    });
    for (std::string_view const branch : expected_branches) {
        bool const reached = coverage().contains(branch);
        CHECK(reached);
        if (!reached) {
            std::println(stderr, "branch never reached: {}", branch);
        }
    }
    std::println(
        "{} headers decoded by AVM, {} compared with AVM's writer; branch hits:",
        decoded,
        compared
    );
    for (auto const& [branch, count] : coverage()) {
        std::println("  {} {}", branch, count);
    }
}

// The default header is legal and matches AVM, and the OBU wrapper frames it as AVM's decoder
// expects.
void check_obu() {
    Header const h;
    CHECK(validate(h).has_value());
    CHECK(our_payload(h) == avm_payload(h));

    Random r(2027);
    for (int i = 0; i < 2000; ++i) {
        Header const header = i == 0 ? h : random_header(r);
        auto const xlayer = static_cast<uint8_t>(i % 2 == 0 ? 0 : r.range(1, 30));
        std::vector<uint8_t> stream{0x42};
        nyav2::write_sequence_header_obu(stream, header, xlayer);
        CHECK(stream[0] == 0x42);
        std::span<uint8_t const> const obu = std::span{stream}.subspan(1);

        ObuHeader parsed{};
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
        CHECK(parsed.type == OBU_SEQUENCE_HEADER);
        CHECK(parsed.obu_tlayer_id == 0);
        CHECK(parsed.obu_mlayer_id == 0);
        CHECK(parsed.obu_xlayer_id == xlayer);
        CHECK(bytes_read + payload_size == obu.size());
        std::vector<uint8_t> const expected =
            has_seq_skip_or_global_mv(header) ? our_payload(header) : avm_payload(header);
        CHECK(std::ranges::equal(obu.subspan(bytes_read), expected));
    }
}

// Each mutation breaks one rule that AVM asserts or the spec states; `validate` must reject it.
void check_validate_rejects() {
    Header base;
    Header sph;
    sph.single_picture_header = true;
    sph.layers = {
        .lcr_id = 0,
        .still_picture = true,
        .max_tlayer_id = 0,
        .max_mlayer_id = 0,
        .max_mlayer_count = 1,
        .monotonic_output_order = true,
        .mlayer_dependency = std::nullopt,
        .tlayer_dependency = std::nullopt,
    };
    sph.partition.enable_extended_sdp = false;
    sph.inter = single_picture_inter(sph.inter);
    sph.transform_quant_entropy.enable_inter_ddt = false;
    sph.transform_quant_entropy.tcq = TcqMode::Enabled;
    sph.transform_quant_entropy.enable_parity_hiding = false;
    sph.filter.cdef_on_skip_txfm = CdefOnSkipTxfm::Adaptive;
    CHECK(validate(base).has_value());
    CHECK(validate(sph).has_value());
    CHECK(our_payload(sph) == avm_payload(sph));

    using Mutation = std::pair<std::string_view, std::function<void(Header&)>>;
    std::vector<Mutation> const mutations{
        {"12-bit",
         [](Header& h) {
             h.bit_depth = BitDepth::Twelve;
         }},
        {"reserved profile",
         [](Header& h) {
             h.profile = static_cast<Profile>(5);
         }},
        {"422 in a 420 profile",
         [](Header& h) {
             h.chroma_format = ChromaFormat::Yuv422;
         }},
        {"two mlayers at IP0",
         [](Header& h) {
             h.layers.max_mlayer_id = 1;
             h.layers.max_mlayer_count = 2;
         }},
        {"seq_header_id 16",
         [](Header& h) {
             h.seq_header_id = 16;
         }},
        {"reserved level",
         [](Header& h) {
             h.level_idx = 22;
         }},
        {"high tier below 4.0",
         [](Header& h) {
             h.level_idx = 3;
             h.tier = nyav2::Tier::High;
         }},
        {"mlayer count above max",
         [](Header& h) {
             h.layers.max_mlayer_count = 2;
         }},
        {"mlayer map without layers",
         [](Header& h) {
             h.layers.mlayer_dependency = nyav2::MlayerDependencyMap{};
         }},
        {"width beyond bits",
         [](Header& h) {
             h.max_frame_width = 2049;
         }},
        {"crop beyond width",
         [](Header& h) {
             h.cropping_window = nyav2::CroppingWindow{.left = 1920};
         }},
        {"zero decoding tick",
         [](Header& h) {
             h.decoder_model_info = nyav2::DecoderModelInfo{
                 .num_units_in_decoding_tick = 0,
                 .seq_decoder_model = std::nullopt
             };
         }},
        {"monochrome sdp",
         [](Header& h) {
             h.chroma_format = ChromaFormat::Yuv400;
             h.partition.enable_extended_sdp = false;
         }},
        {"extended sdp without sdp",
         [](Header& h) {
             h.partition.enable_sdp = false;
         }},
        {"uneven 4-way without ext",
         [](Header& h) {
             h.partition.enable_ext_partitions = false;
         }},
        {"alt q beyond max",
         [](Header& h) {
             h.segment.seg_info = nyav2::SegmentationInfo{};
             h.segment.seg_info->segments[0].alt_q = 352;
         }},
        {"segment 9 with 8 segments",
         [](Header& h) {
             h.segment.seg_info = nyav2::SegmentationInfo{};
             h.segment.seg_info->segments[8].skip = true;
         }},
        {"frame motion modes without modes",
         [](Header& h) {
             h.inter.enabled_motion_modes = no_motion_modes;
             h.inter.enable_six_param_warp_delta = false;
             h.inter.frame_motion_modes_present = true;
         }},
        {"six param without delta warp",
         [](Header& h) {
             h.inter.enabled_motion_modes.delta_warp = false;
         }},
        {"order hint bits 0",
         [](Header& h) {
             h.inter.order_hint_bits = 0;
         }},
        {"17 ref frames",
         [](Header& h) {
             h.inter.num_ref_frames = 17;
         }},
        {"drl bits 6",
         [](Header& h) {
             h.inter.max_drl_bits = 6;
         }},
        {"bvp drl bits 4",
         [](Header& h) {
             h.inter.max_bvp_drl_bits = 4;
         }},
        {"hole fill without tip",
         [](Header& h) {
             h.inter.tip = TipMode::Disabled;
             h.inter.enable_tip_refinemv = false;
         }},
        {"explicit qp without output",
         [](Header& h) {
             h.inter.tip = TipMode::EnabledWithoutOutput;
             h.inter.enable_tip_explicit_qp = true;
         }},
        {"tip refinemv without refinement",
         [](Header& h) {
             h.inter.opfl_refine = OpflRefine::None;
             h.inter.enable_refinemv = false;
         }},
        {"integer mv without scc",
         [](Header& h) {
             h.screen_content.screen_content_tools = SeqForce::Off;
             h.screen_content.integer_mv = SeqForce::On;
         }},
        {"fsc without idtx",
         [](Header& h) {
             h.transform_quant_entropy.enable_idtx_intra = false;
         }},
        {"parity hiding with tcq",
         [](Header& h) {
             h.transform_quant_entropy.tcq = TcqMode::Enabled;
         }},
        {"equal ac dc with y dc",
         [](Header& h) {
             h.transform_quant_entropy.base_y_dc_delta_q = 1;
         }},
        {"delta q below min",
         [](Header& h) {
             h.transform_quant_entropy.equal_ac_dc_q = false;
             h.transform_quant_entropy.base_y_dc_delta_q = -24;
         }},
        {"gdf unit with 128 sb",
         [](Header& h) {
             h.filter.gdf_unit_matches_sb_size = true;
         }},
        {"ccso unit without ccso",
         [](Header& h) {
             h.filter.enable_ccso = false;
             h.filter.ccso_unit_matches_sb_size = true;
         }},
        {"df par bits 6", [](Header& h) {
             h.filter.df_par_bits = 6;
         }},
    };
    for (auto const& [name, mutate] : mutations) {
        Header h = base;
        mutate(h);
        bool const rejected = !validate(h).has_value();
        CHECK(rejected);
        if (!rejected) {
            std::println(stderr, "validate accepted: {}", name);
        }
    }

    std::vector<Mutation> const single_picture_mutations{
        {"layers",
         [](Header& h) {
             h.layers.max_tlayer_id = 1;
         }},
        {"not still",
         [](Header& h) {
             h.layers.still_picture = false;
         }},
        {"tier",
         [](Header& h) {
             h.level_idx = 10;
             h.tier = nyav2::Tier::High;
         }},
        {"display delay",
         [](Header& h) {
             h.initial_display_delay_minus_1 = 0;
         }},
        {"extended sdp",
         [](Header& h) {
             h.partition.enable_extended_sdp = true;
         }},
        {"tip",
         [](Header& h) {
             h.inter.tip = TipMode::Enabled;
         }},
        {"order hint",
         [](Header& h) {
             h.inter.order_hint_bits = 7;
         }},
        {"ref frames",
         [](Header& h) {
             h.inter.num_ref_frames = 8;
         }},
        {"global motion",
         [](Header& h) {
             h.inter.enable_global_motion = true;
         }},
        {"screen content",
         [](Header& h) {
             h.screen_content.screen_content_tools = SeqForce::On;
         }},
        {"inter ddt",
         [](Header& h) {
             h.transform_quant_entropy.enable_inter_ddt = true;
         }},
        {"tcq per frame",
         [](Header& h) {
             h.transform_quant_entropy.tcq = TcqMode::PerFrame;
         }},
        {"cdf averaging",
         [](Header& h) {
             h.transform_quant_entropy.cdf_averaging = CdfAveraging::Frames;
         }},
        {"cdef on skip", [](Header& h) {
             h.filter.cdef_on_skip_txfm = CdefOnSkipTxfm::AlwaysOn;
         }},
    };
    for (auto const& [name, mutate] : single_picture_mutations) {
        Header h = sph;
        mutate(h);
        bool const rejected = !validate(h).has_value();
        CHECK(rejected);
        if (!rejected) {
            std::println(stderr, "validate accepted single picture header with: {}", name);
        }
    }
}

// Dependency map entries the syntax does not carry must hold the inferred value.
void check_dependency_map_inference() {
    Header h;
    h.profile = Profile::Configurable;
    h.layers.max_mlayer_id = 2;
    h.layers.max_mlayer_count = 3;
    h.layers.max_tlayer_id = 2;
    nyav2::MlayerDependencyMap mlayer{};
    mlayer[0][0] = true;
    h.layers.mlayer_dependency = mlayer;
    nyav2::TlayerDependency tlayer;
    for (size_t m = 0; m <= 2; ++m) {
        tlayer.map[m][0][0] = true;
    }
    h.layers.tlayer_dependency = tlayer;
    CHECK(validate(h).has_value());
    CHECK(our_payload(h) == avm_payload(h));

    Header unsignaled = h;
    (*unsignaled.layers.mlayer_dependency)[0][0] = false;
    CHECK(!validate(unsignaled).has_value());
    unsignaled = h;
    (*unsignaled.layers.mlayer_dependency)[1][2] = true;
    CHECK(!validate(unsignaled).has_value());
    unsignaled = h;
    unsignaled.layers.tlayer_dependency->map[1][1][0] = true; // layer 1 copies layer 0
    CHECK(!validate(unsignaled).has_value());
    unsignaled.layers.tlayer_dependency->per_mlayer = true;
    CHECK(validate(unsignaled).has_value());
    unsignaled = h;
    unsignaled.layers.tlayer_dependency->map[3][0][0] = true; // beyond max_mlayer_id
    CHECK(!validate(unsignaled).has_value());
}

} // namespace

int main() {
    check_random_headers();
    check_obu();
    check_validate_rejects();
    check_dependency_map_inference();
    return check_result();
}
