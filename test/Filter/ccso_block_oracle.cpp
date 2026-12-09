#include "Filter/ccso_block.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

extern "C" {
#include "av2/common/av2_common_int.h"
#include "av2/common/ccso.h"
#include "config/av2_rtcd.h"
}

// AVM's ccso.o reaches the SIMD dispatch pointers, and defining them here keeps the linker
// from pulling in av2_rtcd.o and with it every optional AVM dependency (tflite). The test
// calls only the `_c` functions, so the pointers are never used.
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
using nyav2::CcsoBlockParams;
using nyav2::CcsoOffsets;
using nyav2::Sample;

constexpr std::array<BitDepth, 3> depths{BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};
constexpr std::array<std::array<int, 2>, 4> subsamplings{{{0, 0}, {1, 1}, {1, 0}, {0, 1}}};

// A frame is 48 by 40 luma samples, so chroma planes are 24 by 20 (or 48 by 20, and so on).
// Both are multiples of 8, as AVM's aligned frame sizes are. Blocks of 16 leave partial blocks
// on the right and bottom edge.
constexpr int luma_width = 48;
constexpr int luma_height = 40;
constexpr int block_size = 16;
constexpr int pad = CCSO_PADDING_SIZE;
constexpr int luma_stride = luma_width + (2 * pad);

void check_tables() {
    CHECK(nyav2::ccso_padding_size == CCSO_PADDING_SIZE);
    CHECK(nyav2::ccso_band_num == CCSO_BAND_NUM);
    CHECK(nyav2::ccso_input_interval == CCSO_INPUT_INTERVAL);
    for (size_t i = 0; i < 4; ++i) {
        for (size_t k = 0; k < 4; ++k) {
            CHECK(nyav2::ccso_quant_sz[i][k] == quant_sz[i][k]);
        }
    }
    for (size_t i = 0; i < 2; ++i) {
        CHECK(nyav2::ccso_edge_clf_to_edge_interval[i] == edge_clf_to_edge_interval[i]);
        // The spec writes it as CCSO_INPUT_INTERVAL - ccso_edge_clf.
        CHECK(
            nyav2::ccso_edge_clf_to_edge_interval[i]
            == nyav2::ccso_input_interval - static_cast<int>(i)
        );
    }
}

void check_sample_pos() {
    for (int stride : {1, 7, 58, 4096}) {
        for (int support = 0; support < nyav2::ccso_filter_support_count; ++support) {
            std::array<int, 2> theirs{};
            derive_ccso_sample_pos(theirs.data(), stride, static_cast<uint8_t>(support));
            CHECK(nyav2::ccso_sample_pos(stride, support) == theirs);
        }
    }
}

enum class Kind : uint8_t {
    Uniform,
    Narrow,
    Flat,
    Extremes,
    Count,
};

// Fills `count` samples. `Narrow` stays within a few quantisation steps of a base, so every
// class and band edge is reached.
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

CcsoOffsets random_offsets(std::mt19937& rng, bool wide) {
    CcsoOffsets offsets{};
    std::uniform_int_distribution<int> value(wide ? -128 : -12, wide ? 127 : 12);
    for (int8_t& offset : offsets) {
        offset = static_cast<int8_t>(value(rng));
    }
    return offsets;
}

// One frame of luma with AVM's border, and a plane of the frame's subsampled size.
struct Frame {
    std::vector<uint16_t> luma = std::vector<uint16_t>(
        static_cast<size_t>(luma_stride) * static_cast<size_t>(luma_height + (2 * pad))
    );
    int plane_width = 0;
    int plane_height = 0;
    std::vector<uint16_t> plane;

    Frame(int sub_x, int sub_y)
        : plane_width(luma_width >> sub_x)
        , plane_height(luma_height >> sub_y)
        , plane(static_cast<size_t>(plane_width) * static_cast<size_t>(plane_height)) {}

    [[nodiscard]] uint16_t* luma_origin() {
        return luma.data() + (pad * luma_stride) + pad;
    }
};

// Random luma, then AVM's border extension, which `check_extend_border` ties to ours.
void make_luma(std::mt19937& rng, Frame& frame, Kind kind, int max, int spread) {
    std::vector<uint16_t> interior(static_cast<size_t>(luma_width * luma_height));
    fill(rng, kind, max, spread, interior);
    for (int y = 0; y < luma_height; ++y) {
        std::copy_n(
            interior.data() + (y * luma_width),
            luma_width,
            frame.luma_origin() + (y * luma_stride)
        );
    }
    YV12_BUFFER_CONFIG config{};
    config.y_width = luma_width;
    config.y_height = luma_height;
    extend_ccso_border(&config, frame.luma.data(), pad);
}

void check_extend_border() {
    std::mt19937 rng(21);
    for (int d : {1, 2, 5}) {
        int const stride = luma_width + (2 * d);
        std::vector<uint16_t> ours(static_cast<size_t>(stride * (luma_height + (2 * d))), 0xBEEF);
        std::vector<uint16_t> theirs = ours;
        std::uniform_int_distribution<int> value(0, 4095);
        for (int y = 0; y < luma_height; ++y) {
            for (int x = 0; x < luma_width; ++x) {
                auto const sample = static_cast<uint16_t>(value(rng));
                ours[static_cast<size_t>(((y + d) * stride) + x + d)] = sample;
                theirs[static_cast<size_t>(((y + d) * stride) + x + d)] = sample;
            }
        }
        YV12_BUFFER_CONFIG config{};
        config.y_width = luma_width;
        config.y_height = luma_height;
        // AVM's own stride is `y_width + 2 * CCSO_PADDING_SIZE`, so it only takes d = pad.
        if (d == pad) {
            extend_ccso_border(&config, theirs.data(), d);
            nyav2::ccso_extend_border(
                nyav2::PlaneView(ours.data() + (d * stride) + d, stride, luma_width, luma_height),
                d
            );
            CHECK(ours == theirs);
        } else {
            // Replicate by hand for the other widths.
            nyav2::ccso_extend_border(
                nyav2::PlaneView(ours.data() + (d * stride) + d, stride, luma_width, luma_height),
                d
            );
            for (int y = -d; y < luma_height + d; ++y) {
                for (int x = -d; x < luma_width + d; ++x) {
                    int const sy = std::clamp(y, 0, luma_height - 1);
                    int const sx = std::clamp(x, 0, luma_width - 1);
                    CHECK(
                        ours[static_cast<size_t>(((y + d) * stride) + x + d)]
                        == ours[static_cast<size_t>(((sy + d) * stride) + sx + d)]
                    );
                }
            }
        }
    }
}

void check_classify(std::mt19937& rng) {
    for (BitDepth depth : depths) {
        int const max = nyav2::max_sample(depth);
        for (int support = 0; support < nyav2::ccso_filter_support_count; ++support) {
            for (auto const& quant_row : nyav2::ccso_quant_sz) {
                for (int quant_step : quant_row) {
                    for (int edge_clf = 0; edge_clf < 2; ++edge_clf) {
                        for (int k = 0; k < static_cast<int>(Kind::Count); ++k) {
                            Frame frame(0, 0);
                            make_luma(rng, frame, static_cast<Kind>(k), max, (2 * quant_step) + 3);
                            nyav2::ConstPlaneView const
                                luma(frame.luma_origin(), luma_stride, luma_width, luma_height);
                            std::array<int, 2> src_loc{};
                            derive_ccso_sample_pos(
                                src_loc.data(),
                                luma_stride,
                                static_cast<uint8_t>(support)
                            );
                            for (int y = 0; y < luma_height; ++y) {
                                for (int x = 0; x < luma_width; ++x) {
                                    std::array<int, 2> theirs{};
                                    cal_filter_support(
                                        theirs.data(),
                                        luma.data + (y * luma_stride) + x,
                                        quant_step,
                                        -quant_step,
                                        src_loc.data(),
                                        edge_clf
                                    );
                                    CHECK(
                                        nyav2::ccso_classify(
                                            luma,
                                            x,
                                            y,
                                            nyav2::ccso_sample_pos(luma_stride, support),
                                            quant_step,
                                            edge_clf
                                        )
                                        == theirs
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// An AV2_COMMON that holds only what `ccso_filter_block_hbd_wo_buf_4x4_c` reads: a grid of
// mode infos with a segment id each, and a lossless flag per segment. The shared luma/chroma
// tree makes every mode info its own chroma reference.
struct AvmModeInfo {
    int mi_cols = luma_width / 4;
    int mi_rows = luma_height / 4;
    std::unique_ptr<AV2_COMMON> cm = std::make_unique<AV2_COMMON>();
    std::vector<MB_MODE_INFO> infos;
    std::vector<MB_MODE_INFO*> grid;

    explicit AvmModeInfo(std::mt19937& rng)
        : infos(static_cast<size_t>(mi_cols * mi_rows))
        , grid(infos.size()) {
        std::uniform_int_distribution<int> segment(0, MAX_SEGMENTS - 1);
        std::uniform_int_distribution<int> flag(0, 1);
        for (size_t i = 0; i < infos.size(); ++i) {
            infos[i] = {};
            infos[i].segment_id = static_cast<uint8_t>(segment(rng) & 15);
            infos[i].chroma_ref_info.is_chroma_ref = 1;
            grid[i] = &infos[i];
        }
        for (int s = 0; s < MAX_SEGMENTS; ++s) {
            cm->features.lossless_segment[s] = flag(rng);
        }
        cm->mi_params.mi_grid_base = grid.data();
        cm->mi_params.mi_stride = mi_cols;
        cm->mi_params.mi_rows = mi_rows;
        cm->mi_params.mi_cols = mi_cols;
        cm->seq_params.enable_sdp = 0;
        cm->seq_params.monochrome = 0;
    }

    // Lossless map of the minimum blocks of the plane block at {x, y}: the spec's
    // LosslessArray at the segment of the mode info that covers each minimum block.
    [[nodiscard]] std::vector<uint8_t> lossless_map(
        int x,
        int y,
        int width,
        int height,
        int sub_x,
        int sub_y
    ) const {
        int const min_w = 4 >> sub_x;
        int const min_h = 4 >> sub_y;
        int const cols = (width + min_w - 1) / min_w;
        int const rows = (height + min_h - 1) / min_h;
        std::vector<uint8_t> map(static_cast<size_t>(cols * rows));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int const mi_row = ((y + (r * min_h)) << sub_y) >> 2;
                int const mi_col = ((x + (c * min_w)) << sub_x) >> 2;
                MB_MODE_INFO const* const info =
                    grid[static_cast<size_t>((mi_row * mi_cols) + mi_col)];
                map[static_cast<size_t>((r * cols) + c)] =
                    cm->features.lossless_segment[info->segment_id] != 0 ? 1 : 0;
            }
        }
        return map;
    }
};

// Runs AVM and our kernels over every block of the plane and compares the results.
void check_blocks(
    std::mt19937& rng,
    AvmModeInfo& modes,
    CcsoBlockParams const& params,
    CcsoOffsets const& offsets,
    Kind luma_kind,
    Kind plane_kind
) {
    int const max = nyav2::max_sample(params.depth);
    Frame frame(params.sub_x, params.sub_y);
    make_luma(rng, frame, luma_kind, max, (2 * params.quant_step) + 3);
    fill(rng, plane_kind, max, 40, frame.plane);

    std::array<int, 2> src_loc{};
    derive_ccso_sample_pos(
        src_loc.data(),
        luma_stride,
        static_cast<uint8_t>(params.filter_support)
    );
    int const shift_bits = nyav2::bit_count(params.depth) - params.max_band_log2;
    bool const single_band = params.max_band_log2 == 0;
    int const w = frame.plane_width;
    int const h = frame.plane_height;

    // AVM's convention: `src_y` and `dst` are advanced to the block's row, and x stays absolute.
    auto run_avm = [&](int variant) {
        std::vector<uint16_t> out = frame.plane;
        std::array<int, 2> src_cls{};
        for (int y = 0; y < h; y += block_size) {
            uint16_t const* const src = frame.luma_origin() + ((y << params.sub_y) * luma_stride);
            uint16_t* const dst = out.data() + (y * w);
            for (int x = 0; x < w; x += block_size) {
                switch (variant) {
                case 0:
                    ccso_filter_block_hbd_wo_buf_c(
                        src,
                        dst,
                        x,
                        y,
                        w,
                        h,
                        src_cls.data(),
                        offsets.data(),
                        luma_stride,
                        w,
                        params.sub_x,
                        params.sub_y,
                        params.quant_step,
                        -params.quant_step,
                        src_loc.data(),
                        nyav2::max_sample(params.depth),
                        block_size,
                        block_size,
                        single_band,
                        static_cast<uint8_t>(shift_bits),
                        params.edge_clf,
                        params.bo_only ? 1 : 0
                    );
                    break;
                case 1:
                    ccso_filter_block_hbd_wo_buf_bo_only_c(
                        src,
                        dst,
                        x,
                        y,
                        w,
                        h,
                        offsets.data(),
                        luma_stride,
                        w,
                        params.sub_x,
                        params.sub_y,
                        nyav2::max_sample(params.depth),
                        block_size,
                        block_size,
                        single_band,
                        static_cast<uint8_t>(shift_bits)
                    );
                    break;
                default: {
                    // The 4x4 variant keeps its own state in `cm`, set up once.
                    modes.cm->features.has_lossless_segment = 1;
                    ccso_filter_block_hbd_wo_buf_4x4_c(
                        modes.cm.get(),
                        src,
                        dst,
                        0,
                        0,
                        x,
                        y,
                        w,
                        h,
                        src_cls.data(),
                        offsets.data(),
                        luma_stride,
                        w,
                        params.sub_x,
                        params.sub_y,
                        params.quant_step,
                        -params.quant_step,
                        src_loc.data(),
                        nyav2::max_sample(params.depth),
                        block_size,
                        block_size,
                        single_band,
                        static_cast<uint8_t>(shift_bits),
                        params.edge_clf,
                        params.bo_only ? 1 : 0,
                        params.sub_x == 0 && params.sub_y == 0 ? 0 : 1
                    );
                } break;
                }
            }
        }
        return out;
    };

    // Ours, with the same blocks.
    auto run_ours = [&](bool four_by_four) {
        std::vector<uint16_t> out = frame.plane;
        nyav2::PlaneView const plane(out.data(), w, w, h);
        for (int y = 0; y < h; y += block_size) {
            for (int x = 0; x < w; x += block_size) {
                int const bw = std::min(block_size, w - x);
                int const bh = std::min(block_size, h - y);
                nyav2::PlaneView const dst = plane.subview(x, y, bw, bh);
                nyav2::ConstPlaneView const luma(
                    frame.luma_origin() + ((y << params.sub_y) * luma_stride) + (x << params.sub_x),
                    luma_stride,
                    bw << params.sub_x,
                    bh << params.sub_y
                );
                if (four_by_four) {
                    std::vector<uint8_t> const map =
                        modes.lossless_map(x, y, bw, bh, params.sub_x, params.sub_y);
                    int const cols = (bw + (4 >> params.sub_x) - 1) / (4 >> params.sub_x);
                    int const rows = (bh + (4 >> params.sub_y) - 1) / (4 >> params.sub_y);
                    nyav2::ccso_filter_block_4x4(
                        dst,
                        luma,
                        nyav2::BasicPlaneView<uint8_t const>(map.data(), cols, cols, rows),
                        offsets,
                        params
                    );
                } else {
                    nyav2::ccso_filter_block(dst, luma, offsets, params);
                }
            }
        }
        return out;
    };

    std::vector<uint16_t> const wo_buf = run_ours(false);
    CHECK(wo_buf == run_avm(0));
    if (params.bo_only) {
        CHECK(wo_buf == run_avm(1));
    }
    CHECK(run_ours(true) == run_avm(2));
}

void check_blocks_all(std::mt19937& rng) {
    AvmModeInfo modes(rng);
    for (BitDepth depth : depths) {
        for (auto const& [sub_x, sub_y] : subsamplings) {
            for (int support = 0; support < nyav2::ccso_filter_support_count; ++support) {
                for (auto const& quant_row : nyav2::ccso_quant_sz) {
                    for (int quant_step : quant_row) {
                        for (int max_band_log2 = 0; max_band_log2 <= 6; ++max_band_log2) {
                            for (int edge_clf = 0; edge_clf < 2; ++edge_clf) {
                                for (int bo_only = 0; bo_only < 2; ++bo_only) {
                                    CcsoBlockParams const params{
                                        .quant_step = quant_step,
                                        .filter_support = support,
                                        .max_band_log2 = max_band_log2,
                                        .edge_clf = edge_clf,
                                        .bo_only = bo_only != 0,
                                        .depth = depth,
                                        .sub_x = sub_x,
                                        .sub_y = sub_y,
                                    };
                                    // Narrow luma reaches every class; the other kinds reach
                                    // flat blocks and both ends of the range.
                                    CcsoOffsets const offsets = random_offsets(rng, edge_clf == 1);
                                    check_blocks(
                                        rng,
                                        modes,
                                        params,
                                        offsets,
                                        Kind::Narrow,
                                        Kind::Uniform
                                    );
                                    check_blocks(
                                        rng,
                                        modes,
                                        params,
                                        offsets,
                                        Kind::Uniform,
                                        Kind::Extremes
                                    );
                                    check_blocks(
                                        rng,
                                        modes,
                                        params,
                                        offsets,
                                        Kind::Flat,
                                        Kind::Narrow
                                    );
                                    check_blocks(
                                        rng,
                                        modes,
                                        params,
                                        offsets,
                                        Kind::Extremes,
                                        Kind::Extremes
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

} // namespace

int main() {
    std::mt19937 rng(20260528);
    check_tables();
    check_sample_pos();
    check_extend_border();
    check_classify(rng);
    check_blocks_all(rng);
    return check_result();
}
