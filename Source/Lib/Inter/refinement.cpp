#include "Inter/refinement.hpp"

#include "Common/divisor.hpp"
#include "Common/mv.hpp"
#include "Common/sample.hpp"
#include "Common/search_census.hpp"
#include "Inter/convolve.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/interp_filters.hpp"
#include "Inter/warp.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>

// Sums, positions and vectors are signed; their shifts are the spec's arithmetic shifts.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

namespace {

// The spec's GetMsb: FloorLog2 of a magnitude, 0 for 0.
int get_msb(int64_t value) {
    auto const magnitude = static_cast<uint64_t>(value < 0 ? -value : value);
    return magnitude == 0 ? 0 : std::bit_width(magnitude) - 1;
}

} // namespace

void opfl_difference(
    ConstPlaneView pred0,
    ConstPlaneView pred1,
    OpflDistances dist,
    OpflView tmp,
    OpflView pdiff,
    BitDepth depth
) {
    int const shift = bit_count(depth) - 8;
    for (int r = 0; r < tmp.height; ++r) {
        auto const p0 = pred0.row(r);
        auto const p1 = pred1.row(r);
        auto const t = tmp.row(r);
        auto const d = pdiff.row(r);
        for (int c = 0; c < tmp.width; ++c) {
            auto const i = static_cast<size_t>(c);
            int const src0 = p0[i];
            int const src1 = p1[i];
            t[i] =
                static_cast<OpflValue>(round2_signed((dist.d0 * src0) - (dist.d1 * src1), shift));
            d[i] = static_cast<OpflValue>(round2_signed(src0 - src1, shift));
        }
    }
}

namespace {

// The gradient at `pos` of a line of `tmp` read through `at`: the stencil's samples are
// clamped to the gradient unit [start, end], and a stencil cut at the unit's edge doubles.
template<typename At>
int64_t gradient(At at, int pos, int length) {
    int const start = (pos >> 4) << 4;
    int const end = std::min(start + opfl_grad_unit, length) - 1;
    int const prev = std::max(pos - 1, start);
    int const prev2 = std::max(pos - 2, start);
    int const next = std::min(pos + 1, end);
    int const next2 = std::min(pos + 2, end);
    int64_t temp = (42 * (at(next) - at(prev))) - (5 * (at(next2) - at(prev2)));
    if (pos + 1 > end || pos - 1 < start) {
        temp *= 2;
    }
    return round2_signed(temp, 7);
}

static_assert(opfl_grad_unit == 1 << 4);

} // namespace

void opfl_gradients(ConstOpflView tmp, OpflView x_grad, OpflView y_grad) {
    for (int i = 0; i < tmp.height; ++i) {
        auto const line = tmp.row(i);
        for (int j = 0; j < tmp.width; ++j) {
            auto const along_row = [&](int c) {
                return int64_t{line[static_cast<size_t>(c)]};
            };
            auto const along_column = [&](int r) {
                return int64_t{tmp.row(r)[static_cast<size_t>(j)]};
            };
            x_grad.row(i)[static_cast<size_t>(j)] =
                static_cast<OpflValue>(gradient(along_row, j, tmp.width));
            y_grad.row(i)[static_cast<size_t>(j)] =
                static_cast<OpflValue>(gradient(along_column, i, tmp.height));
        }
    }
}

namespace {

// divide_and_round_array: sol / den with `shift` more fractional bits, for den > 0, by the
// reciprocal of 7.13.3.22.
std::array<int64_t, 2> divide_and_round(std::array<int64_t, 2> sol, int64_t den, int shift) {
    int den_shift = 0;
    int64_t inv_den = 1;
    if (den != 1) {
        detail::warp::Divisor const divisor = detail::warp::resolve_divisor(den);
        den_shift = divisor.shift;
        inv_den = divisor.factor;
    }
    int const inv_den_msb = get_msb(inv_den);
    std::array<int64_t, 2> result{};
    for (size_t i = 0; i < 2; ++i) {
        if (sol[i] == 0) {
            continue;
        }
        bool const positive = sol[i] > 0;
        int64_t tmp = positive ? sol[i] : -sol[i];
        int const red_bits = std::max(0, get_msb(tmp) + inv_den_msb + 4 - max_ls_bits);
        if (red_bits > 0) {
            tmp = round2_signed(tmp, red_bits);
        }
        int const inc_bits = shift + red_bits - den_shift;
        if (inc_bits <= -31) {
            tmp = round2_signed(round2_signed(tmp, -inc_bits - 30) * inv_den, 30);
        } else {
            int64_t const mult = tmp * inv_den;
            tmp = inc_bits >= 0 ? mult << inc_bits : round2_signed(mult, -inc_bits);
        }
        result[i] = positive ? tmp : -tmp;
    }
    return result;
}

} // namespace

std::optional<MvPair> opfl_solve(
    ConstOpflView x_grad,
    ConstOpflView y_grad,
    ConstOpflView pdiff,
    OpflDistances dist
) {
    int const n = x_grad.width;
    int64_t su2 = 0;
    int64_t sv2 = 0;
    int64_t suv = 0;
    int64_t suw = 0;
    int64_t svw = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            auto const k = static_cast<size_t>(j);
            int64_t const u = x_grad.row(i)[k];
            int64_t const v = y_grad.row(i)[k];
            int64_t const w = pdiff.row(i)[k];
            su2 += u * u;
            suv += u * v;
            sv2 += v * v;
            suw += u * w;
            svw += v * w;
        }
    }
    su2 += int64_t{n} * n;
    sv2 += int64_t{n} * n;

    int const msb_su2 = 1 + get_msb(su2);
    int const msb_sv2 = 1 + get_msb(sv2);
    int const msb_suv = 1 + get_msb(suv);
    int const msb_suw = 1 + get_msb(suw);
    int const msb_svw = 1 + get_msb(svw);
    int const max_mult_msb = std::max({
        msb_su2 + msb_sv2,
        msb_sv2 + msb_suw,
        msb_suv + msb_svw,
        msb_su2 + msb_svw,
        msb_suv + msb_suw,
    });
    int const redbit = std::max(0, max_mult_msb - max_ls_bits + 3) >> 1;
    su2 = round2_signed(su2, redbit);
    sv2 = round2_signed(sv2, redbit);
    suv = round2_signed(suv, redbit);
    suw = round2_signed(suw, redbit);
    svw = round2_signed(svw, redbit);
    int64_t const det = (su2 * sv2) - (suv * suv);
    if (det <= 0) {
        return std::nullopt;
    }

    std::array<int64_t, 2> const sol = divide_and_round(
        {(sv2 * suw) - (suv * svw), (su2 * svw) - (suv * suw)},
        det,
        mv_refine_prec_bits - 1
    );
    int64_t const vx = -sol[0];
    int64_t const vy = -sol[1];
    auto const limit = [](int64_t v) {
        return static_cast<int32_t>(
            std::clamp<int64_t>(v, -opfl_mv_delta_limit, opfl_mv_delta_limit)
        );
    };
    return MvPair{
        Mv{.row = limit(vy * dist.d0), .col = limit(vx * dist.d0)},
        Mv{.row = limit(vy * dist.d1), .col = limit(vx * dist.d1)},
    };
}

int refinemv_sad(ConstPlaneView pred0, ConstPlaneView pred1, BitDepth depth) {
    int sad = 0;
    for (int r = 0; r < pred0.height; r += 2) {
        auto const p0 = pred0.row(r);
        auto const p1 = pred1.row(r);
        for (int c = 0; c < pred0.width; ++c) {
            auto const i = static_cast<size_t>(c);
            sad += std::abs(int{p0[i]} - int{p1[i]});
        }
    }
    return sad >> (bit_count(depth) - 8);
}

namespace {

constexpr int max_refinemv_source = refinemv_tile_side + (4 * refinemv_search_range);

// 7.13.3.6, Refinemv_Neighbors: { dy, dx }.
constexpr auto refinemv_neighbors = std::to_array<std::array<int, 2>>({
    {-2, -2}, {-2, -1}, {-2, 0}, {-2, 1}, {-2, 2}, {-1, -2}, {-1, -1}, {-1, 0},
    {-1, 1},  {-1, 2},  {0, -2}, {0, -1}, {0, 1},  {0, 2},   {1, -2},  {1, -1},
    {1, 0},   {1, 1},   {1, 2},  {2, -2}, {2, -1}, {2, 0},   {2, 1},   {2, 2},
});
static_assert(refinemv_neighbors.size() == 24);

using Areas = std::optional<std::array<InterReferenceArea, 2>>;

// The reference a prediction reads, restricted to `area` when there is one (useRefArea): the
// subview of the area, with the position counted from its top-left sample.
struct Source {
    ConstPlaneView view;
    InterPosition position;
};

Source restrict_to(
    ConstPlaneView reference,
    InterPosition position,
    Areas const& areas,
    size_t list
) {
    if (!areas) {
        return {.view = reference, .position = position};
    }
    InterReferenceArea const& area = (*areas)[list];
    return {
        .view = reference.subview(
            area.first_x,
            area.first_y,
            area.last_x - area.first_x + 1,
            area.last_y - area.first_y + 1
        ),
        .position = {
            .x = position.x - (area.first_x << scale_subpel_bits),
            .y = position.y - (area.first_y << scale_subpel_bits),
        },
    };
}

// A part of the block: offset (j, i) from its top-left sample, w by h samples.
struct Part {
    int j = 0;
    int i = 0;
    int w = 0;
    int h = 0;
};

class Refiner {
  public:
    Refiner(
        RefinedCompoundBlock const& block,
        RefinedMvs& mvs,
        InterPredView pred0,
        InterPredView pred1
    )
        : block_(block)
        , mvs_(mvs)
        , preds_{pred0, pred1}
        , chroma_(block.chroma) {}

    // 7.13.3.1, the parts of a block that is not TIP.
    void run() {
        if (block_.refinemv) {
            int const tw = std::min(block_.width, refinemv_tile_side >> block_.sub.x);
            int const th = std::min(block_.height, refinemv_tile_side >> block_.sub.y);
            for (int i = 0; i < block_.height; i += th) {
                for (int j = 0; j < block_.width; j += tw) {
                    predict_refinemv(j, i, tw, th);
                }
            }
        } else {
            predict_block(0, 0, block_.width, block_.height, block_.mvs, std::nullopt);
        }
    }

  private:
    [[nodiscard]] InterPosition position(int x, int y, Mv mv, MvUnit unit) const {
        return inter_position(x, y, mv, unit, block_.sub);
    }

    // 7.13.3.4 and 7.13.3.5: the areas of both references for a block at (x, y) with `mvs`.
    [[nodiscard]] std::array<InterReferenceArea, 2> ref_areas(
        int x,
        int y,
        int w,
        int h,
        MvPair const& mvs
    ) const {
        std::array<InterReferenceArea, 2> areas{};
        for (size_t list = 0; list < 2; ++list) {
            ConstPlaneView const& ref = block_.references[list];
            areas[list] = inter_reference_area(
                position(x, y, mvs[list], MvUnit::EighthLuma),
                w,
                h,
                ref.width,
                ref.height
            );
        }
        return areas;
    }

    // The luma unit of the block's 4x4 grid that holds the plane offset (j, i).
    [[nodiscard]] size_t unit(int j, int i) const {
        return RefinedMvs::index(i >> (2 - block_.sub.y), j >> (2 - block_.sub.x));
    }

    // 7.13.3.3 for the tile at offset (j, i): the search (luma) or luma's vectors (chroma),
    // then the block process with the tile's reference areas.
    void predict_refinemv(int j, int i, int w, int h) {
        int const x = block_.x + j;
        int const y = block_.y + i;
        auto const areas = ref_areas(x, y, w, h, block_.mvs);
        MvPair offset_mvs{};
        if (!chroma_) {
            offset_mvs = refine_tile(x, y, w, h, areas);
            for (int i2 = i; i2 < i + h; i2 += 4) {
                for (int j2 = j; j2 < j + w; j2 += 4) {
                    mvs_.refine[unit(j2, i2)] = offset_mvs;
                }
            }
        } else {
            offset_mvs = mvs_.refine[unit(j, i)];
        }
        predict_block(j, i, w, h, offset_mvs, areas);
    }

    [[nodiscard]] MvPair refine_tile(
        int x,
        int y,
        int w,
        int h,
        std::array<InterReferenceArea, 2> const& areas
    ) const {
        auto const search = [&] {
            auto const [dx, dy] = search_refinemv(x, y, w, h, areas);
            return offset_refinemv(block_.mvs, dx, dy);
        };
        if (block_.memo == nullptr) {
            return search();
        }
        RefinemvMemo::Key const key{
            .references = {block_.references[0].data, block_.references[1].data},
            .mvs = block_.mvs,
            .x = x,
            .y = y,
            .width = w,
            .height = h,
            .keep_centre = block_.keep_centre,
        };
        auto& tiles = block_.memo->tiles;
        size_t const tile_index = (static_cast<size_t>(y / 8) * 32) + static_cast<size_t>(x / 8);
        size_t hash = (tile_index * 2) + static_cast<size_t>(key.keep_centre);
        for (Mv const mv : key.mvs) {
            hash = (hash * 31) + static_cast<size_t>(mv.row);
            hash = (hash * 31) + static_cast<size_t>(mv.col);
        }
        auto& slot = tiles[hash % tiles.size()];
        if (slot.key == key) {
            census<"refine_tile_hit">();
            return slot.result;
        }
        slot = {.key = key, .result = search()};
        return slot.result;
    }

    static MvPair offset_refinemv(MvPair const& src, int dx, int dy) {
        return {
            Mv{.row = src[0].row + (dy * 8), .col = src[0].col + (dx * 8)},
            Mv{.row = src[1].row - (dy * 8), .col = src[1].col - (dx * 8)},
        };
    }

    // 7.13.3.6. The spec predicts the expanded block once per offset; this predicts one block
    // 2 samples larger on each side per reference and reads the offsets as windows of it. A
    // prediction sample depends only on its reference position and the area, which clips
    // both alike, so the windows are the spec's predictions.
    [[nodiscard]] std::array<int, 2> search_refinemv(
        int x,
        int y,
        int w,
        int h,
        std::array<InterReferenceArea, 2> const& areas
    ) const {
        for (Mv const mv : block_.mvs) {
            for (int const t : {mv.row, mv.col}) {
                if (t - (4 * 8) < mv_low + 1 || t + (2 * 8) > mv_upp - 1) {
                    return {0, 0};
                }
            }
        }
        int const ext_w = w + (2 * refinemv_search_range);
        int const ext_h = h + (2 * refinemv_search_range);
        int const src_w = ext_w + (2 * refinemv_search_range);
        int const src_h = ext_h + (2 * refinemv_search_range);
        constexpr int margin = 2 * refinemv_search_range;
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
        [[gnu::uninitialized]] std::array<
            std::array<Sample, static_cast<size_t>(max_refinemv_source) * max_refinemv_source>,
            2> buffers;
        std::array<ConstPlaneView, 2> sources{};
        for (size_t list = 0; list < 2; ++list) {
            InterPosition start = position(x, y, block_.mvs[list], MvUnit::EighthLuma);
            start.x -= margin << scale_subpel_bits;
            start.y -= margin << scale_subpel_bits;
            Source const src = restrict_to(block_.references[list], start, areas, list);
            PlaneView const out(buffers[list].data(), src_w, src_w, src_h);
            predict_inter(
                src.view,
                src.position,
                InterpFilter::Bilinear,
                out,
                block_.depth,
                block_.kernels.convolve
            );
            sources[list] = out;
        }
        auto const sad = [&](int dx, int dy) {
            constexpr int centre = refinemv_search_range;
            return block_.kernels.refinemv_sad(
                sources[0].subview(centre + dx, centre + dy, ext_w, ext_h),
                sources[1].subview(centre - dx, centre - dy, ext_w, ext_h),
                block_.depth
            );
        };

        bool const allow_centre = block_.keep_centre;
        int best_dx = 0;
        int best_dy = 0;
        int best_sad = 0;
        int const threshold = (ext_w * ext_h) << 1;
        if (allow_centre) {
            best_sad = sad(0, 0);
            best_sad -= best_sad >> 3;
            if (best_sad < threshold) {
                return {0, 0};
            }
        }
        for (size_t idx = 0; idx < refinemv_neighbors.size(); ++idx) {
            int const try_dy = refinemv_neighbors[idx][0];
            int const try_dx = refinemv_neighbors[idx][1];
            int const s = sad(try_dx, try_dy);
            if ((idx == 0 && !allow_centre) || s < best_sad) {
                best_dy = try_dy;
                best_dx = try_dx;
                best_sad = s;
            }
        }
        return {best_dx, best_dy};
    }

    // 7.13.3.7 for the part at offset (j, i) with vectors `mvs` (1/8 luma).
    void predict_block(int j, int i, int w, int h, MvPair const& mvs, Areas const& areas) {
        if (!chroma_ && block_.optflow) {
            for (int i2 = 0; i2 < h; i2 += 4) {
                for (int j2 = 0; j2 < w; j2 += 4) {
                    size_t const k = unit(j + j2, i + i2);
                    for (size_t list = 0; list < 2; ++list) {
                        mvs_.opfl[k][list] = Mv{.row = mvs[list].row * 2, .col = mvs[list].col * 2};
                        mvs_.delta[k][list] = Mv{};
                    }
                }
            }
        }
        if (block_.optflow) {
            predict_optflow_block(j, i, w, h, mvs, areas);
        } else {
            predict_subblock({.j = j, .i = i, .w = w, .h = h}, mvs, MvUnit::EighthLuma, areas);
        }
    }

    // 7.13.3.8 outside TIP.
    void predict_optflow_block(int j, int i, int w, int h, MvPair const& mvs, Areas const& areas) {
        int const luma_n = (h << block_.sub.y) <= 8 && (w << block_.sub.x) <= 8 ? 4 : 8;
        int const sw = std::max(4, luma_n >> block_.sub.x);
        int const sh = std::max(4, luma_n >> block_.sub.y);
        if (!chroma_) {
            get_optflow_based_mv({.j = j, .i = i, .w = w, .h = h}, luma_n, mvs, areas);
        }
        bool const set_area = !areas && (chroma_ || (sh == 8 && sw == 8));
        for (int i2 = 0; i2 < h; i2 += sh) {
            for (int j2 = 0; j2 < w; j2 += sw) {
                Areas const sub_areas =
                    set_area ? Areas{ref_areas(block_.x + j + j2, block_.y + i + i2, sw, sh, mvs)}
                             : areas;
                predict_subblock(
                    {.j = j + j2, .i = i + i2, .w = sw, .h = sh},
                    mvs_.opfl[unit(j + j2, i + i2)],
                    MvUnit::SixteenthLuma,
                    sub_areas
                );
            }
        }
    }

    // 7.13.3.9 to 7.13.3.13 for the luma part at offset (j, i). The gradient stencil and every
    // optical flow block lie inside one `opfl_grad_unit` square, so the work goes one square
    // at a time; each square's bilinear predictions are windows of the spec's whole-part
    // predictions (a prediction sample depends only on its reference position).
    void get_optflow_based_mv(Part part, int n, MvPair const& mvs, Areas const& areas) {
        auto const [j, i, w, h] = part;
        std::optional<OpflDistances> const dist =
            opfl_distances(block_.distances[0], block_.distances[1]);
        if (!dist) {
            return;
        }
        constexpr int side = opfl_grad_unit;
        constexpr auto area = static_cast<size_t>(side) * side;
        std::array<std::array<Sample, area>, 2> pred{};
        std::array<OpflValue, area> tmp{};
        std::array<OpflValue, area> pdiff{};
        std::array<OpflValue, area> x_grad{};
        std::array<OpflValue, area> y_grad{};
        for (int ui = 0; ui < h; ui += side) {
            for (int uj = 0; uj < w; uj += side) {
                int const uw = std::min(side, w - uj);
                int const uh = std::min(side, h - ui);
                std::array<ConstPlaneView, 2> preds{};
                for (size_t list = 0; list < 2; ++list) {
                    InterPosition const start = position(
                        block_.x + j + uj,
                        block_.y + i + ui,
                        mvs[list],
                        MvUnit::EighthLuma
                    );
                    Source const src = restrict_to(block_.references[list], start, areas, list);
                    PlaneView const out(pred[list].data(), uw, uw, uh);
                    predict_inter(
                        src.view,
                        src.position,
                        InterpFilter::Bilinear,
                        out,
                        block_.depth,
                        block_.kernels.convolve
                    );
                    preds[list] = out;
                }
                OpflView const t(tmp.data(), uw, uw, uh);
                OpflView const d(pdiff.data(), uw, uw, uh);
                OpflView const gx(x_grad.data(), uw, uw, uh);
                OpflView const gy(y_grad.data(), uw, uw, uh);
                block_.kernels.opfl_difference(preds[0], preds[1], *dist, t, d, block_.depth);
                block_.kernels.opfl_gradients(t, gx, gy);
                for (int bi = 0; bi < uh; bi += n) {
                    for (int bj = 0; bj < uw; bj += n) {
                        std::optional<MvPair> const delta = opfl_solve(
                            gx.subview(bj, bi, n, n),
                            gy.subview(bj, bi, n, n),
                            d.subview(bj, bi, n, n),
                            *dist
                        );
                        if (!delta) {
                            continue;
                        }
                        size_t const k = unit(j + uj + bj, i + ui + bi);
                        mvs_.delta[k] = *delta;
                        for (size_t list = 0; list < 2; ++list) {
                            auto const refine = [&](int32_t component, int32_t offset) {
                                return static_cast<int32_t>(std::clamp<int64_t>(
                                    (int64_t{component} * 2) + offset,
                                    opfl_mv_min,
                                    opfl_mv_max
                                ));
                            };
                            mvs_.opfl[k][list] = Mv{
                                .row = refine(mvs[list].row, (*delta)[list].row),
                                .col = refine(mvs[list].col, (*delta)[list].col),
                            };
                        }
                    }
                }
            }
        }
    }

    // 7.13.3.14 for isCompound 1 with useRefinemv or useOptflowRefinement: both predictions
    // of the part at offset (j, i) with EIGHTTAP_SHARP, into Preds.
    void predict_subblock(Part part, MvPair const& mvs, MvUnit unit, Areas const& areas) {
        auto const [j, i, w, h] = part;
        for (size_t list = 0; list < 2; ++list) {
            InterPosition const start = position(block_.x + j, block_.y + i, mvs[list], unit);
            Source const src = restrict_to(block_.references[list], start, areas, list);
            predict_inter_compound(
                src.view,
                src.position,
                InterpFilter::EightTapSharp,
                preds_[list].subview(j, i, w, h),
                block_.depth,
                block_.kernels.convolve
            );
        }
    }

    RefinedCompoundBlock const& block_;
    RefinedMvs& mvs_;
    std::array<InterPredView, 2> preds_;
    bool chroma_;
};

} // namespace

void predict_refined_compound(
    RefinedCompoundBlock const& block,
    RefinedMvs& mvs,
    InterPredView pred0,
    InterPredView pred1
) {
    Refiner(block, mvs, pred0, pred1).run();
}

BawpParams bawp_params(
    ConstPlaneView current,
    ConstPlaneView reference,
    BawpBlock const& block,
    BawpAlpha mode,
    int alpha
) {
    int const bw = std::min(block.plane_width - block.x, block.width);
    int const bh = std::min(block.plane_height - block.y, block.height);
    int const limit = block.chroma ? 8 : 16;
    int const bw2 = std::min(limit, bw);
    int const bh2 = std::min(limit, bh);
    // The spec maps only 12 to 8 (width = bw2 == 12 ? 8 : bw2); a chroma side of 2 or 6 then
    // gives a step of 0 and the spec's loop never ends. This rounds as AVM's blk_size_log2_bawp
    // does, which equals the spec on every side the spec handles: below 3 no template, then 4, 8
    // and 16. Sides are even, so the rounding never goes up and AVM's padding never applies.
    auto const template_side = [](int side) {
        if (side < 3) {
            return 0;
        }
        if (side < 7) {
            return 4;
        }
        return side < 13 ? 8 : 16;
    };
    int const width = template_side(bw2);
    int const height = template_side(bh2);
    bool const above = block.above && width > 0;
    bool const left = block.left && height > 0;

    int num_up = 0;
    int num_left = 0;
    if (above && left) {
        if (width == 16 && height == 16) {
            num_up = 16;
            num_left = 16;
        } else if (width > 4 && height > 4) {
            num_up = 8;
            num_left = 8;
        } else if (width < 16 && height < 16) {
            num_up = 4;
            num_left = 4;
        } else if (width == 16) {
            num_up = 16;
        } else {
            num_left = 16;
        }
    } else if (above) {
        num_up = width;
    } else if (left) {
        num_left = height;
    }

    int64_t sum_x = 0;
    int64_t sum_y = 0;
    int64_t sum_xx = 0;
    int64_t sum_xy = 0;
    int count = 0;
    auto const add = [&](int64_t recon, int64_t ref) {
        sum_x += ref;
        sum_y += recon;
        sum_xy += ref * recon;
        sum_xx += ref * ref;
    };
    if (num_up > 0) {
        int const step = width / num_up;
        auto const recon_row = current.row(block.y - 1);
        auto const ref_row = reference.row(block.ref_y - 1);
        for (int i = step >> 1; i < width; i += step) {
            int const x = block.x + i;
            int const ref_x = block.ref_x + i;
            add(recon_row[static_cast<size_t>(x)], ref_row[static_cast<size_t>(ref_x)]);
        }
        count += num_up;
    }
    if (num_left > 0) {
        int const step = height / num_left;
        for (int i = step >> 1; i < height; i += step) {
            add(current.row(block.y + i)[static_cast<size_t>(block.x - 1)],
                reference.row(block.ref_y + i)[static_cast<size_t>(block.ref_x - 1)]);
        }
        count += num_left;
    }

    BawpParams params;
    if (mode == BawpAlpha::Chroma) {
        params.alpha = count == 0 ? 1 << bawp_shift : alpha;
    } else if (mode == BawpAlpha::Explicit) {
        params.alpha = alpha;
    } else if (count > 0) {
        int64_t const nor = sum_xy - (sum_x * sum_y / count);
        int64_t const der = sum_xx - (sum_x * sum_x / count);
        if (der != 0 && nor != 0) {
            int const resolved =
                resolve_division(static_cast<int32_t>(nor), static_cast<int32_t>(der), bawp_shift);
            params.alpha = resolved == 0 ? 1 << bawp_shift : resolved;
        }
    }
    if (count > 0) {
        params.beta = static_cast<int>(((sum_y << bawp_shift) - (sum_x * params.alpha)) / count);
    }
    return params;
}

void apply_bawp(PlaneView prediction, BawpParams params, BitDepth depth) {
    int64_t const max_value = max_sample(depth);
    for (int r = 0; r < prediction.height; ++r) {
        for (Sample& s : prediction.row(r)) {
            int64_t const v = ((int64_t{s} * params.alpha) + params.beta) >> bawp_shift;
            s = static_cast<Sample>(std::clamp<int64_t>(v, 0, max_value));
        }
    }
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
