#include "Codec/global_motion.hpp"

#include "Codec/picture_control.hpp"
#include "Codec/rd_cost.hpp"
#include "Codec/tpl.hpp"
#include "Common/order_hint.hpp"
#include "Inter/warp.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <inplace_vector>
#include <limits>
#include <optional>

namespace nyav2 {

namespace {

struct Transform {
    double tx = 0;
    double ty = 0;
    double a = 0;
    double b = 0;
    double c = 0;
    double d = 0;

    [[nodiscard]] double residual(MotionMatch p) const {
        double const x = tx + (a * p.x) + (b * p.y) - p.dx;
        double const y = ty + (c * p.x) + (d * p.y) - p.dy;
        return (x * x) + (y * y);
    }
};

// The affine least squares system after eliminating the two translations.
// For rotation/zoom the two remaining columns are orthogonal.
struct Fit {
    int count = 0;
    double x = 0, y = 0, u = 0, v = 0;
    double xx = 0, xy = 0, yy = 0, xu = 0, yu = 0, xv = 0, yv = 0;

    void add(MotionMatch p) {
        ++count;
        x += p.x;
        y += p.y;
        u += p.dx;
        v += p.dy;
        xx += p.x * p.x;
        xy += p.x * p.y;
        yy += p.y * p.y;
        xu += p.x * p.dx;
        yu += p.y * p.dx;
        xv += p.x * p.dy;
        yv += p.y * p.dy;
    }

    [[nodiscard]] std::optional<Transform> solve(bool affine) const {
        if (count < (affine ? 3 : 2)) {
            return std::nullopt;
        }
        double const sxx = xx - (x * x / count);
        double const syy = yy - (y * y / count);
        double const sxy = xy - (x * y / count);
        double const sxu = xu - (x * u / count);
        double const syu = yu - (y * u / count);
        double const sxv = xv - (x * v / count);
        double const syv = yv - (y * v / count);
        Transform t;
        if (affine) {
            double const det = (sxx * syy) - (sxy * sxy);
            if (det < 1.0) {
                return std::nullopt;
            }
            t.a = ((syy * sxu) - (sxy * syu)) / det;
            t.b = ((sxx * syu) - (sxy * sxu)) / det;
            t.c = ((syy * sxv) - (sxy * syv)) / det;
            t.d = ((sxx * syv) - (sxy * sxv)) / det;
        } else {
            if (sxx + syy < 1.0) {
                return std::nullopt;
            }
            t.a = (sxu + syv) / (sxx + syy);
            t.b = (syu - sxv) / (sxx + syy);
            t.c = -t.b;
            t.d = t.a;
        }
        t.tx = (u - (t.a * x) - (t.b * y)) / count;
        t.ty = (v - (t.c * x) - (t.d * y)) / count;
        return t;
    }
};

// AV2 spec 5.18.9.2, read_global_param. Round the slopes first and
// re-centre the translation so the rounding error is shared by the edges.
GlobalMotionModel quantize(Transform t, Fit const& fit, GlobalMotionType type) {
    auto const slope = [](double s) {
        return static_cast<int>(std::round(std::clamp(s * 1024, -511.0, 511.0))) * 64;
    };
    auto const shift = [&](double sum, int a, int b) {
        double const value =
            (sum - (((fit.x * a) + (fit.y * b)) / warpedmodel_one)) * 8 / fit.count;
        return static_cast<int>(std::round(std::clamp(value, -16383.0, 16383.0))) * 8192;
    };
    int const a = slope(t.a);
    int const b = slope(t.b);
    int const c = slope(t.c);
    int const d = slope(t.d);
    WarpModel const model{
        {shift(fit.u, a, b), shift(fit.v, c, d), a + warpedmodel_one, b, c, d + warpedmodel_one},
    };
    if (!setup_shear(model).valid || (a == 0 && b == 0 && c == 0 && d == 0)) {
        return {};
    }
    return {.type = type, .params = model.params};
}

constexpr int match_columns = 12;
constexpr int match_rows = 8;
using Matches = std::inplace_vector<MotionMatch, size_t{match_columns} * match_rows>;

// Pick a corner per cell using contrast along both axes and diagonals.
int corner(ConstPlaneView src, int x, int y) {
    auto const i = static_cast<size_t>(x);
    auto const top = src.row(y - 2);
    auto const mid = src.row(y);
    auto const bottom = src.row(y + 2);
    return std::min(std::abs(mid[i + 2] - mid[i - 2]), std::abs(bottom[i] - top[i]))
           + std::min(std::abs(bottom[i + 2] - top[i - 2]), std::abs(bottom[i - 2] - top[i + 2]));
}

// Match a small patch by SAD on a two-pixel grid then refine to full
// and fractional pixels. Repeated textures need not give good matches,
// since fitting rejects inconsistent vectors.
std::optional<MotionMatch> match(
    ConstPlaneView src,
    ConstPlaneView ref,
    int x,
    int y,
    std::optional<TplMv> seed = std::nullopt
) {
    constexpr int outside = std::numeric_limits<int>::max() / 4;
    auto const sad = [&](int dx, int dy) {
        if (x + dx < 3 || x + dx >= ref.width - 3 || y + dy < 3 || y + dy >= ref.height - 3) {
            return outside;
        }
        int sum = 0;
        for (int j = -3; j <= 3; ++j) {
            auto const* s = src.row(y + j).data() + x;
            auto const* r = ref.row(y + j + dy).data() + x + dx;
            for (int i = -3; i <= 3; ++i) {
                sum += std::abs(s[i] - r[i]);
            }
        }
        return sum;
    };
    int u = seed ? seed->col : 0;
    int v = seed ? seed->row : 0;
    int best = sad(u, v);
    auto const search = [&](int cx, int cy, int radius, int step) {
        for (int dy = cy - radius; dy <= cy + radius; dy += step) {
            for (int dx = cx - radius; dx <= cx + radius; dx += step) {
                int const cost = sad(dx, dy);
                if (cost < best) {
                    best = cost;
                    u = dx;
                    v = dy;
                }
            }
        }
    };
    if (seed) {
        // Lookahead already located the patch on the source reference.
        // Adjust locally for reconstruction and fractional displacement.
        search(u, v, 1, 1);
    } else {
        search(0, 0, 24, 2);
        search(u, v, 2, 1);
    }
    auto const offset = [&](int neg, int pos) {
        if ((seed && (best == 0 || neg == outside || pos == outside)) || neg < best || pos < best
            || neg + pos == 2 * best) {
            return 0.0;
        }
        return 0.5 * (neg - pos) / (neg + pos - (2 * best));
    };
    if (best == outside || (!seed && (std::abs(u) > 24 || std::abs(v) > 24))) {
        return std::nullopt;
    }
    return MotionMatch{
        .x = static_cast<double>(x),
        .y = static_cast<double>(y),
        .dx = u + offset(sad(u - 1, v), sad(u + 1, v)),
        .dy = v + offset(sad(u, v - 1), sad(u, v + 1)),
    };
}

Matches find_matches(ConstPlaneView src, ConstPlaneView ref) {
    Matches out;
    for (int r = 0; r < match_rows; ++r) {
        for (int c = 0; c < match_columns; ++c) {
            int best = 0;
            int x = 0;
            int y = 0;
            for (int j = std::max(4, src.height * r / match_rows);
                 j < std::min(src.height - 4, src.height * (r + 1) / match_rows);
                 j += 4) {
                for (int i = std::max(4, src.width * c / match_columns);
                     i < std::min(src.width - 4, src.width * (c + 1) / match_columns);
                     i += 4) {
                    int const score = corner(src, i, j);
                    if (score > best) {
                        x = i;
                        y = j;
                        best = score;
                    }
                }
            }
            if (best > 0) {
                if (auto const p = match(src, ref, x, y)) {
                    out.push_back(*p);
                }
            }
        }
    }
    return out;
}

// Keep at most one observation in each cell of the corner matcher's grid.
// A detailed moving object should not outvote the rest of the picture just
// because it supplies more good matches. Use complete 16x16 blocks only.
[[nodiscard]] Matches lookahead_matches(
    TplStats const& stats,
    int64_t display_order,
    ConstPlaneView src,
    ConstPlaneView decoded
) {
    auto const found = std::ranges::find(stats.references, display_order);
    if (!stats.analysed || found == stats.references.end()) {
        return {};
    }
    auto const ref = found - stats.references.begin();
    std::array<uint32_t, Matches::capacity()> gains{};

    struct LocalMatch {
        int x = 0;
        int y = 0;
        TplMv mv{};
    };

    std::array<LocalMatch, Matches::capacity()> cells{};
    for (int row = 0; row < stats.height / tpl_block_side; ++row) {
        int const y = row * tpl_block_side;
        int const r = (y + (tpl_block_side / 2)) * match_rows / stats.height;
        for (int col = 0; col < stats.width / tpl_block_side; ++col) {
            int const index = (row * stats.cols) + col;
            TplBlock const& block = stats.blocks[static_cast<size_t>(index)];
            if (block.reference != ref || block.inter_cost > block.intra_cost / 2) {
                continue;
            }
            int const x = col * tpl_block_side;
            int const c = (x + (tpl_block_side / 2)) * match_columns / stats.width;
            int const slot = (r * match_columns) + c;
            auto const at = static_cast<size_t>(slot);
            uint32_t const gain = block.intra_cost - block.inter_cost;
            if (gain > gains[at]) {
                gains[at] = gain;
                cells[at] =
                    {.x = x + (tpl_block_side / 2), .y = y + (tpl_block_side / 2), .mv = block.mv};
            }
        }
    }
    Matches out;
    for (size_t i = 0; i < gains.size(); ++i) {
        if (gains[i] != 0) {
            auto const& cell = cells[i];
            if (auto const refined = match(src, decoded, cell.x, cell.y, cell.mv)) {
                out.push_back(*refined);
            }
        }
    }
    return out;
}

// Support for the quantized model, using the same 1.5 pixel radius as RANSAC.
// A local object or a narrow strip is insufficient evidence to skip matching.
[[nodiscard]] int distributed_inliers(
    GlobalMotionModel const& model,
    std::span<MotionMatch const> matches,
    int width,
    int height
) {
    auto const& p = model.params;
    constexpr double unit = 1.0 / warpedmodel_one;
    Transform const transform{
        .tx = p[0] * unit,
        .ty = p[1] * unit,
        .a = (p[2] * unit) - 1.0,
        .b = p[3] * unit,
        .c = p[4] * unit,
        .d = (p[5] * unit) - 1.0,
    };
    int count = 0;
    std::array<bool, 4> quadrants{};
    for (auto const& point : matches) {
        if (transform.residual(point) <= 2.25) {
            ++count;
            quadrants[(point.y * 2 >= height ? 2U : 0U) + (point.x * 2 >= width ? 1U : 0U)] = true;
        }
    }
    return std::ranges::count(quadrants, true) >= 3 ? count : 0;
}

// Evaluate on a regular grid of pixels independent of the selected corners.
// Bilinear sampling only ranks models.
int64_t error(ConstPlaneView src, ConstPlaneView ref, GlobalMotionModel const& model) {
    auto const& p = model.params;
    int64_t total = 0;
    for (int y = 2; y < src.height; y += 4) {
        auto const row = src.row(y);
        for (int x = 2; x < src.width; x += 4) {
            auto const project = [&](int a, int b, int t, int limit) {
                int64_t const position = (int64_t{a} * x) + (int64_t{b} * y) + t;
                return static_cast<int>(
                    std::clamp<int64_t>(round2(position, 12), 0, ((limit - 1) * 16) - 1)
                );
            };
            int const u = project(p[2], p[3], p[0], ref.width);
            int const v = project(p[4], p[5], p[1], ref.height);
            auto const horizontal = [&](int j) {
                auto const samples = ref.row(j);
                auto const i = static_cast<size_t>(u / 16);
                return ((16 - (u % 16)) * samples[i]) + ((u % 16) * samples[i + 1]);
            };
            int const pred = (((16 - (v % 16)) * horizontal(v / 16))
                              + ((v % 16) * horizontal((v / 16) + 1)) + 128)
                             / 256;
            int const diff = pred - row[static_cast<size_t>(x)];
            total += int64_t{diff} * diff;
        }
    }
    return total * 16;
}

} // namespace

GlobalMotionModel fit_global_motion(std::span<MotionMatch const> matches, GlobalMotionType type) {
    if (matches.size() < 8) {
        return {};
    }
    bool const affine = type == GlobalMotionType::Affine;
    uint32_t random = 17;
    double best = std::numeric_limits<double>::max();
    Transform winner;
    for (int trial = 0; trial < 128; ++trial) {
        Fit subset;
        for (int i = 0; i < (affine ? 3 : 2); ++i) {
            random = (random * 1664525U) + 1013904223U;
            subset.add(matches[(random >> 8U) % matches.size()]);
        }
        if (auto const model = subset.solve(affine)) {
            double score = 0;
            for (auto const p : matches) {
                score += std::min(2.25, model->residual(p));
            }
            if (score < best) {
                best = score;
                winner = *model;
            }
        }
    }
    for (double const threshold : {2.25, 1.0}) {
        Fit fit;
        for (auto const p : matches) {
            if (winner.residual(p) <= threshold) {
                fit.add(p);
            }
        }
        auto const refined = fit.solve(affine);
        if (!refined || fit.count < 8 || std::cmp_less(fit.count * 4, matches.size())) {
            return {};
        }
        winner = *refined;
        if (threshold == 1.0) {
            return quantize(winner, fit, type);
        }
    }
    return {};
}

// AV2 spec 5.18.9.3-5, signed subexponential code around the identity.
int global_motion_bits(GlobalMotionModel const& model) {
    if (model.type == GlobalMotionType::Identity) {
        return 1;
    }
    int bits = 2;
    size_t const count = model.type == GlobalMotionType::RotZoom ? 4 : 6;
    for (size_t i = 0; i < count; ++i) {
        int const value = (model.params[i] - default_warp_params[i]) / (i < 2 ? 8192 : 64);
        int const symbol = (2 * std::abs(value)) - (value < 0 ? 1 : 0);
        int const symbols = i < 2 ? 32767 : 1023;
        int start = 0;
        for (int j = 0;; ++j) {
            int const width = 3 + std::max(0, j - 1);
            int const range = static_cast<int>(1U << static_cast<unsigned>(width));
            if (symbols <= start + (3 * range)) {
                int const remaining = symbols - start;
                int const n = std::bit_width(static_cast<unsigned>(remaining - 1));
                int const short_count =
                    static_cast<int>(1U << static_cast<unsigned>(n)) - remaining;
                bits += n - (symbol - start < short_count ? 1 : 0);
                break;
            }
            ++bits;
            if (symbol < start + range) {
                bits += width;
                break;
            }
            start += range;
        }
    }
    return bits;
}

GlobalMotionModel estimate_global_motion(
    ConstPlaneView src,
    ConstPlaneView ref,
    int64_t rdmult,
    int overhead,
    GlobalMotionHints hints
) {
    if (src.width < 32 || src.height < 32) {
        return {};
    }
    auto const cost = [&](GlobalMotionModel const& model, int bits) {
        return rd_cost(
            rdmult,
            {.value = bits * rate_per_bit},
            pixel_distortion(error(src, ref, model))
        );
    };
    GlobalMotionModel best;
    std::optional<RdCost> limit;
    bool supported = false;
    auto const consider = [&](std::span<MotionMatch const> matches, bool local) {
        for (auto const type : {GlobalMotionType::RotZoom, GlobalMotionType::Affine}) {
            auto const model = fit_global_motion(matches, type);
            if (model.type == GlobalMotionType::Identity || model == best) {
                continue;
            }
            int const inliers =
                local ? distributed_inliers(model, matches, src.width, src.height) : 0;
            if (local && inliers < 8) {
                continue;
            }
            if (!limit) {
                RdCost const identity = cost({}, 0);
                limit = identity - (identity / 20);
            }
            // The frame overhead includes is_global for every eligible reference.
            RdCost const score = cost(model, global_motion_bits(model) - 1 + overhead);
            if (score < *limit) {
                best = model;
                *limit = score;
                supported = inliers >= 24 && std::cmp_greater_equal(2 * inliers, matches.size());
            }
        }
    };
    auto const* stats = hints.lookahead;
    if (stats != nullptr && stats->width == src.width && stats->height == src.height) {
        consider(lookahead_matches(*stats, hints.display_order, src, ref), true);
    }
    if (!hints.replace || !supported) {
        consider(find_matches(src, ref), false);
    }
    return best;
}

void choose_global_motion(PictureControl& picture) {
    auto const& refs = picture.frame.derived;
    GlobalMotionParams params{.our_ref = static_cast<uint8_t>(refs.num_total_refs)};
    // use_global_motion is present even with no models. The first model
    // pays for our_ref and the is_global flags. Later models pay the increment.
    int overhead = std::bit_width(static_cast<unsigned>(refs.num_total_refs));
    std::inplace_vector<size_t, refs_per_frame> eligible;
    for (size_t i = 0; std::cmp_less(i, refs.num_total_refs); ++i) {
        int const hint = refs.order_hints[i];
        if (hint == restricted_order_hint
            || relative_dist(static_cast<int32_t>(picture.frame.order_hint), hint) == 0) {
            continue;
        }
        eligible.push_back(i);
        ++overhead;
    }
    bool used = false;
    for (size_t const i : eligible) {
        params.models[i] = estimate_global_motion(
            picture.source.coded_plane(0),
            picture.references[i]->reconstruction().coded_plane(0),
            picture.rdmult,
            overhead,
            {
                .lookahead = picture.features.temporal_reuse != 0 && !picture.scene_cut
                                 ? &picture.tpl
                                 : nullptr,
                .display_order = picture.references[i]->display_order,
                .replace = picture.features.temporal_reuse >= 2,
            }
        );
        if (params.models[i].type != GlobalMotionType::Identity) {
            used = true;
            overhead = 0;
        }
    }
    if (used) {
        picture.frame.inter.global_motion = params;
    }
}

} // namespace nyav2
