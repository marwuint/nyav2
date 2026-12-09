#include "Common/mv.hpp"
#include "Common/prediction_mode.hpp"
#include "Entropy/cdf.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/mv_writer.hpp"
#include "Entropy/range_encoder.hpp"
#include "check.hpp"
#include "random_cdf.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <string_view>
#include <vector>

extern "C" {
#include "av2/common/av2_common_int.h"
#include "av2/common/blockd.h"
#include "av2/common/common_data.h"
#include "av2/common/entropymv.h"
#include "av2/common/mv.h"
#include "av2/common/mvref_common.h"
#include "av2/common/pred_common.h"
#include "av2/common/reconinter.h"
#include "avm_dsp/binary_codes_reader.h"
#include "avm_dsp/bitreader.h"
#include "avm_dsp/bitwriter.h"
#include "config/avm_dsp_rtcd.h"

// av2/encoder/encodemv.h declares these but includes the whole encoder.
struct AV2_COMP;
void av2_encode_mv(
    struct AV2_COMP* cpi,
    MV mv,
    avm_writer* w,
    nmv_context* mvctx,
    MV mv_diff,
    MvSubpelPrecision pb_mv_precision,
    int is_adaptive_mvd
);
void av2_encode_dv(
    avm_writer* w,
    MV const* mv,
    MV const* ref,
    nmv_context* mvctx,
    MvSubpelPrecision pb_mv_precision
);
// Exported from av2/decoder/decodemv.c without a header.
MvSubpelPrecision av2_read_pb_mv_precision(AV2_COMMON* cm, MACROBLOCKD* xd, avm_reader* r);
}

namespace {

using nyav2::AmvdNeighbour;
using nyav2::FrameContext;
using nyav2::IntrabcSyntax;
using nyav2::Mv;
using nyav2::MvContext;
using nyav2::MvdSyntax;
using nyav2::MvPrecision;
using nyav2::NmvContext;
using nyav2::PrecisionNeighbour;
using nyav2::PredictionMode;
using nyav2::RangeEncoder;
using nyav2::SignDerivationInputs;

static_assert(sizeof(NmvContext) == sizeof(nmv_context));
static_assert(sizeof(FrameContext) <= offsetof(FRAME_CONTEXT, initialized));
static_assert(nyav2::mv_precision_count == NUM_MV_PRECISIONS);
static_assert(nyav2::to_int(MvPrecision::EightPel) == MV_PRECISION_8_PEL);
static_assert(nyav2::to_int(MvPrecision::FourPel) == MV_PRECISION_FOUR_PEL);
static_assert(nyav2::to_int(MvPrecision::TwoPel) == MV_PRECISION_TWO_PEL);
static_assert(nyav2::to_int(MvPrecision::OnePel) == MV_PRECISION_ONE_PEL);
static_assert(nyav2::to_int(MvPrecision::HalfPel) == MV_PRECISION_HALF_PEL);
static_assert(nyav2::to_int(MvPrecision::QuarterPel) == MV_PRECISION_QTR_PEL);
static_assert(nyav2::to_int(MvPrecision::EighthPel) == MV_PRECISION_ONE_EIGHTH_PEL);
static_assert(nyav2::mv_low == MV_LOW);
static_assert(nyav2::mv_upp == MV_UPP);
static_assert(nyav2::max_amvd_index == MAX_AMVD_INDEX);
static_assert(nyav2::max_ref_bv_stack_size == MAX_REF_BV_STACK_SIZE);
static_assert(nyav2::shell_class_count(MvPrecision::EighthPel) == MAX_NUM_SHELL_CLASS);
static_assert(MAX_COL_TRUNCATED_UNARY_VAL == 2);
static_assert(NUM_CTX_COL_MV_INDEX == 4);
static_assert(NUM_CTX_COL_MV_GTX == 2);
static_assert(MAX_NUM_NEIGHBORS == 2);
static_assert(MORPH_PRED_CTXS == 3);
static_assert(NUM_ALLOWED_BV_PRECISIONS == 2);
static_assert(MV_JOINTS == 4);

using Rng = std::mt19937;

int below(Rng& rng, int const limit) {
    return static_cast<int>(rng() % static_cast<uint32_t>(limit));
}

bool coin(Rng& rng, int const percent = 50) {
    return below(rng, 100) < percent;
}

MvPrecision precision(int const p) {
    return static_cast<MvPrecision>(p);
}

MvSubpelPrecision avm_precision(MvPrecision const p) {
    return static_cast<MvSubpelPrecision>(nyav2::to_int(p));
}

MV to_avm(Mv const mv) {
    return {mv.row, mv.col};
}

// Prints the first mismatches, then counts each as a failure.
void same(
    std::string_view const what,
    int64_t const ours,
    int64_t const theirs,
    int64_t const where
) {
    if (ours == theirs) {
        return;
    }
    static int printed = 0;
    if (printed++ < 40) {
        std::println(stderr, "{}: ours {} AVM {} (case {})", what, ours, theirs, where);
    }
    CHECK(ours == theirs);
}

void same_bytes(
    std::string_view const what,
    std::span<uint8_t const> ours,
    avm_writer const& w,
    uint8_t const* buffer
) {
    bool const equal = std::ranges::equal(ours, std::span{buffer, w.pos});
    if (!equal) {
        std::println(stderr, "{}: {} bytes ours, {} AVM", what, ours.size(), w.pos);
    }
    CHECK(equal);
}

// Branch coverage the tests must reach; each counter must end non-zero.
struct Coverage {
    std::array<std::array<int, 17>, nyav2::mv_precision_count> shell_class{};
    std::array<int, 4> class2_offset{};
    std::array<int, nyav2::mv_precision_count> largest_shell{};
    int zero_difference = 0;
    int col_remainder = 0;
    int col_bit_skipped = 0;
    std::array<int, 4> col_index_ctx{};
    std::array<int, 4> joint{};
    std::array<int, nyav2::max_amvd_index> amvd_index{};
    int sign_derived = 0;
    int sign_derived_new_new = 0;
    int derivation_below_threshold = 0;
    int signs_explicit = 0;
    int two_lists = 0;
    int second_list_only = 0;
    int intrabc_context = 0;
    std::array<int, 2> sign_derive_allowed{};
    std::array<int, 3> mpp_ctx{};
    std::array<int, 2> down_ctx{};
    std::array<int, 3> pb_index{};
    std::array<int, 2> most_probable{};
    std::array<int, 3> amvd_ctx{};
    std::array<int, 2> use_amvd{};
    std::array<int, 2> intrabc_mode{};
    std::array<int, 4> intrabc_drl{};
    std::array<int, 2> intrabc_precision{};
    int intrabc_force_integer = 0;
    std::array<int, 3> morph_ctx{};
    std::array<int, 2> morph_pred{};
    std::array<int, 2> morph_allowed{};
    std::array<int, 2> precision_coded{};

    void note_difference(Mv const diff, MvPrecision const p, bool const adaptive) {
        if (adaptive) {
            joint[static_cast<size_t>((diff.row != 0 ? 2 : 0) | (diff.col != 0 ? 1 : 0))]++;
            for (int32_t const c : {diff.row, diff.col}) {
                for (size_t i = 0; i < nyav2::amvd_index_to_mvd.size(); ++i) {
                    amvd_index[i] += static_cast<int>(std::abs(c) == nyav2::amvd_index_to_mvd[i]);
                }
            }
            return;
        }
        int const shift = nyav2::precision_shift(p);
        int const col = std::abs(diff.col) >> shift;
        int const index = (std::abs(diff.row) >> shift) + col;
        int const cls = index < 2 ? 0 : std::bit_width(static_cast<unsigned>(index)) - 1;
        auto const pi = static_cast<size_t>(nyav2::to_int(p));
        shell_class[pi][static_cast<size_t>(cls)]++;
        largest_shell[pi] += static_cast<int>(index == (1 << nyav2::shell_class_count(p)) - 1);
        zero_difference += static_cast<int>(index == 0);
        if (cls == 2) {
            class2_offset[static_cast<size_t>(index - 4)]++;
        }
        if (index == 0) {
            return;
        }
        int const max_pair = index >> 1;
        int const pair = col <= max_pair ? col : index - col;
        col_remainder += static_cast<int>(max_pair > 2 && pair >= 2);
        if (pair == max_pair && (index & 1) == 0) {
            col_bit_skipped++;
        } else {
            col_index_ctx[static_cast<size_t>(std::min(cls, 3))]++;
        }
    }

    void check() const {
        auto const all = [](std::span<int const> counts, std::string_view const what) {
            for (size_t i = 0; i < counts.size(); ++i) {
                if (counts[i] == 0) {
                    std::println(stderr, "coverage: {}[{}] never reached", what, i);
                }
                CHECK(counts[i] > 0);
            }
        };
        for (int p = 0; p < nyav2::mv_precision_count; ++p) {
            all(std::span{shell_class[static_cast<size_t>(p)]}.first(
                    static_cast<size_t>(nyav2::shell_class_count(precision(p)))
                ),
                "shell_class");
        }
        all(class2_offset, "class2_offset");
        all(largest_shell, "largest_shell");
        all(col_index_ctx, "col_index_ctx");
        all(joint, "joint");
        all(amvd_index, "amvd_index");
        all(sign_derive_allowed, "sign_derive_allowed");
        all(mpp_ctx, "mpp_ctx");
        all(down_ctx, "down_ctx");
        all(pb_index, "pb_index");
        all(most_probable, "most_probable");
        all(amvd_ctx, "amvd_ctx");
        all(use_amvd, "use_amvd");
        all(intrabc_mode, "intrabc_mode");
        all(intrabc_drl, "intrabc_drl");
        all(intrabc_precision, "intrabc_precision");
        all(morph_ctx, "morph_ctx");
        all(morph_pred, "morph_pred");
        all(morph_allowed, "morph_allowed");
        all(precision_coded, "precision_coded");
        std::array const singles{
            zero_difference,
            col_remainder,
            col_bit_skipped,
            sign_derived,
            sign_derived_new_new,
            derivation_below_threshold,
            signs_explicit,
            two_lists,
            second_list_only,
            intrabc_context,
            intrabc_force_integer,
        };
        all(singles, "single counters");
    }
};

// ---------------------------------------------------------------------------------------
// Random inputs.

// A shell difference at precision `p`: a random shell class, the extremes of its offsets, and
// splits into row and col at both ends and the middle.
Mv random_shell_difference(Rng& rng, MvPrecision const p) {
    int const classes = nyav2::shell_class_count(p);
    int const cls = below(rng, classes);
    int const base = cls == 0 ? 0 : 1 << cls;
    int const count = cls < 2 ? 2 : 1 << cls;
    int offset = 0;
    switch (below(rng, 4)) {
    case 0:
        offset = 0;
        break;
    case 1:
        offset = count - 1;
        break;
    default:
        offset = below(rng, count);
        break;
    }
    int const index = base + offset;
    int col = 0;
    switch (below(rng, 7)) {
    case 0:
        col = 0;
        break;
    case 1:
        col = index;
        break;
    case 2:
        col = index >> 1;
        break;
    case 3:
        col = std::min(index, (index >> 1) + 1);
        break;
    case 4:
        col = std::min(index, 2);
        break;
    case 5:
        col = std::max(0, index - 2);
        break;
    default:
        col = below(rng, index + 1);
        break;
    }
    int const shift = nyav2::precision_shift(p);
    Mv diff{(index - col) << shift, col << shift};
    diff.row = coin(rng) ? -diff.row : diff.row;
    diff.col = coin(rng) ? -diff.col : diff.col;
    return diff;
}

int32_t random_amvd_component(Rng& rng) {
    int32_t const m =
        nyav2::amvd_index_to_mvd[static_cast<size_t>(below(rng, nyav2::max_amvd_index))];
    return coin(rng) ? -m : m;
}

Mv random_adaptive_difference(Rng& rng) {
    int const joint = below(rng, 4);
    return {
        (joint & 2) != 0 ? random_amvd_component(rng) : 0,
        (joint & 1) != 0 ? random_amvd_component(rng) : 0,
    };
}

// Every CDF of a motion vector context replaced by a random valid one of its alphabet size.
void randomize(Rng& rng, NmvContext& ctx) {
    auto const fill = [&](std::span<nyav2::CdfProb> slot, int const n) {
        std::ranges::fill(slot, 0);
        std::vector<nyav2::CdfProb> const cdf = random_cdf(rng, n);
        std::ranges::copy(cdf, slot.begin());
    };
    fill(ctx.joint_shell_set_cdf, 2);
    for (int p = 0; p < nyav2::mv_precision_count; ++p) {
        int const classes = nyav2::shell_class_count(precision(p));
        int const first = classes >> 1;
        int const second = classes - first - (p == nyav2::to_int(MvPrecision::EighthPel) ? 1 : 0);
        fill(ctx.joint_shell_class_cdf_0[static_cast<size_t>(p)], first);
        fill(ctx.joint_shell_class_cdf_1[static_cast<size_t>(p)], second);
    }
    fill(ctx.joint_shell_last_two_classes_cdf, 2);
    for (auto& cdf : ctx.shell_offset_low_class_cdf) {
        fill(cdf, 2);
    }
    fill(ctx.shell_offset_class2_cdf, 2);
    for (auto& cdf : ctx.shell_offset_other_class_cdf[0]) {
        fill(cdf, 2);
    }
    for (auto& cdf : ctx.col_mv_greater_flags_cdf) {
        fill(cdf, 2);
    }
    for (auto& cdf : ctx.col_mv_index_cdf) {
        fill(cdf, 2);
    }
    fill(ctx.amvd_joints_cdf, 4);
    for (auto& comp : ctx.comps) {
        fill(comp.amvd_indices_cdf, nyav2::max_amvd_index);
    }
}

std::unique_ptr<FrameContext> default_context() {
    auto fc = std::make_unique<FrameContext>();
    nyav2::init_default(*fc, 0, false);
    return fc;
}

std::unique_ptr<FRAME_CONTEXT> to_avm(FrameContext const& fc) {
    auto avm = std::make_unique<FRAME_CONTEXT>();
    std::memcpy(avm.get(), &fc, sizeof(FrameContext));
    return avm;
}

bool same_context(FrameContext const& ours, FRAME_CONTEXT const& avm) {
    return std::memcmp(&ours, &avm, sizeof(FrameContext)) == 0;
}

struct AvmWriter {
    std::vector<uint8_t> buffer = std::vector<uint8_t>(size_t{1} << 23);
    avm_writer w{};

    AvmWriter() {
        avm_start_encode(&w, buffer.data());
        w.allow_update_cdf = 1;
    }

    void finish() {
        avm_stop_encode(&w);
    }
};

// ---------------------------------------------------------------------------------------
// AVM's decoder, av2/decoder/decodemv.c. read_mv, its helpers, the sign pass of assign_mv and
// read_intrabc_info are static there, so they are copied here statement for statement onto
// AVM's avm_reader. Only the inputs a decoder knows at that point are passed in.

int avm_read_truncated_unary_mvd(avm_reader* r, nmv_context* ctx) {
    int col = 0;
    for (int bit_idx = 0; bit_idx < 3; ++bit_idx) {
        int const this_bit =
            bit_idx != 0 ? avm_read_literal(r, 1, ACCT_INFO("greater_flags"))
                         : avm_read_symbol(r, ctx->shell_offset_class2_cdf, 2, ACCT_INFO("g"));
        col = bit_idx + this_bit;
        if (this_bit == 0) {
            break;
        }
    }
    return col;
}

int avm_read_tu_quasi_uniform(avm_reader* r, nmv_context* ctx, int const max_coded_value) {
    int col = 0;
    int const max_idx_bits = std::min(max_coded_value, MAX_COL_TRUNCATED_UNARY_VAL);
    for (int bit_idx = 0; bit_idx < max_idx_bits; ++bit_idx) {
        int const context_index = bit_idx < NUM_CTX_COL_MV_GTX ? bit_idx : NUM_CTX_COL_MV_GTX - 1;
        int const this_bit =
            avm_read_symbol(r, ctx->col_mv_greater_flags_cdf[context_index], 2, ACCT_INFO("g"));
        col = bit_idx + this_bit;
        if (this_bit == 0) {
            break;
        }
    }
    if (max_coded_value > MAX_COL_TRUNCATED_UNARY_VAL && col == MAX_COL_TRUNCATED_UNARY_VAL) {
        int const remainder_max_value = max_coded_value - MAX_COL_TRUNCATED_UNARY_VAL;
        int const remainder = avm_read_primitive_quniform(
            r,
            static_cast<uint16_t>(remainder_max_value + 1),
            ACCT_INFO("remainder")
        );
        col = remainder + MAX_COL_TRUNCATED_UNARY_VAL;
    }
    return col;
}

MV avm_read_vq_amvd(avm_reader* r, nmv_context* ctx) {
    MV diff_index = kZeroMv;
    auto const joint_type = static_cast<MV_JOINT_TYPE>(
        avm_read_symbol(r, ctx->amvd_joints_cdf, MV_JOINTS, ACCT_INFO("j"))
    );
    if (mv_joint_vertical(joint_type) != 0) {
        diff_index.row =
            1 + avm_read_symbol(r, ctx->comps[0].amvd_indices_cdf, MAX_AMVD_INDEX, ACCT_INFO("i"));
    }
    if (mv_joint_horizontal(joint_type) != 0) {
        diff_index.col =
            1 + avm_read_symbol(r, ctx->comps[1].amvd_indices_cdf, MAX_AMVD_INDEX, ACCT_INFO("i"));
    }
    return {get_mvd_from_amvd_index(diff_index.row), get_mvd_from_amvd_index(diff_index.col)};
}

MV avm_read_mv(
    avm_reader* r,
    nmv_context* ctx,
    MvSubpelPrecision const precision,
    bool const adaptive
) {
    if (adaptive) {
        return avm_read_vq_amvd(r, ctx);
    }
    int const num_mv_class = get_default_num_shell_class(precision);
    int num_mv_class_0 = 0;
    int num_mv_class_1 = 0;
    split_num_shell_class(num_mv_class, &num_mv_class_0, &num_mv_class_1);
    int shell_class = 0;
    int const shell_set = avm_read_symbol(r, ctx->joint_shell_set_cdf, 2, ACCT_INFO("s"));
    if (shell_set != 0) {
        if (precision == MV_PRECISION_ONE_EIGHTH_PEL) {
            shell_class = num_mv_class_0
                          + avm_read_symbol(
                              r,
                              ctx->joint_shell_class_cdf_1[precision],
                              num_mv_class_1 - 1,
                              ACCT_INFO("c")
                          );
            if (shell_class >= MAX_NUM_SHELL_CLASS - 2) {
                shell_class +=
                    avm_read_symbol(r, ctx->joint_shell_last_two_classes_cdf, 2, ACCT_INFO("l"));
            }
        } else {
            shell_class = num_mv_class_0
                          + avm_read_symbol(
                              r,
                              ctx->joint_shell_class_cdf_1[precision],
                              num_mv_class_1,
                              ACCT_INFO("c")
                          );
        }
    } else {
        shell_class = avm_read_symbol(
            r,
            ctx->joint_shell_class_cdf_0[precision],
            num_mv_class_0,
            ACCT_INFO("c")
        );
    }
    int shell_cls_offset = 0;
    if (shell_class < 2) {
        shell_cls_offset =
            avm_read_symbol(r, ctx->shell_offset_low_class_cdf[shell_class], 2, ACCT_INFO("o"));
    } else if (shell_class == 2) {
        shell_cls_offset = avm_read_truncated_unary_mvd(r, ctx);
    } else {
        for (int i = 0; i < shell_class; ++i) {
            shell_cls_offset |=
                avm_read_symbol(r, ctx->shell_offset_other_class_cdf[0][i], 2, ACCT_INFO("o")) << i;
        }
    }
    int const shell_class_base_index = shell_class == 0 ? 0 : (1 << shell_class);
    int const shell_index = shell_cls_offset + shell_class_base_index;
    MV scaled = kZeroMv;
    if (shell_index > 0) {
        int this_pair_index = 0;
        int const maximum_pair_index = shell_index >> 1;
        if (maximum_pair_index > 0) {
            this_pair_index = avm_read_tu_quasi_uniform(r, ctx, maximum_pair_index);
        }
        int scaled_mv_col = 0;
        bool const skip_coding_col_bit =
            this_pair_index == maximum_pair_index && shell_index % 2 == 0;
        if (skip_coding_col_bit) {
            scaled_mv_col = maximum_pair_index;
        } else {
            int const context_index =
                shell_class < NUM_CTX_COL_MV_INDEX ? shell_class : NUM_CTX_COL_MV_INDEX - 1;
            int const this_bit =
                avm_read_symbol(r, ctx->col_mv_index_cdf[context_index], 2, ACCT_INFO("x"));
            scaled_mv_col = this_bit == 0 ? this_pair_index : shell_index - this_pair_index;
        }
        scaled.col = scaled_mv_col;
        scaled.row = shell_index - scaled_mv_col;
    }
    int const start_lsb = MV_PRECISION_ONE_EIGHTH_PEL - precision;
    return {scaled.row << start_lsb, scaled.col << start_lsb};
}

// What assign_mv knows when it reads the differences of a block.
struct AvmMvdState {
    std::array<bool, 2> coded{};
    MvSubpelPrecision precision = MV_PRECISION_ONE_EIGHTH_PEL;
    bool adaptive = false;
    bool intrabc = false; // ndvc instead of nmvc
    bool sign_derive_allowed = false; // is_mvd_sign_derive_allowed
    int th_for_num_nonzero = 1; // get_derive_sign_nzero_th
};

// assign_mv (and assign_dv for intra block copy): the reads, then the sign pass.
std::array<MV, 2> avm_read_mvds(avm_reader* r, FRAME_CONTEXT* fc, AvmMvdState const& s) {
    nmv_context* const ctx = s.intrabc ? &fc->ndvc : &fc->nmvc;
    std::array<MV, 2> mv_diff{kZeroMv, kZeroMv};
    for (size_t i = 0; i < 2; ++i) {
        if (s.coded[i]) {
            mv_diff[i] = avm_read_mv(r, ctx, s.precision, s.adaptive);
        }
    }
    int last_ref = -1;
    int last_comp = -1;
    uint16_t sum_mvd = 0;
    int const precision_shift = MV_PRECISION_ONE_EIGHTH_PEL - s.precision;
    int num_nonzero_mvd_comp = 0;
    bool enable_sign_derive = false;
    if (s.sign_derive_allowed) {
        for (int ref_idx = 0; ref_idx < 2; ++ref_idx) {
            if (!s.coded[static_cast<size_t>(ref_idx)]) {
                continue;
            }
            for (int comp = 0; comp < 2; comp++) {
                MV const& d = mv_diff[static_cast<size_t>(ref_idx)];
                int const this_mvd_comp = comp == 0 ? d.row : d.col;
                if (this_mvd_comp != 0) {
                    last_ref = ref_idx;
                    last_comp = comp;
                    sum_mvd = static_cast<uint16_t>(sum_mvd + (this_mvd_comp >> precision_shift));
                    num_nonzero_mvd_comp++;
                }
            }
        }
        enable_sign_derive = num_nonzero_mvd_comp >= s.th_for_num_nonzero;
    }
    for (int ref_idx = 0; ref_idx < 2; ++ref_idx) {
        if (!s.coded[static_cast<size_t>(ref_idx)]) {
            continue;
        }
        for (int comp = 0; comp < 2; comp++) {
            MV& d = mv_diff[static_cast<size_t>(ref_idx)];
            int32_t& this_mvd_comp = comp == 0 ? d.row : d.col;
            if (this_mvd_comp != 0) {
                int sign = 0;
                if (enable_sign_derive && ref_idx == last_ref && comp == last_comp) {
                    sign = sum_mvd & 0x1;
                } else {
                    sign = avm_read_literal(r, 1, ACCT_INFO("sign"));
                }
                if (sign != 0) {
                    this_mvd_comp = -this_mvd_comp;
                }
            }
        }
    }
    return mv_diff;
}

// ---------------------------------------------------------------------------------------
// Common/mv.hpp against AVM.

void check_precision_helpers() {
    Rng rng(4501);
    std::vector<int32_t> values{
        nyav2::mv_low + 1,
        nyav2::mv_low + 2,
        nyav2::mv_upp - 1,
        nyav2::mv_upp - 2,
        0,
    };
    for (int32_t v = -63; v <= 63; ++v) {
        values.push_back(v);
        values.push_back(nyav2::mv_low + 64 + v);
        values.push_back(nyav2::mv_upp - 64 + v);
    }
    for (int i = 0; i < 20000; ++i) {
        values.push_back(nyav2::mv_low + 1 + below(rng, nyav2::mv_upp - nyav2::mv_low - 1));
    }
    int64_t n = 0;
    for (int p = 0; p < nyav2::mv_precision_count; ++p) {
        for (size_t i = 0; i < values.size(); ++i) {
            Mv const mv{values[i], values[(i * 7919 + 13) % values.size()]};
            MV lowered = to_avm(mv);
            lower_mv_precision(&lowered, static_cast<MvSubpelPrecision>(p));
            Mv const ours = nyav2::lower_mv_precision(mv, precision(p));
            same("lower_mv_precision row", ours.row, lowered.row, n);
            same("lower_mv_precision col", ours.col, lowered.col, n);
            same(
                "is_precision_compliant",
                nyav2::is_precision_compliant(mv, precision(p)) ? 1 : 0,
                is_this_mv_precision_compliant(to_avm(mv), static_cast<MvSubpelPrecision>(p)) ? 1
                                                                                              : 0,
                n
            );
            ++n;
        }
    }
    // mv_difference against the encoder's get_mvd_from_ref_mv, with any prediction.
    for (int p = 0; p < nyav2::mv_precision_count; ++p) {
        for (bool const adaptive : {false, true}) {
            for (size_t i = 0; i < values.size(); i += 3) {
                Mv const pred{values[i], values[(i * 31 + 7) % values.size()]};
                Mv const mv{
                    values[(i * 17 + 3) % values.size()],
                    values[(i * 13 + 5) % values.size()]
                };
                MV theirs{};
                get_mvd_from_ref_mv(
                    to_avm(mv),
                    to_avm(pred),
                    adaptive ? 1 : 0,
                    static_cast<MvSubpelPrecision>(p),
                    &theirs
                );
                Mv const ours = nyav2::mv_difference(mv, pred, precision(p), adaptive);
                same("mv_difference row", ours.row, theirs.row, n);
                same("mv_difference col", ours.col, theirs.col, n);
                ++n;
            }
        }
    }
    // AVM's mv_clamp_to_integer is static in decodemv.c; the spec's values directly.
    CHECK(nyav2::mv_clamp_to_integer(nyav2::mv_low) == nyav2::mv_low + 8);
    CHECK(nyav2::mv_clamp_to_integer(nyav2::mv_low + 1) == nyav2::mv_low + 1);
    CHECK(nyav2::mv_clamp_to_integer(nyav2::mv_upp) == nyav2::mv_upp - 8);
    CHECK(nyav2::mv_clamp_to_integer(nyav2::mv_upp - 1) == nyav2::mv_upp - 1);
    CHECK(nyav2::mv_clamp_to_integer(-5) == -5);
    for (size_t i = 0; i < nyav2::amvd_index_to_mvd.size(); ++i) {
        CHECK(nyav2::amvd_index_to_mvd[i] == amvd_index_to_mvd[i + 1]);
    }
}

// The codable range: the largest shell index of each precision is codable and one more is not;
// a component off the precision's step is not.
void check_codable_range() {
    for (int p = 0; p < nyav2::mv_precision_count; ++p) {
        int const shift = nyav2::precision_shift(precision(p));
        int const largest = (1 << nyav2::shell_class_count(precision(p))) - 1;
        CHECK(nyav2::mv_difference_codable({largest << shift, 0}, precision(p), false));
        CHECK(nyav2::mv_difference_codable({0, -(largest << shift)}, precision(p), false));
        CHECK(!nyav2::mv_difference_codable({(largest + 1) << shift, 0}, precision(p), false));
        CHECK(!nyav2::mv_difference_codable({largest << shift, 1 << shift}, precision(p), false));
        if (shift > 0) {
            CHECK(!nyav2::mv_difference_codable({1, 0}, precision(p), false));
        }
    }
    CHECK(nyav2::mv_difference_codable({-128, 2}, MvPrecision::OnePel, true));
    CHECK(!nyav2::mv_difference_codable({10, 0}, MvPrecision::EighthPel, true));
}

// ---------------------------------------------------------------------------------------
// read_mv magnitudes against av2_encode_mv and av2_encode_dv: bytes and adapted CDFs.

void check_magnitudes(Coverage& cov) {
    Rng rng(4502);
    for (int run = 0; run < 3; ++run) {
        std::unique_ptr<FrameContext> const fc = default_context();
        NmvContext ours = fc->nmvc;
        if (run > 0) {
            randomize(rng, ours);
        }
        nmv_context theirs{};
        std::memcpy(&theirs, &ours, sizeof(ours));
        RangeEncoder enc;
        AvmWriter avm;
        std::vector<Mv> extremes;
        for (int p = 0; p < nyav2::mv_precision_count; ++p) {
            int const shift = nyav2::precision_shift(precision(p));
            int const largest = (1 << nyav2::shell_class_count(precision(p))) - 1;
            for (int const col : {0, largest, largest >> 1, (largest >> 1) + 1, 1, largest - 1}) {
                extremes.push_back({-((largest - col) << shift), col << shift});
            }
        }
        int const cases = 40000;
        for (int i = 0; i < cases + static_cast<int>(extremes.size()); ++i) {
            bool const extreme = i >= cases;
            int const p = extreme ? (i - cases) / 6 : below(rng, nyav2::mv_precision_count);
            bool const adaptive = !extreme && coin(rng, 15);
            Mv const diff = extreme    ? extremes[static_cast<size_t>(i - cases)]
                            : adaptive ? random_adaptive_difference(rng)
                                       : random_shell_difference(rng, precision(p));
            CHECK(nyav2::mv_difference_codable(diff, precision(p), adaptive));
            cov.note_difference(diff, precision(p), adaptive);
            nyav2::write_mv_magnitudes(enc, ours, diff, precision(p), adaptive);
            av2_encode_mv(
                nullptr,
                kZeroMv,
                &avm.w,
                &theirs,
                to_avm(diff),
                static_cast<MvSubpelPrecision>(p),
                adaptive ? 1 : 0
            );
            if (std::memcmp(&ours, &theirs, sizeof(ours)) != 0) {
                same("nmv_context after case", 0, 1, i);
                break;
            }
        }
        avm.finish();
        same_bytes("read_mv magnitudes", enc.finish(), avm.w, avm.buffer.data());
    }
}

void check_block_vector_magnitudes() {
    Rng rng(4503);
    std::unique_ptr<FrameContext> const fc = default_context();
    NmvContext ours = fc->ndvc;
    nmv_context theirs{};
    std::memcpy(&theirs, &ours, sizeof(ours));
    RangeEncoder enc;
    AvmWriter avm;
    for (int i = 0; i < 20000; ++i) {
        MvPrecision const p = coin(rng) ? MvPrecision::OnePel : MvPrecision::QuarterPel;
        // A predicted vector anywhere, on the quarter grid (block vector stacks hold vectors of
        // the frame's precision); one-sample blocks lower it.
        Mv const ref{(below(rng, 1 << 14) - (1 << 13)) * 2, (below(rng, 1 << 14) - (1 << 13)) * 2};
        Mv diff = random_shell_difference(rng, p);
        diff.row =
            std::clamp(diff.row, -(1 << 15), 1 << 15) & ~((1 << nyav2::precision_shift(p)) - 1);
        diff.col =
            std::clamp(diff.col, -(1 << 15), 1 << 15) & ~((1 << nyav2::precision_shift(p)) - 1);
        Mv const lowered = p < MvPrecision::HalfPel ? nyav2::lower_mv_precision(ref, p) : ref;
        Mv const mv{lowered.row + diff.row, lowered.col + diff.col};
        Mv const ours_diff = nyav2::mv_difference(mv, ref, p, false);
        same("mv_difference row", ours_diff.row, diff.row, i);
        same("mv_difference col", ours_diff.col, diff.col, i);
        nyav2::write_mv_magnitudes(enc, ours, ours_diff, p, false);
        MV const avm_mv = to_avm(mv);
        MV const avm_ref = to_avm(ref);
        av2_encode_dv(&avm.w, &avm_mv, &avm_ref, &theirs, avm_precision(p));
    }
    avm.finish();
    same_bytes("block vector magnitudes", enc.finish(), avm.w, avm.buffer.data());
    CHECK(std::memcmp(&ours, &theirs, sizeof(ours)) == 0);
}

// ---------------------------------------------------------------------------------------
// The whole difference syntax of a block, read back with AVM's decoder.

struct MvdCase {
    MvdSyntax syntax;
};

MvdCase random_mvd_case(Rng& rng, Coverage& cov) {
    MvdSyntax s;
    s.adaptive = coin(rng, 15);
    s.context = !s.adaptive && coin(rng, 15) ? MvContext::IntraBlockCopy : MvContext::Inter;
    s.precision = precision(below(rng, nyav2::mv_precision_count));
    int const lists = s.context == MvContext::IntraBlockCopy ? 0 : below(rng, 3);
    // 0: list 0 (NEWMV, NEW_NEARMV, JOINT_NEWMV with base 0), 1: list 1 (NEAR_NEWMV, JOINT_NEWMV
    // with base 1), 2: both (NEW_NEWMV).
    auto const difference = [&] {
        if (s.adaptive) {
            return random_adaptive_difference(rng);
        }
        if (coin(rng, 10)) {
            return Mv{};
        }
        Mv d = random_shell_difference(rng, s.precision);
        if (coin(rng, 15)) {
            (coin(rng) ? d.row : d.col) = 0;
        }
        return d;
    };
    if (lists != 1) {
        s.diffs[0] = difference();
    }
    if (lists != 0) {
        s.diffs[1] = difference();
    }
    s.sign_derivation_allowed = s.context == MvContext::Inter && !s.adaptive && coin(rng, 60);
    s.new_new = lists == 2 && coin(rng, 70);
    // An encoder makes the derived sign the true one; flip it where it is not.
    if (std::optional<nyav2::DerivedSign> const d = nyav2::derived_sign(s)) {
        Mv& diff = *s.diffs[static_cast<size_t>(d->list)];
        int32_t& c = d->component == 0 ? diff.row : diff.col;
        if ((c < 0) != d->negative) {
            c = -c;
        }
        cov.sign_derived++;
        cov.sign_derived_new_new += static_cast<int>(s.new_new);
    } else if (s.sign_derivation_allowed) {
        cov.derivation_below_threshold++;
    }
    CHECK(nyav2::mvd_syntax_codable(s));
    for (std::optional<Mv> const& d : s.diffs) {
        if (d) {
            cov.note_difference(*d, s.precision, s.adaptive);
            cov.signs_explicit += static_cast<int>(d->row != 0 || d->col != 0);
        }
    }
    cov.two_lists += static_cast<int>(lists == 2);
    cov.second_list_only += static_cast<int>(lists == 1);
    cov.intrabc_context += static_cast<int>(s.context == MvContext::IntraBlockCopy);
    return {s};
}

void check_difference_syntax(Coverage& cov) {
    Rng rng(4504);
    std::unique_ptr<FrameContext> const initial = default_context();
    auto const fc = std::make_unique<FrameContext>(*initial);
    RangeEncoder enc;
    std::vector<MvdCase> cases;
    for (int i = 0; i < 30000; ++i) {
        cases.push_back(random_mvd_case(rng, cov));
        nyav2::write_mv_differences(enc, *fc, cases.back().syntax);
    }
    std::vector<uint8_t> const bytes = enc.finish();
    avm_reader r{};
    CHECK(avm_reader_init(&r, bytes.data(), bytes.size()) == 0);
    r.allow_update_cdf = 1;
    std::unique_ptr<FRAME_CONTEXT> const avm = to_avm(*initial);
    for (size_t i = 0; i < cases.size(); ++i) {
        MvdSyntax const& s = cases[i].syntax;
        AvmMvdState const state{
            .coded = {s.diffs[0].has_value(), s.diffs[1].has_value()},
            .precision = avm_precision(s.precision),
            .adaptive = s.adaptive,
            .intrabc = s.context == MvContext::IntraBlockCopy,
            .sign_derive_allowed = s.sign_derivation_allowed,
            .th_for_num_nonzero = s.new_new ? 4 : 1,
        };
        std::array<MV, 2> const back = avm_read_mvds(&r, avm.get(), state);
        for (size_t l = 0; l < 2; ++l) {
            Mv const expected = s.diffs[l].value_or(Mv{});
            same("decoded row", back[l].row, expected.row, static_cast<int64_t>(i));
            same("decoded col", back[l].col, expected.col, static_cast<int64_t>(i));
        }
    }
    CHECK(same_context(*fc, *avm));
}

// ---------------------------------------------------------------------------------------
// is_mvd_sign_derive_allowed against AVM's.

struct AvmBlock {
    std::unique_ptr<AV2_COMMON> cm = std::make_unique<AV2_COMMON>();
    std::unique_ptr<MACROBLOCKD> xd = std::make_unique<MACROBLOCKD>();
    std::unique_ptr<MB_MODE_INFO> mbmi = std::make_unique<MB_MODE_INFO>();
    std::array<MB_MODE_INFO, 2> neighbours{};

    AvmBlock() {
        xd->mi = &mbmi_ptr;
        xd->tree_type = SHARED_PART;
        mbmi_ptr = mbmi.get();
    }

    AvmBlock(AvmBlock const&) = delete;
    AvmBlock& operator=(AvmBlock const&) = delete;

    MB_MODE_INFO* mbmi_ptr = nullptr;
};

PredictionMode random_inter_mode(Rng& rng) {
    int const first = static_cast<int>(PredictionMode::NearMv);
    return static_cast<PredictionMode>(
        first + below(rng, static_cast<int>(nyav2::prediction_mode_count) - first)
    );
}

void check_sign_derivation(Coverage& cov) {
    Rng rng(4505);
    AvmBlock a;
    int compared = 0;
    for (int i = 0; i < 200000; ++i) {
        SignDerivationInputs in;
        in.use_intrabc = coin(rng, 10);
        in.enable_mvd_sign_derive = coin(rng, 85);
        in.simple_motion = coin(rng, 80);
        in.skip_mode = coin(rng, 10);
        in.allow_screen_content_tools = coin(rng, 10);
        // FrameMvPrecision is OnePel, HalfPel, QuarterPel or EighthPel.
        std::array constexpr frames{
            MvPrecision::OnePel,
            MvPrecision::HalfPel,
            MvPrecision::QuarterPel,
            MvPrecision::EighthPel,
        };
        in.frame_precision = frames[static_cast<size_t>(below(rng, 4))];
        in.precision =
            coin(rng) ? in.frame_precision : precision(below(rng, nyav2::mv_precision_count));
        in.mode = in.use_intrabc ? PredictionMode::Dc : random_inter_mode(rng);
        in.compound = nyav2::is_compound_inter_mode(in.mode);
        in.ref_mv_idx = below(rng, 4);
        bool const enable_adaptive_mvd = coin(rng);
        bool const use_amvd = nyav2::amvd_allowed(enable_adaptive_mvd, in.mode) && coin(rng);
        in.adaptive_mvd = enable_adaptive_mvd && use_amvd;
        // The spec reads a difference for NEWMV-type modes and for WARPMV, whose motion mode is
        // always DELTAWARP (5.20.7.14). Where nothing is read the result is unobservable; AVM
        // returns 0 for GLOBALMV and GLOBAL_GLOBALMV, the spec 1.
        bool const reads_difference = nyav2::has_newmv(in.mode) || in.use_intrabc
                                      || (in.mode == PredictionMode::WarpMv && !in.simple_motion);
        if (!reads_difference) {
            continue;
        }

        AV2_COMMON& cm = *a.cm;
        MB_MODE_INFO& mbmi = *a.mbmi;
        mbmi = MB_MODE_INFO{};
        cm.seq_params.enable_mvd_sign_derive = in.enable_mvd_sign_derive ? 1 : 0;
        cm.seq_params.enable_adaptive_mvd = enable_adaptive_mvd ? 1 : 0;
        cm.features.allow_screen_content_tools = in.allow_screen_content_tools ? 1 : 0;
        cm.features.fr_mv_precision = avm_precision(in.frame_precision);
        mbmi.use_intrabc[0] = in.use_intrabc ? 1 : 0;
        mbmi.motion_mode = in.simple_motion ? SIMPLE_TRANSLATION : WARP_DELTA;
        mbmi.use_amvd = use_amvd ? 1 : 0;
        mbmi.skip_mode = in.skip_mode ? 1 : 0;
        mbmi.pb_mv_precision = avm_precision(in.precision);
        mbmi.mode = static_cast<PREDICTION_MODE>(nyav2::to_index(in.mode));
        mbmi.ref_frame[0] = in.use_intrabc ? INTRA_FRAME : 0;
        mbmi.ref_frame[1] = in.compound ? 1 : NONE_FRAME;
        mbmi.ref_mv_idx[0] = in.ref_mv_idx;
        mbmi.ref_mv_idx[1] = below(rng, 4);
        int const theirs = is_mvd_sign_derive_allowed(&cm, a.xd.get(), &mbmi);
        bool const ours = nyav2::mvd_sign_derivation_allowed(in);
        same("is_mvd_sign_derive_allowed", ours ? 1 : 0, theirs, i);
        same(
            "nonzero threshold",
            nyav2::to_index(in.mode) == nyav2::to_index(PredictionMode::NewNewMv)
                    || in.mode == PredictionMode::NewNewMvOptflow
                ? 4
                : 1,
            get_derive_sign_nzero_th(&mbmi),
            i
        );
        cov.sign_derive_allowed[ours ? 1 : 0]++;
        ++compared;
    }
    CHECK(compared > 1000);
}

// ---------------------------------------------------------------------------------------
// Per-block precision: contexts, the pb_mv_precision mapping and the bytes against AVM's
// write_pb_mv_precision (static in bitstream.c, copied below).

enum class NeighbourKind : uint8_t {
    Missing,
    Intra,
    Intrabc,
    Inter,
};

void avm_write_pb_mv_precision(
    AV2_COMMON const& cm,
    MACROBLOCKD* xd,
    FRAME_CONTEXT* fc,
    avm_writer* w
) {
    MB_MODE_INFO const* const mbmi = xd->mi[0];
    int const down_ctx = av2_get_pb_mv_precision_down_context(&cm, xd);
    int const mpp_flag_context = av2_get_mpp_flag_context(&cm, xd);
    int const mpp_flag = mbmi->pb_mv_precision == mbmi->most_probable_pb_mv_precision ? 1 : 0;
    avm_write_symbol(w, mpp_flag, fc->pb_mv_mpp_flag_cdf[mpp_flag_context], 2);
    if (mpp_flag == 0) {
        PRECISION_SET const* const precision_def = &av2_mv_precision_sets[mbmi->mb_precision_set];
        int const down = av2_get_pb_mv_precision_index(mbmi);
        int const nsymbs = precision_def->num_precisions - 1;
        avm_write_symbol(
            w,
            down,
            fc->pb_mv_precision_cdf[down_ctx][mbmi->max_mv_precision - MV_PRECISION_HALF_PEL],
            nsymbs
        );
    }
}

void check_precision_syntax(Coverage& cov) {
    Rng rng(4506);
    AvmBlock a;
    AV2_COMMON& cm = *a.cm;
    std::unique_ptr<FrameContext> const initial = default_context();
    auto const fc = std::make_unique<FrameContext>(*initial);
    std::unique_ptr<FRAME_CONTEXT> const avm_fc = to_avm(*initial);
    RangeEncoder enc;
    AvmWriter avm;
    std::array constexpr frames{
        MvPrecision::HalfPel,
        MvPrecision::QuarterPel,
        MvPrecision::EighthPel
    };

    // Each block and its two neighbours (nullopt where missing), to decode them again.
    struct Written {
        MvPrecision block;
        MB_MODE_INFO mbmi;
        std::array<std::optional<MB_MODE_INFO>, 2> neighbours;
    };

    std::vector<Written> written;
    for (int i = 0; i < 40000; ++i) {
        MvPrecision const frame = frames[static_cast<size_t>(below(rng, 3))];
        std::array<MvPrecision, 4> allowed{frame};
        for (int k = 0; k < 3; ++k) {
            allowed[static_cast<size_t>(k) + 1] = nyav2::precision_from_pb_index(frame, k);
        }
        auto const pick = [&] {
            return allowed[static_cast<size_t>(below(rng, 4))];
        };
        MvPrecision const block = coin(rng) ? frame : pick();
        CHECK(nyav2::block_precision_allowed(frame, block));

        MB_MODE_INFO& mbmi = *a.mbmi;
        mbmi = MB_MODE_INFO{};
        mbmi.mode = NEWMV;
        mbmi.ref_frame[0] = 0;
        mbmi.ref_frame[1] = NONE_FRAME;
        mbmi.max_mv_precision = avm_precision(frame);
        set_default_precision_set(&cm, &mbmi, BLOCK_16X16);
        set_most_probable_mv_precision(&cm, &mbmi, BLOCK_16X16);
        mbmi.pb_mv_precision = avm_precision(block);
        CHECK(mbmi.most_probable_pb_mv_precision == avm_precision(frame));

        std::vector<PrecisionNeighbour> neighbours;
        for (size_t n = 0; n < 2; ++n) {
            auto const kind = static_cast<NeighbourKind>(below(rng, 4));
            MB_MODE_INFO& nb = a.neighbours[n];
            nb = MB_MODE_INFO{};
            a.xd->neighbors[n] = kind == NeighbourKind::Missing ? nullptr : &nb;
            nb.max_mv_precision = avm_precision(frame);
            nb.most_probable_pb_mv_precision = avm_precision(frame);
            nb.ref_frame[0] = kind == NeighbourKind::Inter ? 1 : INTRA_FRAME;
            nb.ref_frame[1] = NONE_FRAME;
            nb.use_intrabc[0] = kind == NeighbourKind::Intrabc ? 1 : 0;
            MvPrecision const nb_precision = kind == NeighbourKind::Inter ? pick() : frame;
            nb.pb_mv_precision = avm_precision(nb_precision);
            // 5.20.4.1: an intra or intra block copy block stores 0 and FrameMvPrecision; an
            // inter block whether it kept the frame's precision.
            if (kind != NeighbourKind::Missing) {
                neighbours.push_back(
                    {kind == NeighbourKind::Inter && nb_precision == frame, nb_precision}
                );
            }
        }
        int const mpp_ctx = nyav2::most_probable_precision_context(neighbours);
        int const down_ctx = nyav2::pb_mv_precision_context(neighbours, frame);
        same("mpp context", mpp_ctx, av2_get_mpp_flag_context(&cm, a.xd.get()), i);
        same("down context", down_ctx, av2_get_pb_mv_precision_down_context(&cm, a.xd.get()), i);
        if (block != frame) {
            int const index = nyav2::pb_index_from_precision(frame, block);
            same("pb index", index, av2_get_pb_mv_precision_index(&mbmi), i);
            same(
                "precision from index",
                nyav2::to_int(nyav2::precision_from_pb_index(frame, index)),
                av2_get_precision_from_index(&mbmi, index),
                i
            );
            cov.pb_index[static_cast<size_t>(index)]++;
            cov.down_ctx[static_cast<size_t>(down_ctx)]++;
        }
        cov.mpp_ctx[static_cast<size_t>(mpp_ctx)]++;
        cov.most_probable[block == frame ? 1 : 0]++;

        nyav2::write_mv_precision(enc, *fc, frame, block, neighbours);
        avm_write_pb_mv_precision(cm, a.xd.get(), avm_fc.get(), &avm.w);
        Written& w = written.emplace_back(Written{block, mbmi, {}});
        for (size_t n = 0; n < 2; ++n) {
            if (a.xd->neighbors[n] != nullptr) {
                w.neighbours[n] = a.neighbours[n];
            }
        }
    }
    avm.finish();
    std::vector<uint8_t> const bytes = enc.finish();
    same_bytes("mv precision", bytes, avm.w, avm.buffer.data());
    CHECK(same_context(*fc, *avm_fc));

    // AVM's decoder reads every precision back.
    avm_reader r{};
    CHECK(avm_reader_init(&r, bytes.data(), bytes.size()) == 0);
    r.allow_update_cdf = 1;
    std::unique_ptr<FRAME_CONTEXT> const read_fc = to_avm(*initial);
    a.xd->tile_ctx = read_fc.get();
    for (size_t i = 0; i < written.size(); ++i) {
        Written const& w = written[i];
        *a.mbmi = w.mbmi;
        cm.features.most_probable_fr_mv_precision = w.mbmi.max_mv_precision;
        cm.features.fr_mv_precision = w.mbmi.max_mv_precision;
        for (size_t n = 0; n < 2; ++n) {
            if (w.neighbours[n]) {
                a.neighbours[n] = *w.neighbours[n];
            }
            a.xd->neighbors[n] = w.neighbours[n] ? &a.neighbours[n] : nullptr;
        }
        same(
            "decoded precision",
            nyav2::to_int(w.block),
            av2_read_pb_mv_precision(&cm, a.xd.get(), &r),
            static_cast<int64_t>(i)
        );
    }
    CHECK(same_context(*fc, *read_fc));
    a.xd->tile_ctx = nullptr;

    // Which blocks code the precision, against is_pb_mv_precision_active.
    for (int i = 0; i < 20000; ++i) {
        PredictionMode const mode = random_inter_mode(rng);
        bool const enable_flex_mvres = coin(rng);
        bool const use_pb_mv_precision = coin(rng);
        bool const enable_adaptive_mvd = coin(rng);
        bool const use_amvd = nyav2::amvd_allowed(enable_adaptive_mvd, mode) && coin(rng);
        MvPrecision const frame = std::array{
            MvPrecision::OnePel,
            MvPrecision::HalfPel,
            MvPrecision::QuarterPel,
            MvPrecision::EighthPel
        }[static_cast<size_t>(below(rng, 4))];
        MB_MODE_INFO& mbmi = *a.mbmi;
        mbmi = MB_MODE_INFO{};
        mbmi.mode = static_cast<PREDICTION_MODE>(nyav2::to_index(mode));
        mbmi.use_amvd = use_amvd ? 1 : 0;
        mbmi.max_mv_precision = avm_precision(frame);
        cm.seq_params.enable_flex_mvres = enable_flex_mvres ? 1 : 0;
        cm.seq_params.enable_adaptive_mvd = enable_adaptive_mvd ? 1 : 0;
        cm.features.use_pb_mv_precision = use_pb_mv_precision;
        // UsePerBlockMvPrecision is 0 at OnePel (force_integer_mv).
        bool const flex = enable_flex_mvres && use_pb_mv_precision && frame >= MvPrecision::HalfPel;
        bool const coded = nyav2::mv_precision_coded(flex, mode, enable_adaptive_mvd && use_amvd);
        same(
            "precision coded",
            coded ? 1 : 0,
            is_pb_mv_precision_active(&cm, &mbmi, BLOCK_16X16),
            i
        );
        cov.precision_coded[coded ? 1 : 0]++;
    }
}

// ---------------------------------------------------------------------------------------
// use_amvd against AVM's context, index and the symbol it writes.

void check_amvd(Coverage& cov) {
    Rng rng(4507);
    AvmBlock a;
    std::unique_ptr<FrameContext> const initial = default_context();
    auto const fc = std::make_unique<FrameContext>(*initial);
    std::unique_ptr<FRAME_CONTEXT> const avm_fc = to_avm(*initial);
    RangeEncoder enc;
    AvmWriter avm;
    for (size_t m = 0; m < nyav2::prediction_mode_count; ++m) {
        auto const mode = static_cast<PredictionMode>(m);
        auto const avm_mode = static_cast<PREDICTION_MODE>(m);
        same(
            "allow_amvd_mode",
            nyav2::amvd_allowed(true, mode) ? 1 : 0,
            allow_amvd_mode(avm_mode),
            static_cast<int64_t>(m)
        );
        CHECK(!nyav2::amvd_allowed(false, mode));
        same(
            "has_newmv",
            nyav2::has_newmv(mode) ? 1 : 0,
            have_newmv_in_inter_mode(avm_mode),
            static_cast<int64_t>(m)
        );
        same(
            "has_nearmv",
            nyav2::has_nearmv(mode) ? 1 : 0,
            have_nearmv_in_inter_mode(avm_mode),
            static_cast<int64_t>(m)
        );
        if (nyav2::amvd_allowed(true, mode)) {
            same(
                "amvd index",
                nyav2::amvd_cdf_index(mode),
                amvd_mode_to_index(avm_mode),
                static_cast<int64_t>(m)
            );
        }
    }
    for (int i = 0; i < 30000; ++i) {
        PredictionMode mode = random_inter_mode(rng);
        while (!nyav2::amvd_allowed(true, mode)) {
            mode = random_inter_mode(rng);
        }
        int const ref_frame = below(rng, 3);
        MB_MODE_INFO& mbmi = *a.mbmi;
        mbmi = MB_MODE_INFO{};
        mbmi.mode = static_cast<PREDICTION_MODE>(nyav2::to_index(mode));
        mbmi.ref_frame[0] = static_cast<MV_REFERENCE_FRAME>(ref_frame);
        std::vector<AmvdNeighbour> neighbours;
        for (size_t n = 0; n < 2; ++n) {
            auto const kind = static_cast<NeighbourKind>(below(rng, 4));
            MB_MODE_INFO& nb = a.neighbours[n];
            nb = MB_MODE_INFO{};
            a.xd->neighbors_line_buffer[n] = kind == NeighbourKind::Missing ? nullptr : &nb;
            bool const inter = kind == NeighbourKind::Inter;
            PredictionMode const nb_mode = inter ? random_inter_mode(rng) : PredictionMode::Dc;
            nb.mode = static_cast<PREDICTION_MODE>(nyav2::to_index(nb_mode));
            nb.ref_frame[0] = inter ? static_cast<MV_REFERENCE_FRAME>(below(rng, 3)) : INTRA_FRAME;
            nb.use_intrabc[0] = kind == NeighbourKind::Intrabc ? 1 : 0;
            // use_amvd is only coded, so only 1, for the modes allow_amvd_mode accepts.
            nb.use_amvd = inter && nyav2::amvd_allowed(true, nb_mode) && coin(rng, 60) ? 1 : 0;
            if (kind != NeighbourKind::Missing) {
                neighbours.push_back({nb.ref_frame[0], nb.use_amvd != 0});
            }
        }
        int const ctx = nyav2::amvd_context(neighbours, ref_frame);
        same("amvd context", ctx, get_amvd_context(a.xd.get()), i);
        bool const use_amvd = coin(rng);
        cov.amvd_ctx[static_cast<size_t>(ctx)]++;
        cov.use_amvd[use_amvd ? 1 : 0]++;
        nyav2::write_use_amvd(enc, *fc, mode, use_amvd, ctx);
        avm_write_symbol(
            &avm.w,
            use_amvd ? 1 : 0,
            avm_fc->amvd_mode_cdf[amvd_mode_to_index(mbmi.mode)][get_amvd_context(a.xd.get())],
            2
        );
    }
    avm.finish();
    same_bytes("use_amvd", enc.finish(), avm.w, avm.buffer.data());
    CHECK(same_context(*fc, *avm_fc));
}

// ---------------------------------------------------------------------------------------
// read_intrabc_info: bytes against AVM's write_intrabc_info (static in bitstream.c, copied
// below), and decoded with AVM's read_intrabc_info and assign_dv (static in decodemv.c).

struct IntrabcCase {
    IntrabcSyntax syntax;
    Mv mv;
    Mv ref;
    std::array<NeighbourKind, 2> morph_neighbours{};
    std::array<bool, 2> neighbour_morph{};
};

void set_morph_neighbours(AvmBlock& a, IntrabcCase const& k) {
    for (size_t n = 0; n < 2; ++n) {
        MB_MODE_INFO& nb = a.neighbours[n];
        nb = MB_MODE_INFO{};
        a.xd->neighbors[n] = k.morph_neighbours[n] == NeighbourKind::Missing ? nullptr : &nb;
        nb.use_intrabc[0] = k.morph_neighbours[n] == NeighbourKind::Intrabc ? 1 : 0;
        nb.ref_frame[0] = k.morph_neighbours[n] == NeighbourKind::Inter ? 1 : INTRA_FRAME;
        // morph_pred is only coded, so only 1, for intra block copy blocks; AVM tests both.
        nb.morph_pred = k.neighbour_morph[n] ? 1 : 0;
    }
}

void avm_write_intrabc_info(AvmBlock& a, IntrabcCase const& k, FRAME_CONTEXT* fc, avm_writer* w) {
    IntrabcSyntax const& s = k.syntax;
    avm_write_symbol(w, s.intrabc_mode ? 1 : 0, fc->intrabc_mode_cdf, 2);
    int const max_ref_bv_num = s.tools.max_bvp_drl_bits + 1;
    for (int idx = 0; idx < max_ref_bv_num - 1; ++idx) {
        avm_write_bit(w, s.ref_mv_idx != idx ? 1 : 0);
        if (s.ref_mv_idx == idx) {
            break;
        }
    }
    MvSubpelPrecision const pb = avm_precision(s.precision);
    if (!s.tools.force_integer_mv && !s.intrabc_mode) {
        int const index = av2_intraBc_precision_to_index[pb];
        avm_write_symbol(
            w,
            index,
            fc->intrabc_bv_precision_cdf[0],
            av2_intraBc_precision_sets.num_precisions
        );
    }
    if (!s.intrabc_mode) {
        MV const mv = to_avm(k.mv);
        MV const ref = to_avm(k.ref);
        av2_encode_dv(w, &mv, &ref, &fc->ndvc, pb);
        MV low_prec_ref_mv = ref;
        if (pb < MV_PRECISION_HALF_PEL) {
            lower_mv_precision(&low_prec_ref_mv, pb);
        }
        MV const diff{mv.row - low_prec_ref_mv.row, mv.col - low_prec_ref_mv.col};
        if (diff.row != 0) {
            avm_write_literal(w, diff.row < 0 ? 1 : 0, 1);
        }
        if (diff.col != 0) {
            avm_write_literal(w, diff.col < 0 ? 1 : 0, 1);
        }
    }
    if (s.tools.morph_pred_allowed) {
        set_morph_neighbours(a, k);
        avm_write_symbol(
            w,
            s.morph_pred ? 1 : 0,
            fc->morph_pred_cdf[get_morph_pred_ctx(a.xd.get())],
            2
        );
    }
}

struct AvmIntrabc {
    int intrabc_mode = 0;
    int drl = 0;
    MvSubpelPrecision precision = MV_PRECISION_QTR_PEL;
    MV diff = kZeroMv;
    int morph_pred = 0;
};

AvmIntrabc avm_read_intrabc_info(
    AvmBlock& a,
    IntrabcCase const& k,
    FRAME_CONTEXT* fc,
    avm_reader* r
) {
    IntrabcSyntax const& s = k.syntax;
    AvmIntrabc out;
    // set_default_intraBC_bv_precision.
    out.precision =
        s.tools.force_integer_mv
            ? static_cast<MvSubpelPrecision>(MV_PRECISION_ONE_PEL)
            : av2_intraBc_precision_sets.precision[av2_intraBc_precision_sets.num_precisions - 1];
    out.intrabc_mode = avm_read_symbol(r, fc->intrabc_mode_cdf, 2, ACCT_INFO());
    // read_intrabc_drl_idx.
    int const max_ref_bv_cnt = s.tools.max_bvp_drl_bits + 1;
    for (int idx = 0; idx < max_ref_bv_cnt - 1; ++idx) {
        int const bit = avm_read_bit(r, ACCT_INFO());
        out.drl = idx + bit;
        if (bit == 0) {
            break;
        }
    }
    // is_intraBC_bv_precision_active.
    if (!s.tools.force_integer_mv && out.intrabc_mode == 0) {
        int const index = avm_read_symbol(
            r,
            fc->intrabc_bv_precision_cdf[0],
            av2_intraBc_precision_sets.num_precisions,
            ACCT_INFO()
        );
        out.precision = av2_intraBc_precision_sets.precision[index];
    }
    if (out.intrabc_mode == 0) {
        // assign_dv.
        AvmMvdState const state{
            .coded = {true, false},
            .precision = out.precision,
            .adaptive = false,
            .intrabc = true
        };
        out.diff = avm_read_mvds(r, fc, state)[0];
    }
    if (s.tools.morph_pred_allowed) {
        set_morph_neighbours(a, k);
        out.morph_pred =
            avm_read_symbol(r, fc->morph_pred_cdf[get_morph_pred_ctx(a.xd.get())], 2, ACCT_INFO());
    }
    return out;
}

IntrabcCase random_intrabc_case(Rng& rng, Coverage& cov) {
    IntrabcCase k;
    IntrabcSyntax& s = k.syntax;
    s.tools.force_integer_mv = coin(rng, 25);
    s.tools.max_bvp_drl_bits = 1 + below(rng, nyav2::max_ref_bv_stack_size - 1);
    s.tools.morph_pred_allowed = coin(rng, 60);
    s.intrabc_mode = coin(rng, 30);
    s.ref_mv_idx = below(rng, s.tools.max_bvp_drl_bits + 1);
    bool const precision_coded = !s.intrabc_mode && !s.tools.force_integer_mv;
    if (precision_coded) {
        s.precision = coin(rng) ? MvPrecision::OnePel : MvPrecision::QuarterPel;
    } else {
        s.precision = s.tools.force_integer_mv ? MvPrecision::OnePel : MvPrecision::QuarterPel;
    }
    // Block vector stacks hold whole or quarter sample vectors.
    k.ref = {(below(rng, 1 << 12) - (1 << 11)) * 2, (below(rng, 1 << 12) - (1 << 11)) * 2};
    if (!s.intrabc_mode) {
        Mv diff = coin(rng, 70) ? Mv{(below(rng, 512) - 256) * 8, (below(rng, 512) - 256) * 8}
                                : random_shell_difference(rng, s.precision);
        int const step = 1 << nyav2::precision_shift(s.precision);
        diff.row = std::clamp(diff.row, -(1 << 14), 1 << 14) / step * step;
        diff.col = std::clamp(diff.col, -(1 << 14), 1 << 14) / step * step;
        Mv const lowered = s.precision < MvPrecision::HalfPel
                               ? nyav2::lower_mv_precision(k.ref, s.precision)
                               : k.ref;
        k.mv = {lowered.row + diff.row, lowered.col + diff.col};
        s.diff = nyav2::mv_difference(k.mv, k.ref, s.precision, false);
        CHECK(s.diff == diff);
    } else {
        k.mv = k.ref;
    }
    std::array<bool, 2> morphs{};
    for (size_t n = 0; n < 2; ++n) {
        k.morph_neighbours[n] = static_cast<NeighbourKind>(below(rng, 4));
        k.neighbour_morph[n] = k.morph_neighbours[n] == NeighbourKind::Intrabc && coin(rng, 60);
        // MorphPreds (5.20.4.1) is use_intrabc && morph_pred.
        morphs[n] = k.neighbour_morph[n];
    }
    std::span<bool const> present{morphs};
    s.morph_context = nyav2::morph_pred_context(present);
    s.morph_pred = s.tools.morph_pred_allowed && coin(rng);
    CHECK(nyav2::intrabc_syntax_codable(s));
    cov.intrabc_mode[s.intrabc_mode ? 1 : 0]++;
    cov.intrabc_drl[static_cast<size_t>(s.ref_mv_idx)]++;
    if (precision_coded) {
        cov.intrabc_precision[s.precision == MvPrecision::QuarterPel ? 1 : 0]++;
    }
    cov.intrabc_force_integer += static_cast<int>(s.tools.force_integer_mv);
    cov.morph_allowed[s.tools.morph_pred_allowed ? 1 : 0]++;
    if (s.tools.morph_pred_allowed) {
        cov.morph_ctx[static_cast<size_t>(s.morph_context)]++;
        cov.morph_pred[s.morph_pred ? 1 : 0]++;
    }
    if (!s.intrabc_mode) {
        cov.note_difference(s.diff, s.precision, false);
    }
    return k;
}

void check_intrabc(Coverage& cov) {
    Rng rng(4508);
    AvmBlock a;
    std::unique_ptr<FrameContext> const initial = default_context();
    auto const fc = std::make_unique<FrameContext>(*initial);
    std::unique_ptr<FRAME_CONTEXT> const avm_fc = to_avm(*initial);
    RangeEncoder enc;
    AvmWriter avm;
    std::vector<IntrabcCase> cases;
    for (int i = 0; i < 20000; ++i) {
        cases.push_back(random_intrabc_case(rng, cov));
        IntrabcCase const& k = cases.back();
        set_morph_neighbours(a, k);
        same("morph context", k.syntax.morph_context, get_morph_pred_ctx(a.xd.get()), i);
        nyav2::write_intrabc_info(enc, *fc, k.syntax);
        avm_write_intrabc_info(a, k, avm_fc.get(), &avm.w);
    }
    avm.finish();
    std::vector<uint8_t> const bytes = enc.finish();
    same_bytes("intrabc info", bytes, avm.w, avm.buffer.data());
    CHECK(same_context(*fc, *avm_fc));

    avm_reader r{};
    CHECK(avm_reader_init(&r, bytes.data(), bytes.size()) == 0);
    r.allow_update_cdf = 1;
    std::unique_ptr<FRAME_CONTEXT> const read_fc = to_avm(*initial);
    for (size_t i = 0; i < cases.size(); ++i) {
        IntrabcSyntax const& s = cases[i].syntax;
        AvmIntrabc const back = avm_read_intrabc_info(a, cases[i], read_fc.get(), &r);
        auto const where = static_cast<int64_t>(i);
        same("intrabc_mode", back.intrabc_mode, s.intrabc_mode ? 1 : 0, where);
        same("drl", back.drl, s.ref_mv_idx, where);
        same("precision", back.precision, nyav2::to_int(s.precision), where);
        if (!s.intrabc_mode) {
            same("block vector row", back.diff.row, s.diff.row, where);
            same("block vector col", back.diff.col, s.diff.col, where);
        }
        same("morph_pred", back.morph_pred, s.morph_pred ? 1 : 0, where);
    }
    CHECK(same_context(*fc, *read_fc));
}

} // namespace

int main() {
    // The reader decodes through AVM's rtcd (od_ec_decode_cdf_q15); pin it to C.
    setenv("AVM_SIMD_CAPS", "0", 1);
    avm_dsp_rtcd();
    Coverage cov;
    check_precision_helpers();
    check_codable_range();
    check_magnitudes(cov);
    check_block_vector_magnitudes();
    check_difference_syntax(cov);
    check_sign_derivation(cov);
    check_precision_syntax(cov);
    check_amvd(cov);
    check_intrabc(cov);
    cov.check();
    return check_result();
}
