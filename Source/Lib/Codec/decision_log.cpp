#include "Codec/decision_log.hpp"

#include <array>
#include <string_view>

namespace nyav2 {

namespace {

constexpr std::array<std::string_view, decision_kind_count> kind_names{
    "superblock",
    "partition",
    "luma_mode",
    "chroma_mode",
    "tx_partition",
    "tx_type",
    "inter_reference",
    "motion_centre",
    "compound_reference",
    "cfl",
    "mrl",
    "ist",
};

void field(std::string& out, int64_t value) {
    out += '\t';
    out += std::to_string(value);
}

} // namespace

std::string decision_log_columns() {
    std::string out =
        "display_order\tkind\tmi_row\tmi_col\tsize\tsub\tfull_search\tmean\tvariance\tgradient_x"
        "\tgradient_y";
    for (size_t i = 0; i < gradient_bins; ++i) {
        out += "\thistogram" + std::to_string(i);
    }
    out += "\tleft_joint_mode\tabove_joint_mode\tleft_size\tabove_size\tlegal\tdepth\trect_depth"
           "\tluma_joint_mode\ttx_partition\ttx_index\ttx_size\trow4\tcol4\tintra_dir"
           "\tresidual_sse\texact_count\trefine_count\tearly_exit\tchosen\tcandidates";
    return out;
}

// Columns as `decision_log_columns` names them. `candidates` is a comma-separated list of
// value:prediction_cost:plain_cost:cost, -1 for a cost the search did not compute; `size`, the
// modes and the transform fields are the numbers the syntax codes.
std::string format_decision_record(int64_t display_order, DecisionRecord const& record) {
    std::string out = std::to_string(display_order);
    out += '\t';
    out += kind_names[to_index(record.key.kind)];
    field(out, record.key.mi_row);
    field(out, record.key.mi_col);
    field(out, static_cast<int64_t>(record.key.size));
    field(out, record.key.sub);
    field(out, record.full_search ? 1 : 0);
    LoggedFeatures const& f = record.features;
    field(out, f.source.mean);
    field(out, f.source.variance);
    field(out, static_cast<int64_t>(f.source.gradient_x));
    field(out, static_cast<int64_t>(f.source.gradient_y));
    for (uint64_t const bin : f.source.gradient_histogram) {
        field(out, static_cast<int64_t>(bin));
    }
    field(out, f.left_joint_mode);
    field(out, f.above_joint_mode);
    field(out, static_cast<int64_t>(f.left_size));
    field(out, static_cast<int64_t>(f.above_size));
    field(out, f.legal);
    field(out, f.depth);
    field(out, f.rect_depth);
    field(out, is_valid(f.luma) ? joint_index(f.luma) : -1);
    field(out, static_cast<int64_t>(f.tx_partition));
    field(out, f.tx_index);
    field(out, static_cast<int64_t>(f.tx_size));
    field(out, f.row4);
    field(out, f.col4);
    field(out, static_cast<int64_t>(f.intra_dir));
    field(out, f.residual_sse);
    field(out, record.exact_count);
    field(out, record.refine_count);
    field(out, static_cast<int64_t>(record.early_exit));
    field(out, record.chosen);
    out += '\t';
    bool first = true;
    for (LoggedCandidate const& candidate : record.candidates) {
        if (!first) {
            out += ',';
        }
        first = false;
        out += std::to_string(candidate.value);
        out += ':';
        out += std::to_string(candidate.prediction_cost);
        out += ':';
        out += std::to_string(candidate.plain_cost);
        out += ':';
        out += std::to_string(candidate.cost);
    }
    return out;
}

} // namespace nyav2
