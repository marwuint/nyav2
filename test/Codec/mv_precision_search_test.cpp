#include "Codec/mv_precision_search.hpp"
#include "Entropy/mv_writer.hpp"
#include "check.hpp"

int main() {
    using namespace nyav2;
    using enum MvPrecision;
    Mv const pred{.row = 12, .col = -13};
    CHECK(decision::new_mv_predictor(pred, OnePel) == (Mv{.row = 8, .col = -16}));
    CHECK(decision::new_mv_predictor(pred, HalfPel) == pred);
    CHECK(
        decision::rounded_new_mv({.row = 23, .col = -29}, pred, OnePel)
        == (Mv{.row = 24, .col = -32})
    );
    CHECK(
        decision::rounded_new_mv({.row = 22, .col = -28}, pred, HalfPel)
        == (Mv{.row = 20, .col = -29})
    );
    for (auto const frame : {QuarterPel, EighthPel}) {
        for (int i = 0; i < 3; ++i) {
            auto const precision = precision_from_pb_index(frame, i);
            auto const mv = decision::rounded_new_mv({.row = 71, .col = -78}, pred, precision);
            CHECK(mv.has_value());
            CHECK(mv_difference_codable(
                mv_difference(mv.value_or(Mv{}), pred, precision, false),
                precision,
                false
            ));
        }
    }
    return check_result();
}
