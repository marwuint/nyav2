#include "Codec/mv_precision_search.hpp"
#include "Entropy/mv_writer.hpp"
#include "check.hpp"

int main() {
    using namespace nyav2;
    using enum MvPrecision;
    Mv const pred{12, -13};
    CHECK(decision::new_mv_predictor(pred, OnePel) == (Mv{8, -16}));
    CHECK(decision::new_mv_predictor(pred, HalfPel) == pred);
    CHECK(decision::rounded_new_mv({23, -29}, pred, OnePel) == (Mv{24, -32}));
    CHECK(decision::rounded_new_mv({22, -28}, pred, HalfPel) == (Mv{20, -29}));
    for (auto frame : {QuarterPel, EighthPel}) {
        for (int i = 0; i < 3; ++i) {
            auto const precision = precision_from_pb_index(frame, i);
            auto const mv = decision::rounded_new_mv({71, -78}, pred, precision);
            CHECK(mv.has_value());
            CHECK(
                mv_difference_codable(mv_difference(*mv, pred, precision, false), precision, false)
            );
        }
    }
    return check_result();
}
