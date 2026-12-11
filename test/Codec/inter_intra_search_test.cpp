#include "Codec/inter_intra_search.hpp"
#include "check.hpp"

int main() {
    using namespace nyav2;
    using decision::inter_intra_prediction_mode;
    CHECK(inter_intra_prediction_mode(InterIntraMode::Dc) == PredictionMode::Dc);
    CHECK(inter_intra_prediction_mode(InterIntraMode::H) == PredictionMode::H);
    CHECK(inter_intra_prediction_mode(InterIntraMode::V) == PredictionMode::V);
    CHECK(inter_intra_prediction_mode(InterIntraMode::Smooth) == PredictionMode::Smooth);
    return check_result();
}
