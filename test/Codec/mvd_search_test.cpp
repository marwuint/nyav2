#include "Codec/mvd_search.hpp"
#include "check.hpp"

int main() {
    using namespace nyav2;
    using namespace nyav2::decision;
    InterFrameTools tools;
    tools.order_hint = 10;
    tools.ref_order_hints = {8, 14, 6};
    auto const opposite = joint_projection(tools, {0, 1});
    CHECK(opposite.base == 1);
    CHECK(opposite.numerator == -2);
    CHECK(opposite.denominator == 4);
    Mv const diff{10, -14};
    CHECK(projected_difference(opposite, diff, 0, false) == (Mv{-5, 7}));
    CHECK(projected_difference(opposite, diff, 1, false) == (Mv{-10, 7}));
    CHECK(projected_difference(opposite, diff, 2, false) == (Mv{-5, 14}));
    CHECK(projected_difference(opposite, diff, 3, false) == (Mv{-2, 7}));
    CHECK(projected_difference(opposite, diff, 4, false) == (Mv{-5, 3}));
    CHECK(projected_difference(opposite, diff, 1, true) == (Mv{-10, 14}));
    CHECK(projected_difference(opposite, diff, 2, true) == (Mv{-2, 3}));
    auto const same = joint_projection(tools, {2, 0});
    CHECK(same.base == 0);
    CHECK(same.numerator == 2);
    CHECK(joint_projection(tools, {1, 2}).base == 0);
    CHECK(adaptive_difference({-12, 31}) == (Mv{-8, 32}));
    CHECK(adaptive_difference({1, -999}) == (Mv{0, -128}));
    MvdSyntax syntax{
        .diffs = {Mv{0, 8}, std::nullopt},
        .precision = MvPrecision::OnePel,
        .sign_derivation_allowed = true
    };
    CHECK(!mvd_syntax_codable(syntax));
    settle_sign(syntax);
    CHECK(mvd_syntax_codable(syntax));
    CHECK(syntax.diffs[0] == (Mv{0, 16}));
    syntax.new_new = true;
    syntax.diffs = {Mv{-8, 8}, Mv{8, -8}};
    settle_sign(syntax);
    CHECK(mvd_syntax_codable(syntax));
    CHECK(syntax.diffs[1] == (Mv{8, -16}));
    return check_result();
}
