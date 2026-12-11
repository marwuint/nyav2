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
    Mv const diff{.row = 10, .col = -14};
    CHECK(projected_difference(opposite, diff, 0, false) == (Mv{.row = -5, .col = 7}));
    CHECK(projected_difference(opposite, diff, 1, false) == (Mv{.row = -10, .col = 7}));
    CHECK(projected_difference(opposite, diff, 2, false) == (Mv{.row = -5, .col = 14}));
    CHECK(projected_difference(opposite, diff, 3, false) == (Mv{.row = -2, .col = 7}));
    CHECK(projected_difference(opposite, diff, 4, false) == (Mv{.row = -5, .col = 3}));
    CHECK(projected_difference(opposite, diff, 1, true) == (Mv{.row = -10, .col = 14}));
    CHECK(projected_difference(opposite, diff, 2, true) == (Mv{.row = -2, .col = 3}));
    auto const same = joint_projection(tools, {2, 0});
    CHECK(same.base == 0);
    CHECK(same.numerator == 2);
    CHECK(joint_projection(tools, {1, 2}).base == 0);
    CHECK(adaptive_difference({.row = -12, .col = 31}) == (Mv{.row = -8, .col = 32}));
    CHECK(adaptive_difference({.row = 1, .col = -999}) == (Mv{.row = 0, .col = -128}));
    MvdSyntax syntax{
        .diffs = {Mv{.row = 0, .col = 8}, std::nullopt},
        .precision = MvPrecision::OnePel,
        .sign_derivation_allowed = true,
    };
    CHECK(!mvd_syntax_codable(syntax));
    settle_sign(syntax);
    CHECK(mvd_syntax_codable(syntax));
    CHECK(syntax.diffs[0] == (Mv{.row = 0, .col = 16}));
    syntax.new_new = true;
    syntax.diffs = {Mv{.row = -8, .col = 8}, Mv{.row = 8, .col = -8}};
    settle_sign(syntax);
    CHECK(mvd_syntax_codable(syntax));
    CHECK(syntax.diffs[1] == (Mv{.row = 8, .col = -16}));
    return check_result();
}
