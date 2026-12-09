#include "Common/tx_size.hpp"
#include "Quant/qmatrix.hpp"
#include "Quant/tcq.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <span>
#include <vector>

extern "C" {
#include "av2/common/av2_common_int.h"
#include "av2/common/quant_common.h"
}

namespace {

using nyav2::FundamentalQm;
using nyav2::QmSet;
using nyav2::QmVal;
using nyav2::TxSize;

constexpr int tx_size_total = static_cast<int>(nyav2::tx_size_count);
constexpr int total = nyav2::qm_total_size;

bool same(std::span<QmVal const> ours, qm_val_t const* theirs, size_t count) {
    return ours.size() == count && std::equal(ours.begin(), ours.end(), theirs);
}

// Both predefined tables, entry for entry.
void check_predefined_tables() {
    CHECK(total == QM_TOTAL_SIZE);
    CHECK(nyav2::qm_level_count == NUM_QM_LEVELS);
    for (size_t level = 0; level < nyav2::qm_data_level_count; ++level) {
        for (size_t set = 0; set < 2; ++set) {
            CHECK(
                std::equal(
                    nyav2::detail::predefined_iwt_matrix[level][set].begin(),
                    nyav2::detail::predefined_iwt_matrix[level][set].end(),
                    predefined_iwt_matrix_ref[level][set]
                )
            );
            CHECK(
                std::equal(
                    nyav2::detail::predefined_wt_matrix[level][set].begin(),
                    nyav2::detail::predefined_wt_matrix[level][set].end(),
                    predefined_wt_matrix_ref[level][set]
                )
            );
        }
    }
}

// The transform size that stores a matrix, for every size.
void check_adjusted_tx_size() {
    for (int t = 0; t < tx_size_total; ++t) {
        auto const size = TxSize{static_cast<uint8_t>(t)};
        CHECK(
            static_cast<int>(nyav2::coded_tx_size(size))
            == av2_get_adjusted_tx_size(static_cast<TX_SIZE>(t))
        );
    }
}

// Every level, plane and transform size, forward and inverse, for each plane count.
void check_qm_init() {
    auto params = std::make_unique<CommonQuantParams>();
    for (int num_planes = 1; num_planes <= nyav2::qm_max_planes; ++num_planes) {
        av2_qm_init(params.get(), num_planes);
        QmSet const set = QmSet::init(num_planes);
        CHECK(set.num_planes() == num_planes);
        for (int level = 0; level < NUM_QM_LEVELS; ++level) {
            for (int plane = 0; plane < num_planes; ++plane) {
                for (int t = 0; t < tx_size_total; ++t) {
                    auto const size = TxSize{static_cast<uint8_t>(t)};
                    auto const tx = static_cast<TX_SIZE>(t);
                    qm_val_t const* const fwd = av2_qmatrix(params.get(), level, plane, tx);
                    qm_val_t const* const inv = av2_iqmatrix(params.get(), level, plane, tx);
                    auto const ours_fwd = set.qmatrix(level, plane, size);
                    auto const ours_inv = set.iqmatrix(level, plane, size);
                    if (level == NUM_QM_LEVELS - 1) {
                        CHECK(fwd == nullptr && inv == nullptr);
                        CHECK(ours_fwd.empty() && ours_inv.empty());
                        continue;
                    }
                    auto const count =
                        static_cast<size_t>(tx_size_2d[av2_get_adjusted_tx_size(tx)]);
                    CHECK(same(ours_fwd, fwd, count));
                    CHECK(same(ours_inv, inv, count));
                }
            }
        }
    }
}

FundamentalQm random_base(std::mt19937& rng, int low) {
    std::uniform_int_distribution<int> dist(low, 255);
    FundamentalQm base{};
    for (int plane = 0; plane < nyav2::qm_max_planes; ++plane) {
        auto const p = static_cast<size_t>(plane);
        for (QmVal& v : base.square[p]) {
            v = static_cast<QmVal>(dist(rng));
        }
        for (QmVal& v : base.wide[p]) {
            v = static_cast<QmVal>(dist(rng));
        }
        for (QmVal& v : base.tall[p]) {
            v = static_cast<QmVal>(dist(rng));
        }
    }
    return base;
}

// AVM takes the base matrices as qm_val_t*** indexed [8x8, 8x4, 4x8][plane].
struct AvmBase {
    explicit AvmBase(FundamentalQm const& base) {
        for (size_t plane = 0; plane < nyav2::qm_max_planes; ++plane) {
            std::ranges::copy(base.square[plane], square[plane].begin());
            std::ranges::copy(base.wide[plane], wide[plane].begin());
            std::ranges::copy(base.tall[plane], tall[plane].begin());
            planes[0][plane] = square[plane].data();
            planes[1][plane] = wide[plane].data();
            planes[2][plane] = tall[plane].data();
        }
        for (size_t i = 0; i < 3; ++i) {
            sets[i] = planes[i].data();
        }
    }

    std::array<std::array<qm_val_t, 64>, 3> square{};
    std::array<std::array<qm_val_t, 32>, 3> wide{};
    std::array<std::array<qm_val_t, 32>, 3> tall{};
    std::array<std::array<qm_val_t*, 3>, 3> planes{};
    std::array<qm_val_t**, 3> sets{};
};

void check_scale_tx() {
    std::mt19937 rng(2024);
    for (int round = 0; round < 200; ++round) {
        FundamentalQm const base = random_base(rng, 0);
        AvmBase avm(base);
        for (int plane = 0; plane < nyav2::qm_max_planes; ++plane) {
            for (int t = 0; t < tx_size_total; ++t) {
                auto const size = TxSize{static_cast<uint8_t>(t)};
                auto const area = static_cast<size_t>(nyav2::tx_area(size));
                std::vector<QmVal> ours(area);
                std::vector<qm_val_t> theirs(area);
                nyav2::scale_tx(size, plane, ours, base);
                scale_tx(t, plane, theirs.data(), avm.sets.data());
                CHECK(same(ours, theirs.data(), area));
            }
        }
    }
}

bool built_by_frame_update(int t) {
    auto const tx = static_cast<TX_SIZE>(t);
    return av2_get_adjusted_tx_size(tx) == tx && (tx <= TX_8X8 || tx == TX_4X8 || tx == TX_8X4);
}

// calc_wt_matrix is static in AVM, so reach it through av2_qm_frame_update, which scales the
// base matrices and inverts them for the sizes up to 8x8. The other sizes keep predefined data.
void check_frame_update() {
    std::mt19937 rng(77);
    QmSet const predefined = QmSet::init(nyav2::qm_max_planes);
    auto params = std::make_unique<CommonQuantParams>();
    for (int round = 0; round < 300; ++round) {
        // Early rounds sweep every value from 5 (smallest legal) to 255 through the 8x8
        // matrix, the rest are random.
        FundamentalQm base = random_base(rng, 5);
        if (round < 251) {
            for (int plane = 0; plane < nyav2::qm_max_planes; ++plane) {
                auto const p = static_cast<size_t>(plane);
                for (size_t i = 0; i < base.square[p].size(); ++i) {
                    base.square[p][i] =
                        static_cast<QmVal>(5 + ((i + static_cast<size_t>(round)) % 251));
                }
            }
        }
        AvmBase avm(base);
        int const level = round % nyav2::qm_data_level_count;
        av2_qm_init(params.get(), nyav2::qm_max_planes);
        av2_qm_frame_update(params.get(), nyav2::qm_max_planes, level, avm.sets.data());
        for (int plane = 0; plane < nyav2::qm_max_planes; ++plane) {
            for (int t = 0; t < tx_size_total; ++t) {
                auto const size = TxSize{static_cast<uint8_t>(t)};
                auto const tx = static_cast<TX_SIZE>(t);
                auto const count = static_cast<size_t>(tx_size_2d[av2_get_adjusted_tx_size(tx)]);
                qm_val_t const* const fwd = av2_qmatrix(params.get(), level, plane, tx);
                qm_val_t const* const inv = av2_iqmatrix(params.get(), level, plane, tx);
                if (built_by_frame_update(t)) {
                    std::vector<QmVal> iwt(count);
                    std::vector<QmVal> wt(count);
                    nyav2::scale_tx(size, plane, iwt, base);
                    nyav2::calc_wt_matrix(iwt, wt);
                    CHECK(same(iwt, inv, count));
                    CHECK(same(wt, fwd, count));
                } else {
                    CHECK(same(predefined.qmatrix(level, plane, size), fwd, count));
                    CHECK(same(predefined.iqmatrix(level, plane, size), inv, count));
                }
            }
        }
    }
}

// The whole domain: every mode (including ones AVM never sets), every state byte, parity of
// small and extreme levels.
void check_tcq() {
    constexpr std::array<int, 12> levels = {0, 1, 2, 3, 4, 5, 62, 63, 255, 256, 65535, INT32_MAX};
    for (int mode = 0; mode < 4; ++mode) {
        CHECK(
            nyav2::tcq_init_state(static_cast<nyav2::TcqScheme>(mode)) == tcq_init_state(mode)
        );
        for (int state = 0; state < 256; ++state) {
            int const cur = (mode << 8) | state;
            for (int level : levels) {
                CHECK(nyav2::tcq_next_state(cur, level) == tcq_next_state(cur, level));
                CHECK(nyav2::tcq_parity(level) == tcq_parity(level));
            }
            for (int level = 0; level < 64; ++level) {
                CHECK(nyav2::tcq_next_state(cur, level) == tcq_next_state(cur, level));
            }
        }
    }
    CHECK(nyav2::tcq_max_states == TCQ_MAX_STATES);
}

} // namespace

int main() {
    check_predefined_tables();
    check_adjusted_tx_size();
    check_qm_init();
    check_scale_tx();
    check_frame_update();
    check_tcq();
    return check_result();
}
