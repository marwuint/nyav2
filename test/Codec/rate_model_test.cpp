#include "Codec/block_walk.hpp"
#include "Codec/rate_model.hpp"
#include "Codec/sequence_control.hpp"
#include "Entropy/coeff_writer.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Entropy/partition_writer.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Entropy/tx_writer.hpp"
#include "check.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <vector>

namespace {

using nyav2::BlockSize;
using nyav2::BlockTxSyntax;
using nyav2::CoeffBlock;
using nyav2::CoeffRateTables;
using nyav2::CostCounter;
using nyav2::EncoderConfig;
using nyav2::EstimatedRateModel;
using nyav2::ExactRateModel;
using nyav2::FrameContext;
using nyav2::IntraBlockSyntax;
using nyav2::PartitionBlock;
using nyav2::PartitionNeighbours;
using nyav2::PartitionPicture;
using nyav2::PartitionSyntax;
using nyav2::PartitionType;
using nyav2::PredictionMode;
using nyav2::Rate;
using nyav2::SequenceControl;
using nyav2::SymbolCounter;
using nyav2::TxBlockRate;
using nyav2::TxPartition;
using nyav2::TxSize;
using nyav2::TxType;
using nyav2::TxTypeContext;
using nyav2::TxTypeSyntax;
using nyav2::UvPredictionMode;

constexpr std::array coded_sizes{
    BlockSize::Block8x8,
    BlockSize::Block8x16,
    BlockSize::Block16x8,
    BlockSize::Block16x16,
    BlockSize::Block16x32,
    BlockSize::Block32x16,
    BlockSize::Block32x32,
    BlockSize::Block32x64,
    BlockSize::Block64x32,
    BlockSize::Block64x64,
    BlockSize::Block16x64,
    BlockSize::Block64x16,
    BlockSize::Block8x32,
    BlockSize::Block32x8,
};

// Random syntax of every kind the search asks a rate model about, all of it codable.
class Queries {
  public:
    explicit Queries(SequenceControl const& sequence)
        : sequence_(sequence)
        , picture_(nyav2::partition_picture(sequence)) {}

    [[nodiscard]] std::optional<PartitionSyntax> partition() {
        PartitionBlock block = nyav2::superblock_root(sequence_, 0, below(2));
        for (int depth = below(4); depth > 0; --depth) {
            PartitionType const p = allowed(block);
            if (p == PartitionType::None) {
                break;
            }
            nyav2::PartitionChildren const children = nyav2::partition_children(p, block.size);
            int const i = below(static_cast<int>(children.size()));
            auto const index = static_cast<size_t>(i);
            PartitionBlock child = block;
            child.size = children[index].size;
            child.mi_row = block.mi_row + children[index].row_offset_mi;
            child.mi_col = block.mi_col + children[index].col_offset_mi;
            child.chroma = nyav2::child_chroma_state(
                block.chroma,
                p,
                block.size,
                i,
                picture_.ss_x,
                picture_.ss_y
            );
            if (child.mi_row >= picture_.mi_rows || child.mi_col >= picture_.mi_cols) {
                break;
            }
            block = child;
        }
        PartitionSyntax const syntax{
            .picture = picture_,
            .block = block,
            .neighbours =
                PartitionNeighbours{
                    .above = neighbour_size(),
                    .above_mid = neighbour_size(),
                    .left = neighbour_size(),
                    .left_mid = neighbour_size(),
                },
            .partition = allowed(block),
        };
        if (!nyav2::is_codable(syntax)) {
            return std::nullopt;
        }
        return syntax;
    }

    [[nodiscard]] IntraBlockSyntax mode_info() {
        IntraBlockSyntax syntax;
        syntax.tools = {
            .sb_size = sequence_.superblock_size,
            .bit_depth = sequence_.bit_depth,
            .ss_x = 1,
            .ss_y = 1,
        };
        syntax.size = coded_sizes[static_cast<size_t>(below(static_cast<int>(coded_sizes.size())))];
        syntax.chroma_size = syntax.size;
        syntax.is_chroma_ref = below(4) != 0;
        auto const mode =
            static_cast<PredictionMode>(below(static_cast<int>(nyav2::intra_mode_count)));
        syntax.luma.mode = mode;
        syntax.luma.angle_delta = nyav2::is_directional_mode(mode) ? below(7) - 3 : 0;
        syntax.chroma.mode =
            static_cast<UvPredictionMode>(below(static_cast<int>(nyav2::intra_mode_count)));
        syntax.left_joint_mode = below(nyav2::luma_joint_mode_count);
        syntax.above_joint_mode = below(nyav2::luma_joint_mode_count);
        return syntax;
    }

    [[nodiscard]] std::optional<BlockTxSyntax> tx_size() {
        BlockTxSyntax const syntax{
            .block_size =
                coded_sizes[static_cast<size_t>(below(static_cast<int>(coded_sizes.size())))],
            .tx_mode_select = true,
            .partition =
                static_cast<TxPartition>(below(static_cast<int>(nyav2::tx_partition_count))),
        };
        if (!nyav2::is_codable(syntax)) {
            return std::nullopt;
        }
        return syntax;
    }

    // A transform block with a few coefficients, some of them large enough to escape. The
    // block lives in this object until the next call.
    [[nodiscard]] std::optional<std::pair<CoeffBlock, std::optional<TxTypeSyntax>>> coefficients() {
        auto const size = static_cast<TxSize>(below(static_cast<int>(nyav2::tx_size_count)));
        auto const count = static_cast<size_t>(nyav2::txb_width(size))
                           * static_cast<size_t>(nyav2::txb_height(size));
        coeffs_.assign(count, 0);
        int const nonzero = below(4) == 0 ? 0 : 1 + below(12);
        for (int i = 0; i < nonzero; ++i) {
            // Mostly near the top-left, as a transform leaves them.
            auto const at = static_cast<size_t>(below(
                below(2) == 0 ? static_cast<int>(count) : std::min<int>(16, static_cast<int>(count))
            ));
            int const magnitude = below(8) == 0 ? 1 + below(3000) : 1 + below(6);
            coeffs_[at] = below(2) == 0 ? magnitude : -magnitude;
        }
        for (uint8_t& context : contexts_) {
            context = last_context_;
        }
        int const plane = below(3);
        CoeffBlock block{
            .coeffs = coeffs_,
            .tx_size = size,
            .tx_type = plane == 0
                           ? static_cast<TxType>(below(static_cast<int>(nyav2::tx_type_count)))
                           : TxType::DctDct,
            .plane = plane,
            .plane_bsize = BlockSize::Block64x64,
            .neighbours = {.above = contexts_, .left = contexts_},
            .eob_u_nonzero = plane == 2 && below(2) == 0,
            .flags = {},
        };
        if (!nyav2::is_codable(block)) {
            block.tx_type = TxType::DctDct;
            if (!nyav2::is_codable(block)) {
                return std::nullopt;
            }
        }
        std::optional<TxTypeSyntax> type;
        if (plane == 0) {
            auto const mode =
                static_cast<PredictionMode>(below(static_cast<int>(nyav2::intra_mode_count)));
            type = TxTypeSyntax{
                .context = TxTypeContext{.tx_size = size, .intra_mode = mode},
                .tx_type = block.tx_type,
            };
            int const eob = nyav2::coded_eob(block);
            if (eob > 0 && !nyav2::is_codable(*type, eob)) {
                return std::nullopt;
            }
        }
        return std::pair{block, type};
    }

    void saw_context(uint8_t context) {
        last_context_ = context;
    }

  private:
    [[nodiscard]] int below(int n) {
        return static_cast<int>(rng_() % static_cast<uint32_t>(n));
    }

    [[nodiscard]] BlockSize neighbour_size() {
        constexpr std::array sizes{
            BlockSize::Block8x8,
            BlockSize::Block16x16,
            BlockSize::Block32x16,
            BlockSize::Block64x64,
            BlockSize::Block256x256,
        };
        return sizes[static_cast<size_t>(below(static_cast<int>(sizes.size())))];
    }

    [[nodiscard]] PartitionType allowed(PartitionBlock const& block) {
        nyav2::PartitionSet const set = nyav2::partition_allowed(picture_, block);
        std::vector<PartitionType> choices;
        for (size_t p = 0; p < nyav2::partition_type_count; ++p) {
            if (set.contains(static_cast<PartitionType>(p))) {
                choices.push_back(static_cast<PartitionType>(p));
            }
        }
        return choices[static_cast<size_t>(below(static_cast<int>(choices.size())))];
    }

    SequenceControl const& sequence_;
    PartitionPicture picture_;
    // A fixed seed: a failure repeats.
    std::mt19937 rng_{51}; // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    std::vector<int32_t> coeffs_;
    std::array<uint8_t, 16> contexts_{};
    uint8_t last_context_ = 0;
};

[[nodiscard]] SequenceControl test_sequence() {
    EncoderConfig config{.width = 200, .height = 136, .superblock_size = 128};
    auto sequence = SequenceControl::create(config);
    CHECK(sequence.has_value());
    return std::move(*sequence);
}

// A state adapted by `queries`' syntax, so no CDF is at its default. `exact` is whether the
// counter that commits the syntax runs the range coder.
[[nodiscard]] std::unique_ptr<FrameContext> adapted_state(Queries& queries, bool exact = true) {
    auto state = std::make_unique<FrameContext>();
    nyav2::init_default(*state, 120, false);
    SymbolCounter counter;
    counter.set_exact(exact);
    for (int i = 0; i < 400; ++i) {
        if (auto const syntax = queries.partition()) {
            static_cast<void>(counter.partition(*state, *syntax));
        }
        static_cast<void>(counter.intra_mode_info(*state, queries.mode_info()));
        if (auto const syntax = queries.tx_size()) {
            static_cast<void>(counter.tx_size(*state, *syntax));
        }
        if (auto const block = queries.coefficients()) {
            static_cast<void>(counter.coefficients(
                *state,
                block->first,
                block->second,
                nyav2::coded_eob(block->first)
            ));
        }
    }
    return state;
}

// Every query of the estimator equals the writers costed symbol by symbol with the CDFs of the
// state (`CostCounter`), the transform type syntax included where the coefficients writer asks
// for it; its context byte is the writer's; no query changes the state. Summed over the
// queries of each kind it stays close to the exact model: within 0.5% for the block syntax and
// 4% for the coefficients (2.8% measured), where the exact model adapts the CDFs within the
// block (random levels repeat symbols more than real ones; mode_decision_test bounds real
// superblocks).
void estimated_model_equals_frozen_writers() {
    SequenceControl const sequence = test_sequence();
    Queries queries(sequence);
    std::unique_ptr<FrameContext> const state = adapted_state(queries);
    auto const before = std::make_unique<FrameContext>(*state);
    auto const tables = std::make_unique<CoeffRateTables>();
    CHECK(tables->refresh(*state) > 0);
    EstimatedRateModel model(*tables);
    model.set_context(*state);
    ExactRateModel exact;
    exact.set_context(*state);
    auto const fresh = std::make_unique<FrameContext>();
    std::mt19937 order(9); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)

    // Per kind of query: how many, the estimator's total and the exact model's.
    struct Totals {
        int count = 0;
        int64_t estimated = 0;
        int64_t exact = 0;
    };

    std::array<Totals, 4> totals{};
    int coded_blocks = 0;
    for (int i = 0; i < 6000; ++i) {
        *fresh = *state;
        CostCounter counter;
        size_t const kind = order() % totals.size();
        auto const add = [&](Rate estimate, Rate reference) {
            totals[kind].estimated += estimate.value;
            totals[kind].exact += reference.value;
            ++totals[kind].count;
        };
        switch (kind) {
        case 0:
            if (auto const syntax = queries.partition()) {
                nyav2::write_partition(counter, *fresh, *syntax);
                Rate const estimate = model.partition(*syntax);
                CHECK(estimate == counter.rate());
                add(estimate, exact.partition(*syntax));
            }
            break;
        case 1: {
            IntraBlockSyntax const syntax = queries.mode_info();
            nyav2::write_intra_frame_mode_info(counter, *fresh, syntax);
            Rate const estimate = model.intra_mode_info(syntax);
            CHECK(estimate == counter.rate());
            add(estimate, exact.intra_mode_info(syntax));
            break;
        }
        case 2:
            if (auto const syntax = queries.tx_size()) {
                nyav2::write_block_tx_size(counter, *fresh, *syntax);
                Rate const estimate = model.tx_size(*syntax);
                CHECK(estimate == counter.rate());
                add(estimate, exact.tx_size(*syntax));
            }
            break;
        default:
            if (auto const block = queries.coefficients()) {
                auto const& [coeffs, type] = *block;
                uint8_t const context =
                    nyav2::write_coefficients(counter, *fresh, coeffs, [&](int eob) {
                        if (type) {
                            nyav2::write_transform_type(counter, *fresh, *type, eob);
                        }
                    });
                TxBlockRate const estimate = model.coefficients(coeffs, type);
                CHECK(estimate.rate == counter.rate());
                CHECK(estimate.context == context);
                queries.saw_context(context);
                coded_blocks += nyav2::coded_eob(coeffs) > 0 ? 1 : 0;
                add(estimate.rate, exact.coefficients(coeffs, type).rate);
            }
            break;
        }
    }
    CHECK(coded_blocks > 500);
    CHECK(std::memcmp(state.get(), before.get(), sizeof(FrameContext)) == 0);
    for (size_t kind = 0; kind < totals.size(); ++kind) {
        Totals const& total = totals[kind];
        CHECK(total.count > 1000);
        int64_t const per_thousand = kind == 3 ? 40 : 5;
        CHECK(std::abs(total.estimated - total.exact) * 1000 <= total.exact * per_thousand);
    }
}

// Every query of the exact model equals what the writers cost on a fresh copy of the state,
// whatever kind of query came before: the model puts back everything a query adapts. The
// state is adapted first, so no CDF is at its default.
void exact_model_equals_fresh_writers() {
    SequenceControl const sequence = test_sequence();
    Queries queries(sequence);
    std::unique_ptr<FrameContext> const state = adapted_state(queries);
    SymbolCounter counter;
    ExactRateModel model;
    model.set_context(*state);
    auto const fresh = std::make_unique<FrameContext>();
    std::mt19937 order(7); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    int compared = 0;
    for (int i = 0; i < 6000; ++i) {
        *fresh = *state;
        switch (order() % 4) {
        case 0:
            if (auto const syntax = queries.partition()) {
                CHECK(model.partition(*syntax) == counter.partition(*fresh, *syntax));
                ++compared;
            }
            break;
        case 1: {
            IntraBlockSyntax const syntax = queries.mode_info();
            CHECK(model.intra_mode_info(syntax) == counter.intra_mode_info(*fresh, syntax));
            ++compared;
            break;
        }
        case 2:
            if (auto const syntax = queries.tx_size()) {
                CHECK(model.tx_size(*syntax) == counter.tx_size(*fresh, *syntax));
                ++compared;
            }
            break;
        default:
            if (auto const block = queries.coefficients()) {
                TxBlockRate const estimate = model.coefficients(block->first, block->second);
                TxBlockRate const written = counter.coefficients(
                    *fresh,
                    block->first,
                    block->second,
                    nyav2::coded_eob(block->first)
                );
                CHECK(estimate.rate == written.rate);
                CHECK(estimate.context == written.context);
                queries.saw_context(written.context);
                ++compared;
            }
            break;
        }
    }
    CHECK(compared > 4000);
}

} // namespace

// A counter that commits without the range coder leaves the state the range coder leaves: the
// search's next superblock reads the same CDFs either way.
void committing_without_the_coder_adapts_the_same() {
    SequenceControl const sequence = test_sequence();
    Queries with_coder(sequence);
    Queries without_coder(sequence);
    std::unique_ptr<FrameContext> const exact = adapted_state(with_coder, true);
    std::unique_ptr<FrameContext> const adapted = adapted_state(without_coder, false);
    CHECK(std::memcmp(exact.get(), adapted.get(), sizeof(FrameContext)) == 0);
    std::unique_ptr<FrameContext> fresh = std::make_unique<FrameContext>();
    nyav2::init_default(*fresh, 120, false);
    CHECK(std::memcmp(fresh.get(), adapted.get(), sizeof(FrameContext)) != 0);
}

int main() {
    committing_without_the_coder_adapts_the_same();
    exact_model_equals_fresh_writers();
    estimated_model_equals_frozen_writers();
    return check_result();
}
