#include "Dsp/hadamard.hpp"
#include "Kernel/kernel_table.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <vector>

namespace {

using nyav2::BitDepth;
using nyav2::ConstPlaneView;
using nyav2::ConstResidualView;
using nyav2::CpuLevel;
using nyav2::KernelTable;
using nyav2::PlaneView;
using nyav2::Residual;
using nyav2::Sample;

constexpr std::array<CpuLevel, nyav2::cpu_level_count> levels{
    CpuLevel::Scalar,
    CpuLevel::Avx2,
    CpuLevel::Avx512,
};

constexpr int size = 16;
constexpr BitDepth depth = BitDepth::Ten;

std::vector<Sample> random_block(std::mt19937& rng) {
    std::uniform_int_distribution<int> value(0, nyav2::max_sample(depth));
    std::vector<Sample> block(static_cast<size_t>(size) * size);
    std::ranges::generate(block, [&] {
        return static_cast<Sample>(value(rng));
    });
    return block;
}

void every_entry_is_set(KernelTable const& table) {
    CHECK(table.sad != nullptr);
    CHECK(table.sse != nullptr);
    CHECK(table.variance != nullptr);
    CHECK(table.hadamard_8x8 != nullptr);
    CHECK(table.satd != nullptr);
    CHECK(table.predict_dc != nullptr);
    CHECK(table.predict_smooth != nullptr);
    CHECK(table.cdef_find_dir != nullptr);
    CHECK(table.cdef_filter_block != nullptr);
    CHECK(table.deblock_edge != nullptr);
    CHECK(table.forward_transform_2d != nullptr);
}

// A call through the table gives what the scalar kernel gives. Until a level has variants of
// its own this holds trivially; it is the test a SIMD variant has to pass.
void matches_scalar(KernelTable const& table, std::mt19937& rng) {
    std::vector<Sample> const a = random_block(rng);
    std::vector<Sample> const b = random_block(rng);
    ConstPlaneView const view_a(a.data(), size, size, size);
    ConstPlaneView const view_b(b.data(), size, size, size);

    // Dsp
    CHECK(table.sad(view_a, view_b) == nyav2::sad(view_a, view_b));
    CHECK(table.sse(view_a, view_b) == nyav2::sse(view_a, view_b));
    CHECK(
        table.variance(view_a, view_b, depth).sse == nyav2::variance(view_a, view_b, depth).sse
    );

    std::array<Residual, 64> diff{};
    for (size_t i = 0; i < diff.size(); ++i) {
        diff[i] = static_cast<Residual>(a[i] - b[i]);
    }
    ConstResidualView const diff_view(diff.data(), 8, 8, 8);
    std::array<int32_t, 64> ours{};
    std::array<int32_t, 64> scalar{};
    table.hadamard_8x8(diff_view, ours);
    nyav2::hadamard_8x8(diff_view, scalar);
    CHECK(ours == scalar);
    CHECK(table.satd(ours) == nyav2::satd(scalar));

    // Intra
    std::vector<Sample> predicted(a.size());
    std::vector<Sample> expected(a.size());
    std::span<Sample const> const above(a.data(), size + 1);
    std::span<Sample const> const left(b.data(), size + 1);
    table.predict_dc(PlaneView(predicted.data(), size, size, size), above, left, depth);
    nyav2::predict_dc(PlaneView(expected.data(), size, size, size), above, left, depth);
    CHECK(predicted == expected);
    table.predict_smooth(PlaneView(predicted.data(), size, size, size), above, left, depth);
    nyav2::predict_smooth(PlaneView(expected.data(), size, size, size), above, left, depth);
    CHECK(predicted == expected);

    // Filter
    ConstPlaneView const block(a.data(), size, 8, 8);
    CHECK(table.cdef_find_dir(block, depth) == nyav2::cdef_find_dir(block, depth));
}

} // namespace

int main() {
    // A fixed seed keeps a failure reproducible.
    std::mt19937 rng(2026); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    for (CpuLevel const level : levels) {
        KernelTable const& table = nyav2::kernel_table(level);
        every_entry_is_set(table);
        for (int i = 0; i < 20; ++i) {
            matches_scalar(table, rng);
        }
        CHECK(!nyav2::cpu_level_name(level).empty());
    }
    // The cap wins over what the machine can run.
    CHECK(
        &nyav2::select_kernel_table(CpuLevel::Scalar) == &nyav2::kernel_table(CpuLevel::Scalar)
    );
    CHECK(&nyav2::select_kernel_table() == &nyav2::kernel_table(nyav2::detect_cpu_level()));
    return check_result();
}
