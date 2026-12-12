#include "Common/block_size.hpp"
#include "Common/inter_mode.hpp"
#include "Inter/masks.hpp"
#include "check.hpp"

#include <array>
#include <cstddef>
#include <span>

// The wedge mask helpers the search reads: a part of a mask is that part of the whole mask,
// and the runs of a mask's rows are the samples whose weight exceeds half.

namespace {

using nyav2::BlockSize;
using nyav2::MaskView;
using nyav2::MaskWeight;

void a_part_of_a_mask_is_that_part() {
    for (BlockSize const size :
         {BlockSize::Block8x8, BlockSize::Block32x16, BlockSize::Block64x64}) {
        int const width = nyav2::block_width(size);
        int const height = nyav2::block_height(size);
        std::array<MaskWeight, size_t{64} * 64> whole{};
        std::array<MaskWeight, size_t{8} * 8> part{};
        for (int wedge = 0; wedge < nyav2::wedge_count; ++wedge) {
            for (int const sign : {0, 1}) {
                nyav2::wedge_mask(
                    size,
                    wedge,
                    sign,
                    MaskView(whole.data(), width, width, height)
                );
                for (int y = 0; y < height; y += 8) {
                    for (int x = 0; x < width; x += 8) {
                        nyav2::wedge_mask_at(
                            size,
                            wedge,
                            sign,
                            x,
                            y,
                            MaskView(part.data(), 8, 8, 8)
                        );
                        for (int i = 0; i < 8; ++i) {
                            for (int j = 0; j < 8; ++j) {
                                CHECK(
                                    part[static_cast<size_t>((i * 8) + j)]
                                    == whole[static_cast<size_t>(((y + i) * width) + x + j)]
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

void the_runs_are_the_samples_above_half() {
    int sizes = 0;
    for (size_t index = 0; index < nyav2::block_size_count; ++index) {
        auto const size = static_cast<BlockSize>(index);
        if (!nyav2::wedge_allowed(size)) {
            continue;
        }
        ++sizes;
        int const width = nyav2::block_width(size);
        int const height = nyav2::block_height(size);
        std::array<MaskWeight, size_t{64} * 64> whole{};
        for (int wedge = 0; wedge < nyav2::wedge_count; ++wedge) {
            nyav2::wedge_mask(size, wedge, 0, MaskView(whole.data(), width, width, height));
            std::span<nyav2::WedgeRun const> const runs = nyav2::wedge_runs(size, wedge);
            CHECK(runs.size() == static_cast<size_t>(height));
            for (int y = 0; y < height; ++y) {
                int const begin{runs[static_cast<size_t>(y)].begin};
                int const end{runs[static_cast<size_t>(y)].end};
                // One run from an edge of the row, or none.
                bool const ordered = begin <= end && end <= width;
                bool const at_an_edge = begin == end || begin == 0 || end == width;
                CHECK(ordered);
                CHECK(at_an_edge);
                std::span<MaskWeight const> const row =
                    std::span(whole).subspan(static_cast<size_t>(y) * static_cast<size_t>(width));
                for (int x = 0; x < width; ++x) {
                    bool const above = row[static_cast<size_t>(x)] > nyav2::mask_weight_max / 2;
                    bool const inside = x >= begin && x < end;
                    CHECK(above == inside);
                }
            }
        }
    }
    CHECK(sizes == 16);
}

} // namespace

int main() {
    a_part_of_a_mask_is_that_part();
    the_runs_are_the_samples_above_half();
    return check_result();
}
