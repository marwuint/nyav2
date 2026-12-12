#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace nyav2 {

// -DNYAV2_SEARCH_CENSUS writes sparse per-worker histograms at thread exit.
// Sum rows with the same name and index. No synchronization in the hot path.
template<size_t N>
struct CensusName {
    char text[N]{};

    constexpr CensusName(char const (&name)[N]) {
        for (size_t i = 0; i < N; ++i) {
            text[i] = name[i];
        }
    }
};

template<CensusName Name>
void census(size_t index = 0, size_t count = 1) {
#ifdef NYAV2_SEARCH_CENSUS
    struct Histogram {
        std::array<uint64_t, 256> bins{};

        ~Histogram() {
            for (size_t i = 0; i < bins.size(); ++i) {
                if (bins[i] != 0) {
                    std::fprintf(
                        stderr,
                        "census %s %zu %llu\n",
                        Name.text,
                        i,
                        static_cast<unsigned long long>(bins[i])
                    );
                }
            }
        }
    };

    static thread_local Histogram histogram;
    histogram.bins.at(index) += count;
#else
    static_cast<void>(index);
    static_cast<void>(count);
#endif
}

} // namespace nyav2
