#include "encode_file.hpp"
#include "nyav2.h"

#include <cstdlib>
#include <print>
#include <span>
#include <string_view>

int main(int argc, char** argv) {
    std::span<char const* const> const arguments(argv + 1, static_cast<size_t>(argc - 1));
    if (arguments.empty()
        || (arguments.size() == 1 && std::string_view(arguments.front()) == "--help")) {
        std::print("nyav2 {}\n{}", nyav2_version(), nyav2::usage());
        return EXIT_SUCCESS;
    }
    auto const options = nyav2::parse_options(arguments);
    if (!options) {
        std::println(stderr, "nyav2enc: {}\n{}", options.error(), nyav2::usage());
        return EXIT_FAILURE;
    }
    auto const summary = nyav2::encode_file(*options);
    if (!summary) {
        std::println(stderr, "nyav2enc: {}", summary.error());
        return EXIT_FAILURE;
    }
    std::println(
        "{} pictures, {} bytes in {:.3f} s ({:.2f} fps), {} threads, stream digest {:016x}, {}",
        summary->pictures,
        summary->bytes,
        summary->seconds,
        summary->seconds > 0.0 ? static_cast<double>(summary->pictures) / summary->seconds : 0.0,
        summary->thread_count,
        summary->stream_digest,
        summary->reproducible ? "reproducible" : "non-reproducible"
    );
    return EXIT_SUCCESS;
}
