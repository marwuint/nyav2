#include "reconstruction_writer.hpp"

#include <format>
#include <utility>

namespace nyav2 {

ReconstructionWriter::ReconstructionWriter(std::string path, std::ofstream file, BitDepth bit_depth)
    : path_(std::move(path))
    , file_(std::move(file))
    , bit_depth_(bit_depth) {}

std::expected<ReconstructionWriter, std::string> ReconstructionWriter::open(
    std::string const& path,
    BitDepth bit_depth
) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        return std::unexpected(std::format("cannot open '{}' for writing", path));
    }
    return ReconstructionWriter(path, std::move(file), bit_depth);
}

std::expected<void, std::string> ReconstructionWriter::add(ReconstructedPicture picture) {
    if (picture.display_order < next_display_order_ || waiting_.contains(picture.display_order)) {
        return std::unexpected(
            std::format("picture {} was reconstructed twice", picture.display_order)
        );
    }
    waiting_.emplace(picture.display_order, std::move(picture));
    for (auto next = waiting_.find(next_display_order_); next != waiting_.end();
         next = waiting_.find(next_display_order_)) {
        auto const done = write(next->second);
        if (!done) {
            return done;
        }
        waiting_.erase(next);
        ++next_display_order_;
    }
    return {};
}

std::expected<void, std::string> ReconstructionWriter::finish() {
    if (!waiting_.empty()) {
        return std::unexpected(
            std::format(
                "picture {} was never reconstructed, but picture {} was",
                next_display_order_,
                waiting_.begin()->first
            )
        );
    }
    file_.flush();
    if (!file_) {
        return std::unexpected(std::format("cannot write '{}'", path_));
    }
    return {};
}

std::expected<void, std::string> ReconstructionWriter::write(ReconstructedPicture const& picture) {
    bool const wide = bit_depth_ != BitDepth::Eight;
    bytes_.clear();
    bytes_.reserve(picture.samples.size() * (wide ? 2U : 1U));
    for (Sample const sample : picture.samples) {
        bytes_.push_back(static_cast<char>(sample & 0xFFU));
        if (wide) {
            bytes_.push_back(static_cast<char>(sample >> 8U));
        }
    }
    file_.write(bytes_.data(), static_cast<std::streamsize>(bytes_.size()));
    if (!file_) {
        return std::unexpected(std::format("cannot write '{}'", path_));
    }
    return {};
}

} // namespace nyav2
