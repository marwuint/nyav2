// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: avm_scale/generic/yv12config.c, avm_scale/generic/yv12extend.c

#pragma once

#include "Common/sample.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>

namespace nyav2 {

enum class ChromaFormat : uint8_t {
    Yuv400,
    Yuv420,
    Yuv422,
    Yuv444,
};

// Chroma shifts of a format (AV2 spec Table 6.2); luma is never subsampled. Monochrome has
// no chroma planes and reports the 4:2:0 shifts, as the table does.
[[nodiscard]] constexpr int subsampling_x(ChromaFormat format) {
    return format == ChromaFormat::Yuv444 ? 0 : 1;
}

[[nodiscard]] constexpr int subsampling_y(ChromaFormat format) {
    return (format == ChromaFormat::Yuv420 || format == ChromaFormat::Yuv400) ? 1 : 0;
}

// Yuv400 has the luma plane only.
[[nodiscard]] constexpr int plane_count(ChromaFormat format) {
    return format == ChromaFormat::Yuv400 ? 1 : 3;
}

enum class PictureError : uint8_t {
    InvalidArgument,
    OutOfMemory,
};

// Frame buffer in the layout of AVM's YV12_BUFFER_CONFIG: one 16-bit plane per component, each
// surrounded by a border of replicated edge samples.
//
// Sizes. `width` x `height` is the visible (crop) size. The plane is allocated and extended at
// the coded size, which is the visible size rounded up to a multiple of 8 in each dimension
// (AVM's aligned_width / aligned_height), shifted right by the subsampling. A chroma plane's
// visible size is the luma size shifted right by the subsampling, rounded up:
// (size + ss) >> ss. A 17x9 4:2:0 picture therefore has 17x9 visible luma, 9x5 visible chroma,
// 24x16 coded luma and 12x8 coded chroma.
//
// Borders. `border` is the luma border in samples on every side and must be a multiple of 32
// (AVM's rule). A chroma plane's border is `border` shifted right by its subsampling, per
// axis. Samples outside the visible area but inside the coded size belong to the caller;
// `extend_borders` replicates the coded edge, not the visible edge, exactly as AVM does.
//
// Layout. Every plane starts a 64-byte aligned allocation. Its sample (0, 0) is 64-byte
// aligned and its stride is a multiple of 32 samples, so every row of a view starts 64-byte
// aligned. The border is reachable from a view's data pointer with negative offsets, down to
// -(border) in x and -(border) in y of that plane (see `plane_border`). The whole allocation is
// zeroed on creation.
class Picture {
  public:
    // Fails with InvalidArgument for a size outside 1..65536, a border outside 0..512 or not
    // a multiple of 32, and with OutOfMemory when the allocation fails. Never throws.
    [[nodiscard]] static std::expected<Picture, PictureError> create(
        int width,
        int height,
        ChromaFormat format,
        int border
    );

    Picture(Picture&&) noexcept = default;
    Picture& operator=(Picture&&) noexcept = default;
    Picture(Picture const&) = delete;
    Picture& operator=(Picture const&) = delete;
    ~Picture() = default;

    [[nodiscard]] int width() const {
        return width_;
    }

    [[nodiscard]] int height() const {
        return height_;
    }

    [[nodiscard]] int border() const {
        return border_;
    }

    [[nodiscard]] ChromaFormat format() const {
        return format_;
    }

    [[nodiscard]] int plane_count() const {
        return nyav2::plane_count(format_);
    }

    // Visible area of a plane.
    [[nodiscard]] PlaneView plane(int index) NY_PRE(index >= 0 && index < plane_count());
    [[nodiscard]] ConstPlaneView plane(int index) const NY_PRE(
        index >= 0 && index < plane_count()
    );

    // Coded area of a plane: the visible area rounded up to a multiple of 8 in luma units.
    [[nodiscard]] PlaneView coded_plane(int index) NY_PRE(index >= 0 && index < plane_count());
    [[nodiscard]] ConstPlaneView coded_plane(int index) const NY_PRE(
        index >= 0 && index < plane_count()
    );

    // Border width and height, in samples, on each side of a plane.
    [[nodiscard]] int plane_border_x(int index) const NY_PRE(index >= 0 && index < plane_count());
    [[nodiscard]] int plane_border_y(int index) const NY_PRE(index >= 0 && index < plane_count());

  private:
    struct AlignedDeleter {
        void operator()(Sample* data) const;
    };

    struct PlaneLayout {
        ptrdiff_t origin_offset = 0; // Sample (0, 0), relative to the allocation start.
        ptrdiff_t stride = 0;
        int visible_width = 0;
        int visible_height = 0;
        int coded_width = 0;
        int coded_height = 0;
        int border_x = 0;
        int border_y = 0;
    };

    Picture() = default;

    [[nodiscard]] Sample* origin(int index) const;

    std::unique_ptr<Sample, AlignedDeleter> data_;
    std::array<PlaneLayout, 3> planes_{};
    ChromaFormat format_ = ChromaFormat::Yuv420;
    int width_ = 0;
    int height_ = 0;
    int border_ = 0;
};

// Replicates the edge samples of every plane's coded area into its border, as AVM's
// avm_extend_frame_borders: left and right first, then whole rows (border included) upward
// and downward.
void extend_borders(Picture& picture);

} // namespace nyav2
