// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: avm_scale/generic/yv12config.c, avm_scale/generic/yv12extend.c

#include "Common/picture.hpp"

#include <algorithm>
#include <cstddef>
#include <new>

namespace nyav2 {

namespace {

constexpr int max_dimension = 65536;
constexpr int max_border = 512;
constexpr int border_multiple = 32;
// Sample counts: 64 bytes of 16-bit samples.
constexpr ptrdiff_t row_alignment = 32;
constexpr std::align_val_t allocation_alignment{64};

[[nodiscard]] constexpr ptrdiff_t align_up(ptrdiff_t value, ptrdiff_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

[[nodiscard]] constexpr int shift_right(int value, int shift) {
    return static_cast<int>(static_cast<unsigned>(value) >> static_cast<unsigned>(shift));
}

// AVM's extend_plane_high on a coded plane with equal borders on both sides of each axis.
void extend_plane(PlaneView const plane, int border_x, int border_y) {
    Sample* const origin = plane.data;
    auto const bx = static_cast<ptrdiff_t>(border_x);
    auto const by = static_cast<ptrdiff_t>(border_y);

    for (int y = 0; y < plane.height; ++y) {
        Sample* const row = origin + (y * plane.stride);
        std::fill_n(row - bx, bx, row[0]);
        std::fill_n(row + plane.width, bx, row[plane.width - 1]);
    }

    auto const line_size = bx + plane.width + bx;
    Sample const* const top_row = origin - bx;
    Sample const* const bottom_row = origin + ((plane.height - 1) * plane.stride) - bx;
    for (ptrdiff_t i = 1; i <= by; ++i) {
        std::copy_n(top_row, line_size, origin - (i * plane.stride) - bx);
    }
    for (ptrdiff_t i = 0; i < by; ++i) {
        std::copy_n(bottom_row, line_size, origin + ((plane.height + i) * plane.stride) - bx);
    }
}

} // namespace

void Picture::AlignedDeleter::operator()(Sample* data) const {
    ::operator delete(data, allocation_alignment);
}

std::expected<Picture, PictureError> Picture::create(
    int width,
    int height,
    ChromaFormat format,
    int border
) {
    if (width < 1 || width > max_dimension || height < 1 || height > max_dimension || border < 0
        || border > max_border || border % border_multiple != 0) {
        return std::unexpected(PictureError::InvalidArgument);
    }

    Picture picture;
    picture.format_ = format;
    picture.width_ = width;
    picture.height_ = height;
    picture.border_ = border;

    int const aligned_width = static_cast<int>(align_up(width, 8));
    int const aligned_height = static_cast<int>(align_up(height, 8));

    ptrdiff_t total = 0;
    for (int index = 0; index < nyav2::plane_count(format); ++index) {
        int const shift_x = index > 0 ? subsampling_x(format) : 0;
        int const shift_y = index > 0 ? subsampling_y(format) : 0;
        PlaneLayout& layout = picture.planes_.at(static_cast<size_t>(index));
        layout.visible_width = shift_right(width + shift_x, shift_x);
        layout.visible_height = shift_right(height + shift_y, shift_y);
        layout.coded_width = shift_right(aligned_width, shift_x);
        layout.coded_height = shift_right(aligned_height, shift_y);
        layout.border_x = shift_right(border, shift_x);
        layout.border_y = shift_right(border, shift_y);

        ptrdiff_t const left_padding = align_up(layout.border_x, row_alignment);
        layout.stride =
            align_up(left_padding + layout.coded_width + layout.border_x, row_alignment);
        ptrdiff_t const rows = layout.border_y + layout.coded_height + layout.border_y;
        layout.origin_offset = total + (layout.border_y * layout.stride) + left_padding;
        total += rows * layout.stride;
    }

    auto const bytes = static_cast<size_t>(total) * sizeof(Sample);
    void* const raw = ::operator new(bytes, allocation_alignment, std::nothrow);
    if (raw == nullptr) {
        return std::unexpected(PictureError::OutOfMemory);
    }
    auto* const samples = static_cast<Sample*>(raw);
    std::fill_n(samples, total, Sample{0});
    picture.data_.reset(samples);
    return picture;
}

Sample* Picture::origin(int index) const {
    return data_.get() + planes_.at(static_cast<size_t>(index)).origin_offset;
}

PlaneView Picture::plane(int index) {
    PlaneLayout const& layout = planes_.at(static_cast<size_t>(index));
    return {origin(index), layout.stride, layout.visible_width, layout.visible_height};
}

ConstPlaneView Picture::plane(int index) const {
    PlaneLayout const& layout = planes_.at(static_cast<size_t>(index));
    return {origin(index), layout.stride, layout.visible_width, layout.visible_height};
}

PlaneView Picture::coded_plane(int index) {
    PlaneLayout const& layout = planes_.at(static_cast<size_t>(index));
    return {origin(index), layout.stride, layout.coded_width, layout.coded_height};
}

ConstPlaneView Picture::coded_plane(int index) const {
    PlaneLayout const& layout = planes_.at(static_cast<size_t>(index));
    return {origin(index), layout.stride, layout.coded_width, layout.coded_height};
}

int Picture::plane_border_x(int index) const {
    return planes_.at(static_cast<size_t>(index)).border_x;
}

int Picture::plane_border_y(int index) const {
    return planes_.at(static_cast<size_t>(index)).border_y;
}

void extend_borders(Picture& picture) {
    for (int index = 0; index < picture.plane_count(); ++index) {
        extend_plane(
            picture.coded_plane(index),
            picture.plane_border_x(index),
            picture.plane_border_y(index)
        );
    }
}

} // namespace nyav2
