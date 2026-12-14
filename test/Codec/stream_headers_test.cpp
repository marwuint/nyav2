#include "Codec/frame_quantization.hpp"
#include "Codec/sequence_control.hpp"
#include "Codec/stream_headers.hpp"
// The header syntax and the block syntax in one file: the limits they share are defined once.
#include "Entropy/intra_mode_writer.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <variant>
#include <vector>

namespace {

using nyav2::EncoderConfig;
using nyav2::SequenceControl;

EncoderConfig two_tile_columns() {
    EncoderConfig config;
    config.width = 256;
    config.height = 128;
    config.superblock_size = 64;
    config.tile_columns = 2;
    config.thread_count = 1;
    // No in-loop filter, so the frame header needs no filter parameters.
    config.filters.deblocking = false;
    config.filters.cdef = false;
    return config;
}

// Every tile but the last starts with tile_size_minus_1 in TileSizeBytes little-endian bytes,
// and the explicit tile spacing gives each column its width in superblocks of the frame.
void frames_each_tile_but_the_last_with_its_size() {
    auto const sequence = SequenceControl::create(two_tile_columns());
    CHECK(sequence.has_value());
    if (!sequence) {
        return;
    }
    nyav2::SequenceHeader const header =
        nyav2::make_sequence_header(*sequence, false, nyav2::CflFilter::Default, {});
    nyav2::FrameHeader const frame = nyav2::make_key_frame_header(*sequence, header, 100, 0, {});
    auto const* const spacing = std::get_if<nyav2::ExplicitTileSpacing>(&frame.tile_info.spacing);
    CHECK(spacing != nullptr);
    if (spacing != nullptr) {
        std::vector<uint32_t> const columns{2, 2};
        std::vector<uint32_t> const rows{2};
        CHECK(spacing->col_widths_sb == columns);
        CHECK(spacing->row_heights_sb == rows);
    }
    CHECK(frame.tile_info.tile_size_bytes == 4);

    std::vector<std::vector<uint8_t>> const tiles{{0xA0, 0xA1, 0xA2}, {0xB0, 0xB1}};
    std::vector<uint8_t> out;
    nyav2::write_frame_temporal_unit(out, header, {}, frame, tiles, sequence->content);
    std::array<uint8_t, 9> const tail{2, 0, 0, 0, 0xA0, 0xA1, 0xA2, 0xB0, 0xB1};
    CHECK(std::ranges::ends_with(out, tail));
}

// A key carries its content interpretation immediately after the sequence header.
// These bytes include obu_size, the base-layer header, extension flag and trailing bits.
void key_signals_content_interpretation() {
    auto config = two_tile_columns();
    auto const encode = [&config] {
        auto const sequence = SequenceControl::create(config);
        CHECK(sequence.has_value());
        auto const header =
            nyav2::make_sequence_header(*sequence, false, nyav2::CflFilter::Default, {});
        auto const frame = nyav2::make_key_frame_header(*sequence, header, 100, 0, {});
        std::vector<std::vector<uint8_t>> const tiles{{1}, {2}};
        std::vector<uint8_t> out;
        nyav2::write_frame_temporal_unit(out, header, {}, frame, tiles, sequence->content);
        return out;
    };
    auto const plain = encode();
    // Two-byte temporal delimiter, then a one-byte size for this sequence header.
    CHECK(plain.at(2) < 128);
    auto const check = [&](std::vector<uint8_t> const& obu) {
        auto const tagged = encode();
        size_t const offset = 3U + plain.at(2);
        CHECK(tagged.size() == plain.size() + obu.size());
        CHECK(std::ranges::starts_with(tagged, std::span(plain).first(offset)));
        CHECK(std::ranges::starts_with(std::span(tagged).subspan(offset), obu));
        CHECK(std::ranges::ends_with(tagged, std::span(plain).subspan(offset)));
    };
    config.chroma_sample_position = 0;
    check({3, 0x60, 0x50, 0xA0});
    config.chroma_sample_position = -1;
    config.color_range = 0;
    check({6, 0x60, 0x60, 0, 0x40, 0x40, 0x44});
    config.color_primaries = 1;
    config.transfer_characteristics = 1;
    config.matrix_coefficients = 1;
    check({6, 0x60, 0x60, 0, 0x20, 0x20, 0x24});
    config.color_range = 1;
    config.chroma_sample_position = 2;
    check({7, 0x60, 0x70, 0, 0x20, 0x20, 0x36, 0x80});
}

// Changing the closed key's screen decision preserves both first-picture choices.
void screen_and_intra_settings_are_independent() {
    EncoderConfig config = two_tile_columns();
    config.screen_content = nyav2::ScreenContent::Auto;
    config.fsc = true;
    config.intra_tools.dip = nyav2::ToolSwitch::On;
    config.intra_tools.mrls = nyav2::ToolSwitch::On;
    config.cfl_filter.reset();
    config.intra_edges.reset();
    auto const sequence = SequenceControl::create(config);
    CHECK(sequence.has_value());
    if (!sequence) {
        return;
    }
    for (bool const screen : {false, true}) {
        auto const header = nyav2::make_sequence_header(
            *sequence,
            screen,
            nyav2::CflFilter::Colocated,
            {.ibp = false}
        );
        CHECK(header.intra.cfl_ds_filter_index == 2);
        CHECK(!header.intra.enable_ibp);
        CHECK(header.intra.enable_intra_edge_filter);
        CHECK(header.intra.enable_dip);
        CHECK(header.intra.enable_mrls);
        CHECK(header.transform_quant_entropy.enable_fsc == screen);
        CHECK(header.transform_quant_entropy.enable_idtx_intra == screen);
        CHECK(
            header.screen_content.screen_content_tools
            == (screen ? nyav2::SeqForce::PerFrame : nyav2::SeqForce::Off)
        );
    }
}

// The header signals the configured superblock size; intra frames of a 256x256 sequence are
// coded in 128x128 superblocks all the same (SbSize, AV2 spec 5.18.2). Inter frames would use
// 256x256 ones.
void signals_the_configured_superblock_size() {
    EncoderConfig config = two_tile_columns();
    config.superblock_size = 256;
    config.tile_columns = 1;
    config.intra_period = 1;
    auto const sequence = SequenceControl::create(config);
    CHECK(sequence.has_value());
    if (!sequence) {
        return;
    }
    CHECK(sequence->superblock_size == nyav2::BlockSize::Block128x128);
    nyav2::SequenceHeader const header =
        nyav2::make_sequence_header(*sequence, false, nyav2::CflFilter::Default, {});
    CHECK(header.partition.sb_size == nyav2::SuperblockSize::Sb256);

    config.intra_period = 0;
    auto const inter = SequenceControl::create(config);
    CHECK(inter.has_value());
    if (inter) {
        CHECK(inter->for_frame(true).superblock_size == nyav2::BlockSize::Block128x128);
        CHECK(inter->for_frame(false).superblock_size == nyav2::BlockSize::Block256x256);
        CHECK(inter->for_frame(true).sb_cols == 2);
        CHECK(inter->for_frame(false).sb_cols == 1);
    }
    config.tile_columns = 2;
    CHECK(!SequenceControl::create(config).has_value());
}

void signals_separate_chroma_trees() {
    EncoderConfig config = two_tile_columns();
    for (int level = 0; level <= 3; ++level) {
        config.sdp = level;
        auto const sequence = SequenceControl::create(config);
        CHECK(sequence.has_value());
        if (sequence) {
            auto const header =
                nyav2::make_sequence_header(*sequence, false, nyav2::CflFilter::Default, {});
            CHECK(header.partition.enable_sdp == (level != 0));
            CHECK(header.partition.enable_extended_sdp == (level >= 2));
        }
    }
    config.sdp = 4;
    CHECK(!SequenceControl::create(config).has_value());
    config.sdp = 1;
    config.format = nyav2::ChromaFormat::Yuv400;
    CHECK(!SequenceControl::create(config).has_value());
}

void the_frame_selects_matrices_for_two_dimensional_transforms() {
    EncoderConfig config = two_tile_columns();
    config.decisions.qm = true;
    auto const sequence = SequenceControl::create(config);
    CHECK(sequence.has_value());
    if (!sequence) {
        return;
    }
    auto const header =
        nyav2::make_sequence_header(*sequence, false, nyav2::CflFilter::Default, {});
    auto const frame = nyav2::make_key_frame_header(*sequence, header, 151, 0, {});
    CHECK(frame.qm.has_value());
    if (!frame.qm) {
        return;
    }
    auto const levels = frame.qm->levels[0];
    CHECK(levels.y == 7);
    CHECK(levels.u == 7);
    CHECK(levels.v == 7);
    using nyav2::TxSize;
    using nyav2::TxType;
    auto const matrix = nyav2::block_matrices(levels, 0, TxSize::Tx64x64, TxType::DctDct);
    CHECK(matrix.inverse.size() == 1024);
    CHECK(matrix.inverse.front() != matrix.inverse.back());
    CHECK(nyav2::block_matrices(levels, 0, TxSize::Tx8x8, TxType::Idtx).inverse.empty());
}

} // namespace

int main() {
    key_signals_content_interpretation();
    the_frame_selects_matrices_for_two_dimensional_transforms();
    frames_each_tile_but_the_last_with_its_size();
    signals_the_configured_superblock_size();
    screen_and_intra_settings_are_independent();
    signals_separate_chroma_trees();
    return check_result();
}
