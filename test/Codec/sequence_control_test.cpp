#include "Codec/sequence_control.hpp"
#include "check.hpp"

#include <algorithm>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using nyav2::ConfigError;
using nyav2::EncoderConfig;
using nyav2::PlaneRect;
using nyav2::SequenceControl;

EncoderConfig valid() {
    return {.width = 1920, .height = 1080, .preset = 8, .thread_count = 4};
}

void derives_the_block_grid() {
    EncoderConfig config = valid();
    config.superblock_size = 256;
    config.intra_period = 1;
    config.tile_columns = 2;
    config.tile_rows = 2;
    auto const sequence = SequenceControl::create(config);
    CHECK(sequence.has_value());
    if (!sequence) {
        return;
    }
    // 1080 is a multiple of 8, so the coded size is the picture size.
    CHECK(sequence->mi_cols == 480);
    CHECK(sequence->mi_rows == 270);
    // The header signals 256x256 superblocks; intra frames are coded in 128x128 ones.
    CHECK(sequence->sequence_superblock_size == nyav2::BlockSize::Block256x256);
    CHECK(sequence->superblock_size == nyav2::BlockSize::Block128x128);
    CHECK(sequence->superblock_size_mi == 32);
    CHECK(sequence->sb_cols == 15);
    CHECK(sequence->sb_rows == 9);
    CHECK(sequence->superblock_count() == 135);
    CHECK(sequence->kernels != nullptr);

    // The tiles cover every superblock once.
    CHECK(sequence->tiles.size() == 4);
    int covered = 0;
    for (nyav2::TileRect const& tile : sequence->tiles) {
        CHECK(tile.sb_row_begin < tile.sb_row_end);
        CHECK(tile.sb_col_begin < tile.sb_col_end);
        covered += (tile.sb_row_end - tile.sb_row_begin) * (tile.sb_col_end - tile.sb_col_begin);
    }
    CHECK(covered == 135);

    // The last superblock row and column are cut at the coded size, in luma and in chroma.
    PlaneRect const luma = sequence->superblock_rect(0, 8, 14);
    CHECK(luma.x == 1792);
    CHECK(luma.y == 1024);
    CHECK(luma.width == 128);
    CHECK(luma.height == 56);
    PlaneRect const chroma = sequence->superblock_rect(1, 8, 14);
    CHECK(chroma.x == 896);
    CHECK(chroma.y == 512);
    CHECK(chroma.width == 64);
    CHECK(chroma.height == 28);
}

// The pools are large enough for the stages that hold pictures back.
void pool_sizes_cover_the_structure() {
    for (int levels = 1; levels <= 6; ++levels) {
        for (int const lookahead : {0, 16}) {
            EncoderConfig config = valid();
            config.hierarchical_levels = levels;
            config.lookahead = lookahead;
            auto const sequence = SequenceControl::create(config);
            CHECK(sequence.has_value());
            if (!sequence) {
                continue;
            }
            CHECK(sequence->structure.levels == levels);
            CHECK(sequence->coding_state_count >= 2);
            CHECK(
                std::cmp_greater(
                    sequence->picture_count,
                    nyav2::mini_gop_size(sequence->structure) + lookahead
                )
            );
            // The picture manager's window holds every coding state busy and as many waiting.
            CHECK(sequence->decode_window >= 2 * sequence->coding_state_count);
            CHECK(
                std::cmp_equal(
                    sequence->reconstruction_count,
                    nyav2::reference_slot_count + sequence->decode_window
                )
            );
            CHECK(sequence->reference_entry_count == sequence->reconstruction_count);
        }
    }
    // All intra needs no mini-GOP.
    EncoderConfig config = valid();
    config.intra_period = 1;
    config.hierarchical_levels = 5;
    auto const sequence = SequenceControl::create(config);
    CHECK(sequence.has_value());
    CHECK(sequence->structure.levels == 1);
}

// Each wrong setting is reported as itself, with its own message.
void rejects(
    void (*spoil)(EncoderConfig&),
    ConfigError expected,
    std::vector<std::string_view>& seen
) {
    EncoderConfig config = valid();
    spoil(config);
    auto const sequence = SequenceControl::create(config);
    CHECK(!sequence.has_value());
    CHECK(sequence.error() == expected);
    std::string_view const message = nyav2::config_error_message(expected);
    CHECK(!message.empty());
    CHECK(!std::ranges::contains(seen, message));
    seen.push_back(message);
}

void rejects_each_bad_setting() {
    std::vector<std::string_view> seen;
    rejects(
        [](EncoderConfig& c) {
            c.width = 8;
        },
        ConfigError::PictureSize,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.bit_depth = nyav2::BitDepth::Twelve;
        },
        ConfigError::BitDepth,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.frame_rate_den = 0;
        },
        ConfigError::FrameRate,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.preset = 14;
        },
        ConfigError::Preset,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.qp = 256;
        },
        ConfigError::Qp,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.intra_period = -1;
        },
        ConfigError::IntraPeriod,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.hierarchical_levels = 7;
        },
        ConfigError::HierarchicalLevels,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.lookahead = 500;
        },
        ConfigError::Lookahead,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.thread_count = -2;
        },
        ConfigError::ThreadCount,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.superblock_size = 32;
        },
        ConfigError::SuperblockSize,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.tile_columns = 500;
        },
        ConfigError::TileCount,
        seen
    );
    CHECK(nyav2::config_error_message(ConfigError::OutOfMemory) == "out of memory");
}

} // namespace

int main() {
    derives_the_block_grid();
    pool_sizes_cover_the_structure();
    rejects_each_bad_setting();
    return check_result();
}
