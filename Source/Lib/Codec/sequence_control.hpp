#pragma once

#include "Codec/prediction_structure.hpp"
#include "Codec/rate_control.hpp"
#include "Codec/speed_features.hpp"
#include "Common/block_size.hpp"
#include "Common/picture.hpp"
#include "Common/sample.hpp"
#include "Kernel/cpu_features.hpp"
#include "Kernel/kernel_table.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string_view>
#include <vector>

namespace nyav2 {

// What the user asks for. Zero means "let the encoder choose" where a comment says so.
struct EncoderConfig {
    int width = 0;
    int height = 0;
    ChromaFormat format = ChromaFormat::Yuv420;
    BitDepth bit_depth = BitDepth::Ten;
    uint32_t frame_rate_num = 30;
    uint32_t frame_rate_den = 1;
    int preset = 8;
    // AVM's `--qp` scale, 0 to 255.
    int qp = 160;
    // Distance between key pictures. 0: only the first picture is a key picture. 1: all intra.
    int intra_period = 0;
    // Temporal layers, 1 to 6. 0: the preset decides.
    int hierarchical_levels = 0;
    // Pictures of lookahead. -1: the preset decides.
    int lookahead = -1;
    // Worker threads. 0: one per hardware thread.
    int thread_count = 0;
    // 64, 128 or 256. 0: the preset decides.
    int superblock_size = 0;
    int tile_columns = 1;
    int tile_rows = 1;
    // Highest instruction set the kernels may use.
    CpuLevel max_cpu_level = CpuLevel::Avx512;
};

// Each way a configuration can be wrong has its own value and message.
enum class ConfigError : uint8_t {
    PictureSize,
    BitDepth,
    FrameRate,
    Preset,
    Qp,
    IntraPeriod,
    HierarchicalLevels,
    Lookahead,
    ThreadCount,
    SuperblockSize,
    TileCount,
    OutOfMemory,
};

[[nodiscard]] std::string_view config_error_message(ConfigError error);

// A rectangle of superblocks. `end` values are one past the last.
struct TileRect {
    int sb_row_begin = 0;
    int sb_row_end = 0;
    int sb_col_begin = 0;
    int sb_col_end = 0;
};

// A rectangle of samples inside one plane.
struct PlaneRect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

// Everything that is fixed for the whole sequence (SVT-AV1's SequenceControlSet). Built once
// from a validated configuration and never changed, so every thread may read it.
class SequenceControl {
  public:
    [[nodiscard]] static std::expected<SequenceControl, ConfigError> create(
        EncoderConfig const& config
    );

    // Feature levels for one picture. The preset itself is not readable from here.
    [[nodiscard]] PictureFeatures picture_features(PictureTraits traits) const {
        return derive_picture_features(preset_, traits);
    }

    [[nodiscard]] int superblock_count() const {
        return sb_rows * sb_cols;
    }

    [[nodiscard]] int superblock_index(int sb_row, int sb_col) const NY_PRE(
        sb_row >= 0 && sb_row < sb_rows && sb_col >= 0 && sb_col < sb_cols
    ) {
        return (sb_row * sb_cols) + sb_col;
    }

    // The coded samples of one superblock in one plane of a picture of this sequence.
    [[nodiscard]] PlaneRect superblock_rect(int plane, int sb_row, int sb_col) const NY_PRE(
        plane >= 0 && plane < plane_count(format)
    ) NY_PRE(sb_row >= 0 && sb_row < sb_rows && sb_col >= 0 && sb_col < sb_cols);

    // Picture format.
    int width = 0;
    int height = 0;
    ChromaFormat format = ChromaFormat::Yuv420;
    BitDepth bit_depth = BitDepth::Ten;
    uint32_t frame_rate_num = 30;
    uint32_t frame_rate_den = 1;
    // Border of every picture buffer, in luma samples.
    int border = 0;

    // Block grid. Sizes are in 4x4 mode-info units unless the name says otherwise.
    // The superblock size the sequence header signals.
    BlockSize sequence_superblock_size = BlockSize::Block128x128;
    // The superblocks the frames are coded in (SbSize, AV2 spec 5.18.2): intra frames of a
    // 256x256 sequence use 128x128 superblocks, and every frame is intra.
    BlockSize superblock_size = BlockSize::Block128x128;
    int superblock_size_mi = 0;
    int mi_rows = 0;
    int mi_cols = 0;
    int sb_rows = 0;
    int sb_cols = 0;
    std::vector<TileRect> tiles;

    // Prediction structure and rate control.
    PredictionStructure structure = PredictionStructure::hierarchical(1);
    int intra_period = 0;
    int lookahead = 0;
    RateControlConfig rate_control;

    // Kernels of the instruction set chosen at start.
    KernelTable const* kernels = nullptr;

    // Threads and pool sizes. A pool size is the most objects of that kind alive at once.
    int thread_count = 1;
    // Pictures between input and packet output (SVT-AV1's parent picture control sets).
    size_t picture_count = 0;
    // Pictures between the picture manager and entropy coding (child picture control sets).
    size_t coding_state_count = 0;
    // Reconstructed pictures: the decoded picture buffer plus the pictures being coded.
    size_t reconstruction_count = 0;
    size_t reference_entry_count = 0;

  private:
    SequenceControl() = default;

    Preset preset_;
};

} // namespace nyav2
