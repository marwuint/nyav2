#pragma once

#include "Codec/prediction_structure.hpp"
#include "Codec/rate_control.hpp"
#include "Codec/speed_features.hpp"
#include "Common/block_size.hpp"
#include "Common/picture.hpp"
#include "Common/restoration_type.hpp"
#include "Common/sample.hpp"
#include "Common/syntax_limits.hpp"
#include "Filter/cdef_frame.hpp"
#include "Kernel/cpu_features.hpp"
#include "Kernel/kernel_table.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <inplace_vector>
#include <string_view>
#include <vector>

namespace nyav2 {

// How CCSO filters one plane: off, with edge and band classes, or with band offsets only.
enum class CcsoMode : uint8_t {
    Off,
    Edge,
    Band,
};

// The in-loop filters, each on or off, and the fixed parameters each one runs with. There is no
// filter search yet: `Codec/loop_filter` derives every picture's parameters and per-unit
// choices from these by a fixed rule. A filter that is off is off in the sequence header.
struct LoopFilterConfig {
    bool deblocking = true;
    // DfDeltaQ of luma vertical edges, luma horizontal edges, U and V, -16 to 15.
    std::array<int, 4> deblocking_delta_q{};
    bool cdef = false;
    int cdef_damping = 3; // 3 to 6
    // The strengths cdef_idx chooses from, 1 to 8.
    std::inplace_vector<CdefStrengths, max_cdef_strengths> cdef_strengths{
        {.y_pri = 4, .y_sec = 1, .uv_pri = 2, .uv_sec = 0},
    };
    bool ccso = false;
    std::array<CcsoMode, 3> ccso_modes{CcsoMode::Edge, CcsoMode::Band, CcsoMode::Band};
    bool gdf = false;
    // gdf_per_block, where the frame codes it.
    bool gdf_per_block = false;
    int gdf_qc = 0; // gdf_pic_qc_idx, 0 to 3
    int gdf_scale = 0; // gdf_pic_scale_idx, 0 to 3
    bool restoration = false;
    // FrameRestorationType per plane; PcWiener and Switchable are for luma only.
    std::array<RestorationType, 3> restoration_types{
        RestorationType::Switchable,
        RestorationType::WienerNonsep,
        RestorationType::WienerNonsep,
    };
    // disable_loopfilters_across_tiles.
    bool independent_tiles = false;
};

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
    LoopFilterConfig filters{};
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
    LoopFilter,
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

    // The in-loop filters and their fixed parameters.
    LoopFilterConfig filters{};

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
