#include "Codec/tile_writer.hpp"

#include "Codec/block_walk.hpp"
#include "Codec/candidate_policy.hpp"
#include "Codec/inter_frame.hpp"
#include "Codec/intra_coder.hpp"
#include "Codec/reference_manager.hpp"
#include "Codec/segmentation.hpp"
#include "Codec/stream_headers.hpp"
#include "Common/prediction_mode.hpp"
#include "Common/restoration_syntax.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/coeff_writer.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/inter_mode_writer.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Entropy/partition_writer.hpp"
#include "Entropy/range_encoder.hpp"
#include "Entropy/restoration_writer.hpp"
#include "Entropy/tx_writer.hpp"
#include "Filter/cdef_frame.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace nyav2 {

namespace {

// The levels of a transform block without coefficients, which the search does not store: the
// largest coded size, 32x32.
constexpr std::array<Coeff, size_t{32} * 32> no_coefficients{};

class TileWriter {
  public:
    TileWriter(SequenceControl const& sequence, PictureControl& picture, int tile_index)
        : sequence_(sequence)
        , picture_(picture)
        , tile_(sequence.tiles[static_cast<size_t>(tile_index)])
        , bounds_(tile_mi_bounds(sequence, tile_))
        , partition_picture_(partition_picture(sequence))
        , fc_(std::make_unique<FrameContext>())
        , filters_(picture.coding->filters.params)
        , tools_(intra_tools(sequence, filters_, picture))
        , tile_index_(static_cast<size_t>(tile_index))
        , above_sizes_(frame_units(sequence))
        , left_sizes_(static_cast<size_t>(sequence.superblock_size_mi))
        , cdef_cols_(cdef_unit_cols(sequence.mi_cols))
        , cdef_state_(
              static_cast<size_t>(cdef_unit_rows(sequence.mi_rows))
                  * static_cast<size_t>(cdef_cols_),
              int8_t{-1}
          ) {
        for (int plane = 0; plane < plane_count(sequence.format); ++plane) {
            above_contexts_[static_cast<size_t>(plane)].resize(frame_units(sequence));
            left_contexts_[static_cast<size_t>(plane)].resize(left_sizes_.size());
        }
    }

    // The tile's data, coded from the picture's initial CDFs. A trial codes it from the CDF
    // sources `trial` instead and leaves the picture as it is.
    [[nodiscard]] std::vector<uint8_t> run(
        std::optional<std::span<uint8_t const>> trial = std::nullopt
    ) {
        if (trial) {
            primary_ = trial->empty() ? primary_ref_none : trial->front();
            load_cdfs(*fc_, picture_, *trial);
        } else {
            primary_ = picture_.frame.derived.derived_primary_ref_frame;
            *fc_ = *picture_.coding->initial_cdfs;
        }
        // clear_above_context
        std::ranges::fill(above_sizes_, cleared_partition_context);
        for (std::vector<uint8_t>& contexts : above_contexts_) {
            std::ranges::fill(contexts, uint8_t{0});
        }
        // decode_tile: CurrentQIndex = base_q_idx.
        current_qindex_ = picture_.qindex;
        for (int sb_row = tile_.sb_row_begin; sb_row < tile_.sb_row_end; ++sb_row) {
            // clear_left_context
            std::ranges::fill(left_sizes_, cleared_partition_context);
            for (std::vector<uint8_t>& contexts : left_contexts_) {
                std::ranges::fill(contexts, uint8_t{0});
            }
            for (int sb_col = tile_.sb_col_begin; sb_col < tile_.sb_col_end; ++sb_col) {
                auto const index = static_cast<size_t>(sequence_.superblock_index(sb_row, sb_col));
                SuperblockState& superblock = picture_.coding->superblocks[index];
                uint64_t const start = encoder_.tell_frac();
                write_superblock(superblock, sb_row, sb_col);
                if (!trial) {
                    superblock.written_rate = rate_of_tell_frac(encoder_.tell_frac() - start);
                }
            }
        }
        // The tiles the frame's saved CDFs come from (save_frame_cdfs).
        std::vector<FrameContext>& saved = picture_.coding->tile_cdfs;
        if (!trial && tile_index_ < saved.size()) {
            saved[tile_index_] = *fc_;
        }
        return encoder_.finish();
    }

  private:
    // Entries of an above array: one per 4x4 column of the superblocks of the frame.
    [[nodiscard]] static size_t frame_units(SequenceControl const& sequence) {
        return static_cast<size_t>(sequence.sb_cols)
               * static_cast<size_t>(sequence.superblock_size_mi);
    }

    [[nodiscard]] static IntraFrameTools intra_tools(
        SequenceControl const& sequence,
        LoopFilterParams const& filters,
        PictureControl const& picture
    ) {
        IntraFrameTools tools = intra_frame_tools(sequence, picture.is_intra());
        tools.allow_screen_content_tools = picture.screen_content;
        tools.enable_idtx_intra = sequence.fsc && picture.frame.screen_sequence;
        tools.allow_intrabc = picture.frame.allow_intrabc;
        tools.delta_q_present = picture.delta_q_res.has_value();
        if (filters.gdf) {
            tools.gdf_per_block = filters.gdf->per_block;
            tools.gdf_block_size = filters.gdf_block_size;
        }
        if (filters.cdef) {
            tools.cdef_frame_enable = true;
            tools.cdef_strengths = filters.cdef->strength_count;
            tools.cdef_on_skip = filters.cdef->on_skip_txfm;
        }
        if (filters.ccso) {
            tools.enable_ccso = true;
            for (size_t plane = 0; plane < tools.ccso_planes.size(); ++plane) {
                tools.ccso_planes[plane] = filters.ccso->planes[plane].has_value();
            }
            tools.ccso_unit_log2 = filters.ccso_unit_log2;
        }
        return tools;
    }

    [[nodiscard]] CoeffCodingFlags coefficient_flags(bool is_inter, bool fsc) const {
        CoeffCodingFlags flags = intra_coefficient_flags(sequence_.decisions.coefficient_tool);
        flags.is_inter = is_inter;
        flags.fsc_mode = fsc;
        flags.enable_fsc = tools_.enable_idtx_intra;
        return flags;
    }

    // read_lr (AV2 spec 5.20.10.4) at the root of the superblock at (mi_row, mi_col).
    void write_restoration_units(int mi_row, int mi_col, TreeType tree) {
        LrFrameParams const& lr = filters_.restoration_units;
        int const end = tree == TreeType::Luma ? 1 : plane_count(sequence_.format);
        for (int plane = tree == TreeType::Chroma ? 1 : 0; plane < end; ++plane) {
            LrPlaneParams const& units = lr.planes[static_cast<size_t>(plane)];
            if (units.frame_type == RestorationType::None) {
                continue;
            }
            RestorationUnitArea const area{
                .mi_row_start = bounds_.row_begin,
                .mi_row_end = bounds_.row_end,
                .mi_col_start = bounds_.col_begin,
                .mi_col_end = bounds_.col_end,
                .unit_size = units.unit_size,
                .ss_x = plane == 0 ? 0 : subsampling_x(sequence_.format),
                .ss_y = plane == 0 ? 0 : subsampling_y(sequence_.format),
            };
            RestorationUnitRange const range =
                restoration_units_in_superblock(area, mi_row, mi_col, sequence_.superblock_size_mi);
            auto const coeff_count =
                static_cast<size_t>(plane == 0 ? wiener_ns_luma_coeffs : wiener_ns_chroma_coeffs);
            for (int row = range.row_begin; row < range.row_end; ++row) {
                for (int col = range.col_begin; col < range.col_end; ++col) {
                    LrUnit const& unit = units.unit(row, col);
                    RestorationUnitSyntax const syntax{
                        .frame_type = units.frame_type,
                        .frame_filters_on = units.frame_filters_on,
                        .type = unit.type,
                        .coeffs = std::span{unit.filter}.first(coeff_count),
                        .reference = bank_.find(plane, unit.filter).value_or(0),
                    };
                    write_restoration_unit(encoder_, *fc_, bank_, plane, syntax);
                }
            }
        }
    }

    // cdef_idx of the 64x64 unit (row, col) as the decoder holds it: -1 from clear_cdef until
    // a block codes it.
    [[nodiscard]] int8_t& cdef_state(int row, int col) {
        return cdef_state_
            [(static_cast<size_t>(row) * static_cast<size_t>(cdef_cols_))
             + static_cast<size_t>(col)];
    }

    // clear_cdef (AV2 spec 5.20.10) for the superblock at (mi_row, mi_col).
    void clear_cdef(int mi_row, int mi_col) {
        int const units = std::max(1, sequence_.superblock_size_mi / cdef_unit_mi);
        int const row = mi_row / cdef_unit_mi;
        int const col = mi_col / cdef_unit_mi;
        int const row_end = std::min(row + units, cdef_unit_rows(sequence_.mi_rows));
        int const col_end = std::min(col + units, cdef_cols_);
        for (int r = row; r < row_end; ++r) {
            for (int c = col; c < col_end; ++c) {
                cdef_state(r, c) = -1;
            }
        }
    }

    // The filter syntax of a block (AV2 spec 5.20.10.1 to 5.20.10.3) with skip_flag `skip` from
    // the picture's per-unit choices, updating the decoder state the contexts read.
    [[nodiscard]] BlockFilterSyntax block_filters(PartitionBlock const& block, bool skip) {
        BlockFilterSyntax syntax;
        int const r = block.mi_row;
        int const c = block.mi_col;
        if (filters_.gdf) {
            int const block_mi = filters_.gdf_block_size / 4;
            int const cols = (sequence_.mi_cols + block_mi - 1) / block_mi;
            syntax.use_gdf = filters_.gdf_blocks
                                 [(static_cast<size_t>(r / block_mi) * static_cast<size_t>(cols))
                                  + static_cast<size_t>(c / block_mi)]
                             != 0;
        }
        // Without CDEF on skipped blocks a skipped block leaves the unit's index to a later one.
        if (filters_.cdef && (filters_.cdef->on_skip_txfm || !skip)) {
            int const unit_row = r / cdef_unit_mi;
            int const unit_col = c / cdef_unit_mi;
            int8_t const chosen =
                filters_.cdef_idx
                    [(static_cast<size_t>(unit_row) * static_cast<size_t>(cdef_cols_))
                     + static_cast<size_t>(unit_col)];
            if (cdef_state(unit_row, unit_col) == -1) {
                NY_ASSERT(chosen >= 0);
                syntax.cdef_index = chosen;
                if ((unit_col - 1) * cdef_unit_mi >= bounds_.col_begin) {
                    syntax.cdef_left = cdef_state(unit_row, unit_col - 1);
                }
                // The unit above is read only inside the superblock row.
                int const sb_mi = sequence_.superblock_size_mi;
                int const above_row = unit_row - 1;
                if (above_row * cdef_unit_mi >= bounds_.row_begin
                    && (above_row * cdef_unit_mi) / sb_mi == r / sb_mi) {
                    syntax.cdef_above = cdef_state(above_row, unit_col);
                }
                // The coded index goes to every unit the block covers, so a block larger than
                // a unit needs the same choice in each.
                int const rows = std::max(1, block_height_mi(block.size) / cdef_unit_mi);
                int const cols = std::max(1, block_width_mi(block.size) / cdef_unit_mi);
                int const row_end = std::min(unit_row + rows, cdef_unit_rows(sequence_.mi_rows));
                int const col_end = std::min(unit_col + cols, cdef_cols_);
                for (int i = unit_row; i < row_end; ++i) {
                    for (int j = unit_col; j < col_end; ++j) {
                        NY_ASSERT(
                            filters_.cdef_idx
                                [(static_cast<size_t>(i) * static_cast<size_t>(cdef_cols_))
                                 + static_cast<size_t>(j)]
                            == chosen
                        );
                        cdef_state(i, j) = chosen;
                    }
                }
            }
        }
        if (filters_.ccso) {
            int const unit_mi = pow2(filters_.ccso_unit_log2 - 2);
            int const cols = (sequence_.mi_cols + unit_mi - 1) / unit_mi;
            auto const at = [&](int row, int col) {
                return (static_cast<size_t>(row) * static_cast<size_t>(cols))
                       + static_cast<size_t>(col);
            };
            int const unit_row = r / unit_mi;
            int const unit_col = c / unit_mi;
            for (size_t plane = 0; plane < syntax.ccso_blk.size(); ++plane) {
                std::vector<uint8_t> const& flags = filters_.ccso_blk[plane];
                if (flags.empty()) {
                    continue;
                }
                syntax.ccso_blk[plane] = flags[at(unit_row, unit_col)] != 0;
                if (c - unit_mi >= bounds_.col_begin) {
                    syntax.ccso_left[plane] = flags[at(unit_row, unit_col - 1)] != 0;
                }
            }
        }
        return syntax;
    }

    // read_delta_qindex (AV2 spec 5.20.5.11): the first block of a superblock codes the step
    // to the superblock's CurrentQIndex, unless it is a skipped block of the superblock's size.
    void write_delta_q(IntraBlockSyntax& syntax) {
        int const sb_mi = sequence_.superblock_size_mi;
        if (syntax.mi_row % sb_mi != 0 || syntax.mi_col % sb_mi != 0) {
            return;
        }
        int const coded = superblock_quantizer_->coded_qindex;
        std::optional<uint8_t> const res = picture_.delta_q_res;
        if (!res || !delta_qindex_coded(syntax)) {
            // settle_delta_q gave the superblock the CurrentQIndex it inherits.
            NY_ASSERT(coded == current_qindex_);
            return;
        }
        int const step = static_cast<int>(1U << *res);
        NY_ASSERT((coded - current_qindex_) % step == 0);
        syntax.filters.delta_qindex = (coded - current_qindex_) / step;
        current_qindex_ = coded;
    }

    void write_superblock(SuperblockState const& superblock, int sb_row, int sb_col) {
        superblock_quantizer_ = &picture_.superblock_quantizers[static_cast<size_t>(
            sequence_.superblock_index(sb_row, sb_col)
        )];
        sb_top_mi_ = sb_row * sequence_.superblock_size_mi;
        int const mi_col = sb_col * sequence_.superblock_size_mi;
        clear_cdef(sb_top_mi_, mi_col);
        bool const dual_root = sequence_.sdp != 0 && picture_.is_intra()
                               && sequence_.superblock_size == BlockSize::Block64x64;
        write_restoration_units(sb_top_mi_, mi_col, dual_root ? TreeType::Luma : TreeType::Shared);
        eobs_ = superblock.eobs;
        coefficients_ = superblock.coefficients;
        tx_types_ = superblock.tx_types;
        cctx_types_ = superblock.cctx_types;
        inter_modes_ = superblock.inter_modes;
        copy_modes_ = superblock.copy_modes;
        if (superblock.sdp_nodes.empty()) {
            write_shared_tree(superblock, sb_row, sb_col);
        } else {
            write_separate_trees(superblock.sdp_nodes, dual_root, mi_col);
        }
        NY_ASSERT(
            eobs_.empty() && coefficients_.empty() && tx_types_.empty() && inter_modes_.empty()
            && copy_modes_.empty() && cctx_types_.empty()
        );
    }

    void write_separate_trees(std::span<SdpNode const> nodes, bool dual_root, int mi_col) {
        for (SdpNode const& node : nodes) {
            if (dual_root && node.block.tree_type == TreeType::Chroma
                && node.block.size == BlockSize::Block64x64) {
                write_restoration_units(sb_top_mi_, mi_col, TreeType::Chroma);
            }
            if (node.block.tree_type != TreeType::Chroma || !picture_.inter) {
                write_partition(
                    encoder_,
                    *fc_,
                    {
                        .picture = partition_picture_,
                        .block = node.block,
                        .neighbours = node.neighbours,
                        .partition = node.partition,
                    }
                );
            }
            if (node.signal_region) {
                write_region_type(encoder_, *fc_, node.block.size, node.intra_region);
            }
            if (node.partition == PartitionType::None) {
                write_block(node.block);
            }
        }
    }

    void write_shared_tree(SuperblockState const& superblock, int sb_row, int sb_col) {
        size_t next_partition = 0;
        auto choose = [&](PartitionBlock const& block) {
            PartitionType const partition = superblock.partitions[next_partition++];
            PartitionNeighbours const neighbours = partition_neighbours(
                std::span{above_sizes_}.subspan(static_cast<size_t>(block.mi_col)),
                std::span{left_sizes_}.subspan(static_cast<size_t>(block.mi_row - sb_top_mi_)),
                block.size
            );
            write_partition(
                encoder_,
                *fc_,
                {
                    .picture = partition_picture_,
                    .block = block,
                    .neighbours = neighbours,
                    .partition = partition,
                }
            );
            return partition;
        };
        auto leaf = [&](PartitionBlock const& block) {
            write_block(block);
        };
        walk_partition(
            partition_picture_,
            superblock_root(sequence_, picture_.is_intra(), sb_row, sb_col),
            choose,
            leaf
        );
        NY_ASSERT(next_partition == superblock.partitions.size());
    }

    // IntraJointModes at (mi_row, mi_col), DC_PRED outside the tile (spec get_joint_mode).
    [[nodiscard]] int joint_mode(int mi_row, int mi_col) const {
        if (!bounds_.contains(mi_row, mi_col)) {
            return luma_joint_mode(PredictionMode::Dc, 0);
        }
        BlockModeInfo const* const info =
            picture_.coding->mode_info.find(PlaneGroup::Luma, mi_row, mi_col);
        NY_ASSERT(info != nullptr);
        return luma_joint_mode(static_cast<PredictionMode>(info->mode), info->angle_delta);
    }

    // UVCfls at (mi_row, mi_col): false outside the tile.
    [[nodiscard]] bool chroma_cfl(int mi_row, int mi_col) const {
        if (!bounds_.contains(mi_row, mi_col)) {
            return false;
        }
        auto const& grid = picture_.coding->mode_info;
        if (sequence_.sdp != 0) {
            if (auto const* uv = grid.find(PlaneGroup::Chroma, mi_row, mi_col)) {
                return static_cast<UvPredictionMode>(uv->uv_mode) == UvPredictionMode::Cfl;
            }
        }
        BlockModeInfo const* const info = grid.find(PlaneGroup::Luma, mi_row, mi_col);
        NY_ASSERT(info != nullptr);
        return !info->is_inter
               && static_cast<UvPredictionMode>(info->uv_mode) == UvPredictionMode::Cfl;
    }

    // NPos and NPosBuf of the block (add_neighbor, AV2 spec 5.20.4.1).
    [[nodiscard]] std::array<InterNeighbours, 2> inter_neighbours(
        PartitionBlock const& block,
        MvPrecision const precision,
        InterpFilter const frame_filter
    ) const {
        return nyav2::inter_neighbours(
            block.mi_row,
            block.mi_col,
            block.size,
            sequence_.superblock_size,
            bounds_,
            [&](int row, int col) {
                BlockModeInfo const* const info =
                    picture_.coding->mode_info.find(PlaneGroup::Luma, row, col);
                NY_ASSERT(info != nullptr);
                return inter_neighbour(
                    info->skip_mode,
                    info->skip,
                    has_wedge(*info),
                    precision,
                    picture_.coding->mode_info.motion(*info),
                    frame_filter
                );
            }
        );
    }

    // reset_block_context (AV2 spec 5.20.4.1): a skipped block clears the coefficient
    // contexts over its columns and rows.
    void reset_block_context(PartitionBlock const& block) {
        int const planes = block.tree_type == TreeType::Luma ? 1 : plane_count(sequence_.format);
        for (int plane = 0; plane < planes; ++plane) {
            auto const p = static_cast<size_t>(plane);
            auto const sx = static_cast<unsigned>(plane == 0 ? 0 : partition_picture_.ss_x);
            auto const sy = static_cast<unsigned>(plane == 0 ? 0 : partition_picture_.ss_y);
            auto const c = static_cast<unsigned>(block.mi_col);
            auto const r = static_cast<unsigned>(block.mi_row);
            auto const w4 = static_cast<unsigned>(block_width_mi(block.size));
            auto const h4 = static_cast<unsigned>(block_height_mi(block.size));
            std::vector<uint8_t>& above = above_contexts_[p];
            std::vector<uint8_t>& left = left_contexts_[p];
            size_t const above_end = std::min<size_t>((c + w4) >> sx, above.size());
            for (size_t i = c >> sx; i < above_end; ++i) {
                above[i] = 0;
            }
            auto const top = static_cast<unsigned>(sb_top_mi_) >> sy;
            size_t const left_end = std::min<size_t>(((r + h4) >> sy) - top, left.size());
            for (size_t i = (r >> sy) - top; i < left_end; ++i) {
                left[i] = 0;
            }
        }
    }

    void write_color_map(IntraBlockSyntax const& syntax, PaletteDirection direction) {
        int const r = syntax.mi_row;
        int const c = syntax.mi_col;
        if (syntax.palette.size != 0) {
            // Rebuild the same nearest-colour map from the coding source.
            OnscreenSize const visible =
                onscreen_size(syntax.size, r, c, sequence_.mi_rows, sequence_.mi_cols);
            auto const source = std::as_const(picture_.source)
                                    .coded_plane(0)
                                    .subview(c * 4, r * 4, visible.width, visible.height);
            static_cast<void>(palette_map(source, syntax.size, syntax.palette, color_map_));
            write_palette_tokens(
                encoder_,
                *fc_,
                {
                    .size = syntax.size,
                    .palette_size = syntax.palette.size,
                    .onscreen = visible,
                    .direction = direction,
                },
                color_map_
            );
        }
    }

    // The block's palette and those of its neighbours (AV2 spec 5.20.8.1), read from the final
    // choices. Returns the direction its colour map is coded in.
    [[nodiscard]] PaletteDirection block_palette(
        IntraBlockSyntax& syntax,
        BlockModeInfo const& info
    ) {
        if (!tools_.allow_screen_content_tools || info.is_inter) {
            return PaletteDirection::Rows;
        }
        int const r = syntax.mi_row;
        int const c = syntax.mi_col;
        auto const& coding = *picture_.coding;
        PaletteChoice const& choice = coding.palette_at(r, c);
        syntax.palette = choice.palette;
        if (syntax.palette.size != 0) {
            if (bounds_.contains(r - 1, c)) {
                syntax.above_palette = coding.palette_at(r - 1, c).palette;
            }
            if (bounds_.contains(r, c - 1)) {
                syntax.left_palette = coding.palette_at(r, c - 1).palette;
            }
        }
        return choice.direction;
    }

    // The neighbours whose modes give the contexts of the block's intra mode syntax.
    [[nodiscard]] auto mode_neighbours(PartitionBlock const& block) const {
        return intra_mode_neighbours(
            block.mi_row,
            block.mi_col,
            block.size,
            sequence_.superblock_size,
            bounds_,
            [&](int row, int col) {
                BlockModeInfo const* const neighbour =
                    picture_.coding->mode_info.find(PlaneGroup::Luma, row, col);
                NY_ASSERT(neighbour != nullptr);
                return IntraNeighbour{
                    .fsc_mode = neighbour->fsc_mode,
                    .uses_mrl = neighbour->mrl_index > 0 ? 1 : 0,
                    .use_dip = neighbour->dip != 0,
                    .intrabc = tools_.allow_intrabc && neighbour->is_inter,
                };
            }
        );
    }

    // In a separate tree only the luma walk consumes copy modes and palettes.
    [[nodiscard]] PaletteDirection screen_syntax(
        PartitionBlock const& block,
        BlockModeInfo const& info,
        IntraBlockSyntax& syntax
    ) {
        if (tools_.allow_intrabc && info.is_inter) {
            syntax.use_intrabc = true;
            NY_ASSERT(!copy_modes_.empty());
            syntax.intrabc = copy_modes_.front();
            copy_modes_ = copy_modes_.subspan(1);
            // IntraBC reads only skip flags and has no inter frame filter.
            auto const neighbours =
                inter_neighbours(block, MvPrecision::OnePel, InterpFilter::EightTap)[1];
            syntax.neighbour_skips = {neighbours.entries[0].skip, neighbours.entries[1].skip};
        }
        return block_palette(syntax, info);
    }

    // AV2 spec 5.20.4.1, decode_block.
    void write_block(PartitionBlock const& block) {
        NY_ASSERT(is_coded_block(partition_picture_, block));
        int const r = block.mi_row;
        int const c = block.mi_col;
        bool const chroma_tree = block.tree_type == TreeType::Chroma;
        auto const& grid = picture_.coding->mode_info;
        BlockModeInfo const* const info = grid.find(PlaneGroup::Luma, r, c);
        NY_ASSERT(info != nullptr && info->mi_row == r && info->mi_col == c);
        auto const* uv_info = chroma_tree ? grid.find(PlaneGroup::Chroma, r, c) : info;
        NY_ASSERT(uv_info != nullptr);
        LumaMode const luma{
            .mode = static_cast<PredictionMode>(info->mode),
            .angle_delta = info->angle_delta,
            .mrl_index = chroma_tree ? uint8_t{0} : info->mrl_index,
            .dip = chroma_tree ? uint8_t{0} : info->dip,
        };
        auto const tx_partition = static_cast<TxPartition>(info->tx_partition);
        IntraBlockSyntax syntax;
        syntax.tools = tools_;
        syntax.tree = block.tree_type;
        syntax.intra_region = picture_.inter && block.tree_type != TreeType::Shared;
        syntax.size = block.size;
        syntax.mi_row = r;
        syntax.mi_col = c;
        syntax.chroma_size = block.size;
        InterSegmentSyntax segment;
        if (!chroma_tree) {
            syntax.filters = block_filters(block, info->skip);
            syntax.skip = info->skip;
            if (picture_.segmentation) {
                segment = segment_syntax(sequence_, picture_, bounds_, syntax);
            } else {
                write_delta_q(syntax);
            }
        }
        syntax.luma = luma_mode_syntax(luma, !chroma_tree && info->fsc_mode);
        syntax.chroma =
            chroma_mode_syntax(static_cast<UvPredictionMode>(uv_info->uv_mode), uv_info->cfl);
        syntax.neighbours = mode_neighbours(block);
        // The block carries its own chroma, so ChromaMiRow and ChromaMiCol are its own.
        syntax.chroma_above_cfl = chroma_cfl(r - 1, c);
        syntax.chroma_left_cfl = chroma_cfl(r, c - 1);
        syntax.left_joint_mode = joint_mode(r + block_height_mi(block.size) - 1, c - 1);
        syntax.above_joint_mode = joint_mode(r - 1, c + block_width_mi(block.size) - 1);
        PaletteDirection const direction =
            chroma_tree ? PaletteDirection::Rows : screen_syntax(block, *info, syntax);
        if (picture_.inter) {
            InterBlockSyntax inter;
            inter.tools = picture_.inter->tools;
            if (picture_.segmentation) {
                inter.tools.segmentation_temporal_update = picture_.segmentation->temporal_update;
                inter.segment =
                    primary_ == picture_.segment_primary ? segment : InterSegmentSyntax{};
                // With a different primary, every ID is explicit and neither neighbour
                // contributes a prediction flag. This holds for trials and final writes.
                NY_ASSERT(
                    primary_ == picture_.segment_primary
                    || (!inter.segment.seg_id_predicted && inter.segment.pred_context == 0)
                );
            }
            auto const [npos, npos_buf] = inter_neighbours(
                block,
                inter.tools.frame_precision,
                inter.tools.interpolation_filter.value_or(InterpFilter::EightTap)
            );
            inter.block = syntax;
            inter.npos = npos;
            inter.npos_buf = npos_buf;
            inter.is_inter = info->is_inter;
            inter.skip_mode = info->skip_mode;
            if (info->is_inter) {
                NY_ASSERT(!inter_modes_.empty());
                inter.inter = inter_modes_.front();
                inter_modes_ = inter_modes_.subspan(1);
                // Later blocks read the mode info as neighbour context, so it must describe
                // the block as written.
                [[maybe_unused]] auto refs = inter.inter.ref_frames;
                if (inter.inter.inter_intra) {
                    refs[1] = intra_frame;
                }
                NY_ASSERT(std::ranges::equal(refs, info->ref_frame));
            }
            write_inter_frame_mode_info(encoder_, *fc_, inter);
        } else {
            write_intra_frame_mode_info(encoder_, *fc_, syntax);
        }
        if (!chroma_tree) {
            write_color_map(syntax, direction);
            write_block_tx_size(
                encoder_,
                *fc_,
                {
                    .block_size = block.size,
                    .is_inter = info->is_inter,
                    .skip = info->skip,
                    .fsc_mode = info->fsc_mode,
                    .tx_mode_select = true,
                    .partition = tx_partition,
                }
            );
            update_partition_context(
                std::span{above_sizes_}.subspan(static_cast<size_t>(c)),
                std::span{left_sizes_}.subspan(static_cast<size_t>(r - sb_top_mi_)),
                block.size
            );
        }
        // The separate UV record carries the chroma mode, with no luma skip or FSC flag.
        write_residual(block, luma, *uv_info, tx_partition);
    }

    void write_residual(
        PartitionBlock const& block,
        LumaMode luma,
        BlockModeInfo const& info,
        TxPartition tx_partition
    ) {
        if (info.skip) {
            reset_block_context(block);
            return;
        }
        cctx_context_ = {
            .enable_cctx = sequence_.enable_cctx,
            .is_inter = info.is_inter,
            .ss_x = partition_picture_.ss_x,
            .ss_y = partition_picture_.ss_y,
            .chroma_block_size = block.size,
        };
        bool const paired = sequence_.enable_cctx && is_cctx_allowed(cctx_context_);
        int eob_u = 0;
        for_each_tx_block(
            partition_picture_,
            block,
            tx_partition,
            [&](TxBlockPlace const& place) {
                eob_u = write_tx_block(block, luma, info, place, eob_u);
            },
            paired
        );
    }

    // AV2 spec 5.20.7.27, coeffs, and the context arrays it updates. Returns the coded end of
    // block of a U block, else `eob_u`.
    int write_tx_block(
        PartitionBlock const& block,
        LumaMode luma,
        BlockModeInfo const& info,
        TxBlockPlace const& place,
        int eob_u
    ) {
        bool const is_inter = info.is_inter;
        bool const fsc = info.fsc_mode;
        auto const plane = static_cast<size_t>(place.plane);
        int const ss_x = place.plane == 0 ? 0 : partition_picture_.ss_x;
        int const ss_y = place.plane == 0 ? 0 : partition_picture_.ss_y;
        auto const count = static_cast<size_t>(coded_tx_width(place.size))
                           * static_cast<size_t>(coded_tx_height(place.size));
        int const eob = eobs_.front();
        eobs_ = eobs_.subspan(1);
        // A block without coefficients has none stored.
        std::span<Coeff const> const coeffs =
            eob == 0 ? std::span{no_coefficients}.first(count) : coefficients_.first(count);
        if (eob != 0) {
            coefficients_ = coefficients_.subspan(count);
        }
        auto const x4 = static_cast<size_t>(place.x / 4);
        auto const y4 = static_cast<size_t>((place.y - ((sb_top_mi_ * 4) / (1 + ss_y))) / 4);
        auto const w4 = static_cast<size_t>(tx_width_unit(place.size));
        auto const h4 = static_cast<size_t>(tx_height_unit(place.size));
        std::span<uint8_t> const above = std::span{above_contexts_[plane]}.subspan(x4, w4);
        std::span<uint8_t> const left = std::span{left_contexts_[plane]}.subspan(y4, h4);
        // Luma codes its type; chroma takes the one the decoder derives (compute_tx_type), an
        // inter block's from TxTypes at the block's top left: the first luma block's type,
        // recorded as DCT_DCT where that block codes no coefficient.
        TxChoice transform;
        if (place.plane == 0) {
            transform = tx_types_.front();
            tx_types_ = tx_types_.subspan(1);
            if (place.row_off == 0 && place.col_off == 0) {
                first_luma_type_ = transform.type;
            }
        } else {
            transform.type = chroma_tx_type(
                place.size,
                is_inter,
                !sequence_.derived_tools.chroma_tx_types,
                first_luma_type_,
                chroma_intra_dir(static_cast<UvPredictionMode>(info.uv_mode), luma, place.size)
            );
        }
        TxType const tx_type = transform.type;
        CoeffBlock const coeff_block{
            .coeffs = coeffs,
            .tx_size = place.size,
            .tx_type = tx_type,
            .plane = place.plane,
            .plane_bsize = subsampled_size(block.size, ss_x, ss_y),
            .neighbours = {.above = above, .left = left},
            .eob_u_nonzero = place.plane == 2 && eob_u != 0,
            .flags = coefficient_flags(is_inter, fsc),
        };
        CctxType angle = CctxType::None;
        if (place.plane == 1 && sequence_.enable_cctx && is_cctx_allowed(cctx_context_)) {
            angle = cctx_types_.front();
            cctx_types_ = cctx_types_.subspan(1);
        }
        auto const write_type = [&](int const coded) {
            if (place.plane == 0) {
                TxTypeSyntax const type{
                    .context = is_inter ? TxTypeContext{.tx_size = place.size, .is_inter = true, .enable_inter_ist = sequence_.enable_inter_ist}
                                        : TxTypeContext{
                                              .tx_size = place.size,
                                              .fsc_mode = fsc,
                                              .enable_intra_ist = sequence_.intra_tools.ist && !fsc,
                                              .intra_mode = intra_dir(luma, place.size),
                                          },
                    .tx_type = tx_type,
                    .sec_tx_type = transform.sec_tx_type,
                    .most_probable_stx_set = transform.stx_set,
                };
                write_transform_type(encoder_, *fc_, type, coded);
            } else if (place.plane == 1 && sequence_.enable_cctx) {
                write_cctx_type(encoder_, *fc_, cctx_context_, angle, coded);
            }
        };
        uint8_t const context = write_coefficients(encoder_, *fc_, coeff_block, eob, write_type);
        std::ranges::fill(above, context);
        std::ranges::fill(left, context);
        return place.plane == 1 ? eob : eob_u;
    }

    SequenceControl const& sequence_;
    PictureControl& picture_;
    TileRect const& tile_;
    TileMiBounds bounds_;
    PartitionPicture partition_picture_;
    std::unique_ptr<FrameContext> fc_;
    LoopFilterParams const& filters_;
    IntraFrameTools tools_;
    size_t tile_index_;
    uint8_t primary_ = primary_ref_none;
    RangeEncoder encoder_;
    ColorMap color_map_;
    // AboveMiSizes[0] by 4x4 column of the frame and LeftMiSizes[0] by 4x4 row of the
    // superblock row (spec 5.20.4.1).
    std::vector<BlockSize> above_sizes_;
    std::vector<BlockSize> left_sizes_;
    // The coefficient context bytes (AboveLevelContext and AboveDcContext, LeftLevelContext
    // and LeftDcContext, as AVM packs them) per plane, by 4x4 column of the frame and by 4x4
    // row of the superblock row, in units of the plane.
    std::array<std::vector<uint8_t>, 3> above_contexts_;
    std::array<std::vector<uint8_t>, 3> left_contexts_;
    int sb_top_mi_ = 0;
    // CurrentQIndex, and the quantizer of the superblock being written.
    int current_qindex_ = 0;
    SuperblockQuantizer const* superblock_quantizer_ = nullptr;
    // cdef_idx by 64x64 unit of the frame, `cdef_cols_` per row (spec cdef_idx).
    int cdef_cols_ = 0;
    std::vector<int8_t> cdef_state_;
    // The Wiener filters the tile's restoration units signalled.
    WienerNsBank bank_;
    // The ends of block, coefficients and luma transform types of the current superblock not
    // written yet.
    std::span<uint16_t const> eobs_;
    std::span<Coeff const> coefficients_;
    std::span<TxChoice const> tx_types_;
    // TxTypes at the top left of the block being written.
    TxType first_luma_type_ = TxType::DctDct;
    CctxContext cctx_context_;
    std::span<CctxType const> cctx_types_;
    std::span<InterModeSyntax const> inter_modes_;
    std::span<IntrabcSyntax const> copy_modes_;
};

} // namespace

void write_tile(SequenceControl const& sequence, PictureControl& picture, int tile_index) {
    picture.coding->tiles[static_cast<size_t>(tile_index)] =
        TileWriter(sequence, picture, tile_index).run();
}

size_t tile_bytes(
    SequenceControl const& sequence,
    PictureControl& picture,
    int tile_index,
    std::span<uint8_t const> cdf_sources
) {
    return TileWriter(sequence, picture, tile_index).run(cdf_sources).size();
}

} // namespace nyav2
