#include "Codec/decision_map.hpp"

#include "Common/prediction_mode.hpp"

#include <algorithm>
#include <bit>
#include <climits>
#include <span>
#include <string_view>
#include <utility>

namespace nyav2 {

namespace {

constexpr std::string_view file_magic = "SVTDMAP2";

// A map describes the picture when its grid has the picture's size.
[[nodiscard]] DecisionMap const* usable_map(DecisionPicture const* picture) {
    if (picture == nullptr || picture->map == nullptr) {
        return nullptr;
    }
    DecisionMap const& map = *picture->map;
    if (map.mi_rows != picture->mi_rows || map.mi_cols != picture->mi_cols) {
        return nullptr;
    }
    return &map;
}

[[nodiscard]] DecisionKey block_key(DecisionKind kind, BlockRect const& rect, uint16_t sub = 0) {
    return {
        .kind = kind,
        .size = rect.size,
        .mi_row = static_cast<uint16_t>(rect.mi_row),
        .mi_col = static_cast<uint16_t>(rect.mi_col),
        .sub = sub,
    };
}

template<typename Out>
void copy_hints(DecisionAnswer const& answer, Out& out) {
    out.exact_count = answer.exact_count;
    out.refine_count = answer.refine_count;
    out.early_exit = answer.early_exit;
    out.exact_margin = answer.exact_margin;
    out.refine_margin = answer.refine_margin;
}

// An answer with the hints of `candidates` and no candidates yet.
template<typename Candidates>
[[nodiscard]] DecisionAnswer hints_of(Candidates const& candidates) {
    return {
        .candidates = {},
        .exact_count = candidates.exact_count,
        .refine_count = candidates.refine_count,
        .early_exit = candidates.early_exit,
        .exact_margin = candidates.exact_margin,
        .refine_margin = candidates.refine_margin,
    };
}

template<typename T, typename Candidates>
[[nodiscard]] DecisionAnswer answer_of(Candidates const& candidates) {
    DecisionAnswer out = hints_of(candidates);
    for (T const& item : candidates.items) {
        if (out.candidates.size() < std::inplace_vector<unsigned char, 61>::capacity()) {
            out.candidates.push_back(static_cast<uint8_t>(item));
        }
    }
    return out;
}

} // namespace

DecisionAnswer const* DecisionMap::find(DecisionKey const& key) const {
    auto const it = std::ranges::lower_bound(entries, key, {}, &DecisionEntry::key);
    if (it == entries.end() || it->key != key) {
        return nullptr;
    }
    return &it->answer;
}

DecisionCell const* DecisionMap::cell(int mi_row, int mi_col) const {
    if (cells.size() != static_cast<size_t>(cell_rows()) * static_cast<size_t>(cell_cols())
        || cells.empty() || mi_row < 0 || mi_col < 0 || mi_row >= mi_rows || mi_col >= mi_cols) {
        return nullptr;
    }
    return &cells
        [(static_cast<size_t>(mi_row / decision_cell_mi) * static_cast<size_t>(cell_cols()))
         + static_cast<size_t>(mi_col / decision_cell_mi)];
}

SuperblockCell const* DecisionMap::superblock(int sb_row, int sb_col) const {
    if (superblocks.size() != static_cast<size_t>(sb_rows()) * static_cast<size_t>(sb_cols())
        || superblocks.empty() || sb_row < 0 || sb_col < 0 || sb_row >= sb_rows()
        || sb_col >= sb_cols()) {
        return nullptr;
    }
    return &superblocks
        [(static_cast<size_t>(sb_row) * static_cast<size_t>(sb_cols()))
         + static_cast<size_t>(sb_col)];
}

std::optional<Mv> DecisionMap::motion_at(int mi_row, int mi_col, int ref) const {
    size_t const cell_count = static_cast<size_t>(cell_rows()) * static_cast<size_t>(cell_cols());
    if (motion.size() != cell_count * refs_per_frame || motion.empty() || mi_row < 0 || mi_col < 0
        || mi_row >= mi_rows || mi_col >= mi_cols || ref < 0 || ref >= refs_per_frame) {
        return std::nullopt;
    }
    size_t const cell =
        (static_cast<size_t>(mi_row / decision_cell_mi) * static_cast<size_t>(cell_cols()))
        + static_cast<size_t>(mi_col / decision_cell_mi);
    Mv const mv = motion[(cell * refs_per_frame) + static_cast<size_t>(ref)];
    if (mv.row <= mv_low || mv.row >= mv_upp || mv.col <= mv_low || mv.col >= mv_upp) {
        return std::nullopt;
    }
    return mv;
}

StoredDecisionMaps::StoredDecisionMaps(std::vector<PictureMap> pictures)
    : pictures_(std::move(pictures)) {
    std::ranges::stable_sort(pictures_, {}, &PictureMap::display_order);
}

DecisionMap const* StoredDecisionMaps::map(int64_t display_order) const {
    auto const it =
        std::ranges::lower_bound(pictures_, display_order, {}, &PictureMap::display_order);
    return it == pictures_.end() || it->display_order != display_order ? nullptr : &it->map;
}

DecisionAnswer to_answer(SuperblockPrior prior) {
    DecisionAnswer out;
    out.candidates.push_back(prior.lambda_scale_q4);
    return out;
}

DecisionAnswer to_answer(PartitionCandidates const& candidates) {
    return answer_of<PartitionType>(candidates);
}

DecisionAnswer to_answer(LumaModeCandidates const& candidates) {
    DecisionAnswer out = hints_of(candidates);
    for (LumaMode const luma : candidates.items) {
        if (is_valid(luma)) {
            out.candidates.push_back(luma_candidate_index(luma));
        }
    }
    return out;
}

DecisionAnswer to_answer(ChromaModeCandidates const& candidates) {
    return answer_of<UvPredictionMode>(candidates);
}

DecisionAnswer to_answer(MrlCandidates const& candidates) {
    return answer_of<uint8_t>(candidates);
}

DecisionAnswer to_answer(CflCandidates const& candidates) {
    DecisionAnswer out = hints_of(candidates);
    out.candidates.resize((cfl_choice_count + 7) / 8);
    for (CflChoice const choice : candidates.items) {
        if (is_valid(choice)) {
            size_t const index = cfl_choice_index(choice);
            out.candidates[index / 8] =
                static_cast<uint8_t>(out.candidates[index / 8] | (1U << (index % 8)));
        }
    }
    return out;
}

CflCandidates cfl_choices_of(DecisionAnswer const& answer) {
    CflCandidates out;
    copy_hints(answer, out);
    for (size_t index = 0; index < cfl_choice_count && index / 8 < answer.candidates.size();
         ++index) {
        CflChoice const choice = cfl_choice_of_index(index);
        if ((answer.candidates[index / 8] & (1U << (index % 8))) != 0 && is_valid(choice)) {
            out.items.push_back(choice);
        }
    }
    return out;
}

DecisionAnswer to_answer(TxPartitionCandidates const& candidates) {
    return answer_of<TxPartition>(candidates);
}

DecisionAnswer to_answer(IstCandidates const& candidates) {
    DecisionAnswer out = hints_of(candidates);
    for (IstChoice const choice : candidates.items) {
        if (is_valid(choice)) {
            out.candidates.push_back(static_cast<uint8_t>(ist_choice_index(choice)));
        }
    }
    return out;
}

DecisionAnswer to_answer(TxTypeCandidates const& candidates) {
    return answer_of<TxType>(candidates);
}

DecisionAnswer to_answer(InterReferenceCandidates const& candidates) {
    return answer_of<uint8_t>(candidates);
}

DecisionAnswer to_answer(MotionCentres const& centres) {
    DecisionAnswer out;
    for (Mv const mv : centres) {
        for (int32_t const v : {mv.row, mv.col}) {
            // Whole samples, rounded to the nearest and half away from zero, as the search
            // uses a centre.
            int32_t const rounded = v >= 0 ? (v / 8) + static_cast<int32_t>(v % 8 >= 4)
                                           : -((-(v / 8)) + static_cast<int32_t>(-(v % 8) >= 4));
            auto const whole = static_cast<uint16_t>(
                static_cast<int16_t>(std::clamp<int32_t>(rounded, INT16_MIN, INT16_MAX))
            );
            out.candidates.push_back(static_cast<uint8_t>(whole));
            out.candidates.push_back(static_cast<uint8_t>(whole >> 8U));
        }
    }
    return out;
}

DecisionAnswer to_answer(CompoundCandidates const& candidates) {
    DecisionAnswer out = hints_of(candidates);
    for (CompoundPair const pair : candidates.items) {
        out.candidates.push_back(static_cast<uint8_t>((pair.first * refs_per_frame) + pair.second));
    }
    return out;
}

CompoundCandidates compound_references_of(DecisionAnswer const& answer) {
    CompoundCandidates out;
    copy_hints(answer, out);
    for (uint8_t const value : answer.candidates) {
        if (value < refs_per_frame * refs_per_frame && out.items.size() < max_compound_pairs) {
            out.items.push_back({
                .first = static_cast<uint8_t>(value / refs_per_frame),
                .second = static_cast<uint8_t>(value % refs_per_frame),
            });
        }
    }
    return out;
}

MotionCentres motion_centres_of(DecisionAnswer const& answer) {
    MotionCentres out;
    std::span<uint8_t const> const bytes = answer.candidates;
    for (size_t i = 0; i + 4 <= bytes.size() && out.size() < max_motion_centres; i += 4) {
        auto const component = [&](size_t at) {
            auto const raw = static_cast<uint16_t>(bytes[at] + (bytes[at + 1] * 256U));
            return static_cast<int32_t>(static_cast<int16_t>(raw)) * 8;
        };
        out.push_back({.row = component(i), .col = component(i + 2)});
    }
    return out;
}

Reproducibility MapPolicy::reproducibility() const {
    return maps_ == Reproducibility::Reproducible
                   && fallback_->reproducibility() == Reproducibility::Reproducible
               ? Reproducibility::Reproducible
               : Reproducibility::NonReproducible;
}

SuperblockPrior MapPolicy::superblock(SuperblockFeatures const& features) const {
    if (DecisionMap const* const map = usable_map(features.picture)) {
        DecisionAnswer const* const exact =
            map->find(block_key(DecisionKind::Superblock, features.rect));
        if (exact != nullptr && !exact->candidates.empty() && exact->candidates[0] != 0) {
            return {.lambda_scale_q4 = exact->candidates[0]};
        }
        SuperblockCell const* const cell = map->superblock(features.sb_row, features.sb_col);
        if (cell != nullptr && cell->lambda_scale_q4 != no_entry && cell->lambda_scale_q4 != 0) {
            return {.lambda_scale_q4 = cell->lambda_scale_q4};
        }
    }
    return fallback_->superblock(features);
}

PartitionCandidates MapPolicy::partitions(PartitionFeatures const& features) const {
    DecisionMap const* const map = usable_map(features.block.picture);
    if (map == nullptr) {
        return fallback_->partitions(features);
    }
    BlockRect const& rect = features.block.rect;
    if (DecisionAnswer const* const exact = map->find(block_key(DecisionKind::Partition, rect))) {
        PartitionCandidates out;
        copy_hints(*exact, out);
        for (uint8_t const value : exact->candidates) {
            if (value < partition_type_count
                && out.items.size() < std::inplace_vector<nyav2::PartitionType, 10>::capacity()) {
                out.items.push_back(static_cast<PartitionType>(value));
            }
        }
        return out;
    }
    PartitionCandidates out = fallback_->partitions(features);
    DecisionCell const* const cell = map->cell(rect.mi_row, rect.mi_col);
    if (cell == nullptr || cell->block_log2 == no_entry || cell->block_log2 > 7) {
        return out;
    }
    int const preferred = static_cast<int>(1U << unsigned{cell->block_log2});
    bool const larger = std::max(block_width(rect.size), block_height(rect.size)) > preferred;
    if (!larger && features.legal.contains(PartitionType::None)) {
        out.items = {PartitionType::None};
        return out;
    }
    if (larger && out.items.size() > 1) {
        std::erase(out.items, PartitionType::None);
    }
    return out;
}

bool MapPolicy::stop_after_none(
    PartitionFeatures const& features,
    PartitionNoneResult const& none
) const {
    // A recorded answer ends where the recorded search stopped.
    DecisionMap const* const map = usable_map(features.block.picture);
    if (map != nullptr
        && map->find(block_key(DecisionKind::Partition, features.block.rect)) != nullptr) {
        return false;
    }
    return fallback_->stop_after_none(features, none);
}

bool MapPolicy::try_partition(
    PartitionFeatures const& features,
    PartitionProgress const& progress,
    PartitionType next
) const {
    // A recorded answer lists what the recorded search tried.
    DecisionMap const* const map = usable_map(features.block.picture);
    if (map != nullptr
        && map->find(block_key(DecisionKind::Partition, features.block.rect)) != nullptr) {
        return true;
    }
    return fallback_->try_partition(features, progress, next);
}

LumaModeCandidates MapPolicy::luma_modes(LumaModeFeatures const& features) const {
    DecisionMap const* const map = usable_map(features.block.picture);
    if (map == nullptr) {
        return fallback_->luma_modes(features);
    }
    BlockRect const& rect = features.block.rect;
    if (DecisionAnswer const* const exact = map->find(block_key(DecisionKind::LumaMode, rect))) {
        LumaModeCandidates out;
        copy_hints(*exact, out);
        for (uint8_t const value : exact->candidates) {
            if (value < luma_joint_mode_count) {
                out.items.push_back(luma_mode_of_joint(value));
            } else if (features.dip_allowed && value < luma_candidate_count) {
                out.items.push_back(
                    {.dip = static_cast<uint8_t>(value - luma_joint_mode_count + 1)}
                );
            }
        }
        return out;
    }
    if (DecisionCell const* const cell = map->cell(rect.mi_row, rect.mi_col)) {
        LumaModeCandidates out;
        for (uint8_t const value : cell->luma_modes) {
            if (value < luma_joint_mode_count) {
                out.items.push_back(luma_mode_of_joint(value));
            } else if (features.dip_allowed && value < luma_candidate_count) {
                out.items.push_back(
                    {.dip = static_cast<uint8_t>(value - luma_joint_mode_count + 1)}
                );
            }
        }
        if (!out.items.empty()) {
            return out;
        }
    }
    return fallback_->luma_modes(features);
}

ChromaModeCandidates MapPolicy::chroma_modes(ChromaModeFeatures const& features) const {
    DecisionMap const* const map = usable_map(features.block.picture);
    if (map != nullptr) {
        if (DecisionAnswer const* const exact = map->find(block_key(
                DecisionKind::ChromaMode,
                features.block.rect,
                static_cast<uint16_t>(features.block.separate_chroma)
            ))) {
            ChromaModeCandidates out;
            copy_hints(*exact, out);
            for (uint8_t const value : exact->candidates) {
                if (value < uv_intra_mode_count && out.items.size() < chroma_candidate_capacity) {
                    out.items.push_back(static_cast<UvPredictionMode>(value));
                }
            }
            return out;
        }
    }
    return fallback_->chroma_modes(features);
}

CflCandidates MapPolicy::cfl_choices(CflFeatures const& features) const {
    DecisionMap const* const map = usable_map(features.block.picture);
    if (map != nullptr) {
        if (DecisionAnswer const* const exact = map->find(block_key(
                DecisionKind::Cfl,
                features.block.rect,
                static_cast<uint16_t>(features.block.separate_chroma)
            ))) {
            return cfl_choices_of(*exact);
        }
    }
    return fallback_->cfl_choices(features);
}

MrlCandidates MapPolicy::mrl_lines(MrlFeatures const& features) const {
    DecisionMap const* const map = usable_map(features.block.picture);
    if (map != nullptr) {
        if (DecisionAnswer const* const exact =
                map->find(block_key(DecisionKind::Mrl, features.block.rect))) {
            MrlCandidates out;
            copy_hints(*exact, out);
            for (uint8_t const value : exact->candidates) {
                if (value < mrl_line_count && out.items.size() < mrl_line_count) {
                    out.items.push_back(value);
                }
            }
            return out;
        }
    }
    return fallback_->mrl_lines(features);
}

TxPartitionCandidates MapPolicy::tx_partitions(TxPartitionFeatures const& features) const {
    DecisionMap const* const map = usable_map(features.block.picture);
    if (map != nullptr) {
        DecisionKey const key = block_key(
            DecisionKind::TxPartition,
            features.block.rect,
            tx_partition_sub(features.luma, features.is_inter)
        );
        if (DecisionAnswer const* const exact = map->find(key)) {
            TxPartitionCandidates out;
            copy_hints(*exact, out);
            for (uint8_t const value : exact->candidates) {
                if (value < tx_partition_count
                    && out.items.size() < std::inplace_vector<nyav2::TxPartition, 8>::capacity()) {
                    out.items.push_back(static_cast<TxPartition>(value));
                }
            }
            return out;
        }
    }
    return fallback_->tx_partitions(features);
}

IstCandidates MapPolicy::ist_choices(TxTypeFeatures const& features) const {
    DecisionMap const* const map = usable_map(features.block.picture);
    if (map != nullptr) {
        DecisionKey const key = block_key(
            DecisionKind::Ist,
            features.block.rect,
            tx_type_sub(features.luma, features.partition, features.index, features.is_inter)
        );
        if (DecisionAnswer const* const exact = map->find(key)) {
            IstCandidates out;
            copy_hints(*exact, out);
            for (uint8_t const value : exact->candidates) {
                if (value < ist_choice_count && out.items.size() < ist_choice_count) {
                    out.items.push_back(ist_choice_of_index(value));
                }
            }
            return out;
        }
    }
    return fallback_->ist_choices(features);
}

TxTypeCandidates MapPolicy::tx_types(TxTypeFeatures const& features) const {
    DecisionMap const* const map = usable_map(features.block.picture);
    if (map == nullptr) {
        return fallback_->tx_types(features);
    }
    BlockRect const& rect = features.block.rect;
    DecisionKey const key = block_key(
        DecisionKind::TxType,
        rect,
        tx_type_sub(features.luma, features.partition, features.index, features.is_inter)
    );
    auto const add = [](TxTypeCandidates& out, uint8_t value) {
        if (value < tx_type_count
            && out.items.size() < std::inplace_vector<nyav2::TxType, 16>::capacity()) {
            out.items.push_back(static_cast<TxType>(value));
        }
    };
    if (DecisionAnswer const* const exact = map->find(key)) {
        TxTypeCandidates out;
        copy_hints(*exact, out);
        for (uint8_t const value : exact->candidates) {
            add(out, value);
        }
        return out;
    }
    if (DecisionCell const* const cell =
            map->cell(rect.mi_row + features.row4, rect.mi_col + features.col4)) {
        TxTypeCandidates out;
        for (uint8_t const value : cell->tx_types) {
            if (value < tx_type_count && (features.legal & (1U << value)) != 0) {
                add(out, value);
            }
        }
        if (!out.items.empty()) {
            return out;
        }
    }
    return fallback_->tx_types(features);
}

InterReferenceCandidates MapPolicy::inter_references(InterFeatures const& features) const {
    DecisionMap const* const map = usable_map(features.block.picture);
    if (map != nullptr) {
        if (DecisionAnswer const* const exact =
                map->find(block_key(DecisionKind::InterReference, features.block.rect))) {
            InterReferenceCandidates out;
            copy_hints(*exact, out);
            for (uint8_t const value : exact->candidates) {
                if (value < refs_per_frame && out.items.size() < refs_per_frame) {
                    out.items.push_back(value);
                }
            }
            return out;
        }
    }
    return fallback_->inter_references(features);
}

CompoundCandidates MapPolicy::compound_references(CompoundFeatures const& features) const {
    DecisionMap const* const map = usable_map(features.block.picture);
    if (map != nullptr) {
        if (DecisionAnswer const* const exact =
                map->find(block_key(DecisionKind::CompoundReference, features.block.rect))) {
            return compound_references_of(*exact);
        }
    }
    return fallback_->compound_references(features);
}

MotionCentres MapPolicy::motion_centres(MotionFeatures const& features) const {
    DecisionMap const* const map = usable_map(features.block.picture);
    if (map == nullptr) {
        return fallback_->motion_centres(features);
    }
    BlockRect const& rect = features.block.rect;
    if (DecisionAnswer const* const exact =
            map->find(block_key(DecisionKind::MotionCentre, rect, features.reference.ref))) {
        return motion_centres_of(*exact);
    }
    // The motion field's vector for the block's first cell ahead of the fallback's.
    MotionCentres out = fallback_->motion_centres(features);
    if (std::optional<Mv> const mv =
            map->motion_at(rect.mi_row, rect.mi_col, features.reference.ref)) {
        if (std::ranges::find(out, *mv) == out.end()) {
            if (out.size() == max_motion_centres) {
                out.pop_back();
            }
            out.insert(out.begin(), *mv);
        }
    }
    return out;
}

namespace {

void put_u8(std::vector<uint8_t>& out, uint8_t value) {
    out.push_back(value);
}

void put_u16(std::vector<uint8_t>& out, uint16_t value) {
    out.push_back(static_cast<uint8_t>(value));
    out.push_back(static_cast<uint8_t>(value >> 8U));
}

void put_u32(std::vector<uint8_t>& out, uint32_t value) {
    for (unsigned shift = 0; shift < 32; shift += 8) {
        out.push_back(static_cast<uint8_t>(value >> shift));
    }
}

void put_u64(std::vector<uint8_t>& out, uint64_t value) {
    for (unsigned shift = 0; shift < 64; shift += 8) {
        out.push_back(static_cast<uint8_t>(value >> shift));
    }
}

class Reader {
  public:
    explicit Reader(std::span<uint8_t const> bytes)
        : bytes_(bytes) {}

    [[nodiscard]] bool done() const {
        return bytes_.empty();
    }

    [[nodiscard]] bool failed() const {
        return failed_;
    }

    [[nodiscard]] uint64_t get(int bytes) {
        if (failed_ || bytes_.size() < static_cast<size_t>(bytes)) {
            failed_ = true;
            return 0;
        }
        uint64_t value = 0;
        for (int i = 0; i < bytes; ++i) {
            value |= uint64_t{bytes_[static_cast<size_t>(i)]} << (8U * static_cast<unsigned>(i));
        }
        bytes_ = bytes_.subspan(static_cast<size_t>(bytes));
        return value;
    }

  private:
    std::span<uint8_t const> bytes_;
    bool failed_ = false;
};

} // namespace

std::vector<uint8_t> decision_map_file_header() {
    return {file_magic.begin(), file_magic.end()};
}

void append_picture_map(std::vector<uint8_t>& out, PictureMap const& picture) {
    DecisionMap const& map = picture.map;
    put_u64(out, static_cast<uint64_t>(picture.display_order));
    put_u32(out, static_cast<uint32_t>(map.mi_rows));
    put_u32(out, static_cast<uint32_t>(map.mi_cols));
    put_u32(out, static_cast<uint32_t>(map.superblock_mi));
    put_u32(out, static_cast<uint32_t>(map.cells.size()));
    for (DecisionCell const& cell : map.cells) {
        put_u8(out, cell.block_log2);
        for (uint8_t const mode : cell.luma_modes) {
            put_u8(out, mode);
        }
        for (uint8_t const type : cell.tx_types) {
            put_u8(out, type);
        }
    }
    put_u32(out, static_cast<uint32_t>(map.superblocks.size()));
    for (SuperblockCell const& cell : map.superblocks) {
        put_u8(out, cell.lambda_scale_q4);
        put_u8(out, static_cast<uint8_t>(cell.qindex_offset));
    }
    put_u32(out, static_cast<uint32_t>(map.motion.size()));
    for (Mv const& mv : map.motion) {
        put_u32(out, static_cast<uint32_t>(mv.row));
        put_u32(out, static_cast<uint32_t>(mv.col));
    }
    put_u32(out, static_cast<uint32_t>(map.entries.size()));
    for (DecisionEntry const& entry : map.entries) {
        put_u8(out, static_cast<uint8_t>(entry.key.kind));
        put_u8(out, static_cast<uint8_t>(entry.key.size));
        put_u16(out, entry.key.mi_row);
        put_u16(out, entry.key.mi_col);
        put_u16(out, entry.key.sub);
        put_u8(out, entry.answer.exact_count);
        put_u8(out, entry.answer.refine_count);
        put_u8(out, static_cast<uint8_t>(entry.answer.early_exit));
        put_u8(out, entry.answer.exact_margin);
        put_u8(out, entry.answer.refine_margin);
        put_u8(out, static_cast<uint8_t>(entry.answer.candidates.size()));
        for (uint8_t const value : entry.answer.candidates) {
            put_u8(out, value);
        }
    }
}

std::expected<std::vector<PictureMap>, std::string> parse_decision_maps(
    std::span<uint8_t const> bytes
) {
    if (bytes.size() < file_magic.size()
        || !std::ranges::equal(bytes.first(file_magic.size()), file_magic)) {
        return std::unexpected("not a decision map file (no SVTDMAP2 header)");
    }
    Reader in(bytes.subspan(file_magic.size()));
    std::vector<PictureMap> pictures;
    constexpr int64_t max_mi = 1U << 15U;
    while (!in.done()) {
        PictureMap picture;
        DecisionMap& map = picture.map;
        picture.display_order = static_cast<int64_t>(in.get(8));
        map.mi_rows = static_cast<int>(in.get(4));
        map.mi_cols = static_cast<int>(in.get(4));
        map.superblock_mi = static_cast<int>(in.get(4));
        if (in.failed() || map.mi_rows <= 0 || map.mi_cols <= 0 || map.mi_rows > max_mi
            || map.mi_cols > max_mi || map.superblock_mi < 0 || map.superblock_mi > 64) {
            return std::unexpected("decision map: bad picture size");
        }
        uint64_t const cells = in.get(4);
        if (cells != 0
            && cells
                   != static_cast<uint64_t>(map.cell_rows())
                          * static_cast<uint64_t>(map.cell_cols())) {
            return std::unexpected("decision map: the cell grid does not match the picture size");
        }
        map.cells.resize(cells);
        for (DecisionCell& cell : map.cells) {
            cell.block_log2 = static_cast<uint8_t>(in.get(1));
            for (uint8_t& mode : cell.luma_modes) {
                mode = static_cast<uint8_t>(in.get(1));
            }
            for (uint8_t& type : cell.tx_types) {
                type = static_cast<uint8_t>(in.get(1));
            }
        }
        uint64_t const superblocks = in.get(4);
        if (superblocks != 0
            && superblocks
                   != static_cast<uint64_t>(map.sb_rows()) * static_cast<uint64_t>(map.sb_cols())) {
            return std::unexpected(
                "decision map: the superblock grid does not match the picture size"
            );
        }
        map.superblocks.resize(superblocks);
        for (SuperblockCell& cell : map.superblocks) {
            cell.lambda_scale_q4 = static_cast<uint8_t>(in.get(1));
            cell.qindex_offset = static_cast<int8_t>(static_cast<uint8_t>(in.get(1)));
        }
        uint64_t const motion = in.get(4);
        if (motion != 0 && motion != cells * refs_per_frame) {
            return std::unexpected("decision map: the motion field does not match the cell grid");
        }
        map.motion.resize(motion);
        for (Mv& mv : map.motion) {
            mv.row = static_cast<int32_t>(static_cast<uint32_t>(in.get(4)));
            mv.col = static_cast<int32_t>(static_cast<uint32_t>(in.get(4)));
        }
        uint64_t const entries = in.get(4);
        if (in.failed() || entries > (uint64_t{1} << 28U)) {
            return std::unexpected("decision map: truncated file");
        }
        map.entries.reserve(entries);
        for (uint64_t i = 0; i < entries && !in.failed(); ++i) {
            DecisionEntry entry;
            auto const kind = in.get(1);
            auto const size = in.get(1);
            entry.key.mi_row = static_cast<uint16_t>(in.get(2));
            entry.key.mi_col = static_cast<uint16_t>(in.get(2));
            entry.key.sub = static_cast<uint16_t>(in.get(2));
            entry.answer.exact_count = static_cast<uint8_t>(in.get(1));
            entry.answer.refine_count = static_cast<uint8_t>(in.get(1));
            auto const early_exit = in.get(1);
            entry.answer.exact_margin = static_cast<uint8_t>(in.get(1));
            entry.answer.refine_margin = static_cast<uint8_t>(in.get(1));
            auto const count = in.get(1);
            if (kind >= decision_kind_count || size >= block_size_count || early_exit > 1
                || count > luma_candidate_count) {
                return std::unexpected("decision map: bad entry");
            }
            entry.key.kind = static_cast<DecisionKind>(kind);
            entry.key.size = static_cast<BlockSize>(size);
            entry.answer.early_exit = static_cast<EarlyExit>(early_exit);
            for (uint64_t j = 0; j < count; ++j) {
                entry.answer.candidates.push_back(static_cast<uint8_t>(in.get(1)));
            }
            map.entries.push_back(entry);
        }
        if (in.failed()) {
            return std::unexpected("decision map: truncated file");
        }
        std::ranges::stable_sort(map.entries, {}, &DecisionEntry::key);
        auto const duplicates = std::ranges::unique(map.entries, {}, &DecisionEntry::key);
        map.entries.erase(duplicates.begin(), duplicates.end());
        pictures.push_back(std::move(picture));
    }
    return pictures;
}

} // namespace nyav2
