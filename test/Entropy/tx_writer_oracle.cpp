#include "Common/block_size.hpp"
#include "Common/prediction_mode.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/range_encoder.hpp"
#include "Entropy/tx_writer.hpp"
#include "Transform/secondary_block.hpp"
#include "check.hpp"

#include <elf.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <print>
#include <random>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

extern "C" {
#include "av2/common/av2_common_int.h"
#include "av2/common/blockd.h"
#include "av2/common/common_data.h"
#include "av2/common/entropymode.h"
#include "av2/common/pred_common.h"
#include "av2/decoder/decodemv.h"
#include "avm/internal/avm_codec_internal.h"
#include "avm_dsp/bitreader.h"
#include "avm_dsp/bitwriter.h"
#include "config/av2_rtcd.h"
#include "config/avm_dsp_rtcd.h"

// av2/encoder/bitstream.h, which cannot be included next to the decoder headers.
void av2_write_sec_tx_type(
    AV2_COMMON const* cm,
    MACROBLOCKD const* xd,
    TX_TYPE tx_type,
    TX_SIZE tx_size,
    uint16_t eob,
    avm_writer* w
);
void av2_write_tx_type(
    AV2_COMMON const* cm,
    MACROBLOCKD const* xd,
    TX_TYPE tx_type,
    TX_SIZE tx_size,
    avm_writer* w,
    int plane,
    int eob,
    int dc_skip
);
void av2_write_cctx_type(
    AV2_COMMON const* cm,
    MACROBLOCKD const* xd,
    CctxType cctx_type,
    TX_SIZE tx_size,
    avm_writer* w
);
// av2/decoder/decodeframe.h; only its address is taken (see `AvmPartitionFunctions`).
void av2_read_frame_size(
    struct avm_read_bit_buffer* rb,
    int num_bits_width,
    int num_bits_height,
    int* width,
    int* height
);
}

namespace {

using nyav2::BlockSize;
using nyav2::BlockTxSyntax;
using nyav2::CctxContext;
using nyav2::FrameContext;
using nyav2::PredictionMode;
using nyav2::TxPartition;
using nyav2::TxSet;
using nyav2::TxSize;
using nyav2::TxType;
using nyav2::TxTypeContext;
using nyav2::TxTypeSyntax;

// FRAME_CONTEXT holds the same CDFs at the same offsets (frame_context_oracle checks each),
// followed by `initialized`.
static_assert(
    offsetof(FRAME_CONTEXT, cctx_type_cdf) + sizeof(FRAME_CONTEXT::cctx_type_cdf)
    == sizeof(FrameContext)
);
static_assert(nyav2::to_index(PredictionMode::Paeth) == PAETH_PRED);
static_assert(nyav2::tx_partition_count == TX_PARTITION_TYPE_NUM + 1);
static_assert(nyav2::cctx_type_count == CCTX_TYPES);

// ---------------------------------------------------------------------------------------------
// AVM's tx partition writer and reader are static (bitstream.c write_tx_partition, decodeframe.c
// read_tx_partition). The linker copies each object's .text section whole, so a static function
// sits at the same distance from a global function of its object as in the object file. The
// test reads the symbol tables of the objects in libavm.a to find that distance, and checks the
// code at the computed address against the object's bytes.

std::vector<uint8_t> read_file(char const* path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// The member `name` of a GNU ar archive.
std::span<uint8_t const> archive_member(std::span<uint8_t const> archive, std::string_view name) {
    constexpr std::string_view magic = "!<arch>\n";
    constexpr size_t header_size = 60;
    if (archive.size() < magic.size()
        || std::memcmp(archive.data(), magic.data(), magic.size()) != 0) {
        return {};
    }
    std::string_view long_names;
    size_t pos = magic.size();
    while (pos + header_size <= archive.size()) {
        std::string_view const header{
            reinterpret_cast<char const*>(archive.data() + pos),
            header_size
        };
        size_t const size = std::strtoul(std::string(header.substr(48, 10)).c_str(), nullptr, 10);
        if (pos + header_size + size > archive.size()) {
            return {};
        }
        std::span<uint8_t const> const body = archive.subspan(pos + header_size, size);
        std::string_view const id = header.substr(0, 16);
        std::string_view member;
        if (id.starts_with("//")) {
            long_names = {reinterpret_cast<char const*>(body.data()), body.size()};
        } else if (id.size() > 1 && id[0] == '/' && id[1] >= '0' && id[1] <= '9') {
            size_t const offset = std::strtoul(std::string(id.substr(1)).c_str(), nullptr, 10);
            member = long_names.substr(std::min(offset, long_names.size()));
            member = member.substr(0, member.find('/'));
        } else {
            member = id.substr(0, id.find('/'));
        }
        if (member == name) {
            return body;
        }
        pos += header_size + size + (size & 1U);
    }
    return {};
}

template<typename T>
T read_struct(std::span<uint8_t const> bytes, size_t offset) {
    T value{};
    if (offset + sizeof(T) <= bytes.size()) {
        std::memcpy(&value, bytes.data() + offset, sizeof(T));
    }
    return value;
}

// One relocatable ELF64 object.
class ElfObject {
  public:
    explicit ElfObject(std::span<uint8_t const> bytes)
        : bytes_(bytes)
        , header_(read_struct<Elf64_Ehdr>(bytes, 0)) {}

    [[nodiscard]] bool valid() const {
        return bytes_.size() >= sizeof(Elf64_Ehdr)
               && std::memcmp(header_.e_ident, ELFMAG, SELFMAG) == 0
               && header_.e_ident[EI_CLASS] == ELFCLASS64 && header_.e_type == ET_REL;
    }

    [[nodiscard]] Elf64_Shdr section(size_t index) const {
        return read_struct<Elf64_Shdr>(bytes_, header_.e_shoff + index * header_.e_shentsize);
    }

    [[nodiscard]] std::span<uint8_t const> section_bytes(size_t index) const {
        Elf64_Shdr const s = section(index);
        if (s.sh_offset + s.sh_size > bytes_.size()) {
            return {};
        }
        return bytes_.subspan(s.sh_offset, s.sh_size);
    }

    [[nodiscard]] std::optional<Elf64_Sym> symbol(std::string_view name) const {
        for (size_t i = 0; i < header_.e_shnum; ++i) {
            Elf64_Shdr const s = section(i);
            if (s.sh_type != SHT_SYMTAB) {
                continue;
            }
            std::span<uint8_t const> const table = section_bytes(i);
            std::span<uint8_t const> const names = section_bytes(s.sh_link);
            for (size_t off = 0; off + sizeof(Elf64_Sym) <= table.size();
                 off += sizeof(Elf64_Sym)) {
                auto const sym = read_struct<Elf64_Sym>(table, off);
                if (sym.st_name >= names.size()) {
                    continue;
                }
                std::string_view const sym_name{
                    reinterpret_cast<char const*>(names.data() + sym.st_name)
                };
                if (sym_name == name && ELF64_ST_TYPE(sym.st_info) == STT_FUNC
                    && sym.st_shndx != SHN_UNDEF) {
                    return sym;
                }
            }
        }
        return std::nullopt;
    }

    // Byte ranges of section `text` the linker may rewrite: each relocation, with room for the
    // instruction bytes a relaxation changes in front of it.
    [[nodiscard]] std::vector<std::pair<uint64_t, uint64_t>> patched_ranges(size_t text) const {
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        for (size_t i = 0; i < header_.e_shnum; ++i) {
            Elf64_Shdr const s = section(i);
            if (s.sh_type != SHT_RELA || s.sh_info != text) {
                continue;
            }
            std::span<uint8_t const> const table = section_bytes(i);
            for (size_t off = 0; off + sizeof(Elf64_Rela) <= table.size();
                 off += sizeof(Elf64_Rela)) {
                auto const rela = read_struct<Elf64_Rela>(table, off);
                uint64_t const begin = rela.r_offset >= 3 ? rela.r_offset - 3 : 0;
                ranges.emplace_back(begin, rela.r_offset + 8);
            }
        }
        return ranges;
    }

  private:
    std::span<uint8_t const> bytes_;
    Elf64_Ehdr header_;
};

// True when the code at `address` is the object's code of `sym`, outside the patched ranges.
bool same_code(ElfObject const& object, Elf64_Sym const& sym, uintptr_t address) {
    std::span<uint8_t const> const text = object.section_bytes(sym.st_shndx);
    if (sym.st_value + sym.st_size > text.size() || sym.st_size == 0) {
        return false;
    }
    auto const patched = object.patched_ranges(sym.st_shndx);
    auto const* code = reinterpret_cast<uint8_t const*>(address);
    for (uint64_t i = 0; i < sym.st_size; ++i) {
        uint64_t const at = sym.st_value + i;
        bool const skip = std::ranges::any_of(patched, [at](auto const& r) {
            return at >= r.first && at < r.second;
        });
        if (!skip && code[i] != text[at]) {
            return false;
        }
    }
    return true;
}

// The address of static function `local` of archive member `member`, from the address of
// global function `global` of the same member; 0 when the layout does not check out.
uintptr_t locate_static_function(
    std::span<uint8_t const> archive,
    std::string_view member,
    std::string_view local,
    std::string_view global,
    uintptr_t global_address
) {
    ElfObject const object{archive_member(archive, member)};
    if (!object.valid()) {
        return 0;
    }
    auto const l = object.symbol(local);
    auto const g = object.symbol(global);
    if (!l || !g || l->st_shndx != g->st_shndx || !same_code(object, *g, global_address)) {
        return 0;
    }
    uintptr_t const address = global_address - g->st_value + l->st_value;
    return same_code(object, *l, address) ? address : 0;
}

using AvmWriteTxPartition =
    void (*)(MACROBLOCKD*, MB_MODE_INFO const*, TX_SIZE, int, int, avm_writer*);
using AvmReadTxPartition = TX_SIZE (*)(MACROBLOCKD*, MB_MODE_INFO*, TX_SIZE, int, int, avm_reader*);

struct AvmPartitionFunctions {
    AvmWriteTxPartition write = nullptr;
    AvmReadTxPartition read = nullptr;
};

AvmPartitionFunctions find_partition_functions() {
    std::vector<uint8_t> const archive = read_file(NY_AVM_DIR "/build/libavm.a");
    uintptr_t const write = locate_static_function(
        archive,
        "bitstream.c.o",
        "write_tx_partition",
        "av2_write_tx_type",
        reinterpret_cast<uintptr_t>(&av2_write_tx_type)
    );
    uintptr_t const read = locate_static_function(
        archive,
        "decodeframe.c.o",
        "read_tx_partition",
        "av2_read_frame_size",
        reinterpret_cast<uintptr_t>(&av2_read_frame_size)
    );
    return {
        .write = reinterpret_cast<AvmWriteTxPartition>(write),
        .read = reinterpret_cast<AvmReadTxPartition>(read),
    };
}

// ---------------------------------------------------------------------------------------------
// The AVM state one block at (0, 0) needs; the encoder and decoder calls share it.

struct Avm {
    AvmPartitionFunctions partition;
    std::unique_ptr<AV2_COMMON> cm = std::make_unique<AV2_COMMON>();
    std::unique_ptr<MACROBLOCKD> xd = std::make_unique<MACROBLOCKD>();
    std::unique_ptr<MB_MODE_INFO> mbmi = std::make_unique<MB_MODE_INFO>();
    MB_MODE_INFO* mbmi_ptr = mbmi.get();
    std::array<TX_TYPE, 1> tx_type_map{};
    static constexpr int cctx_stride = 32;
    std::array<::CctxType, cctx_stride * cctx_stride> cctx_type_map{};
    avm_internal_error_info error_info{};

    Avm() {
        xd->mi = &mbmi_ptr;
        xd->tx_type_map = tx_type_map.data();
        xd->tx_type_map_stride = 1;
        xd->cctx_type_map = cctx_type_map.data();
        xd->cctx_type_map_stride = cctx_stride;
        xd->tree_type = SHARED_PART;
        xd->is_chroma_ref = 1;
        xd->error_info = &error_info;
        for (auto& plane : xd->plane) {
            plane.subsampling_x = 1;
            plane.subsampling_y = 1;
        }
        xd->plane[0].subsampling_x = 0;
        xd->plane[0].subsampling_y = 0;
    }

    void set_block(BLOCK_SIZE bsize, bool is_inter, bool skip, bool fsc_mode, bool lossless) {
        mbmi->sb_type[0] = bsize;
        mbmi->sb_type[1] = bsize;
        mbmi->chroma_ref_info.bsize_base = bsize;
        mbmi->ref_frame[0] = static_cast<MV_REFERENCE_FRAME>(is_inter ? 0 : INTRA_FRAME);
        mbmi->skip_txfm[0] = skip ? 1 : 0;
        mbmi->fsc_mode[0] = fsc_mode ? 1 : 0;
        mbmi->segment_id = 0;
        xd->lossless[0] = lossless ? 1 : 0;
    }
};

// ---------------------------------------------------------------------------------------------
// Block transform size: spec read_block_tx_size.

void configure(Avm& avm, BlockTxSyntax const& b) {
    auto const bsize = static_cast<BLOCK_SIZE>(b.block_size);
    avm.cm->features.tx_mode = b.tx_mode_select ? TX_MODE_SELECT : TX_MODE_LARGEST;
    avm.cm->seq_params.reduced_tx_part_set = b.reduced_tx_part_set ? 1 : 0;
    avm.set_block(bsize, b.is_inter, b.skip, b.fsc_mode, b.lossless);
    std::ranges::fill(avm.mbmi->tx_partition_type, TX_PARTITION_NONE);
    avm.mbmi->tx_partition_type[0] = static_cast<TX_PARTITION_TYPE>(b.partition);
    avm.mbmi->tx_size =
        b.lossless_tx_size ? lossless_max_txsize_lookup[bsize] : static_cast<TX_SIZE>(TX_4X4);
}

// bitstream.c write_modes_b, from `xd->reduced_tx_part_set = ...` to the lossless_tx_size
// symbol.
void write_avm(Avm& avm, avm_writer& w, FRAME_CONTEXT& fc, BlockTxSyntax const& b) {
    configure(avm, b);
    MACROBLOCKD& xd = *avm.xd;
    MB_MODE_INFO const& mbmi = *avm.mbmi;
    xd.tile_ctx = &fc;
    xd.reduced_tx_part_set = avm.cm->seq_params.reduced_tx_part_set;
    BLOCK_SIZE const bsize = mbmi.sb_type[0];
    int const is_inter_tx = is_inter_block(&mbmi, xd.tree_type);
    int const skip_txfm = mbmi.skip_txfm[0];
    if (avm.cm->features.tx_mode == TX_MODE_SELECT && block_signals_txsize(bsize)
        && !(is_inter_tx && skip_txfm) && !xd.lossless[0]) {
        auto const max_tx_size = static_cast<TX_SIZE>(get_vartx_max_txsize(&xd, bsize, 0));
        if (is_inter_tx) {
            for (int idy = 0; idy < mi_size_high[bsize]; idy += tx_size_high_unit[max_tx_size]) {
                for (int idx = 0; idx < mi_size_wide[bsize];
                     idx += tx_size_wide_unit[max_tx_size]) {
                    avm.partition.write(&xd, &mbmi, max_tx_size, idy, idx, &w);
                }
            }
        } else {
            avm.partition.write(&xd, &mbmi, max_tx_size, 0, 0, &w);
        }
    }
    if (xd.lossless[0] && bsize > BLOCK_4X4 && (is_inter_tx || mbmi.fsc_mode[0]) && !skip_txfm) {
        avm_write_symbol(
            &w,
            mbmi.tx_size != TX_4X4,
            fc.lossless_tx_size_cdf[size_group_lookup[bsize]][is_inter_tx],
            2
        );
    }
}

struct AvmBlockTx {
    int partition = 0;
    TX_SIZE tx_size = TX_4X4;
};

// decodeframe.c parse_decode_block, from `xd->reduced_tx_part_set = ...`, with read_tx_size
// (inlined in AVM's build).
AvmBlockTx read_avm_block(Avm& avm, avm_reader& r, FRAME_CONTEXT& fc, BlockTxSyntax const& b) {
    configure(avm, b);
    MACROBLOCKD& xd = *avm.xd;
    MB_MODE_INFO& mbmi = *avm.mbmi;
    xd.tile_ctx = &fc;
    xd.reduced_tx_part_set = avm.cm->seq_params.reduced_tx_part_set;
    BLOCK_SIZE const bsize = mbmi.sb_type[0];
    TX_MODE const tx_mode = avm.cm->features.tx_mode;
    int const inter_block_tx = is_inter_block(&mbmi, xd.tree_type);
    int const skip_txfm = mbmi.skip_txfm[0];
    std::ranges::fill(mbmi.tx_partition_type, TX_PARTITION_NONE);
    mbmi.tx_size = TX_INVALID;
    if (tx_mode == TX_MODE_SELECT && block_signals_txsize(bsize) && !skip_txfm && inter_block_tx
        && !xd.lossless[0]) {
        TX_SIZE const max_tx_size = max_txsize_rect_lookup[bsize];
        for (int idy = 0; idy < mi_size_high[bsize]; idy += tx_size_high_unit[max_tx_size]) {
            for (int idx = 0; idx < mi_size_wide[bsize]; idx += tx_size_wide_unit[max_tx_size]) {
                avm.partition.read(&xd, &mbmi, max_tx_size, idy, idx, &r);
            }
        }
    } else if (xd.lossless[0]) {
        mbmi.tx_size = TX_4X4;
        if (bsize != BLOCK_4X4 && (inter_block_tx || mbmi.fsc_mode[0]) && !skip_txfm) {
            int const large = avm_read_symbol(
                &r,
                fc.lossless_tx_size_cdf[size_group_lookup[bsize]][inter_block_tx],
                2,
                nullptr
            );
            if (large != 0) {
                mbmi.tx_size = lossless_max_txsize_lookup[bsize];
            }
        }
    } else if (block_signals_txsize(bsize)) {
        if ((!inter_block_tx || !skip_txfm) && tx_mode == TX_MODE_SELECT) {
            mbmi.tx_size = avm.partition.read(&xd, &mbmi, max_txsize_rect_lookup[bsize], 0, 0, &r);
        } else {
            mbmi.tx_size = tx_size_from_tx_mode(bsize, tx_mode);
        }
    } else {
        mbmi.tx_size = max_txsize_rect_lookup[bsize];
    }
    return {.partition = mbmi.tx_partition_type[0], .tx_size = mbmi.tx_size};
}

// Every combination of block flags, partition and lossless_tx_size.
std::vector<BlockTxSyntax> all_block_syntax() {
    std::vector<BlockTxSyntax> all;
    for (size_t s = 0; s < nyav2::block_size_count; ++s) {
        for (int bits = 0; bits < (1 << 7); ++bits) {
            for (size_t p = 0; p < nyav2::tx_partition_count; ++p) {
                all.push_back({
                    .block_size = static_cast<BlockSize>(s),
                    .is_inter = (bits & 1) != 0,
                    .skip = (bits & 2) != 0,
                    .lossless = (bits & 4) != 0,
                    .fsc_mode = (bits & 8) != 0,
                    .tx_mode_select = (bits & 16) != 0,
                    .reduced_tx_part_set = (bits & 32) != 0,
                    .partition = static_cast<TxPartition>(p),
                    .lossless_tx_size = (bits & 64) != 0,
                });
            }
        }
    }
    return all;
}

// Writes every combination with AVM's writer and reads it back with AVM's reader: what AVM
// carries through the syntax, with the decisions the spec allows (set_tx_size never
// TX_INVALID, so the partition is one use_tx_partition accepts), is exactly what `is_codable`
// accepts. Our model adds: intra blocks never skip, forward skip coding is intra only, and with
// reduced_tx_part_set the partition is at most Vert (AVM's encoder search).
void check_block_codable(Avm& avm, std::vector<BlockTxSyntax> const& all) {
    auto fc = std::make_unique<FrameContext>();
    nyav2::init_coeff_cdfs(*fc, 0);
    nyav2::init_non_coeff_cdfs(*fc, false);
    auto write_fc = std::make_unique<FRAME_CONTEXT>();
    std::memcpy(write_fc.get(), fc.get(), sizeof(FrameContext));
    auto read_fc = std::make_unique<FRAME_CONTEXT>(*write_fc);

    std::vector<uint8_t> buffer(1 << 22);
    avm_writer w{};
    avm_start_encode(&w, buffer.data());
    w.allow_update_cdf = 1;
    for (BlockTxSyntax const& b : all) {
        write_avm(avm, w, *write_fc, b);
    }
    avm_stop_encode(&w);
    avm_reader r{};
    CHECK(avm_reader_init(&r, buffer.data(), w.pos) == 0);
    r.allow_update_cdf = 1;
    int codable = 0;
    for (BlockTxSyntax const& b : all) {
        AvmBlockTx const back = read_avm_block(avm, r, *read_fc, b);
        auto const bsize = static_cast<BLOCK_SIZE>(b.block_size);
        auto const p = static_cast<TX_PARTITION_TYPE>(b.partition);
        bool const model = !(b.skip && !b.is_inter) && !(b.fsc_mode && b.is_inter)
                           && !(b.reduced_tx_part_set && p > TX_PARTITION_VERT);
        bool const partition_ok = back.partition == p
                                  && (p == TX_PARTITION_NONE
                                      || use_tx_partition(p, bsize, max_txsize_rect_lookup[bsize]));
        bool const lossless_ok = (b.lossless && back.tx_size != TX_4X4) == b.lossless_tx_size;
        bool const avm_codable = model && partition_ok && lossless_ok;
        CHECK(nyav2::is_codable(b) == avm_codable);
        if (nyav2::is_codable(b) != avm_codable) {
            std::println(
                stderr,
                "bsize {} inter {} skip {} lossless {} fsc {} select {} reduced {} partition {} "
                "lossless_tx_size {}: ours {} avm {}",
                static_cast<int>(bsize),
                b.is_inter,
                b.skip,
                b.lossless,
                b.fsc_mode,
                b.tx_mode_select,
                b.reduced_tx_part_set,
                static_cast<int>(p),
                b.lossless_tx_size,
                nyav2::is_codable(b),
                avm_codable
            );
        }
        codable += static_cast<int>(avm_codable);
    }
    CHECK(codable > 0);
}

// The blocks of every partition of every transform size against get_tx_partition_sizes.
void check_partition_blocks(Avm& avm) {
    for (size_t s = 0; s < nyav2::tx_size_count; ++s) {
        auto const size = static_cast<TxSize>(s);
        for (size_t p = 0; p < nyav2::tx_partition_count; ++p) {
            auto const partition = static_cast<TxPartition>(p);
            TXB_POS_INFO pos{};
            std::array<TX_SIZE, MAX_TX_PARTITIONS> sub{};
            int const n = get_tx_partition_sizes(
                static_cast<TX_PARTITION_TYPE>(p),
                static_cast<TX_SIZE>(s),
                &pos,
                sub.data(),
                &avm.error_info
            );
            bool const fits =
                std::ranges::none_of(std::span{sub}.first(static_cast<size_t>(n)), [](TX_SIZE t) {
                    return t == TX_INVALID;
                });
            CHECK(nyav2::tx_partition_fits(partition, size) == fits);
            if (!fits) {
                continue;
            }
            auto const blocks = nyav2::tx_partition_blocks(partition, size);
            CHECK(blocks.count == n);
            for (int i = 0; i < std::min(n, blocks.count); ++i) {
                auto const& block = blocks.blocks[static_cast<size_t>(i)];
                CHECK(static_cast<TX_SIZE>(block.size) == sub[static_cast<size_t>(i)]);
                CHECK(block.row4 == pos.row_offset[i]);
                CHECK(block.col4 == pos.col_offset[i]);
            }
        }
    }
    // AVM's get_tx_size also maps 128x128 and 256x256 to TX_64X64, which no partition reaches
    // (spec find_tx_size: TX_INVALID).
    for (int w = 1; w <= 128; w *= 2) {
        for (int h = 1; h <= 128; h *= 2) {
            TX_SIZE const expected =
                std::max(w, h) <= 64 ? get_tx_size(w, h) : static_cast<TX_SIZE>(TX_INVALID);
            CHECK(static_cast<TX_SIZE>(nyav2::find_tx_size(w, h)) == expected);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Transform type: spec transform_type and get_tx_set.

struct TypeCase {
    TxTypeSyntax syntax;
    int eob = 1;
};

void configure(Avm& avm, TxTypeContext const& ctx) {
    avm.cm->features.reduced_tx_set_used = static_cast<uint8_t>(ctx.reduced_tx_set);
    avm.cm->seq_params.enable_ist = ctx.enable_intra_ist ? 1 : 0;
    avm.cm->seq_params.enable_inter_ist = ctx.enable_inter_ist ? 1 : 0;
    avm.set_block(BLOCK_64X64, ctx.is_inter, false, ctx.fsc_mode, ctx.lossless);
    avm.mbmi->mode = static_cast<PREDICTION_MODE>(
        ctx.is_inter ? static_cast<size_t>(DC_PRED) : nyav2::to_index(ctx.intra_mode)
    );
    avm.mbmi->txb_idx = 0;
    avm.mbmi->is_wide_angle[0][0] = 0;
}

// The kernel set AVM keeps in the transform type (read_secondary_tx_set).
int avm_kernel_set(TxTypeSyntax const& s) {
    if (s.sec_tx_type == 0 || s.context.is_inter) {
        return s.tx_type == TxType::AdstAdst ? static_cast<int>(IST_SET_SIZE) : 0;
    }
    return nyav2::stx_kernel_set(
        s.context.tx_size,
        s.tx_type,
        false,
        s.context.intra_mode,
        s.most_probable_stx_set
    );
}

TX_TYPE avm_packed_type(TxTypeSyntax const& s) {
    auto t = static_cast<TX_TYPE>(s.tx_type);
    if (s.sec_tx_type > 0) {
        t |= static_cast<TX_TYPE>(s.sec_tx_type << PRIMARY_TX_BITS);
        if (!s.context.is_inter) {
            t |= static_cast<TX_TYPE>(avm_kernel_set(s) << (PRIMARY_TX_BITS + SECONDARY_TX_BITS));
        }
    }
    return t;
}

// The condition AVM's coefficient writer and reader put around the secondary type syntax
// (encodetxb.c av2_write_coeffs_txb, decodetxb.c av2_read_coeffs_txb).
bool avm_sec_called(TxTypeContext const& ctx, int eob) {
    return ctx.is_inter ? eob > 3 && ctx.enable_inter_ist
                        : eob != 1 && ctx.enable_intra_ist && !ctx.fsc_mode;
}

void write_avm(Avm& avm, avm_writer& w, FRAME_CONTEXT& fc, TypeCase const& c) {
    TxTypeContext const& ctx = c.syntax.context;
    configure(avm, ctx);
    avm.xd->tile_ctx = &fc;
    TX_TYPE const t = avm_packed_type(c.syntax);
    auto const size = static_cast<TX_SIZE>(ctx.tx_size);
    int const dc_skip = c.eob == 1 && !ctx.is_inter ? 1 : 0;
    av2_write_tx_type(avm.cm.get(), avm.xd.get(), t, size, &w, 0, c.eob, dc_skip);
    if (avm_sec_called(ctx, c.eob)) {
        av2_write_sec_tx_type(
            avm.cm.get(),
            avm.xd.get(),
            t,
            size,
            static_cast<uint16_t>(c.eob),
            &w
        );
    }
}

void avm_read_check(Avm& avm, avm_reader& r, FRAME_CONTEXT& fc, TypeCase const& c) {
    TxTypeContext const& ctx = c.syntax.context;
    configure(avm, ctx);
    avm.xd->tile_ctx = &fc;
    auto const size = static_cast<TX_SIZE>(ctx.tx_size);
    int const dc_skip = c.eob == 1 && !ctx.is_inter ? 1 : 0;
    avm.tx_type_map[0] = TX_TYPES;
    av2_read_tx_type(avm.cm.get(), avm.xd.get(), 0, 0, size, &r, 0, c.eob, dc_skip);
    if (avm_sec_called(ctx, c.eob)) {
        auto eob = static_cast<uint16_t>(c.eob);
        av2_read_sec_tx_type(avm.cm.get(), avm.xd.get(), 0, 0, size, &eob, &r);
    }
    TX_TYPE const map = avm.tx_type_map[0];
    TX_TYPE const effective =
        av2_get_tx_type(avm.xd.get(), PLANE_TYPE_Y, 0, 0, size, ctx.reduced_tx_set);
    CHECK(get_primary_tx_type(effective) == static_cast<TX_TYPE>(c.syntax.tx_type));
    CHECK(get_secondary_tx_type(map) == c.syntax.sec_tx_type);
    if (c.syntax.sec_tx_type > 0 && !ctx.is_inter) {
        CHECK(get_secondary_tx_set(map) == avm_kernel_set(c.syntax));
    }
}

uint16_t type_bit(int t) {
    return static_cast<uint16_t>(1U << static_cast<unsigned>(t));
}

// The primary types AVM's reader (av2_read_tx_type, then av2_get_tx_type) can produce for a
// luma block, from AVM's inverse mapping tables.
uint16_t avm_tx_types(TxTypeContext const& ctx, int eob) {
    auto const size = static_cast<TX_SIZE>(ctx.tx_size);
    int const inter = ctx.is_inter ? 1 : 0;
    int const reduced = ctx.reduced_tx_set;
    if (ctx.fsc_mode && !ctx.is_inter) {
        return type_bit(IDTX);
    }
    if (ctx.lossless) {
        if (!ctx.is_inter) {
            return type_bit(DCT_DCT);
        }
        return size == TX_4X4 ? type_bit(DCT_DCT) | type_bit(IDTX) : type_bit(IDTX);
    }
    if (!ctx.is_inter && eob == 1) {
        return type_bit(DCT_DCT);
    }
    if (get_ext_tx_types(size, inter, reduced) <= 1 || (!ctx.is_inter && reduced == 2)) {
        return type_bit(DCT_DCT);
    }
    TxSetType const set = av2_get_ext_tx_set_type(size, inter, reduced);
    uint16_t mask = 0;
    if (set == EXT_TX_SET_LONG_SIDE_64 || set == EXT_TX_SET_LONG_SIDE_32) {
        for (bool const long_side_dct : {false, true}) {
            if (!long_side_dct && txsize_sqr_up_map[size] != TX_32X32) {
                continue;
            }
            for (int idx = 0; idx < 4; ++idx) {
                mask |= type_bit(get_txtype_from_idx_for_large_txfm(size, set, idx, long_side_dct));
            }
        }
    } else if (ctx.is_inter) {
        for (int idx = 0; idx < av2_num_ext_tx_set[set]; ++idx) {
            mask |= type_bit(av2_ext_tx_inv[set][idx]);
        }
    } else {
        int const n =
            reduced != 0 ? av2_num_reduced_tx_set[reduced - 1] : av2_num_ext_tx_set_intra[set];
        auto const mode = static_cast<int>(nyav2::to_index(ctx.intra_mode));
        for (int idx = 0; idx < n; ++idx) {
            mask |= type_bit(av2_tx_idx_to_type(idx, set, mode, av2_size_class[size]));
        }
    }
    return mask;
}

TxSetType avm_set_of(TxSet set) {
    switch (set) {
    case TxSet::DctOnly:
        return EXT_TX_SET_DCTONLY;
    case TxSet::Intra1:
    case TxSet::Intra2:
        return EXT_NEW_TX_SET;
    case TxSet::Inter1:
        return EXT_TX_SET_ALL16;
    case TxSet::Inter2:
        return EXT_TX_SET_DTT9_IDTX_1DDCT;
    case TxSet::DctIdtx:
        return EXT_TX_SET_DCT_IDTX;
    case TxSet::DctIdtxIddct:
        return EXT_TX_SET_DCT_IDTX_IDDCT;
    case TxSet::Wide64:
    case TxSet::High64:
        return EXT_TX_SET_LONG_SIDE_64;
    case TxSet::Wide32:
    case TxSet::High32:
        return EXT_TX_SET_LONG_SIDE_32;
    }
    return EXT_TX_SET_TYPES;
}

void check_tx_sets() {
    CHECK(
        INTER_TX_TYPE_INDEX_COUNT + INTER_TX_TYPE_OFFSET1_COUNT
        == av2_num_ext_tx_set[EXT_TX_SET_ALL16]
    );
    CHECK(
        INTER_TX_TYPE_INDEX_COUNT + INTER_TX_TYPE_OFFSET2_COUNT
        == av2_num_ext_tx_set[EXT_TX_SET_DTT9_IDTX_1DDCT]
    );
    for (size_t s = 0; s < nyav2::tx_size_count; ++s) {
        auto const size = static_cast<TxSize>(s);
        auto const avm_size = static_cast<TX_SIZE>(s);
        for (int inter = 0; inter < 2; ++inter) {
            for (int reduced = 0; reduced < 4; ++reduced) {
                TxSet const ours = nyav2::tx_set(size, inter != 0, reduced);
                TxSetType const avm = av2_get_ext_tx_set_type(avm_size, inter, reduced);
                // AVM files intra 32x32 under DCT_IDTX, with one intra type.
                CHECK(
                    avm_set_of(ours) == avm
                    || (ours == TxSet::DctOnly && get_ext_tx_types(avm_size, inter, reduced) == 1)
                );
                bool const wide = tx_size_wide[avm_size] > tx_size_high[avm_size];
                if (ours == TxSet::Wide64 || ours == TxSet::Wide32) {
                    CHECK(wide);
                }
                if (ours == TxSet::High64 || ours == TxSet::High32) {
                    CHECK(!wide);
                }
                if (ours == TxSet::Intra2) {
                    CHECK(inter == 0 && reduced != 0 && av2_num_reduced_tx_set[reduced - 1] == 2);
                }
                if (ours == TxSet::Intra1) {
                    CHECK(inter == 0 && reduced == 0);
                }
            }
        }
    }
}

std::vector<int> eob_choices(std::mt19937& rng, TxSize size) {
    int const area = static_cast<int>(nyav2::stx_block_area(size));
    std::set<int> eobs;
    for (int const e : {1, 2, 3, 4, 5, 8, 16, 17, 20, 21, 32, 33, 64, 65, 128, 129, 256, 257}) {
        if (e <= area) {
            eobs.insert(e);
        }
    }
    eobs.insert(area);
    eobs.insert(1 + static_cast<int>(rng() % static_cast<uint32_t>(area)));
    return {eobs.begin(), eobs.end()};
}

struct TypeCoverage {
    std::set<std::tuple<int, int, int, int>> size_inter_reduced_type;
    std::set<std::tuple<int, int, int>> secondary; // size, primary, sec
    std::set<std::tuple<int, int, int>> stx_sets; // mode, primary, kernel set
    int lossless_inter_4x4 = 0;
    int blocks = 0;
};

// Every allowed primary type, and every secondary type and kernel set it can carry, for a
// context and end of block; also checks the allowed set and the secondary condition against
// AVM.
void add_type_cases(
    Avm& avm,
    TxTypeContext const& ctx,
    int eob,
    std::vector<TypeCase>& out,
    TypeCoverage& cov
) {
    uint16_t const allowed = nyav2::allowed_tx_types(ctx, eob);
    CHECK(allowed == avm_tx_types(ctx, eob));
    configure(avm, ctx);
    for (int t = 0; t < static_cast<int>(nyav2::tx_type_count); ++t) {
        if ((allowed & type_bit(t)) == 0) {
            continue;
        }
        auto const type = static_cast<TxType>(t);
        bool const sec_coded = nyav2::secondary_tx_coded(ctx, type, eob);
        bool const avm_sec_coded = avm_sec_called(ctx, eob) && !ctx.lossless
                                   && block_signals_sec_tx_type(
                                          avm.xd.get(),
                                          static_cast<TX_SIZE>(ctx.tx_size),
                                          static_cast<TX_TYPE>(t),
                                          eob
                                      ) != 0;
        CHECK(sec_coded == avm_sec_coded);
        TxTypeSyntax syntax{.context = ctx, .tx_type = type};
        out.push_back({.syntax = syntax, .eob = eob});
        cov.size_inter_reduced_type
            .emplace(static_cast<int>(ctx.tx_size), ctx.is_inter, ctx.reduced_tx_set, t);
        cov.lossless_inter_4x4 += static_cast<int>(ctx.lossless && ctx.is_inter && t == IDTX);
        if (!sec_coded) {
            continue;
        }
        int const sets = ctx.is_inter ? 1 : nyav2::most_probable_stx_set_count(ctx.tx_size, type);
        for (int sec = 1; sec <= nyav2::max_sec_tx_type; ++sec) {
            for (int mps = 0; mps < sets; ++mps) {
                syntax.sec_tx_type = sec;
                syntax.most_probable_stx_set = mps;
                CHECK(nyav2::is_codable(syntax, eob));
                out.push_back({.syntax = syntax, .eob = eob});
                cov.secondary.emplace(static_cast<int>(ctx.tx_size), t, sec);
                if (!ctx.is_inter) {
                    cov.stx_sets.emplace(
                        static_cast<int>(nyav2::to_index(ctx.intra_mode)),
                        t,
                        avm_kernel_set(syntax)
                    );
                }
            }
        }
        // A sec_tx_type value the syntax cannot carry.
        syntax.sec_tx_type = nyav2::max_sec_tx_type + 1;
        syntax.most_probable_stx_set = 0;
        CHECK(!nyav2::is_codable(syntax, eob));
    }
    // A primary type the syntax cannot carry.
    for (int t = 0; t < static_cast<int>(nyav2::tx_type_count); ++t) {
        if ((allowed & type_bit(t)) == 0) {
            CHECK(!nyav2::is_codable(
                TxTypeSyntax{.context = ctx, .tx_type = static_cast<TxType>(t)},
                eob
            ));
            break;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Cross-chroma transform type: spec cctx_type.

struct CctxCase {
    CctxContext ctx;
    nyav2::CctxType type = nyav2::CctxType::None;
    int eob = 0;
};

void configure(Avm& avm, CctxContext const& ctx) {
    avm.cm->seq_params.enable_cctx = ctx.enable_cctx ? 1 : 0;
    avm.set_block(
        static_cast<BLOCK_SIZE>(ctx.chroma_block_size),
        ctx.is_inter,
        false,
        false,
        ctx.lossless
    );
    for (size_t p = 1; p < 3; ++p) {
        avm.xd->plane[p].subsampling_x = ctx.ss_x;
        avm.xd->plane[p].subsampling_y = ctx.ss_y;
    }
    avm.xd->mi_row = 0;
    avm.xd->mi_col = 0;
    avm.mbmi->chroma_ref_info.mi_row_chroma_base = 0;
    avm.mbmi->chroma_ref_info.mi_col_chroma_base = 0;
}

// encodetxb.c av2_write_coeffs_txb / decodetxb.c av2_read_coeffs_txb, around cctx_type.
bool avm_cctx_coded(Avm& avm, CctxContext const& ctx, int eob) {
    configure(avm, ctx);
    bool const skip_cctx = ctx.is_inter ? false : eob == 1;
    return is_cctx_allowed(avm.cm.get(), avm.xd.get()) != 0 && eob > 0 && !skip_cctx;
}

void write_avm(Avm& avm, avm_writer& w, FRAME_CONTEXT& fc, CctxCase const& c) {
    if (avm_cctx_coded(avm, c.ctx, c.eob)) {
        avm.xd->tile_ctx = &fc;
        TX_SIZE const tx_size = av2_get_tx_size(AVM_PLANE_U, avm.xd.get());
        av2_write_cctx_type(
            avm.cm.get(),
            avm.xd.get(),
            static_cast<::CctxType>(c.type),
            tx_size,
            &w
        );
    }
}

void avm_read_check(Avm& avm, avm_reader& r, FRAME_CONTEXT& fc, CctxCase const& c) {
    if (avm_cctx_coded(avm, c.ctx, c.eob)) {
        avm.xd->tile_ctx = &fc;
        std::ranges::fill(avm.cctx_type_map, static_cast<::CctxType>(CCTX_TYPES));
        TX_SIZE const tx_size = av2_get_tx_size(AVM_PLANE_U, avm.xd.get());
        av2_read_cctx_type(avm.cm.get(), avm.xd.get(), 0, 0, tx_size, &r);
        CHECK(avm.cctx_type_map[0] == static_cast<::CctxType>(c.type));
    }
}

std::vector<CctxCase> all_cctx_cases(Avm& avm) {
    std::vector<CctxCase> all;
    constexpr std::array<std::pair<int, int>, 3> subsamplings{{{1, 1}, {1, 0}, {0, 0}}};
    for (size_t s = 0; s < nyav2::block_size_count; ++s) {
        for (auto const& [ss_x, ss_y] : subsamplings) {
            for (int bits = 0; bits < 8; ++bits) {
                CctxContext const ctx{
                    .enable_cctx = (bits & 1) != 0,
                    .lossless = (bits & 2) != 0,
                    .is_inter = (bits & 4) != 0,
                    .ss_x = ss_x,
                    .ss_y = ss_y,
                    .chroma_block_size = static_cast<BlockSize>(s),
                };
                if (!nyav2::is_valid(ctx)) {
                    CHECK(
                        get_plane_block_size(static_cast<BLOCK_SIZE>(s), ss_x, ss_y)
                        == BLOCK_INVALID
                    );
                    continue;
                }
                configure(avm, ctx);
                CHECK(
                    nyav2::is_cctx_allowed(ctx)
                    == (is_cctx_allowed(avm.cm.get(), avm.xd.get()) != 0)
                );
                CHECK(
                    static_cast<TX_SIZE>(
                        nyav2::chroma_tx_size(ctx.chroma_block_size, ss_x, ss_y, ctx.lossless)
                    )
                    == av2_get_tx_size(AVM_PLANE_U, avm.xd.get())
                );
                for (int const eob : {0, 1, 2, 7}) {
                    bool const coded = nyav2::cctx_type_coded(ctx, eob);
                    CHECK(coded == avm_cctx_coded(avm, ctx, eob));
                    int const types = coded ? static_cast<int>(nyav2::cctx_type_count) : 1;
                    for (int t = 0; t < types; ++t) {
                        all.push_back(
                            {.ctx = ctx, .type = static_cast<nyav2::CctxType>(t), .eob = eob}
                        );
                    }
                }
            }
        }
    }
    return all;
}

// ---------------------------------------------------------------------------------------------
// Streams: our writer and AVM's write the same items from the same CDFs; the bytes and the
// adapted CDFs must match, and AVM's readers must read the items back.

using Item = std::variant<BlockTxSyntax, TypeCase, CctxCase>;

void write_ours(nyav2::RangeEncoder& enc, FrameContext& fc, BlockTxSyntax const& b) {
    nyav2::write_block_tx_size(enc, fc, b);
}

void write_ours(nyav2::RangeEncoder& enc, FrameContext& fc, TypeCase const& c) {
    nyav2::write_transform_type(enc, fc, c.syntax, c.eob);
}

void write_ours(nyav2::RangeEncoder& enc, FrameContext& fc, CctxCase const& c) {
    nyav2::write_cctx_type(enc, fc, c.ctx, c.type, c.eob);
}

void avm_read_check(Avm& avm, avm_reader& r, FRAME_CONTEXT& fc, BlockTxSyntax const& b) {
    AvmBlockTx const back = read_avm_block(avm, r, fc, b);
    CHECK(back.partition == static_cast<int>(b.partition));
    auto const blocks = nyav2::block_tx_blocks(b);
    CHECK(back.tx_size == static_cast<TX_SIZE>(blocks.view().back().size));
}

void run_stream(Avm& avm, std::span<Item const> items, bool reduced_tx_part_set) {
    auto ours_fc = std::make_unique<FrameContext>();
    nyav2::init_coeff_cdfs(*ours_fc, 0);
    nyav2::init_non_coeff_cdfs(*ours_fc, reduced_tx_part_set);
    auto initial = std::make_unique<FRAME_CONTEXT>();
    std::memcpy(initial.get(), ours_fc.get(), sizeof(FrameContext));
    auto avm_fc = std::make_unique<FRAME_CONTEXT>(*initial);

    nyav2::RangeEncoder enc;
    std::vector<uint8_t> buffer(1 << 24);
    avm_writer w{};
    avm_start_encode(&w, buffer.data());
    w.allow_update_cdf = 1;
    for (Item const& item : items) {
        std::visit(
            [&](auto const& x) {
                write_ours(enc, *ours_fc, x);
                write_avm(avm, w, *avm_fc, x);
            },
            item
        );
    }
    std::vector<uint8_t> const ours_bytes = enc.finish();
    avm_stop_encode(&w);
    CHECK(std::memcmp(ours_fc.get(), avm_fc.get(), sizeof(FrameContext)) == 0);
    bool const same_bytes = std::ranges::equal(ours_bytes, std::span{buffer.data(), w.pos});
    CHECK(same_bytes);
    if (!same_bytes) {
        return;
    }
    avm_reader r{};
    CHECK(avm_reader_init(&r, ours_bytes.data(), ours_bytes.size()) == 0);
    r.allow_update_cdf = 1;
    auto read_fc = std::make_unique<FRAME_CONTEXT>(*initial);
    for (Item const& item : items) {
        std::visit(
            [&](auto const& x) {
                avm_read_check(avm, r, *read_fc, x);
            },
            item
        );
    }
    CHECK(std::memcmp(read_fc.get(), ours_fc.get(), sizeof(FrameContext)) == 0);
}

template<typename T>
std::vector<Item> as_items(std::vector<T> const& xs) {
    return {xs.begin(), xs.end()};
}

// The transform type cases of every transform size, inter and intra, reduced set and
// intra mode, grouped in one stream per (size, inter, reduced set).
void check_type_streams(Avm& avm, TypeCoverage& cov, std::vector<TypeCase>& all) {
    std::mt19937 rng(34);
    for (size_t s = 0; s < nyav2::tx_size_count; ++s) {
        auto const size = static_cast<TxSize>(s);
        for (bool const is_inter : {false, true}) {
            for (int reduced = 0; reduced < 4; ++reduced) {
                std::vector<TypeCase> cases;
                for (int bits = 0; bits < 4; ++bits) {
                    bool const lossless = (bits & 1) != 0;
                    bool const fsc = (bits & 2) != 0;
                    if (fsc && is_inter) {
                        continue;
                    }
                    size_t const modes = is_inter ? 1 : nyav2::intra_mode_count;
                    for (size_t m = 0; m < modes; ++m) {
                        for (int const eob : eob_choices(rng, size)) {
                            TxTypeContext const ctx{
                                .tx_size = size,
                                .is_inter = is_inter,
                                .lossless = lossless,
                                .fsc_mode = fsc,
                                .reduced_tx_set = reduced,
                                .enable_intra_ist = rng() % 4 != 0,
                                .enable_inter_ist = rng() % 4 != 0,
                                .intra_mode = static_cast<PredictionMode>(m),
                            };
                            add_type_cases(avm, ctx, eob, cases, cov);
                        }
                    }
                }
                std::ranges::shuffle(cases, rng);
                cov.blocks += static_cast<int>(cases.size());
                run_stream(avm, as_items(cases), (rng() & 1U) != 0);
                all.insert(all.end(), cases.begin(), cases.end());
            }
        }
    }
}

// Long streams mixing block transform sizes, transform types and cctx types, the way they
// interleave in a frame.
void check_mixed_streams(
    Avm& avm,
    std::vector<BlockTxSyntax> const& blocks,
    std::vector<TypeCase> const& types,
    std::vector<CctxCase> const& cctx
) {
    std::mt19937 rng(3434);
    for (bool const reduced : {false, true}) {
        std::vector<BlockTxSyntax> block_cases;
        for (BlockTxSyntax const& b : blocks) {
            if (b.reduced_tx_part_set == reduced && nyav2::is_codable(b)) {
                block_cases.push_back(b);
            }
        }
        for (int stream = 0; stream < 4; ++stream) {
            std::vector<Item> items;
            for (int k = 0; k < 20000; ++k) {
                switch (rng() % 3) {
                case 0:
                    items.emplace_back(block_cases[rng() % block_cases.size()]);
                    break;
                case 1:
                    items.emplace_back(types[rng() % types.size()]);
                    break;
                default:
                    items.emplace_back(cctx[rng() % cctx.size()]);
                    break;
                }
            }
            run_stream(avm, items, reduced);
        }
    }
}

} // namespace

int main() {
    // The range coder goes through rtcd; pin it to C.
    setenv("AVM_SIMD_CAPS", "0", 1);
    av2_rtcd();
    avm_dsp_rtcd();
    Avm avm;
    avm.partition = find_partition_functions();
    CHECK(avm.partition.write != nullptr && avm.partition.read != nullptr);
    if (avm.partition.write == nullptr || avm.partition.read == nullptr) {
        return check_result();
    }

    check_partition_blocks(avm);
    std::vector<BlockTxSyntax> const blocks = all_block_syntax();
    check_block_codable(avm, blocks);
    std::set<std::tuple<int, int, int>> partitions; // block size, inter, partition
    for (bool const reduced : {false, true}) {
        std::vector<BlockTxSyntax> codable;
        for (BlockTxSyntax const& b : blocks) {
            if (b.reduced_tx_part_set == reduced && nyav2::is_codable(b)) {
                codable.push_back(b);
                if (nyav2::tx_partition_coded(b)) {
                    partitions.emplace(
                        static_cast<int>(b.block_size),
                        b.is_inter,
                        static_cast<int>(b.partition)
                    );
                }
            }
        }
        std::mt19937 rng(reduced ? 2 : 1);
        for (int round = 0; round < 3; ++round) {
            std::ranges::shuffle(codable, rng);
            run_stream(avm, as_items(codable), reduced);
        }
    }

    check_tx_sets();
    TypeCoverage cov;
    std::vector<TypeCase> types;
    check_type_streams(avm, cov, types);

    std::vector<CctxCase> const cctx = all_cctx_cases(avm);
    run_stream(avm, as_items(cctx), false);
    check_mixed_streams(avm, blocks, types, cctx);

    // Coverage: every transform size codes some type for inter and intra; inter blocks reach
    // all 16 types; every secondary type of DCT_DCT and ADST_ADST; every kernel set.
    std::set<int> inter_types;
    for (auto const& [size, inter, reduced, type] : cov.size_inter_reduced_type) {
        if (inter != 0) {
            inter_types.insert(type);
        }
    }
    CHECK(inter_types.size() == nyav2::tx_type_count);
    std::set<int> kernel_sets;
    for (auto const& [mode, type, set] : cov.stx_sets) {
        kernel_sets.insert(set);
    }
    CHECK(kernel_sets.size() == 2 * IST_SET_SIZE);
    CHECK(cov.lossless_inter_4x4 > 0);
    std::println(
        "tx partitions (block size, inter, partition) {}, type blocks {}, size/inter/reduced/type "
        "{}, "
        "secondary {}, kernel sets {}, cctx cases {}",
        partitions.size(),
        cov.blocks,
        cov.size_inter_reduced_type.size(),
        cov.secondary.size(),
        kernel_sets.size(),
        cctx.size()
    );
    return check_result();
}
