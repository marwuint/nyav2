#!/usr/bin/env python3
"""Attributes an encoder's user instructions to stages, for nyav2 and for SVT-AV1.

    tools/stage_profile.py record NAME --out DIR [--period N] [--event E] -- COMMAND ...
    tools/stage_profile.py table  A.folded [B.folded ...] [--total NAME=INSTRUCTIONS ...]
                                  [--tail N] [--detail] [--tsv]
    tools/stage_profile.py compare OURS.folded THEIRS.folded [--total NAME=INSTRUCTIONS ...]
    tools/stage_profile.py calls FUNCTION [FUNCTION ...] -- COMMAND ...
    tools/stage_profile.py selftest

`record` runs COMMAND under `perf record -c N --call-graph fp` and folds the samples into
`DIR/NAME.folded`: one line per distinct call stack, outermost frame first, with the sampled
count. The event must be precise. A plain `instructions:u` counter delivers its interrupt
late, and the sample lands on the next instruction that stalls, often in the caller of the
kernel that did the work: on a Zen 5 host it charged a caller 9% that executed 2.7%. The
default is AMD's `ibs_op/cnt_ctl=1/` where the host has it, which counts dispatched
micro-operations and records the exact address, and `instructions:upp` elsewhere; `--event`
names another. Micro-operations stand in for instructions: `table --total` rescales them.
The call chain of a sample is unwound where the interrupt arrived, a few instructions after
the counted one, so `record` reads the counted address separately and corrects the innermost
frames with it. The encoder must keep frame pointers: `build-profile`
(`tools/builds.py setup profile`) for nyav2, and for SVT-AV1 a Release build with
`-g -fno-omit-frame-pointer` and LTO off. Hand-written assembly keeps no frame, so the caller
of an assembly leaf is missing from its stack; the frames above it are there.

`table` classifies each stack into one stage and prints one column per profile: instructions
in units of 1e9 and the share of the profile. A profile build is not the build one times, so
`--total NAME=INSTRUCTIONS` rescales a column to the instruction count that `perf stat`
measured on the release build; the shares stay those of the profile. `--tail N` lists the N
largest symbols left in "Everything else", `--detail` splits each stage by leaf symbol, and
`--tsv` prints tab-separated rows for a spreadsheet.

`compare` prints two profiles side by side with the ratio of the first to the second per stage.

`calls` counts how often functions are entered, exactly: it sets a hardware execution
breakpoint on each entry point and runs COMMAND under `perf stat` with address randomization
off. FUNCTION is a regular expression that must match a whole name as the tables print it
(no parameters, no `nyav2::`); every match is counted, four per run of COMMAND. A function
that the compiler inlined everywhere has no entry point, and a clone (`.constprop`, `.isra`)
is a separate name. Each hit costs a debug trap, so count a function that is entered a few
hundred million times on a shortened encode.

`perf record` sessions share one locked-memory budget per user, so record one profile at a
time; a second concurrent session fails or loses samples.

A stack is classified in three steps. A *context* is a pattern over the whole stack
that says which part of the encoder is running when that part is one stage as a whole: source
analysis, temporal filtering, open-loop motion estimation, a loop-filter search, loop-filter
application, entropy coding. The first matching pattern wins. A stack that entered the kernel
(page fault, system call, interrupt) is "Operating system"; IBS counts there too. Stacks with no context are
inside mode decision (or shared code). There a *scope* comes first: a frame of the full-sample
or of the sub-sample motion search takes the whole stack, so a SAD or an interpolation inside
the sub-sample search counts as sub-sample search. Otherwise the *kind* of work decides: the
innermost frame that matches a kind rule names the stage, so an inverse transform inside the
transform search counts as inverse transform.
The rules are the tables `NYAV2_RULES` and `SVT_RULES` below; a stack that matches none is
"Everything else", and `--tail` names what is in it.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import re
import subprocess
import sys
from pathlib import Path

STAGES = (
    "Lookahead and TPL",
    "Temporal filtering",
    "Open-loop motion estimation",
    "In-loop full-sample search",
    "Sub-sample search",
    "Inter prediction",
    "Ranking distortion (SAD, SATD)",
    "Mode rate and MV lists",
    "Intra prediction",
    "Forward transform",
    "Quantization and trellis",
    "Inverse transform and reconstruction",
    "Coefficient rate",
    "Distortion (SSE)",
    "Partition control and state",
    "Deblock search",
    "CDEF search",
    "Restoration search",
    "CCSO search",
    "GDF search",
    "Loop-filter application",
    "Motion field projection",
    "Entropy coding",
    "Memory and copies",
    "Input, output and setup",
    "Operating system",
    "Everything else",
)
(
    LOOKAHEAD,
    TEMPORAL_FILTER,
    OPEN_LOOP_ME,
    FULL_SAMPLE,
    SUB_SAMPLE,
    INTER_PREDICTION,
    RANKING,
    MODE_RATE,
    INTRA_PREDICTION,
    FORWARD_TRANSFORM,
    QUANTIZATION,
    INVERSE_TRANSFORM,
    COEFF_RATE,
    DISTORTION,
    PARTITION_CONTROL,
    DEBLOCK_SEARCH,
    CDEF_SEARCH,
    RESTORATION_SEARCH,
    CCSO_SEARCH,
    GDF_SEARCH,
    FILTER_APPLICATION,
    MOTION_FIELD,
    ENTROPY_CODING,
    MEMORY,
    SETUP,
    KERNEL,
    OTHER,
) = STAGES


@dataclasses.dataclass(frozen=True)
class Rules:
    """`contexts` match the whole stack in order; `scopes`, then `kinds`, from the leaf upwards."""

    contexts: tuple[tuple[re.Pattern[str], str], ...]
    scopes: tuple[tuple[re.Pattern[str], str], ...]
    kinds: tuple[tuple[re.Pattern[str], str], ...]


def compiled(rows: tuple[tuple[str, str], ...]) -> tuple[tuple[re.Pattern[str], str], ...]:
    return tuple((re.compile(pattern), stage) for pattern, stage in rows)


MEMORY_SYMBOLS = (
    r"^(__)?mem(cpy|move|set|cmp)|^_int_(malloc|free)|^malloc|^free$|^cfree|^calloc|^operator new"
    r"|^operator delete|^__memset|^__memcpy|^__memmove|_avx_unaligned|^_dl_|^\[libc|^\[unknown\]$"
)
# Frames through which the kernel is entered: page faults, system calls and interrupts.
KERNEL_ENTRY = (
    r"asm_exc_|asm_sysvec_|__irqentry_text_start|entry_SYSCALL|do_syscall_64|asm_common_interrupt"
    r"|\[kernel"
)

NYAV2_RULES = Rules(
    contexts=compiled((
        (KERNEL_ENTRY, KERNEL),
        (r"save_block_motion|save_motion_field|MotionFieldEstimator|project_motion_field|"
         r"reset_motion_field|;make_inter_frame",
         MOTION_FIELD),
        (r"RateControl::(run_unit|finish)|;filter_strip;|estimate_noise_q8|SourceBasedOperations",
         TEMPORAL_FILTER),
        (r"MotionEstimation::run_unit;.*SuperblockMotion::", OPEN_LOOP_ME),
        (r"MotionEstimation::|InitialRateControl::|PictureDecision::|PictureAnalysis::|"
         r"ResourceCoordination::",
         LOOKAHEAD),
        (r"DeblockSearch|deblock_search", DEBLOCK_SEARCH),
        (r"cdef_search_row|decide_cdef|CdefSearch", CDEF_SEARCH),
        (r"LoopRestorationSearch|visit_lr_regions|WienerPlaneDecision|;choose_plane",
         RESTORATION_SEARCH),
        (r"CcsoSearch|ccso_search", CCSO_SEARCH),
        (r"GdfSearch|gdf_search", GDF_SEARCH),
        (r";(deblock_superblock_row|cdef_superblock_row|restore_superblock_row|ccso_superblock_row|"
         r"gdf_superblock_row|Gdf::|Ccso::|Cdef::|Deblock::|LoopRestoration::)",
         FILTER_APPLICATION),
        (r"EntropyCoding::|Packetization::", ENTROPY_CODING),
        (r"Y4mReader|Encoder::create|read_plane|write_ivf|;_dl_|^_dl_|PictureManager::|"
         r"ReferenceManager::",
         SETUP),
    )),
    scopes=compiled((
        (r"subpel|Subpel|vertical_distortion|convolve_vertical_distortion", SUB_SAMPLE),
        (r"FullpelEvaluator|fullpel|Fullpel|search_grid|score_row|pattern_search|sad_grid|sad_row|"
         r"hierarchical|SuperblockMotion|gather_area_motion|motion_search|MotionSearch|sad_points|"
         r"area_motion|search_new_mv|search_reference|joint_search|JointSearch",
         FULL_SAMPLE),
    )),
    kinds=compiled((
        (MEMORY_SYMBOLS, MEMORY),
        (r"hadamard|satd|Satd|::sad$|::sad_|rank_|Rank|prediction_cost|sample_sums|SampleSums|"
         r"variance",
         RANKING),
        (r"forward_transform|fdct|fadst|forward_secondary|secondary_outputs|forward_|fwd_|"
         r"txfm::fwd|stx::forward|dct2_forward|compute_residual|residual_block",
         FORWARD_TRANSFORM),
        (r"inverse_|idct|iadst|reconstruct|add_residual|inv_", INVERSE_TRANSFORM),
        (r"tcq|Tcq|rdoq|Rdoq|quantize|Quantiz|plain_rounding|dequant|trellis|Trellis|"
         r"parity_hiding",
         QUANTIZATION),
        (r"coeff_rate|CoeffRate|coefficient_rate|eob_rate|level_rate|CoeffCost|coeff_cost|"
         r"coeff_contexts|CoeffContext|txb_|scan_order|level_map|reverse_scan_rate|br_ctx|"
         r"write_tx_block|write_reverse_levels|write_coefficients",
         COEFF_RATE),
        (r"::sse$|::sse_|residual_sse|block_sse|distortion|Distortion|energy", DISTORTION),
        (r"predict_intra|intra_pred|IntraPred|intra_edge|IntraEdge|IntraNeighbours|cfl|Cfl|"
         r"palette|Palette|smooth_pred|dc_pred|paeth|directional|ibp|mhccp|intra_neighbours",
         INTRA_PREDICTION),
        (r"convolve|predict_tiles|predict_inter|compound_average|InterPredict|inter_predict|"
         r"predict_block|bawp|Bawp|warp|Warp|obmc|refine_mv|RefineMv|wedge|mask_blend|blend|"
         r"InterPosition|tip_pred|TipPred|build_inter",
         INTER_PREDICTION),
        (r"StackBuilder|mv_stack|MvStack|ref_mv|RefMv|MvMagnitudeRates|mv_rate|MvRate|mode_rate|"
         r"ModeRate|RateEstimator|rate_estimat|EstimatedRate|ExactRate|inter_mode_rate|"
         r"SyntaxRate|syntax_rate|symbol_rate|Cdf|cdf|drl|Drl|mv_prediction|MvPred|"
         r"build_candidates|candidate_list|InterCandidates|skip_mode|rate_of|_rate$|"
         r"FrameContext|EntropyContext|entropy_context|write_|Writer|encode_symbol|RangeEncoder",
         MODE_RATE),
        (r"partition|Partition|SuperblockSearch|ModeDecision|mode_decision|EncDec|finish_block|"
         r"LeafDecision|ModeInfoGrid|mode_info|record_filter|record_motion|candidate_policy|"
         r"CandidatePolicy|PresetPolicy|learned|Learned|run_integer|nn_|is_chroma_offset|"
         r"chroma_size_valid|luma_mode_list|BlockRect|block_geometry|decision::|settle_|"
         r"TxBlockPlace|tx_partition|TxPartition|transform_partition",
         PARTITION_CONTROL),
        (r"EncDec::|decide_superblock|ModeDecisionConfiguration::|prepare_mode_decision",
         PARTITION_CONTROL),
    )),
)

SVT_RULES = Rules(
    contexts=compiled((
        (KERNEL_ENTRY, KERNEL),
        (r"mctf_frame|svt_av1_init_temporal_filtering", TEMPORAL_FILTER),
        (r"svt_aom_motion_estimation_kernel_iter|early_hme|dg_detector", OPEN_LOOP_ME),
        (r"svt_aom_(source_based_operations|picture_decision|picture_analysis|rate_control|"
         r"initial_rate_control|resource_coordination|picture_manager)_kernel_iter",
         LOOKAHEAD),
        (r"motion_field_projection", MOTION_FIELD),
        (r"svt_av1_pick_filter_level|picture_sse_calculations", DEBLOCK_SEARCH),
        (r"cdef_seg_search|finish_cdef_search", CDEF_SEARCH),
        (r"restoration_seg_search|rest_finish_search", RESTORATION_SEARCH),
        (r"svt_aom_(dlf|cdef|rest)_kernel_iter", FILTER_APPLICATION),
        (r"svt_aom_(entropy_coding|packetization)_kernel_iter", ENTROPY_CODING),
        (r"^(?!.*svt_kernel_dispatcher_run).*(main|svt_av1_enc_send_picture|init_encoder)",
         SETUP),
    )),
    scopes=compiled((
        (r"subpel|sub_pel|upsampled_pref_error|svt_aom_.*sub_pixel|sub_pixel|svt_av1_find_best_sub|"
         r"svt_aom_upsampled|second_level_check|first_level_check|check_better|estimated_pref|"
         r"md_subpel",
         SUB_SAMPLE),
        (r"md_full_pel|full_pel|pme_|svt_pme|md_sq_motion|md_nsq_motion|svt_sad_loop|sad_loop|"
         r"md_motion_search|svt_aom_.*full_pel|read_refine_me_mvs|svt_av1_.*full_pixel|"
         r"refinement_search|diamond_search|exhaustive_mesh|obmc_.*search|svt_ext_.*sad|"
         r"svt_aom_sad.*x4d|sad_4d|get_eight|svt_ext_all_sad|svt_ext_eight|svt_nxm_sad|"
         r"svt_aom_nxm_sad|compound_.*search|wedge_.*search|pick_wedge|pick_interinter|"
         r"md_sq_me|md_pme|md_nsq_me",
         FULL_SAMPLE),
    )),
    kinds=compiled((
        (MEMORY_SYMBOLS + r"|svt_memcpy|svt_memset|svt_av1_copy|copy_|pic_copy|svt_aom_.*copy|"
         r"pack2d|packmsb|un_pack|unpack|2bcompress|convolve_2d_copy",
         MEMORY),
        (r"hadamard|satd|svt_aom_sad|svt_aom_highbd_sad|_sad\d|sad_\d|svt_.*_sad|variance|"
         r"svt_aom_.*var\d|calc4x4var|svt_spatial_full_distortion_kernel_fast|"
         r"picture_.*_distortion_fast|residual_kernel_fast",
         RANKING),
        (r"svt_av1_fwd_txfm|fwd_txfm|fdct|fadst|fidentity|svt_aom_estimate_transform|"
         r"svt_av1_transform|svt_aom_transform|av1_fwd|fwht|wht_fwd|residual_kernel|svt_residual|"
         r"svt_aom_residual|highbd_subtract|subtract_block|svt_av1_lowbd_fwd|svt_av1_highbd_fwd|"
         r"fwd_|handle_transform|transpose_.*(?<!inv)_avx|write_buffer_",
         FORWARD_TRANSFORM),
        (r"quantize|quant|svt_av1_optimize_b|optimize_b|trellis|rdoq|update_coeff|svt_av1_dequant|"
         r"update_skip|get_dqv|get_qc_dqc",
         QUANTIZATION),
        (r"inv_txfm|inv_tx|idct|iadst|iidentity|svt_aom_inv_transform|svt_av1_inv|av1_inv|"
         r"inverse_transform|svt_av1_lowbd_inv|svt_av1_highbd_inv|recon|iwht|inv_",
         INVERSE_TRANSFORM),
        (r"svt_av1_cost_coeffs|cost_coeffs|svt_aom_txb|txb_|svt_av1_get_txb|get_nz_map|"
         r"svt_av1_txb_init_levels|init_levels|get_eob|eob_|coeff_rate|coeff_cost|"
         r"svt_aom_get_ac_bits|av1_cost_|get_tx_type_bits|svt_av1_.*levels|get_br_ctx|"
         r"svt_av1_get_nz_map_contexts|get_golomb_cost|get_br_cost|cul_level|"
         r"estimate_coefficients_rate|effective_ac_bias",
         COEFF_RATE),
        (r"convolve|svt_aom_inter_pred|inter_pred|svt_av1_make_inter|make_inter_predictor|"
         r"svt_inter_predictor|enc_make_inter|warp|svt_av1_warp|obmc|blend|mask|wedge|"
         r"build_compound|dist_wtd|comp_avg|inter_prediction|inter_pu_prediction|"
         r"svt_av1_build_inter|interpolat|svt_av1_highbd_jnt|svt_highbd_inter|scaled_",
         INTER_PREDICTION),
        (r"svt_av1_predict_intra|intra_pred|svt_aom_.*_predictor|_predictor_|svt_av1_dr_pred|"
         r"dr_pred|cfl|svt_aom_cfl|palette|filter_intra|smooth_|paeth|svt_aom_intra|intra_edge|"
         r"svt_av1_upsample_intra|build_intra|intra_luma|intra_chroma|intra_has_|"
         r"svt_aom_generate_.*intra|update_neighbor_samples|svt_aom_get_neighbor|dc_pred|"
         r"highbd_dc|highbd_v_|highbd_h_|ibc|intrabc",
         INTRA_PREDICTION),
        (r"full_distortion|spatial_full_dist|(?<![a-z])sse(?![0-9a-z])|(?<![a-z])mse(?![a-z])|"
         r"highbd_mse|sum_sq|sum_squares|block_error|ssim",
         DISTORTION),
        (r"mvp|ref_mv|mv_stack|mv_bit_cost|mv_cost|svt_aom_get_mv_rate|inter_fast_cost|"
         r"intra_fast_cost|fast_cost$|full_cost|rate_est|mode_rate|svt_aom_get_.*rate|av1_drl|"
         r"drl|svt_aom_.*_ctx|get_.*_ctx|svt_av1_get_.*context|neighbor_array|svt_aom_neighbor|"
         r"update_.*neighbor|copy_neighbour|md_update_all_neighbour|svt_aom_update_mi_map|"
         r"inject_|svt_aom_inject|cdf|svt_av1_.*cost|_cost$|_bits$|get_.*_rate|_rate$|"
         r"estimate_syntax_rate|scan_row_col|tx_size_bits|choose_best_av1_mv_pred",
         MODE_RATE),
        (r"^(?!\[unknown\]$)", PARTITION_CONTROL),
    )),
)


def simplify(symbol: str) -> str:
    """A symbol without its parameter list, return type and anonymous-namespace noise."""
    symbol = symbol.replace("(anonymous namespace)::", "").replace("nyav2::", "")
    depth = 0
    cut = len(symbol)
    for index, char in enumerate(symbol):
        if char in "<[":
            depth += 1
        elif char in ">]":
            depth -= 1
        elif char == "(" and depth == 0:
            cut = index
            break
    symbol = symbol[:cut]
    depth = 0
    start = 0
    for index, char in enumerate(symbol):
        if char == "<":
            depth += 1
        elif char == ">":
            depth -= 1
        elif char == " " and depth == 0:
            start = index + 1
    symbol = symbol[start:]
    return re.sub(r"<.*>", "<>", symbol).replace(";", ":") or "[unknown]"


def leaf_name(line: str) -> str:
    """The counted function of a `-F period,ip,sym,dso` line; the object where it has no symbol."""
    parts = line.split(None, 2)
    rest = parts[2].strip() if len(parts) > 2 else ""
    symbol, _, dso = rest.rpartition(" (")
    dso = dso.rstrip(")")
    if not symbol or symbol.startswith("[unknown]"):
        if "kernel" in dso:
            return "[kernel]"
        return f"[{Path(dso).name.split('.')[0]}]" if dso else "[unknown]"
    return simplify(symbol)


def exact_stack(frames: list[str], leaf: str) -> list[str]:
    """The frames of a sample, innermost first, corrected to the function that was counted.

    The call chain is unwound where the interrupt arrived, which can be a few instructions
    after the counted one: back in the caller, or already inside the next callee.
    """
    if leaf in frames:
        return frames[frames.index(leaf) :]
    return [leaf, *frames]


def fold(chain_lines, leaf_lines) -> collections.Counter[str]:
    """Folds two `perf script -F period,ip,sym` listings of the same samples.

    `chain_lines` has the call chains (`--no-inline`), `leaf_lines` one line per sample with the
    counted address (`-G`). Returns stack (outermost first) to count.
    """
    stacks: collections.Counter[str] = collections.Counter()
    leaves = iter(leaf_lines)
    period = 0
    frames: list[str] = []

    def flush() -> None:
        if not period:
            return
        leaf = leaf_name(next(leaves))
        stacks[";".join(reversed(exact_stack(frames, leaf)))] += period

    for line in chain_lines:
        if not line.strip():
            flush()
            period = 0
            frames = []
        elif line[0] != "\t":
            period = int(line.split()[0])
        else:
            parts = line.split(None, 1)
            frames.append(simplify(parts[1].strip()) if len(parts) > 1 else "[unknown]")
    flush()
    return stacks


def rules_for(stacks: dict[str, int]) -> Rules:
    svt = sum(count for stack, count in stacks.items() if "svt_" in stack)
    return SVT_RULES if svt * 2 > sum(stacks.values()) else NYAV2_RULES


def classify(stack: str, rules: Rules) -> str:
    for pattern, stage in rules.contexts:
        if pattern.search(stack):
            return stage
    frames = stack.split(";")
    for tier in (rules.scopes, rules.kinds):
        for frame in reversed(frames):
            for pattern, stage in tier:
                if pattern.search(frame):
                    return stage
    return OTHER


def read_folded(path: Path) -> dict[str, int]:
    stacks: dict[str, int] = {}
    with path.open() as file:
        for line in file:
            stack, _, count = line.rstrip("\n").rpartition("\t")
            stacks[stack] = stacks.get(stack, 0) + int(count)
    return stacks


def default_event() -> str:
    """A sampling event whose samples carry the address of the instruction that was counted."""
    if Path("/sys/bus/event_source/devices/ibs_op").exists():
        return "ibs_op/cnt_ctl=1/"
    return "instructions:upp"


def record(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = out / f"{args.name}.data"
    command = [
        "perf", "record", "-q", "-e", args.event or default_event(), "-c", str(args.period),
        "--call-graph", "fp", "-o", str(data), "--", *args.command,
    ]  # fmt: skip
    with (out / f"{args.name}.log").open("w") as log:
        status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    if status.returncode != 0:
        print(f"{args.name}: the command failed, see {out / args.name}.log", file=sys.stderr)
        return status.returncode
    listing = ["perf", "script", "-i", str(data), "-F"]
    leaves = subprocess.run(
        [*listing, "period,ip,sym,dso", "-G"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=True,
    ).stdout.splitlines()
    chains = subprocess.Popen(
        [*listing, "period,ip,sym", "--no-inline"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    assert chains.stdout is not None
    stacks = fold(chains.stdout, leaves)
    chains.wait()
    with (out / f"{args.name}.folded").open("w") as file:
        for stack, count in sorted(stacks.items()):
            file.write(f"{stack}\t{count}\n")
    if not args.keep_data:
        data.unlink()
    print(f"{args.name}: {sum(stacks.values()) / 1e9:.2f} G sampled")
    return 0


@dataclasses.dataclass
class Column:
    name: str
    scale: float
    stages: collections.Counter[str]
    leaves: dict[str, collections.Counter[str]]

    @property
    def total(self) -> float:
        return sum(self.stages.values()) * self.scale


def column(path: Path, totals: dict[str, float]) -> Column:
    stacks = read_folded(path)
    rules = rules_for(stacks)
    stages: collections.Counter[str] = collections.Counter()
    leaves: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for stack, count in stacks.items():
        stage = classify(stack, rules)
        stages[stage] += count
        frames = stack.rsplit(";", 2)
        leaf = frames[-1]
        if stage == OTHER and len(frames) > 1:
            leaf = f"{frames[-1]} < {frames[-2]}"
        leaves[stage][leaf] += count
    sampled = sum(stages.values())
    name = path.stem
    scale = totals[name] / sampled if name in totals and sampled else 1.0
    return Column(name, scale, stages, leaves)


def table(args: argparse.Namespace) -> int:
    totals = {}
    for item in args.total:
        name, _, value = item.partition("=")
        totals[name] = float(value)
    columns = [column(Path(path), totals) for path in args.profiles]
    separator = "\t" if args.tsv else " | "
    header = ["Stage"]
    for col in columns:
        header += [f"{col.name} G", "%"]
    print(separator.join(header))
    if not args.tsv:
        print(separator.join(["---"] + ["---:"] * (len(header) - 1)))
    for stage in STAGES:
        if not any(col.stages[stage] for col in columns):
            continue
        row = [stage]
        for col in columns:
            value = col.stages[stage] * col.scale
            row += [f"{value / 1e9:.2f}", f"{100 * value / col.total:.1f}"]
        print(separator.join(row))
        if args.detail:
            for col in columns:
                for leaf, count in col.leaves[stage].most_common(args.detail):
                    share = 100 * count * col.scale / col.total
                    print(f"    {col.name}: {share:5.2f}% {leaf}")
    row = ["Total"]
    for col in columns:
        row += [f"{col.total / 1e9:.2f}", "100.0"]
    print(separator.join(row))
    if args.tail:
        for col in columns:
            print(f"\nEverything else in {col.name}:")
            for leaf, count in col.leaves[OTHER].most_common(args.tail):
                print(f"  {100 * count * col.scale / col.total:5.2f}% {leaf}")
    return 0


def compare(args: argparse.Namespace) -> int:
    totals = {}
    for item in args.total:
        name, _, value = item.partition("=")
        totals[name] = float(value)
    ours = column(Path(args.ours), totals)
    theirs = column(Path(args.theirs), totals)
    print(f"Stage | {ours.name} G | % | {theirs.name} G | % | Ratio")
    print("--- | ---: | ---: | ---: | ---: | ---:")
    for stage in (*STAGES, "Total"):
        a = ours.total if stage == "Total" else ours.stages[stage] * ours.scale
        b = theirs.total if stage == "Total" else theirs.stages[stage] * theirs.scale
        if not a and not b:
            continue
        ratio = f"{a / b:.2f}" if b else "n/a"
        print(
            f"{stage} | {a / 1e9:.2f} | {100 * a / ours.total:.1f} | {b / 1e9:.2f} | "
            f"{100 * b / theirs.total:.1f} | {ratio}"
        )
    return 0


# Where the kernel maps a position-independent executable when `setarch -R` turns address
# randomization off (ELF_ET_DYN_BASE on x86-64).
PIE_BASE = 0x555555554000
# Hardware breakpoints that one `perf stat` can hold on x86-64.
BREAKPOINTS = 4


def entry_points(binary: str, patterns: list[str]) -> list[tuple[str, int]]:
    """The functions of `binary` whose simplified name matches a pattern, with addresses."""
    header = subprocess.run(
        ["readelf", "-h", binary], capture_output=True, text=True, check=True
    ).stdout
    base = PIE_BASE if re.search(r"Type:\s+DYN", header) else 0
    listing = subprocess.run(
        ["nm", "-C", "--defined-only", binary], capture_output=True, text=True, check=True
    ).stdout
    compiled_patterns = [re.compile(pattern) for pattern in patterns]
    found: dict[int, str] = {}
    for line in listing.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3 or parts[1] not in "tTwW":
            continue
        name = simplify(parts[2])
        if any(pattern.fullmatch(name) for pattern in compiled_patterns):
            found.setdefault(base + int(parts[0], 16), name)
    return sorted((name, address) for address, name in found.items())


def calls(args: argparse.Namespace) -> int:
    points = entry_points(args.command[0], args.function)
    if not points:
        print("no function matches", file=sys.stderr)
        return 1
    for start in range(0, len(points), BREAKPOINTS):
        batch = points[start : start + BREAKPOINTS]
        command = ["perf", "stat", "-x", "\t"]
        for _, address in batch:
            command += ["-e", f"mem:{address:#x}:x"]
        command += ["--", "setarch", "-R", *args.command]
        status = subprocess.run(command, capture_output=True, text=True, check=False)
        counts = [
            line.split("\t")[0]
            for line in status.stderr.splitlines()
            if "\tmem:" in line
        ]
        if status.returncode != 0 or len(counts) != len(batch):
            print(status.stderr, file=sys.stderr)
            return 1
        for (name, _), count in zip(batch, counts, strict=True):
            print(f"{int(count):>14}  {name}")
    return 0


def selftest(_: argparse.Namespace) -> int:
    assert simplify("void nyav2::avx512::(anonymous namespace)::taps<6>(nyav2::View<int>)") == (
        "avx512::taps<>"
    )
    assert simplify("svt_aom_sad_16b_kernel") == "svt_aom_sad_16b_kernel"
    assert simplify("nyav2::Model::parse[abi:cxx11](std::span<unsigned char const>)") == (
        "Model::parse[abi:cxx11]"
    )
    chains = [
        "   100 \n",
        "\t  1 nyav2::avx512::sad(nyav2::View)\n",
        "\t  2 nyav2::(anonymous namespace)::RateControl::run_unit()\n",
        "\t  3 main\n",
        "\n",
        "   50 \n",
        "\t  1 nyav2::subpel_search(nyav2::SearchBlock)\n",
        "\n",
        "   25 \n",
        "\t  1 nyav2::deeper()\n",
        "\t  2 nyav2::mystery()\n",
        "\n",
    ]
    leaves = [
        "   100   1 nyav2::avx512::sad(nyav2::View) (/tmp/nyav2enc)\n",
        "   50    1 nyav2::avx512::sad(nyav2::View) (/tmp/nyav2enc)\n",
        "   25    1 nyav2::mystery() (/tmp/nyav2enc)\n",
    ]
    assert leaf_name("  7  1f [unknown] (/usr/lib64/libc.so.6)") == "[libc]"
    assert leaf_name("  7  1f [unknown] ([kernel.kallsyms])") == "[kernel]"
    stacks = fold(chains, leaves)
    assert stacks == {
        "main;RateControl::run_unit;avx512::sad": 100,
        "subpel_search;avx512::sad": 50,
        "mystery": 25,
    }, stacks
    assert classify("main;RateControl::run_unit;avx512::sad", NYAV2_RULES) == TEMPORAL_FILTER
    assert classify("subpel_search;avx512::sad", NYAV2_RULES) == SUB_SAMPLE
    assert classify("mystery", NYAV2_RULES) == OTHER
    assert classify("main;mctf_frame;svt_aom_sad_16b_kernel", SVT_RULES) == TEMPORAL_FILTER
    assert classify("svt_kernel_dispatcher_run;md_stage_3;svt_av1_fwd_txfm2d_8x8_avx2", SVT_RULES) == FORWARD_TRANSFORM
    assert rules_for({"a;svt_x": 3, "b": 1}) is SVT_RULES
    assert rules_for({"a;sad": 3}) is NYAV2_RULES
    print("stage_profile selftest passed")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command_name", required=True)
    rec = commands.add_parser("record")
    rec.add_argument("name")
    rec.add_argument("--out", required=True)
    rec.add_argument("--period", type=int, default=2000003)
    rec.add_argument("--event", default="")
    rec.add_argument("--keep-data", action="store_true")
    rec.set_defaults(run=record)
    tab = commands.add_parser("table")
    tab.add_argument("profiles", nargs="+")
    tab.add_argument("--total", action="append", default=[])
    tab.add_argument("--tail", type=int, default=0)
    tab.add_argument("--detail", type=int, default=0)
    tab.add_argument("--tsv", action="store_true")
    tab.set_defaults(run=table)
    cmp = commands.add_parser("compare")
    cmp.add_argument("ours")
    cmp.add_argument("theirs")
    cmp.add_argument("--total", action="append", default=[])
    cmp.set_defaults(run=compare)
    cnt = commands.add_parser("calls")
    cnt.add_argument("function", nargs="+")
    cnt.set_defaults(run=calls)
    commands.add_parser("selftest").set_defaults(run=selftest)
    arguments = sys.argv[1:]
    command: list[str] = []
    if "--" in arguments:
        split = arguments.index("--")
        command = arguments[split + 1 :]
        arguments = arguments[:split]
    args = parser.parse_args(arguments)
    if args.command_name in ("record", "calls"):
        args.command = command
        if not command:
            parser.error("a command is needed after --")
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
