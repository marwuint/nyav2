#!/usr/bin/env python3
"""Check that avmdec and dav2d decode nyav2enc's streams to its reconstruction.

    test/App/encoder_conformance.py --encoder PATH [--avm-dir DIR] [--dav2d PATH] [--sources DIR]
        [--cases FIRST-LAST,...]

Cuts three frames of a 4:2:0 test clip to two sizes, one not a multiple of the superblock size
(176x144) and one not a multiple of 8 (202x118), at 8 and 10 bits. Encodes each at two qp
values, the higher one leaving most transform blocks all-zero, and checks with
tools/conformance.py that both decoders output the encoder's reconstruction, frame by frame.
Two more encodes cover 64x64 superblocks and 256x256 superblocks with 2x2 tiles. These use the
default in-loop filters, deblocking and CDEF.

The in-loop filters get cases of their own, at both sizes and both bit depths, each in one
tile and in 2x2 tiles. Each of these pictures is encoded with every filter off, with each
filter alone in each of its modes, and with all of them, and each filtered reconstruction must
differ from the unfiltered one. One more encode runs every filter inside 2x2 independent tiles
(disable_loopfilters_across_tiles); only avmdec judges it, because dav2d does not implement
that flag.

Mode decision gets cases too: the full policy, a slow preset that tries every partition kind,
the fastest preset, and superblocks sampled for a full search (the decision log must mark some
and not others). Plain rounding, the fast trellis on the exact rate model, TCQ and parity
hiding get a case each, the two tools also in the full search. A preset run records its decision map; replaying the map must give the same
stream, even with a full fallback that would change it if the map missed a decision. The same
map is also replayed at another qp (a stale map) and at another picture size (ignored), and
garbled: every answer replaced by random bytes and a random coarse layer added. Decoders judge
every one of these streams.

Inter frames get cases of their own: random access at 2 to 5 layers with closed and open GOPs
and several key intervals, low delay, one and seven references, the three kinds of saved CDFs
in 2x2 tiles, and every in-loop filter, at both bit depths and odd frame counts. Panned cuts,
whose window moves over the clip, make the vectors at the picture edges point outside the
reference picture; the fastest and the slowest preset and the full policy search inter blocks
too. A cut of another clip, a street scene, codes compounds and skip mode where the final pass
codes cached decisions next to other neighbours than the search saw. Both decoders must
output the reconstruction in display order.

Each intra tool is forced on at both sizes and bit depths, on a cut of a textured clip whose
chroma is rebuilt to need the tool; the decision log must show the search choosing it. The
tool also gets a case on the clip as it is, one in the full search, and a recorded decision
map replayed and garbled with the tool on.

Delta q gets cases driven by decision maps that hold only random superblock quantizer offsets:
in 2x2 tiles, where CurrentQIndex starts again at each tile; in low delay with 64x64
superblocks at a high qp, most of them skipped whole and so reading no delta; in key frames at
any offset, clipped at quantizer index 1 and at MaxQ; and with every in-loop filter, where
deblocking reads each block's quantizer index. Such a map must change the stream, and with
--delta-q 0 must not.

The filter searches get cases: the search of the deblocking offsets and the search of the CDEF
strengths, each alone and both at every level, in key frames and in inter frames, in tiles and
with the other filters on. Each stream must differ from the one the configured parameters give.

Rate control gets a case for each mode: a target bitrate in random access, without a lookahead
and with one, a cap on the constant quantizer, and a constant bitrate in low delay with a small
buffer. Each must change the stream the constant quantizer gives. Forced key pictures stand in
for scene cuts: inside a mini-GOP, two in a row, in an open GOP and in low delay.

The tools the decoder derives get cases too: the bank of recent vectors in random access and
low delay, in tiles, at presets that read two entries of a vector stack and in the full search;
and chroma transform types in key frames and inter frames, at presets that search
few, the networks' and every luma type. The choices a frame header signals follow: each
interpolation filter for every inter frame and the filter chosen by comparison, then a signalled
primary reference with each way of saving CDFs.

The last cases combine tools. Matched controls exercise palettes on separate chroma
trees, segmentation with all filter searches, and TIP after a detected scene cut.
The pair matrix takes the preset switches and speed levels from --help. Each pair
appears together, apart in both orders, and off.

Every stream is encoded at 1, 2 and 32 threads, and the three streams, the three
reconstructions, and any decision maps and logs must be byte-identical. Cases run side by side,
one per four cores.

Exits 0 when everything matches, 1 on a mismatch, 2 on a harness error, and 77 (a skip to
meson) when avmdec, dav2d or a clip is missing.
"""

from __future__ import annotations

import argparse
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "tools"))
# Importing from tools/ must not leave a __pycache__ in the checkout.
sys.dont_write_bytecode = True

import conformance  # noqa: E402

CLIP = "blue_sky_1080p25-48f-10b.y4m"
FRAMES = 3
ALL_INTRA = ["--keyint", "1"]
# The full search. It tries every kernel of every secondary transform set on each block (352 s
# at 72x40), so the cases that check other tools with it turn IST off; IST has a case of its
# own.
FULL = ["--policy", "full", "--sb-size", "64", "--ist", "0"]
THREADS = (1, 2, 32)
# Cases encoded at the same time.
WORKERS = max(1, (os.cpu_count() or 4) // 4)
# qp 63 keeps most blocks coded; at qp 255 about 95% of the transform blocks are all-zero.
QPS = (63, 255)
SIZES = ((176, 144), (202, 118))


# Options of each set of in-loop filters, beyond the defaults (deblocking and CDEF on).
ALL_FILTERS = [
    "--deblock-delta-q", "2,-3,4,-1",
    "--cdef-strengths", "6.2.3.1,0.0.0.0,15.4.7.4,3.1.0.2",
    "--ccso", "1",
    "--gdf", "1", "--gdf-per-block", "1", "--gdf-qc", "2", "--gdf-scale", "2",
    "--lr", "1",
]
NO_DEBLOCK_OR_CDEF = ["--deblock", "0", "--cdef", "0"]
NO_FILTER = [*NO_DEBLOCK_OR_CDEF, "--lr", "0"]
FILTER_SETS = {
    "off": NO_FILTER,
    "deblock": ["--lr", "0", "--cdef", "0", "--deblock-delta-q", "3,-2,5,-7"],
    "cdef": ["--lr", "0", "--deblock", "0", "--cdef-damping", "5", "--cdef-strengths", "6.2.3.1,0.0.0.0,15.4.7.4"],
    "ccso edge": [*NO_FILTER, "--ccso", "1", "--ccso-modes", "edge,edge,edge"],
    "ccso band": [*NO_FILTER, "--ccso", "1", "--ccso-modes", "band,band,band"],
    "gdf": [*NO_FILTER, "--gdf", "1", "--gdf-qc", "3", "--gdf-scale", "3"],
    "gdf per block": [*NO_FILTER, "--gdf", "1", "--gdf-per-block", "1", "--gdf-qc", "3", "--gdf-scale", "3"],
    "lr": [*NO_DEBLOCK_OR_CDEF, "--lr", "1", "--lr-types", "switchable,wiener,wiener"],
    "lr pc-wiener": [*NO_DEBLOCK_OR_CDEF, "--lr", "1", "--lr-types", "pc-wiener,none,wiener"],
    "all": ALL_FILTERS,
}
# The pictures the filter sets are checked on: every size and bit depth, in one tile and in
# 2x2 tiles. At this qp deblocking and GDF change many samples; at 63 they change few or none.
TILINGS = (["--sb-size", "128"], ["--sb-size", "64", "--tile-rows", "2", "--tile-columns", "2"])
FILTER_PICTURES = tuple((size, depth, tiles) for size in SIZES for depth in (8, 10) for tiles in TILINGS)
FILTER_QP = 150
BOTH = ("avmdec", "dav2d")
# A seed that samples the second of the two superblocks of a 72x40 picture and not the first, at
# 500 per mille (see full_search_sampled in Codec/mode_decision.cpp).
SAMPLE_SEED = "3"


@dataclass
class Case:
    size: tuple[int, int]
    depth: int
    qp: int
    extra: list[str]
    frames: int = FRAMES
    # The decoders that judge the stream.
    judges: tuple[str, ...] = BOTH
    # Control case without the tool under test, whose reconstruction this one's must differ from.
    unfiltered: int | None = None
    # The case whose recorded decision map `{map_in}` names, garbled first if `garble`.
    map_from: int | None = None
    garble: bool = False
    # The case whose stream this one's must equal.
    same_stream_as: int | None = None
    # The decision log must mark some superblocks as sampled for a full search, and not all.
    sampled: bool = False
    # Luma samples (even) the cut's window moves right and down per frame.
    pan: tuple[int, int] | None = None
    # With a pan: every frame is the first frame's window moved, its edge repeated beyond it.
    edges: bool = False
    # The clip the case cuts, and the top left corner (luma samples, even) of its window in the
    # first frame: the top left of the picture, or with a pan the middle.
    clip: str = CLIP
    origin: tuple[int, int] | None = None
    # The cut's chroma replaced by a function of its luma, "line" or "curve" (see
    # chroma_from_luma).
    chroma_from_luma: str = ""
    # Replace one picture with white and repeat its predecessor directly after it.
    flash: int | None = None
    # Repeat a textured flash for two pictures, then return to the original.
    repeated_flash: bool = False
    # A moving four-colour pattern, or a hard cut from texture to uniform grey.
    screen: bool = False
    cut_at: int | None = None
    # Decision kinds of the log, each with values one of which some decision of that kind must
    # choose.
    chooses: tuple[tuple[str, range], ...] = ()
    # `{map_in}` is a map of superblock quantizer offsets only, for every frame: (superblock
    # size, step, largest offset); offsets are random multiples of the step.
    qindex_map: tuple[int, int, int] | None = None
    # The case whose stream this one's must differ from.
    differs_from: int | None = None
    # Every frame is a blend of the cut's first frame and that frame upside down: the weight of
    # the second in each frame, of 16 (see faded).
    fade: tuple[int, ...] = ()
    # The pictures between the first and the last are the first picture on one side of a
    # slanted line and the last picture, which is the first upside down, on the other (see
    # divided).
    divided: bool = False
    zoom: bool = False
    brighten: bool = False
    # The case whose stream this one's must be smaller than.
    smaller_than: int | None = None


def cases() -> list[Case]:
    """Every stream, in order; a filter case comes after its unfiltered case."""
    matrix = [Case(size, depth, qp, ALL_INTRA) for size in SIZES for depth in (8, 10) for qp in QPS]
    matrix.append(Case((176, 144), 10, QPS[0], [*ALL_INTRA, "--sb-size", "64"]))
    matrix.append(Case((176, 144), 8, QPS[0], [*ALL_INTRA, "--sb-size", "256", "--tile-rows", "2", "--tile-columns", "2"]))
    for size, depth, tiles in FILTER_PICTURES:
        unfiltered = len(matrix)
        for name, options in FILTER_SETS.items():
            matrix.append(
                Case(size, depth, FILTER_QP, [*ALL_INTRA, *tiles, *options], unfiltered=None if name == "off" else unfiltered)
            )
    size, depth, tiles = (202, 118), 8, TILINGS[1]
    matrix.append(
        Case(size, depth, FILTER_QP, [*ALL_INTRA, *tiles, *ALL_FILTERS, "--independent-tiles", "1"], judges=("avmdec",))
    )
    matrix += decision_cases(len(matrix))
    # Replay the pruning hints, including an early end to the partition list.
    # At preset 8 the primary transform list is fixed for each inter map key.
    fast = ["--preset", "8", "--speed-feature", "intra_rank_pruning=2",
            "--speed-feature", "partition_shape_pruning=2", "--speed-feature", "ref_sad_pruning=2",
            "--speed-feature", "partition_flat_exit=2", "--speed-feature", "tx_bound_pruning=2",
            "--speed-feature", "ist_group_pruning=2"]
    clip, origin = TEXTURE
    record = len(matrix)
    matrix += [
        Case((202, 118), 10, 145, [*fast, "--decision-map-out", "{map_out}"],
             frames=5, clip=clip, origin=origin),
        Case((202, 118), 10, 145, ["--preset", "8", "--decision-map-in", "{map_in}", "--map-fallback", "full"],
             frames=5, clip=clip, origin=origin, map_from=record, same_stream_as=record),
    ]
    matrix += inter_cases(len(matrix))
    matrix += inter_tool_cases(len(matrix))
    matrix += intra_tool_cases(len(matrix))
    matrix += lookahead_cases(len(matrix))
    matrix += quantizer_cases(len(matrix))
    matrix += rate_cases(len(matrix))
    street_off = len(matrix)
    matrix += derived_tool_cases(street_off)
    matrix += frame_choice_cases(street_off)
    matrix += filter_search_cases(len(matrix))
    # The searches must actually select a filter. Test each against an unfiltered
    # reconstruction and the full chain on tile boundaries.
    for depth in (8, 10):
        off = len(matrix)
        matrix.append(Case((176, 144), depth, FILTER_QP, NO_FILTER, frames=5))
        for feature in ("ccso_level=3", "restoration_level=3", "gdf_level=2"):
            matrix.append(Case((176, 144), depth, FILTER_QP, [*NO_FILTER, "--speed-feature", feature],
                               frames=5, unfiltered=off))
    searches = ["--speed-feature", "ccso_level=2", "--speed-feature", "restoration_level=2",
                "--speed-feature", "gdf_level=2"]
    matrix.append(Case((202, 118), 10, FILTER_QP, [*TILINGS[1], *searches], frames=9, pan=(6, 2)))
    matrix.append(Case((176, 144), 8, FILTER_QP, [*TILINGS[1], *searches, "--independent-tiles", "1"],
                       frames=5, judges=("avmdec",)))
    # Both intra streams signal enable_cctx. Only the second searches rotations on the
    # anticorrelated chroma, so a change proves that the decision reached the stream.
    clip, origin = TEXTURE
    cctx = [*ALL_INTRA, "--cfl", "0", "--mhccp", "0", "--speed-feature"]
    control = len(matrix)
    matrix += [
        Case((176, 144), 10, QPS[0], [*cctx, "cctx_level@inter=1"],
             clip=clip, origin=origin, chroma_from_luma="line"),
        Case((176, 144), 10, QPS[0], [*cctx, "cctx_level=1"],
             clip=clip, origin=origin, chroma_from_luma="line", differs_from=control),
        Case((202, 118), 8, QPS[0], ["--speed-feature", "cctx_level=2", "--rate-model", "exact"],
             frames=5, clip=clip, origin=origin),
        # A rotated pair must use the same derived primary type as independent U and V.
        Case((176, 144), 10, QPS[0], ["--preset", "6", "--speed-feature", "cctx_level=2",
              "--chroma-tx-types", "1", "--ref-mv-bank", "1"], frames=5, clip=clip, origin=origin),
    ]
    # Turn off intra IST so that only an inter block can choose a secondary kernel.
    inter_ist = ["--ist", "0", "--speed-feature", "inter_ist_level=1", "--decision-log", "{log}"]
    matrix += [
        Case((176, 144), 10, 125, inter_ist, frames=5, clip=clip, origin=origin,
             chooses=(("ist", range(1)), ("ist", range(1, 2)), ("ist", range(2, 3)))),
        Case((202, 118), 8, FILTER_QP, [*inter_ist, "--quantizer", "trellis"], frames=5),
    ]
    # Preset 8's inter DCT and identity never use DDT. Allow ADST in both streams
    # and check a change to the reconstructed pictures, beyond the sequence flag.
    adst = ["--speed-feature", "tx_type_level@inter=2"]
    control = len(matrix)
    matrix += [
        Case((176, 144), 10, QPS[0], adst, frames=5, clip=clip, origin=origin),
        Case((176, 144), 10, QPS[0], [*adst, "--inter-ddt", "1"],
             frames=5, clip=clip, origin=origin, unfiltered=control),
        Case((202, 118), 8, FILTER_QP, ["--speed-feature", "tx_type_level@inter=3",
             "--inter-ddt", "1", "--speed-feature", "inter_ist_level=1",
             "--speed-feature", "cctx_level=1"], frames=5),
    ]
    # At preset 8 intra searches stop at SPLIT. A four- or five-way partition
    # in the log must therefore come from an inter residual.
    matrix.append(Case((176, 144), 10, QPS[0],
                       ["--speed-feature", "inter_tx_partition_level=3", "--decision-log", "{log}"],
                       frames=5, clip=clip, origin=origin, chooses=(("tx_partition", range(4, 8)),)))
    large = ["--sb-size", "128", "--speed-feature", "large_blocks=2"]
    for depth in (8, 10):
        matrix.append(Case((192, 192), depth, 125, [*large, *ALL_FILTERS], frames=5))
    sb256 = ["--sb-size", "256", "--preset", "12"]
    matrix.append(Case((384, 264), 10, 125, [*sb256, "--tile-columns", "2", "--tile-rows", "2", *ALL_FILTERS], frames=5))
    matrix.append(Case((520, 272), 8, 165, [*sb256, "--speed-feature", "large_blocks=1"], frames=5))
    # Levels 2 and 3 write the same sequence flags. Their streams must
    # differ when level 3 forces an intra region in an inter picture.
    for depth in (8, 10):
        for level in (1, 2, 3):
            options = ["--sdp", str(level), "--sb-size", "64" if level == 1 else "128",
                       "--cfl", "1", "--mhccp", "1", "--preset", "10"]
            matrix.append(Case((176, 144), depth, 125, [*options, *ALL_FILTERS], frames=4,
                               clip=TEXTURE[0], origin=TEXTURE[1], chroma_from_luma="curve",
                               differs_from=len(matrix) - 1 if level == 3 else None))
    # The shared search and the separate chroma tree can ask for different
    # chroma modes and CfL choices on the same rectangle.
    record = len(matrix)
    sdp = [*sb256, "--sdp", "3", "--cfl", "1", "--mhccp", "1"]
    matrix.append(Case((384, 256), 10, 145, [*sdp, "--decision-map-out", "{map_out}"], frames=3, clip=TEXTURE[0]))
    matrix.append(Case((384, 256), 10, 145, [*sdp, "--decision-map-in", "{map_in}", "--map-fallback", "full"],
                       frames=3, clip=TEXTURE[0], map_from=record, same_stream_as=record))
    # A key picture uses 128x128 superblocks. The five search passes for
    # the inter pictures have two rows of 256x256 superblocks instead of three.
    off = len(matrix)
    big = [*sb256, "--speed-feature", "large_blocks=2"]
    matrix.append(Case((384, 264), 10, FILTER_QP, [*big, *NO_FILTER],
                       frames=5, clip=TEXTURE[0], origin=TEXTURE[1]))
    matrix.append(Case((384, 264), 10, FILTER_QP,
                       [*big, *searches, "--speed-feature", "deblock_level=2", "--speed-feature", "cdef_level=3"],
                       frames=5, clip=TEXTURE[0], origin=TEXTURE[1], unfiltered=off))
    # CCTX pairs U and V in a large leaf's first chunk or on the chroma walk.
    for tools in (big, sdp):
        matrix.append(Case((256, 192), 10, 125, [*tools, "--speed-feature", "cctx_level=1"],
                           frames=3, clip=clip, origin=origin, chroma_from_luma="line"))
    # AQ combines up to four analysis cells for each inter superblock.
    # Force the segment map on both the shared and the separate luma walk.
    for tools in (big, sdp):
        opts = [*tools, "--aq", "1", "--qm", "1", "--chroma-q", "-6"]
        for extra in ([], ["--aq-segments", "on"]):
            matrix.append(Case((384, 264), 10, 145, [*opts, *extra], frames=5,
                               clip=clip, origin=origin, differs_from=len(matrix) - 1 if extra else None))
    matrix.append(Case((384, 264), 10, 145,
                       [*sb256, "--hierarchical-levels", "3", "--lookahead", "8",
                        "--tf", "1", "--tpl", "1", "--tpl-bounded", "1"],
                       frames=9, clip=clip, origin=origin))
    # In each inter row the second tile starts with empty banks and
    # carries both banks to its next superblock.
    matrix.append(Case((640, 288), 10, 145,
                       [*sb256, "--tile-columns", "2", "--ref-mv-bank", "1", "--warp-mv", "1",
                        "--warp-delta", "1", "--warp-extend", "1", "--speed-feature", "large_blocks=1",
                        "--speed-feature", "primary_ref_search=3", "--speed-feature", "inter_frame_filter=6",
                        "--hierarchical-levels", "3", "--tip", "1", "--inter-intra", "1"],
                       frames=9, clip=clip, origin=origin))
    matrix.append(Case((176, 144), 10, 125,
                       ["--sb-size", "256", "--sdp", "3", "--preset", "6", "--chroma-tx-types", "1",
                        "--speed-feature", "cctx_level=1", "--ref-mv-bank", "1"],
                       frames=3, clip=clip, origin=origin, chroma_from_luma="curve"))
    return matrix


def pair_states(count: int) -> list[list[int]]:
    """Cover both values of every pair together, then apart in each order.

    Two column numbers differ in some bit. That bit's row and its inverse
    give 01 and 10. The uniform rows give 00 and 11.
    """
    rows = [[0] * count, [1] * count]
    for bit in range((count - 1).bit_length()):
        row = [(column >> bit) & 1 for column in range(count)]
        rows.extend((row, [1 - value for value in row]))
    for a, b in combinations(range(count), 2):
        if len({(row[a], row[b]) for row in rows}) != 4:
            raise conformance.HarnessError(f"missing feature combination for columns {a} and {b}")
    return rows


def pair_cases(first: int, help_text: str) -> list[Case]:
    """Cross every preset tool switch with every public speed level and each other."""
    switches = [line.split()[0] for line in help_text.splitlines() if "the preset decides without it" in line]
    levels = re.findall(r"^  (\w+) +0 to (\d+)$", help_text, re.MULTILINE)
    limit = re.search(r"up to (\d+) overrides", help_text)
    if not switches or not levels or not limit:
        raise conformance.HarnessError("missing tool switches or speed features in --help")
    # Two groups at a time respect the command line's limit. Each pair of
    # levels occurs together in at least one group combination.
    width = int(limit[1]) // 2
    groups = [levels[i:i + width] for i in range(0, len(levels), width)]
    if len(groups) == 1:
        groups.append([])
    matrix = []
    options = [(flag, "0", "1") for flag in switches + [
        "--palette", "--intrabc", "--fsc", "--inter-ddt", "--qm", "--aq", "--tpl-bounded",
        "--scd", "--scene-transitions", "--adaptive-mini-gop",
    ]]
    options += [("--sdp", "0", "3"), ("--aq-segments", "off", "on")]
    for batch, (left, right) in enumerate(combinations(groups, 2)):
        # Include a compound search and a non-empty lookahead in the first batch.
        preset = "8" if batch == 0 else "12"
        overrides = [(name, "0", str(min(2, int(maximum)))) for name, maximum in left + right]
        features = [*options, *overrides]
        base = first + len(matrix)
        for row in pair_states(len(features)):
            args = ["--preset", preset, "--hierarchical-levels", "3", "--screen-content", "force"]
            for state, (name, off, on) in zip(row, features, strict=True):
                value = on if state else off
                args.extend((name, value) if name.startswith("--") else ("--speed-feature", f"{name}={value}"))
            matrix.append(Case((176, 144), 10, 145, args, frames=5, clip=TEXTURE[0], origin=TEXTURE[1],
                               differs_from=base if any(row) else None))
    return matrix


def cross_tool_cases(first: int) -> list[Case]:
    """Matched controls show that the searches actually change these combinations."""
    screen = ["--preset", "12", "--screen-content", "force", "--sb-size", "64", "--sdp", "3"]
    tiles = ["--preset", "12", "--sb-size", "256", "--tile-columns", "2", "--tile-rows", "2",
             "--hierarchical-levels", "3", "--qm", "1", "--aq", "1", "--speed-feature", "primary_ref_search=3"]
    filters = ["--speed-feature", "deblock_level=2", "--speed-feature", "cdef_level=3",
               "--speed-feature", "ccso_level=2", "--speed-feature", "restoration_level=2",
               "--speed-feature", "gdf_level=2"]
    tip = ["--preset", "12", "--hierarchical-levels", "2", "--tip", "1", "--scd", "1",
           "--speed-feature", "cdef_level=0"]
    clip, origin = TEXTURE
    primary = ["--preset", "8", "--hierarchical-levels", "3", "--sb-size", "64", "--aq", "1",
               "--aq-segments", "on", "--speed-feature"]
    reuse = ["--preset", "8", "--hierarchical-levels", "3", "--global-motion", "1",
             "--speed-feature", "temporal_reuse@inter=1", "--speed-feature", "temporal_reuse@high=2",
             "--speed-feature", "partition_evidence=2", "--speed-feature", "partition_refinement@high=4"]
    return [
        Case((176, 144), 10, 145, [*screen, "--palette", "0"], frames=5, screen=True),
        Case((176, 144), 10, 145, [*screen, "--palette", "1"], frames=5, screen=True, smaller_than=first),
        Case((384, 264), 10, 145, [*tiles, "--aq-segments", "on"], frames=5, clip=clip, origin=origin),
        Case((384, 264), 10, 145, [*tiles, *filters, "--aq-segments", "off"], frames=5, clip=clip, origin=origin),
        Case((384, 264), 10, 145, [*tiles, *filters, "--aq-segments", "on"], frames=5, clip=clip, origin=origin,
             unfiltered=first + 2, differs_from=first + 3),
        Case((176, 144), 10, 145, [*tip, "--tip-output", "0"], frames=9, clip=clip, origin=origin, cut_at=4),
        Case((176, 144), 10, 145, [*tip, "--tip-output", "1"], frames=9, clip=clip, origin=origin, cut_at=4,
             smaller_than=first + 5),
        # A forced alternative recodes the tile from a different segment predictor.
        Case((176, 144), 10, 125, [*primary, "primary_ref_search=0"], frames=9, clip=clip, origin=origin),
        Case((176, 144), 10, 125, [*primary, "primary_ref_search=3"], frames=9, clip=clip, origin=origin,
             differs_from=first + 7),
        # Lower layers publish their history before the higher layers use it.
        Case((256, 192), 10, 145, reuse, frames=17, clip=clip, origin=origin, pan=(2, 0)),
    ]


def quantizer_cases(first: int) -> list[Case]:
    """Quantizer controls on and off, with the index of the first case for comparisons."""
    matrix: list[Case] = []
    for depth in (8, 10):
        opts = ["--sb-size", "64", "--tile-columns", "2"]
        plain = first + len(matrix)
        matrix.append(Case((202, 118), depth, 125, opts))
        matrix.append(Case((202, 118), depth, 125, [*opts, "--aq", "1"], differs_from=plain))
    opts = ["--sb-size", "64", "--hierarchical-levels", "3", "--tf", "1"]
    plain = first + len(matrix)
    matrix.append(Case((256, 144), 10, 125, opts, frames=9, pan=(8, 2)))
    matrix.append(Case((256, 144), 10, 125, [*opts, "--tpl-bounded", "1"], frames=9,
                       pan=(8, 2), differs_from=plain))
    for depth in (8, 10):
        opts = ["--sb-size", "64", "--tile-columns", "2", "--aq", "1"]
        plain = first + len(matrix)
        matrix.append(Case((202, 118), depth, 125, opts, frames=5))
        matrix.append(Case((202, 118), depth, 125, [*opts, "--aq-segments", "on"], frames=5, differs_from=plain))
    matrix.append(Case((202, 118), 10, 165, ["--aq-segments", "auto", "--sb-size", "64"], frames=5))
    for depth, tool, quantizer in ((8, "tcq", "block-search"), (10, "tcq", "trellis"),
                                   (10, "parity-hiding", "fast-trellis"), (8, "none", "rounding")):
        opts = ["--coefficient-tool", tool, "--quantizer", quantizer, "--aq", "1", "--sb-size", "64"]
        plain = first + len(matrix)
        matrix.append(Case((176, 144), depth, 125, opts))
        matrix.append(Case((176, 144), depth, 125, [*opts, "--qm", "1"], differs_from=plain))
    for depth in (8, 10):
        opts = ["--sb-size", "64", "--aq", "1"]
        plain = first + len(matrix)
        matrix.append(Case((202, 118), depth, 125, opts))
        matrix.append(Case((202, 118), depth, 125, [*opts, "--chroma-q", "-8"], differs_from=plain))
        matrix.append(Case((202, 118), depth, 125, [*opts, "--q-deltas", "-3,6,9,-5,-12"], differs_from=plain))
        matrix.append(Case((202, 118), depth, 125, [*opts, "--q-deltas", "3,0,-12,7,24",
                                                  "--qm", "1", "--aq-segments", "on"]))
    return matrix


# A textured window of a clip, for the intra tools' content.
TEXTURE = ("crowd_run_1080p50-48f-10b.y4m", (800, 500))
# The chroma from luma choices: UV_CFL_PRED in the decision log's chroma_mode decisions, and
# the derived alpha and the explicit alphas in its cfl decisions (cfl_choice_index in
# Codec/candidate_policy.hpp).
CHOOSES_CFL = (("chroma_mode", range(13, 14)), ("cfl", range(0, 1)), ("cfl", range(4, 293)))
# The multi-hypothesis directions in the cfl decisions.
CHOOSES_MHCCP = (("chroma_mode", range(13, 14)), ("cfl", range(1, 2)), ("cfl", range(2, 4)))
# A reference line past the nearest in the mrl decisions, and a line past the second.
CHOOSES_MRL = (("mrl", range(1, 4)),)
CHOOSES_FAR_MRL = (("mrl", range(2, 4)),)
# A secondary transform in the ist decisions (on DCT_DCT below 21, on ADST_ADST from 21 to
# 41; 42 is none), and one of DCT_DCT from a set past the most probable.
CHOOSES_IST = (("ist", range(0, 42)),)
CHOOSES_IST_SETS = (("ist", range(3, 21)),)


def intra_tool_cases(first: int) -> list[Case]:
    """The intra tools, each forced on; `first` is the index of the first."""
    clip, origin = TEXTURE
    one = [*ALL_INTRA, "--frames", "1"]
    cfl = [*ALL_INTRA, "--cfl", "1"]
    record = first + 6
    matrix = [
        Case(size, depth, QPS[0], [*cfl, "--decision-log", "{log}"], clip=clip, origin=origin,
             chroma_from_luma="line", chooses=CHOOSES_CFL)
        for size in SIZES for depth in (8, 10)
    ]
    matrix += [
        Case((202, 118), 10, FILTER_QP, cfl),
        Case((72, 40), 8, QPS[0], [*FULL, "--cfl", "1", *one], clip=clip,
             origin=origin, chroma_from_luma="line"),
        Case((202, 118), 8, QPS[0], [*cfl, "--decision-map-out", "{map_out}"], clip=clip, origin=origin,
             chroma_from_luma="line"),
        Case((202, 118), 8, QPS[0], [*cfl, "--decision-map-in", "{map_in}", "--map-fallback", "full"], clip=clip,
             origin=origin, chroma_from_luma="line", map_from=record, same_stream_as=record),
        Case((202, 118), 8, QPS[0], [*cfl, "--decision-map-in", "{map_in}"], clip=clip, origin=origin,
             chroma_from_luma="line", map_from=record, garble=True),
    ]
    # MHCCP with CfL, which codes cfl_mhccp, and alone, which infers it.
    mhccp = [*cfl, "--mhccp", "1"]
    matrix += [
        Case(size, depth, QPS[0], [*mhccp, "--decision-log", "{log}"], clip=clip, origin=origin,
             chroma_from_luma="curve", chooses=CHOOSES_MHCCP)
        for size in SIZES for depth in (8, 10)
    ]
    matrix += [
        Case((202, 118), 10, QPS[0], [*ALL_INTRA, "--mhccp", "1", "--decision-log", "{log}"], clip=clip,
             origin=origin, chroma_from_luma="curve", chooses=CHOOSES_MHCCP),
        Case((202, 118), 10, FILTER_QP, mhccp),
        Case((72, 40), 8, QPS[0], [*FULL, "--cfl", "1", "--mhccp", "1", *one],
             clip=clip, origin=origin, chroma_from_luma="curve"),
        # The reference stops at the tile's right and bottom edges.
        Case((176, 144), 8, QPS[0], [*mhccp, "--sb-size", "64", "--tile-rows", "2", "--tile-columns", "2"],
             clip=clip, origin=origin, chroma_from_luma="curve"),
    ]
    # Multiple reference lines; preset 4 and the full search try the far ones, and 2x2 tiles cut
    # the UsesMrls neighbours.
    mrls = [*ALL_INTRA, "--mrls", "1"]
    mrl_record = first + len(matrix) + 8
    matrix += [
        Case(size, depth, QPS[0], [*mrls, "--decision-log", "{log}"], clip=clip, origin=origin, chooses=CHOOSES_MRL)
        for size in SIZES for depth in (8, 10)
    ]
    matrix += [
        Case((202, 118), 10, FILTER_QP, [*mrls, "--preset", "8", "--speed-feature", "intra_mrl_level=1",
             "--decision-log", "{log}"], clip=clip, origin=origin, chooses=CHOOSES_MRL),
        Case((202, 118), 10, QPS[0], [*mrls, "--preset", "4", "--decision-log", "{log}"], clip=clip, origin=origin,
             chooses=CHOOSES_FAR_MRL),
        Case((72, 40), 8, QPS[0], [*FULL, "--mrls", "1", *one], clip=clip,
             origin=origin),
        Case((176, 144), 10, QPS[0], [*mrls, "--sb-size", "64", "--tile-rows", "2", "--tile-columns", "2"],
             clip=clip, origin=origin),
        Case((202, 118), 8, QPS[0], [*mrls, "--decision-map-out", "{map_out}"], clip=clip, origin=origin),
        Case((202, 118), 8, QPS[0], [*mrls, "--decision-map-in", "{map_in}", "--map-fallback", "full"], clip=clip,
             origin=origin, map_from=mrl_record, same_stream_as=mrl_record),
    ]
    # Intra secondary transforms; preset 4 tries the three most probable sets, and with MRLS
    # the kernel set follows the line's intraDir.
    ist = [*ALL_INTRA, "--ist", "1"]
    ist_record = first + len(matrix) + 9
    matrix += [
        Case(size, depth, QPS[0], [*ist, "--decision-log", "{log}"], clip=clip, origin=origin, chooses=CHOOSES_IST)
        for size in SIZES for depth in (8, 10)
    ]
    matrix += [
        Case((202, 118), 10, FILTER_QP, ist, clip=clip, origin=origin),
        Case((202, 118), 10, QPS[0], [*ist, "--preset", "4", "--decision-log", "{log}"], clip=clip, origin=origin,
             chooses=CHOOSES_IST_SETS),
        # Every kernel of every set on each block: 352 s at 72x40, so smaller.
        Case((40, 24), 8, QPS[0], ["--policy", "full", "--sb-size", "64", "--ist", "1", *one], clip=clip,
             origin=origin),
        Case((176, 144), 10, QPS[0], [*ist, "--sb-size", "64", "--tile-rows", "2", "--tile-columns", "2"],
             clip=clip, origin=origin),
        Case((176, 144), 8, QPS[0], [*ist, "--mrls", "1", "--preset", "4", "--decision-log", "{log}"], clip=clip,
             origin=origin, chooses=(*CHOOSES_IST, *CHOOSES_MRL)),
        Case((202, 118), 8, QPS[0], [*ist, "--decision-map-out", "{map_out}"], clip=clip, origin=origin),
        Case((202, 118), 8, QPS[0], [*ist, "--decision-map-in", "{map_in}", "--map-fallback", "full"], clip=clip,
             origin=origin, map_from=ist_record, same_stream_as=ist_record),
    ]
    # DIP decisions follow the 61 joint modes. Check that the search actually picks one,
    # including a transposed matrix, and that replay preserves the independent choices.
    dip = ["--dip", "1", "--preset", "8"]
    dip_record = first + len(matrix)
    matrix += [
        Case((202, 118), 10, QPS[0], [*ALL_INTRA, *dip, "--decision-log", "{log}",
             "--decision-map-out", "{map_out}"], clip=clip, origin=origin,
             chooses=(("luma_mode", range(61, 67)), ("luma_mode", range(67, 73)))),
        Case((202, 118), 10, QPS[0], [*ALL_INTRA, *dip, "--decision-map-in", "{map_in}",
             "--map-fallback", "full"], clip=clip, origin=origin, map_from=dip_record,
             same_stream_as=dip_record),
        Case((176, 144), 8, QPS[0], [*dip, "--speed-feature", "intra_dip_level=2",
             "--sb-size", "64", "--tile-columns", "2", "--tile-rows", "2", "--mrls", "1",
             "--decision-log", "{log}"], clip=clip, origin=origin, chooses=(("luma_mode", range(61, 73)),)),
    ]
    # Non-default filters affect the CfL slopes, the MHCCP reference and restoration.
    matrix += [
        Case((176, 144), depth, QPS[0], [*mhccp, "--cfl-filter", index, "--lr", "1",
             "--decision-log", "{log}"], clip=clip, origin=origin, chroma_from_luma="line",
             chooses=(("chroma_mode", range(13, 14)),))
        for index, depth in (("1", 8), ("2", 10))
    ]
    matrix.append(Case((202, 118), 10, QPS[0], ["--cfl-filter", "auto", "--cfl", "1",
                       "--mhccp", "1", "--lr", "1", "--keyint", "2"], clip=clip, origin=origin))
    matrix += [
        Case((176, 144), depth, QPS[0], ["--intra-edges", setting, "--preset", "8",
             "--mrls", "1", "--dip", "1", "--keyint", "2"], clip=clip, origin=origin)
        for setting, depth in (("filter", 8), ("ibp", 10), ("none", 10), ("auto", 8))
    ]
    # Inter-intra uses the sequence's edge settings but always predicts from line zero.
    # Neighbouring intra blocks can still choose a farther line or DIP. With the preset's
    # partition rules alone: under the partition nets no block of this crop takes a farther line.
    matrix.append(Case((202, 118), 10, 125, ["--preset", "6", "--inter-intra", "1", "--intra-edges", "none",
                       "--mrls", "1", "--dip", "1", "--speed-feature", "intra_dip_level=2",
                       "--speed-feature", "partition_model=0",
                       "--decision-log", "{log}"], frames=5, clip=clip, origin=origin,
                       chooses=(*CHOOSES_MRL, ("luma_mode", range(61, 73)))))
    # Separate chroma trees use the selected CfL filter. The luma tree alone codes DIP and MRL.
    for level, sb, index in (("1", "64", "1"), ("3", "256", "2")):
        matrix.append(Case((272, 152), 10, 125, ["--preset", "8", "--sdp", level, "--sb-size", sb,
                           "--cfl", "1", "--cfl-filter", index, "--mrls", "1", "--dip", "1",
                           "--speed-feature", "intra_dip_level=2", "--decision-log", "{log}"],
                           clip=clip, origin=origin, chroma_from_luma="line",
                           chooses=(*CHOOSES_MRL, ("luma_mode", range(61, 73)), ("chroma_mode", range(13, 14)))))
    return matrix


def screen_frames(size: tuple[int, int], count: int) -> list[bytes]:
    """Moving four-colour patches on a neutral chroma background."""
    width, height = size
    frames = []
    for i in range(count):
        luma = [(72, 332, 736, 920)[((x + i) // 5 + y // 7) % 4]
                for y in range(height) for x in range(width)]
        frames.append(struct.pack(f"<{len(luma)}H", *luma) + b"\x00\x02" * (len(luma) // 2))
    return frames


def faded(fmt: conformance.FrameFormat, frames: list[bytes], weights: tuple[int, ...]) -> list[bytes]:
    """A cross-fade from the first 10-bit frame to the same frame upside down: frame i is
    ((16 - weights[i]) * first + weights[i] * flipped + 8) >> 4."""
    first = struct.unpack(f"<{len(frames[0]) // 2}H", frames[0])
    flipped = []
    origin = 0
    for width, height in fmt.planes:
        for row in reversed(range(height)):
            flipped += first[origin + row * width : origin + (row + 1) * width]
        origin += width * height
    return [
        struct.pack(f"<{len(first)}H", *(((16 - w) * a + w * b + 8) >> 4 for a, b in zip(first, flipped)))
        for w in weights
    ]


def zoomed(fmt: conformance.FrameFormat, frames: list[bytes]) -> list[bytes]:
    """Bilinear zoom into the first 10-bit picture by 1/64 per frame."""
    first = struct.unpack(f"<{len(frames[0]) // 2}H", frames[0])
    out = [frames[0]]
    for index in range(1, len(frames)):
        samples = []
        origin = 0
        for width, height in fmt.planes:
            for y in range(height):
                row, v = divmod(y * (64 - index), 64)
                for x in range(width):
                    col, u = divmod(x * (64 - index), 64)
                    i = origin + row * width + col
                    top = first[i] * (64 - u) + first[i + 1] * u
                    bottom = first[i + width] * (64 - u) + first[i + width + 1] * u
                    samples.append((top * (64 - v) + bottom * v + 2048) >> 12)
            origin += width * height
        out.append(struct.pack(f"<{len(first)}H", *samples))
    return out


def divided(fmt: conformance.FrameFormat, frames: list[bytes]) -> list[bytes]:
    """The first 10-bit frame, then frames that hold it left of a slanted line and the same
    frame upside down right of the line, then the frame upside down: a block on the line
    predicts each side from another picture."""
    first = struct.unpack(f"<{len(frames[0]) // 2}H", frames[0])
    flipped = []
    middle = []
    origin = 0
    for width, height in fmt.planes:
        for row in reversed(range(height)):
            flipped += first[origin + row * width : origin + (row + 1) * width]
        for row in range(height):
            # The line runs from 5/8 of the top edge to 3/8 of the bottom edge.
            edge = (5 * width * height - 2 * width * row) // (8 * height)
            start = origin + row * width
            middle += first[start : start + edge] + tuple(flipped[start + edge : start + width])
        origin += width * height
    pack = struct.Struct(f"<{len(first)}H")
    return [pack.pack(*first), *[pack.pack(*middle)] * (len(frames) - 2), pack.pack(*flipped)]


def chroma_from_luma(fmt: conformance.FrameFormat, frames: list[bytes], shape: str) -> list[bytes]:
    """Each 10-bit frame with its chroma replaced by a function of the sum of the 2x2 luma each
    chroma sample sits on: with `shape` "line" U falls and V rises with it, as CfL predicts them;
    with "curve" U and V are parabolas of it, as MHCCP predicts them."""
    (width, height), (chroma_width, chroma_height) = fmt.planes[0], fmt.planes[1]
    out = []
    for frame in frames:
        luma = struct.unpack(f"<{width * height}H", frame[: 2 * width * height])
        sums = [
            luma[2 * y * width + 2 * x] + luma[2 * y * width + 2 * x + 1]
            + luma[(2 * y + 1) * width + 2 * x] + luma[(2 * y + 1) * width + 2 * x + 1]
            for y in range(chroma_height) for x in range(chroma_width)
        ]
        if shape == "line":
            u = [min(max(900 - total // 8, 0), 1023) for total in sums]
            v = [min(max(100 + total // 8, 0), 1023) for total in sums]
        else:
            u = [min(max(150 + total * total // 20000, 0), 1023) for total in sums]
            v = [min(max(850 - total // 16 - total * total // 40000, 0), 1023) for total in sums]
        out.append(frame[: 2 * width * height] + struct.pack(f"<{len(u)}H", *u) + struct.pack(f"<{len(v)}H", *v))
    return out


def lookahead_cases(first: int) -> list[Case]:
    """Delta q and the lookahead's tools; `first` is the index of the first."""
    ra = ["--pred-structure", "ra"]
    ld = ["--pred-structure", "ld"]
    small, odd = (176, 144), (202, 118)
    tiles64 = ["--sb-size", "64", "--tile-rows", "2", "--tile-columns", "2"]
    qmap = ["--decision-map-in", "{map_in}"]
    plain = first
    ra3 = [*ra, "--hierarchical-levels", "3"]
    off = ["--tpl", "0", "--tf", "0"]
    ra_off = first + 7
    ld_off = first + 11
    ra10_off = first + 16
    ld8_off = first + 20
    return [
        # Delta q from decision maps of superblock offsets: steps of 4 (delta_q_res 2) in 2x2
        # tiles, where CurrentQIndex starts again at each tile; the same map with delta q off,
        # which ignores it (the map has nothing else, so the preset's stream).
        Case(odd, 10, QPS[0], [*ra, "--hierarchical-levels", "3", *tiles64], frames=9, pan=(12, 6)),
        Case(odd, 10, QPS[0], [*ra, "--hierarchical-levels", "3", *tiles64, *qmap], frames=9, pan=(12, 6),
             qindex_map=(64, 4, 32), differs_from=plain),
        Case(odd, 10, QPS[0], [*ra, "--hierarchical-levels", "3", *tiles64, *qmap, "--delta-q", "0"], frames=9,
             pan=(12, 6), qindex_map=(64, 4, 32), same_stream_as=plain),
        # Mostly skipped 64x64 superblocks, which read no delta and keep CurrentQIndex, in low
        # delay; steps of 8 (delta_q_res 3).
        Case(small, 8, QPS[1], [*ld, "--hierarchical-levels", "2", "--sb-size", "64", *qmap], frames=7,
             qindex_map=(64, 8, 120)),
        # Any offset (delta_q_res 0), clipped at quantizer index 1 and at MaxQ, in key frames.
        Case(small, 8, 20, [*ALL_INTRA, *qmap], qindex_map=(128, 1, 127)),
        Case(odd, 10, 250, [*ALL_INTRA, "--sb-size", "64", *qmap], qindex_map=(64, 1, 127)),
        # Every in-loop filter at superblock quantizers; deblocking reads each block's.
        Case(odd, 8, FILTER_QP, [*ra, "--hierarchical-levels", "3", *ALL_FILTERS, *qmap], frames=9,
             qindex_map=(128, 2, 40)),
        # The temporal dependency model and the temporal filter, each alone and together, in
        # random access and low delay, against both off. With --tpl-sb 1 the model codes its
        # superblock offsets with delta q, or with --delta-q 0 scales lambdas instead, which
        # must differ; without it, the model sets only picture quantizers.
        Case(small, 8, FILTER_QP, [*ra3, *off], frames=9, pan=(8, 2)),
        Case(small, 8, FILTER_QP, [*ra3, "--tpl", "1", "--tpl-sb", "1", "--tf", "0"], frames=9, pan=(8, 2),
             differs_from=ra_off),
        Case(small, 8, FILTER_QP, [*ra3, "--tpl", "1", "--tpl-sb", "1", "--tf", "0", "--delta-q", "0"], frames=9,
             pan=(8, 2), differs_from=ra_off + 1),
        Case(small, 8, FILTER_QP, [*ra3, "--tpl", "0", "--tf", "1"], frames=9, pan=(8, 2), differs_from=ra_off),
        Case(odd, 10, QPS[0], [*ld, "--hierarchical-levels", "2", *off], frames=7, pan=(6, 2)),
        Case(odd, 10, QPS[0], [*ld, "--hierarchical-levels", "2", "--tpl", "1", "--tf", "1"], frames=7, pan=(6, 2),
             differs_from=ld_off),
        # Both in 2x2 tiles at 10 bits with a lookahead of two pictures, which leaves a base
        # layer picture fewer neighbours; and with no lookahead, where neither runs.
        Case(odd, 10, FILTER_QP, [*ra3, *tiles64, "--tpl", "1", "--tpl-sb", "1", "--tf", "1", "--lookahead", "2"],
             frames=9),
        Case(small, 8, FILTER_QP, [*ra3, "--tpl", "1", "--tf", "1", "--lookahead", "0"], frames=9, pan=(4, 2)),
        Case(small, 8, FILTER_QP, [*ra3, *off, "--lookahead", "0"], frames=9, pan=(4, 2), same_stream_as=first + 14),
        # Each tool alone in random access at 10 bits and in low delay at 10 bits (the model
        # with superblock offsets there), and both in low delay at 8 bits, against both off.
        # The model alone codes a picture finer than the table only where later pictures inherit
        # much of it: the clip's own frames in random access, not a fast pan.
        Case(odd, 10, FILTER_QP, [*ra3, *off], frames=9),
        Case(odd, 10, FILTER_QP, [*ra3, "--tpl", "1", "--tf", "0"], frames=9, differs_from=ra10_off),
        Case(odd, 10, FILTER_QP, [*ra3, "--tpl", "0", "--tf", "1"], frames=9, differs_from=ra10_off),
        Case(odd, 10, QPS[0], [*ld, "--hierarchical-levels", "2", "--tpl", "1", "--tpl-sb", "1", "--tf", "0"],
             frames=7, pan=(6, 2), differs_from=ld_off),
        Case(small, 8, FILTER_QP, [*ld, "--hierarchical-levels", "2", *off], frames=7, pan=(4, 2)),
        Case(small, 8, FILTER_QP, [*ld, "--hierarchical-levels", "2", "--tpl", "1", "--tf", "1"], frames=7, pan=(4, 2),
             differs_from=ld8_off),
        Case(odd, 10, QPS[0], [*ld, "--hierarchical-levels", "2", "--tpl", "0", "--tf", "1"], frames=7, pan=(6, 2),
             differs_from=ld_off),
    ]


def rate_cases(first: int) -> list[Case]:
    """The rate control modes and key pictures in the middle of a stream; `first` is the index
    of the first. A target bitrate (in kbit/s, at the cut's 25 pictures a second) must change
    the stream of the same structure at the constant quantizer."""
    ra3 = ["--pred-structure", "ra", "--hierarchical-levels", "3"]
    ld2 = ["--pred-structure", "ld", "--hierarchical-levels", "2"]
    small, odd = (176, 144), (202, 118)
    ra_crf = first
    ld_crf = first + 4
    matrix = [
        # A target over the stream, without a lookahead and with one that holds two mini-GOPs,
        # and a cap on the constant quantizer's bitrate.
        Case(small, 8, QPS[0], [*ra3, "--lookahead", "0"], frames=17, pan=(4, 2)),
        Case(small, 8, QPS[0], [*ra3, "--lookahead", "0", "--rc", "vbr", "--tbr", "150"], frames=17, pan=(4, 2),
             differs_from=ra_crf),
        Case(small, 8, QPS[0], [*ra3, "--lookahead", "0", "--mbr", "300"], frames=17, pan=(4, 2), differs_from=ra_crf),
        Case(odd, 10, QPS[0], [*ra3, "--lookahead", "16", "--rc", "vbr", "--tbr", "400"], frames=19, pan=(6, 2)),
        # A constant bitrate in low delay, in a buffer of a fifth of a second.
        Case(odd, 10, QPS[0], ld2, frames=13, pan=(6, 2)),
        Case(odd, 10, QPS[0], [*ld2, "--rc", "cbr", "--tbr", "200", "--buf-sz", "200", "--buf-initial-sz", "100",
                               "--buf-optimal-sz", "100"], frames=13, pan=(6, 2), differs_from=ld_crf),
        Case(odd, 10, QPS[0], [*ld2, "--rc", "cbr", "--tbr", "5000", "--cbr-padding", "1"],
             frames=13, pan=(6, 2)),
        Case(odd, 10, QPS[0], [*ld2, "--rc", "cbr", "--tbr", "5000"],
             frames=13, pan=(6, 2), smaller_than=first + 6),
        # Key pictures where a scene cut would place them: inside a mini-GOP, which ends before
        # the key; two in a row; as an open GOP's key, with leading pictures; and in low delay.
        Case(small, 10, QPS[0], [*ra3, "--force-key", "5,6,14"], frames=17, pan=(4, 2)),
        Case(odd, 8, QPS[0], [*ra3, "--keyint", "8", "--open-gop", "1", "--force-key", "5,13"], frames=19),
        Case(small, 8, QPS[1], [*ld2, "--force-key", "3,7"], frames=9),
        # Matched controls for flash handling and shortening a mini-GOP on fast motion.
        Case(small, 10, QPS[0], [*ra3, "--keyint", "4"], frames=9, pan=(4, 2), flash=4),
        Case(small, 10, QPS[0], [*ra3, "--scene-transitions", "1", "--keyint", "4"],
             frames=9, pan=(4, 2), flash=4, differs_from=first + 11),
        Case(small, 8, QPS[0], ["--hierarchical-levels", "4"], frames=17, pan=(12, 4)),
        Case(small, 8, QPS[0], ["--hierarchical-levels", "4", "--adaptive-mini-gop", "1"],
             frames=17, pan=(12, 4), differs_from=first + 13),
        Case(odd, 10, QPS[0], [*ra3, "--lookahead", "16", "--rc", "vbr", "--tbr", "400",
                               "--mbr", "500", "--buf-sz", "160"],
             frames=19, pan=(6, 2), differs_from=first + 3),
        Case(small, 8, QPS[0], [*ra3, "--lookahead", "0", "--rc", "vbr", "--tbr", "150", "--stats-in", "{stats}"],
             frames=17, pan=(4, 2), differs_from=first + 1),
        # With no coding lookahead the saved records still show the return at 6.
        Case(small, 10, QPS[0], [*ra3, "--lookahead", "0", "--rc", "vbr", "--tbr", "150",
                                 "--stats-in", "{stats}", "--scene-transitions", "1"],
             frames=9, pan=(0, 0), repeated_flash=True),
    ]
    forced = first + len(matrix)
    matrix += [
        # A single successor reproduces the former closed keys at 4 and 6.
        # With three successors the live detector can see the return at 6.
        Case(small, 10, QPS[0], [*ra3, "--lookahead", "0", "--scd", "0", "--force-key", "4,6"],
             frames=9, pan=(0, 0), repeated_flash=True),
        Case(small, 10, QPS[0], [*ra3, "--lookahead", "0", "--scd-horizon", "1"],
             frames=9, pan=(0, 0), repeated_flash=True, same_stream_as=forced),
        Case(small, 10, QPS[0], [*ra3, "--lookahead", "0"],
             frames=9, pan=(0, 0), repeated_flash=True, differs_from=forced + 1),
    ]
    # A misplaced index can make an inactive option pass by comparing
    # different clips. Only the options and the comparison may differ.
    def source(case: Case) -> Case:
        return replace(case, extra=[], same_stream_as=None, differs_from=None, smaller_than=None)

    for case in matrix:
        for index in (case.same_stream_as, case.differs_from, case.smaller_than):
            if index is not None and source(case) != source(matrix[index - first]):
                raise conformance.HarnessError(f"rate comparison with case {index} uses different input")
    return matrix


STREET = "old_town_cross_1080p50-48f-10b.y4m"
# Every tool of derived_tool_cases and frame_choice_cases off, whatever the preset says. A case
# that turns one on gives its option after these, and the last one given counts.
TOOLS_OFF = ["--ref-mv-bank", "0", "--chroma-tx-types", "0", "--speed-feature", "inter_frame_filter=0",
             "--speed-feature", "primary_ref_search=0"]


def derived_tool_cases(first: int) -> list[Case]:
    """The tools the decoder derives, each forced on; `first` is the index of the first. The
    street cut codes compounds, skip mode and cached decisions next to other neighbours than the
    search saw; each tool must change its stream."""
    ra = ["--pred-structure", "ra"]
    ld = ["--pred-structure", "ld"]
    tiles = ["--sb-size", "64", "--tile-rows", "2", "--tile-columns", "2"]
    small, odd = (176, 144), (202, 118)
    street = [*ra, "--hierarchical-levels", "3", "--preset", "8", "--sb-size", "64"]
    street_off = first
    bank = ["--ref-mv-bank", "1"]
    chroma = ["--chroma-tx-types", "1"]
    clip, origin = TEXTURE
    return [
        Case((384, 256), 10, 145, [*street, *TOOLS_OFF], frames=9, clip=STREET, origin=(1280, 824)),
        # The bank of recent vectors. It follows the decode order: across the superblocks of a
        # row, from the row above at each superblock, and empty again at each row of each tile.
        # Preset 8 reads two entries of a stack and the full policy every one.
        Case((384, 256), 10, 145, [*street, *TOOLS_OFF, *bank], frames=9, clip=STREET, origin=(1280, 824),
             differs_from=street_off),
        Case((384, 256), 10, 145, [*ld, "--hierarchical-levels", "2", "--preset", "6", *tiles, *bank], frames=7,
             clip=STREET, origin=(1280, 824)),
        Case(odd, 10, QPS[0], [*ra, "--hierarchical-levels", "3", "--preset", "6", "--sb-size", "64", *bank],
             frames=9, pan=(12, 6)),
        Case(small, 8, FILTER_QP, [*ld, "--hierarchical-levels", "2", *tiles, "--refs", "1", *bank], frames=7,
             pan=(-10, 14)),
        Case(small, 8, QPS[0], [*ra, "--hierarchical-levels", "4", "--refs", "7", "--sb-size", "128", *bank],
             frames=13, pan=(4, 2)),
        Case((72, 40), 10, QPS[0], [*ld, "--hierarchical-levels", "1", *FULL, *bank], frames=2, pan=(2, 2)),
        # Chroma transform types (enable_chroma_dctonly off). An inter block's chroma takes its
        # first luma transform's type, so the cases run presets that search luma types: 8 two, 6
        # and 4 the networks', and the full search every type of the set, which reaches the
        # identity and the one-dimensional types and their scans. An intra block's takes the
        # type of its chroma mode: key frames at both depths and sizes, in tiles and with chroma
        # from luma.
        Case((384, 256), 10, 145, [*street, *TOOLS_OFF, *chroma], frames=9, clip=STREET, origin=(1280, 824),
             differs_from=street_off),
        Case(small, 10, QPS[0], [*ra, "--hierarchical-levels", "2", "--preset", "4", "--sb-size", "64", *chroma],
             frames=3, clip=STREET, origin=(1280, 824)),
        Case(small, 8, QPS[0], [*ld, "--hierarchical-levels", "2", "--preset", "6", *tiles, *chroma], frames=3,
             clip=STREET, origin=(1280, 824)),
        Case(odd, 10, FILTER_QP, [*ra, "--hierarchical-levels", "3", "--preset", "6", *chroma], frames=9, pan=(12, 6)),
        *[Case(size, depth, qp, [*ALL_INTRA, *chroma]) for size in SIZES for depth in (8, 10) for qp in QPS],
        Case(small, 10, QPS[0], [*ALL_INTRA, "--preset", "6", *tiles, *chroma], clip=clip, origin=origin),
        Case(odd, 8, QPS[0], [*ALL_INTRA, "--cfl", "1", "--mhccp", "1", *chroma], clip=clip, origin=origin,
             chroma_from_luma="curve"),
        Case((72, 40), 10, QPS[0], [*ld, "--hierarchical-levels", "1", *FULL, *chroma], frames=2, pan=(2, 2)),
    ]


def frame_choice_cases(street_off: int) -> list[Case]:
    """The choices an inter frame's header signals, each forced away from its default;
    `street_off` is the case of the street cut with every one at its default."""
    ra = ["--pred-structure", "ra"]
    ld = ["--pred-structure", "ld"]
    tiles = ["--sb-size", "64", "--tile-rows", "2", "--tile-columns", "2"]
    small, odd = (176, 144), (202, 118)
    street = [*ra, "--hierarchical-levels", "3", "--preset", "8", "--sb-size", "64", *TOOLS_OFF]
    clip, origin = TEXTURE

    def filt(level: int) -> list[str]:
        return ["--speed-feature", f"inter_frame_filter={level}"]

    def primary(level: int) -> list[str]:
        return ["--speed-feature", f"primary_ref_search={level}"]

    return [
        # interpolation_filter. Levels 1 to 3 name EIGHTTAP_SMOOTH, EIGHTTAP_SHARP and BILINEAR
        # for every inter frame, which must change the stream; 4 to 6 compare the first three
        # on a sample of blocks. The cuts move by fractions of a sample, with compounds and skip
        # mode (which keeps its own filter), in tiles and at 8 bits.
        *[Case((384, 256), 10, 145, [*street, *filt(level)], frames=9, clip=STREET, origin=(1280, 824),
               differs_from=street_off) for level in (1, 2, 3)],
        Case((384, 256), 10, 145, [*street, *filt(6)], frames=9, clip=STREET, origin=(1280, 824)),
        Case((384, 256), 10, QPS[0], [*ld, "--hierarchical-levels", "2", "--preset", "6", *tiles, *filt(4)], frames=7,
             clip=STREET, origin=(1280, 824)),
        Case(small, 8, FILTER_QP, [*ra, "--hierarchical-levels", "4", "--refs", "7", "--sb-size", "128", *filt(1)],
             frames=13, clip=clip, origin=origin),
        Case(odd, 10, QPS[0], [*ra, "--hierarchical-levels", "3", "--preset", "6", "--sb-size", "64", *filt(2)],
             frames=5, clip=clip, origin=origin),
        Case(small, 8, QPS[0], [*ld, "--hierarchical-levels", "2", "--preset", "6", *tiles, *filt(5)], frames=5,
             clip=clip, origin=origin),
        # primary_ref_frame. Level 3 signals another inter reference than the decoder derives in
        # every frame that has one, which must change the stream: with the saved CDFs of one
        # tile, of the averaged tiles and of two frames blended, where the signalled reference
        # also changes the one blended with it. Levels 1 and 2 signal one only where its CDFs
        # code the frame in fewer bytes.
        Case((384, 256), 10, 145, [*street, *primary(3)], frames=9, clip=STREET, origin=(1280, 824),
             differs_from=street_off),
        Case(small, 8, QPS[0], [*ra, "--hierarchical-levels", "4", "--refs", "7", "--sb-size", "128",
                                "--cdf-averaging", "frames", *primary(3)], frames=17, clip=clip, origin=origin),
        Case(small, 10, FILTER_QP, [*ra, "--hierarchical-levels", "3", *tiles, "--cdf-averaging", "frames",
                                    *primary(3)], frames=9, clip=clip, origin=origin),
        Case(odd, 10, QPS[0], [*ld, "--hierarchical-levels", "2", *tiles, "--cdf-averaging", "tiles", *primary(3)],
             frames=9, clip=STREET, origin=(1280, 824)),
        Case(odd, 8, QPS[0], [*ra, "--hierarchical-levels", "3", "--cdf-averaging", "off", *primary(3)], frames=9,
             pan=(4, 2)),
        Case(small, 8, QPS[0], [*ra, "--hierarchical-levels", "3", *tiles, "--cdf-averaging", "frames", *primary(2)],
             frames=9, clip=clip, origin=origin),
        Case(odd, 10, FILTER_QP, [*ld, "--hierarchical-levels", "2", *primary(1)], frames=7, pan=(12, 6)),
    ]


def filter_search_cases(first: int) -> list[Case]:
    """Streams whose deblocking offsets and CDEF parameters a search chooses; `first` is the
    index of the first. Each stream must differ from the one the configured parameters give."""
    ra3 = ["--pred-structure", "ra", "--hierarchical-levels", "3"]
    ld2 = ["--pred-structure", "ld", "--hierarchical-levels", "2"]
    tiles = ["--sb-size", "64", "--tile-rows", "2", "--tile-columns", "2"]
    small, odd = (176, 144), (202, 118)

    def levels(deblock: int, cdef: int) -> list[str]:
        return ["--speed-feature", f"deblock_level={deblock}", "--speed-feature", f"cdef_level={cdef}"]

    matrix: list[Case] = []

    def group(size: tuple[int, int], depth: int, qp: int, options: list[str], searches: list[tuple[int, int]],
              **more: object) -> None:
        fixed = first + len(matrix)
        matrix.append(Case(size, depth, qp, [*options, *levels(0, 0)], **more))
        matrix.extend(Case(size, depth, qp, [*options, *levels(*search)], differs_from=fixed, **more)
                      for search in searches)

    # Key frames: each search alone at its widest, and every level of the two together.
    group(odd, 10, FILTER_QP, ALL_INTRA, [(4, 0), (0, 5), (1, 1), (2, 2), (3, 3), (4, 4), (4, 5)])
    group(small, 8, QPS[0], [*ALL_INTRA, *tiles], [(4, 5)])
    # Inter frames, which start from their references' offsets and have skipped blocks: at a
    # high qp whole 64x64 units are skipped and code no cdef_idx without CDEF on skipped blocks.
    group(odd, 10, FILTER_QP, ra3, [(1, 1), (2, 2), (4, 5)], frames=9, pan=(6, 4))
    group(small, 8, QPS[1], [*ld2, "--sb-size", "64"], [(1, 1), (3, 3)], frames=7, pan=(4, 2))
    group(small, 10, 200, [*ra3, *tiles], [(2, 2), (3, 4)], frames=9)
    # A window with sky, most of whose 64x64 units are skipped in the top layer: one picture
    # turns CDEF on skipped blocks off and codes a cdef_idx for 5 of its 28 units only (seen in
    # a trace of the decisions; nothing here asserts it).
    group((416, 240), 10, FILTER_QP, ra3, [(2, 3)], frames=9)
    # With the filters that come after CDEF, which read what the searched ones leave.
    group(odd, 8, FILTER_QP, [*ra3, "--ccso", "1", "--gdf", "1", "--lr", "1"], [(3, 3)], frames=5, pan=(6, 2))
    return matrix


def qindex_map(target: Path, frames: int, size: tuple[int, int], spec: tuple[int, int, int], seed: int) -> None:
    """Writes a file of decision maps with only a superblock layer, random quantizer offsets in
    steps of `spec[1]` up to `spec[2]` and no lambda scale, for `frames` pictures of `size`
    coded in superblocks of `spec[0]`. The layout is append_picture_map's in
    Codec/decision_map.cpp."""
    rng = random.Random(seed)
    sb, step, spread = spec
    mi_rows, mi_cols = (size[1] + 7) // 8 * 2, (size[0] + 7) // 8 * 2
    sb_mi = sb // 4
    superblocks = -(-mi_rows // sb_mi) * -(-mi_cols // sb_mi)
    out = bytearray(b"SVTDMAP2")
    for display in range(frames):
        out += display.to_bytes(8, "little")
        out += b"".join(value.to_bytes(4, "little") for value in (mi_rows, mi_cols, sb_mi))
        out += (0).to_bytes(4, "little")  # cells
        out += superblocks.to_bytes(4, "little")
        for _ in range(superblocks):
            offset = rng.randrange(-(spread // step), spread // step + 1) * step
            out += bytes([255, offset & 0xFF])  # no lambda scale
        out += (0).to_bytes(4, "little")  # motion
        out += (0).to_bytes(4, "little")  # entries
    target.write_bytes(bytes(out))


def inter_cases(first: int) -> list[Case]:
    """Streams with inter frames; `first` is the index of the first. Each option list names the
    structure; the frame counts are odd and leave a short mini-GOP or a short low delay period
    at the end."""
    ra = ["--pred-structure", "ra"]
    ld = ["--pred-structure", "ld"]
    tiles = ["--sb-size", "64", "--tile-rows", "2", "--tile-columns", "2"]
    small, odd = (176, 144), (202, 118)
    record = first + 25
    return [
        Case(small, 8, QPS[0], [*ra, "--hierarchical-levels", "2", "--keyint", "0"], frames=9),
        Case(odd, 10, QPS[0], [*ra, "--hierarchical-levels", "3", "--keyint", "0"], frames=11),
        Case(small, 10, QPS[0], [*ra, "--hierarchical-levels", "4", "--keyint", "8"], frames=21),
        Case(odd, 8, QPS[0], [*ra, "--hierarchical-levels", "5", "--keyint", "0"], frames=21),
        Case(small, 8, QPS[0], [*ra, "--hierarchical-levels", "5", "--keyint", "7"], frames=19),
        # Open GOPs: the pictures before each later key are its leading pictures.
        Case(small, 10, QPS[0], [*ra, "--hierarchical-levels", "4", "--keyint", "8", "--open-gop", "1"], frames=21),
        Case(odd, 8, QPS[0], [*ra, "--hierarchical-levels", "3", "--keyint", "5", "--open-gop", "1"], frames=17),
        Case(small, 10, QPS[1], [*ra, "--hierarchical-levels", "5", "--keyint", "16", "--open-gop", "1"], frames=21),
        # References: the fewest and the most.
        Case(small, 8, QPS[0], [*ra, "--hierarchical-levels", "4", "--refs", "1"], frames=13),
        Case(odd, 10, QPS[0], [*ra, "--hierarchical-levels", "4", "--refs", "7"], frames=13),
        # Low delay, with one layer and with three, and with key pictures.
        Case(small, 10, QPS[0], [*ld, "--hierarchical-levels", "1", "--keyint", "0"], frames=9),
        Case(odd, 8, QPS[0], [*ld, "--hierarchical-levels", "3", "--keyint", "0"], frames=13),
        Case(small, 8, QPS[1], [*ld, "--hierarchical-levels", "2", "--keyint", "5", "--refs", "2"], frames=11),
        # The saved CDFs: the first tile's, blended with a second reference's, and the average.
        Case(small, 10, QPS[0], [*ra, "--hierarchical-levels", "3", *tiles, "--cdf-averaging", "off"], frames=9),
        Case(small, 8, QPS[0], [*ra, "--hierarchical-levels", "3", *tiles, "--cdf-averaging", "frames"], frames=9),
        Case(odd, 10, QPS[0], [*ld, "--hierarchical-levels", "2", *tiles, "--cdf-averaging", "frames"], frames=9),
        Case(odd, 8, QPS[0], [*ra, "--hierarchical-levels", "3", *tiles, "--cdf-averaging", "tiles"], frames=9),
        Case(small, 10, QPS[0], [*ra, "--hierarchical-levels", "3", "--sb-size", "64", "--tile-columns", "3",
                                 "--cdf-averaging", "tiles"], frames=9),
        # Every in-loop filter, GDF with the inter frames' networks.
        Case(odd, 10, FILTER_QP, [*ra, "--hierarchical-levels", "3", *ALL_FILTERS], frames=9),
        Case(small, 8, FILTER_QP, [*ld, "--hierarchical-levels", "2", *tiles, *ALL_FILTERS], frames=7),
        # Vectors into the reference's border: forward ones at the right and bottom edges, and
        # in random access backward ones at the left and top edges.
        Case(odd, 10, QPS[0], [*ra, "--hierarchical-levels", "3"], frames=9, pan=(12, 6)),
        Case(small, 8, FILTER_QP, [*ld, "--hierarchical-levels", "2"], frames=7, pan=(-10, 14)),
        Case(odd, 8, QPS[0], [*ra, "--hierarchical-levels", "2", "--sb-size", "64"], frames=5, pan=(36, -30)),
        # The first frame moved with its edge repeated: the blocks along the edge the content
        # leaves predict exactly from the reference's border, right and bottom, then left and top.
        Case(small, 10, QPS[0], [*ld, "--hierarchical-levels", "1"], frames=5, pan=(6, 4), edges=True),
        Case(small, 8, QPS[0], [*ra, "--hierarchical-levels", "2"], frames=5, pan=(-6, -4), edges=True),
        # A decision map of inter pictures, with their references and motion centres: replayed
        # it gives the recorded stream, garbled (motion field included) it still decodes.
        Case(odd, 10, QPS[0], [*ra, "--hierarchical-levels", "3", "--decision-map-out", "{map_out}"], frames=9,
             pan=(12, 6)),
        Case(odd, 10, QPS[0], [*ra, "--hierarchical-levels", "3", "--decision-map-in", "{map_in}", "--map-fallback",
                               "full"], frames=9, pan=(12, 6), map_from=record, same_stream_as=record),
        Case(odd, 10, QPS[0], [*ra, "--hierarchical-levels", "3", "--decision-map-in", "{map_in}"], frames=9,
             pan=(12, 6), map_from=record, garble=True),
        # The inter speed features at their extremes: preset 2 tries seven references, four
        # predictors each and a vector at 1/8 sample (preset 1 adds only a wider window and
        # takes ten times as long in its intra search), preset 13 one reference and one
        # predictor. The full policy searches every reference and predictor exactly.
        Case((72, 40), 10, QPS[0], [*ra, "--hierarchical-levels", "2", "--preset", "2", "--sb-size", "64"],
             frames=3, pan=(4, 2)),
        Case(odd, 8, FILTER_QP, [*ra, "--hierarchical-levels", "3", "--preset", "13"], frames=9, pan=(6, 4)),
        Case((72, 40), 10, QPS[0], [*ld, "--hierarchical-levels", "1", *FULL],
             frames=2, pan=(2, 2)),
        # Street content with compounds and skip mode: in the last picture two skip mode blocks
        # coded from the partition cache see other neighbours than when they were searched, so
        # their reference pair changes (the mode info must store the pair the stream codes).
        Case((384, 256), 10, 145, [*ra, "--hierarchical-levels", "3", "--preset", "8"], frames=9,
             clip="old_town_cross_1080p50-48f-10b.y4m", origin=(1280, 824)),
    ]


# Street content whose blocks choose compounds, for the inter tools.


def inter_tool_cases(first: int) -> list[Case]:
    """Streams with an inter tool forced on by its speed feature, each against the stream
    without it; `first` is the index of the first."""
    ra = ["--pred-structure", "ra", "--hierarchical-levels", "3", "--preset", "8"]
    ld = ["--pred-structure", "ld", "--hierarchical-levels", "2", "--preset", "8"]
    clip, origin = STREET, (1280, 824)
    size = (384, 256)

    def forced(structure: list[str], feature: str, plain: int, frames: int) -> Case:
        return Case(size, 10, 145, [*structure, "--speed-feature", feature], frames=frames, clip=clip,
                    origin=origin, differs_from=plain)

    # A fade in which each picture of a mini-GOP of four is three parts its nearer reference
    # and one part the farther: the weights 12 and 4 predict it, the plain average does not.
    fade = (0, 1, 4, 7, 16)
    cwp = ["--cwp", "1", "--speed-feature", "inter_cwp_level=3"]
    wedge = ["--wedge", "1", "--speed-feature", "inter_wedge_level=3"]
    middle = ["--pred-structure", "ra", "--hierarchical-levels", "2", "--preset", "8", "--scd", "0"]
    refine = ["--refinemv", "1", "--speed-feature", "inter_refinemv_level=3"]
    inferred = ["--refinemv", "1", "--speed-feature", "inter_refinemv_level=1"]
    tiles = ["--sb-size", "64", "--tile-rows", "2", "--tile-columns", "2"]
    # Keep CDEF and the key partition search fixed so the projected references match
    # the repeated picture closely enough to select header-only TIP output.
    repeated = [*middle, "--tip", "1", "--speed-feature", "cdef_level=0",
                "--speed-feature", "partition_shape_pruning@intra=0",
                "--speed-feature", "intra_luma_refine_count@intra=1"]
    return [
        Case(size, 10, 145, ra, frames=9, clip=clip, origin=origin),
        Case(size, 10, 145, ld, frames=7, clip=clip, origin=origin),
        # Joint refinement of compound vectors, at its widest level.
        forced(ra, "inter_joint_search=3", first, 9),
        forced(ld, "inter_joint_search=3", first + 1, 7),
        # Compound weights: every pair and weight tried. Low delay has both references on one
        # side, with the weights 20 and -4.
        Case(size, 10, 145, [*ra, *cwp], frames=9, clip=clip, origin=origin, differs_from=first),
        Case(size, 10, 145, [*ld, *cwp], frames=7, clip=clip, origin=origin, differs_from=first + 1),
        Case((176, 144), 10, 145, ra, frames=5, fade=fade),
        Case((176, 144), 10, 145, [*ra, *cwp], frames=5, fade=fade, smaller_than=first + 6),
        Case((202, 118), 8, QPS[0], [*ra, *cwp, "--sb-size", "64", "--tile-rows", "2", "--tile-columns", "2"],
             frames=9, pan=(12, 6)),
        # Wedge compounds: every pair tried, four wedges each. The middle picture of the divided
        # clip has the picture before left of a line and the picture after right of it. With
        # the temporal vectors on (the default), later pictures read what the wedge blocks
        # saved.
        Case(size, 10, 145, [*ra, *wedge], frames=9, clip=clip, origin=origin, differs_from=first),
        Case(size, 10, 145, [*ld, *wedge], frames=7, clip=clip, origin=origin, differs_from=first + 1),
        Case((176, 144), 10, 145, middle, frames=3, divided=True),
        Case((176, 144), 10, 145, [*middle, *wedge], frames=3, divided=True, smaller_than=first + 11),
        Case((202, 118), 8, QPS[0], [*ra, *wedge, "--sb-size", "64", "--tile-rows", "2", "--tile-columns", "2"],
             frames=9, pan=(12, 6)),
        Case(size, 10, 145, [*ra, "--local-warp", "1"], frames=9, clip=clip, origin=origin, differs_from=first),
        Case(size, 10, 145, [*ra, "--warp-delta", "1"], frames=9, clip=clip, origin=origin, differs_from=first),
        Case(size, 10, 145, [*ld, "--warp-extend", "1"], frames=7, clip=clip, origin=origin, differs_from=first+1),
        Case(size, 10, 145, [*ra, "--warp-mv", "1", "--warp-delta", "1", "--warp-extend", "1",
                             "--local-warp", "1", "--tile-columns", "2", "--sb-size", "64"], frames=9,
             clip=clip, origin=origin),
        Case(size, 10, 125, [*ra, "--warp-mv", "1", "--warp-delta", "1", "--warp-extend", "1"],
             frames=5, clip=clip, origin=origin, zoom=True),
        Case(size, 10, 145, [*ra, "--global-motion", "1"], frames=9, clip=clip, origin=origin, differs_from=first),
        Case(size, 10, 125, [*ra, "--global-motion", "1"], frames=5, clip=clip, origin=origin, zoom=True),
        Case(size, 10, 145, [*ld, "--bawp", "1", "--scd", "0"], frames=5, clip=clip, origin=origin, brighten=True),
        Case(size, 8, 125, [*ra, "--bawp", "1", "--scd", "0", "--sb-size", "64", "--tile-columns", "2"],
             frames=5, clip=clip, origin=origin, brighten=True),
        # The two together: a wedge block codes no weight, its neighbours may.
        Case(size, 10, 145, [*ra, *cwp, *wedge], frames=9, clip=clip, origin=origin, differs_from=first),
        Case(size, 10, 145, [*ra, "--tip", "1"], frames=9, clip=clip, origin=origin, differs_from=first),
        Case((176, 144), 8, 125, ["--preset", "6", "--tip", "1"], frames=5),
        # A repeated picture makes header-only TIP output cheaper than coding its tiles.
        Case((176, 144), 10, 125, repeated, frames=5, fade=(0, 0, 0, 0, 0)),
        Case((176, 144), 10, 125, [*repeated, "--tip-output", "1"],
             frames=5, fade=(0, 0, 0, 0, 0), smaller_than=first + 26),
        Case(size, 10, 145, [*ra, "--tip", "1", "--tip-output", "1", "--inter-intra", "1",
                              "--switchable-filter", "1", "--flex-mvres", "1", "--jmvd", "1",
                              "--adaptive-mvd", "1", "--mvd-sign-derive", "1"], frames=9, clip=clip, origin=origin),
        Case(size, 10, 145, [*ra, "--inter-intra", "1"], frames=9, clip=clip, origin=origin, differs_from=first),
        Case((176, 144), 8, 125, ["--preset", "6", "--inter-intra", "1"], frames=3, divided=True),
        Case(size, 10, 145, [*ra, "--inter-intra", "1", "--switchable-filter", "1", "--jmvd", "1",
                              "--flex-mvres", "1", "--adaptive-mvd", "1", "--mvd-sign-derive", "1"],
             frames=9, clip=clip, origin=origin),
        Case(size, 10, 145, [*ra, "--switchable-filter", "1"], frames=9, clip=clip, origin=origin, differs_from=first),
        Case((176, 144), 8, 125, ["--preset", "6", "--switchable-filter", "1",
                                   "--speed-feature", "inter_frame_filter=6"], frames=5),
        Case(size, 10, 145, [*ra, "--jmvd", "1"], frames=9, clip=clip, origin=origin, differs_from=first),
        Case(size, 10, 145, [*ra, "--adaptive-mvd", "1"], frames=9, clip=clip, origin=origin, differs_from=first),
        Case(size, 10, 145, [*ra, "--jmvd", "1", "--adaptive-mvd", "1", "--flex-mvres", "1",
                              "--mvd-sign-derive", "1"], frames=9, clip=clip, origin=origin),
        Case((176, 144), 8, 125, ["--preset", "6", "--jmvd", "1", "--adaptive-mvd", "1"], frames=5),
        Case(size, 10, 145, [*ra, "--flex-mvres", "1"], frames=9, clip=clip, origin=origin, differs_from=first),
        Case((176, 144), 8, 125, ["--preset", "6", "--flex-mvres", "1"], frames=5),
        # Both banks share the row reset and the rollback of a trial partition. Exercise
        # the tile boundary and the saved models on a zoom as well as a moving scene.
        Case(size, 10, 125, [*ra, "--ref-mv-bank", "1", "--warp-mv", "1", "--warp-delta", "1",
                              "--warp-extend", "1"], frames=5, clip=clip, origin=origin, zoom=True),
        Case(size, 10, 145, [*ra, "--ref-mv-bank", "1", "--warp-mv", "1", "--warp-delta", "1",
                              "--warp-extend", "1", "--local-warp", "1", "--global-motion", "1", "--bawp", "1",
                              "--tip", "1", "--inter-intra", "1", "--switchable-filter", "1", "--flex-mvres", "1",
                              "--jmvd", "1", "--adaptive-mvd", "1", "--mvd-sign-derive", "1",
                              "--tile-columns", "2", "--sb-size", "64"], frames=9, clip=clip, origin=origin),
        # Refine MV: every compound with a new vector also tried refined, then only the
        # NEAR_NEARMV blocks the syntax refines. Random access has references at equal
        # distances on either side; low delay has none, so only the sequence header differs.
        # With the temporal vectors on, later pictures read the refined vectors.
        Case(size, 10, 145, [*ra, *refine], frames=9, clip=clip, origin=origin, differs_from=first),
        Case(size, 10, 145, [*ra, *inferred], frames=9, clip=clip, origin=origin, differs_from=first),
        Case(size, 10, 145, [*ld, *refine], frames=7, clip=clip, origin=origin),
        Case((202, 118), 8, QPS[0], [*ra, *refine, *tiles], frames=9, pan=(12, 6)),
        # With the wedge, which declines the refinement of a NEAR_NEARMV block, and the weights,
        # which a refined block does not code.
        Case(size, 10, 145, [*ra, *cwp, *wedge, *refine], frames=9, clip=clip, origin=origin,
             differs_from=first),
        Case((176, 144), 10, 145, [*middle, *wedge, *refine], frames=3, divided=True),
        # A zoom in random access gives both warped singles and symmetric compounds.
        # Later frames use the motion saved at each 8x8 position.
        Case(size, 10, 125, [*ra, *refine, "--local-warp", "1", "--warp-delta", "1",
                             "--warp-mv", "1", "--warp-extend", "1", "--global-motion", "1"],
             frames=9, clip=clip, origin=origin, zoom=True),
        # A refined block and a NEAR_NEARMV wedge both supply the sharp filter
        # to neighbours. The bank retains each compound's prediction weight.
        Case(size, 10, 145, [*ra, *refine, *wedge, *cwp, "--ref-mv-bank", "1",
                              "--switchable-filter", "1", "--jmvd", "1", "--adaptive-mvd", "1",
                              "--flex-mvres", "1", "--mvd-sign-derive", "1", "--inter-intra", "1",
                              "--tip", "1", "--local-warp", "1", "--warp-delta", "1", "--warp-mv", "1",
                              "--warp-extend", "1", "--global-motion", "1", "--bawp", "1", "--sb-size", "64"],
             frames=9, clip=clip, origin=origin),
        Case((176, 144), 10, 145, [*middle, *wedge, *refine, "--switchable-filter", "1",
                                     "--ref-mv-bank", "1"], frames=3, divided=True),
        Case((176, 144), 10, 145, [*ra, *cwp, "--ref-mv-bank", "1"], frames=5, fade=fade,
             smaller_than=first + 6),
        # Two tile columns and two inter rows use four bank slots. The key has
        # three rows of 128x128 superblocks. Refined pairs share the motion field
        # with GLOBALMV and local warps across the separately coded trees.
        Case((640, 288), 10, 145, [*ra, *refine, *wedge, *cwp, "--sb-size", "256", "--sdp", "3",
                                    "--speed-feature", "large_blocks=2", "--tile-columns", "2",
                                    "--ref-mv-bank", "1", "--switchable-filter", "1", "--warp-mv", "1",
                                    "--warp-delta", "1", "--warp-extend", "1", "--local-warp", "1",
                                    "--global-motion", "1"],
             frames=5, clip=clip, origin=(1280, 720), zoom=True),
    ]


def panned(source_fmt: conformance.FrameFormat, frames: list[bytes], size: tuple[int, int],
           step: tuple[int, int], edges: bool,
           origin: tuple[int, int] | None = None) -> tuple[conformance.FrameFormat, list[bytes]]:
    """The window of `size` over each 10-bit frame, moved by `step` luma samples per frame from
    `origin`, or else from the middle of the clip. The content moves the other way through the
    picture. With `edges`, every frame is the first frame's window moved, the samples beyond
    its edge copies of the edge, as a reference's border holds them."""
    fmt = conformance.FrameFormat(*size, 10)
    centre = origin or ((source_fmt.width - size[0]) // 4 * 2, (source_fmt.height - size[1]) // 4 * 2)
    for index in (0, len(frames) - 1):
        x, y = centre[0] + step[0] * index, centre[1] + step[1] * index
        if not (0 <= x <= source_fmt.width - size[0] and 0 <= y <= source_fmt.height - size[1]):
            raise conformance.HarnessError(f"the {size[0]}x{size[1]} window at {x},{y} leaves the clip")
    out = []
    for index, frame in enumerate(frames):
        data = bytearray()
        origin = 0
        for plane, ((plane_width, plane_height), (width, height)) in enumerate(zip(source_fmt.planes, fmt.planes)):
            shift = 0 if plane == 0 else 1
            if edges:
                first = frames[0]
                x0, y0 = centre[0] >> shift, centre[1] >> shift
                dx, dy = (step[0] * index) >> shift, (step[1] * index) >> shift
                for row in range(height):
                    line = origin + 2 * ((y0 + min(max(row + dy, 0), height - 1)) * plane_width + x0)
                    for col in range(width):
                        at = line + 2 * min(max(col + dx, 0), width - 1)
                        data += first[at : at + 2]
            else:
                x = (centre[0] + step[0] * index) >> shift
                y = (centre[1] + step[1] * index) >> shift
                for row in range(y, y + height):
                    start = origin + 2 * (row * plane_width + x)
                    data += frame[start : start + 2 * width]
            origin += 2 * plane_width * plane_height
        out.append(bytes(data))
    return fmt, out


def decision_cases(first: int) -> list[Case]:
    """The mode decision cases; `first` is the index of the first. `{map_out}`, `{map_in}` and
    `{log}` in the options name files of the case."""
    one = [*ALL_INTRA, "--frames", "1"]
    record = first + 4
    return [
        Case((72, 40), 10, QPS[0], [*FULL, *one]),
        # Extended and uneven 4-way partitions, angle deltas, every transform partition.
        Case((176, 144), 8, QPS[0], ["--preset", "3", *one]),
        Case((202, 118), 10, FILTER_QP, [*ALL_INTRA, "--preset", "13"]),
        Case(
            (72, 40), 10, QPS[0],
            ["--sb-size", "64", "--preset", "12", "--full-search-per-mille", "500",
             "--full-search-seed", SAMPLE_SEED, "--decision-log", "{log}", *one],
            sampled=True,
        ),
        Case((202, 118), 10, QPS[0], [*ALL_INTRA, "--decision-map-out", "{map_out}", "--decision-log", "{log}"]),
        Case(
            (202, 118), 10, QPS[0], [*ALL_INTRA, "--decision-map-in", "{map_in}", "--map-fallback", "full"],
            map_from=record, same_stream_as=record,
        ),
        Case((202, 118), 10, QPS[1], [*ALL_INTRA, "--decision-map-in", "{map_in}"], map_from=record),
        Case((176, 144), 10, QPS[0], [*ALL_INTRA, "--decision-map-in", "{map_in}"], map_from=record),
        Case((202, 118), 10, QPS[0], [*ALL_INTRA, "--decision-map-in", "{map_in}"], map_from=record, garble=True),
        # The quantizers and coefficient tools: plain rounding, the fast trellis with parity
        # hiding on the exact rate model, TCQ at a preset and in the full search, and parity
        # hiding in the full search.
        Case((176, 144), 10, QPS[0], ["--quantizer", "rounding"]),
        Case(
            (202, 118), 8, FILTER_QP,
            ["--quantizer", "fast-trellis", "--coefficient-tool", "parity-hiding", "--rate-model", "exact"],
        ),
        Case((202, 118), 10, QPS[0], ["--coefficient-tool", "tcq"]),
        Case((176, 144), 8, FILTER_QP, ["--coefficient-tool", "tcq", "--quantizer", "rounding"]),
        Case((72, 40), 10, QPS[0], [*FULL, "--coefficient-tool", "tcq", *one]),
        Case((72, 40), 8, QPS[0], [*FULL, "--coefficient-tool", "parity-hiding", *one]),
    ]


def garble_map(source: Path, target: Path, seed: int) -> None:
    """Writes the maps of `source` with every exact answer replaced by random bytes, keys kept so
    the map policy meets a garbage answer at each decision point the recording saw, and with a
    random coarse layer and motion field (seven vectors per cell). The layout is
    append_picture_map's in Codec/decision_map.cpp."""
    rng = random.Random(seed)
    data = source.read_bytes()
    if data[:8] != b"SVTDMAP2":
        raise conformance.HarnessError(f"{source} is not a file of decision maps")
    out = bytearray(data[:8])
    pos = 8

    def take(count: int) -> bytes:
        nonlocal pos
        chunk = data[pos:pos + count]
        pos += count
        return chunk

    def u32() -> int:
        return int.from_bytes(take(4), "little")

    def noise(count: int) -> bytes:
        return bytes(rng.randrange(256) for _ in range(count))

    while pos < len(data):
        head = take(20)  # display order, then mi_rows, mi_cols and superblock_mi
        mi_rows, mi_cols, sb_mi = (int.from_bytes(head[8 + 4 * i:12 + 4 * i], "little") for i in range(3))
        take(7 * u32())  # cells
        take(2 * u32())  # superblocks
        take(8 * u32())  # motion
        cells = -(-mi_rows // 2) * -(-mi_cols // 2)
        superblocks = -(-mi_rows // sb_mi) * -(-mi_cols // sb_mi)
        out += head
        out += cells.to_bytes(4, "little") + noise(7 * cells)
        out += superblocks.to_bytes(4, "little") + noise(2 * superblocks)
        out += (7 * cells).to_bytes(4, "little")
        for _ in range(7 * cells):
            out += b"".join((rng.randrange(-4096, 4096) & 0xFFFFFFFF).to_bytes(4, "little") for _ in range(2))
        entries = u32()
        out += entries.to_bytes(4, "little")
        for _ in range(entries):
            out += take(8)  # kind, size, mi_row, mi_col, sub
            # exact_count, refine_count, early_exit, exact_margin, refine_margin, candidate count
            counts = take(6)
            take(counts[5])
            candidates = rng.randrange(9)
            out += bytes([rng.randrange(4), rng.randrange(4), rng.randrange(2)])
            out += bytes([rng.randrange(256), rng.randrange(256), candidates])
            out += noise(candidates)
    target.write_bytes(bytes(out))


def chosen_values(log: Path, kind: str) -> set[int]:
    """The values the decision log's decisions of `kind` chose."""
    lines = log.read_text().splitlines()
    header = lines[0].split("\t")
    kinds, chosen, candidates = (header.index(name) for name in ("kind", "chosen", "candidates"))
    values = set()
    for line in lines[1:]:
        fields = line.split("\t")
        if fields[kinds] == kind and int(fields[chosen]) >= 0:
            values.add(int(fields[candidates].split(",")[int(fields[chosen])].split(":")[0]))
    return values


def full_search_marks(log: Path) -> set[str]:
    """The values of the decision log's full_search column."""
    lines = log.read_text().splitlines()
    column = lines[0].split("\t").index("full_search")
    return {line.split("\t")[column] for line in lines[1:]}


def detected_cuts(stats: Path) -> set[int]:
    """Display numbers marked as scene cuts in a pass statistics file."""
    _, header, *rows = stats.read_text().splitlines()
    column = header.split().index("scene_cut")
    return {int(row.split()[0]) for row in rows if row.split()[column] == "1"}


def encode(encoder: Path, clip: Path, stream: Path, recon: Path, qp: int, threads: int, extra: list[str]) -> None:
    command = [
        encoder, "-i", clip, "-o", stream, "--recon", recon, "--qp", str(qp),
        "--threads", str(threads), *extra,
    ]
    conformance.run(command, f"nyav2enc {' '.join(str(part) for part in command[1:])}")


@dataclass
class Outcome:
    status: int
    lines: list[str]
    stream: bytes = b""
    recon: bytes = b""


def judge(stream: Path, recon: Path, fmt: conformance.FrameFormat, decoders: dict[str, Path], scratch: Path) -> list[str]:
    """What tools/conformance.py's check_stream prints, as lines: empty when every decoder
    outputs the reconstruction."""
    expected = recon.read_bytes()
    if not expected or len(expected) % fmt.frame_bytes:
        raise conformance.HarnessError(f"{recon}: {len(expected)} bytes is not a whole number of frames")
    frames = len(expected) // fmt.frame_bytes
    problems = []
    for name, path in decoders.items():
        output = conformance.decode(name, path, stream, scratch / f"{name}.yuv")
        problem = conformance.compare_decoder(name, expected, conformance.normalise(output, fmt, frames, name), fmt)
        if problem is not None:
            problems.append(problem)
    return problems


def run_case(index: int, case: Case, setup: dict, earlier: dict[int, Future]) -> Outcome:
    """Encodes one case at every thread count and judges it. `earlier` holds the outcomes of the
    cases before it, which a case that names one waits for."""
    scratch = setup["scratch"] / f"case{index}"
    scratch.mkdir()
    size, depth, qp = case.size, case.depth, case.qp
    label = f"{size[0]}x{size[1]} {depth}-bit qp {qp} {case.frames} frames {' '.join(case.extra)}".rstrip()
    if case.pan is not None:
        label += f" panned {case.pan[0]},{case.pan[1]}{' with its edges' if case.edges else ''}"
    if case.clip != CLIP or case.origin is not None:
        label += f" cut from {case.clip}{f' at {case.origin[0]},{case.origin[1]}' if case.origin else ''}"
    cut = scratch / "clip.y4m"
    cut_fmt, cut_frames = setup["clips"][case.clip]
    cut_frames = cut_frames[: case.frames]
    if case.pan is not None or case.origin is not None:
        cut_fmt, cut_frames = panned(cut_fmt, cut_frames, size, case.pan or (0, 0), case.edges, case.origin)
    if case.screen:
        cut_fmt = conformance.FrameFormat(*size, 10)
        cut_frames = screen_frames(size, case.frames)
    if case.cut_at is not None:
        grey = b"\x00\x02" * (len(cut_frames[0]) // 2)
        cut_frames = [cut_frames[0]] * case.cut_at + [grey] * (case.frames - case.cut_at)
    if case.chroma_from_luma:
        if cut_fmt.width != size[0] or cut_fmt.height != size[1]:
            cut_fmt, cut_frames = panned(cut_fmt, cut_frames, size, (0, 0), False, (0, 0))
        cut_frames = chroma_from_luma(cut_fmt, cut_frames, case.chroma_from_luma)
        label += f" chroma a {case.chroma_from_luma} of luma"
    if case.flash is not None:
        cut_frames[case.flash + 1] = cut_frames[case.flash - 1]
        pixels = cut_fmt.width * cut_fmt.height
        cut_frames[case.flash] = b"\xff\x03" * pixels + b"\x00\x02" * (pixels // 2)
    if case.repeated_flash:
        samples = struct.unpack(f"<{len(cut_frames[0]) // 2}H", cut_frames[0])
        flash = struct.pack(f"<{len(samples)}H", *(s // 4 for s in samples))
        cut_frames[4:6] = [flash, flash]
    if case.fade:
        if cut_fmt.width != size[0] or cut_fmt.height != size[1]:
            cut_fmt, cut_frames = panned(cut_fmt, cut_frames, size, (0, 0), False, (0, 0))
        cut_frames = faded(cut_fmt, cut_frames, case.fade)
        label += f" faded by {','.join(map(str, case.fade))}"
    if case.brighten:
        samples = struct.unpack(f"<{len(cut_frames[0]) // 2}H", cut_frames[0])
        cut_frames = [struct.pack(f"<{len(samples)}H", *(min(1023, s + i * 32) for s in samples))
                      for i in range(case.frames)]
        label += " with a brightness ramp"
    if case.zoom:
        cut_frames = zoomed(cut_fmt, cut_frames)
        label += " with a zoom"
    if case.divided:
        if cut_fmt.width != size[0] or cut_fmt.height != size[1]:
            cut_fmt, cut_frames = panned(cut_fmt, cut_frames, size, (0, 0), False, (0, 0))
        cut_frames = divided(cut_fmt, cut_frames)
        label += " divided along a line"
    fmt = conformance.write_cut_clip(cut, cut_fmt, cut_frames, size, depth)
    map_in = setup["scratch"] / f"case{case.map_from}" / f"map-{THREADS[0]}.bin"
    if case.map_from is not None:
        earlier[case.map_from].result()
    if case.garble:
        garbled = scratch / "garbled.bin"
        garble_map(map_in, garbled, index)
        map_in = garbled
    if case.qindex_map is not None:
        map_in = scratch / "qindex.bin"
        qindex_map(map_in, case.frames, size, case.qindex_map, index)
    if "{stats}" in case.extra:
        horizon = ["--scd-horizon", "1"] if case.repeated_flash else []
        conformance.run([setup["encoder"], "-i", cut, "--preset", "12", "--threads", "1",
                         *horizon, "--stats", scratch / "pass.stats"], "fast first pass")
    streams = []
    outputs = []
    for threads in THREADS:
        stream = scratch / f"stream-{threads}.ivf"
        recon = scratch / f"recon-{threads}.yuv"
        files = {
            "{map_out}": scratch / f"map-{threads}.bin",
            "{map_in}": map_in,
            "{stats}": scratch / "pass.stats",
            "{log}": scratch / f"log-{threads}.tsv",
        }
        extra = [str(files.get(option, option)) for option in case.extra]
        if case.repeated_flash or case.cut_at is not None:
            extra += ["--stats", str(scratch / "second.stats")]
        encode(setup["encoder"], cut, stream, recon, qp, threads, extra)
        if case.cut_at is not None and detected_cuts(scratch / "second.stats") != {case.cut_at}:
            return Outcome(conformance.FAIL, [f"{label}: expected a single scene cut at {case.cut_at}"])
        if case.repeated_flash:
            if "{stats}" in case.extra and detected_cuts(scratch / "pass.stats") != {4, 6}:
                return Outcome(conformance.FAIL, [f"{label}: expected first-pass flash cuts at 4 and 6"])
            second = detected_cuts(scratch / "second.stats")
            one = "--scd-horizon" in extra and extra[extra.index("--scd-horizon") + 1] == "1"
            expected = {4, 6} if one else set()
            if second != expected:
                return Outcome(conformance.FAIL, [f"{label}: flash cuts {second}, expected {expected}"])
        streams.append((stream.read_bytes(), recon.read_bytes()))
        outputs.append([files[name].read_bytes() for name in ("{map_out}", "{log}") if name in case.extra])
    if any(other[0] != streams[0][0] for other in streams[1:]):
        return Outcome(conformance.FAIL, [f"{label}: the stream differs between {THREADS} threads"])
    if any(other[1] != streams[0][1] for other in streams[1:]):
        return Outcome(conformance.FAIL, [f"{label}: the reconstruction differs between {THREADS} threads"])
    out = Outcome(conformance.PASS, [], streams[0][0], streams[0][1])
    if any(other != outputs[0] for other in outputs[1:]):
        out.lines.append(f"{label}: the decision map or log differs between {THREADS} threads")
    out.lines.insert(0, f"{label}: {len(out.stream)} bytes, equal at {THREADS} threads")
    if case.unfiltered is not None and earlier[case.unfiltered].result().recon == out.recon:
        out.lines.append(f"{label}: the reconstruction equals case {case.unfiltered}'s")
    if case.same_stream_as is not None and earlier[case.same_stream_as].result().stream != out.stream:
        out.lines.append(f"{label}: the stream differs from case {case.same_stream_as}'s")
    if case.differs_from is not None and earlier[case.differs_from].result().stream == out.stream:
        out.lines.append(f"{label}: the stream equals case {case.differs_from}'s")
    if case.smaller_than is not None and len(out.stream) >= len(earlier[case.smaller_than].result().stream):
        out.lines.append(f"{label}: the stream is not smaller than case {case.smaller_than}'s")
    if case.sampled and not {"0", "1"} <= full_search_marks(scratch / f"log-{THREADS[0]}.tsv"):
        out.lines.append(f"{label}: the log does not mark some superblocks sampled and some not")
    for kind, values in case.chooses:
        if not set(values) & chosen_values(scratch / f"log-{THREADS[0]}.tsv", kind):
            out.lines.append(f"{label}: no {kind} decision chooses a value in {values}")
    judges = {judge: setup["decoders"][judge] for judge in case.judges}
    problems = judge(scratch / f"stream-{THREADS[0]}.ivf", scratch / f"recon-{THREADS[0]}.yuv", fmt, judges, scratch)
    if problems:
        out.lines += [*problems, f"{label}: a decoder does not match the reconstruction"]
    if len(out.lines) > 1:
        out.status = conformance.FAIL
    return out


def selected(every_case: list[Case], ranges: str | None) -> list[int]:
    """The indices of the cases `ranges` ("3-5,9") names, all for None, with the earlier cases
    they compare against."""
    if ranges is None:
        return list(range(len(every_case)))
    chosen = set()
    for part in ranges.split(","):
        first, _, last = part.partition("-")
        chosen.update(range(int(first), int(last or first) + 1))
    pending = sorted(index for index in chosen if index < len(every_case))
    while pending:
        case = every_case[pending.pop()]
        for other in (case.unfiltered, case.map_from, case.same_stream_as, case.differs_from, case.smaller_than):
            if other is not None and other not in chosen:
                chosen.add(other)
                pending.append(other)
    return sorted(index for index in chosen if index < len(every_case))


def check_cli(encoder: Path) -> str:
    """The help action succeeds on stdout and invalid options fail on stderr."""
    default = subprocess.run([encoder], capture_output=True)
    help_text = subprocess.run([encoder, "--help"], capture_output=True)
    if (default.returncode or default.stderr or b"usage:" not in default.stdout
            or help_text.returncode or help_text.stderr or help_text.stdout != default.stdout):
        raise conformance.HarnessError("--help must print usage on stdout and exit successfully")
    unknown = subprocess.run([encoder, "--unknown", "0"], capture_output=True)
    if not unknown.returncode or unknown.stdout or b"unknown option --unknown" not in unknown.stderr:
        raise conformance.HarnessError("an unknown option must fail with a diagnostic on stderr")
    return help_text.stdout.decode()


def check(args: argparse.Namespace) -> int:
    encoder = Path(args.encoder)
    if not encoder.is_file():
        raise conformance.HarnessError(f"no encoder at {encoder}")
    help_text = check_cli(encoder)
    avmdec = conformance.find_tool("avmdec", None, Path(args.avm_dir))
    dav2d_path = args.dav2d or Path(args.avm_dir).parent / "dav2d/build/tools/dav2d"
    dav2d = conformance.find_tool("dav2d", str(dav2d_path), Path(args.avm_dir))
    every_case = cases()
    every_case += cross_tool_cases(len(every_case))
    every_case += pair_cases(len(every_case), help_text)
    indices = selected(every_case, args.cases)
    if not indices:
        raise conformance.HarnessError("no matching cases")
    # Include the cases a replay or comparison depends on, but avoid reading unrelated clips.
    needed: dict[str, int] = {}
    for index in indices:
        case = every_case[index]
        needed[case.clip] = max(needed.get(case.clip, 0), case.frames)
    clips = {}
    for name, count in sorted(needed.items()):
        clip = conformance.sources_dir(args.sources) / name
        if not clip.is_file():
            raise conformance.Skip(f"clip {clip} is missing; set NYAV2_TEST_SOURCES or pass --sources")
        clips[name] = conformance.read_y4m_frames(clip, count)

    status = conformance.PASS
    with tempfile.TemporaryDirectory(prefix="encoder-conformance-") as name:
        setup = {
            "scratch": Path(name),
            "encoder": encoder,
            "clips": clips,
            "decoders": {"avmdec": avmdec, "dav2d": dav2d},
        }
        # Cases run side by side; one that names an earlier case waits for it, and the pool
        # starts cases in order, so the earlier one is already running.
        futures: dict[int, Future] = {}
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for index in indices:
                futures[index] = pool.submit(run_case, index, every_case[index], setup, futures)
            for future in futures.values():
                outcome = future.result()
                print("\n".join(outcome.lines), flush=True)
                status = max(status, outcome.status)
    return status


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--encoder", required=True, help="path of nyav2enc")
    parser.add_argument(
        "--avm-dir",
        default=os.environ.get("NYAV2_AVM_DIR", str(ROOT.parent / "av2-ref/avm")),
        help="AVM checkout whose build/ holds avmdec",
    )
    parser.add_argument("--dav2d", help="path of dav2d (default: dav2d/build/tools/dav2d beside the AVM checkout)")
    parser.add_argument("--sources", help="directory of clips")
    parser.add_argument("--cases", help="only these cases, as indices FIRST-LAST,... (and those they compare against)")
    args = parser.parse_args(argv)
    try:
        return check(args)
    except conformance.Skip as skip:
        print(f"skipped: {skip}")
        return conformance.SKIP
    except (conformance.HarnessError, subprocess.SubprocessError) as error:
        print(f"encoder_conformance: {error}", file=sys.stderr)
        return conformance.USAGE


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
