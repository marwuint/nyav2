#!/usr/bin/env python3
"""Check that avmdec and dav2d decode nyav2enc's streams to its reconstruction.

    test/App/encoder_conformance.py --encoder PATH [--avm-dir DIR] [--dav2d PATH] [--sources DIR]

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

Inter frames get cases of their own, with every block intra: random access at 2 to 5 layers
with closed and open GOPs and several key intervals, low delay, one and seven references, the
three kinds of saved CDFs in 2x2 tiles, and every in-loop filter, at both bit depths and odd
frame counts. Both decoders must output the reconstruction in display order.

All the other cases code every picture as a key frame (--keyint 1).

Every stream is encoded at 1, 2 and 32 threads, and the three streams, the three
reconstructions, and any decision maps and logs must be byte-identical.

Exits 0 when everything matches, 1 on a mismatch, 2 on a harness error, and 77 (a skip to
meson) when avmdec, dav2d or the clip is missing.
"""

from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "tools"))
# Importing from tools/ must not leave a __pycache__ in the checkout.
sys.dont_write_bytecode = True

import conformance  # noqa: E402

CLIP = "blue_sky_1080p25-48f-10b.y4m"
FRAMES = 3
# The most frames an inter case codes: a 16-picture mini-GOP and a short one after it.
MAX_FRAMES = 21
ALL_INTRA = ["--keyint", "1"]
THREADS = (1, 2, 32)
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
NO_FILTER = ["--deblock", "0", "--cdef", "0"]
FILTER_SETS = {
    "off": NO_FILTER,
    "deblock": ["--cdef", "0", "--deblock-delta-q", "3,-2,5,-7"],
    "cdef": ["--deblock", "0", "--cdef-damping", "5", "--cdef-strengths", "6.2.3.1,0.0.0.0,15.4.7.4"],
    "ccso edge": [*NO_FILTER, "--ccso", "1", "--ccso-modes", "edge,edge,edge"],
    "ccso band": [*NO_FILTER, "--ccso", "1", "--ccso-modes", "band,band,band"],
    "gdf": [*NO_FILTER, "--gdf", "1", "--gdf-qc", "3", "--gdf-scale", "3"],
    "gdf per block": [*NO_FILTER, "--gdf", "1", "--gdf-per-block", "1", "--gdf-qc", "3", "--gdf-scale", "3"],
    "lr": [*NO_FILTER, "--lr", "1", "--lr-types", "switchable,wiener,wiener"],
    "lr pc-wiener": [*NO_FILTER, "--lr", "1", "--lr-types", "pc-wiener,none,wiener"],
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
    # The case with every filter off on the same picture, whose reconstruction this one's must
    # differ from.
    unfiltered: int | None = None
    # The case whose recorded decision map `{map_in}` names, garbled first if `garble`.
    map_from: int | None = None
    garble: bool = False
    # The case whose stream this one's must equal.
    same_stream_as: int | None = None
    # The decision log must mark some superblocks as sampled for a full search, and not all.
    sampled: bool = False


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
    matrix += inter_cases()
    return matrix


def inter_cases() -> list[Case]:
    """Streams with inter frames. Each option list names the structure; the frame counts are odd
    and leave a short mini-GOP or a short low delay period at the end."""
    ra = ["--pred-structure", "ra"]
    ld = ["--pred-structure", "ld"]
    tiles = ["--sb-size", "64", "--tile-rows", "2", "--tile-columns", "2"]
    small, odd = (176, 144), (202, 118)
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
    ]


def decision_cases(first: int) -> list[Case]:
    """The mode decision cases; `first` is the index of the first. `{map_out}`, `{map_in}` and
    `{log}` in the options name files of the case."""
    one = [*ALL_INTRA, "--frames", "1"]
    record = first + 4
    return [
        Case((72, 40), 10, QPS[0], ["--policy", "full", "--sb-size", "64", *one]),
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
        Case((72, 40), 10, QPS[0], ["--policy", "full", "--sb-size", "64", "--coefficient-tool", "tcq", *one]),
        Case((72, 40), 8, QPS[0], ["--policy", "full", "--sb-size", "64", "--coefficient-tool", "parity-hiding", *one]),
    ]


def garble_map(source: Path, target: Path, seed: int) -> None:
    """Writes the maps of `source` with every exact answer replaced by random bytes, keys kept so
    the map policy meets a garbage answer at each decision point the recording saw, and with a
    random coarse layer. The layout is append_picture_map's in Codec/decision_map.cpp."""
    rng = random.Random(seed)
    data = source.read_bytes()
    if data[:8] != b"SVTDMAP1":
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
        out += (0).to_bytes(4, "little")
        entries = u32()
        out += entries.to_bytes(4, "little")
        for _ in range(entries):
            out += take(8)  # kind, size, mi_row, mi_col, sub
            counts = take(4)  # exact_count, refine_count, early_exit, candidate count
            take(counts[3])
            candidates = rng.randrange(9)
            out += bytes([rng.randrange(4), rng.randrange(4), rng.randrange(2), candidates])
            out += noise(candidates)
    target.write_bytes(bytes(out))


def full_search_marks(log: Path) -> set[str]:
    """The values of the decision log's full_search column."""
    lines = log.read_text().splitlines()
    column = lines[0].split("\t").index("full_search")
    return {line.split("\t")[column] for line in lines[1:]}


def encode(encoder: Path, clip: Path, stream: Path, recon: Path, qp: int, threads: int, extra: list[str]) -> None:
    command = [
        encoder, "-i", clip, "-o", stream, "--recon", recon, "--qp", str(qp),
        "--threads", str(threads), *extra,
    ]
    conformance.run(command, f"nyav2enc {' '.join(str(part) for part in command[1:])}")


def check(args: argparse.Namespace) -> int:
    encoder = Path(args.encoder)
    if not encoder.is_file():
        raise conformance.HarnessError(f"no encoder at {encoder}")
    avmdec = conformance.find_tool("avmdec", None, Path(args.avm_dir))
    dav2d_path = args.dav2d or Path(args.avm_dir).parent / "dav2d/build/tools/dav2d"
    dav2d = conformance.find_tool("dav2d", str(dav2d_path), Path(args.avm_dir))
    clip = conformance.sources_dir(args.sources) / CLIP
    if not clip.is_file():
        raise conformance.Skip(f"clip {clip} is missing; set NYAV2_TEST_SOURCES or pass --sources")
    source_fmt, frames = conformance.read_y4m_frames(clip, MAX_FRAMES)
    decoders = {"avmdec": avmdec, "dav2d": dav2d}

    status = conformance.PASS
    with tempfile.TemporaryDirectory(prefix="encoder-conformance-") as name:
        scratch = Path(name)
        recons: dict[int, bytes] = {}
        coded: dict[int, bytes] = {}
        for index, case in enumerate(cases()):
            size, depth, qp = case.size, case.depth, case.qp
            label = f"{size[0]}x{size[1]} {depth}-bit qp {qp} {case.frames} frames {' '.join(case.extra)}".rstrip()
            cut = scratch / f"clip{index}.y4m"
            fmt = conformance.write_cut_clip(cut, source_fmt, frames[: case.frames], size, depth)
            map_in = scratch / f"map{case.map_from}-{THREADS[0]}.bin"
            if case.garble:
                garbled = scratch / f"garbled{index}.bin"
                garble_map(map_in, garbled, index)
                map_in = garbled
            streams = []
            outputs = []
            for threads in THREADS:
                stream = scratch / f"stream{index}-{threads}.ivf"
                recon = scratch / f"recon{index}-{threads}.yuv"
                files = {
                    "{map_out}": scratch / f"map{index}-{threads}.bin",
                    "{map_in}": map_in,
                    "{log}": scratch / f"log{index}-{threads}.tsv",
                }
                extra = [str(files.get(option, option)) for option in case.extra]
                encode(encoder, cut, stream, recon, qp, threads, extra)
                streams.append((stream.read_bytes(), recon.read_bytes()))
                outputs.append([files[name].read_bytes() for name in ("{map_out}", "{log}") if name in case.extra])
            if any(other[0] != streams[0][0] for other in streams[1:]):
                print(f"{label}: the stream differs between {THREADS} threads")
                status = conformance.FAIL
                continue
            if any(other[1] != streams[0][1] for other in streams[1:]):
                print(f"{label}: the reconstruction differs between {THREADS} threads")
                status = conformance.FAIL
                continue
            if any(other != outputs[0] for other in outputs[1:]):
                print(f"{label}: the decision map or log differs between {THREADS} threads")
                status = conformance.FAIL
            recons[index] = streams[0][1]
            coded[index] = streams[0][0]
            print(f"{label}: {len(streams[0][0])} bytes, equal at {THREADS} threads")
            if case.unfiltered is not None and recons.get(case.unfiltered) == recons[index]:
                print(f"{label}: the filters left the reconstruction unchanged")
                status = conformance.FAIL
            if case.same_stream_as is not None and coded.get(case.same_stream_as) != coded[index]:
                print(f"{label}: the replayed map does not give the recorded stream")
                status = conformance.FAIL
            if case.sampled and not {"0", "1"} <= full_search_marks(scratch / f"log{index}-{THREADS[0]}.tsv"):
                print(f"{label}: the log does not mark some superblocks sampled and some not")
                status = conformance.FAIL
            stream = scratch / f"stream{index}-{THREADS[0]}.ivf"
            recon = scratch / f"recon{index}-{THREADS[0]}.yuv"
            judges = {judge: decoders[judge] for judge in case.judges}
            if conformance.check_stream(stream, recon, fmt, judges, scratch) != conformance.PASS:
                print(f"{label}: a decoder does not match the reconstruction")
                status = conformance.FAIL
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
