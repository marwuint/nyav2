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

Every stream is encoded at 1, 2 and 32 threads, and the three streams and the three
reconstructions must be byte-identical.

Exits 0 when everything matches, 1 on a mismatch, 2 on a harness error, and 77 (a skip to
meson) when avmdec, dav2d or the clip is missing.
"""

from __future__ import annotations

import argparse
import os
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


@dataclass
class Case:
    size: tuple[int, int]
    depth: int
    qp: int
    extra: list[str]
    # The decoders that judge the stream.
    judges: tuple[str, ...] = BOTH
    # The case with every filter off on the same picture, whose reconstruction this one's must
    # differ from.
    unfiltered: int | None = None


def cases() -> list[Case]:
    """Every stream, in order; a filter case comes after its unfiltered case."""
    matrix = [Case(size, depth, qp, []) for size in SIZES for depth in (8, 10) for qp in QPS]
    matrix.append(Case((176, 144), 10, QPS[0], ["--sb-size", "64"]))
    matrix.append(Case((176, 144), 8, QPS[0], ["--sb-size", "256", "--tile-rows", "2", "--tile-columns", "2"]))
    for size, depth, tiles in FILTER_PICTURES:
        unfiltered = len(matrix)
        for name, options in FILTER_SETS.items():
            matrix.append(
                Case(size, depth, FILTER_QP, [*tiles, *options], unfiltered=None if name == "off" else unfiltered)
            )
    size, depth, tiles = (202, 118), 8, TILINGS[1]
    matrix.append(Case(size, depth, FILTER_QP, [*tiles, *ALL_FILTERS, "--independent-tiles", "1"], judges=("avmdec",)))
    return matrix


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
    source_fmt, frames = conformance.read_y4m_frames(clip, FRAMES)
    decoders = {"avmdec": avmdec, "dav2d": dav2d}

    status = conformance.PASS
    with tempfile.TemporaryDirectory(prefix="encoder-conformance-") as name:
        scratch = Path(name)
        recons: dict[int, bytes] = {}
        for index, case in enumerate(cases()):
            size, depth, qp = case.size, case.depth, case.qp
            label = f"{size[0]}x{size[1]} {depth}-bit qp {qp} {' '.join(case.extra)}".rstrip()
            cut = scratch / f"clip{index}.y4m"
            fmt = conformance.write_cut_clip(cut, source_fmt, frames, size, depth)
            streams = []
            for threads in THREADS:
                stream = scratch / f"stream{index}-{threads}.ivf"
                recon = scratch / f"recon{index}-{threads}.yuv"
                encode(encoder, cut, stream, recon, qp, threads, case.extra)
                streams.append((stream.read_bytes(), recon.read_bytes()))
            if any(other[0] != streams[0][0] for other in streams[1:]):
                print(f"{label}: the stream differs between {THREADS} threads")
                status = conformance.FAIL
                continue
            if any(other[1] != streams[0][1] for other in streams[1:]):
                print(f"{label}: the reconstruction differs between {THREADS} threads")
                status = conformance.FAIL
                continue
            recons[index] = streams[0][1]
            print(f"{label}: {len(streams[0][0])} bytes, equal at {THREADS} threads")
            if case.unfiltered is not None and recons.get(case.unfiltered) == recons[index]:
                print(f"{label}: the filters left the reconstruction unchanged")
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
