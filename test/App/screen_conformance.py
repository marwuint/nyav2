"""Check screen content tools without a dependency on external source clips."""

import csv
import struct
import sys
import tempfile
from itertools import product
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from encoder_conformance import chosen_values, conformance, encode, judge  # noqa: E402


def pattern(clip: Path, depth: int) -> conformance.FrameFormat:
    width, height = 202, 118
    tag = "420p10" if depth == 10 else "420"
    with clip.open("wb") as out:
        out.write(f"YUV4MPEG2 W{width} H{height} F25:1 Ip A1:1 C{tag}\n".encode())
        for frame in range(3):
            out.write(b"FRAME\n")
            samples = [
                (18, 83, 184, 230)[((x + frame) // 5 + y // 7) % 4]
                for y in range(height) for x in range(width)
            ] + [128] * (width * height // 2)
            out.write(bytes(samples) if depth == 8 else struct.pack(f"<{len(samples)}H", *(4 * v for v in samples)))
    return conformance.FrameFormat(width, height, depth)


def dots(scratch: Path, depth: int, width: int, height: int, background: int) -> Path:
    clip = scratch / "sparse.y4m"
    tag = "420p10" if depth == 10 else "420"
    with clip.open("wb") as out:
        out.write(f"YUV4MPEG2 W{width} H{height} F25:1 Ip A1:1 C{tag}\nFRAME\n".encode())
        samples = [
            217 if (x * 19 + y * 31 + x * y) % 97 < 3 else background
            for y in range(height) for x in range(width)
        ] + [128] * (width * height // 2)
        out.write(bytes(samples) if depth == 8 else struct.pack(f"<{len(samples)}H", *(4 * v for v in samples)))
    return clip


def check_scroll(encoder: Path, decoders: dict[str, Path], scratch: Path, depth: int) -> None:
    # Antialiased marks on a white page under a fixed header. Most tiles are unique.
    width, height = 320, 192
    fmt = conformance.FrameFormat(width, height, depth)
    clip = scratch / "scroll.y4m"
    tag = "420p10" if depth == 10 else "420"
    with clip.open("wb") as out:
        out.write(f"YUV4MPEG2 W{width} H{height} F25:1 Ip A1:1 C{tag}\n".encode())
        for frame in range(3):
            out.write(b"FRAME\n")
            dy = 16 * frame if depth == 10 else 0
            samples = [
                230 if y < 48 + dy or (x * 19 + y * 31 + x * y) % 97 >= 18 else 16 + (x * 7 + y * 13) % 150
                for y in range(dy, height + dy) for x in range(76 * frame, width + 76 * frame)
            ] + [128] * (width * height // 2)
            out.write(bytes(samples) if depth == 8 else struct.pack(f"<{len(samples)}H", *(4 * v for v in samples)))
    stream, recon = scratch / "scroll.ivf", scratch / "scroll.yuv"
    trials = []
    for mode, level, threads in (("auto", "0", 1), ("auto", "1", 1), ("force", "1", 4)):
        encode(encoder, clip, stream, recon, 145, threads, [
            "--screen-content", mode, "--preset", "8", "--speed-feature", f"screen_scroll={level}",
        ])
        trials.append((stream.read_bytes(), recon.read_bytes()))
        errors = judge(stream, recon, fmt, decoders, scratch)
        if errors:
            raise AssertionError(errors)
    if trials[1] != trials[2] or len(trials[1][0]) >= len(trials[0][0]):
        raise AssertionError("scrolling screen detection or motion search failed")


def check_idtx_scans(encoder: Path, decoders: dict[str, Path], scratch: Path, depth: int) -> None:
    # Wide32 and High32 can signal IDTX without FSC. At the top left the ordinary
    # transform search has identical neighbours and residuals with either flag.
    stream, recon, log = scratch / "idtx.ivf", scratch / "idtx.yuv", scratch / "idtx.tsv"
    for width, height in ((32, 16), (16, 32)):
        clip = dots(scratch, depth, width, height, 128)
        trials = []
        for enabled in ("0", "1"):
            encode(encoder, clip, stream, recon, 135, 1, [
                "--screen-content", "force", "--palette", "0", "--fsc", enabled,
                "--sb-size", "64", "--preset", "8", "--quantizer", "trellis",
                "--speed-feature", "tx_type_level=3", "--decision-log", str(log),
                "--rate-model", "exact" if depth == 8 else "estimated",
            ])
            with log.open() as inp:
                rows = csv.DictReader(inp, delimiter="\t")
                first = next(row for row in rows if row["kind"] == "tx_type")
            candidates = first["candidates"].split(",")
            if not any(item.startswith("9:") and not item.endswith(":-1") for item in candidates):
                raise AssertionError("ordinary IDTX was not costed")
            trials.append(candidates)
            errors = judge(stream, recon, conformance.FrameFormat(width, height, depth), decoders, scratch)
            if errors:
                raise AssertionError(errors)
        if trials[0] != trials[1]:
            raise AssertionError(f"FSC changed ordinary transform costs at {width}x{height}, {depth} bit")


def check_fsc(encoder: Path, decoders: dict[str, Path], scratch: Path, depth: int) -> None:
    # Isolated dots favour direct coding of spatial residuals with IDTX.
    width, height = 136, 80
    clip = dots(scratch, depth, width, height, 37)
    stream, recon = scratch / "fsc.ivf", scratch / "fsc.yuv"
    results = []
    for flags, threads in ((["--fsc", "0"], 1), (["--fsc", "1"], 1), ([], 4)):
        encode(encoder, clip, stream, recon, 125, threads, [
            "--screen-content", "force", "--palette", "0", *flags,
            "--sb-size", "64", "--preset", "8",
            "--rate-model", "exact" if depth == 8 else "estimated",
        ])
        results.append((stream.read_bytes(), recon.read_bytes()))
    if results[1] != results[2]:
        raise AssertionError("default FSC at four threads differs from explicit FSC at one thread")
    if len(results[1][0]) >= len(results[0][0]):
        raise AssertionError("no FSC saving on isolated dots")
    errors = judge(stream, recon, conformance.FrameFormat(width, height, depth), decoders, scratch)
    if errors:
        raise AssertionError(errors)


def check_mixed_intra(encoder: Path, decoders: dict[str, Path], scratch: Path) -> None:
    # Flat patches on the left favour a palette. The textured ramp on the right
    # gives DIP and directional prediction on farther lines room to compete.
    width, height = 202, 118
    clip = scratch / "mixed.y4m"
    with clip.open("wb") as out:
        out.write(f"YUV4MPEG2 W{width} H{height} F25:1 Ip A1:1 C420p10\nFRAME\n".encode())
        samples = [
            (72, 332, 736, 920)[(x // 5 + y // 7) % 4] if x < 80 else
            128 + (3 * x + 7 * y) % 640 + (x * y * 31 + 17 * x + 11 * y) % 93
            for y in range(height) for x in range(width)
        ] + [512] * (width * height // 2)
        out.write(struct.pack(f"<{len(samples)}H", *samples))
    stream, recon, log = scratch / "mixed.ivf", scratch / "mixed.yuv", scratch / "mixed.tsv"
    results = []
    for palette, threads in (("0", 1), ("1", 1), ("1", 4)):
        encode(encoder, clip, stream, recon, 100, threads, [
            "--screen-content", "force", "--palette", palette, "--dip", "1", "--mrls", "1",
            "--fsc", "1", "--intrabc", "1", "--sb-size", "64", "--preset", "8",
            "--decision-log", str(log),
        ])
        results.append((stream.read_bytes(), recon.read_bytes()))
    if results[1] != results[2]:
        raise AssertionError("mixed intra stream differs between thread counts")
    if len(results[1][0]) >= len(results[0][0]):
        raise AssertionError("no palette saving with DIP and MRL")
    if not chosen_values(log, "luma_mode").intersection(range(61, 73)):
        raise AssertionError("no DIP choice with palette and MRL")
    if not chosen_values(log, "mrl").intersection(range(1, 4)):
        raise AssertionError("no extra reference line with DIP and palette")
    errors = judge(stream, recon, conformance.FrameFormat(width, height, 10), decoders, scratch)
    if errors:
        raise AssertionError(errors)


def check_copies(
    encoder: Path, decoders: dict[str, Path], scratch: Path, clip: Path, fmt: conformance.FrameFormat,
) -> None:
    # Each copied block carries a morph flag when BAWP is enabled. With SDP
    # a copy covers luma only. Exercise each flag on its own and together.
    tools = ("--bawp", "--sdp")
    stream, recon = scratch / "copy.ivf", scratch / "copy.yuv"
    for settings in product(("0", "1"), repeat=len(tools)):
        flags = [arg for pair in zip(tools, settings, strict=True) for arg in pair]
        args = [
            "--screen-content", "force", "--palette", "0", "--keyint", "1",
            "--preset", "8", "--sb-size", "64", *flags,
        ]
        encode(encoder, clip, stream, recon, 125, 1, [*args, "--intrabc", "0"])
        ordinary_size = stream.stat().st_size
        encode(encoder, clip, stream, recon, 125, 1, [*args, "--intrabc", "1"])
        if stream.stat().st_size >= ordinary_size:
            raise AssertionError(f"no block copy saving on repeated patches with {flags}")
        errors = judge(stream, recon, fmt, decoders, scratch)
        if errors:
            raise AssertionError((flags, errors))
        if all(value == "0" for value in settings):
            expected = stream.read_bytes(), recon.read_bytes()
            encode(encoder, clip, stream, recon, 125, 4, [*args, "--intrabc", "1"])
            if (stream.read_bytes(), recon.read_bytes()) != expected:
                raise AssertionError("block copy differs between thread counts")


def check(encoder: Path, avm: Path, dav2d: Path) -> None:
    decoders = {
        "avmdec": conformance.find_tool("avmdec", None, avm),
        "dav2d": conformance.find_tool("dav2d", str(dav2d), avm),
    }
    with tempfile.TemporaryDirectory() as temp:
        scratch = Path(temp)
        check_mixed_intra(encoder, decoders, scratch)
        for depth in (8, 10):
            check_scroll(encoder, decoders, scratch, depth)
            check_idtx_scans(encoder, decoders, scratch, depth)
            check_fsc(encoder, decoders, scratch, depth)
            clip = scratch / "screen.y4m"
            fmt = pattern(clip, depth)
            expected = None
            check_copies(encoder, decoders, scratch, clip, fmt)
            for mode, threads, palette in (("force", 1, "1"), ("auto", 4, "1"), ("force", 1, "0"), ("off", 1, "0")):
                stream = scratch / f"{mode}.ivf"
                recon = scratch / f"{mode}.yuv"
                encode(encoder, clip, stream, recon, 125, threads, [
                    "--screen-content", mode, "--palette", palette, "--preset", "8", "--sb-size", "64",
                    "--rate-model", "exact" if depth == 8 else "estimated",
                    "--tile-rows", "2", "--tile-columns", "2",
                ])
                result = stream.read_bytes(), recon.read_bytes()
                if mode == "force" and palette == "1":
                    expected = result
                    errors = judge(stream, recon, fmt, decoders, scratch)
                    if errors:
                        raise AssertionError(errors)
                elif mode == "force":
                    if result[0] == expected[0]:
                        raise AssertionError("no palette chosen")
                    without_palette = result[0]
                elif mode == "auto" and result != expected:
                    raise AssertionError("detected screen differs from forced screen")
                elif mode == "off" and result[0] == without_palette:
                    raise AssertionError("screen tools did not change the stream")


if __name__ == "__main__":
    try:
        check(*(Path(arg) for arg in sys.argv[1:]))
    except conformance.Skip as error:
        print(error)
        sys.exit(conformance.SKIP)
