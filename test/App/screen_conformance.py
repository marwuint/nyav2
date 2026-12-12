"""Check screen content tools without a dependency on external source clips."""

import csv
import struct
import sys
import tempfile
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
    for enabled, threads in (("0", 1), ("1", 1), ("1", 4)):
        encode(encoder, clip, stream, recon, 125, threads, [
            "--screen-content", "force", "--palette", "0", "--fsc", enabled,
            "--sb-size", "64", "--preset", "8",
            "--rate-model", "exact" if depth == 8 else "estimated",
        ])
        results.append((stream.read_bytes(), recon.read_bytes()))
    if results[1] != results[2]:
        raise AssertionError("FSC differs between thread counts")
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


def check(encoder: Path, avm: Path, dav2d: Path) -> None:
    decoders = {
        "avmdec": conformance.find_tool("avmdec", None, avm),
        "dav2d": conformance.find_tool("dav2d", str(dav2d), avm),
    }
    with tempfile.TemporaryDirectory() as temp:
        scratch = Path(temp)
        check_mixed_intra(encoder, decoders, scratch)
        for depth in (8, 10):
            check_idtx_scans(encoder, decoders, scratch, depth)
            check_fsc(encoder, decoders, scratch, depth)
            clip = scratch / "screen.y4m"
            fmt = pattern(clip, depth)
            expected = None
            # Repeated patches should make skipped block copies cheaper than
            # regular intra prediction. Check the decoder with filters on.
            copies = []
            for threads in (1, 4):
                stream = scratch / f"copy-{threads}.ivf"
                recon = scratch / f"copy-{threads}.yuv"
                encode(encoder, clip, stream, recon, 125, threads, [
                    "--screen-content", "force", "--intrabc", "1", "--palette", "0",
                    "--keyint", "1", "--preset", "8", "--sb-size", "64",
                ])
                copies.append((stream.read_bytes(), recon.read_bytes()))
                if threads == 1:
                    errors = judge(stream, recon, fmt, decoders, scratch)
                    if errors:
                        raise AssertionError(errors)
            if copies[0] != copies[1]:
                raise AssertionError("block copy differs between thread counts")
            encode(encoder, clip, stream, recon, 125, 1, [
                "--screen-content", "force", "--intrabc", "0", "--palette", "0",
                "--keyint", "1", "--preset", "8", "--sb-size", "64",
            ])
            if len(copies[0][0]) >= len(stream.read_bytes()):
                raise AssertionError("no saving on repeated patches")
            # With separate trees the skipped copy covers luma only. Chroma
            # still needs a mode, coefficients and its own neighbour contexts.
            encode(encoder, clip, stream, recon, 125, 1, [
                "--screen-content", "force", "--intrabc", "1", "--palette", "0",
                "--keyint", "1", "--preset", "8", "--sb-size", "64", "--sdp", "1",
            ])
            errors = judge(stream, recon, fmt, decoders, scratch)
            if errors:
                raise AssertionError(errors)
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
