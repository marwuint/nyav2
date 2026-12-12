#!/usr/bin/env python3
"""Check that decoders reproduce the encoder's reconstruction, frame by frame.

    tools/conformance.py STREAM --recon FILE [--size WxH] [--bit-depth N] [--chroma F]
                         [--avm-dir DIR] [--avmdec PATH] [--dav2d PATH]
    tools/conformance.py --selftest [--clip NAME] [--frames N] [--sources DIR]
    tools/conformance.py --logic

A stream passes when every decoder outputs the same frames as the reconstruction, compared by
SHA-256 per frame. `avmdec` always runs; a second decoder runs when `--dav2d PATH` is given.
On the first difference the script prints the decoder, frame, plane and position, with both
sample values, and exits 1. Exit 0 means every decoder matched; 77 means the check was skipped
(a missing tool or clip); 2 means a usage error or a decoder that failed.

The reconstruction file is what `nyav2enc --recon` and `avmenc --recon` write: raw planar
frames in display order, luma then chroma, visible area only, one byte per sample at 8 bits and
two bytes (little-endian) at every other depth. The file has no header, so the size comes from
`--size` (an IVF stream carries it) and the bit depth from `--bit-depth` (default 10).

Decoder output formats, measured with the AVM build:

- `avmdec --rawvideo -o FILE` writes the same layout as the reconstruction. The width of a
  sample follows the stream's bit depth: 8-bit streams give bytes, 10-bit streams give 16-bit
  samples. `--output-bit-depth` would rescale the samples, so the script does not pass it.
- `dav2d -i STREAM -o FILE.yuv` writes the same layout as `dav1d`: planar, 8-bit as bytes and
  high bit depth as 16-bit little-endian, measured on nyav2enc's 8- and 10-bit streams.

Any decoder output is normalised to the layout above before it is compared. A 16-bit output of
an 8-bit stream is narrowed (every sample must be below 256) and an 8-bit output of a deeper
stream is widened, so a decoder's choice of sample width never decides the result.

`--selftest` proves the harness with AVM alone. It cuts a few frames out of a test clip, makes an
8-bit and a 10-bit version, encodes each with `avmenc` (which writes its own reconstruction),
checks that `avmdec` matches it, then flips one byte of the reconstruction and checks that the
harness exits 1 and names that byte. The clips come from the environment
variable NYAV2_TEST_SOURCES, else `--sources`, else `test/Sources` in this checkout. `--logic`
runs only the first part of that, which needs no tool and no clip.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PASS, FAIL, USAGE, SKIP = 0, 1, 2, 77
PLANE_NAMES = ("Y", "U", "V")
CHROMA_SHIFTS = {"420": (1, 1), "422": (1, 0), "444": (0, 0), "400": (1, 1)}


class HarnessError(Exception):
    """A problem with the inputs or a decoder, as opposed to a mismatch."""


class Skip(Exception):
    """A tool or a clip is missing, so the check cannot run."""


# ---- Frame layout --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FrameFormat:
    width: int
    height: int
    bit_depth: int = 10
    chroma: str = "420"

    def __post_init__(self) -> None:
        if self.width < 1 or self.height < 1:
            raise HarnessError(f"bad frame size {self.width}x{self.height}")
        if self.chroma not in CHROMA_SHIFTS:
            raise HarnessError(f"unknown chroma format {self.chroma!r}")
        if self.bit_depth not in (8, 10, 12):
            raise HarnessError(f"unsupported bit depth {self.bit_depth}")

    @property
    def bytes_per_sample(self) -> int:
        return 1 if self.bit_depth == 8 else 2

    @property
    def planes(self) -> list[tuple[int, int]]:
        """Visible (width, height) of each plane."""
        planes = [(self.width, self.height)]
        if self.chroma != "400":
            shift_x, shift_y = CHROMA_SHIFTS[self.chroma]
            chroma = ((self.width + shift_x) >> shift_x, (self.height + shift_y) >> shift_y)
            planes += [chroma, chroma]
        return planes

    @property
    def frame_samples(self) -> int:
        return sum(width * height for width, height in self.planes)

    @property
    def frame_bytes(self) -> int:
        return self.frame_samples * self.bytes_per_sample


def normalise(data: bytes, fmt: FrameFormat, frames: int, source: str) -> bytes:
    """Brings a decoder's raw output to the layout of the reconstruction file.

    `frames` is the number of frames the reconstruction holds. Output of that many frames at
    the expected sample width stays as it is. Output of that many frames at the other width is
    converted. Any other size is left alone when it is a whole number of frames, so that the
    comparison reports the frame count, and is an error otherwise.
    """
    samples = frames * fmt.frame_samples
    if len(data) != samples * fmt.bytes_per_sample:
        if fmt.bytes_per_sample == 1 and len(data) == 2 * samples:
            wide = struct.unpack(f"<{samples}H", data)
            if max(wide) > 255:
                raise HarnessError(f"{source}: 16-bit output has samples above 255 in an 8-bit check")
            return bytes(wide)
        if fmt.bytes_per_sample == 2 and len(data) == samples:
            return struct.pack(f"<{samples}H", *data)
        if len(data) % fmt.frame_bytes:
            raise HarnessError(
                f"{source}: output is {len(data)} bytes, not a whole number of "
                f"{fmt.width}x{fmt.height} frames of {fmt.frame_bytes} bytes"
            )
    return data


def frame_hashes(data: bytes, fmt: FrameFormat) -> list[str]:
    size = fmt.frame_bytes
    return [hashlib.sha256(data[start : start + size]).hexdigest() for start in range(0, len(data), size)]


# ---- Comparison ----------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Difference:
    frame: int
    plane: int
    x: int
    y: int
    expected: int
    actual: int

    def describe(self, who: str) -> str:
        return (
            f"{who}: frame {self.frame}, plane {PLANE_NAMES[self.plane]}, "
            f"x {self.x}, y {self.y}: reconstruction {self.expected}, decoder {self.actual}"
        )


def first_difference(expected: bytes, actual: bytes, fmt: FrameFormat) -> Difference | None:
    """The first sample, in frame, plane, row, column order, where the two buffers differ."""
    size = fmt.frame_bytes
    bps = fmt.bytes_per_sample
    frames = min(len(expected), len(actual)) // size
    for frame in range(frames):
        start = frame * size
        a = expected[start : start + size]
        b = actual[start : start + size]
        if a == b:
            continue
        offset = next(i for i in range(size) if a[i] != b[i])
        lo = offset - offset % bps
        sample = offset // bps
        for plane, (width, height) in enumerate(fmt.planes):
            if sample < width * height:
                y, x = divmod(sample, width)
                return Difference(
                    frame,
                    plane,
                    x,
                    y,
                    int.from_bytes(a[lo : lo + bps], "little"),
                    int.from_bytes(b[lo : lo + bps], "little"),
                )
            sample -= width * height
    return None


def compare_decoder(who: str, expected: bytes, decoded: bytes, fmt: FrameFormat) -> str | None:
    """None when `decoded` equals `expected` frame by frame, else a message naming the first
    difference."""
    wanted = frame_hashes(expected, fmt)
    got = frame_hashes(decoded, fmt)
    for frame, (a, b) in enumerate(zip(wanted, got)):
        if a != b:
            difference = first_difference(expected, decoded, fmt)
            assert difference is not None and difference.frame == frame
            return difference.describe(who)
    if len(wanted) != len(got):
        return f"{who}: decoded {len(got)} frames, the reconstruction has {len(wanted)}"
    return None


# ---- Decoders ------------------------------------------------------------------------------


def run(command: Sequence[str | Path], what: str) -> None:
    result = subprocess.run(
        [str(part) for part in command],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        tail = "\n".join((result.stderr or result.stdout).strip().splitlines()[-5:])
        raise HarnessError(f"{what} failed with exit code {result.returncode}:\n{tail}")


def decode(decoder: str, path: Path, stream: Path, output: Path) -> bytes:
    if decoder == "avmdec":
        run([path, "--rawvideo", "-o", output, stream], "avmdec")
    else:
        run([path, "-i", stream, "-o", output], decoder)
    return output.read_bytes()


def ivf_size(stream: Path) -> tuple[int, int] | None:
    """Width and height from an IVF header, or None for any other container."""
    with stream.open("rb") as handle:
        header = handle.read(32)
    if len(header) < 32 or header[:4] != b"DKIF":
        return None
    width, height = struct.unpack_from("<HH", header, 12)
    return width, height


def check_stream(
    stream: Path,
    recon: Path,
    fmt: FrameFormat,
    decoders: dict[str, Path],
    scratch: Path,
) -> int:
    expected = recon.read_bytes()
    if not expected or len(expected) % fmt.frame_bytes:
        raise HarnessError(
            f"{recon}: {len(expected)} bytes is not a whole number of {fmt.width}x{fmt.height} "
            f"{fmt.bit_depth}-bit {fmt.chroma} frames"
        )
    frames = len(expected) // fmt.frame_bytes
    status = PASS
    for name, path in decoders.items():
        decoded = normalise(decode(name, path, stream, scratch / f"{name}.yuv"), fmt, frames, name)
        problem = compare_decoder(name, expected, decoded, fmt)
        if problem is None:
            print(f"{name}: {frames} frames match, sha256 of each frame equal")
        else:
            print(problem)
            status = FAIL
    return status


# ---- Self-test -----------------------------------------------------------------------------


def find_tool(name: str, explicit: str | None, avm_dir: Path) -> Path:
    candidates = [Path(explicit)] if explicit else [avm_dir / "build" / name]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    found = None if explicit else shutil.which(name)
    if found:
        return Path(found)
    raise Skip(f"{name} not found at {candidates[0]}; build AVM there or pass --avm-dir")


def read_y4m_frames(path: Path, count: int) -> tuple[FrameFormat, list[bytes]]:
    """The first `count` frames of a 4:2:0 Y4M file as raw bytes, and its format."""
    with path.open("rb") as handle:
        tags = handle.readline().decode("ascii").split()
        width = next(int(tag[1:]) for tag in tags if tag[0] == "W")
        height = next(int(tag[1:]) for tag in tags if tag[0] == "H")
        colour = next((tag[1:] for tag in tags if tag[0] == "C"), "420")
        if not colour.startswith("420"):
            raise HarnessError(f"{path}: only 4:2:0 clips are supported, found C{colour}")
        depth = 10 if "p10" in colour else 8
        fmt = FrameFormat(width, height, depth)
        frames = []
        for _ in range(count):
            if not handle.readline().startswith(b"FRAME"):
                raise HarnessError(f"{path}: fewer than {count} frames")
            frames.append(handle.read(fmt.frame_bytes))
    return fmt, frames


def write_cut_clip(path: Path, source_fmt: FrameFormat, frames: list[bytes], crop: tuple[int, int], bit_depth: int) -> FrameFormat:
    """Writes the top left `crop` of each frame as a Y4M file, at 8 or 10 bits.

    An 8-bit clip is the 10-bit samples shifted right by two. Sizes must be even.
    """
    width, height = crop
    if source_fmt.bit_depth != 10 or width % 2 or height % 2:
        raise HarnessError("cutting needs a 10-bit source and an even crop size")
    if width > source_fmt.width or height > source_fmt.height:
        raise HarnessError("crop exceeds source dimensions")
    fmt = FrameFormat(width, height, bit_depth)
    with path.open("wb") as out:
        tag = "C420p10" if bit_depth == 10 else "C420"
        out.write(f"YUV4MPEG2 W{width} H{height} F25:1 Ip A1:1 {tag}\n".encode("ascii"))
        for frame in frames:
            out.write(b"FRAME\n")
            if len(frame) != source_fmt.frame_bytes:
                raise HarnessError("incomplete source frame")
            origin = 0
            for (plane_width, plane_height), (crop_width, crop_height) in zip(
                source_fmt.planes, fmt.planes
            ):
                for y in range(crop_height):
                    start = 2 * (origin + y * plane_width)
                    if bit_depth == 10:
                        out.write(frame[start : start + 2 * crop_width])
                    else:
                        row = struct.unpack_from(f"<{crop_width}H", frame, start)
                        out.write(bytes(sample >> 2 for sample in row))
                origin += plane_width * plane_height
    return fmt


def sources_dir(explicit: str | None) -> Path:
    return Path(os.environ.get("NYAV2_TEST_SOURCES") or explicit or ROOT / "test/Sources")


def logic_selftest() -> None:
    """Checks the comparison on constructed data. Needs no decoder and no clip."""
    for depth in (8, 10):
        fmt = FrameFormat(6, 4, depth)
        frames = 3
        samples = [(i * 7) % (1 << depth) for i in range(frames * fmt.frame_samples)]
        wide = struct.pack(f"<{len(samples)}H", *samples)
        data = bytes(samples) if depth == 8 else wide
        assert compare_decoder("same", data, data, fmt) is None
        # A decoder that writes the other sample width is normalised before the comparison.
        if depth == 8:
            assert normalise(wide, fmt, frames, "wide") == data
        else:
            narrow = bytes(sample & 255 for sample in samples)
            assert normalise(narrow, fmt, frames, "narrow") == struct.pack(
                f"<{len(narrow)}H", *narrow
            )
        # Output of the wrong frame count is kept, so the comparison can name it.
        assert normalise(data[: fmt.frame_bytes], fmt, frames, "short") == data[: fmt.frame_bytes]
        # One sample in each plane of the second frame, and the first difference wins.
        for plane, (width, height) in enumerate(fmt.planes):
            frame_offset = fmt.frame_samples + sum(w * h for w, h in fmt.planes[:plane])
            sample = frame_offset + 1 * width + 2
            bad = bytearray(data)
            at = sample * fmt.bytes_per_sample
            bad[at] ^= 1
            found = first_difference(data, bytes(bad), fmt)
            assert found == Difference(1, plane, 2, 1, samples[sample], samples[sample] ^ 1), found
            message = compare_decoder("d", data, bytes(bad), fmt)
            assert message is not None and f"frame 1, plane {PLANE_NAMES[plane]}, x 2, y 1" in message
        # A missing frame is reported when the shared frames agree.
        assert "decoded 2 frames" in (compare_decoder("d", data, data[: 2 * fmt.frame_bytes], fmt) or "")
    # Cut the top left 4x2 from a 6x4 frame. Both chroma planes have a stride of three.
    source = FrameFormat(6, 4)
    samples = [i * 21 for i in range(source.frame_samples)]
    frame = struct.pack("<36H", *samples)
    crop = [samples[i] for i in (0, 1, 2, 3, 6, 7, 8, 9, 24, 25, 30, 31)]
    with tempfile.TemporaryDirectory() as directory:
        cut = Path(directory) / "cut.y4m"
        for depth in (8, 10):
            fmt = write_cut_clip(cut, source, [frame], (4, 2), depth)
            expected = bytes(n >> 2 for n in crop) if depth == 8 else struct.pack("<12H", *crop)
            assert read_y4m_frames(cut, 1) == (fmt, [expected])
    # Odd sizes round chroma up, as the encoder's picture does.
    assert FrameFormat(17, 9, 8).planes == [(17, 9), (9, 5), (9, 5)]
    try:
        normalise(b"\0" * 7, FrameFormat(6, 4, 8), 1, "x")
    except HarnessError:
        pass
    else:
        raise AssertionError("a partial frame must be rejected")
    print("comparison logic: ok")


def selftest(args: argparse.Namespace) -> int:
    logic_selftest()
    avm_dir = Path(args.avm_dir)
    avmenc = find_tool("avmenc", None, avm_dir)
    avmdec = find_tool("avmdec", args.avmdec, avm_dir)
    clip = sources_dir(args.sources) / args.clip
    if not clip.is_file():
        raise Skip(f"clip {clip} is missing; set NYAV2_TEST_SOURCES or pass --sources")
    source_fmt, frames = read_y4m_frames(clip, args.frames)
    decoders = {"avmdec": avmdec}
    if args.dav2d:
        decoders["dav2d"] = Path(args.dav2d)

    with tempfile.TemporaryDirectory(prefix="conformance-") as name:
        scratch = Path(name)
        for depth in (8, 10):
            tag = f"{depth}-bit"
            cut = scratch / f"clip{depth}.y4m"
            fmt = write_cut_clip(cut, source_fmt, frames, (args.width, args.height), depth)
            stream = scratch / f"stream{depth}.ivf"
            recon = scratch / f"recon{depth}.yuv"
            # `avmenc` stops to ask when its settings look odd, so it gets no terminal input.
            run(
                [
                    avmenc, "--ivf", "-o", stream, f"--recon={recon}", f"--limit={args.frames}",
                    "--cpu-used=9", "--lag-in-frames=0", "--qp=150", "--threads=1", cut,
                ],
                f"avmenc ({tag})",
            )
            expected_bytes = args.frames * fmt.frame_bytes
            if recon.stat().st_size != expected_bytes:
                raise HarnessError(
                    f"avmenc wrote {recon.stat().st_size} reconstruction bytes at {tag}, "
                    f"expected {expected_bytes}"
                )
            if check_stream(stream, recon, fmt, decoders, scratch) != PASS:
                print(f"self-test failed: avmdec does not match avmenc's reconstruction at {tag}")
                return FAIL

            # Flip one bit in the middle of the last frame's V plane, through the command line,
            # so that the exit status is the one a user would see.
            corrupt = scratch / f"corrupt{depth}.yuv"
            data = bytearray(recon.read_bytes())
            plane_width, plane_height = fmt.planes[2]
            frame = args.frames - 1
            x, y = plane_width // 3, plane_height // 2
            sample = fmt.frame_samples - plane_width * plane_height + y * plane_width + x
            at = frame * fmt.frame_bytes + sample * fmt.bytes_per_sample
            data[at] ^= 1
            corrupt.write_bytes(data)
            result = subprocess.run(
                [
                    sys.executable, __file__, str(stream), "--recon", str(corrupt),
                    "--size", f"{fmt.width}x{fmt.height}", "--bit-depth", str(depth),
                    "--avmdec", str(avmdec),
                ],
                capture_output=True, text=True, check=False,
            )
            wanted = f"frame {frame}, plane V, x {x}, y {y}"
            if result.returncode != FAIL or wanted not in result.stdout:
                print(f"self-test failed: the corrupted {tag} reconstruction was not reported")
                print(f"exit code {result.returncode}, expected {FAIL}; wanted '{wanted}'")
                print(result.stdout + result.stderr)
                return FAIL
            print(f"{tag}: corruption reported as expected ({result.stdout.strip()})")
    print("self-test passed")
    return PASS


# ---- Command line --------------------------------------------------------------------------


def parse_size(text: str) -> tuple[int, int]:
    try:
        width, height = text.lower().split("x")
        return int(width), int(height)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not WIDTHxHEIGHT") from None


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stream", nargs="?", type=Path, help="bitstream to decode (IVF or OBU)")
    parser.add_argument("--recon", type=Path, help="the encoder's reconstruction file")
    parser.add_argument("--size", type=parse_size, help="WxH; read from an IVF header if absent")
    parser.add_argument("--bit-depth", type=int, default=10, choices=(8, 10, 12))
    parser.add_argument("--chroma", default="420", choices=sorted(CHROMA_SHIFTS))
    parser.add_argument(
        "--avm-dir",
        default=os.environ.get("NYAV2_AVM_DIR", str(ROOT.parent / "av2-ref/avm")),
        help="AVM checkout whose build/ holds avmenc and avmdec (default: $NYAV2_AVM_DIR, "
        "else ../av2-ref/avm)",
    )
    parser.add_argument("--avmdec", help="path of avmdec, instead of <avm-dir>/build/avmdec")
    parser.add_argument("--dav2d", help="path of dav2d; a second decoder to check")
    parser.add_argument("--selftest", action="store_true", help="prove the harness with avmenc and avmdec")
    parser.add_argument("--logic", action="store_true", help="check the comparison on constructed data only")
    parser.add_argument("--clip", default="blue_sky_1080p25-48f-10b.y4m", help="selftest: clip name")
    parser.add_argument("--frames", type=int, default=3, help="selftest: frames to encode")
    parser.add_argument("--width", type=int, default=176, help="selftest: crop width")
    parser.add_argument("--height", type=int, default=144, help="selftest: crop height")
    parser.add_argument("--sources", help="selftest: directory of clips")
    args = parser.parse_args(argv)

    try:
        if args.logic:
            logic_selftest()
            return PASS
        if args.selftest:
            return selftest(args)
        if args.stream is None or args.recon is None:
            parser.error("give a stream and --recon, or --selftest")
        size = args.size or ivf_size(args.stream)
        if size is None:
            parser.error("--size is needed: the stream is not an IVF file")
        fmt = FrameFormat(size[0], size[1], args.bit_depth, args.chroma)
        avm_dir = Path(args.avm_dir)
        try:
            decoders = {"avmdec": find_tool("avmdec", args.avmdec, avm_dir)}
            if args.dav2d:
                decoders["dav2d"] = find_tool("dav2d", args.dav2d, avm_dir)
        except Skip as missing:
            raise HarnessError(str(missing)) from None
        with tempfile.TemporaryDirectory(prefix="conformance-") as scratch:
            return check_stream(args.stream, args.recon, fmt, decoders, Path(scratch))
    except Skip as skip:
        print(f"skipped: {skip}")
        return SKIP
    except HarnessError as error:
        print(f"conformance: {error}", file=sys.stderr)
        return USAGE


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
