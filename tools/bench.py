#!/usr/bin/env python3
"""Measure an encoder's speed and compression, and compare encoders by BD-rate.

    tools/bench.py run --name NAME --encoder TEMPLATE --decoder TEMPLATE [--qps ...] [CLIP ...]
    tools/bench.py compare REFERENCE.json TEST.json [TEST.json ...]
    tools/bench.py selftest

`run` encodes every clip at every QP on one pinned core and writes `NAME.json`. For each
encode it records the CPU time of the encoder process, the payload bytes of the bitstream
(the IVF container excluded), and these scores of the decoded pictures against the source:
PSNR and SSIM from ffmpeg, then SSIMULACRA2, Butteraugli, XPSNR and VMAF from
`tools/metrics.py`. Metrics whose tool is missing are skipped, with the reason on standard
error; `--metrics` and `--backend` choose among them. A template is a command line with the
fields `{input}`, `{output}`, `{qp}` and `{frames}`; the decoder template reads the bitstream
as `{input}` and must write a Y4M file to `{output}`. The encoder command must itself ask for
one thread.

`compare` prints one row per clip and one for all clips: the encode time relative to the
reference and the BD-rate for each metric. A metric that two results measured with different
backends prints `n/a`, because the backends' scores differ. BD-rate is the mean difference in
bitrate at equal quality, in percent, negative when the test encoder needs fewer bits. Each
rate-quality curve is a PCHIP interpolant of log(bytes) over the metric, integrated over the
quality range that both curves cover.

`selftest` checks the interpolation and the BD-rate arithmetic on constructed curves.
Docs/architecture.md gives the command lines for the reference encoders.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

import metrics

ROOT = Path(__file__).resolve().parent.parent
QPS = (110, 145, 180, 210)
METRICS = tuple(metrics.AXES)


# ---- Rate-quality curves -------------------------------------------------------------------


def pchip_slopes(x: list[float], y: list[float]) -> list[float]:
    """Slopes of the monotone cubic interpolant (Fritsch and Carlson) at each point."""
    n = len(x)
    h = [x[i + 1] - x[i] for i in range(n - 1)]
    m = [(y[i + 1] - y[i]) / h[i] for i in range(n - 1)]
    if n == 2:
        return [m[0], m[0]]

    def edge(h0: float, h1: float, m0: float, m1: float) -> float:
        d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        if d * m0 <= 0:
            return 0.0
        if m0 * m1 <= 0 and abs(d) > 3 * abs(m0):
            return 3 * m0
        return d

    d = [edge(h[0], h[1], m[0], m[1])]
    for k in range(1, n - 1):
        if m[k - 1] * m[k] <= 0:
            d.append(0.0)
        else:
            w1 = 2 * h[k] + h[k - 1]
            w2 = h[k] + 2 * h[k - 1]
            d.append((w1 + w2) / (w1 / m[k - 1] + w2 / m[k]))
    d.append(edge(h[-1], h[-2], m[-1], m[-2]))
    return d


def pchip_integral(x: list[float], y: list[float], lo: float, hi: float) -> float:
    """Integral of the PCHIP interpolant through (x, y) from `lo` to `hi`."""
    d = pchip_slopes(x, y)

    def piece(i: int, t: float) -> float:
        # Integral over [x[i], t] of the cubic Hermite piece on [x[i], x[i + 1]].
        h = x[i + 1] - x[i]
        s = (t - x[i]) / h
        h00 = s**4 / 2 - s**3 + s
        h10 = s**4 / 4 - 2 * s**3 / 3 + s**2 / 2
        h01 = -(s**4) / 2 + s**3
        h11 = s**4 / 4 - s**3 / 3
        return h * (y[i] * h00 + h * d[i] * h10 + y[i + 1] * h01 + h * d[i + 1] * h11)

    total = 0.0
    for i in range(len(x) - 1):
        a = max(lo, x[i])
        b = min(hi, x[i + 1])
        if a < b:
            total += piece(i, b) - piece(i, a)
    return total


def bd_rate(reference: list[tuple[float, float]], test: list[tuple[float, float]]) -> float:
    """BD-rate in percent of `test` against `reference`; each a list of (bytes, quality).

    Quality must increase with bytes, so a metric where lower is better enters negated.
    """

    def curve(points: list[tuple[float, float]]) -> tuple[list[float], list[float]]:
        ordered = sorted(points, key=lambda p: p[1])
        quality = [q for _, q in ordered]
        if len(ordered) < 2 or any(b <= a for a, b in zip(quality, quality[1:])):
            raise ValueError(f"need two or more points of increasing quality, got {ordered}")
        return quality, [math.log(rate) for rate, _ in ordered]

    ref_q, ref_r = curve(reference)
    test_q, test_r = curve(test)
    lo = max(ref_q[0], test_q[0])
    hi = min(ref_q[-1], test_q[-1])
    if lo >= hi:
        raise ValueError("the two curves share no quality range")
    difference = pchip_integral(test_q, test_r, lo, hi) - pchip_integral(ref_q, ref_r, lo, hi)
    return (math.exp(difference / (hi - lo)) - 1) * 100


def selftest() -> int:
    def close(a: float, b: float) -> bool:
        return abs(a - b) < 1e-9

    curve = [(1000.0, 30.0), (2100.0, 34.0), (4300.0, 37.5), (9000.0, 40.0)]
    assert close(bd_rate(curve, curve), 0.0)
    assert close(bd_rate(curve, [(r * 1.1, q) for r, q in curve]), 10.0)
    assert close(bd_rate([(r * 1.25, q) for r, q in curve], curve), -20.0)
    # The same curve sampled at other qualities: log(rate) linear in quality, so PCHIP is exact.
    line_a = [(math.exp(0.2 * q), q) for q in (30.0, 33.0, 36.0, 41.0)]
    line_b = [(math.exp(0.2 * q), q) for q in (31.0, 32.5, 38.0, 43.0)]
    assert close(bd_rate(line_a, line_b), 0.0)
    assert close(bd_rate(line_a, [(r * 0.9, q) for r, q in line_b]), -10.0)
    # The interpolant passes through the points and never leaves the range of its neighbours.
    x = [0.0, 1.0, 3.0, 4.0, 7.0]
    y = [0.0, 0.1, 5.0, 5.0, 9.0]
    assert close(pchip_integral(x, y, 0.0, 7.0), sum(pchip_integral(x, y, a, a + 1) for a in range(7)))
    slopes = pchip_slopes(x, y)
    assert slopes[2] == 0.0 and slopes[3] == 0.0 and all(s >= 0 for s in slopes)
    for bad in ([(1.0, 30.0)], [(1.0, 30.0), (2.0, 30.0)]):
        try:
            bd_rate(curve, bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
    print("selftest passed")
    return 0


# ---- Running an encoder --------------------------------------------------------------------


def y4m_frame_count(path: Path) -> int:
    """Frames in a Y4M file, from its header and size."""
    with open(path, "rb") as f:
        header = f.readline()
    fields = header.decode("ascii").split()
    if fields[0] != "YUV4MPEG2":
        raise ValueError(f"{path} is not a Y4M file")
    width = int(next(f[1:] for f in fields if f[0] == "W"))
    height = int(next(f[1:] for f in fields if f[0] == "H"))
    colour = next((f[1:] for f in fields if f[0] == "C"), "420")
    bytes_per_sample = 1 if re.fullmatch(r"(mono|4\d\d)(jpeg|mpeg2|paldv)?", colour) else 2
    chroma = {"420": 0.5, "422": 1.0, "444": 2.0, "mon": 0.0}[colour[:3]]
    frame = int(width * height * (1 + chroma)) * bytes_per_sample + len(b"FRAME\n")
    return (path.stat().st_size - len(header)) // frame


def payload_bytes(path: Path) -> int:
    """Bytes of coded data: the frame payloads of an IVF file, or the whole of any other file."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        if f.read(4) != b"DKIF":
            return size
        f.seek(4 + 2)
        header = int.from_bytes(f.read(2), "little")
        offset = header
        total = 0
        while offset + 12 <= size:
            f.seek(offset)
            frame = int.from_bytes(f.read(4), "little")
            total += frame
            offset += 12 + frame
        return total


def timed(command: list[str]) -> tuple[float, float]:
    """Runs `command`; returns its CPU seconds (user plus system) and its wall seconds."""
    start = time.monotonic()
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    errors = process.stderr.read()
    _, status, usage = os.wait4(process.pid, 0)
    wall = time.monotonic() - start
    process.returncode = os.waitstatus_to_exitcode(status)
    if process.returncode != 0:
        sys.stderr.write(errors.decode(errors="replace"))
        raise SystemExit(f"failed ({process.returncode}): {shlex.join(command)}")
    return usage.ru_utime + usage.ru_stime, wall


def quality(source: Path, decoded: Path, frames: int) -> dict[str, float]:
    """PSNR and SSIM from ffmpeg."""
    # ffmpeg pairs pictures by timestamp and repeats the last picture of the shorter input.
    # Both would pair the wrong pictures: a decoder may write no frame rate (avmdec writes
    # F0:0), and the source is longer than a partial encode. So both inputs get one frame
    # rate, are cut to `frames` pictures, and are numbered from zero.
    cut = f"trim=end_frame={frames},setpts=N"
    graph = (
        f"[0:v]{cut},split[d0][d1];[1:v]{cut},split[r0][r1];"
        "[d0][r0]psnr=shortest=1;[d1][r1]ssim=shortest=1"
    )
    log = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-r", "25", "-i", str(decoded)]
        + ["-r", "25", "-i", str(source), "-filter_complex", graph, "-f", "null", "-"],
        check=True,
        capture_output=True,
        text=True,
    ).stderr
    psnr = re.search(r"PSNR y:([\d.]+|inf) u:([\d.]+|inf) v:([\d.]+|inf)", log)
    ssim = re.search(r"SSIM Y:[\d.]+ \(([\d.]+|inf)\)", log)
    if not psnr or not ssim:
        raise SystemExit(f"no PSNR or SSIM in the ffmpeg output:\n{log}")
    return {
        "psnr_y": float(psnr[1]),
        "psnr_u": float(psnr[2]),
        "psnr_v": float(psnr[3]),
        "ssim_y_db": float(ssim[1]),
    }


def run(args: argparse.Namespace) -> int:
    clips = [Path(c).resolve() for c in args.clips] or sorted((ROOT / "test/Sources").glob("*.y4m"))
    if not clips:
        raise SystemExit("no clips given and none in test/Sources")
    work = args.out / args.name
    work.mkdir(parents=True, exist_ok=True)
    chosen = tuple(args.metrics.split(","))
    if unknown := set(chosen) - set(metrics.METRICS):
        raise SystemExit(f"unknown metrics {sorted(unknown)}; choose from {metrics.METRICS}")
    preferred = dict(item.split("=", 1) for item in args.backend)
    backends, skipped = metrics.plan(chosen, preferred)
    for note in skipped:
        print(f"skipped {note}", file=sys.stderr)
    print("metrics:", ", ".join(f"{b.metric}/{b.name}" for b in backends), file=sys.stderr)
    points = []
    for clip in clips:
        frames = min(args.frames or sys.maxsize, y4m_frame_count(clip))
        for qp in args.qps:
            stream = work / f"{clip.stem}-qp{qp}.{args.extension}"
            decoded = work / f"{clip.stem}-qp{qp}.y4m"
            fields = {"input": str(clip), "qp": qp, "frames": frames}
            encode = shlex.split(args.encoder.format(output=str(stream), **fields))
            decode = shlex.split(args.decoder.format(input=str(stream), output=str(decoded)))
            runs = [timed(["taskset", "-c", str(args.cpu), *encode]) for _ in range(args.runs)]
            subprocess.run(decode, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if y4m_frame_count(decoded) != frames:
                raise SystemExit(f"{decoded}: {y4m_frame_count(decoded)} frames, expected {frames}")
            scores = metrics.measure(backends, clip, decoded, frames)
            point = {
                "clip": clip.stem,
                "qp": qp,
                "frames": frames,
                "bytes": payload_bytes(stream),
                "cpu_seconds": statistics.median(cpu for cpu, _ in runs),
                "cpu_seconds_range": [min(cpu for cpu, _ in runs), max(cpu for cpu, _ in runs)],
                "wall_seconds": statistics.median(wall for _, wall in runs),
                **quality(clip, decoded, frames),
                **scores.pooled,
                "metric_seconds": scores.seconds,
                "per_frame": scores.frames,
            }
            decoded.unlink()
            points.append(point)
            print(json.dumps({k: v for k, v in point.items() if k != "per_frame"}), flush=True)
    result = {
        "name": args.name,
        "encoder": args.encoder,
        "decoder": args.decoder,
        "cpu": args.cpu,
        "runs": args.runs,
        "backends": {b.metric: b.name for b in backends},
        "skipped": skipped,
        "points": points,
    }
    target = args.out / f"{args.name}.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {target}", file=sys.stderr)
    return 0


# ---- Comparing results ---------------------------------------------------------------------


def by_clip(result: dict) -> dict[str, list[dict]]:
    clips: dict[str, list[dict]] = {}
    for point in result["points"]:
        clips.setdefault(point["clip"], []).append(point)
    return clips


def different_backends(reference: dict, test: dict, metric: str) -> bool:
    """True when the two results scored `metric` with different backends."""
    group = metrics.AXES[metric][0]
    used = [r.get("backends", {}).get(group) for r in (reference, test)]
    return bool(group) and used[0] != used[1]


def compare(args: argparse.Namespace) -> int:
    reference = json.loads(args.reference.read_text())
    ref_clips = by_clip(reference)
    print("\t".join(["encoder", "clip", "time_ratio", *(f"bd_rate_{m}_percent" for m in METRICS)]))
    for path in args.tests:
        test = json.loads(path.read_text())
        test_clips = by_clip(test)
        clips = [c for c in ref_clips if c in test_clips]
        if not clips:
            raise SystemExit(f"{path} and {args.reference} share no clip")
        rates: dict[str, list[float]] = {m: [] for m in METRICS}
        ref_time = test_time = 0.0
        for clip in clips:
            ref_points, test_points = ref_clips[clip], test_clips[clip]
            if ref_points[0]["frames"] != test_points[0]["frames"]:
                raise SystemExit(f"{clip}: the two results encode different frame counts")
            ref_seconds = sum(p["cpu_seconds"] for p in ref_points)
            test_seconds = sum(p["cpu_seconds"] for p in test_points)
            ref_time += ref_seconds
            test_time += test_seconds
            cells = [f"{test_seconds / ref_seconds:.4f}"]
            for metric in METRICS:
                if metric not in ref_points[0] or metric not in test_points[0]:
                    cells.append("n/a")
                    continue
                if different_backends(reference, test, metric):
                    cells.append("n/a")
                    continue
                sign = 1 if metrics.AXES[metric][1] else -1
                rate = bd_rate(
                    [(p["bytes"], sign * p[metric]) for p in ref_points],
                    [(p["bytes"], sign * p[metric]) for p in test_points],
                )
                rates[metric].append(rate)
                cells.append(f"{rate:+.2f}")
            print("\t".join([test["name"], clip, *cells]))
        means = [f"{statistics.mean(rates[m]):+.2f}" if rates[m] else "n/a" for m in METRICS]
        print("\t".join([test["name"], "all", f"{test_time / ref_time:.4f}", *means]))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run_parser = commands.add_parser("run", help="encode the clips and record time, bytes, quality")
    run_parser.add_argument("--name", required=True, help="label of this encoder configuration")
    run_parser.add_argument("--encoder", required=True, help="encoder command template")
    run_parser.add_argument("--decoder", required=True, help="decoder command template")
    run_parser.add_argument("--qps", type=int, nargs="+", default=list(QPS))
    run_parser.add_argument("--frames", type=int, default=0, help="frames per clip (0: all)")
    run_parser.add_argument("--extension", default="ivf", help="bitstream file extension")
    run_parser.add_argument("--cpu", type=int, default=os.cpu_count() // 2, help="core to pin to")
    run_parser.add_argument("--runs", type=int, default=1, help="encodes per point; median time")
    run_parser.add_argument(
        "--metrics",
        default=",".join(metrics.METRICS),
        help="comma-separated metrics besides PSNR and SSIM (default: all)",
    )
    run_parser.add_argument(
        "--backend",
        action="append",
        default=[],
        metavar="METRIC=NAME",
        help="backend for a metric, for example ssimulacra2=vship-vulkan; repeatable",
    )
    run_parser.add_argument("--out", type=Path, default=ROOT / "out" / "bench")
    run_parser.add_argument("clips", nargs="*", help="Y4M files (default: test/Sources/*.y4m)")
    run_parser.set_defaults(function=run)

    compare_parser = commands.add_parser("compare", help="time ratio and BD-rate vs a reference")
    compare_parser.add_argument("reference", type=Path)
    compare_parser.add_argument("tests", type=Path, nargs="+")
    compare_parser.set_defaults(function=compare)

    commands.add_parser("selftest", help="check the BD-rate arithmetic").set_defaults(
        function=lambda _args: selftest()
    )

    args = parser.parse_args()
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
