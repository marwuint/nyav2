#!/usr/bin/env python3
"""Test bench of the rate control modes: what a mode spends against what it was asked for.

    tools/rate_bench.py run --name NAME --mode vbr|cbr|capped --encoder TEMPLATE
        --decoder TEMPLATE [--targets KBPS ...] [--crf-qps QP ...] [--frames N] [CLIP ...]
    tools/rate_bench.py report RESULT.json [RESULT.json ...]
    tools/rate_bench.py selftest

`run` encodes every clip at every target bitrate in the mode, and at every `--crf-qps` in
constant quality as the reference, then writes `OUT/NAME.json` and prints the report. The
encoder template is a command line with the fields `{input}`, `{output}`, `{frames}`, `{stats}`
and `{rate}`; the bench fills `{rate}` with the options of the point:

    vbr     --rc vbr --tbr TARGET
    cbr     --rc cbr --tbr TARGET --buf-sz SIZE --buf-initial-sz INITIAL --buf-optimal-sz OPTIMAL
    capped  --qp QP --mbr TARGET          (QP from --capped-qp)
    crf     --qp QP                       (the reference)

Everything else, such as the preset and `--pred-structure ld` for `cbr`, belongs in the
template, so the reference is coded with the same tools as the mode. The decoder template has
`{input}` and `{output}` and must write a Y4M file, as for `tools/bench.py`.

For each point the report gives, from the encoder's statistics file (`--stats`):

- the achieved bitrate over the coded pictures and its distance from the target in percent;
- the lowest and highest quantizer index of the base layer, which shows a clip that cannot
  reach a target at any quantizer;
- the decoder buffer of `--buffer SIZE,INITIAL` milliseconds, filled at the target bitrate and
  emptied by each picture in decode order: `late` counts the pictures that had not arrived in
  full when their turn came (the buffer ran empty; the failure a constant bitrate must not
  have), `full` the pictures after which the buffer was full, so that the channel idled or
  padded, and `low` is the lowest level in milliseconds;
- PSNR-Y and the metrics of `--metrics`, from `tools/bench.py` and `tools/metrics.py`.

Under the points of each clip comes the BD-rate of the mode against the reference, by metric:
the bits the mode needs for the quality that constant quality reaches at the same bitrate, in
percent. It is `n/a` where the two curves share no quality range. `--tolerance PERCENT` makes
`run` and `report` exit with 1 when a point misses its target by more, and `--no-late` when a
picture is late.

The bench times nothing, so it claims no cores; `--jobs` encodes run side by side.
`selftest` checks the buffer arithmetic and the statistics parser.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing
import os
import shlex
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import bench
import metrics

MAGIC = "nyav2-pass-stats 1"
COLUMNS = (
    "display",
    "decode",
    "type",
    "layer",
    "scene_cut",
    "qindex",
    "bits",
    "blocks",
    "intra_cost",
    "inter_cost",
    "intra_blocks",
    "mean",
)
QUALITY = ("psnr_y", "ssimulacra2", "xpsnr")


class RateBenchError(Exception):
    pass


# ---- The statistics file and the buffer ----------------------------------------------------


def parse_stats(text: str) -> list[dict[str, int]]:
    """The pictures of a statistics file, in the order written (decode order)."""
    lines = text.splitlines()
    if len(lines) < 2 or lines[0] != MAGIC or tuple(lines[1].split("\t")) != COLUMNS:
        raise RateBenchError("not a statistics file of this version")
    pictures = []
    for number, line in enumerate(lines[2:], start=3):
        fields = line.split("\t")
        if len(fields) != len(COLUMNS):
            raise RateBenchError(f"line {number}: {len(fields)} fields, expected {len(COLUMNS)}")
        pictures.append(dict(zip(COLUMNS, map(int, fields))))
    return pictures


def frame_rate(clip: Path) -> tuple[int, int]:
    with open(clip, "rb") as f:
        fields = f.readline().decode("ascii").split()
    num, den = next(f[1:] for f in fields if f[0] == "F").split(":")
    return int(num), int(den)


@dataclasses.dataclass(frozen=True)
class Buffer:
    """What a decoder buffer does over a stream; levels in milliseconds of the bitrate."""

    late: int
    full: int
    low: float
    high: float


def simulate_buffer(
    bits: list[int], bitrate: int, rate: tuple[int, int], size_ms: int, initial_ms: int
) -> Buffer:
    """Fills a buffer at `bitrate` bits per second and takes each picture out at its turn."""
    size = bitrate * size_ms / 1000
    level = bitrate * initial_ms / 1000
    share = bitrate * rate[1] / rate[0]
    late = full = 0
    low = high = level
    for picture in bits:
        level -= picture
        low = min(low, level)
        late += level < 0
        level += share
        if level > size:
            level = size
            full += 1
        high = max(high, level)
    return Buffer(late, full, low * 1000 / bitrate, high * 1000 / bitrate)


# ---- One point -----------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Task:
    clip: Path
    kind: str  # the mode, or "crf"
    value: int  # kbps, or the qp of "crf"
    rate: str
    encoder: str
    decoder: str
    frames: int
    buffer: tuple[int, int]
    metrics: tuple[str, ...]
    backend: tuple[str, ...]
    keep: Path | None


def measure(task: Task) -> dict:
    preferred = dict(item.split("=", 1) for item in task.backend)
    backends, _ = metrics.plan(task.metrics, preferred)
    with tempfile.TemporaryDirectory(prefix="rate-bench-") as directory:
        work = task.keep or Path(directory)
        stem = f"{task.clip.stem}-{task.kind}{task.value}"
        stream, stats, decoded = (work / f"{stem}.{e}" for e in ("ivf", "stats", "y4m"))
        fields = {"input": str(task.clip), "frames": task.frames, "rate": task.rate}
        encode = task.encoder.format(output=str(stream), stats=str(stats), **fields)
        decode = task.decoder.format(input=str(stream), output=str(decoded))
        for command in (encode, decode):
            done = subprocess.run(shlex.split(command), capture_output=True, text=True)
            if done.returncode != 0:
                raise RateBenchError(f"{command}\n{done.stderr}")
        pictures = parse_stats(stats.read_text())
        if len(pictures) != task.frames:
            raise RateBenchError(f"{stats}: {len(pictures)} pictures, expected {task.frames}")
        scores = metrics.measure(backends, task.clip, decoded, task.frames)
        quality = bench.quality(task.clip, decoded, task.frames)
        payload = bench.payload_bytes(stream)
        decoded.unlink()
    rate = frame_rate(task.clip)
    bits = [p["bits"] for p in pictures]
    achieved = sum(bits) * rate[0] / (rate[1] * len(bits))
    base = [p["qindex"] for p in pictures if p["layer"] == 0]
    point = {
        "clip": task.clip.stem,
        "kind": task.kind,
        "value": task.value,
        "frames": task.frames,
        "bytes": payload,
        "achieved_kbps": achieved / 1000,
        "qindex": [min(base), max(base)],
        "keys": sum(p["type"] == 0 for p in pictures),
        "scene_cuts": [p["display"] for p in pictures if p["scene_cut"]],
        "psnr_y": quality["psnr_y"],
        **scores.pooled,
    }
    if task.kind != "crf":
        buffer = simulate_buffer(bits, task.value * 1000, rate, *task.buffer)
        point["error_percent"] = (achieved / (task.value * 1000) - 1) * 100
        point["buffer"] = dataclasses.asdict(buffer)
    return point


# ---- The report ----------------------------------------------------------------------------


def bd_rates(reference: list[dict], test: list[dict]) -> dict[str, float | None]:
    rates: dict[str, float | None] = {}
    for metric in QUALITY:
        if not all(metric in p for p in reference + test):
            continue
        try:
            rates[metric] = bench.bd_rate(
                [(p["bytes"], p[metric]) for p in reference],
                [(p["bytes"], p[metric]) for p in test],
            )
        except ValueError:
            rates[metric] = None
    return rates


def report_lines(result: dict) -> tuple[list[str], dict[str, list[float]]]:
    """The table of one result, and the BD-rates by metric over its clips."""
    lines = [
        "\t".join(
            ["name", "clip", "target", "kbps", "error%", "qindex", "late", "full", "low ms"]
            + ["psnr_y"]
        )
    ]
    rates: dict[str, list[float]] = {}
    clips = list(dict.fromkeys(p["clip"] for p in result["points"]))
    for clip in clips:
        points = [p for p in result["points"] if p["clip"] == clip]
        reference = [p for p in points if p["kind"] == "crf"]
        test = sorted((p for p in points if p["kind"] != "crf"), key=lambda p: p["value"])
        for p in test:
            buffer = p["buffer"]
            lines.append(
                "\t".join(
                    [result["name"], clip, str(p["value"]), f"{p['achieved_kbps']:.0f}"]
                    + [f"{p['error_percent']:+.2f}", f"{p['qindex'][0]}..{p['qindex'][1]}"]
                    + [str(buffer["late"]), str(buffer["full"]), f"{buffer['low']:.0f}"]
                    + [f"{p['psnr_y']:.2f}"]
                )
            )
        if len(reference) >= 2 and len(test) >= 2:
            cells = []
            for metric, rate in bd_rates(reference, test).items():
                cells.append(f"{metric} {'n/a' if rate is None else f'{rate:+.2f}'}")
                if rate is not None:
                    rates.setdefault(metric, []).append(rate)
            lines.append("\t".join([result["name"], clip, "BD-rate vs crf", *cells]))
    return lines, rates


def failures(result: dict, tolerance: float | None, no_late: bool) -> list[str]:
    failed = []
    for p in result["points"]:
        if p["kind"] == "crf":
            continue
        where = f"{result['name']} {p['clip']} at {p['value']} kbps"
        if tolerance is not None and abs(p["error_percent"]) > tolerance:
            failed.append(f"{where}: {p['error_percent']:+.2f}% from the target")
        if no_late and p["buffer"]["late"]:
            failed.append(f"{where}: {p['buffer']['late']} late picture(s)")
    return failed


def report(results: list[dict], tolerance: float | None, no_late: bool) -> int:
    failed = []
    for result in results:
        lines, rates = report_lines(result)
        print("\n".join(lines))
        errors = [abs(p["error_percent"]) for p in result["points"] if p["kind"] != "crf"]
        if errors:
            print(
                f"{result['name']}\tall\tmean |error| {statistics.mean(errors):.2f}%"
                f"\tworst {max(errors):.2f}%"
                + "".join(f"\t{m} {statistics.mean(r):+.2f}" for m, r in rates.items())
            )
        failed += failures(result, tolerance, no_late)
    for line in failed:
        print(f"FAIL {line}", file=sys.stderr)
    return 1 if failed else 0


# ---- Commands ------------------------------------------------------------------------------


def rate_options(args: argparse.Namespace, target: int) -> str:
    if args.mode == "vbr":
        return f"--rc vbr --tbr {target}"
    if args.mode == "cbr":
        size, initial, optimal = args.cbr_buffer
        return (
            f"--rc cbr --tbr {target} --buf-sz {size} --buf-initial-sz {initial}"
            f" --buf-optimal-sz {optimal}"
        )
    return f"--qp {args.capped_qp} --mbr {target}"


def run(args: argparse.Namespace) -> int:
    clips = [Path(c) for c in args.clips] or sorted(bench.SOURCES.glob("*.y4m"))
    if not clips:
        raise SystemExit(f"no clips given and none in {bench.SOURCES}")
    chosen = tuple(m for m in args.metrics.split(",") if m)
    _, skipped = metrics.plan(chosen, dict(item.split("=", 1) for item in args.backend))
    for note in skipped:
        print(f"skipped {note}", file=sys.stderr)
    buffer = tuple(args.cbr_buffer[:2]) if args.mode == "cbr" else tuple(args.buffer)
    if args.keep:
        args.keep.mkdir(parents=True, exist_ok=True)
    tasks = []
    for clip in clips:
        frames = args.frames or bench.y4m_frame_count(clip)
        shared = {
            "clip": clip,
            "encoder": args.encoder,
            "decoder": args.decoder,
            "frames": frames,
            "buffer": buffer,
            "metrics": chosen,
            "backend": tuple(args.backend),
            "keep": args.keep,
        }
        tasks += [Task(kind="crf", value=q, rate=f"--qp {q}", **shared) for q in args.crf_qps]
        tasks += [
            Task(kind=args.mode, value=t, rate=rate_options(args, t), **shared)
            for t in args.targets
        ]
    jobs = args.jobs or max(1, (os.cpu_count() or 2) // 2)
    with multiprocessing.Pool(min(jobs, len(tasks))) as pool:
        points = pool.map(measure, tasks, chunksize=1)
    result = {
        "name": args.name,
        "mode": args.mode,
        "encoder": args.encoder,
        "buffer_ms": list(buffer),
        "points": points,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / f"{args.name}.json"
    target.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {target}", file=sys.stderr)
    return report([result], args.tolerance, args.no_late)


def report_command(args: argparse.Namespace) -> int:
    results = [json.loads(path.read_text()) for path in args.results]
    return report(results, args.tolerance, args.no_late)


def selftest() -> int:
    # One second of buffer at 1000 bits per second and 10 pictures per second: a share is 100.
    steady = simulate_buffer([100] * 20, 1000, (10, 1), 1000, 500)
    assert steady == Buffer(late=0, full=0, low=400.0, high=500.0), steady
    # A picture of 700 bits finds 500 in the buffer: late once, and 200 short.
    burst = simulate_buffer([700, 0, 0], 1000, (10, 1), 1000, 500)
    assert (burst.late, burst.full, burst.low) == (2, 0, -200.0), burst
    # Empty pictures fill the buffer: it is full after the sixth and stays so.
    idle = simulate_buffer([0] * 8, 1000, (10, 1), 1000, 500)
    assert (idle.late, idle.full, idle.high) == (0, 3, 1000.0), idle
    # Frame rates are fractions: at 30000/1001 pictures per second a share is 1001 bits, and a
    # buffer that only comes back to its size is not full.
    ntsc = simulate_buffer([1001] * 3, 30000, (30000, 1001), 1000, 1000)
    assert (ntsc.late, ntsc.full, ntsc.low) == (0, 0, 28999 / 30), ntsc

    text = "\n".join([MAGIC, "\t".join(COLUMNS), "\t".join(map(str, range(12))), ""])
    assert parse_stats(text) == [dict(zip(COLUMNS, range(12)))]
    for broken in ("", MAGIC, text.replace("stats 1", "stats 2"), text + "1\t2\n"):
        try:
            parse_stats(broken)
        except RateBenchError:
            continue
        raise AssertionError(f"accepted {broken!r}")

    slower = [{"bytes": 1100 * 2**i, "psnr_y": 30 + 3 * i} for i in range(4)]
    faster = [{"bytes": 1000 * 2**i, "psnr_y": 30 + 3 * i} for i in range(4)]
    assert abs(bd_rates(faster, slower)["psnr_y"] - 10) < 1e-6
    apart = [{"bytes": 1000 * 2**i, "psnr_y": 50 + 3 * i} for i in range(4)]
    assert bd_rates(faster, apart) == {"psnr_y": None}
    print("rate_bench selftest passed")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def add_gates(command: argparse.ArgumentParser) -> None:
        command.add_argument("--tolerance", type=float, help="fail beyond this error in percent")
        command.add_argument("--no-late", action="store_true", help="fail on a late picture")

    run_parser = commands.add_parser("run", help="encode the clips at the targets and report")
    run_parser.add_argument("--name", required=True, help="label of this configuration")
    run_parser.add_argument("--mode", required=True, choices=("vbr", "cbr", "capped"))
    run_parser.add_argument("--encoder", required=True, help="encoder command template")
    run_parser.add_argument("--decoder", required=True, help="decoder command template")
    run_parser.add_argument("--targets", type=int, nargs="+", default=[1000, 3000, 8000, 20000])
    run_parser.add_argument("--crf-qps", type=int, nargs="*", default=[105, 125, 145, 165])
    run_parser.add_argument("--capped-qp", type=int, default=105, help="--qp of mode capped")
    run_parser.add_argument("--frames", type=int, default=0, help="frames per clip (0: all)")
    run_parser.add_argument("--jobs", type=int, default=0, help="encodes at once")
    run_parser.add_argument(
        "--buffer",
        type=int,
        nargs=2,
        default=[1000, 600],
        metavar=("SIZE", "INITIAL"),
        help="the reported buffer of vbr and capped, in milliseconds",
    )
    run_parser.add_argument(
        "--cbr-buffer",
        type=int,
        nargs=3,
        default=[1000, 600, 600],
        metavar=("SIZE", "INITIAL", "OPTIMAL"),
        help="the buffer of mode cbr, in milliseconds",
    )
    run_parser.add_argument(
        "--metrics", default="ssimulacra2,xpsnr", help="metrics besides PSNR-Y, comma-separated"
    )
    run_parser.add_argument("--backend", action="append", default=[], metavar="METRIC=NAME")
    run_parser.add_argument("--keep", type=Path, help="keep streams and statistics here")
    run_parser.add_argument("--out", type=Path, default=bench.ROOT / "out" / "rate_bench")
    run_parser.add_argument("clips", nargs="*", help="Y4M files (default: test/Sources/*.y4m)")
    add_gates(run_parser)
    run_parser.set_defaults(handler=run)

    report_parser = commands.add_parser("report", help="print the table of stored results")
    report_parser.add_argument("results", type=Path, nargs="+")
    add_gates(report_parser)
    report_parser.set_defaults(handler=report_command)

    commands.add_parser("selftest", help="check the buffer arithmetic and the parser").set_defaults(
        handler=lambda _args: selftest()
    )
    args = parser.parse_args()
    try:
        return args.handler(args)
    except (RateBenchError, bench.BenchError) as error:
        print(error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
