#!/usr/bin/env python3
"""Measure an encoder's speed and compression, and compare encoders by BD-rate.

    tools/bench.py run --name NAME --encoder TEMPLATE --decoder TEMPLATE [--qps ...] [CLIP ...]
    tools/bench.py batch SPEC.json [--jobs N] [--timeout SECONDS] [--foreground]
    tools/bench.py rescore SPEC.json [--out OUT] [--metrics cvvdp,vmaf_neg] [--jobs N]
    tools/bench.py compare REFERENCE.json TEST.json [TEST.json ...]
    tools/bench.py selftest

`run` encodes every clip at every QP on one physical core and writes `NAME.json`. For each
encode it records the CPU time of the encoder process, its peak resident set and context
switches, its user-space cycles, instructions and L1 data-cache load misses and its page faults
(from `perf stat`, when perf is usable; else a note on standard error and no counters), the
payload bytes of the bitstream (the IVF container excluded), the mean clock (cycles per CPU
second), and these scores of the decoded pictures against the source: PSNR and SSIM from
ffmpeg, then SSIMULACRA2, Butteraugli, XPSNR, VMAF, VMAF-NEG and CVVDP (ColorVideoVDP, JOD;
the value of the last frame, which scores the whole sequence) from `tools/metrics.py`. Metrics whose
tool is missing are skipped, with the reason on standard error; `--metrics` and `--backend`
choose among them. A template is a command line with the fields `{input}`, `{output}`, `{qp}`
and `{frames}`; the decoder template reads the bitstream as `{input}` and must write a Y4M file
to `{output}`. The encoder command must itself ask for one thread.

Which build to time: the checked `build` never (contracts and hardening are on); `build-timing`
(`tools/builds.py setup timing`) for before/after rows inside the project; `build-release` or
`build-release-pgo` for rows against another encoder, whose Release binaries have no hardening
(see "Builds" in Docs/architecture.md).

The core comes from `tools/cores.py`: `--cpu auto` (the default) claims a free physical core
for the whole run, waiting while none is free, and `--cpu N` claims the core that holds CPU N.
The claim is machine-wide, covers both SMT threads, and ends with the process.

`batch` runs a list of rows over clips and QPs on claimed cores, detached from the caller
(`setsid`; `--foreground` stays attached). The spec is a JSON file:

    {"id": "p8-vs-p12", "clips": ["test/Sources/old_town_cross_1080p50-48f-10b.y4m"],
     "qps": [110, 145, 180, 210], "frames": 0, "timeout": 1800, "extension": "ivf",
     "rows": [{"name": "p8", "encoder": "...", "decoder": "..."}, ...]}

Every point is written to `OUT/NAME/points/` as it finishes, so a restarted batch skips the
finished ones. Each clip of each row is a chain that runs from the highest QP down and stops
at the first encode that exceeds `timeout` seconds; the missing points are named in the
row's `missing` list and on standard error. Chains of one clip run side by side, so rows
interleave and share one machine state. Rows of one batch share its id.

`batch` returns after it prints `pid` and the log path. A shell that dies at ten minutes
cannot poll with `sleep` and then `tail` (that shape is rejected). Wait with
`timeout 590 tail --pid=PID -f /dev/null`, then read the log, and run the same `batch`
again to resume. `run` without `--qps` measures 110, 145, 180 and 210; the speed and
feature recipes pass `--qps 105 125 145 165`.

`rescore` adds metrics to the points a batch already measured, without encoding. For each row,
clip and QP of the spec that has a point file and a bitstream under `OUT`, it decodes the
bitstream with the row's decoder, scores the requested `--metrics` (default `cvvdp,vmaf_neg`)
that the point lacks, merges them into the point file and rewrites `NAME.json`. The metric
backends are added to the `backends` of the result file. A point without a bitstream is
reported and skipped. `--jobs` (default 2) is how many points are rescored at once.

`compare` prints one row per clip and one for all clips: the encode time and the cycles
relative to the reference, and the BD-rate for each metric. It names and skips a clip with
fewer than two points in either row, and warns when the rows came from different batches,
because the clock moves with the load and CPU seconds then differ by more than the encoders do.
A metric that two results measured with different backends prints `n/a`, because the
backends' scores differ. BD-rate is the mean difference in bitrate at equal quality, in
percent, negative when the test encoder needs fewer bits. Each rate-quality curve is a PCHIP
interpolant of log(bytes) over the metric, integrated over the quality range that both curves
cover.

`selftest` checks the interpolation and the BD-rate arithmetic on constructed curves, the
counter parsing, the handling of partial rows, the batch plan and `rescore`.
Docs/architecture.md gives the command lines for the reference encoders.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import json
import math
import multiprocessing
import os
import re
import shlex
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import cores
import metrics

ROOT = Path(__file__).resolve().parent.parent
SOURCES = Path(os.environ.get("NYAV2_TEST_SOURCES", ROOT / "test/Sources"))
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


def selftest_bd_rate() -> None:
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




# ---- Running an encoder --------------------------------------------------------------------

PERF_EVENTS = "instructions:u,cycles:u"
# Counted with them where the machine has them; a point without one leaves it out.
MEMORY_EVENTS = "L1-dcache-load-misses:u,page-faults"
DEFAULT_TIMEOUT = 1800.0


class BenchError(Exception):
    """A point that cannot be measured: the encoder or decoder failed, or a count is wrong."""


class PointTimeout(Exception):
    """An encode that ran past its time limit."""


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


def parse_perf(text: str) -> dict[str, int]:
    """Counts from `perf stat -x,` output, by event name without its modifier.

    An event perf could not count (`<not counted>`, `<not supported>`) is left out.
    """
    counts = {}
    for line in text.splitlines():
        fields = line.split(",")
        if len(fields) > 2 and fields[0].strip().isdigit():
            counts[fields[2].split(":")[0]] = int(fields[0])
    return counts


def perf_problem() -> str | None:
    """Why `perf stat` cannot count user-space cycles and instructions here, or None.

    Probed once per process; the answer is inherited by worker processes forked later.
    """
    if not hasattr(perf_problem, "answer"):
        perf_problem.answer = probe_perf()  # type: ignore[attr-defined]
    return perf_problem.answer  # type: ignore[attr-defined,no-any-return]


def probe_perf() -> str | None:
    with tempfile.NamedTemporaryFile("r", prefix="perf-probe-") as output:
        try:
            probe = subprocess.run(
                ["perf", "stat", "-x,", "-e", PERF_EVENTS, "-o", output.name, "--", "true"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except FileNotFoundError:
            return "perf is not installed"
        except subprocess.TimeoutExpired:
            return "perf did not return"
        counts = parse_perf(output.read())
    if probe.returncode != 0:
        return f"perf stat failed: {(probe.stderr.strip() or 'no message').splitlines()[0]}"
    if set(counts) != {"instructions", "cycles"}:
        return f"perf counted {sorted(counts) or 'nothing'} (is perf_event_paranoid above 2?)"
    return None


@dataclasses.dataclass(frozen=True)
class Timing:
    cpu_seconds: float
    wall_seconds: float
    cycles: int | None  # user-space, None without perf
    instructions: int | None
    l1d_misses: int | None = None  # user-space L1 data-cache load misses, None without perf
    page_faults: int | None = None  # of the encoder alone, None without perf
    max_rss_kb: int = 0  # peak resident set
    context_switches: int = 0  # voluntary and involuntary, perf's own few included


def timed(command: list[str], cpu: int, timeout: float | None = None) -> Timing:
    """Runs `command` pinned to `cpu`; returns its CPU seconds (user plus system), its wall
    seconds, peak resident set and context switches and, when perf works, its user-space
    cycles, instructions and L1 data-cache load misses and its page faults.

    The command runs in its own process group, which a `timeout` in seconds kills with
    `PointTimeout`.
    """
    problem = perf_problem()
    counts = Path(tempfile.mkstemp(prefix="perf-", suffix=".csv")[1])
    perf = ["perf", "stat", "-x,", "-e", f"{PERF_EVENTS},{MEMORY_EVENTS}", "-o", str(counts), "--"]
    # perf exits 0 for a command that fails before perf runs again (`false` at nice 19 on a
    # busy core), so the command's own status comes through a file.
    exit_file = Path(tempfile.mkstemp(prefix="exit-")[1])
    report = 'file=$1; shift; "$@"; code=$?; echo $code > "$file"; exit $code'
    full = [
        "taskset", "-c", str(cpu), *([] if problem else perf),
        "sh", "-c", report, "sh", str(exit_file), *command,
    ]  # fmt: skip
    start = time.monotonic()
    process = subprocess.Popen(
        full, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True
    )
    expired = threading.Event()

    def kill() -> None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)

    def expire() -> None:
        expired.set()
        kill()

    timer = threading.Timer(timeout, expire) if timeout else None
    if timer:
        timer.start()
    try:
        errors = process.stderr.read()
        _, status, usage = os.wait4(process.pid, 0)
    except BaseException:
        kill()
        raise
    finally:
        if timer:
            timer.cancel()
        kill()
        measured = parse_perf(counts.read_text())
        counts.unlink()
        reported = exit_file.read_text().strip()
        exit_file.unlink()
    wall = time.monotonic() - start
    if expired.is_set():
        raise PointTimeout(f"over {timeout:g} s: {shlex.join(command)}")
    code = int(reported) if reported else os.waitstatus_to_exitcode(status)
    if code != 0:
        sys.stderr.write(errors.decode(errors="replace"))
        raise BenchError(f"failed ({code}): {shlex.join(command)}")
    return Timing(
        usage.ru_utime + usage.ru_stime,
        wall,
        measured.get("cycles"),
        measured.get("instructions"),
        measured.get("L1-dcache-load-misses"),
        measured.get("page-faults"),
        usage.ru_maxrss,
        usage.ru_nvcsw + usage.ru_nivcsw,
    )


def gigahertz(cycles: int | None, cpu_seconds: float) -> float | None:
    """Mean clock over a run, from user-space cycles per CPU second."""
    return cycles / cpu_seconds / 1e9 if cycles and cpu_seconds > 0 else None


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
        raise BenchError(f"no PSNR or SSIM in the ffmpeg output:\n{log}")
    return {
        "psnr_y": float(psnr[1]),
        "psnr_u": float(psnr[2]),
        "psnr_v": float(psnr[3]),
        "ssim_y_db": float(ssim[1]),
    }


@dataclasses.dataclass(frozen=True)
class Row:
    """One encoder configuration: what `run` measures under one name."""

    name: str
    encoder: str
    decoder: str
    extension: str = "ivf"
    runs: int = 1


def decode_stream(row: Row, stream: Path, decoded: Path, frames: int) -> None:
    """Decodes `stream` to the Y4M file `decoded` with the row's decoder and checks its length."""
    decode = shlex.split(row.decoder.format(input=str(stream), output=str(decoded)))
    subprocess.run(decode, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if y4m_frame_count(decoded) != frames:
        raise BenchError(f"{decoded}: {y4m_frame_count(decoded)} frames, expected {frames}")


@contextlib.contextmanager
def affinity(threads: tuple[int, ...]) -> Iterator[None]:
    """Restricts this thread, and the processes it starts, to `threads`."""
    before = os.sched_getaffinity(0)
    os.sched_setaffinity(0, threads)
    try:
        yield
    finally:
        os.sched_setaffinity(0, before)


def measure_point(
    row: Row,
    clip: Path,
    qp: int,
    frames: int,
    work: Path,
    backends: list[metrics.Backend],
    batch: str,
    core: cores.Core,
    cpu: int,
    timeout: float | None = None,
) -> dict:
    """Encodes `clip` at `qp` under `row` on `cpu` (a thread of the claimed `core`), then
    decodes and scores it; the decode and the scores run on the claimed core too."""
    stream = work / f"{clip.stem}-qp{qp}.{row.extension}"
    decoded = work / f"{clip.stem}-qp{qp}.y4m"
    fields = {"input": str(clip), "qp": qp, "frames": frames}
    encode = shlex.split(row.encoder.format(output=str(stream), **fields))
    with affinity(core.threads):
        runs = [timed(encode, cpu, timeout) for _ in range(row.runs)]
        decode_stream(row, stream, decoded, frames)
        scores = metrics.measure(backends, clip, decoded, frames)
        measured = quality(clip, decoded, frames)
    decoded.unlink()
    cpu_seconds = statistics.median(t.cpu_seconds for t in runs)
    cycles = [t.cycles for t in runs if t.cycles is not None]
    instructions = [t.instructions for t in runs if t.instructions is not None]
    median_cycles = int(statistics.median(cycles)) if cycles else None

    def median(field: str) -> int | None:
        values = [getattr(t, field) for t in runs if getattr(t, field) is not None]
        return int(statistics.median(values)) if values else None

    return {
        "clip": clip.stem,
        "qp": qp,
        "frames": frames,
        "bytes": payload_bytes(stream),
        "cpu_seconds": cpu_seconds,
        "cpu_seconds_range": [min(t.cpu_seconds for t in runs), max(t.cpu_seconds for t in runs)],
        "wall_seconds": statistics.median(t.wall_seconds for t in runs),
        "cycles": median_cycles,
        "instructions": int(statistics.median(instructions)) if instructions else None,
        "ghz": gigahertz(median_cycles, cpu_seconds),
        "l1d_misses": median("l1d_misses"),
        "page_faults": median("page_faults"),
        "max_rss_kb": median("max_rss_kb"),
        "context_switches": median("context_switches"),
        "cpu": cpu,
        "batch": batch,
        **measured,
        **scores.pooled,
        "metric_seconds": scores.seconds,
        "per_frame": scores.frames,
    }


def chosen_backends(args: argparse.Namespace) -> tuple[list[metrics.Backend], list[str]]:
    chosen = tuple(args.metrics.split(","))
    if unknown := set(chosen) - set(metrics.METRICS):
        raise SystemExit(f"unknown metrics {sorted(unknown)}; choose from {metrics.METRICS}")
    preferred = dict(item.split("=", 1) for item in args.backend)
    backends, skipped = metrics.plan(chosen, preferred)
    for note in skipped:
        print(f"skipped {note}", file=sys.stderr)
    print("metrics:", ", ".join(f"{b.metric}/{b.name}" for b in backends), file=sys.stderr)
    return backends, skipped


def announce_counters() -> str:
    """Says on standard error whether points get cycle and instruction counts."""
    problem = perf_problem()
    if problem:
        print(f"no counters: {problem}; recording CPU time only", file=sys.stderr)
        return problem
    print(f"counters: {PERF_EVENTS} from perf stat", file=sys.stderr)
    return "perf"


def new_batch_id() -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"


def result_record(row: Row, batch: str, cpu: str, counters: str, backends, skipped, points) -> dict:
    return {
        "name": row.name,
        "encoder": row.encoder,
        "decoder": row.decoder,
        "cpu": cpu,
        "runs": row.runs,
        "batch": batch,
        "counters": counters,
        "backends": {group: b.name for b in backends for group in b.groups},
        "skipped": skipped,
        "points": points,
    }


def run(args: argparse.Namespace) -> int:
    clips = [Path(c).resolve() for c in args.clips] or sorted(SOURCES.glob("*.y4m"))
    if not clips:
        raise SystemExit("no clips given and none in the test sources")
    work = args.out / args.name
    work.mkdir(parents=True, exist_ok=True)
    backends, skipped = chosen_backends(args)
    counters = announce_counters()
    row = Row(args.name, args.encoder, args.decoder, args.extension, args.runs)
    batch = args.batch or new_batch_id()
    explicit = None if args.cpu == "auto" else int(args.cpu)
    points = []
    try:
        with cores.core_claim(explicit, label=f"bench run {args.name}") as core:
            cpu = core.id if explicit is None else explicit
            print(f"core {core.id} (threads {list(core.threads)}), batch {batch}", file=sys.stderr)
            for clip in clips:
                frames = min(args.frames or sys.maxsize, y4m_frame_count(clip))
                for qp in args.qps:
                    point = measure_point(
                        row, clip, qp, frames, work, backends, batch, core, cpu, args.timeout
                    )
                    points.append(point)
                    print(json.dumps({k: v for k, v in point.items() if k != "per_frame"}), flush=True)
    except (BenchError, PointTimeout) as error:
        raise SystemExit(str(error)) from error
    result = result_record(row, batch, str(args.cpu), counters, backends, skipped, points)
    target = args.out / f"{args.name}.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {target}", file=sys.stderr)
    return 0


# ---- Batches -------------------------------------------------------------------------------


def chain_plan(
    qps: list[int], finished: set[int], timed_out: dict[int, float], timeout: float
) -> list[int]:
    """The QPs of one clip of one row still to run, highest first.

    A finished QP is skipped. A QP that timed out at a limit of `timeout` seconds or more ends
    the chain there: the QPs below it are slower still. After a larger `timeout` it runs again.
    """
    todo = []
    for qp in sorted(qps, reverse=True):
        if qp in finished:
            continue
        if timed_out.get(qp, 0.0) >= timeout:
            break
        todo.append(qp)
    return todo


@dataclasses.dataclass(frozen=True)
class Batch:
    id: str
    rows: list[Row]
    row_qps: dict[str, list[int]]
    clips: list[Path]
    frames: int
    timeout: float
    out: Path
    backends: list
    skipped: list[str]
    counters: str


def load_spec(path: Path) -> dict:
    spec = json.loads(path.read_text())
    names = [r.get("name") for r in spec.get("rows", [])]
    if not names or len(set(names)) != len(names) or None in names:
        raise SystemExit(f"{path}: `rows` must list rows with distinct names")
    for r in spec["rows"]:
        for key in ("encoder", "decoder"):
            if key not in r:
                raise SystemExit(f"{path}: row {r['name']} has no `{key}`")
    return spec


def point_files(out: Path, row: str, clip: str, qp: int) -> tuple[Path, Path]:
    directory = out / row / "points"
    return directory / f"{clip}-qp{qp}.json", directory / f"{clip}-qp{qp}.timeout"


def write_atomically(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(text)
    temporary.replace(path)


def finished_and_timed_out(batch: Batch, row: Row, clip: str) -> tuple[set[int], dict[int, float]]:
    finished: set[int] = set()
    timed_out: dict[int, float] = {}
    for qp in batch.row_qps[row.name]:
        done, marker = point_files(batch.out, row.name, clip, qp)
        if done.exists():
            if json.loads(done.read_text())["encoder"] != row.encoder:
                raise BenchError(f"{done} came from another encoder command; remove {done.parent}")
            finished.add(qp)
        elif marker.exists():
            timed_out[qp] = json.loads(marker.read_text())["seconds"]
    return finished, timed_out


_BATCH: Batch | None = None  # the batch of this worker process


def start_worker(args: argparse.Namespace) -> None:
    """Builds the worker's own `Batch`: backends hold GPU state, which a fork would break."""
    global _BATCH
    _BATCH = make_batch(args, announce=False)


def run_chain(task: tuple[int, int]) -> str:
    """One clip of one row, from the highest QP down; returns a line for the log."""
    assert _BATCH is not None
    batch = _BATCH
    row, clip = batch.rows[task[0]], batch.clips[task[1]]
    label = f"{row.name} {clip.stem}"
    try:
        frames = min(batch.frames or sys.maxsize, y4m_frame_count(clip))
        finished, timed_out = finished_and_timed_out(batch, row, clip.stem)
        todo = chain_plan(batch.row_qps[row.name], finished, timed_out, batch.timeout)
        (batch.out / row.name / "points").mkdir(parents=True, exist_ok=True)
        notes = []
        for qp in todo:
            done, marker = point_files(batch.out, row.name, clip.stem, qp)
            with cores.core_claim(label=f"bench batch {batch.id}: {label} qp{qp}") as core:
                started = time.monotonic()
                try:
                    point = measure_point(
                        row, clip, qp, frames, batch.out / row.name, batch.backends,
                        batch.id, core, core.id, batch.timeout,
                    )  # fmt: skip
                except PointTimeout:
                    write_atomically(marker, json.dumps({"seconds": batch.timeout}))
                    notes.append(f"qp{qp} timed out after {batch.timeout:g} s")
                    break
            point["encoder"] = row.encoder
            write_atomically(done, json.dumps(point))
            notes.append(f"qp{qp} {point['cpu_seconds']:.1f} s ({time.monotonic() - started:.0f} s)")
        return f"{label}: " + (", ".join(notes) or "nothing to do")
    except (BenchError, Exception, SystemExit) as error:  # noqa: BLE001 - the batch goes on
        return f"{label}: FAILED {error!r}"


def assemble_row(batch: Batch, row: Row) -> dict:
    """The row's result file from the points on disk, with the QPs that are missing named."""
    points, missing = [], []
    for clip in batch.clips:
        finished, timed_out = finished_and_timed_out(batch, row, clip.stem)
        stopped = False
        for qp in sorted(batch.row_qps[row.name], reverse=True):
            done, _ = point_files(batch.out, row.name, clip.stem, qp)
            if qp in finished:
                points.append(json.loads(done.read_text()))
                continue
            if qp in timed_out:
                stopped = True
                reason = f"timed out at {timed_out[qp]:g} s"
            else:
                reason = "not run: a higher QP timed out" if stopped else "not run"
            missing.append({"clip": clip.stem, "qp": qp, "reason": reason})
    result = result_record(
        row, batch.id, "auto", batch.counters, batch.backends, batch.skipped, points
    )
    result["missing"] = missing
    for point in points:
        point.pop("encoder", None)
    return result


def make_batch(args: argparse.Namespace, announce: bool = True) -> Batch:
    """The batch that `args.spec` describes. Choosing the backends probes the GPU, so a worker
    makes its own, quietly, instead of inheriting one."""
    spec = load_spec(args.spec)
    batch_id = args.batch or spec.get("id") or f"batch-{args.spec.stem}"
    clips = [Path(c).resolve() for c in spec.get("clips", [])] or sorted(SOURCES.glob("*.y4m"))
    if not clips:
        raise SystemExit("no clips in the spec and none in the test sources")
    default_qps = spec.get("qps", list(QPS))
    rows = [
        Row(r["name"], r["encoder"], r["decoder"], r.get("extension", spec.get("extension", "ivf")),
            r.get("runs", spec.get("runs", 1)))
        for r in spec["rows"]
    ]  # fmt: skip
    row_qps = {r["name"]: list(r.get("qps", default_qps)) for r in spec["rows"]}
    with contextlib.nullcontext() if announce else contextlib.redirect_stderr(io.StringIO()):
        backends, skipped = chosen_backends(args)
        counters = announce_counters()
    return Batch(
        batch_id, rows, row_qps, clips, args.frames or spec.get("frames", 0),
        args.timeout or spec.get("timeout", DEFAULT_TIMEOUT), args.out, backends, skipped, counters,
    )  # fmt: skip


def batch_command(args: argparse.Namespace) -> int:
    spec = load_spec(args.spec)
    batch_id = args.batch or spec.get("id") or f"batch-{args.spec.stem}"
    out = args.out
    if not args.foreground:
        out.mkdir(parents=True, exist_ok=True)
        log = out / f"{batch_id}.log"
        with open(log, "ab") as sink:
            child = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--foreground"],
                stdin=subprocess.DEVNULL,
                stdout=sink,
                stderr=sink,
                start_new_session=True,
            )
        print(f"batch {batch_id}: pid {child.pid}, log {log}")
        print(f"stop it with: kill -- -{child.pid}   (run the same command again to resume)")
        return 0

    batch = make_batch(args)
    # Clip-major: the chains of one clip start together, so the rows of a batch interleave.
    tasks = [(r, c) for c in range(len(batch.clips)) for r in range(len(batch.rows))]
    jobs = args.jobs or cores.claimable_count(len(cores.physical_cores()))
    print(f"batch {batch.id}: {len(tasks)} chains on up to {jobs} cores", file=sys.stderr)
    failed = False
    context = multiprocessing.get_context("spawn")
    with context.Pool(min(jobs, len(tasks)), start_worker, (args,)) as pool:
        for line in pool.imap_unordered(run_chain, tasks):
            print(line, flush=True)
            failed = failed or "FAILED" in line
    for row in batch.rows:
        result = assemble_row(batch, row)
        (batch.out / row.name).mkdir(parents=True, exist_ok=True)
        (batch.out / f"{row.name}.json").write_text(json.dumps(result, indent=2) + "\n")
        for gap in result["missing"]:
            print(f"missing {row.name} {gap['clip']} qp{gap['qp']}: {gap['reason']}", flush=True)
    print(f"batch {batch.id} done", flush=True)
    return 1 if failed else 0


# ---- Rescoring -----------------------------------------------------------------------------


def lacks(point: dict, group: str) -> bool:
    """True when `point` has no value for some axis of the metric group."""
    return any(axis not in point for axis, (g, _) in metrics.AXES.items() if g == group)


def needing(point: dict, backends: list[metrics.Backend]) -> list[metrics.Backend]:
    """The backends that score a metric group `point` lacks."""
    return [b for b in backends if any(lacks(point, g) for g in b.groups)]


def stream_path(batch: Batch, row: Row, clip: str, qp: int) -> Path:
    return batch.out / row.name / f"{clip}-qp{qp}.{row.extension}"


def rescore_point(task: tuple[int, int, int]) -> str:
    """One point: decodes its bitstream and adds the requested metrics it lacks; returns a line
    for the log. Values the point has stay as they are."""
    assert _BATCH is not None
    batch = _BATCH
    row, clip, qp = batch.rows[task[0]], batch.clips[task[1]], task[2]
    label = f"{row.name} {clip.stem} qp{qp}"
    try:
        done, _ = point_files(batch.out, row.name, clip.stem, qp)
        point = json.loads(done.read_text())
        needed = needing(point, batch.backends)
        if not needed:
            return f"{label}: nothing to do"
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix=".rescore-", dir=batch.out / row.name) as work:
            decoded = Path(work) / "decoded.y4m"
            decode_stream(row, stream_path(batch, row, clip.stem, qp), decoded, point["frames"])
            scores = metrics.measure(needed, clip, decoded, point["frames"])
        for key, value in scores.pooled.items():
            point.setdefault(key, value)
        point["metric_seconds"] = {**scores.seconds, **point.get("metric_seconds", {})}
        point["per_frame"] = {**scores.frames, **point.get("per_frame", {})}
        write_atomically(done, json.dumps(point))
        added = ", ".join(f"{k} {v:.3f}" for k, v in scores.pooled.items())
        return f"{label}: {added} ({time.monotonic() - started:.0f} s)"
    except (BenchError, Exception, SystemExit) as error:  # noqa: BLE001 - the rescore goes on
        return f"{label}: FAILED {error!r}"


def rescore_command(args: argparse.Namespace) -> int:
    batch = make_batch(args)
    if not batch.backends:
        raise SystemExit("none of the requested metrics can run here")
    tasks = []
    for r, row in enumerate(batch.rows):
        for c, clip in enumerate(batch.clips):
            for qp in sorted(batch.row_qps[row.name], reverse=True):
                done, _ = point_files(batch.out, row.name, clip.stem, qp)
                if not done.exists() or not needing(json.loads(done.read_text()), batch.backends):
                    continue
                if not stream_path(batch, row, clip.stem, qp).exists():
                    print(f"no bitstream for {row.name} {clip.stem} qp{qp}", flush=True)
                    continue
                tasks.append((r, c, qp))
    print(f"rescore {batch.id}: {len(tasks)} points on up to {args.jobs} jobs", file=sys.stderr)
    failed = False
    if tasks:
        context = multiprocessing.get_context("spawn")
        with context.Pool(min(args.jobs, len(tasks)), start_worker, (args,)) as pool:
            for line in pool.imap_unordered(rescore_point, tasks):
                print(line, flush=True)
                failed = failed or "FAILED" in line
    for row in batch.rows:
        result = assemble_row(batch, row)
        target = batch.out / f"{row.name}.json"
        if target.exists():
            old = json.loads(target.read_text())
            result["backends"] = {**old.get("backends", {}), **result["backends"]}
            result["skipped"] = [*old.get("skipped", []), *result["skipped"]]
            result.update({k: old[k] for k in ("batch", "counters", "cpu") if k in old})
        elif not result["points"]:
            continue
        write_atomically(target, json.dumps(result, indent=2) + "\n")
    print(f"rescore {batch.id} done", flush=True)
    return 1 if failed else 0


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


def batches_of(result: dict) -> set[str | None]:
    return {p.get("batch", result.get("batch")) for p in result["points"]}


def mean_ghz(result: dict) -> float | None:
    clocks = [p["ghz"] for p in result["points"] if p.get("ghz")]
    return statistics.mean(clocks) if clocks else None


def batch_warning(reference: dict, test: dict) -> str | None:
    """A warning when the two results were not measured in one batch, else None."""
    ref_ids, test_ids = batches_of(reference), batches_of(test)
    if len(ref_ids) == 1 and ref_ids == test_ids and None not in ref_ids:
        return None

    def describe(result: dict, ids: set[str | None]) -> str:
        clock = mean_ghz(result)
        named = ", ".join(sorted(i or "unknown batch" for i in ids))
        return f"{result['name']} ({named}" + (f", {clock:.2f} GHz)" if clock else ")")

    return (
        f"warning: {describe(reference, ref_ids)} and {describe(test, test_ids)} were not "
        "measured in one batch; the clock follows the load, so the time ratio carries that "
        "difference. Trust the cycle ratio, or measure both rows in one `bench.py batch`."
    )


def matched_points(ref: list[dict], test: list[dict]) -> tuple[list[dict], list[dict], bool]:
    """The points to sum for a time or cycle ratio: those at QPs both rows have, when the QP
    sets differ but overlap; else every point. The flag says the sets were cut."""
    common = {p["qp"] for p in ref} & {p["qp"] for p in test}
    if common and common != {p["qp"] for p in ref} | {p["qp"] for p in test}:
        return (
            [p for p in ref if p["qp"] in common],
            [p for p in test if p["qp"] in common],
            True,
        )
    return ref, test, False


def total(points: list[dict], key: str) -> float | None:
    values = [p.get(key) for p in points]
    return None if any(v is None for v in values) else float(sum(values))


def ratio(test: float | None, reference: float | None) -> str:
    return f"{test / reference:.4f}" if test is not None and reference else "n/a"


def compare_rows(reference: dict, test: dict) -> tuple[list[str], list[str]]:
    """Table lines (tab-separated) of `test` against `reference`, and the warnings."""
    warnings = []
    if warning := batch_warning(reference, test):
        warnings.append(warning)
    ref_clips, test_clips = by_clip(reference), by_clip(test)
    clips = [c for c in ref_clips if c in test_clips]
    if not clips:
        raise ValueError(f"{test['name']} and {reference['name']} share no clip")
    rates: dict[str, list[float]] = {m: [] for m in METRICS}
    sums = {key: [0.0, 0.0] for key in ("cpu_seconds", "cycles")}  # reference, test
    complete = {"cpu_seconds": True, "cycles": True}
    lines = []
    for clip in clips:
        ref_points, test_points = ref_clips[clip], test_clips[clip]
        if len(ref_points) < 2 or len(test_points) < 2:
            warnings.append(
                f"skipping {clip}: {reference['name']} has {len(ref_points)} point(s), "
                f"{test['name']} has {len(test_points)}; BD-rate needs two or more"
            )
            continue
        if ref_points[0]["frames"] != test_points[0]["frames"]:
            raise ValueError(f"{clip}: the two results encode different frame counts")
        ref_sum, test_sum, cut = matched_points(ref_points, test_points)
        if cut:
            qps = sorted({p["qp"] for p in ref_sum})
            warnings.append(f"{clip}: the ratios sum the QPs both rows have, {qps}")
        cells = []
        for key in ("cpu_seconds", "cycles"):
            ref_total, test_total = total(ref_sum, key), total(test_sum, key)
            cells.append(ratio(test_total, ref_total))
            if ref_total is None or test_total is None:
                complete[key] = False
            else:
                sums[key][0] += ref_total
                sums[key][1] += test_total
        for metric in METRICS:
            if any(metric not in p for p in (*ref_points, *test_points)):
                cells.append("n/a")
                continue
            if different_backends(reference, test, metric):
                cells.append("n/a")
                continue
            sign = 1 if metrics.AXES[metric][1] else -1
            try:
                rate = bd_rate(
                    [(p["bytes"], sign * p[metric]) for p in ref_points],
                    [(p["bytes"], sign * p[metric]) for p in test_points],
                )
            except ValueError as error:
                print(f"{test['name']} {clip} {metric}: {error}", file=sys.stderr)
                cells.append("n/a")
                continue
            rates[metric].append(rate)
            cells.append(f"{rate:+.2f}")
        lines.append("\t".join([test["name"], clip, *cells]))
    means = [f"{statistics.mean(rates[m]):+.2f}" if rates[m] else "n/a" for m in METRICS]
    overall = [
        ratio(sums[key][1], sums[key][0]) if complete[key] and sums[key][0] else "n/a"
        for key in sums
    ]
    lines.append("\t".join([test["name"], "all", *overall, *means]))
    return lines, warnings


def compare(args: argparse.Namespace) -> int:
    reference = json.loads(args.reference.read_text())
    print(
        "\t".join(
            ["encoder", "clip", "time_ratio", "cycle_ratio", *(f"bd_rate_{m}_percent" for m in METRICS)]
        )
    )
    for path in args.tests:
        try:
            lines, warnings = compare_rows(reference, json.loads(path.read_text()))
        except ValueError as error:
            raise SystemExit(str(error)) from error
        for warning in warnings:
            print(warning, file=sys.stderr)
        print("\n".join(lines))
    return 0


# ---- Self-test -----------------------------------------------------------------------------


def synthetic_result(name: str, batch: str, scale: float, clips: dict[str, list[int]]) -> dict:
    """A result of constructed points: bytes and quality of an invented codec at each QP."""
    points = []
    for clip, qps in clips.items():
        for qp in qps:
            seconds = scale * (300 - qp) / 100
            points.append(
                {
                    "clip": clip,
                    "qp": qp,
                    "frames": 8,
                    "bytes": 1e6 / qp,
                    "psnr_y": 60 - qp / 5,
                    "cpu_seconds": seconds,
                    "cycles": int(seconds * 4e9),
                    "ghz": 4.0,
                    "batch": batch,
                }
            )
    return {"name": name, "batch": batch, "points": points}


def selftest_comparison() -> None:
    clips = {"a": [110, 145, 180], "b": [110, 145, 180]}
    reference = synthetic_result("ref", "one", 1.0, clips)
    test = synthetic_result("test", "one", 0.5, clips)
    lines, warnings = compare_rows(reference, test)
    assert warnings == [], warnings
    assert [line.split("\t")[:4] for line in lines] == [
        ["test", "a", "0.5000", "0.5000"],
        ["test", "b", "0.5000", "0.5000"],
        ["test", "all", "0.5000", "0.5000"],
    ], lines

    # Another batch, and a slower clock: warned, and the cycle ratio stays right.
    other = synthetic_result("test", "two", 0.5, clips)
    for point in other["points"]:
        point["cpu_seconds"] *= 1.1
        point["ghz"] = 3.6
    lines, warnings = compare_rows(reference, other)
    assert len(warnings) == 1 and "not measured in one batch" in warnings[0], warnings
    assert "3.60 GHz" in warnings[0] and "4.00 GHz" in warnings[0], warnings
    assert lines[-1].split("\t")[2:4] == ["0.5500", "0.5000"], lines
    older = synthetic_result("old", "one", 1.0, clips)
    for point in older["points"]:
        del point["batch"]
    del older["batch"]
    assert compare_rows(reference, older)[1], "a result with no batch id was not warned about"

    # Partial rows: a clip with one point is named and skipped, the rest still compare, and
    # the ratios sum the QPs both rows have.
    partial = synthetic_result("partial", "one", 0.5, {"a": [145, 180], "b": [180]})
    lines, warnings = compare_rows(reference, partial)
    assert any("skipping b" in w and "partial has 1" in w for w in warnings), warnings
    assert any("QPs both rows have, [145, 180]" in w for w in warnings), warnings
    assert [line.split("\t")[1] for line in lines] == ["a", "all"], lines
    assert lines[0].split("\t")[2] == "0.5000", lines
    # Without counters the cycle ratio is n/a and the time ratio stays.
    bare = synthetic_result("bare", "one", 0.5, clips)
    for point in bare["points"]:
        point["cycles"] = None
    lines, _ = compare_rows(reference, bare)
    assert lines[-1].split("\t")[2:4] == ["0.5000", "n/a"], lines
    try:
        compare_rows(reference, synthetic_result("other", "one", 1.0, {"z": [110, 145]}))
    except ValueError:
        pass
    else:
        raise AssertionError("two results with no clip in common compared")


def selftest_counters() -> None:
    sample = "148602,,instructions:u,171683,100.00,,\n197415,,cycles:u,171683,100.00,,\n"
    assert parse_perf(sample) == {"instructions": 148602, "cycles": 197415}
    assert parse_perf("<not counted>,,cycles:u,0,0.00,,\n") == {}
    assert parse_perf("# started on Mon\n\n") == {}
    assert gigahertz(4_000_000_000, 1.0) == 4.0
    assert gigahertz(None, 1.0) is None and gigahertz(1, 0.0) is None

    cpu = min(os.sched_getaffinity(0))
    started = time.monotonic()
    try:
        timed(["sleep", "30"], cpu, timeout=0.3)
    except PointTimeout:
        assert time.monotonic() - started < 10
    else:
        raise AssertionError("a 30 s sleep finished inside 0.3 s")
    measured = timed([sys.executable, "-c", "sum(range(10**6))"], cpu)
    assert measured.cpu_seconds > 0
    assert measured.max_rss_kb > 0, measured
    if perf_problem() is None:
        assert measured.cycles and measured.instructions, measured
        assert measured.page_faults, measured
        assert 0.1 < gigahertz(measured.cycles, measured.cpu_seconds) < 10
    else:
        assert measured.cycles is None and measured.instructions is None
    try:
        timed(["false"], cpu)
    except BenchError:
        pass
    else:
        raise AssertionError("a failing command passed")


def selftest_batch() -> None:
    qps = [110, 145, 180, 210]
    assert chain_plan(qps, set(), {}, 60) == [210, 180, 145, 110]
    assert chain_plan(qps, {210, 180}, {}, 60) == [145, 110]
    # A timeout ends the chain: 110 is slower than 145 and is not tried.
    assert chain_plan(qps, {210, 180}, {145: 60}, 60) == []
    assert chain_plan(qps, {210, 180}, {145: 60}, 30) == []
    # After a longer limit it runs again, and the QPs below it follow.
    assert chain_plan(qps, {210, 180}, {145: 60}, 120) == [145, 110]


def selftest_metrics() -> None:
    assert metrics.pool({"cvvdp": [9.0, 8.0, 7.5], "vmaf": [1.0, 2.0, 3.0]}) == {
        "cvvdp": 7.5,
        "vmaf": 2.0,
    }
    merged = metrics.merge_vmaf([metrics.VmafCli(), metrics.XpsnrFfmpeg(), metrics.VmafNegCli()])
    assert [type(b) for b in merged] == [metrics.VmafCli, metrics.XpsnrFfmpeg], merged
    assert merged[0].groups == ("vmaf", "vmaf_neg"), merged[0].groups
    assert len(metrics.merge_vmaf([metrics.VmafNegCli()])) == 1
    for axis in ("cvvdp", "vmaf_neg", "xpsnr_source"):
        assert axis in METRICS and metrics.AXES[axis] == (axis, True)
    with tempfile.TemporaryDirectory() as work:
        clip = Path(work) / "clip.y4m"
        clip.write_bytes(b"YUV4MPEG2 W16 H16 F24000:1001 C420p10\n")
        assert metrics.read_y4m(clip).fps == 24000 / 1001
        decoded = Path(work) / "decoded.y4m"
        assert metrics.XpsnrFfmpeg().inputs(clip, decoded) == (decoded, clip, "25")
        scorer = metrics.XpsnrSourceFfmpeg()
        first, second, rate = scorer.inputs(clip, decoded)
        assert (first, second) == (clip, decoded) and float(rate) == 24000 / 1001
        clip.write_bytes(b"YUV4MPEG2 W16 H16 F0:0 C420p10\n")
        assert metrics.read_y4m(clip).fps == 0.0
        assert scorer.inputs(clip, decoded)[2] == "25"


def selftest_new_axes_compare() -> None:
    """Results that lack the newer metrics still compare; those that have them print them."""
    clips = {"a": [110, 145, 180]}
    old = synthetic_result("old", "one", 1.0, clips)
    new = synthetic_result("new", "one", 0.5, clips)
    for result in (old, new):
        result["backends"] = {"cvvdp": "vship-vulkan", "vmaf_neg": "libvmaf"}
    for point in new["points"]:
        point["cvvdp"] = 10 - point["qp"] / 50
        point["vmaf_neg"] = 100 - point["qp"] / 3
    header = ["bd_rate_cvvdp_percent", "bd_rate_vmaf_neg_percent"]
    columns = [f"bd_rate_{m}_percent" for m in METRICS]
    lines, _ = compare_rows(old, new)
    cells = dict(zip(columns, lines[-1].split("\t")[4:]))
    assert [cells[h] for h in header] == ["n/a", "n/a"], lines
    for point in old["points"]:
        point["cvvdp"] = 10 - point["qp"] / 50
        point["vmaf_neg"] = 100 - point["qp"] / 3
    lines, _ = compare_rows(old, new)
    cells = dict(zip(columns, lines[-1].split("\t")[4:]))
    assert all(cells[h] == "+0.00" for h in header), lines
    new["backends"]["cvvdp"] = "other"
    cells = dict(zip(columns, compare_rows(old, new)[0][-1].split("\t")[4:]))
    assert cells["bd_rate_cvvdp_percent"] == "n/a" and cells["bd_rate_vmaf_neg_percent"] == "+0.00"


def selftest_rescore() -> None:
    """`rescore` on a constructed batch: the scorer is replaced, the decoder is `cp`."""
    frame = b"FRAME\n" + bytes(16 * 16 * 3)
    y4m = b"YUV4MPEG2 W16 H16 F24:1 C420p10\n" + frame * 2
    with tempfile.TemporaryDirectory() as work:
        out = Path(work)
        clip = out / "clip.y4m"
        clip.write_bytes(y4m)
        (out / "r" / "points").mkdir(parents=True)
        for qp, has_stream in ((100, True), (200, False)):
            point = {"clip": "clip", "qp": qp, "frames": 2, "bytes": 1000 + qp, "encoder": "enc",
                     "psnr_y": 40.0, "per_frame": {"vmaf": [1.0, 2.0]}}  # fmt: skip
            write_atomically(point_files(out, "r", "clip", qp)[0], json.dumps(point))
            if has_stream:
                (out / "r" / f"clip-qp{qp}.ivf").write_bytes(y4m)
        (out / "r.json").write_text(json.dumps({"name": "r", "batch": "old", "counters": "perf",
                                                "backends": {"vmaf": "libvmaf"}, "points": []}))  # fmt: skip
        row = Row("r", "enc", "cp {input} {output}")
        backends = [metrics.CvvdpVship(), metrics.VmafNegCli()]
        batch = Batch("t", [row], {"r": [100, 200]}, [clip], 2, 60.0, out, backends, [], "perf")
        global _BATCH
        _BATCH = batch
        real_measure = metrics.measure
        seen: list[Path] = []

        def fake_measure(backends, source, decoded, frames):
            assert y4m_frame_count(decoded) == 2 and frames == 2
            seen.append(decoded)
            return metrics.Measurement(
                {"cvvdp": 9.5, "vmaf_neg": 80.0},
                {"cvvdp": [9.9, 9.5], "vmaf_neg": [81.0, 79.0]},
                {"cvvdp": 0.1, "vmaf_neg": 0.2},
            )

        metrics.measure = fake_measure
        try:
            line = rescore_point((0, 0, 100))
            assert "cvvdp 9.500" in line and "vmaf_neg 80.000" in line, line
            point = json.loads(point_files(out, "r", "clip", 100)[0].read_text())
            assert point["cvvdp"] == 9.5 and point["vmaf_neg"] == 80.0 and point["psnr_y"] == 40.0
            assert point["per_frame"] == {"vmaf": [1.0, 2.0], "cvvdp": [9.9, 9.5],
                                          "vmaf_neg": [81.0, 79.0]}, point  # fmt: skip
            assert point["encoder"] == "enc" and not seen[0].exists() and len(seen) == 1
            assert "nothing to do" in rescore_point((0, 0, 100)) and len(seen) == 1
        finally:
            metrics.measure = real_measure
            _BATCH = None
        assert not needing(point, batch.backends)
        done, _ = point_files(out, "r", "clip", 200)
        assert needing(json.loads(done.read_text()), batch.backends) == batch.backends
        assert not stream_path(batch, batch.rows[0], "clip", 200).exists()
        result = assemble_row(batch, batch.rows[0])
        assert [p["qp"] for p in result["points"]] == [200, 100], result["points"]
        assert "cvvdp" in result["points"][1] and "encoder" not in result["points"][1]
        assert set(result["backends"]) == {"cvvdp", "vmaf_neg"}, result["backends"]


def selftest() -> int:
    selftest_bd_rate()
    selftest_comparison()
    selftest_metrics()
    selftest_new_axes_compare()
    selftest_rescore()
    selftest_counters()
    selftest_batch()
    print("selftest passed")
    return 0


# ---- Command line --------------------------------------------------------------------------


def add_metric_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--metrics",
        default=",".join(metrics.DEFAULT_METRICS),
        help="comma-separated metrics besides PSNR and SSIM "
             "(default: all except xpsnr_source; for rescore: cvvdp,vmaf_neg)",
    )
    parser.add_argument(
        "--backend",
        action="append",
        default=[],
        metavar="METRIC=NAME",
        help="backend for a metric, for example ssimulacra2=vship-vulkan; repeatable",
    )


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
    run_parser.add_argument(
        "--cpu",
        default="auto",
        help="CPU number whose physical core to claim and pin to, or `auto` for a free core",
    )
    run_parser.add_argument("--runs", type=int, default=1, help="encodes per point; median time")
    run_parser.add_argument(
        "--timeout", type=float, default=None, help="seconds an encode may take (default: no limit)"
    )
    run_parser.add_argument("--batch", help="batch id to record (default: one per run)")
    add_metric_options(run_parser)
    run_parser.add_argument("--out", type=Path, default=ROOT / "out" / "bench")
    run_parser.add_argument("clips", nargs="*", help="Y4M files (default: test/Sources/*.y4m, or $NYAV2_TEST_SOURCES)")
    run_parser.set_defaults(function=run)

    batch_parser = commands.add_parser(
        "batch", help="run the rows of a spec file on claimed cores, detached and resumable"
    )
    batch_parser.add_argument("spec", type=Path, help="JSON file; see the module description")
    batch_parser.add_argument("--jobs", type=int, default=0, help="chains at once (default: cores)")
    batch_parser.add_argument(
        "--timeout", type=float, default=0.0, help=f"seconds per encode (default {DEFAULT_TIMEOUT:g})"
    )
    batch_parser.add_argument("--frames", type=int, default=0, help="frames per clip (0: spec's)")
    batch_parser.add_argument("--batch", help="batch id (default: the spec's `id`, else its name)")
    batch_parser.add_argument(
        "--foreground", action="store_true", help="stay attached instead of starting a new session"
    )
    add_metric_options(batch_parser)
    batch_parser.add_argument("--out", type=Path, default=ROOT / "out" / "bench")
    batch_parser.set_defaults(function=batch_command)

    rescore_parser = commands.add_parser(
        "rescore", help="add metrics to the points of a batch without encoding again"
    )
    rescore_parser.add_argument("spec", type=Path, help="the JSON file the batch ran from")
    rescore_parser.add_argument("--jobs", type=int, default=2, help="points at once (default 2)")
    add_metric_options(rescore_parser)
    rescore_parser.add_argument("--out", type=Path, default=ROOT / "out" / "bench")
    rescore_parser.set_defaults(
        function=rescore_command, metrics="cvvdp,vmaf_neg", batch=None, frames=0, timeout=0.0
    )

    compare_parser = commands.add_parser("compare", help="time ratio and BD-rate vs a reference")
    compare_parser.add_argument("reference", type=Path)
    compare_parser.add_argument("tests", type=Path, nargs="+")
    compare_parser.set_defaults(function=compare)

    commands.add_parser("selftest", help="check the arithmetic and the batch logic").set_defaults(
        function=lambda _args: selftest()
    )

    args = parser.parse_args()
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
