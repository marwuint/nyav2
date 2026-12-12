#!/usr/bin/env python3
"""A nine-picture, four-fold experiment with external partition priors.

Run collect, predict, check in order with the same work directory. Only predict
needs PyTorch. Use a fresh directory for each build or set of source files.
"""

import argparse
import csv
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench
import metrics

CLIPS = ("blue", "crowd", "old", "sintel")
QPS = (125, 165)
FRAMES = 9
SIDE = 4  # A 16x16 square in units of four luma samples.
ROWS, COLS = 270, 480
GRID = (ROWS // SIDE, COLS // SIDE)
BLOCK16 = 6  # Common/block_size.hpp
THRESHOLD = 0.90


def source(args, clip):
    path, = args.sources.glob(f"{clip}_*.y4m")
    video = metrics.read_y4m(path)
    if (video.width, video.height, video.bit_depth, video.subsampling) != (1920, 1080, 10, (1, 1)):
        raise ValueError(f"{path}: expected 1080p 10-bit 4:2:0")
    return video


def encode(args, clip, qp, threads=1):
    return [str(args.encoder), "-i", str(source(args, clip).path), "--frames", str(FRAMES),
            "--threads", str(threads), "--qp", str(qp), "--preset", "8"]


def collect(args):
    # Filter in the pipe. A full TSV includes every transform decision.
    for clip in CLIPS:
        for qp in QPS:
            stem = args.work / f"{clip}-{qp}"
            cmd = encode(args, clip, qp) + ["--decision-log", "/dev/stdout", "-o", f"{stem}.log.ivf"]
            with stem.with_suffix(".tsv").open("wb") as out, subprocess.Popen(
                cmd, stdout=subprocess.PIPE
            ) as process:
                subprocess.run(["grep", "-E", "^(display_order|[0-9]+\tpartition\t)"],
                               env=dict(os.environ, LC_ALL="C"), stdin=process.stdout,
                               stdout=out, check=True)
                if process.wait():
                    raise RuntimeError(f"logging failed for {stem}")


def labels(path):
    """Return one row per visited aligned square, including the preset's own early exits."""
    rows = []
    pictures = set()
    with path.open() as log:
        for line in csv.DictReader(log, delimiter="\t"):
            pictures.add(int(line["display_order"]))
            if int(line["size"]) != BLOCK16 or int(line["chosen"]) < 0:
                continue
            y, x = int(line["mi_row"]), int(line["mi_col"])
            if y % SIDE or x % SIDE or y + SIDE > ROWS or x + SIDE > COLS:
                continue
            candidates = [s.split(":") for s in line["candidates"].split(",")]
            none = candidates[int(line["chosen"])][0] == "0"
            # A bound cut still took work. A cost of -1 did not.
            tried = any(c[0] != "0" and c[-1] != "-1" for c in candidates)
            rows.append((int(line["display_order"]), y // SIDE, x // SIDE, none, tried))
    if pictures != set(range(FRAMES)):
        raise ValueError(f"incomplete log {path}")
    return torch.tensor(rows, dtype=torch.long).reshape(-1, 5).T


def quarter(y):
    # Match Dsp/block_match.cpp downsample_2x2 at both levels.
    a = np.frombuffer(y, dtype="<u2").reshape(1080, 1920)
    for _ in range(2):
        a = (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2] + 2) >> 2
    return torch.from_numpy(a.view(np.int16))


def features(current, previous, frame, qp):
    """No log fields, reference reconstructions or decisions from the current picture."""
    def patches(a):
        return a.float().unfold(0, SIDE, SIDE).unfold(1, SIDE, SIDE).flatten(0, 1)

    block = patches(current)
    delta = block - patches(previous)
    dx = block.diff(dim=2).abs()
    dy = block.diff(dim=1).abs()
    dims = (1, 2)
    span = block.amax(dims) - block.amin(dims)
    # Hierarchy proxy for the fixed nine-picture sample.
    distance = frame & -frame
    return torch.stack([
        span.log1p(), block.std(dims).log1p(),
        dx.mean(dims).log1p(), dy.mean(dims).log1p(),
        dx.amax(dims).log1p(), dy.amax(dims).log1p(),
        delta.abs().mean(dims).log1p(), delta.std(dims).log1p(),
        delta.abs().amax(dims).log1p(), torch.full_like(span, (qp - 125) / 40),
        torch.full_like(span, float(frame == 0)), torch.full_like(span, distance / 8),
    ], dim=1)


def fit(x, y):
    torch.manual_seed(89)
    mean = x.mean(0)
    scale = x.std(0).clamp_min(1e-4)
    x = (x - mean) / scale
    model = torch.nn.Sequential(torch.nn.Linear(x.size(1), 16), torch.nn.ReLU(),
                                torch.nn.Linear(16, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(12):
        for batch in torch.randperm(len(x)).split(2048):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(x[batch]).flatten(), y[batch].float())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval(), mean, scale


def picture_map(frame, mask):
    """Sparse SVTDMAP2, only exact Partition answers. No cells or motion hints."""
    y, x = np.nonzero(mask.reshape(GRID))
    header = struct.pack("<Q7I", frame, ROWS, COLS, 32, 0, 0, 0, len(y))
    # Packed little-endian DecisionEntry records, including one candidate byte.
    entries = np.empty(len(y), dtype=[
        ("kind", "u1"), ("size", "u1"), ("row", "<u2"), ("col", "<u2"),
        ("sub", "<u2"), ("answer", "u1", 7),
    ])
    entries["kind"] = 1  # Partition
    entries["size"] = BLOCK16
    entries["row"] = y * SIDE
    entries["col"] = x * SIDE
    entries["sub"] = 0
    entries["answer"] = (255, 255, 0, 255, 255, 1, 0)  # counts, exit, margins, one NONE
    return header + entries.tobytes()


def infer(weights, frames, qp, times):
    """One GPU submission sequence per picture. Only the byte mask travels back."""
    model, mean, scale = (v.cuda() for v in weights)
    output = torch.empty(GRID, dtype=torch.uint8, pin_memory=True)
    inputs = [p.pin_memory() for p in frames]
    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    stream = bytearray(b"SVTDMAP2")
    masks = []
    previous = None
    # Warm the kernels, allocator and events before measuring this fold.
    for frame in [0, *range(FRAMES)]:
        start = time.perf_counter_ns()
        events[0].record()
        current = inputs[frame].cuda(non_blocking=True)
        events[1].record()
        x = features(current, previous if frame else current, frame, qp)
        events[2].record()
        mask = model((x - mean) / scale).sigmoid().reshape(GRID) >= THRESHOLD
        mask = mask.byte()
        events[3].record()
        output.copy_(mask, non_blocking=True)
        events[4].record()
        events[4].synchronize()
        ready = time.perf_counter_ns()
        if previous is not None:
            data = picture_map(frame, output.numpy())
            packed = time.perf_counter_ns()
            times.append([a.elapsed_time(b) * 1000 for a, b in zip(events, events[1:])]
                         + [(ready - start) / 1000, (packed - ready) / 1000])
            stream.extend(data)
            masks.append(output.clone().flatten())
        previous = current
    return stream, torch.stack(masks).bool()


def score(mask, x, records):
    f, y, col, none, tried = records
    index = y * GRID[1] + col
    stops = mask[f, index]
    # Give a low-contrast rule the same number of stops on visited blocks in each picture.
    rule = torch.zeros_like(stops)
    for frame in range(FRAMES):
        rows = (f == frame).nonzero().flatten()
        rank = x[f[rows], index[rows], 0].argsort(stable=True)
        rule[rows[rank[:stops[rows].sum()]]] = True
    return [int(v.sum()) for v in (mask, none, stops, stops & none.bool(), tried,
                                    stops & tried.bool(), rule & none.bool(), rule & tried.bool())]


def predict(args):
    torch.set_num_threads(1)
    pictures, samples, records, times, cpu_times = {}, {}, {}, [], []
    pyramid_times = []
    for clip in CLIPS:
        frames = []
        for y, _, _ in source(args, clip).frames(FRAMES):
            start = time.perf_counter_ns()
            frames.append(quarter(y))
            pyramid_times.append((time.perf_counter_ns() - start) / 1000)
        pictures[clip] = frames
        for qp in QPS:
            records[clip, qp] = labels(args.work / f"{clip}-{qp}.tsv")
            samples[clip, qp] = torch.stack([
                features(curr, pictures[clip][max(i - 1, 0)], i, qp)
                for i, curr in enumerate(pictures[clip])])
    folds = {}
    for test in CLIPS:
        xs, ys = [], []
        for key, x in samples.items():
            if key[0] != test:
                f, y, col, none, _ = records[key]
                xs.append(x[f, y * GRID[1] + col])
                ys.append(none)
        folds[test] = fit(torch.cat(xs), torch.cat(ys))
        with torch.no_grad():
            model, mean, scale = folds[test]
            frames = pictures[test]
            for i, curr in enumerate(frames):
                start = time.perf_counter_ns()
                x = features(curr, frames[max(i - 1, 0)], i, QPS[0])
                middle = time.perf_counter_ns()
                (model((x - mean) / scale).sigmoid() >= THRESHOLD).byte()
                end = time.perf_counter_ns()
                cpu_times.append([(middle - start) / 1000, (end - middle) / 1000, (end - start) / 1000])

    print("clip qp rows emitted none hits correct contested saved rule_correct rule_saved")
    with metrics.gpu_slot(), torch.inference_mode():
        print(torch.cuda.get_device_name())
        for test in CLIPS:
            for qp in QPS:
                data, mask = infer(folds[test], pictures[test], qp, times)
                (args.work / f"{test}-{qp}.map").write_bytes(data)
                rows = records[test, qp]
                print(test, qp, rows.size(1), *score(mask, samples[test, qp], rows))
        print("peak torch allocation", torch.cuda.max_memory_allocated())
    print("us p50/p95 upload, features, MLP+mask, download, host to ready, pack")
    print(np.percentile(times, [50, 95], axis=0))
    print("us p50/p95 one CPU thread features, MLP+mask, total")
    print(np.percentile(cpu_times, [50, 95], axis=0))
    print("us p50/p95 CPU pyramid", np.percentile(pyramid_times, [50, 95]))


def measure(args, clip, qp, enabled):
    stem = args.work / f"{clip}-{qp}"
    stream = stem.with_suffix(".on.ivf" if enabled else ".off.ivf")
    counters = stream.with_suffix(".perf")
    recon = args.work / "recon.yuv"
    cmd = ["perf", "stat", "-x,", "-e", "instructions:u", "-o", str(counters),
           *encode(args, clip, qp), "-o", str(stream), "--recon", str(recon)]
    if enabled:
        cmd.extend(["--decision-map-in", str(stem.with_suffix(".map"))])
    subprocess.run(cmd, check=True)
    instructions = int(next(line.split(",")[0] for line in counters.read_text().splitlines()
                            if ",instructions:u," in line))
    if not enabled:
        subprocess.run(["cmp", stream, stem.with_suffix(".log.ivf")], check=True)

    # Score the reconstruction in display order with the project's PSNR graph.
    video = source(args, clip)
    decoded = args.work / "recon.y4m"
    with recon.open("rb") as raw, decoded.open("wb") as out:
        with video.path.open("rb") as original:
            out.write(original.readline())
        for _ in range(FRAMES):
            out.write(b"FRAME\n")
            out.write(raw.read(sum(video.plane_bytes)))
    metrics.check_pair(video, metrics.read_y4m(decoded), FRAMES)
    psnr = bench.quality(video.path, decoded, FRAMES)["psnr_y"]
    if enabled:
        for decoder in ("avmdec", "dav2d"):
            raw = args.work / f"{decoder}.yuv"
            raw.unlink(missing_ok=True)
            if decoder == "avmdec":
                cmd = [args.ref / "avm/build/avmdec", "--rawvideo", "-o", raw, stream]
            else:
                cmd = [args.ref / "dav2d/build/tools/dav2d", "-i", stream, "-o", raw]
            subprocess.run(cmd, check=True)
            subprocess.run(["cmp", recon, raw], check=True)
    print(stream.name, stream.stat().st_size, psnr, instructions, flush=True)
    return stream.stat().st_size, psnr, instructions


def check(args):
    rates = []
    total = [0, 0]
    for clip in CLIPS:
        curves = [[], []]
        for qp in QPS:
            for enabled in (False, True):
                size, quality, count = measure(args, clip, qp, enabled)
                curves[enabled].append((size, quality))
                total[enabled] += count
        # A constant picture may be coded losslessly at both QPs.
        if any(not all(math.isfinite(q) for _, q in curve) or curve[0][1] == curve[1][1]
               for curve in curves):
            print(clip, "BD-rate undefined", flush=True)
            continue
        rates.append(bench.bd_rate(*curves))
        print(clip, "BD-rate", rates[-1], flush=True)
    print("mean BD-rate", sum(rates) / len(rates), "instruction ratio", total[1] / total[0])
    stem = args.work / "blue-125"
    replay = args.work / "replay.ivf"
    subprocess.run(encode(args, "blue", 125, threads=4) +
                   ["--decision-map-in", stem.with_suffix(".map"), "-o", replay], check=True)
    subprocess.run(["cmp", replay, stem.with_suffix(".on.ivf")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["collect", "predict", "check"])
    parser.add_argument("work", type=Path)
    parser.add_argument("--sources", type=Path, default=bench.SOURCES)
    parser.add_argument("--encoder", type=Path, default=Path("build-timing/Source/App/nyav2enc"))
    parser.add_argument("--ref", type=Path, default=Path.home() / "git/av2-ref")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.step == "predict":
        import numpy as np
        import torch
        predict(args)
    elif args.step == "collect":
        collect(args)
    else:
        check(args)
