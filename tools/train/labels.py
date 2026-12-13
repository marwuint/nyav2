#!/usr/bin/env python3
"""Record training rows of the decision models from the encoder's own searches.

    tools/train/labels.py record OUT_DIR [--preset 8] [--jobs 4] [--clips NAME,...]
                                         [--feature NAME=LEVEL ...]

Encodes every training clip (tools/train/clips.py) at two of the four benchmark qps with
`--search-labels`: a sample of the superblocks searches every partition the preset proposes to
the end and writes one row per block (Source/Lib/Codec/search_labels.hpp). The other
superblocks run the preset's own search, so the sampled ones see the neighbours a real encode
gives them. The sample is denser on small pictures, so that each megapixel of a clip yields
about the same number of rows, and denser again on intra pictures. `--feature` passes
speed-feature overrides to the encoder.

Each run writes OUT_DIR/<clip>-qp<qp>.partition.bin and a .json beside it with the picture
size and the settings. A finished run is not repeated. Each job holds one physical core
(tools/cores.py).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import cores  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import clips as training_clips  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
QPS = (105, 125, 145, 165)
# Sampled superblocks per thousand at one megapixel.
DENSITY = 100
# Intra pictures are few and take much of the search: their sample is this much denser.
INTRA_DENSITY = 8


def y4m_size(path: pathlib.Path) -> tuple[int, int]:
    with path.open("rb") as file:
        header = file.readline().decode("ascii").split()
    width = next(int(f[1:]) for f in header if f.startswith("W"))
    height = next(int(f[1:]) for f in header if f.startswith("H"))
    return width, height


def sources(directory: pathlib.Path) -> list[tuple[int, pathlib.Path, int]]:
    """Every training clip that is present: its place in the manifest, path and picture count."""
    listed = [(directory / "train" / f"{clip.name}.y4m", clip.frames) for clip in training_clips.CLIPS]
    listed += [(directory / f"{name}.y4m", 33) for name in training_clips.LOCAL]
    return [(index, path, frames) for index, (path, frames) in enumerate(listed) if path.exists()]


def run(args, index: int, clip: pathlib.Path, frames: int, qp: int) -> str:
    stem = f"{clip.stem}-qp{qp}"
    prefix = args.out / stem
    done_mark = prefix.with_suffix(".json")
    if done_mark.exists():
        return f"{stem}: present"
    width, height = y4m_size(clip)
    per_mille = max(15, min(1000, round(DENSITY * args.density / (width * height / 1e6))))
    command = [
        str(args.encoder), "-i", str(clip), "-o", "/dev/null", "--preset", str(args.preset),
        "--qp", str(qp), "--threads", "1", "--frames", str(frames),
        "--search-labels", str(prefix), "--search-labels-per-mille", str(per_mille),
        "--search-labels-intra-per-mille", str(min(1000, per_mille * INTRA_DENSITY)),
        "--search-labels-seed", str(index),
    ]  # fmt: skip
    # The rows describe the preset's rules alone: the model they train stays out of the
    # search of the other superblocks unless a --feature turns it on.
    for feature in ["partition_model=0", *args.feature]:
        command += ["--speed-feature", feature]
    with cores.core_claim(label=f"labels {stem}") as core:
        pinned = ["taskset", "-c", str(core.threads[0]), *command]
        done = subprocess.run(pinned, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        return f"{stem}: failed: {done.stderr.strip()[-300:]}"
    done_mark.write_text(
        json.dumps(
            {
                "clip": clip.stem,
                "validation": clip.stem in training_clips.VALIDATION,
                "width": width,
                "height": height,
                "frames": frames,
                "qp": qp,
                "preset": args.preset,
                "per_mille": per_mille,
                "features": args.feature,
            }
        ),
        encoding="utf-8",
    )
    size = pathlib.Path(f"{prefix}.partition.bin").stat().st_size >> 20
    return f"{stem}: {size} MiB"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    record = sub.add_parser("record")
    record.add_argument("out", type=pathlib.Path)
    record.add_argument("--encoder", type=pathlib.Path, default=ROOT / "build-release/Source/App/nyav2enc")
    record.add_argument("--sources", type=pathlib.Path, default=ROOT / "test" / "Sources")
    record.add_argument("--preset", type=int, default=8)
    record.add_argument("--jobs", type=int, default=4)
    record.add_argument("--density", type=float, default=1.0, help="scales the sampled share")
    record.add_argument("--clips", default="", help="comma-separated substrings of clip names")
    record.add_argument("--feature", action="append", default=[], help="speed-feature override")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for index, clip, frames in sources(args.sources):
        if args.clips and not any(name in clip.stem for name in args.clips.split(",")):
            continue
        for qp in QPS[index % 2 :: 2]:
            jobs.append((index, clip, frames, qp))
    if not jobs:
        print(f"no training clips under {args.sources}", file=sys.stderr)
        return 1
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(run, args, *job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            line = future.result()
            print(line, flush=True)
            failed += "failed" in line
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
