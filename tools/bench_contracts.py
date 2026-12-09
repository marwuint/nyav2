#!/usr/bin/env python3
"""Measure what C++26 contract checks cost in the scalar kernels.

Builds `nyav2-kernel-bench` once per contract semantic, runs the builds in turn on one
pinned core, and prints nanoseconds per call for every case and semantic.

    tools/bench_contracts.py --avm-dir ../av2-ref/avm --cpu 5

Each run of the program times every case several times and reports its median. This script
runs each build `--runs` times, interleaved so that drift in machine load reaches every
build alike, and reports the median of those medians with the lowest and highest one.
A case whose checksum differs between builds did different work, and the script fails.
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEMANTICS = ("enforce", "quick_enforce", "observe", "ignore", "off")
BENCH = Path("Source") / "App" / "nyav2-kernel-bench"


def build(semantic: str, build_root: Path, avm_dir: str | None) -> Path:
    directory = build_root / semantic
    if not (directory / "build.ninja").exists():
        setup = ["meson", "setup", str(directory), f"-Dcontracts={semantic}"]
        if avm_dir:
            setup.append(f"-Davm_dir={avm_dir}")
        subprocess.run(setup, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(
        ["meson", "compile", "-C", str(directory), "nyav2-kernel-bench"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return directory / BENCH


def run(binary: Path, cpu: int, repeats: int, scale: int) -> dict[str, tuple[float, str]]:
    output = subprocess.run(
        ["taskset", "-c", str(cpu), str(binary), "--repeats", str(repeats), "--scale", str(scale)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    cases = {}
    for line in output.splitlines():
        name, median, _lowest, _highest, checksum = line.split("\t")
        cases[name] = (float(median), checksum)
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--semantics", default=",".join(SEMANTICS), help="comma-separated list")
    parser.add_argument("--baseline", default="off", help="semantic the ratios are relative to")
    parser.add_argument("--runs", type=int, default=5, help="runs of each build")
    parser.add_argument("--repeats", type=int, default=5, help="timings of each case per run")
    parser.add_argument("--scale", type=int, default=100, help="percent of the default work")
    parser.add_argument("--cpu", type=int, default=os.cpu_count() // 2, help="core to pin to")
    parser.add_argument("--build-root", type=Path, default=ROOT / "build-contracts")
    parser.add_argument("--avm-dir", help="passed to meson setup as -Davm_dir")
    args = parser.parse_args()

    semantics = args.semantics.split(",")
    if args.baseline not in semantics:
        parser.error(f"baseline {args.baseline} is not one of the semantics measured")
    binaries = {s: build(s, args.build_root, args.avm_dir) for s in semantics}

    times: dict[str, dict[str, list[float]]] = {}
    checksums: dict[str, set[str]] = {}
    for _ in range(args.runs):
        for semantic, binary in binaries.items():
            for name, (median, checksum) in run(binary, args.cpu, args.repeats, args.scale).items():
                times.setdefault(name, {}).setdefault(semantic, []).append(median)
                checksums.setdefault(name, set()).add(checksum)

    different = [name for name, seen in checksums.items() if len(seen) != 1]
    if different:
        print(f"checksums differ between builds: {', '.join(different)}", file=sys.stderr)
        return 1

    print(f"ns per call: median of {args.runs} runs (lowest to highest), pinned to cpu {args.cpu}")
    print("\t".join(["case", *semantics, *(f"{s}/{args.baseline}" for s in semantics)]))
    for name, by_semantic in times.items():
        medians = {s: statistics.median(by_semantic[s]) for s in semantics}
        cells = [
            f"{medians[s]:.1f} ({min(by_semantic[s]):.1f} to {max(by_semantic[s]):.1f})"
            for s in semantics
        ]
        ratios = [f"{medians[s] / medians[args.baseline]:.3f}" for s in semantics]
        print("\t".join([name, *cells, *ratios]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
