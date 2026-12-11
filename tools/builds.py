#!/usr/bin/env python3
"""Sets up the timing, profiling and release build directories, and checks them against the checked one.

    tools/builds.py setup timing [DIR]       release, contracts off, hardening on: timed rows inside the project
    tools/builds.py setup profile [DIR]      -O3 -g -fno-omit-frame-pointer, contracts off
    tools/builds.py setup release [DIR]      contracts off, hardening off, LTO: for comparisons with other encoders
    tools/builds.py setup release-pgo [DIR]  release plus profile-guided optimization (trains itself)
    tools/builds.py train DIR                run the PGO training set with DIR's instrumented nyav2enc
    tools/builds.py check-streams CHECKED_DIR [OTHER_DIR ...]
    tools/builds.py selftest

The default `build` directory is the checked build: contracts are enforced and `-fhardened`
and `_GLIBCXX_ASSERTIONS` are on, so it is the one to test with and the wrong one to time.
`setup` creates `build-<kind>` (or DIR) and compiles `nyav2enc` in it. `--hardening` and
`--no-hardening` override the kind's choice; `--contracts` picks another semantic.

`release-pgo` is three steps in one directory: an instrumented build (`-Db_pgo=generate`),
the training set below, and an optimized build (`-Db_pgo=use`). The training set is `TRAINING`:
encodes of the clips `TRAINING_CLIPS` (blue_sky and sintel_trailer_2k, which no benchmark
batch measures) at presets 8, 10 and 12, intra-only, random access, low delay, one thread and
four, 10-bit input and the same clip converted to 8-bit, and one run at the AVX2 level so
that its kernels are not cold. `--train-clip` replaces the clips; `train` repeats the training
on its own. Compilation skips ccache for both builds: a cached object would carry another
checkout's profile paths.

`check-streams` encodes a short clip at each preset with each directory's `nyav2enc` and
compares the SHA-256 of the stream and of the reconstruction with the first directory's. With
no other directory it takes the build-* directories that exist. A timed row may use a build
only while this passes: a build that is faster because it encodes something else measures
nothing.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = Path(os.environ.get("NYAV2_TEST_SOURCES", ROOT / "test/Sources"))
APP = "Source/App/nyav2enc"


@dataclasses.dataclass(frozen=True)
class Kind:
    directory: str
    hardening: bool
    lto: bool = False


KINDS = {
    "timing": Kind("build-timing", hardening=True),
    "profile": Kind("build-profile", hardening=True),
    "release": Kind("build-release", hardening=False, lto=True),
    "release-pgo": Kind("build-release-pgo", hardening=False, lto=True),
}
# The directories `check-streams` compares when none is named.
STREAM_DIRECTORIES = tuple(kind.directory for kind in KINDS.values())

# Clips that the training encodes read. They are not the clips of the benchmark batches
# (old_town_cross, crowd_run), so a release-pgo build is measured on clips it did not train on.
TRAINING_CLIPS = ("blue_sky_1080p25-48f-10b.y4m", "sintel_trailer_2k_1080p24-48f-10b.y4m")


@dataclasses.dataclass(frozen=True)
class TrainingEncode:
    clip: int  # index into the training clips (modulo their count)
    preset: int
    frames: int
    qp: int
    options: tuple[str, ...] = ()
    threads: int = 1
    eight_bit: bool = False  # the clip converted to 8-bit 4:2:0 first (needs ffmpeg)
    level: str = ""  # NYAV2_CPU_LEVEL for the run; empty is the host's best level


# Intra and inter, presets 8 to 12, low and high QP, one thread and four, 10- and 8-bit input,
# every SIMD level the host has. About two minutes of instrumented encoding.
TRAINING = (
    TrainingEncode(clip=0, preset=8, frames=3, qp=110),
    TrainingEncode(clip=0, preset=12, frames=9, qp=180),
    TrainingEncode(clip=1, preset=8, frames=3, qp=145, options=("--keyint", "1")),
    TrainingEncode(clip=1, preset=10, frames=5, qp=145),
    TrainingEncode(clip=1, preset=12, frames=5, qp=210, options=("--pred-structure", "ld")),
    TrainingEncode(clip=0, preset=8, frames=3, qp=145, eight_bit=True),
    TrainingEncode(clip=0, preset=12, frames=9, qp=145, threads=4),
    TrainingEncode(clip=1, preset=8, frames=2, qp=145, level="avx2"),
)


def setup_options(
    kind: str, contracts: str, hardening: bool, pgo: str = "off", lto_threads: int = 8
) -> list[str]:
    """The `meson setup` options of a build kind; `pgo` is `off`, `generate` or `use`."""
    options = ["-Dbuildtype=release", f"-Dcontracts={contracts}"]
    if not hardening:
        options.append("-Dhardening=false")
    if KINDS[kind].lto:
        options += ["-Db_lto=true", f"-Db_lto_threads={lto_threads}"]
    if kind == "release-pgo":
        options.append(f"-Db_pgo={pgo}")
    if kind == "profile":
        # Frame pointers give `perf record -g` its call graphs; -g gives `perf annotate` source.
        options += ["-Doptimization=3", "-Ddebug=true", "-Dcpp_args=-fno-omit-frame-pointer"]
    return options


def configure(args: argparse.Namespace, directory: Path, pgo: str) -> None:
    hardening = KINDS[args.kind].hardening if args.hardening is None else args.hardening
    options = [*setup_options(args.kind, args.contracts, hardening, pgo), *args.option]
    if (directory / "build.ninja").exists():
        command = ["meson", "configure", str(directory), *options]
    else:
        command = ["meson", "setup", str(directory), *options]
        if args.avm_dir:
            command.append(f"-Davm_dir={args.avm_dir}")
        if args.test_sources:
            command.append(f"-Dtest_sources={args.test_sources}")
    environment = dict(os.environ)
    if args.kind == "release-pgo":
        environment["CCACHE_DISABLE"] = "1"
    subprocess.run(command, check=True, cwd=ROOT, env=environment)
    subprocess.run(["ninja", "-C", str(directory), APP], check=True, env=environment)


def timing_benchmark_note(kind: str, hardening: bool | None) -> str | None:
    """Said when a timing build keeps the default, which is hardening on.

    Benchmark recipes pass ``--no-hardening``. Saying so here catches a setup that
    would otherwise time a hardened binary.
    """
    if kind == "timing" and hardening is None:
        return "note: timing keeps hardening on; a benchmark row passes --no-hardening"
    return None


def setup(args: argparse.Namespace) -> int:
    directory = ROOT / (args.directory or KINDS[args.kind].directory)
    if note := timing_benchmark_note(args.kind, args.hardening):
        print(note, file=sys.stderr)
    if args.kind != "release-pgo":
        configure(args, directory, "off")
    else:
        for stale in directory.glob("**/*.gcda"):
            stale.unlink()
        configure(args, directory, "generate")
        train(directory, args.train_clip, Path(args.test_sources or SOURCES))
        configure(args, directory, "use")
    print(f"built {directory / APP}")
    return 0


def training_command(entry: TrainingEncode, clip: Path, stream: Path) -> list[str]:
    """The encoder arguments (without the program) of one training encode."""
    return [
        "-i", str(clip), "-o", str(stream),
        "--frames", str(entry.frames), "--preset", str(entry.preset), "--qp", str(entry.qp),
        "--threads", str(entry.threads), *entry.options,
    ]  # fmt: skip


def train(directory: Path, clips: list[str], sources: Path = SOURCES) -> int:
    """Runs `TRAINING` with the instrumented encoder of `directory`, which writes the profile."""
    app = directory / APP
    names = clips or list(TRAINING_CLIPS)
    paths = [Path(name) if Path(name).is_file() else sources / name for name in names]
    for path in paths:
        if not path.is_file():
            raise SystemExit(f"training clip {path} not found")
    ffmpeg = shutil.which("ffmpeg")
    with tempfile.TemporaryDirectory(prefix="av2-train-") as scratch:
        for number, entry in enumerate(TRAINING):
            clip = paths[entry.clip % len(paths)]
            if entry.eight_bit:
                if ffmpeg is None:
                    print(f"training {number}: no ffmpeg, the 8-bit encode is skipped")
                    continue
                converted = Path(scratch) / f"{clip.stem}-8b.y4m"
                subprocess.run(
                    [ffmpeg, "-v", "error", "-y", "-i", clip, "-frames:v", str(entry.frames)]
                    + ["-pix_fmt", "yuv420p", converted],
                    check=True,
                )
                clip = converted
            environment = dict(os.environ)
            if entry.level:
                environment["NYAV2_CPU_LEVEL"] = entry.level
            print(f"training {number}: {clip.name} {entry}", flush=True)
            subprocess.run(
                [app, *training_command(entry, clip, Path(scratch) / "train.ivf")],
                check=True,
                env=environment,
                stdout=subprocess.DEVNULL,
            )
    if not any(directory.glob("**/*.gcda")):
        raise SystemExit(f"{directory}: training wrote no .gcda profile; is it a -Db_pgo=generate build?")
    return 0


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(directory: Path, clip: Path, scratch: Path, extra: list[str]) -> dict[str, str]:
    """Digests of the stream and the reconstruction `directory`'s encoder makes of `clip`."""
    tag = directory.resolve().name
    stream, recon = scratch / f"{tag}.ivf", scratch / f"{tag}.recon"
    app = directory / "Source/App/nyav2enc"
    subprocess.run(
        [app, "-i", clip, "-o", stream, "--recon", recon, *extra],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return {"stream": digest(stream), "recon": digest(recon)}


def check_streams(args: argparse.Namespace) -> int:
    clips = [Path(c) for c in args.clip] or sorted(SOURCES.glob("*.y4m"))[:1]
    if not clips:
        raise SystemExit("no clip given and none in the test sources")
    others = args.others or [
        ROOT / name for name in STREAM_DIRECTORIES if (ROOT / name / APP).exists()
    ]
    if not others:
        raise SystemExit("no other build directory given and no build-* directory is built")
    failed = False
    with tempfile.TemporaryDirectory(prefix="av2-streams-") as scratch:
        for clip in clips:
            for preset in args.preset or [8, 12]:
                extra = ["--frames", str(args.frames), "--preset", str(preset)]
                extra += ["--qp", str(args.qp), "--threads", "1"]
                reference = encode(args.checked, clip, Path(scratch), extra)
                print(f"{clip.name} preset {preset}: {args.checked} stream {reference['stream'][:16]}")
                for other in others:
                    got = encode(other, clip, Path(scratch), extra)
                    for what in ("stream", "recon"):
                        same = got[what] == reference[what]
                        failed = failed or not same
                        print(f"  {other}: {what} {'identical' if same else 'DIFFERENT'}")
    return 1 if failed else 0


def selftest() -> int:
    timing = setup_options("timing", "off", True)
    assert timing == ["-Dbuildtype=release", "-Dcontracts=off"], timing
    assert "-Dhardening=false" in setup_options("timing", "off", False)
    profile = setup_options("profile", "off", True)
    assert "-Ddebug=true" in profile and "-Dcpp_args=-fno-omit-frame-pointer" in profile
    assert "-Doptimization=3" in profile
    release = setup_options("release", "off", False)
    assert "-Db_lto=true" in release and "-Dhardening=false" in release, release
    assert not any(option.startswith("-Db_pgo") for option in release), release
    assert "-Db_lto=true" not in timing
    for mode in ("generate", "use"):
        assert f"-Db_pgo={mode}" in setup_options("release-pgo", "off", False, mode)
        assert "-Db_lto=true" in setup_options("release-pgo", "off", False, mode)
    assert not KINDS["release"].hardening and not KINDS["release-pgo"].hardening
    assert KINDS["timing"].hardening
    assert len({kind.directory for kind in KINDS.values()}) == len(KINDS)
    # The training set reaches intra and inter, three presets, 8-bit input, threads, a SIMD level.
    assert any("--keyint" in entry.options for entry in TRAINING)
    assert any("ld" in entry.options for entry in TRAINING)
    assert {entry.preset for entry in TRAINING} == {8, 10, 12}
    assert any(entry.eight_bit for entry in TRAINING) and any(not e.eight_bit for e in TRAINING)
    assert any(entry.threads > 1 for entry in TRAINING)
    assert any(entry.level == "avx2" for entry in TRAINING)
    assert timing_benchmark_note("timing", None)
    assert timing_benchmark_note("timing", False) is None
    assert timing_benchmark_note("release", None) is None
    assert not {"old_town_cross", "crowd_run"} & {name.split("_1080p")[0] for name in TRAINING_CLIPS}
    command = training_command(TRAINING[0], Path("in.y4m"), Path("out.ivf"))
    assert command[:4] == ["-i", "in.y4m", "-o", "out.ivf"] and "--preset" in command
    print("selftest passed")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("setup", help="configure and compile a timing, profiling or release build")
    build.add_argument("kind", choices=sorted(KINDS))
    build.add_argument("directory", nargs="?", help="build directory (default: build-<kind>)")
    build.add_argument("--contracts", default="off", help="contract semantic (default off)")
    build.add_argument(
        "--hardening",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="-fhardened and _GLIBCXX_ASSERTIONS (default: on for timing and profile, off for release)",
    )
    build.add_argument(
        "--option",
        action="append",
        default=[],
        metavar="-Dname=value",
        help="another meson option, to try a compiler flag (repeatable; write --option=-Dname=value)",
    )
    build.add_argument(
        "--train-clip",
        action="append",
        default=[],
        help="release-pgo: a training clip (name in the test sources or a path) in place of the default two",
    )
    build.add_argument("--avm-dir", help="-Davm_dir, when the default is not where AVM is")
    build.add_argument("--test-sources", help="-Dtest_sources, for a worktree without clips")
    build.set_defaults(function=setup)
    check = commands.add_parser("check-streams", help="same streams from every build directory")
    check.add_argument("checked", type=Path, help="the checked build directory (the reference)")
    check.add_argument(
        "others", type=Path, nargs="*", help="build directories to compare (default: the build-* ones built)"
    )
    check.add_argument("--clip", action="append", default=[], help="Y4M clip (default: first)")
    check.add_argument("--frames", type=int, default=4)
    check.add_argument("--preset", type=int, action="append", help="preset (repeatable; default 8 and 12)")
    check.add_argument("--qp", type=int, default=145)
    check.set_defaults(function=check_streams)
    trainer = commands.add_parser("train", help="run the PGO training set with an instrumented build")
    trainer.add_argument("directory", type=Path, help="a -Db_pgo=generate build directory")
    trainer.add_argument("--train-clip", action="append", default=[], help="as for setup")
    trainer.set_defaults(function=lambda a: train(a.directory, a.train_clip))
    commands.add_parser("selftest", help="check the option lists").set_defaults(
        function=lambda _args: selftest()
    )
    args = parser.parse_args()
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
