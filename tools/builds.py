#!/usr/bin/env python3
"""Sets up the timing and profiling build directories, and checks them against the checked one.

    tools/builds.py setup timing [DIR]       release, contracts off: for timed benchmark rows
    tools/builds.py setup profile [DIR]      -O3 -g -fno-omit-frame-pointer, contracts off
    tools/builds.py check-streams CHECKED_DIR OTHER_DIR [OTHER_DIR ...]
    tools/builds.py selftest

The default `build` directory is the checked build: contracts are enforced and `-fhardened`
and `_GLIBCXX_ASSERTIONS` are on, so it is the one to test with and the wrong one to time.
`setup` creates `build-timing` or `build-profile` (or DIR) and compiles `nyav2enc` in it.
`--no-hardening` also drops the two hardening flags; `--contracts` picks another semantic.

`check-streams` encodes a short clip with each directory's `nyav2enc` and compares the
SHA-256 of the stream and of the reconstruction with the first directory's. A timed row may
use the timing build only while this passes: a build that is faster because it encodes
something else measures nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = Path(os.environ.get("NYAV2_TEST_SOURCES", ROOT / "test/Sources"))
DEFAULT_DIRECTORY = {"timing": "build-timing", "profile": "build-profile"}


def setup_options(kind: str, contracts: str, hardening: bool) -> list[str]:
    """The `meson setup` options of a build kind."""
    options = ["-Dbuildtype=release", f"-Dcontracts={contracts}"]
    if not hardening:
        options.append("-Dhardening=false")
    if kind == "profile":
        # Frame pointers give `perf record -g` its call graphs; -g gives `perf annotate` source.
        options += ["-Doptimization=3", "-Ddebug=true", "-Dcpp_args=-fno-omit-frame-pointer"]
    return options


def setup(args: argparse.Namespace) -> int:
    directory = ROOT / (args.directory or DEFAULT_DIRECTORY[args.kind])
    command = ["meson", "setup", str(directory), *setup_options(args.kind, args.contracts, args.hardening)]
    if args.avm_dir:
        command.append(f"-Davm_dir={args.avm_dir}")
    if args.test_sources:
        command.append(f"-Dtest_sources={args.test_sources}")
    if (directory / "build.ninja").exists():
        command.append("--reconfigure")
    subprocess.run(command, check=True, cwd=ROOT)
    subprocess.run(["ninja", "-C", str(directory), "Source/App/nyav2enc"], check=True)
    print(f"built {directory / 'Source/App/nyav2enc'}")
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
    extra = ["--frames", str(args.frames), "--preset", str(args.preset), "--qp", str(args.qp)]
    extra += ["--threads", "1"]
    failed = False
    with tempfile.TemporaryDirectory(prefix="av2-streams-") as scratch:
        for clip in clips:
            reference = encode(args.checked, clip, Path(scratch), extra)
            print(f"{clip.name}: {args.checked} stream {reference['stream'][:16]}")
            for other in args.others:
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
    print("selftest passed")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("setup", help="configure and compile a timing or profiling build")
    build.add_argument("kind", choices=sorted(DEFAULT_DIRECTORY))
    build.add_argument("directory", nargs="?", help="build directory (default: build-<kind>)")
    build.add_argument("--contracts", default="off", help="contract semantic (default off)")
    build.add_argument("--no-hardening", dest="hardening", action="store_false")
    build.add_argument("--avm-dir", help="-Davm_dir, when the default is not where AVM is")
    build.add_argument("--test-sources", help="-Dtest_sources, for a worktree without clips")
    build.set_defaults(function=setup)
    check = commands.add_parser("check-streams", help="same streams from every build directory")
    check.add_argument("checked", type=Path, help="the checked build directory (the reference)")
    check.add_argument("others", type=Path, nargs="+", help="build directories to compare")
    check.add_argument("--clip", action="append", default=[], help="Y4M clip (default: first)")
    check.add_argument("--frames", type=int, default=4)
    check.add_argument("--preset", type=int, default=8)
    check.add_argument("--qp", type=int, default=145)
    check.set_defaults(function=check_streams)
    commands.add_parser("selftest", help="check the option lists").set_defaults(
        function=lambda _args: selftest()
    )
    args = parser.parse_args()
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
