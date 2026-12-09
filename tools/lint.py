#!/usr/bin/env python3
"""Format and lint driver, run through `meson compile -C build lint|format`."""
import json
import os
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(os.environ.get("MESON_SOURCE_ROOT", pathlib.Path(__file__).parent.parent))
BUILD = pathlib.Path(os.environ.get("MESON_BUILD_ROOT", ROOT / "build"))

# Flags clang does not know; tidy runs on a filtered compile database.
GCC_ONLY = (
    "-fcontracts",
    "-fcontract-evaluation-semantic",
    "-fhardened",
    "-Wno-hardened",
    "-fmodule",
    "-fdeps",
)


def sources(patterns: tuple[str, ...], skip: tuple[str, ...] = ()) -> list[str]:
    found: list[str] = []
    for top in ("Source", "test"):
        for pattern in patterns:
            found += [
                str(p)
                for p in (ROOT / top).rglob(pattern)
                if not any(s in p.parts for s in skip) and "Sources" not in p.parts
            ]
    return sorted(found)


def run(cmd: list[str]) -> int:
    return subprocess.run(cmd, check=False).returncode


def format_files(write: bool) -> int:
    exe = shutil.which("clang-format")
    if exe is None:
        print("clang-format not found", file=sys.stderr)
        return 1
    files = sources(("*.cpp", "*.hpp", "*.h"))
    return run([exe, "-i", *files] if write else [exe, "--dry-run", "-Werror", *files])


def tidy() -> int:
    exe = shutil.which("clang-tidy")
    if exe is None:
        print("clang-tidy not found", file=sys.stderr)
        return 1
    db = json.loads((BUILD / "compile_commands.json").read_text(encoding="utf-8"))
    for entry in db:
        entry["command"] = " ".join(
            a for a in entry["command"].split() if not a.startswith(GCC_ONLY)
        )
    out = BUILD / "tidy"
    out.mkdir(exist_ok=True)
    (out / "compile_commands.json").write_text(json.dumps(db, indent=1), encoding="utf-8")
    files = sources(("*.cpp",), skip=("oracle",))
    return run([exe, "-p", str(out), "--quiet", "--extra-arg=-Wno-unknown-warning-option", *files])


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "format":
        return format_files(write=True)
    if mode == "check-format":
        return format_files(write=False)
    if mode == "tidy":
        return tidy()
    return format_files(write=False) or tidy()


if __name__ == "__main__":
    sys.exit(main())
