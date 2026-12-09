#!/usr/bin/env python3
"""Format and lint driver, run through `meson compile -C build lint|format`."""
import json
import os
import pathlib
import re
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
    # Oracle tests include AVM's C headers, which are not tidy-clean.
    files = [f for f in sources(("*.cpp",)) if not f.endswith("_oracle.cpp")]
    return run([exe, "-p", str(out), "--quiet", "--extra-arg=-Wno-unknown-warning-option", *files])


# Module -> modules it may include. Add a module here when you create its directory.
LAYERS: dict[str, tuple[str, ...]] = {
    "Globals": (),
    "Common": ("Globals",),
    "Dsp": ("Globals", "Common"),
    "Bitstream": ("Globals", "Common"),
    "Entropy": ("Globals", "Common"),
    "Transform": ("Globals", "Common", "Dsp"),
    "Quant": ("Globals", "Common", "Dsp"),
    "Intra": ("Globals", "Common", "Dsp"),
    "Filter": ("Globals", "Common", "Dsp"),
}
INCLUDE = re.compile(r'^\s*#\s*include\s+"([A-Za-z0-9_]+)/', re.MULTILINE)


def layers() -> int:
    """Source/Lib modules may only include the modules LAYERS allows."""
    failures = 0
    lib = ROOT / "Source" / "Lib"
    for directory in sorted(p for p in lib.iterdir() if p.is_dir()):
        module = directory.name
        if module not in LAYERS:
            print(f"{directory}: module missing from LAYERS in tools/lint.py", file=sys.stderr)
            failures += 1
            continue
        for path in sorted(directory.rglob("*.[ch]pp")):
            for used in INCLUDE.findall(path.read_text(encoding="utf-8")):
                if used != module and used in LAYERS and used not in LAYERS[module]:
                    print(f"{path}: {module} may not include {used}", file=sys.stderr)
                    failures += 1
    return 1 if failures else 0


LICENSE_MARKERS = ("BSD 3-Clause Clear License", "BSD 2 Clause License")


def provenance() -> int:
    """A file marked `Derived from` keeps its upstream license and patent notice."""
    failures = 0
    for name in sources(("*.cpp", "*.hpp", "*.h")):
        text = pathlib.Path(name).read_text(encoding="utf-8")
        if "Derived from " not in text:
            continue
        if not any(m in text for m in LICENSE_MARKERS) or "Patent License 1.0" not in text:
            print(f"{name}: derived file lacks the upstream license header", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "format":
        return format_files(write=True)
    if mode == "check-format":
        return format_files(write=False)
    if mode == "tidy":
        return tidy()
    if mode == "layers":
        return layers()
    if mode == "provenance":
        return provenance()
    return layers() or provenance() or format_files(write=False) or tidy()


if __name__ == "__main__":
    sys.exit(main())
