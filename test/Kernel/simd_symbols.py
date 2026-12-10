#!/usr/bin/env python3
"""Check that a SIMD level's library defines nothing outside its level's namespace.

    test/Kernel/simd_symbols.py LEVEL LIBRARY

A variant file builds with its level's target flags (Source/Lib/meson.build). An inline
function or template from a header that such a file emits out of line is a weak symbol compiled
for that level, and the linker may keep that copy for every caller, scalar code included, which
then fails on a CPU without the level. So every global or weak symbol the library defines must
be in `nyav2::<LEVEL>::`. An optimised build inlines the header helpers; `-O0` does not, and
this test fails there, rightly.

Exits 0 when the library is clean, 1 with the offending symbols, 77 (a skip) without `nm`.
"""

from __future__ import annotations

import shutil
import subprocess
import sys


def offending(level: str, library: str) -> list[str]:
    listing = subprocess.run(
        ["nm", "--defined-only", "-C", library], capture_output=True, text=True, check=True
    ).stdout
    prefix = f"nyav2::{level}::"
    bad = []
    for line in listing.splitlines():
        parts = line.split(maxsplit=2)
        if len(parts) != 3:
            continue
        kind, name = parts[1], parts[2]
        # Lower case is local (anonymous namespaces, statics); upper case, and the weak kinds,
        # are visible to the linker.
        if kind.islower() and kind not in ("u", "v", "w"):
            continue
        if not name.startswith(prefix):
            bad.append(f"{kind} {name}")
    return bad


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    if shutil.which("nm") is None:
        print("nm not found", file=sys.stderr)
        return 77
    level, library = sys.argv[1], sys.argv[2]
    bad = offending(level, library)
    for symbol in bad:
        print(f"{library}: defines {symbol} outside nyav2::{level}::", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
