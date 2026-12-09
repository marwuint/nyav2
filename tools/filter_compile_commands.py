#!/usr/bin/env python3
"""Write a clang-friendly copy of compile_commands.json (drops GCC-only flags)."""
import json
import sys

DROP_PREFIXES = (
    "-fcontracts",
    "-fcontract-evaluation-semantic",
    "-fhardened",
    "-fmodule",
    "-fdeps",
    "-fno-fat-lto",
    "-Wno-hardened",
)


def main(src: str, dst: str) -> None:
    with open(src, encoding="utf-8") as f:
        entries = json.load(f)
    for entry in entries:
        args = entry["command"].split()
        args = [a for a in args if not a.startswith(DROP_PREFIXES)]
        entry["command"] = " ".join(args)
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
