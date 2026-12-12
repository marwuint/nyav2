#!/usr/bin/env python3
"""Build and run focused Meson tests for files changed since main, or for the paths given."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Searches and helpers covered by a test named for their caller or their tool.
RELATED_TESTS = {
    ("Bitstream", "bit_writer"): "bit_writer_oracle",
    ("Codec", "adaptive_quantization"): "delta_q_test",
    ("Codec", "ccso_search"): "loop_filter_test",
    ("Codec", "decision_cctx"): "cctx_oracle",
    ("Codec", "decision_inter"): "inter_decision_test",
    ("Codec", "decision_intrabc"): "screen_conformance",
    ("Codec", "decision_large"): "partition_policy_test",
    ("Codec", "decision_palette"): "screen_conformance",
    ("Codec", "decision_sdp"): "screen_conformance",
    ("Codec", "frame_quantization"): "stream_headers_test",
    ("Codec", "gdf_search"): "loop_filter_test",
    ("Codec", "restoration_search"): "loop_filter_test",
    ("Codec", "segmentation"): "delta_q_test",
    ("Codec", "tip_prediction"): "tip_field_test",
    ("Codec", "warp_delta"): "warp_search_test",
    ("Filter", "cdef_search"): "cdef_frame_oracle",
    ("Intra", "dip_pairs"): "dip_oracle",
    ("Intra", "dip_weights"): "dip_oracle",
    ("Intra", "intra_predictors"): "intra_block_oracle",
}


def changed(base: str | None) -> list[Path]:
    def paths(*args: str) -> list[Path]:
        data = subprocess.check_output(["git", *args], cwd=ROOT)
        return [Path(os.fsdecode(name)) for name in data.split(b"\0") if name]

    # Other agents may have merged into main since the branch was created.
    revision = [base] if base else ["--merge-base", "main"]
    return paths("diff", "--name-only", "--no-renames", "-z", *revision, "--") + paths(
        "ls-files", "--others", "--exclude-standard", "-z"
    )


def select(files: list[Path], tests: list[dict]) -> set[str]:
    suites = {t["name"]: {s.split(":")[-1] for s in t["suite"]} for t in tests}
    levels = {name.removeprefix("simd_symbols_") for name in suites if name.startswith("simd_symbols_")}
    selected = set()
    for path in files:
        stem = path.stem
        match path.parts:
            case ("test", _, _) if stem in suites:
                selected.add(stem)
                continue
            case ("test", _, _) if path.suffix == ".cpp" and (ROOT / path).exists():
                raise SystemExit(f"{stem} is not registered in this build. Check the module and AVM setup.")
            case ("test", module, _) | ("Source", "Lib", module, _):
                pass
            case ("Source", "App", _):
                module = "App"
            case ("Source", "API", _) | ("test", "check.hpp"):
                module = "Pipeline"
            case ("tools", "conformance.py"):
                selected.add("conformance_logic")
                continue
            case ("tools", _):
                module = "Tools"
            case ("meson.build",) | ("meson.options",) | ("test", "meson.build") | ("Source", "Lib", "meson.build"):
                selected.add("sample_test")
                continue
            case _:
                continue

        # Prefer the matching test and oracle, even when slow. A file
        # without its own test gets the module's shorter tests instead.
        if module == "Kernel" or stem.rpartition("_")[2] in levels:
            stem = stem.rpartition("_")[0] if module != "Kernel" else stem
            selected.update(name for name, labels in suites.items() if "Kernel" in labels)
            if module == "Kernel":
                continue
        direct = {stem + "_test", stem + "_oracle", stem + "_selftest"} & suites.keys()
        related = RELATED_TESTS.get((module, stem))
        if related in suites:
            direct.add(related)
        if module == "Codec" and stem.startswith("decision_"):
            direct.add("mode_decision_test")
        if module == "App" and not direct:
            direct.add("encode_file_test")
        if module == "Globals":
            module = "Pipeline"
        chosen = direct or {n for n, labels in suites.items() if module in labels and "Slow" not in labels}
        if not chosen:
            print(f"No quick test for {path} in this build", file=sys.stderr)
        selected.update(chosen)
    return selected & suites.keys()


def selftest() -> int:
    tests = [
        {"name": name, "suite": ["nyav2:" + label for label in labels]}
        for name, *labels in [
            ("sample_test", "Common"),
            ("bit_writer_oracle", "Bitstream"),
            ("intra_block_oracle", "Intra"),
            ("warp_oracle", "Inter"),
            ("inter_decision_test", "Codec", "Slow"),
            ("mode_decision_test", "Codec", "Slow"),
            ("rate_model_test", "Codec"),
            ("cdef_frame_oracle", "Filter"),
            ("loop_filter_test", "Codec"),
            ("screen_conformance", "App"),
            ("kernel_table_test", "Kernel", "Slow"),
            ("simd_symbols_avx2", "Kernel"),
        ]
    ]
    assert select([Path("test/Common/sample_test.cpp")], tests) == {"sample_test"}
    assert select([Path("Source/Lib/Bitstream/bit_writer.cpp")], tests) == {"bit_writer_oracle"}
    assert select([Path("Source/Lib/Intra/intra_predictors.cpp")], tests) == {"intra_block_oracle"}
    assert select([Path("Source/Lib/Codec/shared.hpp")], tests) == {"rate_model_test", "loop_filter_test"}
    assert select([Path("Source/Lib/Codec/decision_inter.cpp")], tests) == {
        "mode_decision_test", "inter_decision_test"
    }
    assert select([Path("Source/Lib/Inter/warp_avx2.cpp")], tests) == {
        "warp_oracle", "kernel_table_test", "simd_symbols_avx2"
    }
    assert select([Path("Source/Lib/Codec/ccso_search.hpp")], tests) == {"loop_filter_test"}
    assert select([Path("Source/Lib/Codec/decision_palette.cpp")], tests) == {
        "mode_decision_test", "screen_conformance"
    }
    assert select([Path("Source/Lib/Filter/cdef_search_avx2.cpp")], tests) == {
        "cdef_frame_oracle", "kernel_table_test", "simd_symbols_avx2"
    }
    assert not select([Path("Docs/verification.md")], tests)
    return 0


def main() -> int:
    if sys.argv[1:] == ["selftest"]:
        return selftest()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-C", type=Path, default=ROOT / "build", help="Meson build directory")
    parser.add_argument("-j", type=int, default=2, help="jobs for both Ninja and Meson (default 2)")
    parser.add_argument("--base", help="compare against this revision instead of the merge base with main")
    parser.add_argument("--list", action="store_true", help="use existing Meson metadata without building")
    parser.add_argument("paths", nargs="*", type=Path, help="repository-relative paths instead of git diff")
    args = parser.parse_args()
    if args.j < 1:
        parser.error("-j must be positive")
    build = args.C.resolve()
    ninja = ["ninja", "-C", str(build), "-j", str(args.j)]
    if not args.list:
        subprocess.run([*ninja, "build.ninja"], check=True)
    info = build / "meson-info"
    tests = json.loads((info / "intro-tests.json").read_text())
    names = select(args.paths or changed(args.base), tests)
    if not names:
        print("No matching tests. Check the configured suites with meson test --list -C", build)
        return 1
    print(*sorted(names), sep="\n", flush=True)
    if args.list:
        return 0

    # Meson's -j limits the tests, not the Ninja it starts. Include dependencies of
    # script tests (e.g. the SIMD libraries) and never invoke Ninja with an empty list.
    deps = {d for t in tests if t["name"] in names for d in t["depends"]}
    targets = {t["id"]: t["filename"] for t in json.loads((info / "intro-targets.json").read_text())}
    outputs = {os.path.relpath(f, build) for dep in deps for f in targets[dep]}
    if outputs:
        subprocess.run([*ninja, *sorted(outputs)], check=True)
    return subprocess.call(["meson", "test", "-C", build, "--no-rebuild", "-j", str(args.j), *sorted(names)])


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"quick_test: {error}")
