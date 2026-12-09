#!/usr/bin/env python3
"""Generate Source/Lib/Transform/secondary_kernels.cpp from AVM's secondary_tx.h.

    python3 tools/gen_secondary_kernels.py /path/to/avm [output.cpp]

The default output is Source/Lib/Transform/secondary_kernels.cpp. Every table is parsed from
the upstream header, its element count is checked against the declared dimensions, and the
values are written as flat `std::array`s in row-major order. The oracle test compares every
entry with AVM's own copy.
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).parent.parent

# Dimension names the table declarations use. `#define`s are read from av2/common/enums.h;
# the enum constants are fixed here (INTRA_MODES counts PAETH_PRED, TX_SIZES stops before
# the rectangular sizes).
ENUMS = {"INTRA_MODES": 13, "TX_SIZES": 5}
DEFINE = re.compile(r"^#define\s+(\w+)\s+(.+?)\s*(?://.*)?$", re.MULTILINE)

# (upstream name, C++ name, C++ element type). Order is the order in the output.
TABLES = [
    ("most_probable_stx_mapping", "most_probable_stx_mapping", "uint8_t"),
    ("inv_most_probable_stx_mapping", "inv_most_probable_stx_mapping", "uint8_t"),
    ("most_probable_stx_mapping_ADST_ADST", "most_probable_stx_mapping_adst_adst", "uint8_t"),
    ("inv_most_probable_stx_mapping_ADST_ADST", "inv_most_probable_stx_mapping_adst_adst", "uint8_t"),
    ("stx_transpose_mapping", "stx_transpose_mapping", "uint8_t"),
    ("stx_scan_orders_transpose_4x4", "stx_scan_orders_transpose_4x4", "int16_t"),
    ("stx_scan_orders_transpose_8x8", "stx_scan_orders_transpose_8x8", "int16_t"),
    ("stx_scan_orders_4x4", "stx_scan_orders_4x4", "int16_t"),
    ("stx_scan_orders_8x8", "stx_scan_orders_8x8", "int16_t"),
    ("coeff8x8_mapping", "coeff8x8_mapping", "int16_t"),
    ("ist_4x4_kernel", "ist_4x4_kernel", "int16_t"),
    ("ist_8x8_kernel", "ist_8x8_kernel", "int16_t"),
]

DECL = re.compile(r"static\s+const\s+(?:uint8_t|int16_t)\s+(\w+)((?:\s*\[[^\]]*\])+)\s*=\s*\{")


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", text)


def read_macros(enums_h: pathlib.Path) -> dict[str, int]:
    """Integer values of the `#define`s in enums.h that are plain arithmetic."""
    pending = dict(DEFINE.findall(enums_h.read_text(encoding="utf-8")))
    known = dict(ENUMS)
    progress = True
    while progress:
        progress = False
        for name, expr in list(pending.items()):
            try:
                known[name] = int(eval(expr, {"__builtins__": {}}, known))  # noqa: S307
            except (NameError, SyntaxError, TypeError):
                continue
            del pending[name]
            progress = True
    return known


def dimension(expr: str, macros: dict[str, int]) -> int:
    # Only `NAME`, `NAME - 1`, `NAME + NAME` and integers occur.
    return int(eval(" ".join(expr.split()), {"__builtins__": {}}, macros))  # noqa: S307


def parse_braces(text: str, pos: int) -> tuple[list, int]:
    """Parse a brace-initialiser starting after its `{`; returns (nested list, end pos)."""
    items: list = []
    while True:
        char = text[pos]
        if char == "{":
            child, pos = parse_braces(text, pos + 1)
            items.append(child)
        elif char == "}":
            return items, pos + 1
        elif char in ", \n\t":
            pos += 1
        else:
            number = re.compile(r"-?\d+").match(text, pos)
            assert number, text[pos : pos + 40]
            items.append(int(number.group()))
            pos = number.end()


def flatten(name: str, node, dims: list[int]) -> list[int]:
    """Row-major values of `node`; short rows are zero-filled like C does."""
    if len(dims) == 1:
        assert all(isinstance(v, int) for v in node), name
        assert len(node) <= dims[0], f"{name}: {len(node)} values in {dims[0]} slots"
        return node + [0] * (dims[0] - len(node))
    assert all(isinstance(v, list) for v in node), name
    assert len(node) <= dims[0], f"{name}: {len(node)} rows in {dims[0]} slots"
    rows = [flatten(name, child, dims[1:]) for child in node]
    rows += [[0] * len(rows[0])] * (dims[0] - len(rows))
    return [v for row in rows for v in row]


def extract(text: str, macros: dict[str, int]) -> dict[str, tuple[list[int], list[int]]]:
    tables = {}
    for match in DECL.finditer(text):
        name = match.group(1)
        dims = [dimension(d, macros) for d in re.findall(r"\[([^\]]*)\]", match.group(2))]
        node, _ = parse_braces(text, match.end())
        tables[name] = (dims, flatten(name, node, dims))
    return tables


def emit_values(values: list[int], per_line: int) -> str:
    lines = []
    for i in range(0, len(values), per_line):
        lines.append("    " + ", ".join(str(v) for v in values[i : i + per_line]) + ",")
    return "\n".join(lines)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    avm = pathlib.Path(sys.argv[1])
    source = avm / "av2/common/secondary_tx.h"
    out_path = (
        pathlib.Path(sys.argv[2])
        if len(sys.argv) > 2
        else ROOT / "Source/Lib/Transform/secondary_kernels.cpp"
    )
    raw = source.read_text(encoding="utf-8")
    license_header = raw[: raw.index("*/") + 2]
    tables = extract(strip_comments(raw), read_macros(avm / "av2/common/enums.h"))

    out = [
        license_header,
        "",
        "// Derived from avm: av2/common/secondary_tx.h",
        "//",
        "// Generated by tools/gen_secondary_kernels.py. Do not edit. To regenerate:",
        "//     python3 tools/gen_secondary_kernels.py /path/to/avm",
        "",
        '#include "Transform/secondary.hpp"',
        "",
        "#include <array>",
        "#include <cstdint>",
        "",
        "namespace nyav2 {",
        "",
        "// clang-format off",
        "",
    ]
    for upstream, name, ctype in TABLES:
        dims, values = tables[upstream]
        out.append(f"// {upstream}{''.join(f'[{d}]' for d in dims)}")
        out.append(f"std::array<{ctype}, {len(values)}> const {name} = {{")
        out.append(emit_values(values, min(dims[-1], 16)))
        out.append("};")
        out.append("")
    out += ["// clang-format on", "", "} // namespace nyav2", ""]
    out_path.write_text("\n".join(out), encoding="utf-8")
    for upstream, name, ctype in TABLES:
        dims, values = tables[upstream]
        print(f"{name}: {ctype} {dims} = {len(values)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
