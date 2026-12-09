#!/usr/bin/env python3
"""Generate the default CDF tables from AVM's entropy init headers.

Reads av2/common/entropy_inits_{modes,coeffs,mv}.h (and the nmv_context struct in
entropymv.h), expands AVM_CDFn / AVM_PARAn exactly as avm_dsp/prob.h does, and writes

    Source/Lib/Entropy/default_cdfs.hpp
    Source/Lib/Entropy/default_cdfs.cpp
    test/Entropy/default_cdfs_oracle.cpp

Array dimensions are macro or enum expressions in AVM, so the script compiles a small C
program against the AVM headers to evaluate them. It needs a C compiler (`cc`) and
clang-format on PATH.

Usage: python3 tools/gen_default_cdfs.py [--avm-dir /abs/path/to/av2-ref/avm]
"""

import argparse
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

ROOT = pathlib.Path(__file__).resolve().parent.parent
HEADERS = (
    "av2/common/entropy_inits_modes.h",
    "av2/common/entropy_inits_coeffs.h",
    "av2/common/entropy_inits_mv.h",
)
CDF_PROB_TOP = 32768
NAME_PREFIXES = ("av2_default_", "default_")


@dataclass
class Table:
    avm_name: str  # C expression naming the AVM object, e.g. `default_nmv_context.comps[0].x`
    header: str
    dims_text: list[str]  # bracket expressions as written in AVM, outermost first
    init: object  # nested lists of leaves; a leaf is (nsymbs, [values])
    name: str = ""
    dims: list[int] = field(default_factory=list)  # evaluated, outermost first
    # For nmv_component fields: the AVM expressions per outer index replace avm_name.
    split: list[str] = field(default_factory=list)


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def matching_brace(text: str, start: int) -> int:
    """Index one past the `}` matching the `{` at `start`."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    raise ValueError("unbalanced braces")


TOKEN = re.compile(r"\s*(?:(\{)|(\})|(,)|(AVM_(CDF|PARA)(\d+)\(([^)]*)\))|(-?\d+))")


def para_values(nsymbs: int, args: list[int]) -> list[int]:
    base = 2 if nsymbs <= 3 else 3  # AVM_PARA2/3 add 2, 3, 4; AVM_PARA4..8 add 3, 4, 5
    return [args[0] + base, args[1] + base + 1, args[2] + base + 2]


def parse_init(text: str) -> object:
    """Parses a braced initializer into nested lists with (nsymbs, values) leaves."""
    pos = 0

    def node() -> object:
        nonlocal pos
        m = TOKEN.match(text, pos)
        assert m and m.group(1), f"expected '{{' at {text[pos:pos + 40]!r}"
        pos = m.end()
        children: list[object] = []
        macros: list[tuple[str, int, list[int]]] = []
        literals: list[int] = []
        while True:
            m = TOKEN.match(text, pos)
            assert m, f"unexpected token at {text[pos:pos + 40]!r}"
            if m.group(2):
                pos = m.end()
                break
            if m.group(3):
                pos = m.end()
                continue
            if m.group(1):
                children.append(node())
                continue
            if m.group(8):
                literals.append(int(m.group(8)))
                pos = m.end()
                continue
            args = [int(a) for a in m.group(7).split(",")]
            macros.append((m.group(5), int(m.group(6)), args))
            pos = m.end()
        if literals:
            # `{ 0 }`: a slot AVM leaves zero-filled.
            assert not children and not macros and not any(literals), "raw CDF values"
            return (0, [0] * len(literals))
        if not macros:
            return children
        assert not children, "a CDF leaf mixes braces and macros"
        assert [k for k, _, _ in macros] == ["CDF", "PARA"], f"leaf is {macros}"
        (_, n, cum), (_, n_para, para) = macros
        assert n == n_para and len(cum) == n - 1 and len(para) == 3
        assert all(0 < c < CDF_PROB_TOP for c in cum) and cum == sorted(cum)
        assert all(-2 <= p <= 1 for p in para)
        # AVM_CDFn: n - 1 inverted counts, AVM_ICDF(CDF_PROB_TOP), then the counter.
        values = [CDF_PROB_TOP - c for c in cum] + [0, 0] + para_values(n, para)
        return (n, values)

    result = node()
    assert text[pos:].strip() in ("", ";"), f"trailing text {text[pos:pos + 40]!r}"
    return result


def snake_name(avm_name: str) -> str:
    for prefix in NAME_PREFIXES:
        if avm_name.startswith(prefix):
            return avm_name[len(prefix):].lower()
    raise ValueError(f"{avm_name}: no default prefix")


def array_tables(header: str, text: str) -> list[Table]:
    decl = re.compile(r"static\s+const\s+avm_cdf_prob\s+(\w+)\s*((?:\[[^\]]*\]\s*)+)=\s*(?=\{)")
    tables = []
    for m in decl.finditer(text):
        end = matching_brace(text, m.end())
        dims_text = [" ".join(d.split()) for d in re.findall(r"\[([^\]]*)\]", m.group(2))]
        dims_text = [re.sub(r"\(\s+", "(", d) for d in dims_text]
        tables.append(Table(m.group(1), header, dims_text, parse_init(text[m.end():end])))
    return tables


def struct_fields(text: str, struct: str) -> list[tuple[str, str, list[str]]]:
    """(type, name, dims) of each member of `typedef struct { ... } struct;`."""
    m = re.search(r"typedef\s+struct\s*\{([^{}]*)\}\s*" + struct + r"\s*;", text)
    assert m, struct
    fields = []
    for decl in m.group(1).split(";"):
        decl = " ".join(decl.split())
        if not decl:
            continue
        fm = re.fullmatch(r"(\w+)\s+(\w+)\s*((?:\[[^\]]*\]\s*)*)", decl)
        assert fm, decl
        dims = [" ".join(d.split()) for d in re.findall(r"\[([^\]]*)\]", fm.group(3))]
        fields.append((fm.group(1), fm.group(2), dims))
    return fields


def mv_tables(avm: pathlib.Path, header: str, text: str) -> list[Table]:
    m = re.search(r"static\s+const\s+nmv_context\s+default_nmv_context\s*=\s*(?=\{)", text)
    assert m
    init = parse_init(text[m.end():matching_brace(text, m.end())])
    mv_h = strip_comments((avm / "av2/common/entropymv.h").read_text(encoding="utf-8"))
    context = struct_fields(mv_h, "nmv_context")
    component = struct_fields(mv_h, "nmv_component")
    assert len(init) == len(context), "nmv_context initializer does not match the struct"
    tables = []
    for (ftype, fname, dims), value in zip(context, init):
        if ftype == "avm_cdf_prob":
            tables.append(Table(f"default_nmv_context.{fname}", header, dims, value))
            continue
        assert ftype == "nmv_component" and len(dims) == 1, (ftype, fname)
        for i, (ctype, cname, cdims) in enumerate(component):
            assert ctype == "avm_cdf_prob"
            per_comp = [comp[i] for comp in value]
            split = [f"default_nmv_context.{fname}[{k}].{cname}" for k in range(len(per_comp))]
            tables.append(
                Table(f"default_nmv_context.{fname}[0].{cname}", header, dims + cdims, per_comp)
            )
            tables[-1].split = split
    for t in tables:
        t.name = "nmv_context_" + t.avm_name.removeprefix("default_nmv_context.")
        t.name = re.sub(r"\[0\]", "", t.name).replace(".", "_")
    return tables


def evaluate_dims(avm: pathlib.Path, tables: list[Table]) -> None:
    """Compiles the AVM headers to read every array extent with sizeof."""
    lines = [f'#include "{h}"' for h in HEADERS] + ["#include <stdio.h>", "int main(void) {"]
    for t in tables:
        expr = t.split[0] if t.split else t.avm_name
        rank = len(t.dims_text) - (1 if t.split else 0)
        for k in range(rank):
            outer = expr + "[0]" * k
            lines.append(f'  printf("%zu ", sizeof({outer}) / sizeof({outer}[0]));')
        lines.append('  printf("\\n");')
    lines += ["  return 0;", "}"]
    with tempfile.TemporaryDirectory() as tmp:
        src = pathlib.Path(tmp) / "dims.c"
        exe = pathlib.Path(tmp) / "dims"
        src.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cc = os.environ.get("CC", "cc")
        subprocess.run(
            [cc, "-w", "-I", str(avm), "-I", str(avm / "build"), str(src), "-o", str(exe)],
            check=True,
        )
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    for t, row in zip(tables, out.splitlines(), strict=True):
        t.dims = ([len(t.split)] if t.split else []) + [int(v) for v in row.split()]


def fill(t: Table) -> tuple[list[int], list[int]]:
    """Flattens the initializer into AVM's memory image, zero-filling what C zero-fills.

    Returns the values and the alphabet size of each CDF slot (0 for a zero-filled slot)."""
    values: list[int] = []
    nsymbs: list[int] = []
    slot = t.dims[-1]

    def walk(node: object, dims: list[int]) -> None:
        if len(dims) == 1:
            if isinstance(node, tuple):
                n, v = node
                assert len(v) <= slot, f"{t.avm_name}: CDF wider than its slot"
                values.extend(v + [0] * (slot - len(v)))
                nsymbs.append(n)
            else:
                assert node == [], f"{t.avm_name}: malformed leaf"
                values.extend([0] * slot)
                nsymbs.append(0)
            return
        assert isinstance(node, list) and len(node) <= dims[0], f"{t.avm_name}: too many items"
        for i in range(dims[0]):
            walk(node[i] if i < len(node) else [], dims[1:])

    walk(t.init, t.dims)
    return values, nsymbs


LICENSE = """// Copyright (c) 2024, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
"""
DERIVED = (
    "// Derived from avm: av2/common/entropy_inits_modes.h, av2/common/entropy_inits_coeffs.h,\n"
    "// av2/common/entropy_inits_mv.h\n"
)
GENERATED = (
    "// Generated by tools/gen_default_cdfs.py from the AVM headers; do not edit. Regenerate with\n"
    "//   python3 tools/gen_default_cdfs.py --avm-dir /abs/path/to/av2-ref/avm\n"
)


def cpp_type(t: Table) -> str:
    ty = f"Cdf<{t.dims[-1] - 4}>"
    for d in reversed(t.dims[:-1]):
        ty = f"std::array<{ty}, {d}>"
    return ty


def cpp_init(values: list[int], dims: list[int]) -> str:
    if len(dims) == 1:
        return "{" + ", ".join(str(v) for v in values) + "}"
    step = len(values) // dims[0]
    parts = [cpp_init(values[i * step:(i + 1) * step], dims[1:]) for i in range(dims[0])]
    return "{{" + ", ".join(parts) + ",},}"


def describe(t: Table, nsymbs: list[int]) -> str:
    dims = "".join(f"[{d}]" for d in t.dims_text)
    src = t.avm_name.replace("[0]", "[i]") if t.split else t.avm_name
    lines = [f"// {src}{dims}"]
    declared = t.dims[-1] - 4
    short = sorted({n for n in nsymbs if n != declared})
    if short:
        sizes = ", ".join("zero-filled" if n == 0 else f"{n}-symbol" for n in short)
        lines.append(
            f"// Some slots hold {sizes} CDFs, laid out as CDF_SIZE(n) and zero-padded to"
            f" CDF_SIZE({declared})."
        )
    return "\n".join(lines) + "\n"


def emit_header(tables: list[Table], meta: dict[str, list[int]]) -> str:
    out = [LICENSE, DERIVED, GENERATED, "\n#pragma once\n\n", '#include "Entropy/cdf.hpp"\n\n']
    out.append("#include <array>\n\nnamespace nyav2 {\n\n")
    out.append(
        "// AVM's default CDF tables in the memory layout AVM stores them in. Each name is the\n"
        "// AVM name without its `default_` or `av2_default_` prefix, in lower case; the fields\n"
        "// of `default_nmv_context` become `nmv_context_<field>`, with `comps[i].<field>`\n"
        "// flattened to `nmv_context_comps_<field>[i]`. The comment above each table gives the\n"
        "// AVM object and its declared dimensions. Tables with a leading TOKEN_CDF_Q_CTXS\n"
        "// dimension are indexed by the q context of the frame's base_qindex.\n\n"
    )
    for t in tables:
        out.append(describe(t, meta[t.name]))
        out.append(f"extern {cpp_type(t)} const {t.name};\n\n")
    out.append("} // namespace nyav2\n")
    return "".join(out)


def emit_source(tables: list[Table], data: dict[str, list[int]]) -> str:
    out = [LICENSE, DERIVED, GENERATED, '\n#include "Entropy/default_cdfs.hpp"\n\n']
    out.append('#include "Entropy/cdf.hpp"\n\n#include <array>\n\nnamespace nyav2 {\n\n')
    for t in tables:
        out.append(f"constexpr {cpp_type(t)} {t.name}{cpp_init(data[t.name], t.dims)};\n\n")
    out.append("} // namespace nyav2\n")
    return "".join(out)


ORACLE_TEMPLATE = """\
{generated}
#include "Entropy/cdf.hpp"
#include "Entropy/default_cdfs.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <print>
#include <regex>
#include <set>
#include <string>
#include <type_traits>

extern "C" {{
#include "av2/common/entropy_inits_coeffs.h"
#include "av2/common/entropy_inits_modes.h"
#include "av2/common/entropy_inits_mv.h"
}}

namespace {{

// Ours and AVM's have the same extents at every level, down to the CDF slot.
template<class Ours, class Ref>
struct SameShape : std::false_type {{}};

template<std::size_t N>
struct SameShape<std::array<nyav2::CdfProb, N>, avm_cdf_prob[N]> : std::true_type {{}};

template<class Ours, class Ref, std::size_t N>
struct SameShape<std::array<Ours, N>, Ref[N]> : SameShape<Ours, Ref> {{}};

// Every 16-bit slot: the inverse CDF, the counter and the three AVM_PARAn rate offsets.
template<class Ours, class Ref>
void check_table(char const* name, Ours const& ours, Ref const& ref) {{
    static_assert(SameShape<Ours, Ref>::value);
    static_assert(sizeof(Ours) == sizeof(Ref));
    std::array<avm_cdf_prob, sizeof(Ref) / sizeof(avm_cdf_prob)> a{{}};
    std::array<avm_cdf_prob, sizeof(Ref) / sizeof(avm_cdf_prob)> b{{}};
    std::memcpy(a.data(), &ours, sizeof(Ours));
    std::memcpy(b.data(), &ref, sizeof(Ref));
    auto const [ia, ib] = std::ranges::mismatch(a, b);
    if (ia != a.end()) {{
        std::println(
            stderr,
            "{{}}: slot {{}} is {{}}, AVM has {{}}",
            name,
            std::distance(a.begin(), ia),
            *ia,
            *ib
        );
    }}
    CHECK(ia == a.end());
}}

void check_tables() {{
{checks}
}}

// AVM tables this file covers. A table added upstream makes the list stale.
std::set<std::string> const covered{{
{names}
}};

// Every table the AVM init headers declare, read from the source text.
std::set<std::string> avm_table_names() {{
    std::regex const decl(R"(static\\s+const\\s+\\w+\\s+(\\w+))");
    std::set<std::string> names;
    for (char const* header : {{
             "av2/common/entropy_inits_coeffs.h",
             "av2/common/entropy_inits_modes.h",
             "av2/common/entropy_inits_mv.h",
         }}) {{
        std::ifstream file(std::string(NY_AVM_DIR) + "/" + header);
        CHECK(file.good());
        std::string const text{{std::istreambuf_iterator<char>(file), {{}}}};
        for (std::sregex_iterator it(text.begin(), text.end(), decl), end; it != end; ++it) {{
            names.insert((*it)[1].str());
        }}
    }}
    return names;
}}

void check_coverage() {{
    std::set<std::string> const avm = avm_table_names();
    for (std::string const& name : avm) {{
        if (!covered.contains(name)) {{
            std::println(stderr, "AVM table {{}} is not generated; rerun gen_default_cdfs.py", name);
        }}
    }}
    CHECK(avm == covered);
    CHECK(avm.size() == {count});
    // A field added to nmv_context changes its size; ours must account for every byte.
    CHECK(sizeof(nmv_context) == {nmv_size});
}}

}} // namespace

int main() {{
    check_tables();
    check_coverage();
    return check_result();
}}
"""


def emit_oracle(tables: list[Table]) -> str:
    checks = []
    for t in tables:
        if t.split:
            for k, ref in enumerate(t.split):
                checks.append(
                    f'    check_table("{ref}", nyav2::{t.name}[{k}], {ref});'
                )
        else:
            checks.append(f'    check_table("{t.avm_name}", nyav2::{t.name}, {t.avm_name});')
    names = sorted({t.avm_name.split(".")[0] for t in tables})
    nmv = [t for t in tables if t.avm_name.startswith("default_nmv")]
    nmv_size = " + ".join(f"sizeof(nyav2::{t.name})" for t in nmv)
    return ORACLE_TEMPLATE.format(
        generated=GENERATED,
        checks="\n".join(checks),
        names="\n".join(f'    "{n}",' for n in names),
        count=len(names),
        nmv_size=nmv_size,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--avm-dir", type=pathlib.Path, default=ROOT.parent / "av2-ref" / "avm")
    avm = parser.parse_args().avm_dir.resolve()

    tables: list[Table] = []
    for header in HEADERS:
        text = strip_comments((avm / header).read_text(encoding="utf-8"))
        if header.endswith("_mv.h"):
            tables += mv_tables(avm, header, text)
        else:
            found = array_tables(header, text)
            for t in found:
                t.name = snake_name(t.avm_name)
            tables += found
    names = [t.name for t in tables]
    dupes = {n for n in names if names.count(n) > 1}
    assert not dupes, f"name collision: {sorted(dupes)}"

    evaluate_dims(avm, tables)
    data: dict[str, list[int]] = {}
    meta: dict[str, list[int]] = {}
    for t in tables:
        assert len(t.dims) == len(t.dims_text), t.avm_name
        data[t.name], meta[t.name] = fill(t)

    outputs = {
        ROOT / "Source/Lib/Entropy/default_cdfs.hpp": emit_header(tables, meta),
        ROOT / "Source/Lib/Entropy/default_cdfs.cpp": emit_source(tables, data),
        ROOT / "test/Entropy/default_cdfs_oracle.cpp": emit_oracle(tables),
    }
    for path, text in outputs.items():
        path.write_text(text, encoding="utf-8")
    subprocess.run(["clang-format", "-i", *map(str, outputs)], check=True)
    cdfs = sum(len(meta[t.name]) for t in tables)
    print(f"{len(tables)} tables, {cdfs} CDF slots", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
