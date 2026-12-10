#!/usr/bin/env python3
"""Generate the default CDF tables from AVM's entropy init headers.

Reads av2/common/entropy_inits_{modes,coeffs,mv}.h (and the nmv_context struct in
entropymv.h), expands AVM_CDFn / AVM_PARAn exactly as avm_dsp/prob.h does, and writes

    Source/Lib/Entropy/default_cdfs.hpp
    Source/Lib/Entropy/default_cdfs.cpp
    test/Entropy/default_cdfs_oracle.cpp

and, from AVM's FRAME_CONTEXT struct and its three init functions (av2_default_coef_probs,
init_mode_probs, av2_init_mv_probs),

    Source/Lib/Entropy/frame_context.hpp
    Source/Lib/Entropy/frame_context.cpp
    test/Entropy/frame_context_oracle.cpp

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
    """(type, name, dims) of each member of `typedef struct [tag] { ... } struct;` or
    `struct struct { ... };`. A member declared `struct T x` has type `T`."""
    m = re.search(r"typedef\s+struct\s*\w*\s*\{([^{}]*)\}\s*" + struct + r"\s*;", text)
    m = m or re.search(r"\bstruct\s+" + struct + r"\s*\{([^{}]*)\}\s*;", text)
    assert m, struct
    body = re.sub(r"^\s*#[^\n]*$", "", m.group(1), flags=re.M)
    fields = []
    for decl in body.split(";"):
        decl = " ".join(decl.split())
        if not decl:
            continue
        fm = re.fullmatch(r"(?:struct\s+)?(\w+)\s+(\w+)\s*((?:\[[^\]]*\]\s*)*)", decl)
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


# FRAME_CONTEXT ---------------------------------------------------------------------------------
#
# The struct is read from the AVM headers, and the default initialisation from the bodies of the
# three AVM init functions: each `av2_copy` becomes one C++ assignment. The counter reset is not
# translated from av2_reset_cdf_symbol_counters; it reduces the counter of every CDF the defaults
# fill, at the alphabet size the default table gives that slot (AV2 spec 7.5). The oracle checks
# both against AVM.

# (header, AVM struct as C names it, C++ name), inner structs first.
STRUCTS = (
    ("av2/common/entropymv.h", "nmv_component", "NmvComponent"),
    ("av2/common/entropymv.h", "nmv_context", "NmvContext"),
    ("av2/common/seg_common.h", "segmentation_probs", "SegmentationProbs"),
    ("av2/common/entropymode.h", "FRAME_CONTEXT", "FrameContext"),
)
C_TYPE = {"segmentation_probs": "struct segmentation_probs"}
NOT_CDFS = {("FRAME_CONTEXT", "initialized")}  # AVM bookkeeping, not ported
# (source, AVM function, our function)
INIT_FUNCTIONS = (
    ("av2/common/entropy.c", "av2_default_coef_probs", "init_coeff_cdfs"),
    ("av2/common/entropymode.c", "init_mode_probs", "init_non_coeff_cdfs"),
    ("av2/common/entropymv.c", "av2_init_mv_probs", "init_non_coeff_cdfs"),
)
FC_LICENSE = LICENSE.replace("2024", "2021")
FC_DERIVED = (
    "// Derived from avm: av2/common/entropymode.h, av2/common/entropymv.h,"
    " av2/common/seg_common.h,\n"
    "// av2/common/entropymode.c, av2/common/entropy.c, av2/common/entropymv.c\n"
)


@dataclass
class Member:
    ctype: str  # `avm_cdf_prob` or the AVM name of a struct in STRUCTS
    avm_name: str
    dims_text: list[str]  # for a CDF array, the last one is the CDF_SIZE slot
    dims: list[int] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.avm_name.lower()

    @property
    def is_cdf(self) -> bool:
        return self.ctype == "avm_cdf_prob"

    @property
    def slots(self) -> int:
        """Number of CDF slots (for a CDF array) or struct elements."""
        n = 1
        for d in self.dims[:-1] if self.is_cdf else self.dims:
            n *= d
        return n


@dataclass
class Copy:
    function: str  # ours
    dst: list[str]  # member path from FRAME_CONTEXT, AVM names
    dst_idx: list[int]
    src: str  # our table name, or `default_nmv_context`
    src_idx: list[object]  # ints, or "q" for the coefficient q context
    reduced: bool  # only when reduced_tx_part_set is 1
    loops: list[str] = field(default_factory=list)  # enclosing `for`s, as "var=bound"


def c_eval(avm: pathlib.Path, decls: list[str], exprs: list[str]) -> list[int]:
    """Values of integer C expressions, compiled against the AVM headers."""
    lines = ['#include "av2/common/av2_common_int.h"', "#include <stdio.h>", *decls]
    lines.append("int main(void) {")
    lines += [f'  printf("%lld\\n", (long long)({e}));' for e in exprs]
    lines += ["  return 0;", "}"]
    with tempfile.TemporaryDirectory() as tmp:
        src = pathlib.Path(tmp) / "eval.c"
        exe = pathlib.Path(tmp) / "eval"
        src.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cc = os.environ.get("CC", "cc")
        subprocess.run(
            [cc, "-w", "-I", str(avm), "-I", str(avm / "build"), str(src), "-o", str(exe)],
            check=True,
        )
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    values = [int(v) for v in out.split()]
    assert len(values) == len(exprs)
    return values


def read_structs(avm: pathlib.Path) -> dict[str, list[Member]]:
    structs: dict[str, list[Member]] = {}
    for header, struct, _ in STRUCTS:
        text = strip_comments((avm / header).read_text(encoding="utf-8"))
        members = [Member(t, n, d) for t, n, d in struct_fields(text, struct)]
        for m in members:
            assert m.is_cdf or m.ctype in structs or (struct, m.avm_name) in NOT_CDFS, m
        structs[struct] = [m for m in members if (struct, m.avm_name) not in NOT_CDFS]
    for struct, members in structs.items():
        names = [m.name for m in members]
        assert len(set(names)) == len(names), f"{struct}: names collide in lower case"
    decls = [f"static {C_TYPE.get(s, s)} v_{s};" for _, s, _ in STRUCTS]
    exprs = []
    for struct, members in structs.items():
        for m in members:
            for k in range(len(m.dims_text)):
                outer = f"v_{struct}.{m.avm_name}" + "[0]" * k
                exprs.append(f"sizeof({outer}) / sizeof({outer}[0])")
    values = iter(c_eval(avm, decls, exprs))
    for members in structs.values():
        for m in members:
            m.dims = [next(values) for _ in m.dims_text]
    return structs


def function_body(text: str, name: str) -> str:
    m = re.search(r"\b" + name + r"\s*\([^)]*\)\s*\{", text)
    assert m, name
    start = m.end() - 1
    body = text[start + 1:matching_brace(text, start) - 1]
    return re.sub(r"#if[^\n]*\n.*?#endif[^\n]*", "", body, flags=re.S)


STATEMENT = re.compile(
    r"""\s*(?:
      (?P<loop>for\s*\(\s*int\s+(?P<var>\w+)\s*=\s*0\s*;\s*(?P=var)\s*<\s*(?P<bound>[^;]+?)\s*;
               \s*(?P=var)\s*\+\+\s*\)\s*\{)
    | (?P<reduced>if\s*\(\s*seq_params->reduced_tx_part_set\s*\)\s*\{)
    | (?P<close>\})
    | av2_copy\s*\(\s*(?P<copy_dst>[^,]+?)\s*,\s*(?P<copy_src>[^)]+?)\s*\)\s*;
    | (?P<assign_dst>cm->fc->\w+)\s*=\s*(?P<assign_src>\w+)\s*;
    | (?P<ignored>\(void\)\s*seq_params\s*;
        | const\s+int\s+index\s*=\s*get_q_ctx\(\s*cm->quant_params\.base_qindex\s*\)\s*;)
    )""",
    re.X,
)


def parse_init_copies(avm: pathlib.Path, names: set[str]) -> tuple[list[Copy], list[str]]:
    """The copies the AVM init functions make, with loop variables still in the indices, and
    the loop bounds to evaluate."""
    copies: list[Copy] = []
    for source, function, ours in INIT_FUNCTIONS:
        body = function_body(strip_comments((avm / source).read_text(encoding="utf-8")), function)
        pos = 0
        scopes: list[tuple[str, str]] = []  # ("loop", "var=bound") or ("reduced", "")
        while body[pos:].strip():
            m = STATEMENT.match(body, pos)
            assert m, f"{function}: cannot parse {body[pos:pos + 60]!r}"
            pos = m.end()
            if m["loop"]:
                scopes.append(("loop", f"{m['var']}={m['bound']}"))
            elif m["reduced"]:
                scopes.append(("reduced", ""))
            elif m["close"]:
                scopes.pop()
            elif m["ignored"]:
                continue
            else:
                dst = m["copy_dst"] or m["assign_dst"]
                src = m["copy_src"] or m["assign_src"]
                dm = re.fullmatch(r"(?:cm->)?fc->([\w.]+)((?:\[\w+\])*)", dst)
                sm = re.fullmatch(r"(\w+)((?:\[\w+\])*)", src)
                assert dm and sm, (dst, src)
                table = sm[1] if sm[1] == "default_nmv_context" else snake_name(sm[1])
                assert table in names or table == "default_nmv_context", table
                copies.append(
                    Copy(
                        ours,
                        dm[1].split("."),
                        re.findall(r"\[(\w+)\]", dm[2]),
                        table,
                        re.findall(r"\[(\w+)\]", sm[2]),
                        any(kind == "reduced" for kind, _ in scopes),
                        [v for kind, v in scopes if kind == "loop"],
                    )
                )
        assert not scopes, function
    bounds = sorted({v.split("=", 1)[1] for c in copies for v in c.loops})
    return copies, bounds


def resolve(structs: dict[str, list[Member]], path: list[str]) -> tuple[str, Member]:
    struct = "FRAME_CONTEXT"
    for i, name in enumerate(path):
        member = next(m for m in structs[struct] if m.avm_name == name)
        if i + 1 < len(path):
            assert not member.is_cdf and not member.dims, path
            struct = member.ctype
    return struct, member


def flat_range(dims: list[int], idx: list[int]) -> range:
    """The slots of `dims` (slot dimension excluded) under the leading indices `idx`."""
    size = 1
    for d in dims:
        size *= d
    start = 0
    for i, d in zip(idx, dims):
        assert 0 <= i < d
        size //= d
        start += i * size
    return range(start, start + size)


def resolve_copies(
    avm: pathlib.Path, structs: dict[str, list[Member]], tables: dict[str, Table]
) -> list[Copy]:
    """Drops loop variables that run over a whole dimension, and checks every index."""
    names = set(tables)
    copies, bounds = parse_init_copies(avm, names)
    bound_value = dict(zip(bounds, c_eval(avm, [], bounds)))
    for c in copies:
        loops = {v.split("=", 1)[0]: bound_value[v.split("=", 1)[1]] for v in c.loops}
        _, member = resolve(structs, c.dst)
        for var, bound in loops.items():
            # `for (v = 0; v < n; v++) av2_copy(x[v], y[v])` over all of x is `x = y`.
            assert c.dst_idx[-1] == var and c.src_idx[-1] == var, c
            assert member.dims[len(c.dst_idx) - 1] == bound, (c, bound)
            c.dst_idx.pop()
            c.src_idx.pop()
        c.dst_idx = [int(i) for i in c.dst_idx]
        c.src_idx = ["q" if i == "index" else int(i) for i in c.src_idx]
        assert "q" not in c.src_idx[1:], c
        assert ("q" in c.src_idx) == (c.function == "init_coeff_cdfs"), c
        assert len(c.dst_idx) <= len(member.dims), c
    return copies


def check_coverage(
    structs: dict[str, list[Member]], copies: list[Copy], tables: dict[str, Table]
) -> None:
    """Every FRAME_CONTEXT member is written in full, and every default table is read."""
    written: dict[str, set[int]] = {}
    for c in copies:
        if c.reduced:
            continue
        _, member = resolve(structs, c.dst)
        dims = member.dims[:-1] if member.is_cdf else member.dims
        key = ".".join(c.dst)
        written.setdefault(key, set()).update(flat_range(dims, c.dst_idx))
    for m in structs["FRAME_CONTEXT"]:
        if written.get(m.avm_name) == set(range(m.slots)):
            continue
        # A struct member may be written member by member (`seg`).
        assert not m.is_cdf and not m.dims, f"{m.avm_name} is not initialised in full"
        for inner in structs[m.ctype]:
            key = f"{m.avm_name}.{inner.avm_name}"
            assert written.get(key) == set(range(inner.slots)), f"{key} is not initialised in full"
    used = {c.src for c in copies}
    nmv = {n for n in tables if n.startswith("nmv_context_")}
    assert used | nmv == set(tables) | {"default_nmv_context"}, set(tables) - used - nmv


def table_alphabets(t: Table, meta: list[int], idx: list[object]) -> list[int]:
    """Alphabet sizes of the slots `t[idx...]`; a q index must not change them."""
    dims = t.dims[:-1]
    if idx and idx[0] == "q":
        per_q = [[meta[s] for s in flat_range(dims, [q, *idx[1:]])] for q in range(dims[0])]
        assert all(a == per_q[0] for a in per_q), f"{t.name}: alphabets depend on q"
        return per_q[0]
    return [meta[s] for s in flat_range(dims, idx)]


def member_alphabets(
    structs: dict[str, list[Member]],
    copies: list[Copy],
    tables: dict[str, Table],
    meta: dict[str, list[int]],
) -> dict[tuple[str, str], list[int]]:
    """(struct, member) -> the alphabet size of each CDF slot after default initialisation."""
    alphabets: dict[tuple[str, str], list[int]] = {}
    for c in copies:
        if c.src == "default_nmv_context":
            continue
        struct, member = resolve(structs, c.dst)
        slots = alphabets.setdefault((struct, member.avm_name), [-1] * member.slots)
        src = table_alphabets(tables[c.src], meta[c.src], c.src_idx)
        dst = flat_range(member.dims[:-1], c.dst_idx)
        assert len(src) == len(dst), c
        for s, a in zip(dst, src):
            assert not c.reduced or slots[s] == a, f"{c}: reduced table changes alphabets"
            slots[s] = a
    for t in tables.values():
        if not t.name.startswith("nmv_context_"):
            continue
        if t.split:
            cname = t.split[0].rsplit(".", 1)[1]
            per = [table_alphabets(t, meta[t.name], [k]) for k in range(len(t.split))]
            assert all(p == per[0] for p in per), t.name
            alphabets[("nmv_component", cname)] = per[0]
        else:
            alphabets[("nmv_context", t.avm_name.split(".", 1)[1])] = meta[t.name]
    for struct, members in structs.items():
        for m in members:
            if m.is_cdf:
                a = alphabets[(struct, m.avm_name)]
                assert len(a) == m.slots and -1 not in a, (struct, m.avm_name)
    return alphabets


def cpp_member_type(m: Member, cpp_names: dict[str, str]) -> str:
    if m.is_cdf:
        ty = f"Cdf<{m.dims[-1] - 4}>"
        dims = m.dims[:-1]
    else:
        ty = cpp_names[m.ctype]
        dims = m.dims
    for d in reversed(dims):
        ty = f"std::array<{ty}, {d}>"
    return ty


def padded_note(m: Member, alphabets: list[int]) -> str:
    declared = m.dims[-1] - 4
    short = sorted({n for n in alphabets if n != declared})
    if not short:
        return ""
    sizes = [str(n) for n in short if n != 0]
    sizes = ", ".join(sizes[:-1]) + " or " + sizes[-1] if len(sizes) > 1 else sizes[0]
    none = "; some hold none" if 0 in short else ""
    return f"    // Some slots hold a CDF of {sizes} symbols, laid out as CDF_SIZE(n){none}.\n"


def emit_fc_header(structs, alphabets, cpp_names) -> str:
    out = [FC_LICENSE, FC_DERIVED, GENERATED, "\n#pragma once\n\n"]
    out.append('#include "Entropy/cdf.hpp"\n#include "Globals/contracts.hpp"\n\n')
    out.append("#include <array>\n#include <cstddef>\n#include <span>\n\nnamespace nyav2 {\n\n")
    for _, struct, cpp in STRUCTS:
        out.append(f"// AVM: {struct}. Members keep AVM's names (lower case), order and layout.\n")
        if struct == "FRAME_CONTEXT":
            out.append(FC_STRUCT_COMMENT)
        out.append(f"struct {cpp} {{\n")
        for m in structs[struct]:
            dims = "".join(f"[{d}]" for d in m.dims_text)
            out.append(f"    // {m.avm_name}{dims}\n")
            if m.is_cdf:
                out.append(padded_note(m, alphabets[(struct, m.avm_name)]))
            out.append(f"    {cpp_member_type(m, cpp_names)} {m.name};\n")
        out.append("};\n\n")
    out.append(FC_API)
    out.append("} // namespace nyav2\n")
    return "".join(out)


FC_STRUCT_COMMENT = """\
// Every adaptive CDF of a frame. AVM's `int initialized` is not ported. Copying the struct is
// av2_setup_frame_contexts and the spec's save_cdfs / load_cdfs.
"""

FC_API = """\
// Largest base_q_idx (MAXQ, reached at 12 bits).
inline constexpr int max_base_qindex = 351;

// AV2 spec 6.17.2, init_coeff_cdfs: which of the TOKEN_CDF_Q_CTXS default coefficient tables a
// frame with this base_q_idx starts from.
[[nodiscard]] constexpr int coeff_cdf_q_ctx(int const base_qindex)
    NY_PRE(base_qindex >= 0 && base_qindex <= max_base_qindex) {
    if (base_qindex <= 90) {
        return 0;
    }
    if (base_qindex <= 140) {
        return 1;
    }
    if (base_qindex <= 190) {
        return 2;
    }
    return 3;
}

// AV2 spec 6.17.2, init_coeff_cdfs (AVM av2_default_coef_probs): the CDFs coeffs() uses.
void init_coeff_cdfs(FrameContext& fc, int base_qindex)
    NY_PRE(base_qindex >= 0 && base_qindex <= max_base_qindex);

// AV2 spec 6.17.2, init_non_coeff_cdfs (AVM init_mode_probs and av2_init_mv_probs): every other
// CDF. `reduced_tx_part_set` is the sequence header flag.
void init_non_coeff_cdfs(FrameContext& fc, bool reduced_tx_part_set);

// Both of the above (AVM av2_set_default_frame_contexts without the copy to
// default_frame_context).
void init_default(FrameContext& fc, int base_qindex, bool reduced_tx_part_set)
    NY_PRE(base_qindex >= 0 && base_qindex <= max_base_qindex);

// AV2 spec 7.5 (AVM av2_reset_cdf_symbol_counters): the symbol count of every CDF becomes
// (3 * count) >> 2.
void reset_symbol_counters(FrameContext& fc);

// AV2 spec 6.17.2 blend_cdfs (AVM av2_avg_cdf_symbols with AVG_CDF_WEIGHT_PRIMARY 7 and
// AVG_CDF_WEIGHT_NON_PRIMARY 1): every probability and symbol count of `fc` becomes
// (7 * own + saved + 4) >> 3. The adaptation rates stay.
void blend_cdfs(FrameContext& fc, FrameContext const& saved);

// AV2 spec 8.2.4 avg_cdf for the tiles of `tiles` (AVM av2_shift_cdf_symbols and
// av2_cumulative_avg_cdf_symbols): `fc` becomes the sum of each tile's probabilities and symbol
// counts shifted right by tiles_log2, with the first tile's adaptation rates. `tiles` holds
// 1 << tiles_log2 contexts.
void average_tile_cdfs(FrameContext& fc, std::span<FrameContext const> tiles, int tiles_log2)
    NY_PRE(tiles_log2 >= 0 && tiles_log2 <= 3) NY_PRE(tiles.size() == (size_t{1} << tiles_log2));

"""

FC_SOURCE_HEAD = """\
namespace nyav2 {

namespace {

// The CDF visitor: `f(nsymbs, cdf, others...)` for every CDF of a member and the CDFs at the
// same place in the same member of other contexts, in memory order. `cdf` spans the CDF's slots
// (see `Entropy/cdf.hpp`), `nsymbs` is its alphabet size.
{struct_declarations}
template<class F, size_t M, class... Others>
void visit_cdfs(F& f, std::array<CdfProb, M>& cdf, Others&... others) {
    f(M - 4, std::span<CdfProb>(cdf), std::span<CdfProb const>(others)...);
}

template<class F, class T, size_t K, class... Others>
void visit_cdfs(F& f, std::array<T, K>& cdfs, Others&... others) {
    for (size_t k = 0; k < K; ++k) {
        visit_cdfs(f, cdfs[k], others[k]...);
    }
}

// A CDF array with narrower CDFs in some slots: `alphabets` gives each slot's alphabet size in
// memory order, 0 for a slot that holds no CDF.
template<class F, size_t M, class... Others>
void visit_next(
    F& f,
    std::span<uint8_t const>& alphabets,
    std::array<CdfProb, M>& cdf,
    Others&... others
) {
    if (alphabets.front() != 0) {
        NY_ASSERT(cdf_size(alphabets.front()) <= M);
        f(size_t{alphabets.front()}, std::span<CdfProb>(cdf), std::span<CdfProb const>(others)...);
    }
    alphabets = alphabets.subspan(1);
}

template<class F, class T, size_t K, class... Others>
void visit_next(
    F& f,
    std::span<uint8_t const>& alphabets,
    std::array<T, K>& cdfs,
    Others&... others
) {
    for (size_t k = 0; k < K; ++k) {
        visit_next(f, alphabets, cdfs[k], others[k]...);
    }
}

template<class F, size_t S, class T, size_t K, class... Others>
void visit_mixed(
    F& f,
    std::array<uint8_t, S> const& alphabets,
    std::array<T, K>& cdfs,
    Others&... others
) {
    std::span<uint8_t const> rest = alphabets;
    visit_next(f, rest, cdfs, others...);
    NY_ASSERT(rest.empty());
}

"""


FC_SOURCE_FUNCTIONS = """\
// AV2 spec 7.5. Each CDF's alphabet size is the one its default table gives it.
void reset_symbol_counters(FrameContext& fc) {
    auto reduce = [](size_t nsymbs, std::span<CdfProb> cdf) {
        cdf[nsymbs] = static_cast<CdfProb>((3U * cdf[nsymbs]) >> 2U);
    };
    visit_cdfs(reduce, fc);
}

// The probabilities of a CDF and its symbol count are slots 0 to nsymbs, all mixed the same way
// (AVM avg_cdf_symbol); the inverted form mixes like the spec's.
void blend_cdfs(FrameContext& fc, FrameContext const& saved) {
    auto blend = [](size_t nsymbs, std::span<CdfProb> cdf, std::span<CdfProb const> other) {
        for (size_t i = 0; i <= nsymbs; ++i) {
            cdf[i] = static_cast<CdfProb>(((7U * cdf[i]) + other[i] + 4U) >> 3U);
        }
    };
    visit_cdfs(blend, fc, saved);
}

void average_tile_cdfs(
    FrameContext& fc,
    std::span<FrameContext const> const tiles,
    int const tiles_log2
) {
    auto const shift = static_cast<unsigned>(tiles_log2);
    auto first = [shift](size_t nsymbs, std::span<CdfProb> cdf, std::span<CdfProb const> tile) {
        for (size_t i = 0; i < cdf.size(); ++i) {
            cdf[i] = static_cast<CdfProb>(i <= nsymbs ? tile[i] >> shift : tile[i]);
        }
    };
    visit_cdfs(first, fc, tiles.front());
    auto add = [shift](size_t nsymbs, std::span<CdfProb> cdf, std::span<CdfProb const> tile) {
        for (size_t i = 0; i <= nsymbs; ++i) {
            cdf[i] = static_cast<CdfProb>(cdf[i] + (tile[i] >> shift));
        }
    };
    for (FrameContext const& tile : tiles.subspan(1)) {
        visit_cdfs(add, fc, tile);
    }
}

"""

FC_SOURCE_TAIL = """\
void init_default(FrameContext& fc, int const base_qindex, bool const reduced_tx_part_set) {
    init_coeff_cdfs(fc, base_qindex);
    init_non_coeff_cdfs(fc, reduced_tx_part_set);
}

} // namespace nyav2
"""


def cpp_index(idx: list[object]) -> str:
    return "".join(f"[{i}]" for i in idx)


def emit_fc_source(structs, copies, tables, alphabets, cpp_names) -> str:
    out = [FC_LICENSE, FC_DERIVED, GENERATED, '\n#include "Entropy/frame_context.hpp"\n\n']
    out.append('#include "Entropy/cdf.hpp"\n#include "Entropy/default_cdfs.hpp"\n')
    out.append('#include "Globals/contracts.hpp"\n\n')
    out.append("#include <array>\n#include <cstddef>\n#include <cstdint>\n#include <span>\n\n")
    declarations = "".join(
        f"template<class F, class... Others>\nvoid visit_cdfs(F& f, {cpp}& {'fc' if struct == 'FRAME_CONTEXT' else 's'}, Others&... others);\n"
        for _, struct, cpp in STRUCTS
    )
    out.append(FC_SOURCE_HEAD.replace("{struct_declarations}", declarations))
    # The visitor, one function per struct; the alphabet lists of padded members first.
    for _, struct, cpp in STRUCTS:
        var = "fc" if struct == "FRAME_CONTEXT" else "s"
        body = []
        for m in structs[struct]:
            if not m.is_cdf:
                body.append(f"    visit_cdfs(f, {var}.{m.name}, others.{m.name}...);")
                continue
            slots = alphabets[(struct, m.avm_name)]
            if all(a == m.dims[-1] - 4 for a in slots):
                body.append(f"    visit_cdfs(f, {var}.{m.name}, others.{m.name}...);")
                continue
            name = f"{struct.lower()}_{m.name}_alphabets"
            values = "".join(f"{a}," for a in slots)
            out.append(f"constexpr std::array<uint8_t, {len(slots)}> {name}{{{values}}};\n\n")
            body.append(f"    visit_mixed(f, {name}, {var}.{m.name}, others.{m.name}...);")
        out.append(
            f"template<class F, class... Others>\nvoid visit_cdfs(F& f, {cpp}& {var}, Others&... others) {{\n"
            + "\n".join(body)
            + "\n}\n\n"
        )
    # default_nmv_context, assembled from the per-field tables.
    out.append("NmvContext default_nmv_context() {\n    NmvContext nmv{};\n")
    for t in tables.values():
        if not t.name.startswith("nmv_context_"):
            continue
        if t.split:
            for k, ref in enumerate(t.split):
                path = ref.removeprefix("default_nmv_context.")
                out.append(f"    nmv.{path} = {t.name}[{k}];\n")
        else:
            out.append(f"    nmv.{t.avm_name.removeprefix('default_nmv_context.')} = {t.name};\n")
    out.append("    return nmv;\n}\n\n} // namespace\n\n")
    out.append(
        "// AV2 spec 6.17.2, init_coeff_cdfs and init_non_coeff_cdfs: one assignment per av2_copy in\n"
        "// AVM's av2_default_coef_probs, init_mode_probs and av2_init_mv_probs, in their order.\n"
    )
    # The init functions, one statement per AVM copy.
    for function in ("init_coeff_cdfs", "init_non_coeff_cdfs"):
        if function == "init_coeff_cdfs":
            out.append("void init_coeff_cdfs(FrameContext& fc, int const base_qindex) {\n")
            out.append("    auto const q = static_cast<size_t>(coeff_cdf_q_ctx(base_qindex));\n")
        else:
            out.append(
                "void init_non_coeff_cdfs(FrameContext& fc, bool const reduced_tx_part_set) {\n"
            )
        for c in copies:
            if c.function != function:
                continue
            dst = "fc." + ".".join(p.lower() for p in c.dst) + cpp_index(c.dst_idx)
            src = c.src + ("()" if c.src == "default_nmv_context" else "") + cpp_index(c.src_idx)
            if c.reduced:
                out.append(f"    if (reduced_tx_part_set) {{\n        {dst} = {src};\n    }}\n")
            else:
                out.append(f"    {dst} = {src};\n")
        out.append("}\n\n")
    out.append(FC_SOURCE_FUNCTIONS)
    out.append(FC_SOURCE_TAIL)
    return "".join(out)


FC_ORACLE_TEMPLATE = """\
{generated}
#include "Entropy/cdf.hpp"
#include "Entropy/frame_context.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <print>
#include <random>
#include <regex>
#include <string>
#include <vector>

extern "C" {{
#include "av2/common/av2_common_int.h"
#include "av2/common/entropy.h"
#include "av2/common/entropymode.h"
}}

namespace {{

using nyav2::CdfProb;
using nyav2::FrameContext;

// Same members at the same offsets: a FrameContext and a FRAME_CONTEXT hold the same bytes.
{layout}

// The number of members FRAME_CONTEXT declares, read from the header.
size_t avm_frame_context_members() {{
    std::ifstream file(std::string(NY_AVM_DIR) + "/av2/common/entropymode.h");
    CHECK(file.good());
    std::string const text{{std::istreambuf_iterator<char>(file), {{}}}};
    std::regex const body(R"(typedef\\s+struct\\s+frame_contexts\\s*\\{{([^}}]*)\\}}\\s*FRAME_CONTEXT\\s*;)");
    std::smatch match;
    if (!std::regex_search(text, match, body)) {{
        return 0;
    }}
    std::regex const comment(R"(/\\*[\\s\\S]*?\\*/|//[^\\n]*)");
    std::string const decls = std::regex_replace(match[1].str(), comment, "");
    return static_cast<size_t>(std::ranges::count(decls, ';'));
}}

// FRAME_CONTEXT is the CDFs, then `int initialized`. A member added anywhere changes the count;
// the sizes catch a changed member type.
void check_layout() {{
    size_t const cdf_bytes = (sizeof(FrameContext) + alignof(int) - 1) / alignof(int) * alignof(int);
    bool const same = avm_frame_context_members() == {members}
                      && offsetof(FRAME_CONTEXT, initialized) == cdf_bytes
                      && sizeof(FRAME_CONTEXT) == cdf_bytes + sizeof(int);
    if (!same) {{
        std::println(stderr, "FRAME_CONTEXT changed; rerun tools/gen_default_cdfs.py");
    }}
    CHECK(same);
}}

template<class Ours, class Ref>
void check_member(std::string const& what, char const* name, Ours const& ours, Ref const& ref) {{
    static_assert(sizeof(Ours) == sizeof(Ref));
    std::array<CdfProb, sizeof(Ours) / sizeof(CdfProb)> a{{}};
    std::array<CdfProb, sizeof(Ours) / sizeof(CdfProb)> b{{}};
    std::memcpy(a.data(), &ours, sizeof(Ours));
    std::memcpy(b.data(), &ref, sizeof(Ref));
    auto const [ia, ib] = std::ranges::mismatch(a, b);
    if (ia != a.end()) {{
        std::println(
            stderr,
            "{{}}: {{}} slot {{}} is {{}}, AVM has {{}}",
            what,
            name,
            std::distance(a.begin(), ia),
            *ia,
            *ib
        );
    }}
    CHECK(ia == a.end());
}}

// Every CDF of every member.
void check_context(std::string const& what, FrameContext const& ours, FRAME_CONTEXT const& ref) {{
{compares}
}}

// Random values in every slot that holds a CDF (is not all zero), so that a reset touching the
// wrong slot, or missing one, shows.
template<size_t M>
void fill_live(std::array<CdfProb, M>& cdf, std::mt19937& rng) {{
    if (std::ranges::any_of(cdf, [](CdfProb const v) {{ return v != 0; }})) {{
        for (CdfProb& v : cdf) {{
            v = static_cast<CdfProb>(rng());
        }}
    }}
}}

template<class T, size_t K>
void fill_live(std::array<T, K>& cdfs, std::mt19937& rng) {{
    for (T& cdf : cdfs) {{
        fill_live(cdf, rng);
    }}
}}

void fill_live(FrameContext& fc, std::mt19937& rng) {{
{fills}
}}

struct FreeDeleter {{
    void operator()(void* p) const {{
        std::free(p);
    }}
}};

template<class T>
std::unique_ptr<T, FreeDeleter> zeroed() {{
    return std::unique_ptr<T, FreeDeleter>(static_cast<T*>(std::calloc(1, sizeof(T))));
}}

// A zeroed AV2_COMMON with only what av2_set_default_frame_contexts reads.
struct Avm {{
    std::unique_ptr<AV2_COMMON, FreeDeleter> cm = zeroed<AV2_COMMON>();
    std::unique_ptr<FRAME_CONTEXT, FreeDeleter> fc = zeroed<FRAME_CONTEXT>();
    std::unique_ptr<FRAME_CONTEXT, FreeDeleter> saved = zeroed<FRAME_CONTEXT>();

    void init(int const base_qindex, bool const reduced_tx_part_set) {{
        std::memset(cm.get(), 0, sizeof(AV2_COMMON));
        std::memset(fc.get(), 0, sizeof(FRAME_CONTEXT));
        std::memset(saved.get(), 0, sizeof(FRAME_CONTEXT));
        cm->fc = fc.get();
        cm->default_frame_context = saved.get();
        cm->quant_params.base_qindex = base_qindex;
        cm->seq_params.reduced_tx_part_set = reduced_tx_part_set ? 1 : 0;
        av2_set_default_frame_contexts(cm.get());
    }}
}};

// Every q context, its edges, and both partition sets. Ours starts from garbage, AVM from zero,
// so a member either side leaves unwritten shows.
void check_init(Avm& avm) {{
    for (int const q : {{0, 1, 90, 91, 140, 141, 190, 191, 255, 303, nyav2::max_base_qindex}}) {{
        for (bool const reduced : {{false, true}}) {{
            avm.init(q, reduced);
            CHECK(avm.fc->initialized == 1);
            std::string const what = std::format("q {{}} reduced {{}}", q, reduced);
            auto ours = std::make_unique<FrameContext>();
            std::memset(ours.get(), 0xa5, sizeof(FrameContext));
            nyav2::init_default(*ours, q, reduced);
            check_context(what, *ours, *avm.fc);
            check_context(what + " (default_frame_context)", *ours, *avm.saved);
            // The spec's two halves write disjoint members.
            auto split = std::make_unique<FrameContext>();
            std::memset(split.get(), 0x5a, sizeof(FrameContext));
            nyav2::init_non_coeff_cdfs(*split, reduced);
            nyav2::init_coeff_cdfs(*split, q);
            check_context(what + " (non-coeff, then coeff)", *split, *avm.fc);
            CHECK(nyav2::coeff_cdf_q_ctx(q) == (q <= 90 ? 0 : q <= 140 ? 1 : q <= 190 ? 2 : 3));
        }}
    }}
}}

void check_reset(Avm& avm) {{
    std::mt19937 rng(21);
    auto ours = std::make_unique<FrameContext>();
    // Every live slot random, counters included.
    for (int round = 0; round < 8; ++round) {{
        int const q = round * 47;
        bool const reduced = (round & 1) != 0;
        avm.init(q, reduced);
        nyav2::init_default(*ours, q, reduced);
        fill_live(*ours, rng);
        std::memcpy(avm.fc.get(), ours.get(), sizeof(FrameContext));
        av2_reset_cdf_symbol_counters(avm.fc.get());
        nyav2::reset_symbol_counters(*ours);
        check_context(std::format("reset round {{}}", round), *ours, *avm.fc);
    }}
    // Adapted the way coding adapts them, including narrow CDFs in wide slots.
    avm.init(100, false);
    nyav2::init_default(*ours, 100, false);
    for (int i = 0; i < 40; ++i) {{
        nyav2::update_cdf(ours->txb_skip_cdf[0][1][3], static_cast<int>(rng() % 2), 2);
        nyav2::update_cdf(ours->palette_y_color_index_cdf[3][2], static_cast<int>(rng() % 5), 5);
        nyav2::update_cdf(ours->cdef_cdf[2], static_cast<int>(rng() % 4), 4);
        nyav2::update_cdf(ours->intra_ext_tx_cdf[1][2], static_cast<int>(rng() % 7), 7);
        nyav2::update_cdf(ours->seg.tree_cdf, static_cast<int>(rng() % 8), 8);
        if (i < 9) {{
            nyav2::update_cdf(
                ours->nmvc.joint_shell_class_cdf_0[0],
                static_cast<int>(rng() % 5),
                5
            );
        }}
    }}
    std::memcpy(avm.fc.get(), ours.get(), sizeof(FrameContext));
    av2_reset_cdf_symbol_counters(avm.fc.get());
    nyav2::reset_symbol_counters(*ours);
    check_context("reset after update_cdf", *ours, *avm.fc);
}}

}} // namespace

// Random probabilities and counts below CDF_PROB_TOP in every live slot, so that a mix
// touching the wrong slot, or missing one, shows; AVM asserts each mixed value stays below it.
void fill_mixable(FrameContext& fc, std::mt19937& rng) {{
    fill_live(fc, rng);
    std::array<CdfProb, sizeof(FrameContext) / sizeof(CdfProb)> slots{{}};
    std::memcpy(slots.data(), &fc, sizeof(FrameContext));
    for (CdfProb& v : slots) {{
        v = static_cast<CdfProb>(v & 0x7fffU);
    }}
    std::memcpy(&fc, slots.data(), sizeof(FrameContext));
}}

// The primary and secondary blend of AVM's decoder (avg_primary_secondary_references).
void check_blend(Avm& avm) {{
    std::mt19937 rng(22);
    auto ours = std::make_unique<FrameContext>();
    auto saved = std::make_unique<FrameContext>();
    auto avm_saved = zeroed<FRAME_CONTEXT>();
    for (int round = 0; round < 4; ++round) {{
        avm.init(60 * round, false);
        nyav2::init_default(*ours, 60 * round, false);
        nyav2::init_default(*saved, 300 - (60 * round), false);
        fill_mixable(*ours, rng);
        fill_mixable(*saved, rng);
        std::memcpy(avm.fc.get(), ours.get(), sizeof(FrameContext));
        std::memcpy(avm_saved.get(), saved.get(), sizeof(FrameContext));
        av2_avg_cdf_symbols(avm.fc.get(), avm_saved.get(), 7, 1);
        nyav2::blend_cdfs(*ours, *saved);
        check_context(std::format("blend round {{}}", round), *ours, *avm.fc);
    }}
}}

// The tile average of AVM's decoder (decoder_avg_tiles_cdfs).
void check_tile_average(Avm& avm) {{
    std::mt19937 rng(23);
    for (int const log2 : {{0, 1, 2, 3}}) {{
        size_t const count = size_t{{1}} << static_cast<unsigned>(log2);
        std::vector<FrameContext> tiles(count);
        std::vector<std::unique_ptr<FRAME_CONTEXT, FreeDeleter>> avm_tiles;
        for (FrameContext& tile : tiles) {{
            nyav2::init_default(tile, static_cast<int>(rng() % 256), false);
            fill_mixable(tile, rng);
            avm_tiles.push_back(zeroed<FRAME_CONTEXT>());
            std::memcpy(avm_tiles.back().get(), &tile, sizeof(FrameContext));
        }}
        avm.init(100, false);
        std::memcpy(avm.fc.get(), avm_tiles.front().get(), sizeof(FrameContext));
        av2_shift_cdf_symbols(avm.fc.get(), static_cast<unsigned>(log2));
        for (size_t i = 1; i < count; ++i) {{
            av2_cumulative_avg_cdf_symbols(avm.fc.get(), avm_tiles[i].get(), static_cast<unsigned>(log2));
        }}
        auto ours = std::make_unique<FrameContext>();
        nyav2::average_tile_cdfs(*ours, tiles, log2);
        check_context(std::format("tile average of {{}}", count), *ours, *avm.fc);
    }}
}}

int main() {{
    check_layout();
    Avm avm;
    check_init(avm);
    check_reset(avm);
    check_blend(avm);
    check_tile_average(avm);
    return check_result();
}}
"""


def leaves(structs, struct: str, ours: str, ref: str):
    """(our path, AVM path) of every CDF member under `struct`, inner structs expanded."""
    for m in structs[struct]:
        o, r = f"{ours}{m.name}", f"{ref}{m.avm_name}"
        if m.is_cdf:
            yield o, r
        elif m.dims:
            for k in range(m.dims[0]):
                yield from leaves(structs, m.ctype, f"{o}[{k}].", f"{r}[{k}].")
        else:
            yield from leaves(structs, m.ctype, f"{o}.", f"{r}.")


def emit_fc_oracle(structs: dict[str, list[Member]]) -> str:
    layout = []
    for _, struct, cpp in STRUCTS:
        c_type = C_TYPE.get(struct, struct)
        if struct != "FRAME_CONTEXT":  # whose `initialized` we leave out; see check_layout
            layout.append(f"static_assert(sizeof(nyav2::{cpp}) == sizeof({c_type}));")
        for m in structs[struct]:
            layout.append(
                f"static_assert(offsetof(nyav2::{cpp}, {m.name}) =="
                f" offsetof({c_type}, {m.avm_name}));"
            )
    compares = [
        f'    check_member(what, "{r}", ours.{o}, ref.{r});'
        for o, r in leaves(structs, "FRAME_CONTEXT", "", "")
    ]
    fills = [f"    fill_live(fc.{o}, rng);" for o, _ in leaves(structs, "FRAME_CONTEXT", "", "")]
    return FC_ORACLE_TEMPLATE.format(
        generated=GENERATED,
        layout="\n".join(layout),
        compares="\n".join(compares),
        fills="\n".join(fills),
        members=len(structs["FRAME_CONTEXT"]) + len(NOT_CDFS),
    )


def frame_context_outputs(
    avm: pathlib.Path, tables: list[Table], meta: dict[str, list[int]]
) -> dict[pathlib.Path, str]:
    structs = read_structs(avm)
    by_name = {t.name: t for t in tables}
    copies = resolve_copies(avm, structs, by_name)
    check_coverage(structs, copies, by_name)
    alphabets = member_alphabets(structs, copies, by_name, meta)
    cpp_names = {struct: cpp for _, struct, cpp in STRUCTS}
    return {
        ROOT / "Source/Lib/Entropy/frame_context.hpp": emit_fc_header(
            structs, alphabets, cpp_names
        ),
        ROOT / "Source/Lib/Entropy/frame_context.cpp": emit_fc_source(
            structs, copies, by_name, alphabets, cpp_names
        ),
        ROOT / "test/Entropy/frame_context_oracle.cpp": emit_fc_oracle(structs),
    }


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
        **frame_context_outputs(avm, tables, meta),
    }
    for path, text in outputs.items():
        path.write_text(text, encoding="utf-8")
    subprocess.run(["clang-format", "-i", *map(str, outputs)], check=True)
    cdfs = sum(len(meta[t.name]) for t in tables)
    print(f"{len(tables)} tables, {cdfs} CDF slots", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
