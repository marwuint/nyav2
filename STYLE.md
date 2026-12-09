# Style

These rules are enforced by `.clang-format`, `.clang-tidy`, and `-Werror`; `lint` must pass.

## Language and formatting

- Target C++26 (`-std=c++26`) on GCC 17 only, with exceptions and RTTI disabled.
- **Merge-friendly wrapping:** when a call or declaration does not fit on one line, place every argument on its own line and `)` on its own line. Format braced lists and enums one item per line with a trailing comma, write one declaration per line, and put braces on every `if`/loop.
- Sort and group includes (own, project, third-party, standard), and use `#pragma once`.
- Use C and asm only for measured hot paths, behind `extern "C"` headers.

## Naming, types, and contracts

- Everything lives in `namespace nyav2`. Functions, variables, and namespaces use `lower_case`, types and enumerators use `CamelCase`, and private members end with `_`.
- Use `NY_PRE`/`NY_POST`/`NY_ASSERT` (`Globals/contracts.hpp`) on public functions. Parse and validate at boundaries; trust types inside.
- Prefer `std::span`, strong types for units, `constexpr` tables, and `const` by default.
- Samples are `Sample` (16 bits) at every bit depth; pixel kernels take `PlaneView` or `ConstPlaneView` (`Common/sample.hpp`).

## Dependencies, provenance, and checks

- Modules may include only the modules `LAYERS` in `tools/lint.py` allows.
- Ported files keep the upstream copyright line, its SPDX identifier and a `Derived from` line (see `Docs/porting-guide.md`).
- The correctness oracle is AVM (`test/oracle`) and the AVM decoder, not other encoders.
- Sanitizer and coverage builds are documented in `Docs/verification.md`.

## Kernels

A kernel is a function the dispatch table (`Kernel/kernel_table.hpp`) can hold (see "Kernel dispatch" in `Docs/architecture.md`).

### Contracts, types, and memory

- Every kernel expresses its precondition as one named `constexpr` predicate (`hadamard_args_valid`, `forward_transform_args_valid`, `intra_predictor_args_valid`), and its contract is `NY_PRE(<predicate>(...))`. The scalar kernel, every SIMD variant, and the table entry share that predicate.
- A precondition is O(1) and checks only sizes, strides, and enum ranges. Checks that scan samples or coefficients belong in a test; document the data range in the header instead.
- Coefficients are `Coeff` (`Common/sample.hpp`), 32 bits wide, not `int`.
- A kernel reads only the samples of the views and edges it is given—never over-reading even when extra bytes are mapped—and never writes outside the output view. It assumes no alignment of any pointer or stride, so SIMD variants use unaligned loads and stores.
- Declare a scratch buffer that a kernel or hot loop writes before reading as `[[gnu::uninitialized]]` without `{}`, annotated with `NOLINT(cppcoreguidelines-pro-type-member-init)`; otherwise `-fhardened` zero-fills it on every call.

### SIMD variants

- SIMD variants must be fast at 8 and 10 bits. A variant that takes `BitDepth` may call the scalar kernel at 12 bits; one that does not (`sad`, `sse`) handles every depth, since samples are below 2^12. The scalar kernel stays correct at 12 bits.
- A variant of `name` for a level is `nyav2::<level>::name` (`avx2::sad`, `avx512::sad`, later `neon::sad`). Declare it in the scalar kernel's header under the same `NY_PRE` predicate and define it in a `<file>_<level>.cpp` added to the module's `nyav2_<level>_sources`. Put its helpers in an anonymous namespace, or in `Dsp/synonyms_avx2.hpp` or `Dsp/synonyms_avx512.hpp` when files share them.
- No other file may include an ISA header, test a target macro (`__x86_64__`, `__AVX2__`, `__aarch64__`), or use target flags or attributes; `tools/lint.py portability` checks this. A signature takes no vector type and assumes no vector width, since SVE2 and RVV know theirs only at run time.
- When SVT-AV1 has a routine (`Source/Lib/ASM_AVX2` and the other `ASM_*` directories there), port it alongside AVM's x86 code for what AV2 changes. Keep the upstream helpers, their names, their width-specialised paths, and their load, shuffle, and multiply order. Change only what AV2 or this codebase needs: filter taps, rounding, precision, bit depth, block sizes, no reads outside the views, the six-parameter limit, and casts (where the `xx_` and `yy_` shorthands of `Dsp/synonyms_avx2.hpp` take their place). The variant with the table's signature extracts pointers and strides from the views and calls the ported routine.
- A file with ported code starts with the upstream file's licence notice, then `// Derived from svt-av1: <path> (<functions>)`, and states what the port changed. A variant with no upstream counterpart says so in the same place.

### Registration and testing

- The level's table in `Kernel/kernel_table_<arch>.cpp` registers the variant with one line (`table.<entry> = <level>::<fn>;`), and the entry in `kernel_table_test`'s `entries` names the variant test; the test fails without one.
- Test each variant against the scalar kernel at every bit depth it handles, at every size it accepts, and with the extreme sample values of each bit depth, in guarded buffers (`test/Kernel/variant_check.hpp`).
