# Porting guide

This guide describes how to add a ported component. See [../STYLE.md](../STYLE.md) for coding conventions, [architecture.md](architecture.md) for the pipeline, kernels, and presets, and [avm-spec-divergences.md](avm-spec-divergences.md) for disagreements with AVM.

## Where the code comes from

| Source | Use it for | Do not use it for |
|---|---|---|
| `../av2-ref/avm` at `research-v15.0.0` | Normative tables, entropy, transforms, predictors, filters, and headers; the oracle is this checkout | Encoder search |
| `../av2-ref/svt-av1` | Encoder structure and SIMD where AV1 and AV2 do the same job | Anything a decoder must reproduce (it is AV1 and 8-bit-first) |
| `../av2-ref/avm-enc` | Encoder decisions on AV2 tools (`av2/encoder/speed_features.c`); it is `v1.0.0` plus 687 commits | Oracle tests (it changes shared code; the oracle stays `../av2-ref/avm`) |

The specification defines correctness, and AVM checks it. A normative kernel is complete when it follows the cited spec section and its oracle matches AVM; a stream is valid when `avmdec` decodes it and the reconstruction hashes match, with `dav2d` acting as a second decoder. Record any disagreements in `avm-spec-divergences.md`.

Samples are 16 bits wide (`Common/sample.hpp`). Generated tables are built by scripts in `tools/` and committed alongside them. Never insert a row into a generated id table: every subsequent id shifts, breaking alignment between CDF tables and the stream.

SVT-AV1 assumes AV1 motion units (1/8 pel, a shift of 3), a 128-sample superblock, a `QINDEX_RANGE` of 256, seven references, and eight slots, whereas AV2 superblocks are 64, 128, or 256. Verify each assumption against the spec before adapting an algorithm. Use runtime options rather than compile-time feature switches, give each configuration error its own message, and name references by display order instead of hard-coded slots.

## Layout

```
Source/API            Stable C API
Source/App            CLI and file IO (`nyav2app` and `nyav2enc`)
Source/Lib/<Module>   One directory per module, each with its own meson.build
test/<Module>         Tests for that module, each with its own meson.build
tools                 Lint driver and table generators
third_party/licenses  Upstream license texts
```

Add new source files to the module's `meson.build` (`nyav2_sources += files(...)`). A new module also requires an entry in the module list in `Source/Lib/meson.build` and a rule in `LAYERS` in `tools/lint.py`; `lint` rejects any include not permitted by that table.

## Spec first, AVM as the check

The AV2 specification v1.0.0 lives in `../av2-ref/av2-spec/`, while `research-v15.0.0` is the oracle checkout (`../av2-ref/avm-enc` is never the oracle).

- For normative code, read the spec section first and cite it on the function group (for example, `// AV2 spec 7.13.3`).
- Port the behaviour the spec describes and match AVM bit for bit.
- When AVM and the spec disagree, add a row to `Docs/avm-spec-divergences.md` recording what differs, where each version lives, which one the code follows, and why. Follow the spec unless `avmdec` would reject or mis-decode the stream; in that case follow AVM and mark the row `blocks-conformance`.
- Do not copy an out-of-bounds read, dead branch, or stale buffer; tighten the contract and document it.
- Encoder search and rate control are non-normative, and SVT-AV1 is the model for making them fast.

## Bit depths

AV2 v1.0.0 streams are 8 or 10 bits, with the 12-bit code reserved in the spec. `ConfigError::BitDepth` rejects 12-bit input, and sequence-header validation rejects `bit_depth_idc` greater than 1, though AVM retains 12-bit paths.

- Scalar kernels stay correct at 12 bits, and existing oracle tests still cover 12-bit inputs.
- New tests must cover 8 and 10 bits; a 12-bit-only disagreement does not block a merge.
- SIMD variants target 8 and 10 bits; a 12-bit call falls back to the scalar path when written that way (`STYLE.md`).

## Steps

1. Read the upstream function and the corresponding spec section (`../av2-ref/av2-spec/`).
2. Implement the C++ version in `Source/Lib/<Module>/<name>.{hpp,cpp}` under `namespace nyav2`:
   - Pixel kernels take `PlaneView` or `ConstPlaneView` alongside `BitDepth`.
   - Store tables as `constexpr std::array`, use `BlockSize` and `TxSize` for sizes, and keep view widths and heights as `int`.
   - Preserve exact arithmetic, including rounding and intermediate widths, because SIMD variants are tested against this scalar implementation.
   - Express preconditions with `NY_PRE` on public functions.
3. Files translated from upstream begin with the upstream copyright line and its SPDX licence identifier, followed by an origin line such as `// Derived from avm: avm_dsp/entenc.c`. `lint` requires that header whenever a `Derived from` line is present; files written solely from the spec omit it.
4. Write `test/<Module>/<name>_oracle.cpp`: include the AVM header inside `extern "C" {}`, feed identical `std::mt19937` inputs to both the AVM `_c` function and ours, and `CHECK` that outputs match across every size, mode, and extreme sample value for each bit depth. Register `'<name>_oracle'` in `test/<Module>/meson.build` (see `test/Bitstream/` for an example).
5. Add `test/<Module>/<name>_test.cpp` only for behaviour AVM cannot verify, such as contract edges, and register it as `'<name>_test'`.
6. Run the checks below.

## Known compiler bug

GCC 17 rejects some `constexpr` calls to functions with contracts ("contract condition is not constant"), such as a `constexpr` loop calling the function or a `const` local initialised from `BasicPlaneView::row` (GCC bug [125459](https://gcc.gnu.org/bugzilla/show_bug.cgi?id=125459)). Work around it in the caller, verify the table in a test, and remove the workaround once the toolchain includes the fix.

## Checks

```sh
meson setup build -Davm_dir=../av2-ref/avm
meson compile -C build
meson test -C build
meson compile -C build lint
meson compile -C build format
```

`-Davm_dir` defaults to `../av2-ref/avm` beside the source root, so a worktree with a different parent must pass the path explicitly. Verify that setup output does not report "AVM oracle tests disabled"; if it does, oracle tests are skipped. Clips default to `test/Sources`, overridable at run time via `NYAV2_TEST_SOURCES`.

## Decoders

- Reference decoder: `../av2-ref/avm/build/avmdec`.
- Second decoder: `../av2-ref/dav2d/build/tools/dav2d` (the conformance option defaults to `dav2d/build/tools/dav2d` beside `avm_dir`).

## AVM oracle notes

- Oracle tests link `../av2-ref/avm/build/libavm.a` with include paths at the AVM root and `build/`, so headers are included as `"avm_dsp/entenc.h"` and `"config/av2_rtcd.h"`.
- Call the `_c` function directly without initialization; if rtcd pointers are needed, call `av2_rtcd()` and `avm_dsp_rtcd()` first.
- Because some AVM objects reference tflite and XNNPACK, the shared `avm_oracle_dep` leaves those symbols unresolved. Do not add per-test linker flags; note that a misspelt AVM symbol then fails at run time rather than at link time.
- Functions without a public header can be declared inside `extern "C" {}` in the test if `nm build/libavm.a` lists them as `T` symbols.
- AVM pixel buffers use `uint16_t`.
- Where upstream expects a large context struct (`AV2_COMMON`, `MACROBLOCKD`), port only the inner kernel.
