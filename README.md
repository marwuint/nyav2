# nyav2

nyav2 is an AV2 encoder written in C++26. Coding conventions are in [STYLE.md](STYLE.md).

## Build

Building requires GCC 17.

```sh
meson setup build
meson compile -C build
meson test -C build
meson compile -C build lint     # layering, provenance, clang-format, clang-tidy
meson compile -C build format   # rewrite in place
```

Pass `-Db_sanitize=address,undefined` to enable ASan and UBSan, `-Dcontracts=enforce|quick_enforce|observe|ignore|off` to select contract semantics (defaulting to `enforce`), and `-Davm_dir=...` to point oracle tests at a built AVM checkout (defaulting to `../av2-ref/avm` beside the checkout).

## Layout

| Path | Contents |
|---|---|
| `Source/API` | Stable C API (`nyav2.h`) |
| `Source/App` | `nyav2enc` and its file IO library |
| `Source/Lib/<Module>` | `Globals`, `Common`, `Dsp`, `Bitstream`, `Entropy`, `Transform`, `Quant`, `Intra`, `Filter`, `Inter`, `Nn`, `Runtime`, `Kernel`, `Codec`, `Pipeline` |
| `test/<Module>` | Unit tests (`*_test.cpp`) and AVM comparisons (`*_oracle.cpp`); `test/Sources` holds local clips and is ignored |
| `tools` | Lint, generators, `quick_test.py`, `builds.py`, `bench.py`, `bench_contracts.py` |
| `Docs` | [Architecture](Docs/architecture.md), [porting](Docs/porting-guide.md), [verification](Docs/verification.md), [AVM divergences](Docs/avm-spec-divergences.md) |

## Reference checkouts

Oracle tests locate AVM through `-Davm_dir`. The sibling directory `../av2-ref/` holds the reference checkouts:

| Directory | Contents |
|---|---|
| `avm` | AV2 reference software (`build/avmdec`) |
| `svt-av1` | SVT-AV1 (`Bin/Release/SvtAv1EncApp`) |
| `av2-spec` | AV2 specification |
| `dav2d` | Second decoder |
