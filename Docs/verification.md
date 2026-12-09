# Sanitizer, coverage, timing, profiling and release builds

Each build lives in its own directory (`build*/` is ignored by git). The library and the tests build with `-Werror`. A sanitizer build does not treat `-Wmaybe-uninitialized` or `-Wstringop-overflow` as errors: GCC reports both inside libstdc++ (see `meson.build`). The default `build` is the checked build, with contracts enforced, and the only one whose results count as tests. `build-timing` and `build-profile` (before/after timing, profiling) and `build-release` and `build-release-pgo` (hardening off, LTO, PGO: comparisons with other encoders) are the builds for measuring speed, set up by `tools/builds.py`; `tools/builds.py check-streams` shows that each encodes the same stream and reconstruction as the checked build (see "Builds" in `Docs/architecture.md`).

## Short checks on a shared machine

Keep the checked build in `build/` in each worktree. Meson picks up ccache at setup and uses relative paths. Point every worktree at the same built AVM and clips. Run setup once, then use the quick checks after making a change.

```sh
meson setup build -Davm_dir=../av2-ref/avm
python3 tools/quick_test.py --list
python3 tools/quick_test.py -j 2
```

The default `-Davm_dir` is `../av2-ref/avm` beside the source root. A worktree whose parent is not that directory passes the path. Clips default to `test/Sources`. `NYAV2_TEST_SOURCES` overrides that when the clips live in another checkout. Pass `-Dtest_sources` only to store a different directory in the build.

The script compares with the merge base of HEAD and `main` and includes untracked files. Use `--base main` to include changes that landed on main since the branch split. Pass repository-relative paths to check just those, e.g. `python3 tools/quick_test.py Source/Lib/Inter/warp.cpp`. It prefers matching tests and oracles, adds Kernel checks for SIMD variants and otherwise uses the module's shorter tests. A direct match can still be slow. This is a selection heuristic. Use the full suite before merging. `--list` reads the last configuration. A run refreshes it and limits both Ninja and Meson to two jobs by default. In `meson test` alone, `-j` limits only the test runner.

After a build, `meson test -C build --no-rebuild --suite Intra -j 2` runs one module. `--no-suite Slow` leaves out the long tests for an intermediate check. For the final run, build the test prerequisites and run every test.

```sh
ninja -C build -j 2 meson-test-prereq
meson test -C build --no-rebuild -j 2
PYTHON_CPU_COUNT=2 python3 tools/lint.py
```

On Python 3.13 or later, `PYTHON_CPU_COUNT` bounds lint's worker pools. The conformance harness also reads the CPU count and starts one case per four logical CPUs. For a focused check, pass `--cases 0` or a range to `test/App/encoder_conformance.py` with the usual encoder, AVM and clip paths. It includes the earlier cases needed for comparisons and map replay.

When adding an encoder control, give the option a non-default example in `test/App/encode_file_test.cpp`. The test matches the examples to the option names in `--help`. For a public speed level, add its field, ladder and reader and put the name and inclusive maximum in `settable` in `Codec/speed_features.cpp`. The help and boundary tests use that table. Lint checks the ladder and reader and lists the levels kept private.

The final cases in `test/App/encoder_conformance.py` take the preset switches and speed levels from `--help`. They cover all four settings of each pair, in groups small enough for the override limit. Add other compatible controls to `pair_cases`. Use a matched control in `cross_tool_cases` when a tool needs particular input or evidence that the encoder actually chose it. `--cases` includes the controls required by a selected row.

## ASan and UBSan

```sh
meson setup build-asan -Db_sanitize=address,undefined -Db_lundef=false \
  -Dcpp_args="-g -fno-omit-frame-pointer -D_GLIBCXX_DEBUG -D_GLIBCXX_DEBUG_PEDANTIC \
  -fsanitize=address,undefined,float-divide-by-zero,float-cast-overflow,bounds-strict" \
  -Dc_args="-g -fno-omit-frame-pointer"
ninja -C build-asan
ASAN_OPTIONS=detect_stack_use_after_return=1:check_initialization_order=1:strict_init_order=1 \
  meson test -C build-asan --setup sanitize
```

The extra `-fsanitize` entries in `cpp_args` are the GCC checks `-fsanitize=undefined` leaves out, and `_GLIBCXX_DEBUG` checks every standard iterator and container access. The address sanitizer must be named there too because meson's compiler check does not pass `b_sanitize`. Leave out `-fsanitize=pointer-compare,pointer-subtract` and `detect_invalid_pointer_pairs`: they report the valid `std::fill` in `zero_skipped_lines` (`forward_1d.cpp`), apparently because its `end` is one past the end of a full array.

Keep `buildtype=release`: AVM's headers use `IMPLIES` when `NDEBUG` is not defined and do not compile. The `sanitize` test setup multiplies timeouts by ten and suppresses leaks that come from AVM's allocator (`test/lsan.supp`).

## TSan

```sh
meson setup build-tsan -Db_sanitize=thread -Db_lundef=false \
  -Dcpp_args="-g -fno-omit-frame-pointer" -Dc_args="-g -fno-omit-frame-pointer"
ninja -C build-tsan
meson test -C build-tsan --setup sanitize --suite Runtime --suite Pipeline --suite Inter
```

The `Runtime`, `Pipeline` and `Inter` tests start threads. The oracle tests are single-threaded, so running them under TSan only costs time.

## Coverage

```sh
meson setup build-cov -Db_coverage=true -Dbuildtype=plain -Db_ndebug=true \
  -Dcpp_args="-O1 -g" -Dc_args="-O1 -g"
ninja -C build-cov
meson test -C build-cov --timeout-multiplier 10
ninja -C build-cov coverage-text   # or coverage-html; reads gcovr.cfg
```

The report lists, per library file, the lines no test ran. Read the `Missing` column: a ported kernel with missing lines means the oracle's random inputs never reach that path. Branch coverage (`gcovr --txt-metric branch build-cov`) is noisy because the failing arm of every `NY_PRE`/`NY_POST` is a branch no passing test takes.

## Static analysis

`meson compile -C build lint-analyze` (also the last step of `lint`) runs Clang Static Analyzer checkers that `clang-tidy` does not offer, because its `clang-analyzer-*` group leaves out everything marked alpha. The list is `ANALYZER_CHECKERS` in `tools/lint.py`: they report nothing on the code today, so any output is a new defect. `tools/analyzer_seeds.cpp` holds one defect for each checker, and the run fails when a checker misses its seed. The comment above `ANALYZER_CHECKERS` says which alpha checkers were left out and why. The analyzer has no inline suppression for a false positive in a checker we run; take the checker out of the list instead of adding noise.

### clang-tidy cache

`lint-tidy` runs through [ctcache](https://github.com/matus-chochlik/ctcache) when `clang-tidy-cache` is on `PATH`; without it, clang-tidy runs on every file as before. A file whose preprocessed source, flags and `.clang-tidy` are unchanged is not checked again (about 100 s cold, 3 s warm). Install it once per machine:

```sh
git clone https://github.com/matus-chochlik/ctcache ~/.local/share/ctcache
ln -s ~/.local/share/ctcache/src/ctcache/clang_tidy_cache.py ~/.local/bin/clang-tidy-cache
```

The cache lives in `~/.cache/ctcache`, outside the checkout, and `lint.py` strips the checkout and build roots from the hash, so every agent worktree shares it. `CTCACHE_DISABLE=1` forces a full run; `clang-tidy-cache --clean` empties the cache.

### Analyzer, clones and jumbo cache

`tools/lint.py` stores diagnostics under `~/.cache/nyav2-lint`, shared across worktrees. The analyzer and clones modes check each translation unit separately. The jumbo check uses the generated translation unit as a whole, including its target pragmas. Each key covers the compiler version, check command and preprocessed input with macro calls and comments intact. On a miss the compiler checks the original files. The analyzer always runs the checker seeds. `CTCACHE_DISABLE=1` bypasses this cache too. Run `python3 tools/lint.py selftest` to check cache reuse and invalidation on a small set of temporary sources.

### clang-format record

`lint-format` and `format` run one clang-format per file on every core and skip a file that already passed. The record is `~/.cache/clang-format-lint`, one empty file per hash of the file's text, `.clang-format` and the clang-format version, so it is shared by every worktree and needs no install. `CTCACHE_DISABLE=1` ignores it (about 2 s cold, 0.1 s warm, from 7 s).

`meson compile -C build clones` lists similar code in one file (`alpha.clone.CloneChecker`, or `python3 tools/lint.py clones 100` for a higher complexity bar). It compares within a translation unit only, so it cannot see a helper copied into another file, and it only informs: the exit status is always 0. The clone groups are mostly parallel transcriptions of the spec.

## One translation unit

`meson compile -C build lint-jumbo` (also part of `lint`) compiles every library `.cpp` as one translation unit, as a unity build would, but only checks the syntax. Two files that each define a helper, constant or type with the same name in an anonymous namespace stop it, and so does a local name that shadows a public one. Fix that by moving one definition to a shared header (`Common/bit_math.hpp` for arithmetic, `Common/syntax_limits.hpp` for AV2 constants), or, when the two things differ, by giving each a name that says what it is. A file-level `using enum` is the one thing the check cannot allow: qualify the enumerators or put the `using` in a function.

## Search counts

Enable `-Dcpp_args=-DNYAV2_SEARCH_CENSUS` in a separate Meson build to count mode decision trials. Each worker writes sparse rows of the form `census name index count` to stderr on exit. Sum matching names and indices. Partition attempts and winners use the block size index (`part_try`, `part_keep`) and partition type (`part_type`, `part_winner`). The transform histograms use the indices of `TxPartition`, `TxSize`, `TxType` and the secondary kernel set. Other counters use index zero. A first win is relative to the last shortlist and includes a one-entry list. Counts include alternatives in losing trees. Use a build without counters for instruction totals.

## Profiling tools

The development machine is a Ryzen 9950X (Zen 5), so the tools are the AMD ones: Intel VTune and `toplev` do not sample its counters. Everything below is installed for the user only, under `AV2_REF_TOOLS` (default `~/git/av2-ref/tools`); nothing is system-wide. Profile the `build-profile` binary for call graphs and a release build without hardening for totals.

| Question | Tool | Command |
|---|---|---|
| Where does time go | `perf` | `perf record -g BIN ...`, `perf report --no-children` |
| The same as a picture | inferno | `perf script \| cargo/bin/inferno-collapse-perf \| cargo/bin/inferno-flamegraph > out.svg` (or `flamegraph/src/*.pl`), `cargo/bin/samply record BIN ...` for a browser view |
| Front end, back end or bad speculation | `perf` | `perf stat -M PipelineL1,PipelineL2 BIN ...` |
| Cache, TLB and branch detail | `perf` | `perf stat -M l1_dcache,l2_cache,l3_cache,tlb,branch_prediction BIN ...` |
| Which loads miss, and where | `perf` (IBS) | `perf mem record BIN ...`, `perf mem report`; `perf c2c` for false sharing; `perf record -e ibs_op// -c 200000` for skid-free samples |
| The AMD view of all of the above | AMD uProf 6.0 | `uprof/uprof collect --config CONFIG -o DIR BIN ...`, then `uprof/uprof report -i DIR` writes `DIR/report.csv`. Configs: `hotspots`, `ibs`, `assess_ext`, `data_access`, `memory`, `branch`, `pipeline_util`, `threading` (`uprof info --list collect-configs`) |
| Branch profile for layout | `perf` + BOLT | `perf record -b -e cycles:u BIN ...`, `bolt/LLVM-*/bin/perf2bolt -p perf.data -o perf.fdata BIN`, `llvm-bolt BIN -data perf.fdata ...` (the binary must be linked with `--emit-relocs`) |
| Is A faster than B | hyperfine | `cargo/bin/hyperfine -r 5 'A ...' 'B ...'` (wall time and peak memory); `tools/bench.py` for cycles |
| System calls | strace | `strace/install/bin/strace -c -f BIN ...` |
| What a loop costs per port | `llvm-mca` | on the system, with `-mcpu=znver5` |

Notes:

- IBS (`perf mem`, `perf c2c`, `ibs_op`, the uProf IBS configs) needs `kernel.perf_event_paranoid` at 1 or lower. It was set with `sysctl -w` and reverts to 2 at reboot; plain `perf record`, `-b` branch stacks and the `-M` metric groups work at 2.
- `uprof/uprof` is a wrapper around `AMDuProfCLI`: uProf 6.0 aborts with `std::bad_alloc` when the kernel release has non-ASCII bytes, and `uprof/shim/ascii_uname.c` hides them from it. The GUI is `uprof/AMDuProf_Linux_x64_*/bin/AMDuProf` and needs the same preload.
- Valgrind (cachegrind, callgrind) does not run here: the system `libstdc++` is built with AVX-512, which valgrind does not decode. Use the IBS tools for cache questions.
- The machine is shared; see "Counters" in `Docs/architecture.md` on comparing cycles.
