# Encoder architecture

How the encoder is put together: stages, threads, kernels, presets, rate control, mode decision and the builds used to measure it. A behaviour that one header already states is named here and not copied. [porting-guide.md](porting-guide.md) is how to add a ported piece. [verification.md](verification.md) is sanitizers, coverage and lint. [avm-spec-divergences.md](avm-spec-divergences.md) is where AVM and the AV2 specification disagree. [../STYLE.md](../STYLE.md) is the kernel conventions.

The encoder writes a stream that `avmdec` decodes. `EncDec` searches each superblock. The in-loop filters run. `EntropyCoding` writes the temporal unit.

## Modules

`tools/lint.py` `LAYERS` is the list of who may include whom. `Source/Lib/meson.build` lists the same modules. Search, rate control, prediction structure and the tile writer live in `Codec`, not in modules of their own. `Kernel` holds the dispatch table, because the table names every kernel module.

## Pipeline

`StageId` in `Pipeline/stage.hpp` gives the pipeline order and the default scheduling priority (`Runtime/task_pool.hpp`). There are 22 stages. The ordered ones, which see pictures in a fixed order, are `ResourceCoordination`, `PictureDecision`, `InitialRateControl`, `PictureManager` and `Packetization`. The others are parallel. `PictureManager` is the stage that also wakes when a buffer returns, a reconstruction is published, or saved CDFs are published. After reconstruction publication the digest reads the immutable coded samples in parallel with tile writing. Both finish before `EntropyCoding` mixes in the coded bytes.

The in-loop filter order is the spec order: deblock, CDEF, CCSO, loop restoration, GDF. CCSO reads luma as it was after deblocking. GDF classifies from `CdefFrame` luma, which is after CDEF and CCSO, and adds its correction to the restored luma. Each filter stage starts when the stage before it has finished the picture. There is no row chaining between filter stages.

`Codec/loop_filter.hpp` is the buffer chain. The reconstruction is the spec's `CurrFrame`. Each coding state also holds `CdefFrame`. A filter that is off still copies where a later stage reads that buffer. Deblocking's horizontal pass is the `TwoPass` dependency: the horizontal edges of row r wait for the vertical edges of rows r and r - 1. The row counts are `deblock_rows_read_above` (7 luma, 3 chroma) and `deblock_rows_written_above` (6 and 2) in `Filter/deblock_frame.hpp`. Restoration and GDF run in stripes of 64 luma rows offset by 8 (`Filter/restoration_frame.hpp`, `Filter/gdf_frame.hpp`). Restoration keeps two saved rows above a stripe and two below. GDF keeps `gdf_boundary_rows` (2) and repeats the nearer of those rows past that.

A searched filter has its own stage in front of the filter (`FilterSearchPass`). `measure` runs a row on any worker and writes only that row's statistics. `decide` runs once after the last row. The pass does not write the reconstruction. `--deblock-delta-q`, `--cdef-strengths` and `--cdef-damping` turn that filter's search off and use the given parameters.

`PictureFeatures` in `Codec/speed_features.hpp` is what each level searches. The ladders in `speed_features.cpp` set CDEF search to level 1 and turn off deblocking search, CCSO and GDF. Presets 7 and 8 search restoration at level 1 on intra pictures and on the bottom two temporal layers. The other presets leave it off. An explicit `--lr` replaces the preset search with the fixed choice. `filter_levels` turns level 1 of CCSO, restoration and GDF into 0 on a picture that is not a reference, and caps the value at 3. A non-zero CCSO, restoration or GDF level turns that tool on in the sequence header.

| Feature | Levels |
|---|---|
| `deblock_level` | 0 uses the configured offsets. 1 to 4 search more pictures, rows and offsets (`preset_deblock_plan`). |
| `cdef_level` | 0 uses the configured strengths. 1 to 5 search more strengths (`preset_cdef_plan`). |
| `cdef_sampling` | 1 measures one 8×8 block in four in the CDEF search. |
| `ccso_level` | 1 is axial edges. 2 adds diagonals. 3 is every support. |
| `restoration_level` | 1 fits a single class from one sample per 4×4. 2 and 3 use all samples with up to four and sixteen classes respectively. |
| `gdf_level` | 1 is two quantizer classes. 2 is all four. The maximum is 2. |

With `--sb-size 256`, spec 5.18.2 requires 128x128 superblocks on intra pictures and 256x256 on inter pictures. `SequenceControl::for_frame` selects the grid once the picture type is known. Analysis, before the type is known, uses the base grid.

## Threading

One `TaskPool` owns the workers and one priority queue. A task does not wait. A stage that cannot proceed returns, and an event schedules it again. Workers take the latest stage first, then the oldest picture, then the earlier submission. A worker releasing a dependent into an empty queue can take that task itself on its next iteration. Additional ready work wakes a sleeper. Every task competes by priority.

Above eight workers the picture manager through encode-decode share a priority. Run the manager first so a ready picture can start, then prefer lower temporal layers because these pictures unlock more descendants. Within a layer, prepare pictures first and favor the earliest ready wavefront step `2 * row + column`. Smaller pools keep the default order to avoid touching additional coding states.

The output does not depend on the thread count:

- A stage's output is a function of the picture and its published references. No stage reads the clock, the thread count or another picture that is not held for it.
- State that outlives a picture lives in an ordered stage.
- A unit reads neighbours only through the dependency its `WorkShape` declares.
- A pooled object runs `recycle()` on return.
- `PictureManager` applies reference-slot updates in decode order when it admits a picture, and it admits one only while fewer than `decode_window` admitted pictures are unfinished. Among those it may start any whose inputs are published.
- Rate control with feedback reads coded sizes only at `rate_decision_at`. The manager admits such a picture only once every picture before it has finished.

`coding_state_count` is `clamp(thread_count, 2, 8)`. `decode_window` is twice that. Reference entries and reconstructions are 8 slots plus `decode_window`. The picture pool is the mini-GOP, the larger of the coding lookahead and the rate lookahead, the scene horizon, and twice the coding-state count (`SequenceControl::create`).

A stage reads another picture's source only while that picture is still held. `MotionEstimation` analyses a picture against references that `PictureDecision` attached and that `InitialRateControl` has not released. The temporal filter (`Codec/temporal_filter.hpp`) and the dependency model (`Codec/tpl.hpp`) read that same window. The filter replaces the source of a key, a base-layer picture and, in a structure of four layers or more, a layer 1 picture. `temporal_filter_enabled` requires the tool, a positive lookahead and a key interval other than 1. `--tf 0` turns it off. A source below `filter_noise_floor_q8` is not filtered. Presets 12 and 13 have no lookahead, so they do not filter.

### Worker trace

For a short encode, build with `python3 tools/builds.py setup timing build-trace --option=-Dcpp_args=-DNYAV2_TRACE` and run `NYAV2_TRACE_FILE=run.trace build-trace/Source/App/nyav2enc ...`. Use a fresh process for each stream. Each thread buffers its events until shutdown. A normal build has no trace code. Run `python3 tools/worker_trace.py run.trace --timeline run.csv` for the summary and the time series, or use `--json` for the per-picture critical path costs and the time between successive filter joins. The CSV names each worker's queue state or stage with display picture, row and column. The decision and lookahead counts include pictures from their ordered call to emission. In the JSON, `admission_ms` splits a picture's wait after admission into reconstruction, any further wait for saved CDFs, and remaining dispatch or pool delay. Picture waits can overlap. Run `python3 tools/worker_trace_test.py` to check the accounting and path model on synthetic traces.

From first input to last stage end, runnable means outside the pool wait and queue lock acquisition, including preemption. This estimates available work, not scheduled CPU time. A sleeping worker owns no picture. Charge up to one sleeper per queued task to dispatch delay, then attribute the rest to the frontier in `cause` in the tool. A wavefront with other pictures blocked at the manager appears separately. These are overlapping constraints counted once, not predicted savings. A pool observation lasts until the manager retries. Reader gaps include caller work. The path model starts at rate control and uses the traced reconstruction and CDF sources, unit durations and joins, omitting input, admission, worker and queue limits. Publication is approximated by the end of the publishing stage. Use the one-worker trace to estimate the bound without contention.

For sampled user instructions by display picture and temporal layer, record one worker and use the same monotonic clock for the trace and samples. Use the same encode for both files.

```sh
NYAV2_TRACE_FILE=run.trace perf record -k mono -e instructions:u -c 1000003 -- build-trace/Source/App/nyav2enc --threads 1 ...
perf script --ns -F pid,tid,time,period > samples.txt
python3 tools/worker_trace.py run.trace --instructions samples.txt --json
```

Each sample counts its period toward the picture of the active stage call. A call that processes several pictures charges the one that triggered it. Key pictures have no input references and are counted separately from inter layer 0. Input-thread samples and work outside picture calls are unattributed.

## Data model

| Level | Type | Lifetime |
|---|---|---|
| Sequence | `SequenceControl` | Built once from `EncoderConfig`, then immutable. |
| Picture | `PictureControl` | Pooled, from acquire until the packet. |
| Picture being coded | `CodingState` | Pooled, from `PictureManager` through `EntropyCoding`. Holds `ModeInfoGrid` and `LoopFilterState`. |
| Reference | `ReferenceEntry` | Pooled and reference-counted. Reconstruction and motion field after `publish_reconstruction`, saved CDFs after `publish_entropy`. |

References are display orders until `PictureManager` resolves them through `ReferenceManager`. The decoded picture buffer holds 8 of the 16 slots the spec allows. `ModeInfoGrid` has one record array and two 4x4 index grids, luma and chroma, because the trees can differ. `place` records a luma block as intra. `record_motion` writes the inter choice once the block is coded. Later blocks read that record.

AV2 partition types apply at every level, up to 256x256, and a non-square block can be split again. The reachable set is not a static table. `partition_children` returns the children of one type and size. A block is a `BlockRect`, not a table index.

## Kernel dispatch

`KernelTable` is a struct of function pointers. `cpu_levels` in `Kernel/cpu_features.hpp` describes each level: name, architecture, base and required features. The name is the namespace (`nyav2::avx2`), the file suffix, the source list `nyav2_<level>_sources` and the library. `simd_levels` in `Source/Lib/meson.build` holds the compiler flags. `kernel_table_test` fails when the two lists differ.

| Architecture | Level | Base | Needs |
|---|---|---|---|
| x86_64 | `avx2` | scalar | x86-64-v3 |
| x86_64 | `avx512` | `avx2` | x86-64-v4 |
| aarch64 | `neon` | scalar | Advanced SIMD |
| aarch64 | `sve2` | `neon` | SVE2 |
| riscv64 | `rvv` | scalar | V 1.0 |

A level's table starts as a copy of its base and replaces the entries it has variants for. `select_kernels` reads the CPU once. The table is stored on the sequence. There is no mutable global. `NYAV2_CPU_LEVEL` caps the level (`scalar` if the name is unknown). `NYAV2_CPU_TUNING` forces a tuning, or `none`. Of two caps, the lower one wins. Caps of two architectures leave scalar. Compare levels with `cpu_level_includes`, not with `<`.

The AArch64 and RISC-V levels have no variant files. Their tables are the scalar table. A scalable-vector level has no width in the signature or the table entry.

### Tuning

A `KernelTuning` replaces single entries of one level for one vendor, family and model range. It never raises the level. The x86-64, AArch64 and RISC-V registration files each have an empty tuning list. A tuning replaces a whole entry, so it cannot fix a kernel that is slower only at narrow blocks. The AVX-512 table does not replace `variance`; that entry stays the AVX2 variant. `kernel_table_test` runs a tuning's table through the variant tests and fails a tuning that changes nothing.

`-Dsimd=false` builds the `none` files: every level is scalar. `tools/lint.py portability` keeps ISA headers, target macros and CPU detection in the files named for that architecture. How to write a variant is [../STYLE.md](../STYLE.md). The scalar kernel is what the variant is tested against.

To add a level on an architecture that already has levels: a `CpuLevel` and a `CpuLevelInfo` in `cpu_features.hpp`, the feature bit in `detect_cpu`, the flags in `simd_levels`, and a table in `kernel_table_<arch>.cpp`. Then one `<file>_<level>.cpp`, one source-list line, the declaration beside the scalar kernel, and one assignment in the level's table. To add an architecture, also add a `CpuArch`, `cpu_features_<arch>.cpp`, `kernel_table_<arch>.cpp`, and the ISA headers and macros in `tools/lint.py`. There is no cross file in the tree. `kernel_table_test` checks selection with made-up `CpuDescription` values.

A variant file defines its helpers in an anonymous namespace or in `nyav2::<level>`. An inline from a shared header, emitted out of line in the variant library, can be the copy the linker keeps, and that copy may use instructions the host does not have. `simd_symbols_<level>` fails when the library defines a symbol outside its namespace. The tests pass at `-O1` and above and fail at `-O0`, where those inlines are emitted.

Encoder code calls kernels through the table. Tests may call the functions. The entries are the members of `KernelTable`. `compound_average` has AVX2 and AVX-512 variants.

## Presets

A preset is a number from 0 to 13, slowest first. Search code does not read it. `lint` allows `Preset` only in `Codec/speed_features` and `Codec/sequence_control`. Each feature is a ladder, one column per preset. `derive_picture_features` stores a `PictureFeatures` on the picture. Stages read the levels.

Presets 6 to 8 limit inter search to two references on the top two temporal layers of the configured hierarchy, keeping the base layer unchanged. The full-sample search against reconstructed pictures takes the two nearest references. The block policy ranks them by matching error. The open-loop searches in TPL and temporal filtering have their own reference limits. Preset 9 already uses two references on every inter picture.

`--speed-feature name[@intra|@inter|@low|@high]=level` overrides a public level in every picture, in intra or inter pictures, or in inter pictures of temporal layers 0 and 1 or of the layers above. The last match wins. `feature_options()` is the name and the inclusive range for parsing, the API and `--help`. A level can only narrow a search the sequence still allows.

## Rate control and prediction structure

`assign_qp` maps `--qp` to a quantizer index: `qindex = qp + 24 * (bit_depth - 8) + picture_offset`, then clamped. The offsets are `layer_offsets` in `Codec/rate_control.cpp`, one row per structure and layer count. `PictureManager` calls it, in decode order, because the frame header carries `base_q_idx`.

With TPL in constant-quality random access, presets 6 through 8 use a 32-picture lookahead for their five-layer structure. A base picture closes one 16-picture mini-GOP and predicts into the next. The model sees both. `--lookahead` still sets the window explicitly. For a window longer than one mini-GOP in this configuration, `assign_qp` floors the retained share at 1/16. This limits the model's reduction of the quantizer step to a factor of four even when many pictures repeat the same content. The layer table can still select a finer quantizer.

With a lookahead, `Codec/tpl.hpp` may move a picture's index. The model may code a picture finer than the table and never coarser (`std::min(table, modelled)` in `rate_control.cpp`). `--tpl 0` turns the model off. `--tpl-sb 1` also gives key and base-layer superblocks an offset, or a lambda scale when `--delta-q 0`. That part is off by default.

`StructurePlanner` turns display order into `PicturePlan`s: random access with 1 to 6 levels, or low delay, a key interval, open or closed GOP, and up to 7 references. A plan names references by display order. Four random-access levels give the decode order 8, 4, 2, 1, 3, 6, 5, 7. A forced key is placed like a key of the interval. A scene cut is a closed key that no mini-GOP crosses. Every frame is shown. A picture coded before one that precedes it in display order, and every open key, is output implicitly.

### Lambda factors

`LambdaTable` in `Codec/rd_cost.hpp` is 128 for every class and every factor. That leaves the quantizer's lambda as it is. `--lambda-mode`, `--lambda-motion`, `--lambda-trellis-luma`, `--lambda-trellis-chroma` and `--layer-qp-offsets` replace entries for a measurement. An empty entry keeps the table.

The cost is the formula in `rd_cost.hpp`: `(R * rdmult >> 9) + (D << 7)`, with `R` in 1/512 bit and `D` equal to 16 times the pixel SSE. A 10-bit cost is not scaled down, so it is 16 times avm-enc's and the candidates stay in the same order.

Delta q (`Codec/delta_q.hpp`) codes a quantizer index per superblock from the decision map or from the superblock priors. Without either, or with `--delta-q 0`, the frame has none. A superblock coded as one skipped block of its size reads no delta (spec 5.20.5.11). `settle_delta_q` gives it the previous superblock's index. Its edges are deblocked at that index. Its samples do not depend on the quantizer.

`--aq 1` adds variance offsets to the lookahead priors. The offsets sum to zero on a four-index lattice. `--aq-segments auto` compares the segment map with delta q. `--qm 1` selects predefined matrices. `--chroma-q` and `--q-deltas` set the plane offsets.

`--speed-feature temporal_aq=1` spends more bits on regions that change little between consecutive sources. Picture decision compares 8×8 luma probes every 16 samples in display order, before filtering. The first picture shares the second picture's measurement. A single picture has no temporal variation across superblocks. Each doubling of mean absolute difference plus one 8-bit sample level adds 12 qindex units to a probe's score. The encoder averages these scores per coded superblock and adds them to any TPL and variance scores before balancing. Offsets sum to zero and stay within ±16 (±8 with AQ segments). This requires delta q and defaults to off at every preset.

The first pass (`Codec/first_pass.hpp`) runs on the smallest luma pyramid level before the picture is planned. Scene detection (`Codec/scene_detection.hpp`) can start a new mini-GOP or, outside `--min-keyint`, a closed key. `--scd 0` turns detection off. `--scd-horizon` is how many following pictures one-pass random access waits for (1 to 16, default 3). Low delay waits for one. `--stats-in` can use up to 16 saved records and keeps one live successor.

`RateController` lives in `PictureManager` and chooses a `--qp` base in decode order. `assign_qp` turns that base into the picture index. `--rc vbr` plans a window from the listed mini-GOP and lookahead, then pictures like them, out to the end of the stream, the key interval or four seconds. `--stats` writes one tab-separated line per picture. `--stats-in` is the second pass of VBR and needs the same clip and picture count. The statistics path and `--stats-in` must differ. `--rc cbr` is low delay and uses the decoder buffer (`--buf-sz`, `--buf-initial-sz`, `--buf-optimal-sz`). `--mbr` caps constant quality or sets the VBR peak. The modes and the model are `Codec/rate_control.hpp`.

## Mode decision

`EncDec` searches one superblock at a time. The search reads only superblocks to the left, above and above right. The candidate policy (`Codec/candidate_policy.hpp`) returns the list, `exact_count`, `refine_count` and the early-exit hint. The search removes only candidates the syntax cannot carry. If none remain, it uses the first legal candidate. On an inter picture, `intra_after_inter` lets the best inter cost compete with plain luma transforms. A finite `refine_margin` can leave no luma mode. From preset 6 up, `intra_inter_pruning` keeps luma modes in order of SATD plus mode rate. Each must fall within 50% of the best ranked inter prediction at preset 6 or 30% at presets 7 through 13. This comparison needs an inter candidate that passed the block's cost bound. Outside screen pictures, a winning inter skip costing at most half a bit per luma sample at the search lambda bypasses the intra search. Screen pictures still try the separate identity transform and palette searches when enabled.

From preset 6 up, `intra_rank_level` scales the rate term of the prediction cost for luma modes, reference lines, chroma modes and chroma from luma. Level 2 on intra pictures multiplies it by eight for unnormalised 8×8 Hadamard sums. Level 1 on inter pictures uses the inter ranking scale. Both levels double it for SAD when a prediction has a side shorter than eight samples. Level 0 keeps the unscaled multiplier.

At presets 6 to 10 on intra pictures, `intra_rank_pruning` level 2 keeps the leading luma prediction and up to three more. The second, third and fourth must cost less than 33%, 16% and 11% above the leader, respectively. From preset 9 up, only the mode with the lowest plain DCT cost reaches full transform search. Presets 6 to 8 also refine the runner-up on intra pictures when it is within 15% of the best plain DCT cost.

Each candidate stops when its cost passes the best so far. A cost below the bound is exact. A cost above it is `infeasible_cost`. Order changes how much work is skipped and which equal cost wins. It does not change a cost that is below the bound.

The rate model is `EstimatedRateModel` unless `--rate-model exact`. Every query of one superblock uses the entropy state the superblock started from. After the search, the chosen tree is coded again from that state and the symbols are committed. The cost of that final pass must equal the cost the search stored.

`quantizer_level` is 0 rounding, 1 the block search, 2 the fast trellis and 3 the full trellis. The ladder is 3 at presets 0 to 3 and 1 at presets 4 to 13. `--quantizer` overrides it. `--coefficient-tool` is `tcq` by default, or `parity-hiding`, or `none`. The syntax allows one coefficient tool.

The search ranks transform types by their cost with rounded levels, including pixel reconstruction. From preset 7 up it refines the best type. From preset 7 up, `single_tx_trellis` lets the quantizer compare its search, rounding and zero by transform-domain cost when there is only one type. It reconstructs the winner once. A rounding margin test or an identity transform keeps the separate rounding pass. With TCQ enabled, 2D luma uses the TCQ state machine even for rounding. Other reverse-scan blocks use ordinary RDOQ for refinement. At presets 6 to 13, `tcq_start_pruning` starts the level-1 TCQ search at the last coefficient reaching half a quantizer step, up from a quarter step. The search and final pass use the same threshold. From preset 7 up, level 2 also keeps a winning all-zero rounding without refining it. Its coefficients fall below five eighths of a step. A single-pass trellis still uses the half-step threshold.

A cached inter leaf is coded again where the neighbours may differ from the search. `settle_inter` derives the skip-mode pair and the motion-vector stacks again, and the mode info, the motion record, the prediction and the syntax all take that settled choice. A stale mode info there desynchronises the decoder. A skipped inter child can reuse its prediction and squared error within the superblock if the settled choice is unchanged, the prediction is independent of current neighbours and no refined motion field is needed. Replay still prices its syntax and updates the contexts.

From preset 6 up, inter ranking weights the rate by eight times `satd_multiplier_q8` for the unnormalised 8×8 Hadamard sum and twice that base multiplier for SAD when either side is below eight. Preset 6 limits the number of exact candidates without applying a cost margin. From preset 7 up, the exact stage takes candidates within 8% of the best prediction cost, up to the preset's exact count. If skip mode leads, it keeps the 30% margin because that mode cannot code a residual. An unlimited policy margin stays unlimited.

From preset 6 up, `inter_tx_refinement` keeps the full transform search for the first ranked prediction. Later inter candidates compete with an unsplit luma DCT. If one wins with coefficients, it tries the remaining transform types and partitions against the saved cost including chroma, before the intra search. Screen pictures and policies with an unlimited exact count keep the full search for every candidate.

From preset 6 up, `motion_window_reduction` keeps the coarsest search range. It corrects the doubled vector by up to two samples at half resolution and one at full resolution, then halves the window radius for the aligned squares. TPL and the temporal filter use the same reduction. The search for NEWMV still uses the original radius.

From preset 6 up with the estimated rate model, `single_new_mv` searches one NEWMV per reference. At presets 6 through 10, when both DRL entries are available, each supplies a NEARMV candidate. The second predictor also supplies a full-sample starting point for the search around the first. The search keeps the cheaper of the two ways to signal NEWMV. Presets 11 through 13 use one predictor. Compound candidates use the result of that search. From preset 6 up, `subpel_search_level` uses the tree search with one move at each subpixel precision.

At refine-MV levels 1 and 2, the rank stage scores implicit `NEAR_NEARMV` refinement with the two cached list predictions. It still charges the coded mode's rate. Explicit refinement candidates, exact evaluation and recoding use the decoder's prediction. A worker reuses the refined vectors of a luma tile only within one superblock, for the same tile rectangle, reference planes, starting vectors and centre rule.

Joint search levels 1 and 2 sample the two list predictions on a 4×4 grid. They skip nearly identical predictions and pairs whose errors differ by more than 20% of the smaller error. They search the list with the smaller error if it carries a new vector. Level 3 alternates the new vectors. A block can reuse a joint search result only when the rate predictor also matches.

Screen tools default to `--screen-content auto`. A closed key enables them for its sequence when the detector finds enough high-contrast blocks with few colours or repeated backgrounds with text. Each picture in that sequence still has to pass the detector. The text test requires more than one eighth of the sampled blocks to repeat and more than one sixteenth to have high contrast with a single colour covering at least three quarters of the block. When more than half the blocks repeat, the colour test excludes flat blocks up to three quarters of the sampled blocks. The coding state allocates its palette grid on the first screen picture it handles. At every preset, screen sequences enable forward skip coding for luma identity transforms by default. `--fsc` overrides this choice. With palette search, screen pictures default to no deblocking to preserve sharp edges. An explicit `--deblock`, `--deblock-delta-q` or nonzero deblocking search level takes precedence.

At presets 0 through 12, `screen_scroll` adds a full-pixel starting point to the motion search on screen pictures. While the lookahead holds the unfiltered sources, a sparse grid of changed luma patches votes for a horizontal or vertical translation in each available TPL reference. If at least half the grid changes and neither axis has strong support, the search also checks diagonal translations. The block search measures the winning translation against the reconstruction. Without TPL there are no source references for this search.

Warp, compound weights, wedges, refine-MV and the other inter switches are the `--help` text and the search files under `Codec/`. These are not searched, and the sequence header leaves them off: optical-flow refinement (`OpflRefine::None`, no switch) and the difference-weighted mask (`diff_weight_mask` has no caller in `Codec`). Film grain, BRU, bridge frames, RAS frames and reference scaling stay off (`Codec/stream_headers.hpp`). The encoder rejects 12-bit input (`ConfigError::BitDepth`). Scalar kernels still accept 12-bit samples. Forward transforms reject 12-bit with a side of 64.

`primary_ref_search` is 0 at every preset. Levels 1 to 3 are the comment on `PictureFeatures::primary_ref_search`. Level 3 signals another reference even when the derived one is smaller, so tests can reach that header.

## Learned and external decision priors

The policies are `FullPolicy` (`--policy full`), `PresetPolicy` (`--policy preset`, the default) and `MapPolicy` (`--policy map`, which `--decision-map-in` selects). A caller may also set `DecisionConfig::custom_policy`. Preset rules read `PictureFeatures` fields, including the integer transform-type networks and the partition MLP (`Codec/learned_models.hpp`). `tx_type_net_inter` and `tx_type_net_intra` are 1 at presets 4 to 6. `partition_none_stop` is 1 for intra pictures at preset 13, and 0 for inter pictures at every preset. A policy with no models answers as level 0.

`partition_model` asks a second partition model, trained on this encoder, before each partition the preset proposes (`CandidatePolicy::try_partition`, `Codec/learned_partition.hpp`). A partition whose score is below the level's threshold is left out, unless nothing else can be coded. From preset 6 on, `partition_net` hands these decisions to two float networks that answer for all the partitions of a block at once (`Codec/partition_net.hpp`), in place of some of the preset's rules; a run that asks them is not reproducible across builds. The presets below 6 ask neither. [learned-models.md](learned-models.md) describes the model and the tools under `tools/train` that fit it. `--search-labels` writes its training rows: `--search-labels-per-mille` of the superblocks search every proposed partition to the end and record the costs and times (`Codec/search_labels.hpp`).

The preset policy also prunes before the costly stages: luma modes by rank after SATD and by plain-transform cost, transform types against the remaining RD budget, secondary transforms by the winning primary and its EOB, partition shapes by the luma gradient direction, depth refinement on sparse blocks with uniform quadrant errors, and motion references by pre-search SAD. Each rule is a `PictureFeatures` level whose 0 turns it off.

From preset 9 up on intra pictures, `partition_shape_pruning` level 3 selects one binary split of a square below 128×128 when both directions are available. Either order can reach the same four quadrants. A larger horizontal gradient selects VERT, otherwise HORZ. Rectangular leaves and splits that make a rectangle thinner follow level 1.

At preset 13 on inter pictures, `partition_child_exit` stops a split when its running cost before the last child reaches five eighths of the best complete partition cost. This leaves room for uneven detail across children.

On inter pictures, `partition_refinement` compares the motion error of each aligned 32×32 or 64×64 square with the sum for its four quadrants. A large drop at the current lambda can rule out coding the square whole when the motion vectors, temporal layer and nearby block sizes support a split. The nearest coded reference supplies the shorter side of the block at each 16×16 origin, saved with the reconstruction. A 16×16 or 32×32 square with little support for a split can end the search only after its whole-block cost passes a second test. A higher cost keeps the binary splits that reach its quadrants.

### Shared search measurements

Subpixel search shares each horizontally filtered strip among the candidates in its column. With zero horizontal phase the first pass reduces to an exact scale. The vertical pass rounds and clips the predicted samples and accumulates SAD for motion search or SSE for temporal filtering directly. This saves a prediction buffer and preserves the candidate costs and tie order.

The hierarchical search scans its widest window on the coarsest pyramid level, where a 64×64 area is a 16×16 block. `MotionPyramid::build` stores the sum of the 4×4 samples at every position of that level. For a cell of sixteen samples the sum of |a − b| is at least |Σa − Σb|, so the sum of that difference over the block's sixteen cells never exceeds the block's SAD. The kernel `cell_bounds` computes it for sixteen adjacent vectors. A window is first read for the vectors of least bound, as many as the search keeps; their SADs give a cost that the kept vectors cannot exceed. The scan then scores only the vectors whose bound is below that cost and below the last kept cost. The kept vectors, their costs and their order are those of scoring every vector. `bound_changes_no_match` in `test/Inter/motion_search_test.cpp` compares the two.

The following search experiments can change coding decisions. All require explicit `--speed-feature` overrides. At every preset, `partition_evidence` and `temporal_reuse` default to 0. Presets 6 through 11 set `partition_refinement` to 3. Other presets set it to 0.

Each reference saves partition sizes only when its own `partition_refinement` is enabled. Eligible inter references save skip history when their own `temporal_reuse` is enabled. A layer override cannot recover missing history. To collect history across inter layers and try the early motion check only above layer 1, use `--speed-feature temporal_reuse@inter=1 --speed-feature temporal_reuse@high=2`.

`partition_refinement=4` extends the level 3 depth rules. Use `--speed-feature partition_refinement@inter=4` or `--speed-feature partition_refinement@intra=4` to try each rule independently.

On inter pictures the encoder projects the four quadrant centres of a 16×16 or 32×32 square through the best whole-block prediction. Each reference used by the prediction must have blocks at least as large at all four points. Screen content, cuts, missing references, non-translational motion and out-of-frame projections leave the level 3 rules in effect. The reference map is read-only and the search needs no extra motion trials.

Projection alone cannot stop a split. The encoder also checks the existing source gradients, the gain from four independent motion matches, the spread of their errors, the luma EOB sum and the actual cost of coding the whole block. This targets busy texture where several motions fit similarly well. On intra pictures, level 4 can stop after a block with sides from 8 through 64 if its luma EOB sum is at most one sixteenth of its area and its total cost at the current lambda is at most a quarter bit per luma sample and 96 bits overall. The recorded partition answer includes these early stops for replay.

`partition_evidence` measures the horizontal and vertical halves of aligned 32×32 and 64×64 squares during full-resolution motion estimation. For each tested vector it sums the 8×8 SADs **before** choosing the best vector for each half. The two halves can then choose different references. A rectangle gets its own match for reference ranking and motion search. The partition policy compares the winning direction with the whole square, the other direction and four independent quadrants. It requires a gain above the lambda threshold, at least half the four-way gain and a lead of at least a quarter of its own gain.

Level 1 measures every eligible area and can admit a direction the vector-agreement rule would drop. Level 2 uses adjacent pairs of well-predicted 16×16 lookahead blocks to select superblocks with a motion boundary when lookahead is available. It can drop the competing direction when both are legal candidates. A tie or missing match leaves the direction to the existing rules.

`temporal_reuse` follows the reference chosen by each coded block. A complete 16×16 cell covered by one single-reference inter block inherits a counter from its motion-projected centre. Skip increments it and a residual decrements it, saturating at 3 and 0. Other cells start at zero. Each reference publishes its own counters with its reconstruction. Key pictures and detected cuts clear the history. No search trial updates it.

Level 1 uses the screen scroll estimate or a verified majority of reliable lookahead vectors as an extra translation seed. An aligned 16×16, 32×32 or 64×64 square can narrow inter search to its top reference and at most two residual trials when the current mean absolute luma error is at most one 8-bit level and every projected cell has a counter of at least two. A zero-error integer match can supply NEWMV directly. The encoder still builds and prices the current prediction, including chroma.

Level 2 also tests the translation (zero for a stationary area) before hierarchical search on complete 64×64 areas with strong history. The one motion grid supplies all block sizes only if **every** 8×8 cell passes the error limit against the decoded reference. A failing cell reopens the ordinary search for that area and reference.

With `--global-motion 1`, both levels of `temporal_reuse` also use the lookahead vectors to fit AV2 rotation/zoom and affine models. Frame setup needs the model before superblock mode decision, so only the earlier source analysis can provide vectors for this picture's header. The fitter matches references by display order, takes the most useful complete 16×16 match in each cell of a 12×8 grid, and refines each displacement in a 3×3 neighbourhood against the decoded reference. A parabolic estimate supplies the fractional offset.

The existing robust fit, shear check and parameter quantization apply. A lookahead proposal needs at least eight inliers across three picture quadrants. Its sampled distortion and header cost must beat identity by 5%. At level 1 it competes with the existing corner fit. At level 2 it can replace the corner search if at least 24 observations and half the selected observations agree. Missing or weak evidence falls back to the corner search. The selected model projects a separate starting vector at the centre of each motion search area, including partial areas at picture edges. Pure translations keep using ordinary motion vectors.

Two exact computations are shared at all presets. Lookahead evaluates DC, vertical and horizontal SATD from one Hadamard transform per 8×8 tile by changing only the affected row or column. When quantization already measured the energy of the same transform, a later candidate recomputes error over the active rows and adds the remaining energy for the zero reconstruction outside those rows.

### Two reproducibility classes

`Reproducibility` is `Reproducible` when the answers are a function of the inputs on every machine, and `NonReproducible` otherwise. The three built-in policies are reproducible. Integer `Nn` models are reproducible. Float and external models are not. The app prints the class of the run. Determinism tests and `encoder_conformance` run reproducible policies only. A file of decision maps is reproducible: the stream follows from the file and the pictures.

A decision map (`Codec/decision_map.hpp`) has a coarse grid and exact answers. The file starts with `SVTDMAP2`. Replaying a recorded map produces the recorded stream at any thread count and with either fallback, because each decision point the search reaches has its recorded answer. A stale, partial or garbled map changes choices, not legality. `--decision-log` writes one tab-separated line per decision point. The columns are `decision_log_columns()`.

`--full-search-per-mille` searches that many superblocks per thousand with `FullPolicy`. The sample is a hash of the seed, the display order and the superblock index.

`Nn/nn_model.hpp` is the model file. Integer inference rounds halves toward +infinity and proves that no channel can overflow int32, so a SIMD sum in any order matches the scalar kernel. `run_integer` and `run_float` are separate. `tools/nn_export.py` writes both kinds and reads AVM's decision models. `Nn/tensor_file.hpp` (`.svnt`) carries named tensors from another process. The decision-map file does not use that container.

## Verification and benchmarking

`avmdec` is the reference decoder. `dav2d` is the second. A stream passes when both decode it and both reconstructions match the encoder's, by SHA-256. `dav2d` reads `disable_loopfilters_across_tiles` and does not apply it, so a stream with independent tiles and in-loop filters is judged by `avmdec` alone. The case list is the docstring of `test/App/encoder_conformance.py`. `tools/conformance.py` is the comparison. How to run the suites is [verification.md](verification.md).

### Builds

The checked `build` enforces contracts and is the only build whose results count as tests. `tools/builds.py` creates the others. Timing and release builds turn contracts off. Do not time the checked build, and do not mix kinds in one comparison.

| Directory | Contracts | Hardening | LTO, PGO | Use |
|---|---|---|---|---|
| `build` | enforce | on | no | tests, lint, correctness |
| `build-timing` | off | on | no | before/after timing inside the project |
| `build-profile` | off | on | no, `-O3 -g` | `perf record`, `perf annotate` |
| `build-release` | off | off | LTO | speed against another encoder |
| `build-release-pgo` | off | off | LTO and PGO | the same, after training |

`tools/builds.py check-streams` encodes a short clip with each directory and compares the stream and the reconstruction with the checked build. A build is fit to time while that reports identical. No build uses `-march`. Each SIMD level has its own flags.

`setup release-pgo` instruments, runs `TRAINING` in `tools/builds.py`, then rebuilds with the profile. The training clips are not the benchmark clips. Retrain after a change that moves hot paths. An old profile still links. Its counts describe other branches.

Without hardening, GCC 17 reports `-Wnull-dereference` and `-Warray-bounds` on two paths that cannot happen, in `decision_inter.cpp` and in `SuperblockSearch::prepare_cfl`. Both are `[[assume]]` in the builds that do not assert. No warning is disabled globally.

### Counters

`tools/bench.py` is the runner. It wraps each encode in `perf stat -e instructions:u,cycles:u`. Instructions repeat for a deterministic encoder. Cycles are the number to compare across encoders. CPU time moves with the clock, and the clock moves with the load, so time ratios come from one batch. `tools/cores.py` claims one physical core, both SMT threads, with a lock under `$XDG_RUNTIME_DIR/nyav2-cores-<uid>`. `--cpu auto` leaves the last three cores free. `AV2_BENCH_CORES` changes how many cores a batch may claim.

`tools/stage_profile.py` splits an encode's instructions by stage, for this encoder and for SVT-AV1 run with `--lp 1`: `record` samples with call chains (AMD IBS where the machine has it, since plain instruction sampling charges a stalled caller), `compare` prints two recordings side by side scaled to their `perf stat` totals, and `calls` counts calls of named functions exactly with hardware breakpoints. Record one encode at a time, from a release build with frame pointers (`tools/builds.py setup release DIR --option=-Dcpp_args=-fno-omit-frame-pointer --option=-Ddebug=true`). The stage rules are regular expressions over function names in the script; a stack none of them matches is reported as "Everything else".

Reference encoders, from a checkout next to this one:

```sh
AVM=../av2-ref/avm/build
tools/bench.py run --name avm-s6 --extension obu \
  --encoder "$AVM/avmenc --cpu-used=6 --end-usage=q --qp={qp} --limit={frames} --threads=1 --obu -o {output} {input}" \
  --decoder "$AVM/avmdec -o {output} {input}"

SVT=../av2-ref/svt-av1/Bin/Release
tools/bench.py run --name svtav1-p6 --qps 23 31 39 47 \
  --encoder "$SVT/SvtAv1EncApp -i {input} -b {output} --preset 6 --crf {qp} --lp 1 -n {frames} --keyint -1" \
  --decoder "dav1d -i {input} -o {output}"
```

`avmenc` honours `--qp` only with `--end-usage=q`. SVT-AV1's `--qps` are CRF values and must overlap the reference quality range. The default points for this encoder are `--qp` 110, 145, 180 and 210, one thread, pinned. Clips are `test/Sources`, or `NYAV2_TEST_SOURCES`. Size is payload bytes, without the container. BD-rate uses PCHIP on log(bytes).

### Quality metrics

`tools/metrics.py` is the backends. `status` lists which can run. `compare` prints `n/a` when two results used different backends.

| Axis | Higher is better | Default backend |
|---|---|---|
| `psnr_y`, `ssim_y_db` | yes | ffmpeg |
| `ssimulacra2` | yes | Vship (Vulkan) |
| `butteraugli_3norm` | no | Vship (Vulkan) |
| `xpsnr` | yes | ffmpeg `xpsnr` with reconstruction activity at 25 fps |
| `xpsnr_source` | yes | ffmpeg `xpsnr` with source activity at the source frame rate (opt-in) |
| `vmaf` | yes | libvmaf `vmaf` |
| `vmaf_neg` | yes | libvmaf `vmaf`, model `vmaf_v0.6.1neg`, in the same run as `vmaf` |
| `cvvdp` | yes | Vship (Vulkan), JOD |

FFmpeg's XPSNR filter measures spatial and temporal activity on its first input. The original `xpsnr` axis keeps the reconstruction first for comparisons with saved rows. For weights shared across encoders, use `--metrics xpsnr_source` with `bench.py rescore` or include it in the metrics of a new batch. It puts the source first and sets both inputs to the source rate (25 fps if missing). The filter switches to a second-order temporal difference at 32 fps. Both axes pool each plane before combining them as (4 Y + U + V) / 6 in dB.

CVVDP (ColorVideoVDP) is temporal: one Vship handler sees the pictures in order and returns the score of the sequence so far, so the clip value is the last one, not a mean (Vship's `doc/CVVDP.md`). It uses the `standard_fhd` display (24-inch 1920x1080, 200 cd/m^2, 250 lux, 0.6 m), Vship's default, with no resize to the display, and the frame rate of the source Y4M. It has no CPU fallback. `tools/bench.py rescore` adds `cvvdp` and `vmaf_neg` to the points of a finished batch without encoding again.

Vship is the default because it is much faster than libjxl. On eight 1080p frames (frame 0 of `blue_sky`, `crowd_run` and `old_town_cross`, frame 47 of `sintel_trailer`, each encoded by SVT-AV1 preset 8 at CRF 38 and 58), Vship's SSIMULACRA2 averaged 1.4 points below libjxl and was at most 4.3 below. Butteraugli's 3-norm differed by at most 0.12. The tools then were ffmpeg 8.1.3, libjxl `00f73b0`, Vship 5.1.2 `91d03ec`, libvmaf 3.2.0 `69c81c9` and fssimu2 0.2.0 `9883fc8`. `fssimu2` truncates to 8 bits and is the last SSIMULACRA2 fallback, not a 10-bit substitute. Pass `--backend ssimulacra2=libjxl --backend butteraugli=libjxl` for the reference values. `tools/metrics.py validate` reprints the per-frame comparison.

The tools live under `AV2_REF_TOOLS` (default `~/git/av2-ref/tools`). Nothing is installed on the system.

```sh
T=../av2-ref/tools
git clone --depth 1 https://github.com/libjxl/libjxl $T/libjxl
cmake -S $T/libjxl -B $T/libjxl/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DJPEGXL_ENABLE_TOOLS=ON -DJPEGXL_ENABLE_DEVTOOLS=ON -DJPEGXL_ENABLE_BENCHMARK=OFF \
  -DJPEGXL_ENABLE_EXAMPLES=OFF -DJPEGXL_ENABLE_MANPAGES=OFF -DJPEGXL_ENABLE_SJPEG=OFF \
  -DJPEGXL_ENABLE_OPENEXR=OFF -DJPEGXL_ENABLE_PLUGINS=OFF -DJPEGXL_ENABLE_VIEWERS=OFF \
  -DJPEGXL_ENABLE_DOXYGEN=OFF -DJPEGXL_ENABLE_JNI=OFF -DJPEGXL_ENABLE_TRANSCODE_JPEG=OFF \
  -DJPEGXL_ENABLE_SKCMS=OFF -DJPEGXL_FORCE_SYSTEM_HWY=ON -DJPEGXL_FORCE_SYSTEM_BROTLI=ON \
  -DJPEGXL_FORCE_SYSTEM_LCMS2=ON
ninja -C $T/libjxl/build ssimulacra2 butteraugli_main
git clone --depth 1 https://github.com/Netflix/vmaf $T/vmaf
meson setup $T/vmaf/build $T/vmaf/libvmaf --buildtype=release -Dbuilt_in_models=true \
  -Denable_tests=false -Denable_docs=false
ninja -C $T/vmaf/build
git clone --depth 1 https://codeberg.org/Line-fr/Vship $T/vship
make -C $T/vship build BACKEND=Vulkan
git clone --depth 1 https://github.com/gianni-rosato/fssimu2 $T/fssimu2
(cd $T/fssimu2 && ZIG_GLOBAL_CACHE_DIR=$PWD/.zig-global-cache zig build -Doptimize=ReleaseFast)
```

Zig 0.17 removed `Build.install_prefix` and rejects `" " ** 60` without parentheses. `build.zig` needs `const prefix = "/unused";` and `src/main.zig` needs 60 literal spaces in place of that expression. Vship's CUDA, HIP and `FFVship` builds are not required. `metrics.py` calls `libvship.so`. `VSHIP_GPU` selects the Vulkan device. `AV2_GPU_JOBS` (default 4) is how many processes may use the GPU at once.
