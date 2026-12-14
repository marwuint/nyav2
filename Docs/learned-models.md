# Decision models trained on this encoder

The search asks small networks which candidates are worth their work. The networks under `Source/Lib/Nn/models/` are trained on this encoder's own searches. This page describes the pipeline that makes them. The models that came with AVM (`Nn/avm_models.hpp`) are a separate set.

## What a model answers

The partition model (`Codec/learned_partition.hpp`) is asked before each partition of a block that the preset proposes: NONE, HORZ, VERT or SPLIT. It answers with one score. The score is the natural logarithm of the expected loss from leaving the partition out, per unit of search work that leaving it out saves. The search leaves a partition out when the score is below a threshold. `partition_model` sets the threshold: level 0 does not ask, and each further level accepts about 1.28 times the loss per saving of the level before.

Loss and work have units that make one threshold meaningful on every clip:

- Loss is rate-distortion cost divided by the rate multiplier of the picture. That makes it a number of bits, so a loss on a picture that many others refer to weighs as much as the encoder's own lambdas say it should.
- Work is search time.
- Both are divided by the clip's average per luma sample.

There is one model for intra pictures and one for inter pictures. Each has 56 inputs, two hidden layers of 32 and 16 units and 2369 parameters. The inputs are integers that the search computes the same way on every machine: block geometry, quantizer, temporal layer, source variance and gradients, the sizes of the neighbours and of the block in the nearest reference, motion estimation's errors and vectors for the block and its quadrants, and what the partitions tried so far cost. Inference is integer (`Nn/nn_model.hpp`), so the stream does not depend on the machine or the thread count.

The model prunes after the preset's rules. A partition that a preset rule removed is never tried, and the preset's exits after NONE still apply.

No preset asks this model by default. From preset 6 on, the joint nets of the next section decide instead. With `partition_net` at 0 the integer model answers again: `--speed-feature partition_net=0 --speed-feature partition_model@intra=0 --speed-feature partition_model@inter=3` is the setting that presets 6 to 8 had before the nets. Higher levels and the intra model save more on most clips, but a held-out animation clip with a fast pan loses more than 1.5% in SSIMULACRA2 with them: its key pictures hold most of its bits, and its inter pictures predict poorly from references coded with larger blocks. The labels come from preset 8, whose partition rules presets 6 and 7 share. Presets 9 and up use other rules (one binary split per square on intra pictures, among others), and the integer model fitted to preset 8 loses more there than it saves.

## The joint partition nets

From preset 6 on, two float networks choose the partitions that a block tries (`Codec/partition_net.hpp`): one for intra pictures and one for inter pictures. They are embedded in the library (`Nn/models/partition_joint_intra.nynn` and `partition_joint_inter.nynn`).

A net reads the 56 inputs of the integer model and five values of the picture: intra or inter, temporal layer, quantizer index, rate multiplier and whether the picture is coded as screen content. It answers for all the partitions of a block at once, with one value each for NONE, HORZ, VERT and SPLIT: the logarithm of the chance that the partition costs about as little as the best one of a search that tries them all. The search asks twice for a block:

1. Before anything of the block is searched.
2. Once PARTITION_NONE is coded. The inputs then hold what NONE cost, its coefficients and its errors in the four quadrants.

After each answer the search keeps the likeliest partitions whose chances reach a mass together, and leaves the others out. The likeliest partition is always tried.

`partition_model` sets the mass. Levels 1 to 16 are 0.9995, 0.999, 0.998, 0.995, 0.99, 0.98, 0.97, 0.95, 0.93, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5 and 0. Level 16 tries the likeliest partition alone. The first answer is more careful: it leaves out a quarter of what the level's mass does, because leaving NONE out also forgoes what NONE's outcome tells the second answer.

`partition_net` sets what the net replaces:

| Level | Meaning |
|---|---|
| 0 | The integer model answers where `partition_model` asks. |
| 1 | The net answers, beside the preset's rules. |
| 2 | The net also decides in place of the stop after a NONE without coefficients (`partition_early_exit`) and of the choice of rectangles by motion (`partition_rect_motion`). |
| 3 | The net also decides in place of the choice of shapes by the luma gradient (`partition_shape_pruning`) and of the depth bounds (`partition_refinement` up to level 3). |

Presets 6 to 13 use `partition_net` 2 with `partition_model` 12 on intra pictures and `partition_net` 3 with `partition_model` 16 on inter pictures. Intra pictures keep more because an error in a key picture reaches every picture that predicts from it.

The nets were fitted on camera material. On inter pictures of screen content no net is asked, and the preset's rules decide alone.

Most of the inter net's inputs are the matches of the motion estimation before the search. An inter picture that runs none (`motion_search_level` 0) asks no net either. Pictures that no other picture predicts from run one level less than the preset's, so presets 11 to 13 use `motion_search_level` 2, as presets 7 to 10 do. With level 1 those pictures ran no estimation, and the net lost 7% in PSNR-Y there.

`--speed-feature partition_model=0` turns the nets and the integer model off.

### Sizes

| Net | Hidden layers | File |
|---|---|---|
| Intra | 32, 16 | 12 980 bytes |
| Inter | 96, 48 | 49 204 bytes |

At preset 8 the two inferences per block take about 2.3% of the encoder's instructions.

### Reproducibility

Inference is in float, so `SequenceControl::reproducibility()` reports a run that asks a net as not reproducible. Two properties still hold on one build of the encoder:

- The stream is the same for every thread count.
- The stream is the same at every CPU level. `nn_dot_f32` (`Nn/nn_kernels.hpp`) fuses each product into one of 32 partial sums and folds them in a fixed order, and the AVX2 and AVX-512 kernels keep that order.

Another compiler or C library can round `exp` and `log2` differently, and the stream can then differ.

### Training

The nets were fitted outside this repository. The labels are searches of preset 8 with the replaced rules off, which try every proposed partition to the end. A second set of labels was recorded while the fitted net made the decisions, so the net also learned from the blocks that its own choices reach.

The training clips are from BVI-AOM, UVG and the Xiph collection. BVI-AOM is licensed for research and may not be distributed for a charge. Check that licence before shipping these weights in a product.

`tools/nn_export.py partition-nets` writes the digest of the two files (`Nn/models/partition_nets_digest.hpp`) and the test vectors (`test/Codec/vectors/partition_nets.svnt`). Run it after replacing a net.

### Measurements

Eight clips of 48 pictures at QPs 105, 125, 145 and 165 with one thread, against the same preset before the nets: the integer model at level 3 on inter pictures at presets 6 to 8, and no partition model from preset 9 on. The instructions are the encoder's. A negative BD-rate means fewer bits at equal quality. The intervals are 90% bootstrap intervals over the clips.

| Preset | Instructions | SSIMULACRA2 BD-rate | PSNR-Y BD-rate |
|---|---|---|---|
| 6 | −35.28% [−40.74, −23.60] | −0.29% [−1.38, +0.85] | +0.17% [−0.28, +0.60] |
| 7 | −32.41% [−37.91, −22.02] | −1.03% [−2.00, +0.09] | +0.02% [−0.53, +0.54] |
| 8 | −19.36% [−22.77, −14.41] | −3.67% [−5.09, −2.26] | −2.63% [−3.65, −1.62] |
| 9 | −13.23% [−19.30, −5.58] | −3.88% [−7.09, −1.09] | −3.06% [−4.38, −1.68] |
| 10 | −12.57% [−17.79, −5.71] | −3.93% [−6.53, −1.47] | −1.94% [−2.65, −1.13] |
| 11 | −10.88% [−16.93, −1.27] | −4.12% [−7.59, −1.12] | −2.82% [−4.44, −1.64] |
| 12 | −11.16% [−18.31, −0.32] | −1.18% [−2.99, +0.34] | −0.10% [−1.46, +1.24] |
| 13 | −7.28% [−13.32, +1.98] | −4.08% [−8.11, −0.52] | −3.03% [−7.16, −0.37] |

Every preset is faster at equal or better quality over the set. The labels come from preset 8, and these levels were chosen at presets 6 and 8.

At presets 11 to 13 the rows include the step of `motion_search_level` from 1 to 2. Without the nets that step alone is +1.65% instructions for −1.33% in SSIMULACRA2 at preset 11, −0.82% for +0.92% at preset 12 and −3.73% for +1.31% at preset 13. Three things to know about these presets:

- The saving at preset 13 is not outside its interval.
- Three clips (browser, seminar and stardew) take 4% to 13% more instructions: the estimation runs on more pictures, and on screen content the inter net is not asked. Their rate changes by −5.9% to +3.0%.
- Single clips lose at presets 12 and 13: steel_bridge +2.05% and +3.74% in SSIMULACRA2, stardew +1.98% at preset 12, browser +2.98% at preset 13.

Against the same preset with no partition model (`--speed-feature partition_model=0`), preset 6 takes 45.04% fewer instructions at +0.10% [−0.98, +1.23] in SSIMULACRA2, and preset 8 takes 25.31% fewer at −3.29% [−4.55, −2.03].

## Pipeline

Training needs NumPy and PyTorch. The training clips and the label files stay outside git.

1. Clips. `tools/train/clips.py fetch DIR` downloads the clips of its manifest from media.xiph.org with ffmpeg and stores a short 10-bit excerpt of each. The clips under `test/Sources/variety` and `test/Sources/aomctc` are evaluation clips and are never training data. `VALIDATION` in the manifest names the training clips held out of the fit.
2. Labels. `tools/train/labels.py record OUT` encodes each clip at two QPs with `--search-labels`. A sample of the superblocks searches every partition the preset proposes to the end, with no cost bound and no exit after NONE, and writes one row per block: the model inputs, the cost of each partition, and how long each took (`Codec/search_labels.hpp`). The other superblocks run the preset's search with `partition_model` at 0, so the sampled ones have the neighbours of a real encode and the rows do not depend on an earlier model. A stream from a labelling run differs from the normal one.
3. Check. `tools/train/partition.py check OUT` verifies that the trees are complete and that the tool computes the inputs exactly as the encoder wrote them.
4. Train. `tools/train/partition.py train OUT MODEL.npz --pictures inter` fits the model. The loss for a partition with regret `r` and work `w` at score `s` is `r * softplus(-s) + w * softplus(s)`, which is smallest at `s = ln(E[r] / E[w])`. Regret is how much the best remaining partition costs more than this one. The first fit draws its search states from the recorded trees with earlier partitions left out at random. `--rollout MODEL.npz` draws them under a fitted model instead, so that the next fit sees the states that model leads to.
5. Curve. `tools/train/partition.py curve OUT MODEL.npz` replays the recorded trees of the validation clips under the model at a range of thresholds. It prints the regret (bits lost against the preset's search, in percent) and the work (search time of the blocks still reached, in percent of the preset's). This is the offline trade-off, and it comes before any encode.
6. Export. `tools/train/partition.py export MODEL.npz OUT partition_inter` quantises the model with `tools/nn_export.py`, writes `Source/Lib/Nn/models/partition_inter.nynn` and the digest header beside it, and reports how far the integer scores are from the float ones. The library embeds the files (`Nn/search_models.hpp`).

A change to the inputs needs a new feature-set name in `learned_partition.hpp` and in `partition.py`, new labels and a new fit. A change to the preset's partition rules changes which partitions the model is asked about, so the curve should be measured again.

## Reading the offline curve

The replay follows the search: a block's cost under the model uses the costs its sub-blocks have under the model, and work counts each block once however many partitions reach it. Two things differ from an encode. A percent of regret is a percent of rate-distortion cost, and the BD-rate loss is about three times that, because rate is about a third of the cost. A percent of work is a percent of the partition search, which is a part of the encode. The curve ranks models and thresholds. The ladder levels come from encodes.
