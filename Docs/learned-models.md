# Decision models trained on this encoder

The search asks small integer networks which candidates are worth their work. The networks under `Source/Lib/Nn/models/` are trained on this encoder's own searches. This page describes the pipeline that makes them. The models that came with AVM (`Nn/avm_models.hpp`) are a separate set.

## What a model answers

The partition model (`Codec/learned_partition.hpp`) is asked before each partition of a block that the preset proposes: NONE, HORZ, VERT or SPLIT. It answers with one score. The score is the natural logarithm of the expected loss from leaving the partition out, per unit of search work that leaving it out saves. The search leaves a partition out when the score is below a threshold. `partition_model` sets the threshold: level 0 does not ask, and each further level accepts about 1.28 times the loss per saving of the level before.

Loss and work have units that make one threshold meaningful on every clip:

- Loss is rate-distortion cost divided by the rate multiplier of the picture. That makes it a number of bits, so a loss on a picture that many others refer to weighs as much as the encoder's own lambdas say it should.
- Work is search time.
- Both are divided by the clip's average per luma sample.

There is one model for intra pictures and one for inter pictures. Each has 56 inputs, two hidden layers of 32 and 16 units and 2369 parameters. The inputs are integers that the search computes the same way on every machine: block geometry, quantizer, temporal layer, source variance and gradients, the sizes of the neighbours and of the block in the nearest reference, motion estimation's errors and vectors for the block and its quadrants, and what the partitions tried so far cost. Inference is integer (`Nn/nn_model.hpp`), so the stream does not depend on the machine or the thread count.

The model prunes after the preset's rules. A partition that a preset rule removed is never tried, and the preset's exits after NONE still apply.

The ladder turns the model on at presets 6 to 8, at level 3 on inter pictures only. Higher levels and the intra model save more on most clips, but a held-out animation clip with a fast pan loses more than 1.5% in SSIMULACRA2 with them: its key pictures hold most of its bits, and its inter pictures predict poorly from references coded with larger blocks. Use `--speed-feature partition_model@inter=5` and `--speed-feature partition_model@intra=3` to try the faster setting. The labels come from preset 8, whose partition rules presets 6 and 7 share. Presets 9 and up use other rules (one binary split per square on intra pictures, among others), and the model fitted to preset 8 loses more there than it saves. Those presets need labels of their own.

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
