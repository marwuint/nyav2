# Research notes for learned encoder tools

This page collects published work that could be used in this encoder, with where the code and data are. It is a reading list with judgements, not a description of what the encoder does; `Docs/learned-models.md` describes that.

Most entries were read from abstracts, summaries or source code, not from a full reading of the paper. An entry marked (code) was checked against the released source. Treat every number as the authors' claim until it is reproduced here.

A tool is usable here only if it changes no bitstream syntax and no decoder behaviour. Tools that need a decoder change are listed for their method, not for themselves.

## Decisions taken

- Models are trained in half precision floating point. There is no integer or quantisation-aware training. A model is quantised afterwards only if that proves necessary.
- Learned policies do not have to give bit-identical output for now. The encoder with its models off stays deterministic.

## Where a model could pay

Shares of preset 8 instructions on one 1080p clip, as a guide to what is worth a model:

| Stage | Share | Published learned replacement |
|---|---|---|
| Partition search | about half of inter pictures | Many, below |
| Temporal filter | 10.0% | None found |
| Temporal dependency analysis | 8.8% | None found |
| CDEF search | 4.6% | None found |

No published model predicts CDEF, loop restoration or adaptive loop filter parameters in place of the search. That is open ground, not a sign that it does not work.

## Partition prediction

**Partition maps for inter pictures** (arXiv 2504.18398; code `github.com/ustcivclab/IPM`, no licence file) (code). One network pass per picture predicts a quadtree depth map on a coarse grid, then a mask that says where further splits are worth trying, then depth and direction per level.

- Inputs: 48 channels. Luma features (32), residual against the two nearest references (8), and vector magnitude and angle for both references (8). QP enters through a channel-attention layer.
- Network: a stack of three hourglass blocks with 64 features. Stages are trained in order with the earlier ones frozen. L1 loss on depth with more weight on deeper labels; weighted binary cross-entropy for the mask. Adam at 1e-3, decayed by 0.98 per epoch; flips as the only augmentation.
- Use of the output: two thresholds on the mask probability. Below the low one the splits are skipped, above the high one the prediction is applied, and between them the normal search runs. The middle band is what keeps the loss low.
- Claimed on VTM-10, random access: 44% of encode time for 1.66%, 51% for 2.12%.
- Labels are the reference encoder's own decisions at four QPs on BVI-DVC, TVD and UVG.
- The repository holds pretrained weights (15 to 45 MB per network) and a trainer, but the label pipeline does not run as shipped. Use it as a design reference.

**Earlier and related work from the same line**

- Partition maps for intra pictures (IEEE TIP 2023; code `github.com/AolinFeng/PMP-VVC-TIP2023`) (code): 68×68 luma input, one model per QP, L1 loss.
- Token sparsification with a small vision transformer (MMSP 2024; code `github.com/ustc-ivclab/EPM`) (code): training script does not run as shipped.
- Motion-field network (arXiv 2310.13838; code and weights `github.com/Simon123123/MSMVF_VVC_TIP2023`, BSD): inputs are the source and residual block, QP, temporal layer and a multi-scale vector field. Claimed 16.5 to 60.2% for 0.44 to 4.59%.
- Light network on pixels, residual and 4×4 vectors (arXiv 2312.10567): an 8×8 grid of depths per block, claimed 17 to 30% for 0.37 to 1.18% with 0.21% inference overhead. No code.
- Transformer with temporal structure (IEEE document 10857954): claimed 47 to 56%. Not read.
- A survey of partition acceleration (arXiv 2605.21526). Not read.

**What other encoders ship** (code)

- libaom: small fully connected networks in floating point with 4 to 31 hand-made inputs, for partition pruning, early termination, transform type pruning per direction, transform split on 8×8 intra blocks, intra mode pruning from a 32-bin gradient histogram, and motion vector precision. No training code in the tree.
- AVM: a split-pruning model that is on by default, in a table of 104 rows of block size, model, low threshold, high threshold and QP range. Above the high threshold the partition is forced, below the low one it is pruned. There is also a plain network with 38 inputs (mostly the gradient histogram), hidden layers of 64 and 32, and four outputs.
- SVT-AV1: no trained model anywhere in its source.

**Fit here.** A per-picture network fed from lookahead data (source, motion-compensated error, lookahead vectors, QP, temporal layer) can act as a teacher for the partition model, or as a prior that it reads. The two-threshold band and the gradient histogram input are both absent here.

## Training methods for small models

The partition model already weights each example by the loss of a wrong skip and the work of a wrong keep, and replays recorded searches under the model with exploration. The following are not in it yet.

1. **Teacher and student** (arXiv 1503.02531, 1412.6550). Train a large model that sees what the small one cannot: pixels around the block, the lookahead vectors of the whole superblock, the final trees of the neighbours. Fit the small model to the teacher's scores as well as to the labels. The gain is largest where labels are near ties.
2. **Thresholds with a bound** (arXiv 2208.02814; code `github.com/aangelopoulos/conformal-risk`) (code). With n calibration samples and a loss bounded by B that is monotone in the threshold, take the most aggressive threshold for which `(n/(n+1)) * mean_loss + B/(n+1) <= target`. The calibration clips have to be exchangeable with the clips in use.
3. **Input encoding** (arXiv 2203.05556; code `github.com/yandex-research/rtdl-num-embeddings`) (code). Replace each input by up to 48 components, one per bin, with bin edges from quantiles or from a small decision tree on the target. Component k is `clamp((x - edge_k) / width_k, 0, 1)`. The alternative (arXiv 2407.04491) is a robust scale by the median and interquartile range followed by the smooth clip `x / sqrt(1 + x^2/9)`.
4. **One model for all presets and QPs.** Feed the speed level as an input whose path has non-negative weights, so a higher level never prunes less. This removes the need for labels and a model pair per preset.
5. **Shared-weight ensembles** (arXiv 2410.24210; code `github.com/yandex-research/tabm`) (code). k members share each weight matrix and differ by per-member scale vectors. The members cannot be merged into one network, so the average has to be distilled.
6. **Baseline to beat first.** Gradient-boosted trees remain strong on tabular inputs of this size (arXiv 2207.08815).
7. **Label hygiene.** Drop or down-weight examples whose options differ by less than the noise of the search. Split training and validation by source clip, never by picture.
8. **Automated tuning of thresholds** across a whole preset ladder (stochastic approximation, Bayesian optimisation) is an alternative to more models.

Not worth trying at this size: binary or ternary weights, Kolmogorov-Arnold networks.

The trainer for chess evaluation networks (`github.com/official-stockfish/nnue-pytorch`) (code) is the fullest public recipe for small networks evaluated millions of times a second. The parts that do not depend on integers: each hidden layer receives both the clipped value and its square; training data is filtered to the states deployment sees; AdamW at about 4e-4 with a decay of 0.992 per epoch. Its integer recipe (weight clipping every step, rounding in the training loop, export that fails on overflow) is set aside by the decision above.

## Tables in place of networks

**Look-up-table loop filter** (arXiv 2407.10926 and 2509.09494; code `github.com/milkbrotherli/LUT-family`, MIT, luma only) (code). The filter itself needs a decoder change, claimed 0.82 to 0.85% luma on VTM-11. The pipeline is general and is what matters here:

1. Train a small network whose every unit sees four samples: a 2×2 block, a dilated 2×2 on a 3×3, or an L-shaped set. Outputs are summed over four rotations, and units are cascaded to a 17×17 reach.
2. Tabulate each unit on a grid of 17 levels per input (the top four bits of an 8-bit value): 17^4 = 83,521 entries of one byte.
3. At run time, look up the 16 corners and interpolate with the low four bits along the simplex chosen by their order. Weights are integers that sum to 16.
4. Fine-tune the table entries themselves as parameters with a straight-through rounding.
5. Compact the table: keep full resolution only where the four inputs are within a band of each other, and a grid of half the resolution elsewhere. That is about 13% of the size.

Training uses mean squared error, Adam from 1e-3 to 1e-4 on a cosine schedule, 400,000 iterations, batch 32, 64×64 crops, on BVI-DVC and DIV2K with one model per QP. Two defects in the released code: the top grid point is taken at 255 instead of 256, and the default width in the training command does not match the transfer script.

**Fit here.** Any function of four quantised inputs can be tabulated this way. Candidates are a source pre-filter, the per-pixel weights of the temporal filter, and a CDEF strength estimate from local patterns.

**Fixed-point inference library of the JVET neural coding software** (`vcgit.hhi.fraunhofer.de/jvet-ahg-nnvc/sadl`) (code). One power-of-two shift per tensor, 16-bit values with 32-bit sums, a debug build that widens sums and counts overflows, and a test that compares outputs exactly. Relevant only if a model is quantised later.

## Motion

**Uniformly accelerated motion** (arXiv 2407.11541). A closed form, no network. In the paper it changes the decoder and gains 0.13% in low delay. Here it can only supply one more start point for motion search. With vector mv0 over interval T0, then mv1 over T1, and a target interval T2:

```
a    = 2 * (mv1*T0 - mv0*T1) / (T0 * T1 * (T0 + T1))
v0   = (mv0 - a*T0*T0/2) / T0
seed = v0*T2 + a*(T0 + T1)*T2 + a*T2*T2/2
```

The formula was derived from a summary. Check the sign convention against equations 8 and 9 of the paper before use.

Other inter prediction work from the same group changes the decoder: object segmentation for prediction (arXiv 2403.11694), global homography compensation, and a four-parameter affine model (arXiv 1702.06297). Flow networks that seed block search are described in arXiv 2207.05565 and 2007.11948.

## Quality per bit without a decoder change

- **QP map distilled from a learned image codec** (arXiv 2510.10970, after an ICIP 2021 paper). A small network predicts a quantisation step per block, taught by a learned codec trained on a perceptual loss. Per 64×64 block, `QP_k = QP + 3 * log2(lambda_k / lambda)`, with lambda_k from the block's share of the teacher's bits. Claimed over 11% in MS-SSIM on VVC intra. Teacher code at `github.com/fvc-sg/NIC`.
- **Rate-distortion multiplier per clip** (arXiv 2204.09055, 2204.08966; x265 and VP9). One global factor of 0.786 on lambda gained 0.63%; a search per clip gained 1.87% on average. A sweep here needs no new code.
- **Learned rate-distortion quantisation** (arXiv 2012.06380). A network predicts -1, 0 or +1 for each level from the coefficients and the plainly quantised levels. Labels come from the encoder's own optimisation, refined by a greedy search. It reaches 45% of the full gain at low cost. No code.
- **Linear rate model for residuals** (arXiv 2202.07369). Rate as a weighted sum of four features per 4×4 sub-block: the count of non-zero levels, the sum of log2 of the levels and two position terms. The fitted weights are not in the paper. A candidate for a cheaper rate estimate inside search.
- **Pre- and post-filters trained through a codec proxy** (arXiv 2303.11473, 2402.05887; code `github.com/google/sandwiched_compression`, Apache-2.0, no weights) (code). The proxy rounds with a straight-through estimator and estimates rate as `a * sum(log(1 + |x| / step))` over 8×8 DCT blocks. The small pre-filter has about 57,000 parameters. Pre-filters can raise VMAF without raising quality (arXiv 2107.04510), so such work has to be judged on more than one metric.
- **Frame-level rate control with a content-adaptive model** (IEEE TMM 2024, DOI 10.1109/TMM.2024.3358063). A quadratic rate-distortion model per frame, claimed 0.35 to 0.65% over the reference rate control.
- **Learned rate-distortion cost prediction for screen content** (IEEE TCSVT 2023). Networks predict the cost of screen content modes in place of trial encodes.
- **Closed-form rules to keep as baselines.** The variance-based adaptive quantisation of x264: `qp_adj = strength * (log2(max(energy, 1)) - (14.427 + 2*(depth - 8)))`. The 8×8 variance activity mask of rav1e.
- **Reuse across QPs** (arXiv 2510.14645). Block depths from an encode at one QP bound the search at another: 11.7% for under 0.6%.

## Not usable

- Whole learned codecs (Uni-LVC, arXiv 2603.05756; the DCVC family): tens of millions of parameters on a GPU and their own bitstream. Their training data lists are useful.
- The neural tools of ECM and of the JVET neural coding software: loop filters and intra prediction that run in the decoder (design paper arXiv 2309.05846). Their filters are trained in stages, with data regenerated under the current model between stages, which is the same idea as replaying searches under the model here.
- No learned component was found in published descriptions of VVenC, x265, uvg266 or the commercial VVC encoders.

## Training data

All of these are for research use; several forbid commercial use. Check the terms before weights trained on them are published.

| Set | Content | Access | Terms |
|---|---|---|---|
| BVI-AOM (arXiv 2408.03265) | 956 clips of 64 frames, 10-bit 4:2:0, 480×272 to 3840×2176, lossless H.264 in Matroska, 113 GB | Direct, Netflix open content bucket, `bvi_aom_dataset/` | Per source; no distribution for a charge |
| UVG | 16 sequences at 3840×2160, 8- and 10-bit raw; eight 10-bit files confirmed, 27 GB | Direct, `ultravideo.fi` | CC BY-NC 3.0 |
| BVI-DVC | 800 clips, 10-bit 4:2:0, 270p to 2160p, 86 GB | Request form, University of Bristol | Non-commercial |
| Tencent Video Dataset | 86 sequences of 65 frames at 3840×2160, 8-bit, about 20 GB | Accept the terms on the page | Research and standardisation |
| AOM common test sets | 13 groups, about 220 files in Y4M | Direct, `media.xiph.org/video/aomctc/test_set/` | Per sequence |
| DIV2K | 1000 images at 2K, PNG | Direct | Academic research |
| Vimeo-90k, LAVIB, YouTube-UGC | Large, but decoded from lossy video | Direct | Mixed |

The last row is unsuitable as ground truth for an encoder: the sources already carry another encoder's artefacts. The 8-bit sets are a weaker fit than the 10-bit ones, since 10-bit is the main target here.

The JVET neural coding group trains on BVI-DVC, the Tencent set and DIV2K. AOMedia has no mandated training set; BVI-AOM was built for that purpose.

Local copies, when present, are under `test/Sources/train/` (data) and `out/research/repos/` (read-only clones of the repositories above). Neither is tracked.

## Order of work suggested by this survey

1. A per-picture teacher network on lookahead data, and distillation into the partition model.
2. The two-threshold band, with thresholds set by the bound above.
3. Binned inputs and the gradient histogram for the partition model; one model across presets.
4. A sweep of the rate-distortion multiplier per clip, and the acceleration seed in motion search. Both are small.
5. A table or small model for CDEF strengths and for the temporal filter.
6. The distilled QP map and the pre-filter, with the slowest preset.
