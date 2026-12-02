# Pre-specification v8 (for freeze): controlled degradations as a test of the omission mechanism

v1 to v4 applied the partner's first four reviews. v5 closed the open items (estimators named and verified, texture scale derived, estimator validation and cross-sensitivity matrix run in three passes without model output, timing measured). v6 applied the fifth review (status line, triangulation scope, shared failure mode of the two nulls, resolution-rule justification). v7 applied the sixth (provenance record, zero-variance photographs, K sensitivity analysis, text). v8 applies the seventh (dose selection for the sensitivity H3; R and I in section 8). Changes are listed at the end.

**Status: DRAFT, not frozen. No model output on a degraded image has been computed.** The pre-freeze work that has been computed is image statistics (estimator validation, cross-sensitivity matrix, texture scale), timing, and design tables from existing in-source outputs on undegraded images (seed noise, false-call counts); none of it involves the outcome under test. For review by Far and the partner. Freezing records the SHA-256 and UTC time in `PRESPEC.sha256`, as in the quiet-failure study; no result file may be older.

**Question.** When the image a learned crack detector sees is degraded in a known, graded way, does the detector fail by omission or by commission as the mechanism in the quiet-failure pilot predicts, and do the label-free signals behave accordingly? Second, can a dose-response measured under known degradation predict how the real held-out sources behave?

---

## 0. What has already been seen, and what is confirmatory

Seen before this document:
- All results of the POD study, the consequence study and the quiet-failure pilot (RESULTS v9), including the omission mechanism (pre-specified H3a; exploratory E4, E11, E12, E12b, Masonry) and the failed cancellation check E12.
- Per-source colour and file-format facts (section 1.3), measured on 30 test images per source before v0.
- Computed during drafting (v2 to v5), all from images or from existing in-source outputs on undegraded images:
  - seed-noise and false-call-resolution tables from the in-source models' existing outputs on undegraded test images (`results/design/`, quiet-failure repository);
  - the texture scale, from 1,145 validation images (section 3.3);
  - three passes of estimator validation and the cross-sensitivity matrix, from 280 test images at every dose of every family (section 3.4), including the real sources' undegraded image statistics;
  - the timing smoke run, which ran one in-source model on degraded images but scored, kept and wrote nothing (section 9).

Not yet seen: **any model output on a degraded image that has been scored, summarised or inspected.**

**The revisions could not have been steered by the outcome.** The estimators and dose ladders were revised three times (section 3.4) against image statistics measured on test images, and at no point in that process was any model output computed on a degraded image, except the timing run, which discarded its outputs unread by construction. The three-pass history is therefore evidence that the design was fixed on image properties alone, and it is recorded in full for that reason.

**In-source, not held-out.** Most of the striking numbers in the pilot are held-out-model numbers (for example, Masonry's failing photographs with no false calls). This study runs entirely on in-source models, so every predicted sign, threshold or baseline inherited from the pilot has been checked against in-source values: the prevalence rule of 6.3 reflects that few photographs fail at dose 0 in-source, the false-call baselines in 6.4 are in-source values, and the remark that Masonry carries most of N1's power rests on colour, a property of the images rather than of the models.

Confirmatory structure, stated plainly:
- The mechanism hypotheses (H1, H2) were formed on the pilot's observational data. This study tests them **experimentally**, on outputs that do not yet exist. That is where the confirmatory weight sits.
- The triangulation step (H4) is confirmatory in direction only; with seven real sources it carries no inferential claim at source level (section 7).

## 1. Data, models and fixed inputs

### 1.1 Models (no training)
The 40 checkpoints of the POD study (U-Net, ResNet34 encoder; seeds 20261126 to 20261130).
- **The in-source models only** (`all_sources`, 5 seeds). Each test source was seen in training, so any change under degradation is attributable to the degradation, not to source shift.
- The interaction of degradation with source shift (the 35 held-out models) is **not** part of this study. It would cost seven times the compute and enlarge the test family for a secondary question; it is deferred to a separate pre-specification, where the handling of T = 1 on a logit scale must be fixed in advance (total omission makes T exactly 1, as on nine GAPS384 photographs in the pilot).

### 1.2 Images
The test sets of the seven sources: 237 parent photographs (CFD 24, Ceramic 20, Crack500 93, DeepCrack 27, GAPS384 44, Masonry 17, Volker 12), all images, no exclusions. Ground truth, crack definition and hit rule exactly as in the POD study (coverage rule, tau 0.5 primary and 0.25 secondary, link radius 3).

### 1.3 Facts that constrain the design (measured, 30 images per source)
- All images are stored as PNG in CrackSeg9k. Compression applied to the original photographs before the dataset was assembled is unknown.
- GAPS384 is greyscale (30 of 30 images with no chroma). CFD and DeepCrack are weakly coloured (mean channel spread about 9 to 10 grey levels); Ceramic, Crack500 and Volker are moderate (13 to 21); Masonry is strongly coloured (74).
- Training augmentation was flips, quarter-turn rotations and mild brightness and contrast changes. Any family that overlaps the training augmentation must be dosed beyond its training range, and the overlap is stated per family below.

### 1.4 Reproduction gate
Dose 0 of every family **returns the original image array untouched; it does not pass through the transform chain as an identity.** Dose 0 must reproduce the stored POD masks exactly (as gate G1 of the pilot, which passed 9,710 of 9,710). Any mismatch stops the study before analysis.

Separately, for each family the maximum absolute pixel deviation of an identity round trip through its conversion path (for example RGB to CIELAB and back at zero rotation; JPEG at quality 100) is measured and reported, so that a conversion artefact is a reported number rather than a hidden effect.

## 2. Perturbation families

Each family is applied to the image before the model's own preprocessing, deterministically (fixed per-image random seed for the stochastic families, recorded). Doses are defined in section 3.

| Code | Family | Implementation (to be fixed in code before freeze) | Training overlap | Dose recoverable from a real image? |
|---|---|---|---|---|
| B | Optical blur | Gaussian kernel on all channels | none | yes (blur estimator) |
| C | Contrast reduction | luminance compressed linearly toward its image mean | mild contrast augmentation in training: doses start beyond its range | yes (RMS contrast) |
| X | Texture noise | spatially correlated Gaussian noise added to CIELAB L*, filter sigma 1.5 px (derived, section 3.3) | none | **no in practice**: grain-scale noise and blur move the same spatial frequencies in opposite directions, so no single-image statistic separates them (validation, section 3.4); X is mechanism-only, like R |
| I | Illumination gradient | smooth multiplicative shading field (low-order polynomial) | brightness augmentation was global, not spatial | yes (low-frequency luminance variance) |
| R | Resolution loss | downsample then upsample to the original size | none | **no**: most sources do not report pixels per millimetre, so R is mechanism-only |
| N1 | Chroma rotation (predicted null) | rotate the a*b* plane in CIELAB, L* held fixed; **colour sources only** (all except GAPS384) | none | not applicable |
| N2 | JPEG re-encoding (predicted null at high quality) | encode and decode at quality q with 4:2:0 chroma subsampling (the common default in camera and inspection pipelines) | none | not used |

Notes stated now:
- In this document **T always means the missed fraction of crack length** (the outcome, as in the pilot). The texture-noise family is **X**.
- **N1 must report gamut clipping.** Converting back to RGB can clip out-of-gamut pixels and change luminance slightly; the share of clipped pixels per image and the resulting L* change are reported, and images where the mean absolute L* change exceeds 0.5 are listed. CFD and DeepCrack are weakly coloured, so N1 has real power mainly on Masonry, which is also the source that carries the omission result. **N1 is reported per source, and a non-null confined to Masonry is reported as a Masonry finding, not as general colour dependence.**
- **N1 and N2 are not independent controls.** The study's JPEG setting subsamples chroma (4:2:0) at every quality, so if the detector uses chroma, N1 and N2 at q 95 fail for the same reason. A clean result on both is reported as **one** finding (the models are luminance-driven), not as two independent pieces of evidence.
- **N2 starts from lossless PNG.** The null at high quality is predicted relative to the stored images, not to the unknown original compression.
- **R is reported as mechanism evidence only**; it is excluded from triangulation (H4).

## 3. Doses

### 3.1 Index by the measured statistic, not by the parameter
For the recoverable families (B, C, I), each dose is indexed by the **measured image statistic** on the degraded image, because in a real source the statistic is the only thing that can be observed. The perturbation parameter (kernel width, compression factor, noise amplitude) is recorded but is not the analysis axis.

Statistics (content-robust estimators, chosen because raw sharpness measures such as Laplacian variance confound blur with surface texture):
All on luminance Y = 0.299 R + 0.587 G + 0.114 B, H = image height (400 px).
- B: the no-reference blur metric of Crété, Dolmière, Ladret and Nicolas (2007), Proc SPIE 6492, 64920I, doi 10.1117/12.702790 (verified on Crossref). It compares the image's variation with that of a re-blurred copy, so it is normalised by the image's own content; range 0 (sharp) to 1.
- C: band-pass contrast: SD of (Y low-passed at sigma 6 px minus Y low-passed at sigma H/8) divided by mean(Y). The lower edge removes the texture-noise grain, the upper edge removes the illumination field.
- I: low-frequency ratio: variance of Y low-passed at sigma H/8 divided by the band-pass variance above. Invariant to linear contrast compression, because both terms scale by the square of the factor.
- X (computed and published for completeness, not used for triangulation): the noise estimator of Immerkær (1996), CVIU 64:300-302, doi 10.1006/cviu.1996.0060 (verified on Crossref), applied after low-pass and decimation at the texture scale.

**Estimator validation (before any model output is computed):** each statistic is computed on the test images at every dose of every family. It passes if **the median over images within each source** rises monotonically with its own family's dose on every source, with the share of individual images that violate monotonicity reported. This uses no model output.

**Cross-sensitivity matrix (published whatever it shows).** For every statistic, its median change under every family at every dose, per source. Each statistic is normalised to the range it spans over its own family's full dose ladder. For statistic i and every other family j, at each dose index k, the matrix reports r(i, j, k) = (median normalised change in statistic i under family j at dose index k) / (median normalised change in statistic i under its own family i at dose index k). Statistic i is flagged as non-specific if r(i, j, k) exceeds 0.5 for any j at any dose index above the lowest. Because both sides use the same dose index, dose scaling is visible in the matrix rather than hidden in a matching step. A flag attributable to dose scaling (one family's ladder harsher than another's) is fixed by rescaling that family's doses, not by changing the estimator; an estimator is replaced only if the flag persists after rescaling. The matrix is the evidence that each dose axis measures what it claims. An estimator that fails is replaced and the replacement recorded before freeze; the outcome of this check is reported.

**Role of the statistic.** The statistic index is used by the triangulation step (H4). The primary trend tests (section 6.2) use the **rank of the dose parameter**; because Spearman correlation is invariant to monotone relabelling, the two axes give the same primary test, and the statistic plays no part in it.

### 3.2 Dose ladders (fixed; in `src/validate.py`, hashed with this document)
- B Gaussian sigma (px): 0.75, 1.25, 2.0, 3.0, 4.0. (Sigma 6 was dropped in validation pass 2: the blur metric saturates and turns down beyond 4 on smooth sources, which was dose scaling, not an estimator fault.)
- C L* compression factor: 0.70, 0.55, 0.40, 0.28, 0.18. Training used a gain of 0.8 to 1.2 with an offset of plus or minus 0.08 (`seg_train.py`), so every dose lies beyond the training range.
- X amplitude (L* units): 3, 6, 10, 15, 22.
- I shading strength: 0.20, 0.40, 0.55, 0.70, 0.85. The shading ramp is aligned with each image's own low-frequency luminance gradient so that it adds to, rather than cancels, existing non-uniformity (pass 2 found random directions made the median non-monotonic).
- R resolution scale: 0.75, 0.50, 0.35, 0.25, 0.15.
- N1 rotation angle (degrees): 30, 60, 90, 135, 180. N2 quality: 95, 85, 70, 50, 30.

**Range rule for triangulation (replaces "beyond the pooled real-source range", which compared different sources' scales).** On every source, the ladders move their own statistic far beyond the source's baseline: contrast falls more than fivefold and the illumination ratio rises 13- to 44-fold. Triangulation predictions (section 7) are made only for statistic differences that lie within the span of the ladder measured on that source; nothing is extrapolated, and any source outside the span is reported as out of range.

### 3.3 Texture scale (derived, no model output)
Correlation length of background surface luminance (illumination removed by subtracting a sigma 16 px low-pass, annotated cracks dilated by 3 px replaced by the median), from the radial autocorrelation's 1/e point, median over the 1,145 validation images of all ten sources: 3.0 px (per source 1.0 to 8.0 px). For Gaussian-filtered white noise the autocorrelation falls to 1/e at twice the filter sigma, so the X filter sigma is **1.5 px**. Script `src/texture_scale.py`, output `results/texture_scale.json`.

### 3.4 Validation outcome (three passes, images only; reports in `results/validation*/`)
Sample: 40 test images per source (seed 20261202), 280 images, every dose of every family.
- Pass 1 (Crété, RMS contrast, Immerkær, low-frequency variance; B to sigma 6): non-monotonic medians on 5 source-family cells; 101 specificity flags. RMS contrast was raised by noise and shading; low-frequency variance moved with contrast compression; the blur metric saturated.
- Pass 2 (band-pass contrast at 3 px, low-frequency ratio, aligned shading, B to sigma 4): all medians monotonic; 40 flags, mostly band-pass contrast under noise and the noise statistic under blur and contrast.
- Pass 3 (band-pass lower edge 6 px; I ladder extended): **all within-source medians monotonic** (at most 30% of individual images out of order). Remaining flags: (a) the noise statistic under blur and contrast, which is why X is mechanism-only; (b) band-pass contrast under shading on the three smooth-surfaced sources CFD, GAPS384 and Volker (ratios 0.54 to 0.96).
- Null families and round trips on the 280 real images: N1 changes L* by a median of 0.07 per image (CFD 0.071 to Masonry 0.076); 2.4% of images exceed the 0.5 listing threshold and will be listed. N2 changes pixels by a mean of 0.22 grey levels at q 95 (0.18 at q 100), rising to 1.8 at q 85 and 4.2 at q 30. Identity round trips through the contrast (factor 1), chroma (0 degrees) and resolution (scale 1) paths are exact (maximum deviation 0).
- Decisions fixed now, before any model output: X and R are mechanism-only; **C is triangulated only on Ceramic, Crack500, DeepCrack and Masonry**, where it is specific; B is triangulated on all seven sources; I on all seven, within range. The full matrix (`cross_sensitivity_matrix.csv`) is published.

## 4. Measures

Per image, per model (seed), per dose; then aggregated per parent photograph as in the pilot (counts and areas pooled over the photograph's images, then the mean over seeds):
- **T**: missed fraction of crack length (primary outcome).
- **A**: predicted crack area, as a share of image area (the omission measure).
- **K**: number of false calls (indications with no ground truth within 3 px; the pilot's rule), per megapixel of crack-free area (the commission measure).
- Secondary: seed disagreement D and ATC-cc (do the label-free indicators track the degradation?).

## 5. Hypotheses and predicted signs

Signs are for the change from dose 0 to increasing dose. "flat or down" means the one-sided test for an increase must not succeed.

| Family | A (area) | K (false calls) | T (missed) | Mechanism |
|---|---|---|---|---|
| B blur | down | flat or down | up | omission |
| C contrast | down | flat or down | up | omission |
| R resolution | down | flat or down | up | omission (mechanism-only) |
| X texture noise | up | **up** | flat or up | commission |
| I illumination | two-sided (whole photograph) | two-sided (whole photograph) | up | partial omission; weakest prediction, directional on T only |
| N1 chroma | **null** | **null** | **null** | luminance-only detection |
| N2 JPEG, q 95 | **null** | **null** | **null** | no change at near-lossless |
| N2 JPEG, q 50 and 30 | down | two-sided | up | **exploratory and uncorrected**: outside the Holm family and outside the equivalence rule |

- **H1 (omission families):** B and C move A down and T up, with K not rising.
- **H2 (commission family):** X moves K up and A up.
- **H3 (the sign flip; the central result):** the within-source AUROC of the false-call rate for failing photographs (T > 0.5), computed as in the pilot's E9, is **below 0.5 under both B and C** and **above 0.5 under X**, at the doses selected by the prevalence rule of section 6.3. H3 is claimed only if all three hold. If exactly one of B and C holds together with X, the result is reported as partial support, naming the family that failed. This is the experimental version of the cancellation hypothesis that the pilot's E12 could not test on seven observational points.
- **H0 (predicted nulls):** N1 at every angle and N2 at q 95 change T, A and K by less than the equivalence margins of section 6.4. A non-null N1 means the models use surface colour, which is reported as a source-dependence finding, not as a failed control.
- **H4 (triangulation, recoverable families only):** see section 7.

## 6. Statistics

### 6.1 Unit and pairing
The unit is the parent photograph. Every dose is applied to the same photograph, so the design is **paired within photograph**: each photograph is its own control across doses. This is the main statistical advantage over the pilot's observational comparisons and is the reason the primary tests use within-photograph trends.

### 6.2 Primary test per family and measure: dose trend
For each photograph, the Spearman correlation between dose index (0 to 5) and the measure. **Where the measure is identical at all six doses (zero variance), the correlation is undefined and is set to 0**, the honest reading of no observed change; such photographs keep their weight. The number of zero-variance photographs is reported per source, family and measure (expected to be large for K on CFD, DeepCrack and Volker, and possible for T on photographs at 0 or 1 throughout). The family-level statistic is the mean of these per-photograph correlations within each source, combined across sources weighted by the number of photographs. Its null distribution comes from permuting dose labels within each photograph (20,000 permutations; exact one-sided p in the predicted direction; two-sided where the table says so). Intervals: stratified bootstrap over photographs (2,000 resamples, seed fixed in code).

One trend test per family and measure, rather than one test per dose. The confirmatory family is **five perturbation families (B, C, R, X, I) by three measures (A, K, T) = 15 trend tests, Holm-corrected together.** The predicted-null tests (N1, and N2 at q 95) are equivalence tests with a different question and a different decision rule (section 6.4) and are **not** in this Holm family. Per-dose effects are reported descriptively with intervals.

### 6.3 H3 sign flip
AUROC needs both failing and non-failing photographs. At the highest omission doses nearly every photograph may fail, and at dose 0 (in-source models) very few do, so a fixed pair of top doses could leave the test undefined.

**Dose selection rule (per family, fixed now):** use the two highest doses at which at least five of the seven sources have at least three photographs in each class (T > 0.5 and T <= 0.5). The source set is **fixed to the sources that meet the condition at both selected doses**, so the two doses are compared on the same sources. The selected doses and source set are reported. The rule conditions on T only and never looks at K, the measure under test. If no two doses meet the rule, H3 is reported as not testable for that family.

Statistic: within-source AUROC of K for T > 0.5 against T <= 0.5, averaged over the fixed source set weighted by photographs (as in the pilot's E9), at each selected dose; the test compares their mean with 0.5, one-sided in the predicted direction, with a bootstrap interval over photographs. Claim condition as in section 5: below 0.5 under **both** B and C, and above 0.5 under X.

### 6.4 Nulls tested by equivalence, not by non-significance
A non-significant trend is not evidence of no effect. N1 (every angle) and N2 at q 95 are tested by two one-sided tests on the paired change from dose 0, **per source**, on every source in the family's applicable set (N1: colour sources only). A null is declared observed for a source only if **all three** measures pass on that source (an intersection-union rule, conservative by construction, so no further multiplicity correction is applied; Holm is not applied because in an equivalence test the rejected hypothesis is "the effect is at least the margin", a different question from the confirmatory trend tests). The per-source outcome is reported for every source either way, and the null is described as general only if it holds on every source in the set.

**Margins: one per measure, the same on every source** (a margin that moved with the source would make the decision rule itself source-dependent, in a study about source dependence):
- **T: 0.02 absolute.** Two anchors external to this study agree: it is about the smallest per-source increase in missed length the POD study observed, and the median source's seed SD of in-source T is 0.024.
- **A: 5% relative to the source's dose-0 value.** About 1.7 times the median relative seed SD of in-source predicted area (2.9%), and below any effect the programme treats as real.
- **K: 10% relative to the source's dose-0 value.** The effects of interest are far larger (the pilot saw a roughly fifteenfold rise), and a 10% drift would not change any reading of a false-call warning.

The paired design is what makes tight margins reachable: the same five models score the clean and the degraded version of each photograph, so seed noise largely cancels in the tested change. The per-source seed SDs (`results/design/seed_noise_by_source.csv`) are reported beside the results as context only; they play no part in the decision rule.

**What an imprecise test can and cannot do.** In an equivalence test, imprecision cannot produce a pass: a wide interval does not fit inside the margin, so equivalence is simply not established. Such a cell is reported as **"equivalence not established"**, which is distinct from a non-null and is never counted as a pass. Vacuous passes arise only when a margin is large relative to the quantity's own baseline; v3 removed the absolute floor that allowed this. No precision pre-check is therefore needed for passability. (A derived precision bound was considered and rejected: computed from existing outputs, it uses the variation of the level across photographs, which the paired design removes, and it declared every one of the 21 source-by-measure cells untestable.)

**One resolution rule, for K only, stated as a judgement.** K is a count of discrete indications. Where 10% of a source's mean false-call count per seed on the in-source models is below 3 indications, one or two indications would decide the outcome in either direction, so the cell carries no information and is declared **untestable** in advance. The reason is stronger than coarseness. With counts this small the paired change is often exactly zero on every photograph, which gives a zero-width interval; a zero-width interval fits inside any margin, so it would pass vacuously. This is the one route to a vacuous pass that survives the removal of the absolute floor in v3, and the rule closes it. The threshold of 3 is where an observed lack of change stops being informative: below it, no change is the expected outcome whether or not the perturbation acts. The number itself remains a judgement. From `results/design/k_resolution_by_source.csv`: CFD 0.6, Volker 0.3 and DeepCrack 2.7 indications, so **K is untestable on CFD, DeepCrack and Volker**; Ceramic 8.2, Crack500 16.0, GAPS384 10.8 and Masonry 4.3 are testable. T and A are continuous and need no such rule.

A null is described as general only if it holds on every source that is testable for every measure; the untestable cells are listed beside it.

### 6.5 Sources
Every result is reported per source beside the combined value. Crack500 carries a large share of photographs, so every combined statistic is also reported without Crack500, as in the pilot's E7.

**K on K-testable sources only.** On CFD, DeepCrack and Volker most photographs will have zero-variance K (section 6.2), so they contribute correlations of 0 that pull the combined K trend toward zero. That is not neutral between the hypotheses: it makes H1's "K flat or down" easier to meet and H2's "K rises" harder. Every K result (trend tests, H3, equivalence) is therefore also reported on the K-testable sources only (Ceramic, Crack500, GAPS384, Masonry), as a sensitivity analysis beside the primary result. For H3 this sensitivity analysis **reuses the doses and source set selected by the primary rule of section 6.3, without re-selection**, so that the two results stay comparable and no second forking path is introduced.

## 7. Triangulation (H4)

For B (all seven sources), C (Ceramic, Crack500, DeepCrack and Masonry, where its statistic is specific) and I (all seven), within the ladder's measured span on each source (section 3.2):
1. Measure each family's statistic on the undegraded test images of every real source, and on the pooled training-source validation images.
2. From the in-source dose-response curves, predict each source's expected increase in T from the difference between its statistic and the training pool's.
3. Compare the predicted increases with the observed held-out minus in-source increase in missed length from the POD study.

Readout: per family, the Spearman correlation between predicted and observed increases across the sources the family is triangulated on: seven for B and I, **four for C**. These are descriptive only: with seven sources no inferential claim is made, as in the pilot's P4, and a rank correlation on four points carries no inferential weight at all (only 24 orderings exist), so for C the per-source predicted and observed values are reported and no correlation is interpreted. Also reported: the share of the observed increase that the degradation predictions account for. Real sources also differ in surface, crack morphology and annotation style, so only partial agreement is expected; the result is reported as how much of the source effect measurable image quality explains, whatever the outcome.

Two qualifications, stated now:
- **I is the adversarial case, not the representative one.** The shading field is aligned with each image's own low-frequency gradient (section 3.2), which real illumination non-uniformity is not. That fixes the statistic's monotonicity but makes the ladder unrepresentative of natural shading, so I's triangulation slope may be biased; the direction is not established in advance, though upward is plausible. I's triangulation is therefore reported as indicative only. The mechanism tests (H1 to H3) are unaffected, since they ask whether illumination can produce the predicted signs.
- **Triangulation works at source level, by design.** Up to 30% of individual images are out of order on the statistic-to-dose mapping (section 3.4), so the mapping is reliable for within-source medians and not for single images; triangulation uses source-level medians only, which is why that share does not weaken it.

## 8. What would count against the mechanism

Stated now, and reported whatever the outcome:
- If any of the omission families B, C or R raises K, or if texture noise lowers K, the omission/commission account of the pilot is contradicted for these models.
- Family I is the weakest prediction (directional on T only, section 5) and its triangulation is indicative only (section 7). Its prediction is too weak to falsify the mechanism: an I result that departs from the table is reported as such and does not count against the omission/commission account.
- If H3's sign flip does not appear, the pilot's reading of the false-call signal as cancelling across failure modes is not supported experimentally either, and the pilot's null stands without a mechanism.
- If N1 is not null, the models use colour; the paper reports that as a source-dependence result.

## 9. Code, outputs and integrity

New repository (outside OneDrive), as for the pilot: perturbation code with unit tests. Eleven tests pass. One exercises the study's own JPEG path (4:2:0): at q 100 it moves luminance by under 0.5 grey levels and by less than a third of the RGB change, which is the shared chroma failure mode of N1 and N2. A second JPEG test (4:4:4 at q 100, within one grey level on average) checks the encoder code path itself without subsampling; both are kept because one tests the study's setting and the other the code. The remaining tests: dose 0 returns the original object; each recoverable statistic monotonic in its family's parameter on synthetic images; N1 keeps L* change below 0.5; N1 at 0 degrees round-trips within one grey level; stochastic families are deterministic given the seed. Also in the repository: the estimator-validation report, the gate report, results with a manifest per output (code hash, PRESPEC hash, checkpoint hashes, package versions, device). Timing (smoke run, `results/smoke_timing.json`; one in-source model on CFD's 24 test images, all 35 doses, nothing scored, kept or written): 0.028 s per image per dose on the GPU, perturbation included. The full study (971 test images, 35 doses, 5 models) is therefore about 1.3 hours even recomputing perturbations per model.

## 10. Open items before freeze

All closed. Remaining step: approval of this version by Far, then freeze (SHA-256 and UTC time in `PRESPEC.sha256`), then gate (dose 0 reproduces the stored masks), then the study.

---

## Changes from v0 (partner's review, 2026-12-02)

1. H3 uses a pre-specified prevalence rule for dose selection with a fixed source set, instead of the two highest doses (which could leave AUROC undefined and change the source set with dose).
2. The texture-noise family is renamed X; T means only the missed fraction.
3. H3 requires both B and C (v0 said "and" in section 5 and "or" in 6.3); one of the two is reported as partial support.
4. The held-out interaction (H5) and its logit-scale question move to a separate study.
5. Family I is two-sided on A and K at whole-photograph level and directional on T only.
6. Section 3.1 states that the primary trend test uses the dose-parameter rank; the statistic index serves triangulation.
7. Dose 0 bypasses the transform chain; identity round-trip deviations are reported per family.
8. The Holm family is the 15 confirmatory trend tests; the null controls use an all-three-measures equivalence rule outside it.
9. N1 is reported per source; a non-null confined to Masonry is a Masonry finding.
10. Compute: in-source models only (5), not 40.

## Changes from v1 (partner's second review, 2026-12-02)

1. Equivalence is decided per source on every source in the applicable set; reporting level and decision level now agree.
2. Margins are derived: max(floor, 1 x the source's seed SD), with the seed SDs measured from existing in-source outputs. K is relative to each source's dose-0 value with an absolute floor.
3. The paired-design point is stated: seed noise anchors practical negligibility, not passability.
4. The estimator check is defined on the median over images within each source, with per-image violations reported.
5. N2 at q 50 and 30 is explicitly exploratory and uncorrected.

## Changes from v2 (partner's third review, 2026-12-02)

1. The seed-SD term is removed from the decision rule. It measured the variance of the level, not of the paired change, and inflated every margin (on Volker to 68% for K).
2. One margin per measure on every source: T 0.02 absolute, A 5% relative, K 10% relative.
3. Testability is decided in advance: K is untestable where 10% of the mean count is under 3 indications (CFD, DeepCrack, Volker, from existing outputs), and any measure is untestable where the paired interval from a q 100 calibration perturbation exceeds the margin. Untestable cells are reported as untestable, not passed. (The partner's review placed the low-K source at Masonry; on the in-source models it is Volker, at 0.25 per megapixel; Masonry is 6.0 and testable.)
4. The estimator specificity check is replaced by a published cross-sensitivity matrix judged at matched magnitudes, with dose rescaling as the remedy for dose-scaling flags.

## Changes from v3 (partner's fourth review, 2026-12-02)

1. The q 100 calibration condition is removed. q 100 is near-lossless, so it would have declared every cell testable; and a derived precision bound, tried on existing outputs, declared every cell untestable. Neither can distinguish cells, and neither is needed: imprecision in an equivalence test produces "equivalence not established", never a pass.
2. The K resolution rule stays, restated as a stated judgement about discreteness rather than a derivation.
3. The cross-sensitivity flag uses normalised changes at the same dose index (a parseable rule); v3's matched-magnitude wording made the ratio 1 by construction.
4. Section 0 states that the study is in-source and that inherited numbers were checked against in-source baselines.
5. Open items updated.

## Changes from v4 (closing the open items, 2026-12-02)

1. Estimators named and verified on Crossref: Crété et al. 2007 (blur), Immerkær 1996 (noise). Contrast and illumination statistics defined.
2. Texture scale derived from 1,145 validation images: filter sigma 1.5 px.
3. Estimator validation and cross-sensitivity matrix run in three passes on images only. Fixes applied under the v4 rule: blur ladder rescaled (dose scaling); contrast and illumination statistics replaced (genuine non-specificity); shading aligned with the image's own gradient.
4. X becomes mechanism-only (grain-scale noise and blur are inseparable from one image); C is triangulated only on the four sources where its statistic is specific; triangulation never extrapolates beyond each source's measured ladder span.
5. N2 uses 4:2:0 chroma subsampling, stated, with the consequence for the null.
6. Timing measured: about 1.3 hours for the full study.

## Changes from v5 (partner's fifth review, 2026-12-02)

1. Status line corrected: no model output on a degraded image has been computed; the computed pre-freeze work is image statistics, timing and design tables.
2. Section 7: C is triangulated on four sources and no rank correlation is interpreted there.
3. Section 7: the aligned shading makes I adversarial rather than representative; its triangulation is indicative only, with the bias direction not established (the review proposed calling it an upper bound; that direction is plausible but not shown). Source-level use of the statistic explains why per-image disorder does not matter.
4. N1 and N2 share a failure mode under 4:2:0; a clean result on both is one finding. A unit test now exercises the 4:2:0 path.
5. The K resolution rule is justified by the vacuous zero-width interval it prevents.

## Changes from v6 (partner's sixth review, 2026-12-02)

1. Section 0 is a complete provenance record: everything computed during drafting is listed, and the document states that the three estimator revisions were made on image statistics with no model output on degraded images, so the outcome could not have steered them.
2. Zero-variance photographs get a correlation of 0 and keep their weight; their counts are reported per source, family and measure.
3. Every K result is also reported on the K-testable sources only, because the low-count sources bias the combined K trend toward H1 and against H2.
4. Text: a leftover conjunction in section 7, the unit-test passage in section 9 split and explained, the open-items step and the header brought up to date.

## Changes from v7 (partner's seventh review, 2026-12-02)

1. The K-testable sensitivity analysis of H3 reuses the primary rule's doses and source set, without re-selection.
2. Section 8 includes R among the omission families whose failure counts against the mechanism, and states that I's prediction is too weak to falsify it.
