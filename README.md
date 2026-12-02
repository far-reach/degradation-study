# degradation-study

Controlled degradation of crack images as a test of how learned crack detectors fail: does degradation produce omission or commission, and does the false-call rate warn of it?

The hypotheses, tests, margins and decision rules are fixed in `PRESPEC.md`, frozen before any model output on a degraded image was scored; its SHA-256 and freeze time are in `PRESPEC.sha256`. `run_study.py` and `analyze_study.py` check the hash before they run. `PRESPEC.md`, `PRESPEC.sha256` and `results/` are stored without line-ending conversion (`.gitattributes`), so the published hash matches the file as served.

## Inputs

- The five in-source U-Net ResNet34 checkpoints, split files, stored masks and per-crack tables of the POD source-dependence study (github.com/far-reach/pod-source-dependence, Zenodo 10.5281/zenodo.24722044).
- The ATC-cc validation histograms regenerated in the label-free study (github.com/far-reach/quiet-failure, Zenodo 10.5281/zenodo.24761195).
- CrackSeg9k (Harvard Dataverse doi 10.7910/DVN/EGIEBY). Its images and annotations are never redistributed, in this repository or in any release.

## Code

| file | role |
| --- | --- |
| `src/perturb.py` | the seven degradation families (blur, contrast, resolution, texture noise, illumination, chroma rotation, JPEG); dose 0 returns the original array |
| `src/estimators.py` | image statistics: Crété blur metric, band-pass contrast, low-frequency ratio, Immerkær noise |
| `src/texture_scale.py` | correlation length of background texture, which sets the texture-noise filter sigma |
| `src/validate.py` | estimator validation and cross-sensitivity matrix on images only (three passes, all kept in `results/`) |
| `src/smoke.py` | timing run; scores and keeps nothing |
| `src/run_study.py` | reproduction gate at dose 0, then every dose of every family with all five models; writes per-image raw quantities only |
| `src/analyze_study.py` | the frozen analysis (trend tests with Holm correction, H3, equivalence tests, triangulation); refuses to run unless the hash matches and the gate passed |
| `src/exploratory_post*.py` | exploratory analyses added after the confirmatory results, labelled as such |
| `src/paper_figures.py` | figures of the manuscript |
| `tests/` | unit tests of the perturbations and of the statistics helpers |

## Results

- `results/texture_scale.json`, `results/validation*/` (superseded passes kept), `results/smoke_timing.json`
- `results/study/gate/` reproduction gate: 4,855 of 4,855 dose-0 masks identical to the stored masks
- `results/study/conds/` per-image counts for every condition (no images)
- `results/study/analysis/` all analysis outputs; `summary.json` is the frozen analysis, `exploratory_post*.json` the exploratory ones

## Reproduce

```
python -m pytest -q tests
python src/run_study.py --pod-repo <pod repo> --runs <pod-work/runs> --qwork <quiet-work> --targets <pod-work/results_final/r3/targets.csv> --qf-src <quiet-failure/src> --gate-only
python src/run_study.py  (same arguments, without --gate-only)
python src/analyze_study.py --pod-repo <pod repo> --qf-results <quiet-failure/results>
POD_REPO=<pod repo> python src/exploratory_post3.py   (likewise post4; post and post2 need no arguments)
```

The study took 54 minutes on one GPU. Code under the MIT licence; results, figures and the pre-specification under CC BY 4.0.
