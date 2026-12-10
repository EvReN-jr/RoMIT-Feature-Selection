# RoMIT: Feature Selection by Marginal Permutation Tests on Neighbourhood Rough Membership

Code accompanying the paper

> U. Yiğit, K. E. Boyabatlı.
> *Feature Selection by Marginal Permutation Tests on Neighbourhood Rough Membership.* (submitted, 2026)

RoMIT scores each feature by the drop of a neighbourhood rough-membership score
when the feature is shuffled, tests every feature against its own permutation
distribution (sequential Monte Carlo p-values, up to 999 permutations), and
selects a subset with the Benjamini–Hochberg procedure at level q = 0.10.
An exact algorithm re-evaluates only the object pairs near a neighbourhood
boundary after each shuffle.

## Repository layout

| Folder | Content |
|---|---|
| `src/romit/` | the selector: Jenks coding, fixed-size neighbourhoods, score, exact shuffle evaluation, test and BH step |
| `experiments/` | scripts for every experiment of the paper (stage 1, stage 2, real data, analyses outside the protocol) |
| `protocol/` | the dated protocol log with all amendments |
| `results/` | per-task and per-fold results used to build the tables |
| `tests/` | equivalence tests of the exact algorithm against the direct computation |
| `examples/` | a quick-start example |
| `original_implementation/` | the code and outputs of the original runs that produced the pre-specified results (see its README) |

## Installation

```bash
git clone https://github.com/EvReN-jr/RoMIT-Feature-Selection.git
cd RoMIT-Feature-Selection
pip install -e .
```

## Quick start

```python
from romit import RoMIT
sel = RoMIT(q=0.10, h=10, r_max=999, m=3000, random_state=0)
sel.fit(X_train, y_train)
print(sel.selected_)      # indices of the selected features (empty = no signal)
print(sel.ranking_)       # features ranked by the mean drop
print(sel.pvalues_)       # sequential permutation p-values
```

## Tests

```bash
pytest -q tests
```
The tests check the numba score against a plain NumPy implementation of Definition 3.1,
the band evaluation of Section 3.6 against the direct evaluation (same score to 1e-12, same selection),
the nominal distance term, the sequential p-value and the Benjamini–Hochberg step.

`RoMIT(engine="band")` (default) re-evaluates only the object pairs near a neighbourhood boundary after
each shuffle; `engine="direct"` evaluates all pairs. Both give the same p-values and selections.
`examples/quickstart.py` runs the selector on a small XOR problem.

## Reproducing the revision experiments

On Windows, double-click `run_all.cmd` (or run `powershell -ExecutionPolicy Bypass -File run_all.ps1`).
It installs uv if needed, creates a Python 3.12 environment outside the repository
(`%LOCALAPPDATA%\romit-venv`), installs the pinned versions of `requirements-experiments.txt`,
runs the tests, prepares the datasets and starts `experiments/run_all.py` at below-normal priority.
If the real datasets are not in `experiments/data` (see [Datasets](#datasets)), only the synthetic experiments run.
Reruns write to `results_rerun/`, so the published results in `results/` stay untouched.
The runner uses (logical CPUs − 2) single-threaded workers, writes one result file per job and
skips finished jobs when restarted. Progress: `results_rerun/run_all.log`.

| Script | Content |
|---|---|
| `experiments/synth.py` | the eleven synthetic families of Table 2 |
| `experiments/run_synthetic_romit.py` | RoMIT, h/q/S sensitivity and grouped permutation on the second synthetic test set |
| `experiments/competitors.py`, `run_synthetic_competitors.py` | Powershap, GrootCV, Leshy, MVR knockoffs, Boruta on the same tasks |
| `experiments/run_real_competitors.py` | the same selectors on the sixteen binary datasets (folds, preprocessing and classifiers of the paper) |
| `experiments/analyze_synthetic.py`, `make_revision_tables.py` | summaries and LaTeX tables |

`results/` holds the per-task and per-fold results behind the tables of the paper
(second synthetic test set, seeds 200–204, 135 tasks; sixteen binary datasets, ten outer folds;
`results/small/` the small pre-specified checks; `results/tables/` the generated LaTeX tables).
The datasets are not part of the repository; see [Datasets](#datasets).
`experiments/casper/` holds the implementation of CASPER-t used for the comparison (`compare_casper_synthetic.py` and
the CASPER-t entries of the competitor scripts); it is also available at <https://github.com/EvReN-jr/CASPER-t-Feature-Selection>.

## Datasets

The sixteen binary datasets are public and are not redistributed here. The real-data scripts expect
`experiments/data/<file>.parquet`, one row per object, with the label column given below; columns
named `ID` or `Unnamed: 0` are ignored. `experiments/prepare_data.py` builds these files from the authors'
local copies (set `CASPER_ROOT`); with the table below they can be rebuilt from the original sources.

| File | Dataset | Source | Objects × features | Label column |
|---|---|---|---|---|
| `banknote` | Banknote Authentication | UCI 267 / [OpenML 1462](https://www.openml.org/d/1462) | 1372 × 4 | `target` |
| `cyron` | Cryotherapy | [UCI 429](https://archive.ics.uci.edu/dataset/429/cryotherapy+dataset) | 90 × 6 | `Result_of_Treatment` |
| `diabet` | Diabetes (Efron et al., 2004) | `sklearn.datasets.load_diabetes` | 442 × 10 | `Risk_Class` |
| `hillvalley` | Hill-Valley | UCI 166 / [OpenML 1479](https://www.openml.org/d/1479) | 1212 × 100 | `target` |
| `htru2` | HTRU2 | [UCI 372](https://archive.ics.uci.edu/dataset/372/htru2) | 17898 × 8 | `target` |
| `kanser` | Breast Cancer Wisconsin (Diagnostic) | [UCI 17](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), `sklearn.datasets.load_breast_cancer` | 569 × 26 | `target` |
| `madeline` | Madeline | [OpenML 41144](https://www.openml.org/d/41144) | 3140 × 259 | `target` |
| `madelon` | Madelon | UCI 171 / [OpenML 1485](https://www.openml.org/d/1485) | 2600 × 500 | `target` |
| `magic` | MAGIC Gamma Telescope | [UCI 159](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope) | 19020 × 10 | `target` |
| `mfeat` | Multiple Features, profile correlations (`mfeat-factors`) | UCI 72 / [OpenML 12](https://www.openml.org/d/12) | 2000 × 216 | `target` |
| `ozone` | Ozone Level Detection, eight-hour peak | UCI 172 / [OpenML 1487](https://www.openml.org/d/1487) | 2534 × 72 | `target` |
| `parkinson` | Parkinson's (Little et al.) | [UCI 174](https://archive.ics.uci.edu/dataset/174/parkinsons) | 195 × 22 | `target` |
| `philippine` | Philippine | [OpenML 41145](https://www.openml.org/d/41145) | 5832 × 308 | `target` |
| `phoneme` | Phoneme | [OpenML 1489](https://www.openml.org/d/1489) | 5404 × 5 | `target` |
| `sonar` | Connectionist Bench (Sonar, Mines vs. Rocks) | [UCI 151](https://archive.ics.uci.edu/dataset/151/connectionist+bench+sonar+mines+vs+rocks) | 208 × 60 | `target` (`M`/`R`) |
| `usps` | USPS handwritten digits | [OpenML 41082](https://www.openml.org/d/41082) | 9298 × 256 | `target` |

Changes to the sources:

- **Diabetes**: `Risk_Class` = 1 if the disease progression one year after baseline is at least 197, else 0 (133 against 309).
- **mfeat-factors**: the ten classes become two; OpenML classes 1, 3, 5, 7, 9 → 1 and 2, 4, 6, 8, 10 → 0 (1000 each).
- **USPS**: the ten classes become two; OpenML classes 2, 4, 6, 8, 10 → 1 and 1, 3, 5, 7, 9 → 0 (4422 against 4876).
- **Breast Cancer**: the stored copy leaves out `mean area`, `mean perimeter`, `worst area` and `worst perimeter`,
  whose correlations with the radius columns exceed 0.98, so the correlation filter of the paper would remove them
  in any case (26 of 30 features).
- **Cryotherapy** keeps a running `ID` column, which the scripts ignore.
- **Cryotherapy, Diabetes, Breast Cancer, Sonar**: the stored copies used by the re-implementation had been winsorized
  once on the whole dataset (extreme values clipped, order kept). The original pipeline read the raw files; with them
  the accuracy with all features changes by at most 0.35 points.
- All other datasets are used as published, with the class label recoded to 0/1 where needed.

Please cite the original sources: Kelly, Longjohn & Nottingham (2023), The UCI Machine Learning Repository
(<https://archive.ics.uci.edu>), and Vanschoren et al. (2013), OpenML: Networked Science in Machine Learning (<https://www.openml.org>).

## Default settings

Scales S = {0.02, 0.05, 0.10, 0.20, 0.30}; N = 30 shuffles for the ranking;
sequential stopping at h = 10 exceedances or R_max = 999 permutations;
Benjamini–Hochberg at q = 0.10; stratified subsample of at most m = 3000 objects.

## License

MIT (see `LICENSE`).
