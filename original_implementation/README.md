# Original implementation (pre-specified results)

This folder holds the code that produced the pre-specified results of the paper (Section 5.5): the second synthetic
test set as run under the protocol, the comparison with random subsets and rankers, the multiclass, mixed-type and
label-noise runs, and the timings. It is kept as it was run on the UHeM cluster, without changes, so that the
published numbers can be traced. New work should use the `romit` package in `src/`.

## Layout

The relative layout of the original runs is preserved, because the scripts locate each other by relative paths.

- `paperB/code/mfnull.py`: the selection rules R0 to R7 of the design history. R7 is RoMIT, the marginal
  permutation test with Besag-Clifford stopping and Benjamini-Hochberg. `_EngineN1Fast` is the band algorithm of
  Section 3.6 for fixed-size neighbourhoods.
- `paperB/code/synth_b.py`, `b1_dev.py`: the synthetic generators of the protocol.
- `paperB/code/b*_*.py`: one script per experiment stage (b1 development, b3 real/multiclass/mixed data, b4 and b5 test
  sets, b6 to b11 additional analyses) and the matching `*_analyze.py` scripts.
- `paperB/code/tests/`: tests of the rules and the engine.
- `paperB/uhem/`, `R2/code/uhem/`: SLURM scripts used on the cluster. The account name in their paths is replaced
  by `USERNAME`.
- `paperB/results/`: the per-task and per-fold outputs of these runs.
- `R2/code/`: helper modules shared with the CASPER-t revision (distances, Jenks coding, fold preprocessing,
  evaluation, statistics). `casper_core.py` provides the distance routines used by `mfnull.py`.
- `uhem_tda/gamma_pfi_matchk_fix/main_study/`: the original CASPER-t pipeline and classifier set, imported by
  `R2/code/orig.py` for the evaluation.

## Running

Python 3.12 with numpy, scipy, scikit-learn, pandas, numba, joblib, lightgbm, xgboost and skrebate
(`pip install --no-build-isolation skrebate`). Real-data scripts expect the prepared datasets in `data/` at this
level. The datasets are public (UCI and OpenML); their sources are listed in the main README (section Datasets).

The granular-ball baselines in `R2/code/baselines.py` load the code of their authors from a `third_party/` folder,
which is not included here. They belong to the CASPER-t revision and are not used by the RoMIT experiments.
