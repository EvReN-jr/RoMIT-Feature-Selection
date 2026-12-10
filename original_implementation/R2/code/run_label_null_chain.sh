#!/bin/bash
# Label-permutation null: small datasets B=100 x 10 folds, large datasets B=50 x folds 1-5.
PY=../.venv/bin/python
for ds in cyron diabet parkinson sonar kanser; do $PY -W ignore run_label_null.py $ds 100 1-10 4 1; done
for ds in banknote phoneme htru2 magic; do $PY -W ignore run_label_null.py $ds 50 1-5 4 2; done
echo CHAIN_DONE
