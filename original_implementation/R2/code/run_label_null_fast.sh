#!/bin/bash
# Fast finish of the label-null chain on all 16 cores (Paper B paused).
# phoneme folds 4-5 keep running in the existing process (PID given as $1).
# Now: htru2 1-3 and magic 1-3 (4 jobs x 1 thread each). When phoneme ends: htru2 4-5 and magic 4-5.
cd "$(dirname "$0")"
PH=$1
LOG=../results/labelnull_run.log
PY="../.venv/bin/python -W ignore run_label_null.py"
$PY htru2 50 1-3 4 1 >> $LOG 2>&1 & A=$!
$PY magic 50 1-3 4 1 >> $LOG 2>&1 & B=$!
while kill -0 $PH 2>/dev/null; do sleep 20; done
$PY htru2 50 4-5 4 1 >> $LOG 2>&1 & C=$!
$PY magic 50 4-5 4 1 >> $LOG 2>&1 & D=$!
wait $A $B $C $D
# catch any fold left behind (resumable: existing folds are skipped)
$PY htru2 50 1-5 8 1 >> $LOG 2>&1
$PY magic 50 1-5 8 1 >> $LOG 2>&1
echo CHAIN_DONE >> $LOG
