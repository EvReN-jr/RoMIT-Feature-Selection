#!/bin/bash
# HIZLI MOD akış A: ana büyük koşu bitince başlar.
cd "$(dirname "$0")"; PY=../.venv/bin/python; L=../results
while pgrep -f "run_main.py phoneme" >/dev/null; do sleep 20; done
echo "[$(date +%H:%M)] A başladı" >> $L/chain.log
$PY run_main.py cyron diabet kanser parkinson sonar banknote --jobs 8 > $L/main_run_small_v2.log 2>&1; echo "[$(date +%H:%M)] A: main-small bitti" >> $L/chain.log
CASPER_FAST_MAXN=3000 $PY run_ablation.py --jobs 8 > $L/ablation_run.log 2>&1; echo "[$(date +%H:%M)] A: ablation bitti" >> $L/chain.log
$PY run_mixed_noise.py --jobs 8 > $L/mixed_run.log 2>&1; echo "[$(date +%H:%M)] A: mixed bitti" >> $L/chain.log
CASPER_FAST_MAXN=3000 $PY run_kcurve.py --jobs 8 > $L/kcurve_run.log 2>&1; echo "[$(date +%H:%M)] A: kcurve bitti" >> $L/chain.log
$PY run_subsample.py --jobs 3 > $L/subsample_run.log 2>&1; echo "[$(date +%H:%M)] A: subsample bitti" >> $L/chain.log
echo "[$(date +%H:%M)] A TAMAM" >> $L/chain.log
