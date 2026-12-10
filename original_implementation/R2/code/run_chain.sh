#!/bin/bash
# Kalan deneyler, sırayla (aşırı yüklemeyi önlemek için). Ana büyük-veri koşusunun bitmesini bekler.
cd "$(dirname "$0")"
PY=../.venv/bin/python
L=../results
while pgrep -f "run_main.py phoneme" >/dev/null; do sleep 30; done
echo "[$(date)] zincir başladı" >> $L/chain.log
# 1) küçük verilerde ana koşu yeniden (yöntem başına süre ölçümü için yeni classical9)
$PY run_main.py cyron diabet kanser parkinson sonar banknote --jobs 10 > $L/main_run_small_v2.log 2>&1; echo "[$(date)] main-small bitti" >> $L/chain.log
$PY run_ablation.py --jobs 10 > $L/ablation_run.log 2>&1; echo "[$(date)] ablation bitti" >> $L/chain.log
$PY run_mixed_noise.py --jobs 10 > $L/mixed_run.log 2>&1; echo "[$(date)] mixed bitti" >> $L/chain.log
$PY run_main.py --exp highdim --lite ozone hillvalley mfeat usps madeline philippine madelon --jobs 10 > $L/highdim_run.log 2>&1; echo "[$(date)] highdim bitti" >> $L/chain.log
$PY run_kcurve.py --jobs 10 > $L/kcurve_run.log 2>&1; echo "[$(date)] kcurve bitti" >> $L/chain.log
$PY run_subsample.py --jobs 3 > $L/subsample_run.log 2>&1; echo "[$(date)] subsample bitti" >> $L/chain.log
echo "[$(date)] ZİNCİR TAMAM" >> $L/chain.log
