#!/bin/bash
# HIZLI MOD akış B: sentetik varyant kıyası bitince başlar.
cd "$(dirname "$0")"; PY=../.venv/bin/python; L=../results
while pgrep -f "run_variants_synth.py" >/dev/null; do sleep 20; done
echo "[$(date +%H:%M)] B başladı" >> $L/chain.log
CASPER_FAST_MAXN=3000 $PY run_variants_real.py --jobs 8 > $L/variants_real.log 2>&1; echo "[$(date +%H:%M)] B: variants_real bitti" >> $L/chain.log
CASPER_FAST_MAXN=3000 $PY run_main.py --exp highdim --lite ozone hillvalley mfeat usps madeline philippine madelon --jobs 8 > $L/highdim_run.log 2>&1; echo "[$(date +%H:%M)] B: highdim bitti" >> $L/chain.log
echo "[$(date +%H:%M)] B TAMAM" >> $L/chain.log
