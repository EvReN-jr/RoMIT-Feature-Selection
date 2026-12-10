#!/bin/bash
# Akış B2 (bellek düzeltmesi sonrası): varyant kıyası (16 veri, veri seti başına kayıt) → yüksek boyut.
cd "$(dirname "$0")"; PY=../.venv/bin/python; L=../results
echo "[$(date +%H:%M)] B2 başladı (bellek düzeltmesi sonrası yeniden)" >> $L/chain.log
CASPER_FAST_MAXN=3000 $PY run_variants_real.py --jobs 8 > $L/variants_real.log 2>&1; echo "[$(date +%H:%M)] B2: variants_real bitti" >> $L/chain.log
CASPER_FAST_MAXN=3000 $PY run_main.py --exp highdim --lite ozone hillvalley mfeat usps madeline philippine madelon --jobs 6 > $L/highdim_run.log 2>&1; echo "[$(date +%H:%M)] B2: highdim bitti" >> $L/chain.log
echo "[$(date +%H:%M)] B2 TAMAM" >> $L/chain.log
