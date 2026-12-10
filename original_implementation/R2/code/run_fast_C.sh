#!/bin/bash
# Akış C: null2 tamamlayıcı koşu (Akış B'deki variants_real bitince).
cd "$(dirname "$0")"; PY=../.venv/bin/python; L=../results
while pgrep -f "run_variants_real.py --jobs 8" >/dev/null; do sleep 20; done
echo "[$(date +%H:%M)] C başladı (null2)" >> $L/chain.log
CASPER_FAST_MAXN=3000 $PY run_variants_real.py --vars CASPER-muF:null2 --exp variants_real_null2 --jobs 8 > $L/variants_null2.log 2>&1
echo "[$(date +%H:%M)] C TAMAM" >> $L/chain.log
