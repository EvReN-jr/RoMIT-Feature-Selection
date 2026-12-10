#!/bin/bash
# Akış C2 (09:20): hata düzeltmeleri sonrası eksikler. (a) mixed+labelnoise; (b) Hill-Valley korelasyon filtresiz;
# (c) kalan yüksek boyutlu varyantlar (topolojik aşama ≤1000 nesne, F/null atlanır).
cd "$(dirname "$0")"; PY=../.venv/bin/python; L=../results
echo "[$(date +%H:%M)] C2 başladı" >> $L/chain.log
( $PY run_mixed_noise.py --jobs 6 > $L/mixed_run2.log 2>&1; echo "[$(date +%H:%M)] C2: mixed+labelnoise bitti" >> $L/chain.log ) &
V="CASPER-t:tstat,CASPER-mu:tstat,CASPER-muF:tstat,CASPER-muF:null2"
CASPER_NOCORR=1 $PY run_main.py --exp highdim --lite hillvalley --jobs 5 > $L/highdim_hv.log 2>&1
CASPER_NOCORR=1 $PY run_variants_real.py hillvalley --vars $V --jobs 8 > $L/variants_hv.log 2>&1; echo "[$(date +%H:%M)] C2: hillvalley bitti" >> $L/chain.log
CASPER_FAST_MAXN=3000 $PY run_variants_real.py mfeat usps madeline philippine madelon --vars $V --hd_maxn 1000 --jobs 8 > $L/variants_hd.log 2>&1
echo "[$(date +%H:%M)] C2: variants highdim bitti" >> $L/chain.log
wait; echo "[$(date +%H:%M)] C2 TAMAM" >> $L/chain.log
