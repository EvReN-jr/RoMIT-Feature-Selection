# UHeM — R1 kesin sayılar (tam veri)

Yerelde "hızlı mod" (n>3000 → 3000 tabakalı örnek) ile alınan ablasyon, K-eğrisi, varyant ve yüksek boyut
sonuçlarını **tam veriyle** yeniden üretir. Ana karşılaştırma (`results/main`) ve N-duyarlılığı zaten tam veriyle koşuldu.

1. `after_main_revision/` klasörünü (`.venv` ve `results/_cache` hariç) UHeM'e kopyala; `uhem_tda/gamma_pfi_matchk_fix/data` ve
   `uhem_tda/gamma_pfi_matchk_fix/main_study` da aynı göreli yolda olmalı (orig.py onları içe aktarır).
2. Ortam: `conda create -n casper_r1_env python=3.11 && pip install -r requirements_r1.txt`
   (skrebate için `pip install --no-build-isolation skrebate`).
3. `cd after_main_revision/code/uhem && ./gonder_r1.sh`
4. Bitince `results/variants_real_full`, `results/highdim_full`, `results/ablation`, `results/kcurve` yerel makineye çekilir;
   `analyze_variants.py`, `analyze_main.py highdim`, `analyze_rest.py`, `make_tables.py` yeniden koşulur
   (analiz betiklerindeki deney adları `_full` sürümlerine çevrilmeli).

Tahmini süre (yerel ölçümlerden): varyantlar ~6–10 sa/veri seti (büyük n), yüksek boyut 1–4 sa/veri seti, ablasyon ~1 sa/veri seti.
