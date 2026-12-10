#!/bin/bash
#SBATCH -J casper-r1
#SBATCH -p defq
#SBATCH -A dtihtv
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=/ari/users/USERNAME/casper_r1/logs/r1-%x-%A_%a.out
#SBATCH --error=/ari/users/USERNAME/casper_r1/logs/r1-%x-%A_%a.err
# =============================================================================
# CASPER-t R1 — TAM VERİ (hızlı mod KAPALI) kesin sayılar.
# Her dizi görevi = (deney, veri seti); 10 dış kat görev içinde joblib ile paralel.
#   sbatch --array=0-15 --export=ALL,DENEY=variants run_r1_array.slurm
# DENEY ∈ {variants, ablation, kcurve, highdim, nperm, recent}
# gonder_r1.sh hepsini sırayla gönderir.  Not: CASPER_FAST_MAXN TANIMLANMAZ (tam veri).
# =============================================================================
set -euo pipefail
# ALTAY (Sarıyer 1 Ağu 2026'da kapandı). Ortam: /ari/users/USERNAME/casper_r1/venv (Python 3.12.4)
BASE=/ari/users/USERNAME/casper_r1
export PATH=$BASE/venv/bin:$PATH
cd $BASE/after_main_revision/code
unset CASPER_FAST_MAXN
export PYTHONUNBUFFERED=1
JOBS=10                                              # 10 dış kat paralel
CPUS=$JOBS
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2   # 10 kat × 2 iş parçacığı = 20 çekirdek

MAIN9=(cyron diabet kanser parkinson sonar banknote phoneme htru2 magic)
HIGHDIM=(ozone hillvalley mfeat usps madeline philippine madelon)
ALL16=("${MAIN9[@]}" "${HIGHDIM[@]}")
i=${SLURM_ARRAY_TASK_ID:-0}

case "${DENEY:?DENEY tanımlı değil}" in
  variants)
    ds=${ALL16[$i]}
    [ "$ds" = hillvalley ] && export CASPER_NOCORR=1
    python run_variants_real.py "$ds" --jobs "$CPUS" --hd_maxn 1500 --exp variants_real_full ;;
  ablation) python run_ablation.py "${MAIN9[$i]}" --jobs "$CPUS" ;;
  kcurve)   python run_kcurve.py   "${MAIN9[$i]}" --jobs "$CPUS" ;;
  kcurve_all) python run_kcurve.py "${MAIN9[@]}" --jobs "$CPUS" ;;   # gönderim limiti için tek görev
  nperm)    python run_nperm.py    "${MAIN9[$i]}" --jobs "$CPUS" ;;
  recent)   python run_recent.py   "${MAIN9[$i]}" --jobs "$CPUS" ;;
  highdim)
    ds=${HIGHDIM[$i]}
    [ "$ds" = hillvalley ] && export CASPER_NOCORR=1
    python run_main.py --exp highdim_full --lite "$ds" --jobs "$CPUS" ;;
  synth)    python run_variants_synth.py --jobs "$CPUS"; python run_null_synth.py ;;
  *) echo "bilinmeyen DENEY=$DENEY"; exit 1 ;;
esac
echo "BITTI $(date)"
