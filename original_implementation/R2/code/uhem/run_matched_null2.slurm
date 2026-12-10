#!/bin/bash
#SBATCH -J casper-mn2
#SBATCH -p defq
#SBATCH -A dtihtv
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=/ari/users/USERNAME/casper_r1/logs/mn2-%A_%a.out
#SBATCH --error=/ari/users/USERNAME/casper_r1/logs/mn2-%A_%a.err
# EK DENEY (9 Kasım 2026): yüksek boyutta klasik seçiciler μF+null2'nin K'sında. Ölçüt: 00_kararlar.md.
#   sbatch --array=0-6 uhem/run_matched_null2.slurm
set -euo pipefail
BASE=/ari/users/USERNAME/casper_r1
export PATH=$BASE/venv/bin:$PATH
cd $BASE/after_main_revision/code
unset CASPER_FAST_MAXN
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
HIGHDIM=(ozone hillvalley mfeat usps madeline philippine madelon)
ds=${HIGHDIM[${SLURM_ARRAY_TASK_ID:-0}]}
[ "$ds" = hillvalley ] && export CASPER_NOCORR=1
python run_matched_null2.py "$ds" --jobs 10 --src variants_real_full --exp matched_null2
echo "BITTI $ds $(date)"
