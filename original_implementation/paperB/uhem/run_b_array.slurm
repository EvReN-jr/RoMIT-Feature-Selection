#!/bin/bash
#SBATCH -J romit-b
#SBATCH -p defq
#SBATCH -A dtihtv
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 10
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --output=/ari/users/USERNAME/casper_b/logs/b-%A_%a.out
#SBATCH --error=/ari/users/USERNAME/casper_b/logs/b-%A_%a.err
# Paper B, ikinci tur (NEIGH=N1) eksik koşular. Her dizi görevi = (betik, veri seti), 10 dış kat görev içinde paralel.
# 0-3 B3a kalan veri setleri, 4-9 B3b çok sınıflı, 10-13 B3c karışık tip, 14-19 B3c gürültü.
set -euo pipefail
BASE=/ari/users/USERNAME/casper_b
export PATH=$BASE/venv/bin:$PATH
cd $BASE/Casper_t_v2/paperB/code
export PYTHONUNBUFFERED=1 NEIGH=N1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
J=10
T=(
 "b3a_real.py madeline" "b3a_real.py madelon" "b3a_real.py philippine" "b3a_real.py usps"
 "b3b_multiclass.py vehicle" "b3b_multiclass.py segment" "b3b_multiclass.py satimage"
 "b3b_multiclass.py waveform" "b3b_multiclass.py mfeat10" "b3b_multiclass.py usps10"
 "b3c_mixed_noise.py --only credit-g" "b3c_mixed_noise.py --only colic" "b3c_mixed_noise.py --only hepatitis"
 "b3c_mixed_noise.py --only sick"
 "b3c_mixed_noise.py --only cyron" "b3c_mixed_noise.py --only diabet" "b3c_mixed_noise.py --only kanser"
 "b3c_mixed_noise.py --only parkinson" "b3c_mixed_noise.py --only sonar" "b3c_mixed_noise.py --only banknote"
)
i=${SLURM_ARRAY_TASK_ID:-0}
echo "görev $i: ${T[$i]}  $(date)"
python -W ignore ${T[$i]} --jobs $J
echo "BITTI $(date)"
