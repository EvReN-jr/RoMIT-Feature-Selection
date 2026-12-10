#!/bin/bash
#SBATCH -p defq
#SBATCH -A dtihtv
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 128
#SBATCH --exclusive
#SBATCH --mem=240G
#SBATCH --time=3-00:00:00
#SBATCH --output=/ari/users/USERNAME/casper_b/logs/%x-%j.out
#SBATCH --error=/ari/users/USERNAME/casper_b/logs/%x-%j.err
# Tam düğüm (128 çekirdek). Kullanım: sbatch -J ad run_node.slurm "python betik.py argümanlar"
set -euo pipefail
BASE=/ari/users/USERNAME/casper_b
export PATH=$BASE/venv/bin:$PATH
cd $BASE/Casper_t_v2/paperB/code
export PYTHONUNBUFFERED=1 NEIGH=N1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CMD="$*"; echo "başla $(date): $CMD"
eval "$CMD"
echo "BITTI $(date)"
