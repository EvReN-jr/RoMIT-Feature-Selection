#!/bin/bash
# Yerelde çalıştırılır (UHeM OpenVPN açıkken). Kod+veriyi kopyalar, ortamı kurar, diziyi gönderir.
set -euo pipefail
L=$HOME/TDA_CASPER_t/Casper_t_v2
R=/ari/users/USERNAME/casper_b
ssh uhem "mkdir -p $R/logs $R/Casper_t_v2/paperB/results"
rsync -az --exclude __pycache__ --exclude .venv --exclude results \
  $L/paperB/code $L/paperB/data $L/paperB/uhem uhem:$R/Casper_t_v2/paperB/
rsync -az $L/paperB/results/b3a_real_N1 uhem:$R/Casper_t_v2/paperB/results/
rsync -az --exclude __pycache__ $L/R2/code $L/R2/data_raw uhem:$R/Casper_t_v2/R2/
rsync -az $L/uhem_tda $L/data uhem:$R/Casper_t_v2/
ssh uhem "cd $R && [ -x venv/bin/python ] || (/ari/progs/ANACONDA/Anaconda3-2024.06-1-python-3.12/bin/python3.12 -m venv venv && \
  venv/bin/pip install -q numpy==2.5.4 pandas==3.1.1 scikit-learn==1.9.1 scipy==1.17.1 joblib==1.6.0 \
  jenkspy==0.4.1 Boruta==0.4.3 xgboost==3.4.1 scikit-posthocs==0.17.1 && venv/bin/pip install -q --no-build-isolation skrebate==0.62)"
ssh uhem "cd $R/Casper_t_v2/paperB/code && NEIGH=N1 $R/venv/bin/python -c 'import b3a_real, b3b_multiclass, b3c_mixed_noise; print(\"import tamam\")'"
echo "kurulum tamam; gönderim: ssh uhem \"cd $R/Casper_t_v2/paperB/uhem && sbatch --array=0-19%10 run_b_array.slurm\""
