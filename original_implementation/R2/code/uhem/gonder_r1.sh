#!/bin/bash
# UHeM'de (after_main_revision/code/uhem içinden) çalıştırılır. Dizileri sırayla gönderir
# (AssocGrpSubmitJobsLimit'e takılmamak için her biri bir öncekinin bitişine bağlı).
set -e; cd "$(dirname "$0")"; mkdir -p /ari/users/USERNAME/casper_r1/logs
j=$(sbatch --parsable --array=0-15%8 --export=ALL,DENEY=variants run_r1_array.slurm)
j=$(sbatch --parsable --dependency=afterany:$j --array=0-6%7 --export=ALL,DENEY=highdim run_r1_array.slurm)
j=$(sbatch --parsable --dependency=afterany:$j --array=0-8%9 --export=ALL,DENEY=ablation run_r1_array.slurm)
j=$(sbatch --parsable --dependency=afterany:$j --array=0-0 --export=ALL,DENEY=kcurve_all run_r1_array.slurm)
j=$(sbatch --parsable --dependency=afterany:$j --array=0-0 --export=ALL,DENEY=synth run_r1_array.slurm)
echo "gönderildi; son iş: $j"
