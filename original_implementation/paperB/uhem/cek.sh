#!/bin/bash
# Durum ve sonuçları yerele çeker (UHeM OpenVPN açıkken).
R=/ari/users/USERNAME/casper_b/Casper_t_v2/paperB/results
L=$HOME/TDA_CASPER_t/Casper_t_v2/paperB/results
D="b3a_real_N1 b3b_multiclass_N1 b3c_N1 b6_synth_extra b7_real b8_reliability b9_null_mc"
ssh uhem "squeue -u USERNAME -h -o '%j %T %M'; cd $R; for d in $D; do echo \$d \$(ls \$d 2>/dev/null | wc -l); done"
for d in $D; do rsync -az uhem:$R/$d $L/ 2>/dev/null; done
