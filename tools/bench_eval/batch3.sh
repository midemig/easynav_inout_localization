#!/bin/bash
PY=~/gnss_sim_ws/.venv/bin/python
O=~/inout_data/eval/res_gnss2.txt
R="realseq_gi1 realseq_gi2 realseq_gb1"
C="c0=tight,gnss_offset=False c0_corr=tight,gnss_offset=False,gnss_corr=30,adapt=True c2_corr=tight,gnss_tau=0,gnss_sigma=2,gnss_corr=30,adapt=True c2_corr10=tight,gnss_tau=0,gnss_sigma=2,gnss_corr=10,adapt=True"
S="c0_sh=tight,gnss_offset=False,gnss_shift=3 c2_corr_sh=tight,gnss_tau=0,gnss_sigma=2,gnss_corr=30,adapt=True,gnss_shift=3 gm_sh=tight,gnss_shift=3"
: > $O
$PY evaluate.py $C $S --map indoor --bias -3 >> $O 2>&1
$PY evaluate.py $C $S --map real-indoor --seqs $R >> $O 2>&1
echo ALLDONE >> $O
