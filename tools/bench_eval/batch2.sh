#!/bin/bash
PY=~/gnss_sim_ws/.venv/bin/python
O=~/inout_data/eval/res_arch.txt
G=gnss_offset=False
CFG="tight=tight,$G loose=loose,$G loose_nofb=loose,$G,feedback=False loose_dis_q=loose,$G,honest=False loose_dis_noq=loose,$G,honest=False,use_quality=False"
R="realseq_gi1 realseq_gi2 realseq_gb1"
: > $O
$PY evaluate.py $CFG --map real-indoor --seqs $R --per-seq >> $O 2>&1
$PY evaluate.py $CFG --map indoor --bias -3 >> $O 2>&1
$PY evaluate.py $CFG --map real-full --seqs $R >> $O 2>&1
$PY evaluate.py $CFG --map full --bias -3 >> $O 2>&1
$PY evaluate.py map=map gnss=gnss,$G --map real-indoor --seqs $R >> $O 2>&1
echo ALLDONE >> $O
