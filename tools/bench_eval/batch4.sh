#!/bin/bash
PY=~/gnss_sim_ws/.venv/bin/python
O=~/inout_data/eval/res_core.txt
R="realseq_gi1 realseq_gi2 realseq_gb1"
B="core,honest=False"
C="core=$B core_tau30=$B,gnss_corr=30 core_nooffset=$B,offset_sigma=0 core_shift=$B,gnss_shift=3 core_honest=core core_noreset=$B,resets=0"
: > $O
$PY evaluate.py $C --map real-indoor --seqs $R >> $O 2>&1
$PY evaluate.py $C --map indoor --bias -3 >> $O 2>&1
$PY evaluate.py core=$B --map real-full --seqs $R >> $O 2>&1
$PY evaluate.py core=$B --map full --bias -3 >> $O 2>&1
echo ALLDONE >> $O
