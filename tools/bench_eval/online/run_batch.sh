#!/usr/bin/env bash
# Runs a list of online jobs in parallel: run_batch.sh <jobs file> <parallel> <log>
# One job per line: <run_online.sh|run_real.sh>|<kind>|<seq>|<map>|<suffix>|<DEGRADE parameters or empty>
# Each job gets its own ROS domain (60 + line number modulo 130).
JOBS=$1; P=${2:-4}; LOG=${3:-$HOME/inout_data/eval/online/batch.log}
D=$(dirname $(readlink -f $0))
: > $LOG
awk '{print NR "|" $0}' $JOBS | xargs -P $P -I{} bash -c '
  IFS="|" read n script kind seq map suffix degrade <<< "{}"
  SUFFIX="$suffix" DEGRADE="$degrade" '$D'/$script $kind $seq $map $((60 + n % 130))' >> $LOG 2>&1
echo ALLDONE >> $LOG
