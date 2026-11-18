#!/usr/bin/env bash
# UWB cases of the arbiter offline: <tag> <arbiter_replay key=value ...> on the *_uwb data
BIN=${INOUT_WS:-/home/migueldm/C_Easynav}/install/easynav_source_arbiter/lib/easynav_source_arbiter/arbiter_replay
T=${INOUT_DATA:-/naspool/bagfiles/in_out/hybrid_loc_ws}/tch
TAG=$1; shift
mkdir -p $T/replay/$TAG
N="p00_indoor_uwb b01_indoor_uwb pk_indoor_uwb p00_full_uwb b01_full_uwb pk_full_uwb corridor_f9p_uwb"
for n in $N; do
  h=odom; [[ $n == p00* ]] && h=imu
  $BIN $T/data/${n}_events.csv $T/replay/$TAG/$n heading=$h "$@" &
done
wait
cd "$(dirname "$0")"
python3 -P tch_eval.py $T/data $T/replay/$TAG $T/replay/$TAG/eval.json $N > /dev/null
