#!/usr/bin/env bash
# usage: tch_replay_all.sh <tag> [param=value ...]: replays every combination, writes $T/replay/<tag>/
BIN=${BIN:-${INOUT_WS:-/home/migueldm/C_Easynav}/install/easynav_hybrid_localizer/lib/easynav_hybrid_localizer/tch_replay}
T=${INOUT_DATA:-/naspool/bagfiles/in_out/hybrid_loc_ws}/tch
TAG=$1; shift
mkdir -p $T/replay/$TAG
for n in p00_indoor b01_indoor b01_full pk_indoor corridor_f9p corridor_urjc corridor_gq7 campus_f9p campus_urjc campus_gq7 $EXTRA; do
  h=odom; [ "$n" = p00_indoor ] || [ "$n" = p00_full ] && h=imu
  $BIN $T/data/${n}_events.csv $T/replay/$TAG/$n heading=$h "$@" &
done
wait
cd "$(dirname "$0")"
python3 -P tch_eval.py $T/data $T/replay/$TAG $T/replay/$TAG/eval.json p00_indoor b01_indoor b01_full pk_indoor corridor_f9p corridor_urjc corridor_gq7 campus_f9p campus_urjc campus_gq7 $EXTRA
