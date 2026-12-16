#!/usr/bin/env bash
# One online run (EasyNav + hosted AMCL) of an arbiter on a bench sequence.
# usage: run_online.sh <new|old> <seq_XXX> <full|indoor> <ROS_DOMAIN_ID>
#   new: easynav_arbiter_localizer/ArbiterLocalizer; old: easynav_source_arbiter/SourceArbiter
#   env: EXTRA_PARAMS="<yaml> ..." loaded last; BENCH (sequences), OUT (runs)
set -u
KIND=$1; SEQ=$2; MAP=$3; DOM=$4
export WS=${INOUT_WS:-$HOME/inout_ws}
BENCH=${BENCH:-$HOME/inout_data/bench}
export RUNS=${OUT:-$HOME/inout_data/eval/online/runs}
SH=$WS/install/easynav_hybrid_localizer/share/easynav_hybrid_localizer/config
SA=$WS/install/easynav_arbiter_localizer/share/easynav_arbiter_localizer/config
SO=$WS/install/easynav_source_arbiter/share/easynav_source_arbiter/config
NAME=${KIND}_${MAP}_${SEQ}
mkdir -p $RUNS/params
# the sequence's start (ground truth) as the initial pose
INIT=$RUNS/params/$SEQ.params.yaml
python3 - $BENCH/$SEQ/gt_map.tum > $INIT <<'PY'
import math, sys
for line in open(sys.argv[1]):
    if line.startswith('#'):
        continue
    t, x, y, z, qx, qy, qz, qw = map(float, line.split())
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    print('localizer_node:\n  ros__parameters:\n    amcl:\n      initial_pose: {x: %.3f, y: %.3f, yaw: %.4f, '
          'std_dev_xy: 0.2, std_dev_yaw: 0.05}' % (x, y, yaw))
    break
PY
ARB=$SA/arbiter.params.yaml; [ $KIND = old ] && ARB=$SO/arbiter.params.yaml
export PLAY_EXTRA="--exclude-topics /clock --qos-profile-overrides-path $SA/bench/play_qos.yaml" COND_PARAMS="gnss.input:=/gps/fix"
export RECORD_TOPICS="/localizer_node/arbiter/pose /localizer_node/arbiter/status /localizer_node/arbiter/sources/amcl"
$WS/src/easynav_inout_localization/easynav_hybrid_localizer/scripts/run_experiment.sh $NAME $DOM $BENCH/$SEQ/bag 1.0 \
  $SA/bench/common.params.yaml $SH/amcl.params.yaml $ARB $SA/bench/map_$MAP.params.yaml $INIT ${EXTRA_PARAMS:-} \
  > /dev/null 2>&1
echo "done $NAME $(date +%T)"
