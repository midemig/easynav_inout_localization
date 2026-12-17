#!/usr/bin/env bash
# One online run (EasyNav + hosted AMCL) of an arbiter on a bench sequence.
# usage: run_online.sh <new|old> <seq_XXX> <full|indoor> <ROS_DOMAIN_ID>
#   new: easynav_arbiter_localizer/ArbiterLocalizer; old: easynav_source_arbiter/SourceArbiter
#   env: EXTRA_PARAMS="<yaml> ..." loaded last; BENCH (sequences), OUT (runs)
#        DEGRADE="name:=value ..." parameters of degrade_inputs.py (IMU drift, worse wheel odometry, GNSS
#        covariances), which then sits between the bag and EasyNav; SUFFIX=<tag> names the run <kind>_<tag>_...
set -u
KIND=$1; SEQ=$2; MAP=$3; DOM=$4
export WS=${INOUT_WS:-$HOME/inout_ws}
BENCH=${BENCH:-$HOME/inout_data/bench}
export RUNS=${OUT:-$HOME/inout_data/eval/online/runs}
SH=$WS/install/easynav_hybrid_localizer/share/easynav_hybrid_localizer/config
SA=$WS/install/easynav_arbiter_localizer/share/easynav_arbiter_localizer/config
SO=$WS/install/easynav_source_arbiter/share/easynav_source_arbiter/config
NAME=${KIND}${SUFFIX:+_$SUFFIX}_${MAP}_${SEQ}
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
DEG_PARAMS=""; PID_DEG=""
if [ -n "${DEGRADE:-}" ]; then
  # the bag's TF and sensors go through degrade_inputs.py
  set +u; source /opt/ros/rolling/setup.bash; set -u
  DEG_PARAMS=$RUNS/params/degraded_inputs.params.yaml
  printf 'sensors_node:\n  ros__parameters:\n    imu:\n      topic: /imu/data_degraded\n' > $DEG_PARAMS
  export PLAY_EXTRA="$PLAY_EXTRA --remap /tf:=/tf_raw" COND_PARAMS="gnss.input:=/gps/fix_degraded"
  ARGS=(); for p in $DEGRADE; do ARGS+=(-p "$p"); done
  mkdir -p $RUNS/logs
  ROS_DOMAIN_ID=$DOM python3 $(dirname $(readlink -f $0))/degrade_inputs.py --ros-args "${ARGS[@]}" \
    > $RUNS/logs/$NAME.degrade.log 2>&1 &
  PID_DEG=$!
fi
export RECORD_TOPICS="/localizer_node/arbiter/pose /localizer_node/arbiter/status /localizer_node/arbiter/sources/amcl"
$WS/src/easynav_inout_localization/easynav_hybrid_localizer/scripts/run_experiment.sh $NAME $DOM $BENCH/$SEQ/bag 1.0 \
  $SA/bench/common.params.yaml $SH/amcl.params.yaml $ARB $SA/bench/map_$MAP.params.yaml $INIT $DEG_PARAMS ${EXTRA_PARAMS:-} \
  > /dev/null 2>&1
[ -n "$PID_DEG" ] && kill -INT $PID_DEG 2>/dev/null
echo "done $NAME $(date +%T)"
