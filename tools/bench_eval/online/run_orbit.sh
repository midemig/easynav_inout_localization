#!/usr/bin/env bash
# One online run of the OrbitLocalizer (workspace ~/orbit_ws over ~/inout_ws) on a bench or real sequence.
# usage: run_orbit.sh <seq_XXX | gi1 | gi2 | gb1> <full|indoor> <ROS_DOMAIN_ID>
#   env: SUFFIX (run orbit_<suffix>_...), DEGRADE (degrade_inputs.py), EXTRA_PARAMS, OUT
#        HOSTED=1: Orbit with the map only, hosted by the ArbiterLocalizer, which fuses the GNSS (runs
#        arborbit_...; needs orbit/orbit_hosting.patch applied to the plugin)
set -u
SEQ=$1; MAP=$2; DOM=$3
export WS=${ORBIT_WS:-$HOME/orbit_ws}
IW=${INOUT_WS:-$HOME/inout_ws}
export RUNS=${OUT:-$HOME/inout_data/eval/online/runs}
SA=$IW/install/easynav_arbiter_localizer/share/easynav_arbiter_localizer/config
SH=$IW/install/easynav_hybrid_localizer/share/easynav_hybrid_localizer/config
D=$(dirname $(readlink -f $0))
mkdir -p $RUNS/params $RUNS/logs
KIND=orbit${SUFFIX:+_$SUFFIX}
export RECORD_TOPICS="/localizer_node/orbit/pose"
HOST=""
if [ -n "${HOSTED:-}" ]; then
  KIND=arborbit${SUFFIX:+_$SUFFIX}
  HOST="$SA/arbiter.params.yaml $D/orbit/hosted.params.yaml"
  export RECORD_TOPICS="/localizer_node/arbiter/pose /localizer_node/arbiter/status /localizer_node/arbiter/sources/orbit"
fi
export PLAY_EXTRA="--qos-profile-overrides-path $SA/bench/play_qos.yaml"
if [[ $SEQ == seq_* ]]; then
  NAME=${KIND}_${MAP}_${SEQ}
  BAG=${BENCH:-$HOME/inout_data/bench}/$SEQ/bag
  INIT=$RUNS/params/orbit_$SEQ.params.yaml
  python3 - $BAG/../gt_map.tum > $INIT <<'PY'
import math, sys
for line in open(sys.argv[1]):
    if line.startswith('#'):
        continue
    t, x, y, z, qx, qy, qz, qw = map(float, line.split())
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    print('localizer_node:\n  ros__parameters:\n    orbit:\n      initial_pose: {x: %.3f, y: %.3f, yaw: %.4f, '
          'std_dev_xy: 0.2, std_dev_yaw: 0.05, use_last_known: false}' % (x, y, yaw))
    break
PY
  export PLAY_EXTRA="$PLAY_EXTRA --exclude-topics /clock" COND_PARAMS="gnss.input:=/gps/fix"
  PARAMS="$SA/bench/common.params.yaml $D/orbit/orbit.params.yaml $SA/bench/map_$MAP.params.yaml $INIT"
  # the bench's fixes are stamped in gps_link, which its TF tree lacks (the URDF's frame is gps__link)
  set +u; source /opt/ros/rolling/setup.bash; set -u
  ROS_DOMAIN_ID=$DOM ros2 run tf2_ros static_transform_publisher --x -0.24 --y 0.095 --z 0.383 \
    --frame-id base_footprint --child-frame-id gps_link > /dev/null 2>&1 &
  PID_TF=$!
else
  NAME=${KIND}_${MAP}_real_${SEQ}
  BAG=${REAL_BAGS:-$HOME/inout_data/eval/online/real_bags}/$SEQ
  INIT=$RUNS/params/orbit_real_$SEQ.params.yaml
  # the AMCL's initial pose of the sequence, for the orbit plugin
  sed -e 's/amcl:/orbit:/' $SA/real/$SEQ.params.yaml > $INIT
  export IMU_GYRO_YAW=1
  PARAMS="$SA/real/common.params.yaml $D/orbit/orbit.params.yaml $D/orbit/orbit_real.params.yaml $SH/imu_gyro_yaw.params.yaml $SA/real/map_${SEQ}_$MAP.params.yaml $INIT"
fi
PID_DEG=""; PID_TF=${PID_TF:-}
if [ -n "${DEGRADE:-}" ]; then
  set +u; source /opt/ros/rolling/setup.bash; set -u
  export PLAY_EXTRA="$PLAY_EXTRA --remap /tf:=/tf_raw"
  if [[ $SEQ == seq_* ]]; then
    printf 'sensors_node:\n  ros__parameters:\n    imu:\n      topic: /imu/data_degraded\n' > $RUNS/params/degraded_inputs.params.yaml
    PARAMS="$PARAMS $RUNS/params/degraded_inputs.params.yaml"
    export COND_PARAMS="gnss.input:=/gps/fix_degraded"
  else
    export COND_PARAMS="gnss.input:=/gps/fix_degraded imu.input:=/imu/data_degraded"
  fi
  ARGS=(); for p in $DEGRADE; do ARGS+=(-p "$p"); done
  ROS_DOMAIN_ID=$DOM python3 $D/degrade_inputs.py --ros-args "${ARGS[@]}" > $RUNS/logs/$NAME.degrade.log 2>&1 &
  PID_DEG=$!
fi
$IW/src/easynav_inout_localization/easynav_hybrid_localizer/scripts/run_experiment.sh $NAME $DOM $BAG 1.0 \
  $PARAMS $HOST ${EXTRA_PARAMS:-} > /dev/null 2>&1
[ -n "$PID_DEG" ] && kill -INT $PID_DEG 2>/dev/null
[ -n "$PID_TF" ] && kill -INT $PID_TF 2>/dev/null
echo "done $NAME $(date +%T)"
