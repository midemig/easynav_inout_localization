#!/usr/bin/env bash
# One online run (EasyNav + hosted AMCL) of an arbiter on a real URJC sequence of 2026-11-13.
# usage: run_real.sh <new|old> <gi1|gi2|gb1|gc1> <full|indoor> <ROS_DOMAIN_ID>
#   new: easynav_arbiter_localizer/ArbiterLocalizer; old: easynav_source_arbiter/SourceArbiter
#   bags: prepare_real_bags.py; maps and initial poses: prepare_real_maps.py (the map of a sequence comes
#   from the other sequences)
#   env: EXTRA_PARAMS="<yaml> ..." loaded last; REAL_BAGS (bags), OUT (runs)
set -u
KIND=$1; SEQ=$2; MAP=$3; DOM=$4
export WS=${INOUT_WS:-$HOME/inout_ws}
BAGS=${REAL_BAGS:-$HOME/inout_data/eval/online/real_bags}
export RUNS=${OUT:-$HOME/inout_data/eval/online/runs}
SH=$WS/install/easynav_hybrid_localizer/share/easynav_hybrid_localizer/config
SA=$WS/install/easynav_arbiter_localizer/share/easynav_arbiter_localizer/config
SO=$WS/install/easynav_source_arbiter/share/easynav_source_arbiter/config
NAME=${KIND}_${MAP}_real_${SEQ}
ARB=$SA/arbiter.params.yaml; [ $KIND = old ] && ARB=$SO/arbiter.params.yaml
# the IMU's absolute yaw jumps indoors: sensor_conditioner republishes it with the gyro-integrated yaw
export IMU_GYRO_YAW=1
export PLAY_EXTRA="--qos-profile-overrides-path $SA/bench/play_qos.yaml"
export RECORD_TOPICS="/localizer_node/arbiter/pose /localizer_node/arbiter/status /localizer_node/arbiter/sources/amcl"
$WS/src/easynav_inout_localization/easynav_hybrid_localizer/scripts/run_experiment.sh $NAME $DOM $BAGS/$SEQ 1.0 \
  $SA/real/common.params.yaml $SH/amcl.params.yaml $ARB $SH/imu_gyro_yaw.params.yaml \
  $SA/real/map_${SEQ}_$MAP.params.yaml $SA/real/$SEQ.params.yaml ${EXTRA_PARAMS:-} > /dev/null 2>&1
echo "done $NAME $(date +%T)"
