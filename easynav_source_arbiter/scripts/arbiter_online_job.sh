#!/usr/bin/env bash
# One online run of SourceArbiter on a project scenario (easynav_hybrid_localizer's
# run_experiment.sh and dataset configurations).
# usage: arbiter_online_job.sh <mode> <case> <ROS_DOMAIN_ID>
#   mode: arb (amcl + gnss), arbL (+ LiDAR odometry, estimation only), arbK<s> (kidnapped at <s> s),
#         arbU (+ emulated UWB under cover, simulation only), arbUo (UWB + GNSS, no AMCL, simulation),
#         arbF (as FusionLocalizer's global stage, URJC only; arbFl: predicting with its local
#         filter), any of them with a suffix _<tag> to
#         keep runs apart (e.g. arb_q)
#   case: p0<0|1|2>_full p0<0|1|2>_indoor b01_full b01_indoor pk_full pk_indoor <corridor|campus>_<f9p|urjc|gq7>
#         <gi1|gi2|gb1|gc1>_<full|indoor> (URJC GPS sequences of 2026-11-13 on the campus map:
#         gps_inout_1/2, gps_inout_bridge_1, gps_inout_canyon)
#         s<gi1|gi2|gb1|gc1>_<full|indoor> (their simulated twins: inout_sim world urjc_<route>, the
#         real trajectory replayed, GNSS profile urjc_data; bag $H/sim/bags/urjc_<route>_s1)
#   env: EXTRA_PARAMS="<params.yaml> ..." loaded last
# A batch: printf "arb b01_full 101\narbL b01_full 102\n" | xargs -P 7 -L 1 arbiter_online_job.sh
set -u
M=$1; CASE=$2; DOM=$3
MODE=${M%%_*}
WS=${INOUT_WS:-/home/migueldm/C_Easynav}; H=${INOUT_DATA:-/naspool/bagfiles/in_out/hybrid_loc_ws}
C=$WS/install/easynav_hybrid_localizer/share/easynav_hybrid_localizer/config
A=$WS/install/easynav_source_arbiter/share/easynav_source_arbiter/config
RUN=$WS/src/easynav_hybrid_localizer/scripts/run_experiment.sh
LOC=($C/amcl.params.yaml $A/arbiter.params.yaml)
case $MODE in
  arbL) export LIDAR_POINTS=/points; [[ $CASE == p0* ]] && export LIDAR_POINTS=/front_laser/points
        LOC+=($A/arbiter_lidar.params.yaml);;
  arbK*) K=${MODE#arbK}; KF=$H/arbiter/logs/kidnap_$K.params.yaml; mkdir -p $H/arbiter/logs
        printf "localizer_node:\n  ros__parameters:\n    arbiter:\n      test:\n        kidnap_at: %s.0\n        kidnap_offset: [8.0, -5.0, 0.3]\n" $K > $KF
        LOC+=($KF);;
  arbF) LOC=($C/amcl.params.yaml $A/arbiter_fusion.params.yaml);;
  arbFl) LF=$H/arbiter/logs/fusion_local.params.yaml; mkdir -p $H/arbiter/logs
        printf "localizer_node:\n  ros__parameters:\n    fusion:\n      global_filter:\n        heading: odom\n        odometry:\n          source: local_filter\n" > $LF
        LOC=($C/amcl.params.yaml $A/arbiter_fusion.params.yaml $LF);;
  arbU|arbUo) export UWB_REGIONS=$WS/install/inout_sim/share/inout_sim/config/${CASE%%_*}_regions.yaml
        LOC+=($A/arbiter_uwb.params.yaml)
        if [ $MODE = arbUo ]; then
          UF=$H/arbiter/logs/uwb_only.params.yaml; mkdir -p $H/arbiter/logs
          printf "localizer_node:\n  ros__parameters:\n    arbiter:\n      sources: [gnss, uwb]\n" > $UF
          LOC+=($UF)
        fi;;
esac
if [[ $MODE == arbF* ]]; then
  export RECORD_TOPICS="/localizer_node/fusion/global_filter/status /localizer_node/fusion/global_filter/pose /localizer_node/fusion/global_filter/sources/amcl"
else
  export RECORD_TOPICS="/localizer_node/arbiter/status /localizer_node/arbiter/pose /localizer_node/arbiter/sources/amcl /localizer_node/arbiter/sources/uwb /uwb/emulator"
fi
# URJC bags other than prueba_00 (the default in amcl.params.yaml): their starting pose
URJC_START=""; [[ $CASE == p0[1-9]_* ]] && URJC_START=$C/urjc_prueba_${CASE:1:2}.params.yaml
# URJC GPS sequences of 2026-11-13 ($H/urjc_gps, sqlite3 copies without the cameras)
GB=""
case ${CASE%%_*} in gi1) GB=gps_inout_1;; gi2) GB=gps_inout_2;; gb1) GB=gps_inout_bridge_1;; gc1) GB=gps_inout_canyon;; esac
case $CASE in
  p0[0-9]_full) export IMU_GYRO_YAW=1; ARGS=(${INOUT_BAGS:-/naspool/bagfiles/two_floors}/prueba_${CASE:1:2} 1.0 $C/common.params.yaml "${LOC[@]}" $C/imu_gyro_yaw.params.yaml $URJC_START);;
  p0[0-9]_indoor) export IMU_GYRO_YAW=1; ARGS=(${INOUT_BAGS:-/naspool/bagfiles/two_floors}/prueba_${CASE:1:2} 1.0 $C/common.params.yaml "${LOC[@]}" $C/imu_gyro_yaw.params.yaml $C/indoor_map.params.yaml $URJC_START);;
  g[ibc][12]_full) export IMU_GYRO_YAW=1; ARGS=($H/urjc_gps/$GB 1.0 $C/common.params.yaml "${LOC[@]}" $C/imu_gyro_yaw.params.yaml $C/urjc_campus_map.params.yaml $C/urjc_${CASE%%_*}.params.yaml);;
  g[ibc][12]_indoor) export IMU_GYRO_YAW=1; ARGS=($H/urjc_gps/$GB 1.0 $C/common.params.yaml "${LOC[@]}" $C/imu_gyro_yaw.params.yaml $C/urjc_campus_indoor_map.params.yaml $C/urjc_${CASE%%_*}.params.yaml);;
  sg[ibc][12]_full|sg[ibc][12]_indoor) R=${CASE:1:3}
    export PLAY_EXTRA="--exclude-topics /clock" COND_PARAMS="gnss.input:=/gps/urjc_data/fix"
    MAPS=""; [[ $CASE == *_indoor ]] && MAPS=$C/urjc_campus_indoor_map.params.yaml
    ARGS=($H/sim/bags/urjc_${R}_s1 1.0 $C/sim/common.params.yaml "${LOC[@]}" $C/sim/overrides.params.yaml $A/arbiter_sim.params.yaml $C/sim/urjc_$R.params.yaml $MAPS);;
  b01_full)   ARGS=($H/i2nav/ros2/building01 1.0 $C/i2nav/common.params.yaml "${LOC[@]}" $C/i2nav/overrides.params.yaml $A/arbiter_i2nav.params.yaml $C/i2nav/building01.params.yaml);;
  b01_indoor) ARGS=($H/i2nav/ros2/building01 1.0 $C/i2nav/common.params.yaml "${LOC[@]}" $C/i2nav/overrides.params.yaml $A/arbiter_i2nav.params.yaml $C/i2nav/building01.params.yaml $C/i2nav/building01_indoor_map.params.yaml);;
  pk_full)    ARGS=($H/i2nav/ros2/parking00 1.0 $C/i2nav/common.params.yaml "${LOC[@]}" $C/i2nav/overrides.params.yaml $A/arbiter_i2nav.params.yaml $C/i2nav/parking00.params.yaml);;
  pk_indoor)  ARGS=($H/i2nav/ros2/parking00 1.0 $C/i2nav/common.params.yaml "${LOC[@]}" $C/i2nav/overrides.params.yaml $A/arbiter_i2nav.params.yaml $C/i2nav/parking00.params.yaml $C/i2nav/parking00_indoor_map.params.yaml);;
  corridor_*|campus_*) W=${CASE%%_*}; P=${CASE##*_}
    export PLAY_EXTRA="--exclude-topics /clock" COND_PARAMS="gnss.input:=/gps/$P/fix"
    ARGS=($H/sim/bags/${W}_s1 1.0 $C/sim/common.params.yaml "${LOC[@]}" $C/sim/overrides.params.yaml $A/arbiter_sim.params.yaml $C/sim/$W.params.yaml);;
esac
for e in ${EXTRA_PARAMS:-}; do ARGS+=($e); done
$RUN ${M}_$CASE $DOM "${ARGS[@]}" > /dev/null 2>&1
echo "done ${M}_$CASE $(date -u +%T)"
