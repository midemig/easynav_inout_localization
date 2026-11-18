#!/usr/bin/env bash
# Replays a bag through EasyNav with a given localizer configuration and records its output.
#
# usage: run_experiment.sh <name> <ros_domain_id> <bag_dir> <rate> <params.yaml> [more params...]
#   env: IMU_GYRO_YAW=1 to republish the IMU with the yaw integrated from the gyro
#        RECORD_TOPICS="..." extra topics to record (besides /tf)
#        START_OFFSET=<s>, DURATION=<s> to replay part of the bag
#        WS=<workspace> (default $INOUT_WS), RUNS=<dir> where the runs go (default $INOUT_DATA/runs)
#        COND_PARAMS="name:=value ..." extra sensor_conditioner parameters (other topics)
#        PLAY_EXTRA="..." extra ros2 bag play arguments (e.g. --exclude-topics /clock for bags that
#        recorded their own clock)

NAME=$1; DOMAIN=$2; BAG=$3; RATE=$4; shift 4
PARAMS=("$@")

WS=${WS:-${INOUT_WS:-/home/migueldm/C_Easynav}}
RUNS=${RUNS:-${INOUT_DATA:-/naspool/bagfiles/in_out/hybrid_loc_ws}/runs}
OUT=$RUNS/$NAME
rm -rf "$OUT"; mkdir -p "$OUT"
source /opt/ros/rolling/setup.bash
source $WS/install/setup.bash
export ROS_DOMAIN_ID=$DOMAIN
export RCUTILS_LOGGING_BUFFERED_STREAM=1

PARAM_ARGS=()
for p in "${PARAMS[@]}"; do PARAM_ARGS+=(--params-file "$p"); done

COND_ARGS=(-p use_sim_time:=true)
if [ "${IMU_GYRO_YAW:-0}" = "1" ]; then
  COND_ARGS+=(-p imu.enabled:=true)
fi
for p in ${COND_PARAMS:-}; do COND_ARGS+=(-p "$p"); done

#        LIDAR_POINTS=<topic> also runs the light LiDAR odometry (/lidar_odom) on that cloud
if [ -n "${LIDAR_POINTS:-}" ]; then
  ros2 run easynav_hybrid_localizer lidar_odometry.py --ros-args -p use_sim_time:=true \
    -p points:=$LIDAR_POINTS > "$OUT/lidar_odometry.log" 2>&1 &
  PID_LIDAR=$!
fi

#        UWB_REGIONS=<regions.yaml> also runs inout_sim's UWB emulator (/uwb/pose) on the ground truth
if [ -n "${UWB_REGIONS:-}" ]; then
  ros2 run inout_sim uwb_emulator --ros-args -p use_sim_time:=true \
    -p regions_file:=$UWB_REGIONS > "$OUT/uwb_emulator.log" 2>&1 &
  PID_UWB=$!
fi

ros2 run easynav_hybrid_localizer sensor_conditioner --ros-args "${COND_ARGS[@]}" \
  > "$OUT/conditioner.log" 2>&1 &
PID_COND=$!

# The bag starts paused but publishing /clock: some plugins wait for the clock to configure
PLAY_ARGS=(--clock 100 -r "$RATE" --start-paused)
if [ -n "${START_OFFSET:-}" ]; then PLAY_ARGS+=(--start-offset "$START_OFFSET"); fi
if [ -n "${DURATION:-}" ]; then PLAY_ARGS+=(--playback-duration "$DURATION"); fi
for a in ${PLAY_EXTRA:-}; do PLAY_ARGS+=("$a"); done
ros2 bag play "$BAG" "${PLAY_ARGS[@]}" > "$OUT/play.log" 2>&1 &
PID_PLAY=$!
sleep 2

ros2 run easynav_system system_main --ros-args "${PARAM_ARGS[@]}" > "$OUT/easynav.log" 2>&1 &
PID_NAV=$!

# Wait until EasyNav is active (maps loaded)
for _ in $(seq 1 300); do
  if grep -q -E "Selected (NO )?Real-Time" "$OUT/easynav.log"; then break; fi
  sleep 1
done
sleep 3

ros2 bag record -s sqlite3 -o "$OUT/rec" --use-sim-time --topics /tf ${RECORD_TOPICS:-} \
  > "$OUT/record.log" 2>&1 &
PID_REC=$!
sleep 3

ros2 service call /rosbag2_player/resume rosbag2_interfaces/srv/Resume > /dev/null
wait $PID_PLAY
sleep 3

kill -INT $PID_REC; sleep 3
kill -INT $PID_NAV $PID_COND ${PID_LIDAR:-} ${PID_UWB:-}; sleep 5
kill -9 $PID_REC $PID_NAV $PID_COND ${PID_LIDAR:-} ${PID_UWB:-} 2>/dev/null
echo "done $NAME"
