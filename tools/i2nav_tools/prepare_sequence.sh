#!/usr/bin/env bash
# Prepares an i2Nav-Robot sequence for easynav_hybrid_localizer, once downloaded to $RAW/<seq>:
#   1. checks the bag's sha256 against the dataset's
#   2. converts it to ROS2 ($OUT/<seq>/) with its ground truth in the map frame
#   3. builds the NavMap (drivable surface) and Bonxai maps from the Mid360 clouds at the
#      ground-truth poses
#   4. writes config/i2nav/<seq>.params.yaml and installs maps and configuration
#
# usage: prepare_sequence.sh <seq>
#   env: RAW=<dir with <seq>/>, SKIP_SHA=1, SKIP_CONVERT=1, SKIP_CLOUD=1 (steps already done),
#        SKIP_BUILD=1 (do not install into the workspace), ANALYSIS_ONLY=1 (maps to
#        $I2NAV/maps only: no configuration, nothing in the package),
#        EVERY=<n> clouds for the map, AT128=1
set -euo pipefail
SEQ=$1
TOOLS=$(cd "$(dirname "$0")" && pwd)
WS=${WS:-${INOUT_WS:-/home/migueldm/C_Easynav}}
I2NAV=${I2NAV:-${INOUT_DATA:-/naspool/bagfiles/in_out/hybrid_loc_ws}/i2nav}
RAW=${RAW:-$I2NAV/raw}
OUT=$I2NAV/ros2
REPO=$WS/datasets/i2Nav-Robot-repo
PKG=$WS/src/easynav_hybrid_localizer
MAPS_OUT=$PKG/maps/i2nav
if [ "${ANALYSIS_ONLY:-0}" = "1" ]; then MAPS_OUT=$I2NAV/maps; SKIP_BUILD=1; fi
mkdir -p "$OUT" "$I2NAV/maps" "$MAPS_OUT"
PY="python3 -P"
export PYTHONPATH=$TOOLS

if [ "${SKIP_SHA:-0}" != "1" ]; then
  want=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2] + '.bag'])" \
    "$REPO/sha256sum/sha256sum.json" "$SEQ")
  got=$(sha256sum "$RAW/$SEQ/$SEQ.bag" | cut -d' ' -f1)
  [ "$want" = "$got" ] || { echo "sha256 mismatch for $SEQ.bag"; exit 1; }
  echo "sha256 ok"
fi

if [ "${SKIP_CONVERT:-0}" != "1" ]; then
  rm -rf "$OUT/$SEQ"
  $PY -u "$TOOLS/i2nav_to_ros2.py" --raw "$RAW/$SEQ" --seq "$SEQ" --calib "$RAW/calibration.yaml" \
    --odo-speed "$REPO/odo_speed/${SEQ}_ODO_SPEED.txt" --out "$OUT" ${AT128:+--at128} \
    2>&1 | tee "$OUT/${SEQ}_convert.log"
fi

if [ "${SKIP_CLOUD:-0}" != "1" ]; then
  $PY -u "$TOOLS/build_map_cloud.py" --bag "$RAW/$SEQ/$SEQ.bag" --gt "$OUT/${SEQ}_gt_map.tum" \
    --calib "$RAW/calibration.yaml" --out "$I2NAV/maps/${SEQ}_viewpoints.pcd" \
    --every "${EVERY:-2}" 2>&1 | tee "$I2NAV/maps/${SEQ}_cloud.log"
fi

set +u  # the ROS setup files use unset variables
source /opt/ros/rolling/setup.bash
source "$WS/install/setup.bash"
set -u
# NavMap from the drivable surface only (near the route's height); Bonxai from the whole cloud
$PY "$TOOLS/make_ground_cloud.py" --cloud "$I2NAV/maps/${SEQ}_viewpoints.pcd" \
  --gt "$OUT/${SEQ}_gt_map.tum" --out "$I2NAV/maps/${SEQ}_ground.pcd"
ros2 run easynav_hybrid_localizer navmap_from_viewpoints \
  --input "$I2NAV/maps/${SEQ}_ground.pcd" --navmap "$MAPS_OUT/$SEQ.navmap" \
  2>&1 | tee "$I2NAV/maps/${SEQ}_navmap.log"
ros2 run easynav_hybrid_localizer navmap_from_viewpoints \
  --input "$I2NAV/maps/${SEQ}_viewpoints.pcd" --bonxai "$MAPS_OUT/${SEQ}_bonxai.pcd" \
  2>&1 | tee -a "$I2NAV/maps/${SEQ}_navmap.log"
# Ground-truth route on the NavMap: how much of it the AMCL can follow
awk '!/^#/ {print $2, $3, $4}' "$OUT/${SEQ}_gt_map.tum" | awk 'NR % 50 == 1' \
  > "$I2NAV/maps/${SEQ}_route.txt"
ros2 run easynav_hybrid_localizer navmap_from_viewpoints --check-map "$MAPS_OUT/$SEQ.navmap" \
  --check-route "$I2NAV/maps/${SEQ}_route.txt" | grep '^Route'

[ "${ANALYSIS_ONLY:-0}" = "1" ] || $PY "$TOOLS/make_i2nav_config.py" --seq "$SEQ" --georef "$OUT/${SEQ}_georef.yaml" \
  --gt "$OUT/${SEQ}_gt_map.tum" --out "$PKG/config/i2nav/$SEQ.params.yaml"

if [ "${SKIP_BUILD:-0}" != "1" ]; then
  cd "$WS" && colcon build --symlink-install --packages-select easynav_hybrid_localizer \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF > /dev/null
fi
echo "$SEQ ready: bag $OUT/$SEQ, ground truth $OUT/${SEQ}_gt_map.tum"
