#!/usr/bin/env bash
# End-to-end test of the i2Nav tools on a synthetic sequence (a loop in a box-shaped room):
# conversion, map, configuration, and the hybrid localizer replaying it. Leaves no maps or
# configuration in the package (it removes the synth ones at the end).
#
# usage: run_synthetic.sh <work_dir> [calibration.yaml]
set -euo pipefail
S=$1
CALIB=${2:-${INOUT_DATA:-/naspool/bagfiles/in_out/hybrid_loc_ws}/i2nav/raw/calibration.yaml}
TOOLS=$(cd "$(dirname "$0")/.." && pwd)
WS=${WS:-${INOUT_WS:-/home/migueldm/C_Easynav}}
PKG=$WS/src/easynav_hybrid_localizer
export PYTHONPATH=$TOOLS
PY="python3 -P"
rm -rf "$S"; mkdir -p "$S"

$PY "$TOOLS/test/make_synthetic.py" "$S"
$PY "$TOOLS/i2nav_to_ros2.py" --raw "$S/synth" --seq synth --calib "$CALIB" \
  --odo-speed "$S/synth/synth_ODO_SPEED.txt" --out "$S/out" | grep -E 'georeference|written'
$PY "$TOOLS/build_map_cloud.py" --bag "$S/synth/synth.bag" --gt "$S/out/synth_gt_map.tum" \
  --calib "$CALIB" --out "$S/out/synth_vp.pcd" --every 1 | tail -1

set +u
source /opt/ros/rolling/setup.bash
source "$WS/install/setup.bash"
set -u
mkdir -p "$PKG/maps/i2nav"
ros2 run easynav_hybrid_localizer navmap_from_viewpoints --input "$S/out/synth_vp.pcd" \
  --navmap "$PKG/maps/i2nav/synth.navmap" --bonxai "$PKG/maps/i2nav/synth_bonxai.pcd" | tail -3
$PY "$TOOLS/make_i2nav_config.py" --seq synth --georef "$S/out/synth_georef.yaml" \
  --gt "$S/out/synth_gt_map.tum" --out "$PKG/config/i2nav/synth.params.yaml"
(cd "$WS" && colcon build --symlink-install --packages-select easynav_hybrid_localizer \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF > /dev/null)

C=$(ros2 pkg prefix easynav_hybrid_localizer)/share/easynav_hybrid_localizer/config
RUNS=$S/runs RECORD_TOPICS="/localizer_node/hybrid/status /localizer_node/hybrid/pose \
/localizer_node/hybrid/map_pose" \
  "$PKG/scripts/run_experiment.sh" synth_hybrid "${DOMAIN:-64}" "$S/out/synth" 1.0 \
  "$C/i2nav/common.params.yaml" "$C/amcl.params.yaml" "$C/fusion.params.yaml" \
  "$C/hybrid.params.yaml" "$C/i2nav/overrides.params.yaml" "$C/i2nav/synth.params.yaml" | tail -1
$PY "$TOOLS/eval_run.py" "$S/runs/synth_hybrid" --ref "$S/out/synth_gt_map.tum"
$PY "$TOOLS/eval_run.py" "$S/runs/synth_hybrid" --ref "$S/out/synth_gt_map.tum" \
  --topic /localizer_node/hybrid/map_pose | head -1

rm -f "$PKG/maps/i2nav/synth.navmap" "$PKG/maps/i2nav/synth_bonxai.pcd" \
  "$PKG/config/i2nav/synth.params.yaml"
