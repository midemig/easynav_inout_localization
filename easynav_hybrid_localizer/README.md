# easynav_hybrid_localizer

## Description

Indoor/outdoor localization for EasyNav, without changing EasyNav or its plugins:

- **`HybridLocalizer`**: a localizer plugin that runs a map-based localizer (the NavMap AMCL) and a
  GNSS fusion localizer (`FusionLocalizer`, dual UKF) in parallel, judges which one to trust and
  blends them with smooth transitions.
- **`TchLocalizer`**: a localizer plugin that hosts the same map localizer and fuses it with the
  wheel odometry, other odometries (e.g. `scripts/lidar_odometry.py`, a light LiDAR odometry) and
  the raw GNSS fixes in one filter (pose, odometry scale errors, GNSS session and multipath
  biases), whose noise is learnt and whose sources are supervised from their increments with an
  N-cornered hat (`TchFilter`, ROS-free; `tch_replay` runs it offline on recorded inputs).
- **Localizer switching with the recovery system** (`SwitchingRecoveryManager`,
  `LocalizationSourceEvaluator`, `LocalizerSwitchMitigation`): switches the localizer plugin
  (AMCL <-> FusionLocalizer) through EasyNav's run-time reconfiguration. Kept as the baseline of
  EasyNav's own mechanism; `HybridLocalizer` is the recommended option (see Results).
- **Tools**: `navmap_from_viewpoints` builds the NavMap and Bonxai maps of a mapping run (cloud with
  sensor positions), and checks a route against a NavMap; `sensor_conditioner` fixes inputs the
  localizers cannot use as they come (GNSS stamped by an unsynchronized clock, IMU yaw jumping
  indoors).
- **Maps** of the two-floor URJC building (built from the mapping run `prueba_03`, georeferenced,
  lower floor ground at z = 0), configurations, a launcher and the experiment script.

## How HybridLocalizer works

```
              sensors_node (shared NavState: clouds, IMU, GNSS, maps)
                  |  forwarded every cycle
       +----------+-----------+
       v                      v
  [map] NavMap AMCL      [gnss] FusionLocalizer          plugins on this node ("amcl",
  private NavState       private NavState                "fusion"), publish_tf off
       | robot_pose           | robot_pose
       v                      v
  health: deviation,     health: reported sigma, fix age,
  scan-map score,        chi-square vs map + bias /
  odometry consistency   jump test vs odometry
       \                     /
        +--> arbitration (hysteresis, weights, GNSS-map bias, dead reckoning)
                  |  target map -> odom
                  v
        transition controller (first order, bounded speed)  -->  map -> odom, robot_pose
                  |
        re-seeding: GNSS filter <- map (indoors); AMCL <- GNSS (diverged outdoors)
```

1. **Hosting.** Each localizer is an ordinary localizer plugin, created by this plugin on its own
   node under its usual name (`map.name`, `gnss.name`: by default `amcl` and `fusion`), so it takes
   its usual parameters (`amcl.*`, `fusion.*`: load `amcl.params.yaml` and `fusion.params.yaml`
   before `hybrid.params.yaml`) and EasyNav runs its callbacks as those of any localizer of the node:
   this plugin spins nothing. It calls their `update_rt()` and `update()` from its own, each with its
   own `NavState`, and hands poses over by writing `localizer.reset_pose` in it.
2. **Health**, with hysteresis (on after `time_on` good, off after `time_off` bad):
   - GNSS: reported deviation (`sigma_good` / `sigma_bad`), fix age, the GNSS filter's own
     deviation, and the consistency of each fix: a chi-square test against the map estimate plus
     the learned bias while the map is healthy, else a jump test against the odometry.
   - Map: the AMCL deviation, the fraction of the scan on occupied voxels of the Bonxai map at its
     estimate (and at the GNSS one: a clearly better fit far away means it diverged), and whether
     it moves as the odometry does (a particle filter slides along featureless corridors with its
     particles together and the scan still fitting).
3. **Arbitration.** Map only -> map; GNSS only -> GNSS; both -> inverse-variance weights; neither ->
   the map if merely uncertain, dead reckoning (wheels' translation + IMU turns, started from the
   pose before the source began to degrade) for up to `dead_reckoning_max_time`, a fair GNSS, or
   dead reckoning (ERROR diagnostic `localizer.hybrid` after that time). A source that turns bad
   leaves at once; one that turns healthy enters within `blend_time`.
4. **GNSS-map offset.** While both are healthy it learns the offset between the GNSS estimate and
   the map one (the receiver's bias of the day, the error of the map's georeferencing), so the
   GNSS estimate is consistent with the map when it takes over.
5. **Transition controller.** The published pose follows the target with time constant `tau`, at a
   speed bounded by `max_linear_speed + relative_speed * error` (and likewise in rotation): no jump
   of map -> odom, however large the change of source.
6. **Re-seeding.** The GNSS filter is kept at the map estimate while the fixes are unusable
   (through its global filter's `set_pose`: its `initialpose` would move its GNSS frame instead),
   so it takes over from the right pose and heading; the AMCL is relocalized from the GNSS estimate
   after `reseed.map_after` s diverged with a healthy GNSS.

## How TchLocalizer works

```
  wheel odometry (odom -> base_footprint) + IMU yaw ---> predict: pose, distance and turn scale
                                                         errors, GNSS session + multipath biases
  other odometries (nav_msgs/Odometry, e.g. LiDAR) --+
  hosted AMCL (map_pose) ----------------------------+--> increments over each epoch (a fix, or 1 s)
  raw GNSS fixes ------------------------------------+    N-cornered hat: every source's noise
                                                          fault isolation, absolute tests, fusion
                                         filter pose --> transition controller --> map -> odom
  AMCL excluded: the map decides who is right (re-anchor the filter, or re-seed AMCL)
  GNSS consistent but rejected for long: kidnapping (the map decides, or the filter is re-initialized)
```

1. **Filter** (`TchFilter`, ROS-free; `tch_replay` runs it offline): an EKF of x, y, yaw, the
   wheels' distance and turn scale errors, the GNSS session bias (atmosphere: slow random walk)
   and multipath bias (Gauss-Markov), and a clone of the pose at each epoch's start (other
   odometries correct it with their relative pose over the epoch, if `odometries.fuse`).
2. **N-cornered hat.** Each source's increment over an epoch, in the robot frame at its start
   (longitudinal, lateral, yaw; the GNSS without yaw). Every pair's robust running second moment
   S_ij = C_i + C_j; all pairs solved by weighted least squares, with the wheels' noise model as a
   weak prior. Pairs of sources on the same sensor (a LiDAR odometry and AMCL) are not independent
   and never vouch for each other. With the wheels as the only odometry their noise is not
   resolvable (they are 10-100x more precise than AMCL and the GNSS over a second: the estimate of
   the smallest corner is noise of the order of the product of the other two deviations); a second
   odometry of similar precision (the LiDAR's) makes it so. The wheels' process noise follows the
   hat once resolved.
3. **GNSS.** White noise, multipath deviation and time constant (up to 2 min) and the session
   bias's drift from the variogram of the GNSS against the AMCL-held filter (lags 1-128 s), fitted
   only while it is consistent and says it is fine. The receiver's reported covariance only raises
   the multipath. Its time offset is estimated (diagnostic; `analysis/tch_sync.py` measures every
   source's from turns, speed changes and the residual's correlation with the velocity).
4. **Fault isolation**, per epoch: the reference is the wheels plus the fused odometries that
   agree with them; each absolute source against it (and AMCL against the wheels over
   `map.slide_lag` s); the wheels slipped only if another sensor clearly says so. Plus the
   absolute tests against the prediction. `fail_count` of `fail_window` exclude, `ok_count` in a
   row at 95 % readmit (the GNSS with its multipath reset, its session bias kept).
5. **Who is wrong.** An excluded AMCL, consistent and converged: re-anchors the filter if the scan
   fits the map clearly better at its pose (or the GNSS, in use, confirms it); else AMCL is
   re-seeded at the filter's pose when the GNSS holds it and the scan fits there; if it does not, at the best fit within `seed.search_radius` (an error AMCL had may sit in the GNSS bias, where the GNSS alone cannot see it).
6. **Kidnapping.** A GNSS that says it is fine, travels the distance the wheels do, and is rejected
   by the absolute test for `kidnap.time` s: re-initializes the filter where it points (without its
   session bias) when nothing holds the filter, or when the scan fits better there (with no scan to
   fit: an offset no GNSS bias explains); AMCL is then re-seeded. Without GNSS a kidnapping is not
   detectable (until the GNSS returns). `test.kidnap_at` / `kidnap_offset` simulate one.
7. **Output**: as HybridLocalizer's transition controller and NavMap height following.

Parameters: `config/tch.params.yaml` (all documented); dataset overrides set `tch.gnss.antenna_offset`
and `tch.heading` (`odom` in the simulation, whose IMU orientation is the true one). Topics
(`<node>/tch/`): `pose`, `map_pose` (hosted AMCL), `status` (Float64MultiArray, only with
subscribers): `[0 t, 1 AMCL status (0 active, 1 excluded, 2 re-seeded), 2 GNSS status, 3-4 fused
AMCL / GNSS, 5 q_amcl, 6 q_gnss, 7 q_cross, 8 q_slide, 9 nis_amcl, 10 nis_gnss, 11-12 bias,
13 odometry scale, 14 position sigma, 15 yaw sigma, 16-17 AMCL increment var x/y, 18-19 GNSS
increment var x/y, 20 odometry hat ratio, 21 seed score, 22 time without a source, 23 z, 24 epoch
t, 25-27 filter x, y, yaw, 28 re-anchored, 29 kidnap re-init, 30 kidnap suspected, 31-32 session
bias, 33-34 multipath bias, 35 white sigma, 36 multipath sigma, 37 multipath tau, 38 session drift,
39 turn scale, 40-41 GNSS lag estimate and its error, 42-44 wheels' increment var long/lat/yaw,
45 wheels resolved, 46 first odometry fused, 47-49 its increment var long/lat/yaw]` (index 7: the
first other odometry's test statistic). NavState: `robot_pose`, `localizer.tch.amcl_status`,
`localizer.tch.gnss_status`, diagnostic `localizer.<name>` (`hardware_id` `localizer.tch`: WARN
after 5 s without a source, ERROR after `dead_reckoning_max_time`).

```bash
# TchLocalizer on a bag (URJC; i2Nav: i2nav/common + amcl + tch + i2nav/overrides + i2nav/<seq>)
IMU_GYRO_YAW=1 scripts/run_experiment.sh tch_p00 41 <bag> 1.0 config/common.params.yaml \
  config/amcl.params.yaml config/tch.params.yaml config/imu_gyro_yaw.params.yaml
# TchFilter offline on recorded inputs (datasets/i2nav_tools/analysis/tch_data.py writes them)
ros2 run easynav_hybrid_localizer tch_replay <events.csv> <out prefix> [param=value ...]
```

## Plugins (pluginlib)

| Plugin | Base class | Library |
|---|---|---|
| `easynav_hybrid_localizer/HybridLocalizer` | `easynav::LocalizerMethodBase` | `easynav_hybrid_localizer` |
| `easynav_hybrid_localizer/TchLocalizer` | `easynav::LocalizerMethodBase` | `easynav_hybrid_localizer` |
| `easynav_hybrid_localizer/SwitchingRecoveryManager` | `easynav::RecoveryManagerBase` | `easynav_localizer_switching` |
| `easynav_hybrid_localizer/LocalizationSourceEvaluator` | `easynav_diagnostic_recovery::RecoveryEvaluatorBase` | `easynav_localizer_switching` |
| `easynav_hybrid_localizer/LocalizerSwitchMitigation` | `easynav_diagnostic_recovery::RecoveryMitigationBase` | `easynav_localizer_switching` |

## HybridLocalizer parameters

Under the plugin name (`<name>.`). The hosted localizers take their own, unchanged, under their
names: `<name>.map.name` and `<name>.gnss.name` (defaults `amcl`, `fusion`); their classes come
from `<map name>.plugin` and `<gnss name>.plugin` (defaults `easynav_navmap_localizer/AMCLLocalizer`
and `easynav_fusion_localizer/FusionLocalizer`). Hosted, they need `amcl.publish_tf: false`,
`fusion.global_filter.publish_tf: false` and `fusion.initial_pose.shift_gnss_origin: false`
(set by `config/hybrid.params.yaml`). `config/hybrid.params.yaml` documents every value.

| Name | Default | Description |
|---|---:|---|
| `gnss_health.sigma_good` / `sigma_bad` | 2.5 / 4.0 | Reported deviation (m) for a good / bad fix |
| `gnss_health.time_on` / `time_off` | 3.0 / 1.0 | Hysteresis (s) |
| `gnss_health.max_age` | 2.0 | Oldest usable fix (s) |
| `gnss_health.nis_gate`, `nis_window`, `nis_max_fails` | 9.21, 5, 2 | Chi-square gate (2 dof, 99 %), window of fixes and failures allowed |
| `gnss_health.jump_min`, `jump_k` | 1.5, 1.0 | Jump test gate: max(jump_min, jump_k * sigma) (m) |
| `gnss_health.estimate_sigma_max` | 3.0 | Largest deviation of the GNSS filter's estimate (m) |
| `gnss_health.antenna_offset` | [0, 0] | base_footprint -> antenna (x, y) (m) |
| `map_health.sigma_max`, `yaw_sigma_max` | 0.5, 0.25 | Largest AMCL deviation (m, rad) |
| `map_health.score_min`, `score_margin` | 0.45, 0.15 | Scan-map score for a healthy map; margin by which the GNSS estimate must fit better to call it diverged |
| `map_health.time_on` / `time_off` | 1.0 / 1.0 | Hysteresis (s) |
| `map_health.fallback_sigma` | 1.5 | Largest deviation (m) of a merely uncertain map estimate |
| `map_health.slide_window`, `slide_min_distance`, `slide_tolerance`, `slide_time_off` | 4.0, 1.0, 0.15, 1.0 | Odometry consistency: distance moved in the window must agree within the tolerance |
| `map_score.points`, `min_height`, `max_range`, `voxel` | 600, 0.3, 30.0, 0.3 | Scan points scored |
| `blend_time` | 4.0 | Time (s) for a source that becomes healthy to enter |
| `dead_reckoning_max_time` | 30.0 | Dead reckoning (s) before a fair GNSS; ERROR diagnostic after it |
| `bias.enabled`, `time_constant`, `max` | true, 30.0, 10.0 | GNSS-map offset estimation |
| `transition.tau`, `max_linear_speed`, `max_angular_speed`, `relative_speed` | 0.3, 0.5, 0.3, 0.2 | Transition controller |
| `reseed.gnss_period`, `gnss_score_min`, `gnss_map_sigma_max`, `gnss_sigma` | 2.0, 0.5, 0.5, 1.0 | GNSS filter re-seeding from the map |
| `reseed.map_after`, `map_min_distance`, `map_period` | 5.0, 2.0, 10.0 | AMCL relocalization from the GNSS |

## Interfaces

| Direction | Topic | Type | Purpose |
|---|---|---|---|
| Publisher | `<node>/<name>/pose` | `geometry_msgs/PoseWithCovarianceStamped` | Output pose |
| Publisher | `<node>/<name>/map_pose`, `<node>/<name>/gnss_pose` | `geometry_msgs/PoseWithCovarianceStamped` | Hosted localizers' estimates (the GNSS one in its own frame) |
| Publisher | `<node>/<name>/status` | `std_msgs/Float64MultiArray` | t, mode, GNSS weight, map ok, GNSS ok, GNSS sigma, test value, GNSS estimate sigma, map sigma, map score, GNSS score, bias x/y/yaw, transition residual, map and GNSS corrections, z, slide ratio, map consistent, dead reckoning time |
| Publisher | `/tf` | `map -> odom` | The only publisher of it |
| Hosted NavStates | `localizer.reset_pose` | `geometry_msgs/PoseWithCovarianceStamped` | Pose handed over to a hosted localizer (one per stamp) |

## NavState keys

| Key | Access | Notes |
|---|---|---|
| clouds, `imu`, `gnss` group, `map.navmap`, `map.bonxai` | Read | Forwarded to the hosted localizers |
| `robot_pose` | Write | `nav_msgs/Odometry`, map frame, with covariance |
| `diagnostics.localizer.<name>` | Write | `hardware_id = localizer.hybrid`; WARN on degraded or dead reckoning, ERROR after `dead_reckoning_max_time` without a source |
| `localizer.hybrid.mode`, `localizer.hybrid.gnss_weight` | Write | 0 none, 1 map, 2 GNSS, 3 both, 4 dead reckoning, 5 degraded map, 6 degraded GNSS |

## Requirements on the hosted plugins

Both plugins provide what hosting needs (added to them for this purpose):

- `AMCLLocalizer`: `publish_tf` (off: neither TF nor the `RTTFBuffer`), `reset_pose()` and the
  NavState key `localizer.reset_pose` (particles drawn from the pose's full (x, y, yaw)
  covariance, at its height: also on the upper floor of a multi-level map).
- `FusionLocalizer`: `reset_pose()` and `localizer.reset_pose` (the global filter takes the pose and
  its covariance without moving its GNSS frame); `initial_pose.shift_gnss_origin` for
  `initialpose`; the last known pose no longer moves the GNSS frame; poses are applied in its RT
  cycle, which owns the filters.
- `FusionLocalizer` reads the GNSS from the NavState group `gnss`: the GNSS sensor needs `group: gnss`.

The upstream `easynav_plugins` (rolling, 6228395) lacks the hosting additions except the RT
handover of the AMCL particles: `docs/easynav_plugins_hosting.patch` adds them (`git apply` in
`easynav_plugins`).

## Running

```bash
ros2 launch easynav_hybrid_localizer hybrid_localizer.launch.py localizer:=hybrid
ros2 bag play ~/bagfiles/prueba_00 --clock 100
# or, the experiments with recording:
scripts/run_experiment.sh <name> <domain_id> <bag> <rate> config/common.params.yaml config/hybrid.params.yaml ...
```

## i2Nav-Robot sequences

Indoor/outdoor sequences of the [i2Nav-Robot](https://github.com/i2Nav-WHU/i2Nav-Robot) dataset
(building01, parking00; building00 outdoors with degraded GNSS), prepared with
`datasets/i2nav_tools/prepare_sequence.sh <seq>` of the workspace: ROS2 bag (Mid360 as
`/points`, ADIS16465 as `/imu/data`, F9P as `/gps/fix`, OEM719 RTK as `/gps/rtk/fix`, `/odom`
and `odom -> base_footprint` from the chassis speed and the gyro, `/ground_truth/odom`), the
ground truth in the map frame (georeferenced with the RTK fixes), the NavMap and Bonxai maps built
from the Mid360 clouds at the ground-truth poses (`maps/i2nav`) and `config/i2nav/<seq>.params.yaml`.

```bash
ros2 launch easynav_hybrid_localizer hybrid_localizer.launch.py localizer:=hybrid \
  dataset:=building01 imu_gyro_yaw:=false [indoor_map:=true]
ros2 bag play <i2nav>/ros2/building01 --clock 100
```

- The IMU's yaw starts at the robot's initial heading in the map frame (the ADIS16465 has no
  magnetometer; the localizers expect an absolute yaw) and then integrates the gyro, with its
  bias calibrated while the robot stands still at the start.
- The NavMap only has the drivable surface (points near the route's height), so that the AMCL
  particles cannot climb onto cars or ceilings; the Bonxai map has the whole cloud.
- `indoor_map:=true` (`datasets/i2nav_tools/prepare_indoor_map.sh <seq>`): the Bonxai map only
  has what was seen while the GNSS was bad (no fix or F9P sigma > 4 m), as `indoor_map` for the
  URJC bags; outdoors the GNSS has to take over.
- Indoor stretches (F9P without fix or sigma > 4 m, s from the start): building01 424-567,
  815-920, 1240-1327; parking00 230-356, 589-702, 993-1112.

The maps come from the same run with its ground truth (the dataset does not publish its prebuilt
map): the AMCL's errors are a lower bound.

## License

Apache-2.0
