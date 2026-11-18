# easynav_source_arbiter

An evaluator, selector and fuser of localization sources for EasyNav. It is not a localizer of
its own: any number of localizers run at the same time (EasyNav localizer plugins hosted here,
sensors in the NavState such as a GNSS, ROS topics such as a UWB system or a LiDAR odometry); the
arbiter checks their covariances without ground truth, detects which one fails, estimates the
biases of the biased ones, fuses what is left on top of the odometry and publishes `map -> odom`
and `robot_pose`.

It runs as the node's localizer (`easynav_source_arbiter/SourceArbiter`) or as the global stage
of a `FusionLocalizer` (`fusion.global_filter.plugin`), whose local filter (wheels + gyro) then
gives the odometry.

## How it works

`ArbiterFilter` (ROS-free; `arbiter_replay` runs it offline) is an extended Kalman filter of the
planar pose, the odometry's distance scale error, and two biases per biased source: a permanent
one (GNSS atmosphere, UWB anchors' survey: a slow random walk that outlasts outages) and a
multipath one (GNSS multipath, UWB NLOS: Gauss-Markov, reset when the source comes back). The
odometry predicts; absolute sources correct; relative sources (other odometries) correct only if
`fuse` (relative poses over an epoch, with a clone of the pose at its start). Only unbiased sources
teach the odometry's scale: a biased source's moves are also its bias's (in a street canyon the
multipath changes every few metres; learnt from it, the scale went 9 % off and the filter drifted
away from a good AMCL).

What each source is comes from the configuration only (the localizers are unchanged):

| Setting | Meaning |
|---|---|
| `absolute` | a pose in the map frame (else an odometry, in its own frame) |
| `anchor` | absolute and unbiased: it defines the map frame (a map localizer on that map) |
| `bias` | absolute and biased (GNSS, UWB): permanent + multipath biases are states |
| `has_yaw` | it measures the heading |
| `sensor` | its physical sensor: sources on the same one never vouch for each other |
| `lever` | where its measured point is on the robot (GNSS antenna, UWB tag) |

Every epoch (a new estimate of the clock source, by default the first biased one, or every
`epoch.period` s) closes a window:

1. **N-cornered hat.** Each source moved by an increment over the window (robot frame at its
   start: along, across, yaw). For every pair, `S_ij = C_i + C_j`; a weighted least-squares
   solution of all the pairs, with the odometry's noise model as a weak prior, gives each
   source's increment covariance `C_i`. The smallest corner is resolved only if another source of
   similar precision is there (the odometry needs a LiDAR odometry for that), since its
   estimation noise is about the product of the other two deviations over sqrt(N).
2. **Checks.** Relative sources against the odometry (the odometry slipped only if every source
   on another sensor says so); absolute ones against the reference (odometry + fused odometries);
   anchors also over `supervision.slide_lag` s (slow slides); every absolute value against the
   filter's prediction. 3 failures in 5 epochs exclude a source, 3 passes readmit it.
3. **Health of the biased sources.** Used only while their reported deviation is under
   `max_sigma` (back under `health.hysteresis` x it), their own quality over `quality_min`, and
   their recent increment scatter under `jitter_max` times their usual. A GNSS converging after
   leaving a roof (tens of metres of error, slowly decreasing, with a large reported deviation)
   is kept out until it is good.
4. **Biases.** Learnt in absolute terms only in epochs where an anchor is fused too; without one,
   a bias follows only what its source moves beyond the odometry (`bias.track_without_anchor`; its
   value is not observable then). Coming back from being unusable, the multipath's uncertainty is
   reset to its prior; the permanent part is kept. A source reporting a growing deviation lets its
   multipath move faster.
5. **Who is wrong.** An excluded anchor that is consistent and converged re-anchors the filter if
   another source confirms it (a healthy biased source agrees with it within its bias) or its own
   quality is at least `quality_good`. Otherwise, while a biased source holds the filter (or no source
   has been in use for `seed.timeout` s: dead reckoning), the anchor is re-seeded there: a hint if it takes hints (some of its hypotheses where told; it moves
   there only if its own measurements fit better), else a reset. The seed's spread covers the
   (last) biased source's permanent bias prior: its bias may have taken in an error the anchor
   had. A re-anchoring keeps what the filter learnt of the odometry's scale.
6. **Kidnapping.** A healthy biased source that travels the distance the odometry does (a
   rotation-invariant test) but is rejected only in absolute terms for `kidnap.time` s: the
   anchor gets a hint where it points (it decides); with no anchor in use the filter is
   re-initialized from it; for anchors without hints, `kidnap.by_plausibility` re-initializes if
   its offset cannot be a bias. Without a biased source a kidnapping cannot be told.

Sources supported as inputs (`<source>.input`):

| Input | What | Settings |
|---|---|---|
| `algorithm` | an EasyNav localizer plugin hosted here (its own NavState and parameters under the source's name; set its `publish_tf: false`) | `plugin` |
| `navstate` | the GNSS fixes of a NavState group, converted to the map frame (UTM-aligned at `latitude_origin` / `longitude_origin`, by default `fusion.*`'s) | `group` |
| `topic` | `nav_msgs/Odometry` or `geometry_msgs/PoseWithCovarianceStamped` | `topic`, `message: odometry \| pose` |

Optional contract for hosted plugins (NavState keys in their own NavState): `localizer.quality`
(double, how well it fits its data, e.g. AMCL's fraction of scan hits at its best particles),
`localizer.accepts_hint` (true) and `localizer.pose_hint` (a `PoseWithCovarianceStamped`: draw a
fraction of the hypotheses there), `localizer.reset_pose` (start again there),
`localizer.accepts_fit` (true) and `localizer.fit_poses` (a `PoseArray`, stamped when the poses
were taken) answered in `localizer.fit` (`Float64MultiArray`: the request's stamp, then how well
its data fit each pose, on the quality's scale). Whatever a plugin lacks, the arbiter does
without: no quality, no health test on it; no hints, resets; no fits, re-anchoring by the other
confirmations and no grid search. The NavMap `AMCLLocalizer` provides all of them
(`easynav_plugins`, `hint_fraction`).

With fits, every cycle the anchor is asked about the filter's pose (and where a suspected
kidnapping points): if its data fit its own pose better than the filter's by `fit.margin`, the
filter re-anchors to it, whatever the other tests say (the filter being off, so may be its
heading, and an unsure filter passes the absolute test by chance; if the filter's pose fits
better, no other confirmation counts); a
kidnapping is believed, with the anchor in use, if its data fit better where the biased source
points, and dismissed if they fit better at the filter. While excluded, it is also asked about a
ring around its own pose (along and across its heading, at half and one `fit.ring_radius`): if
its data fit about as well there (within `fit.margin`: a corridor, a facade seen from a street),
where it is cannot be told and it re-anchors nothing, however well it fits or whoever confirms it
(hinted near a wrong filter it stays wrong along the corridor, and a biased source that held the
filter "confirms" it within its bias). A re-seed is first asked over a grid
(`fit.search_step`; as far as the seed may be off, three deviations, between one and two
`fit.search_radius`) around the filter's pose and goes to the best fit, or
nowhere if the best is under the anchor's `quality_min`.

## Outputs

| Kind | Name | Type | Notes |
|---|---|---|---|
| TF | `map -> odom` | | through a transition controller (no jumps) |
| NavState | `robot_pose` | `nav_msgs/Odometry` | map frame, covariance, on the NavMap surface |
| NavState | `localization.sources.<name>.pose` | `geometry_msgs/PoseWithCovarianceStamped` | each source's estimate |
| NavState | `localization.sources.<name>.status` | `diagnostic_msgs/DiagnosticStatus` | state, health, increment covariance, quality, biases |
| NavState | `diagnostics.localizer.<name>` | `diagnostic_msgs/DiagnosticStatus` | WARN after 5 s without an absolute source, ERROR after `dead_reckoning_max_time` |
| Topic | `<node>/<name>/pose` | `geometry_msgs/PoseWithCovarianceStamped` | output (dots in `<name>` become slashes) |
| Topic | `<node>/<name>/sources/<source>` | `geometry_msgs/PoseWithCovarianceStamped` | each source's estimate |
| Topic | `<node>/<name>/status` | `std_msgs/Float64MultiArray` | see below |

Status: `[0 t, 1-3 x y yaw, 4 position sigma, 5 yaw sigma, 6 odometry scale, 7 time without an
absolute source, 8 odometry slip, 9 re-anchored to (source index or -1), 10 re-initialized from,
11 kidnapping suspected, 12 request served to, 13-15 odometry's increment var along/across/yaw]`,
then 18 per source in configuration order: `status (0 active, 1 excluded, 2 re-seeded), healthy,
present, fused, increment test, absolute test, quality, increment var along/across/yaw, resolved,
jitter (recent / usual), bias x/y, permanent bias x/y, fit at the filter's pose, fit at the kidnap
pose` (NaN without fits).

## Configuration

`config/arbiter.params.yaml` documents every parameter (the common case: AMCL anchor + GNSS);
`arbiter_fusion.params.yaml` as FusionLocalizer's global stage; `arbiter_i2nav`, `arbiter_sim`
(dataset overrides); `arbiter_lidar` (+ LiDAR odometry), `arbiter_uwb` (+ UWB).

```bash
# On a bag (easynav_hybrid_localizer's run_experiment.sh and dataset configurations)
scripts/arbiter_online_job.sh arb b01_full 101     # modes: arb arbL arbK<s> arbF arbU arbUo
# Offline on recorded inputs (datasets/i2nav_tools/analysis/tch_data.py writes them)
ros2 run easynav_source_arbiter arbiter_replay <events.csv> <out prefix> [key=value ...]
```

## Limits

- Without an anchor the biases' values are not observable (only their changes): two biased
  sources (GNSS + UWB) agree with each other, not with the map.
- The odometry's covariance is resolved only with another odometry of similar precision; its
  turn noise (a gyro) is not resolvable with these sources. Give its prior pessimistic: an
  optimistic one weighs more in the hat and is not corrected.
- Permanent and multipath biases are separated by their dynamics, not observed apart: only
  their sum is well estimated.
- The heading drifts while no source with heading is in use (a GNSS position does not hold it):
  0.9-3.2 deg/min in the URJC bags. A drift state was tried and removed: not observable enough.
- A biased source alone after a stretch of dead reckoning keeps the error accumulated: its bias
  takes it in (nothing tells them apart until an anchor returns).
- A biased source that reports a small deviation while wrong (multipath by a building) is
  followed, within its multipath prior.
- Fusing a LiDAR odometry hurts in degenerate places (smooth corridors, empty open areas).
- A biased source's bias is learnt only while an anchor is in use. Leaving an indoor-only map
  while the GNSS is still unusable near the door (reported deviation over `max_sigma` for 20-30 s),
  nothing learns it: the filter then carries the GNSS's session bias (1-4.5 m on the URJC
  receiver, changing within a morning; see the 2026-11-13 analysis, gnss_predict.py).
- With a GNSS alone for minutes and a drifting gyro (URJC: 3-10 deg in 200 s), the position
  drifts with the heading: tracking the bias without an anchor absorbs the GNSS's changes, and a
  larger heading-drift variance (or holding the bias) was worse on the other datasets.
