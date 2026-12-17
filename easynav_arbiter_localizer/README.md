# easynav_arbiter_localizer

An arbiter of localization sources for EasyNav. Any number of sources run at the same time (EasyNav localizer
plugins hosted here, a GNSS in the NavState, ROS topics); one filter fuses them on top of the odometry and
publishes `map -> odom` and `robot_pose`. It is not a localizer of its own, and it knows nothing about how each
source works.

It replaces `easynav_source_arbiter` (kept in this repository as the baseline) with a much smaller core: three
rules instead of an N-cornered hat, exclusion state machines, kidnapping tests and fit queries.

## The source contract

| A source gives | Needed | Used for |
|---|---|---|
| pose (or position) and covariance in the map frame | yes | the measurement |
| `quality` in [0, 1]: the share of its data that its model explains | no | rules 1 and 3 |
| `reset(pose, covariance)`: start again from there | no | rule 3 |

Hosted plugins give them through their own NavState: `robot_pose`, `localizer.quality` (double) and
`localizer.reset_pose` (`PoseWithCovarianceStamped`). The NavMap `AMCLLocalizer` of the
[`midemig/easynav_plugins`](https://github.com/midemig/easynav_plugins) fork (branch `inout`) provides the three.
Without quality a map localizer that leaves its map cannot be told from one that is right, and without resets it
does not find its map again after a long stretch outside (see the results below).

## How it works

`ArbiterCore` (ROS-free) is one extended Kalman filter: planar pose, gyro bias, the odometry's distance scale, and a constant offset per source
configured with one (`offset_sigma`: a georeference error, a receiver's session bias). The odometry predicts; every
source corrects, with its covariance set by three rules:

1. **Validity bounds the covariance.** What a source's model does not explain may pull its estimate: its
   covariance grows by `unexplained_pull (1 - q) / q`, with q over `full_quality` (the quality of a perfect fit: a
   particle filter's never reaches 1). Under `min_quality` it is lost and not fused.
2. **The odometry is the transfer standard.** Between two measurements a source must move as the odometry does.
   What it moves beyond that inflates its noise and loosens its offset, whatever covariance it reports (a GNSS
   under multipath, a receiver converging). Its errors last `correlation_time` seconds: the measurements within
   that time count as one.
3. **Evidence wins.** A source of good quality that keeps disagreeing with the filter re-anchors it (the filter's
   covariance is opened to the disagreement). A lost source is re-seeded with the filter's estimate.

Measurements beyond the chi-square gate are not dropped: their covariance is inflated to fit, so that a filter
that went wrong can come back.

## Configuration

`config/arbiter.params.yaml` documents every parameter for the common case (hosted AMCL + GNSS).
`config/bench/` replays the simulated bench of `inout_sim`.

```bash
# offline (no ROS): tools/bench_eval, in closed loop with a black-box map localizer
python evaluate.py core=core,honest=False --map indoor --bias -3
# online, with the real AMCL on a bench sequence (maps: tools/bench_eval/online/prepare_bench_maps.py)
tools/bench_eval/online/run_online.sh new seq_055 indoor 61
python tools/bench_eval/online/eval_online.py new,old indoor
```

## Outputs

| Kind | Name | Type |
|---|---|---|
| TF | `map -> odom` | through a transition controller (no jumps) |
| NavState | `robot_pose` | `nav_msgs/Odometry` |
| NavState | `localization.sources.<name>.pose` / `.status` | each source's estimate and evaluation |
| NavState | `diagnostics.localizer.<name>` | WARN after 5 s without a source in use, ERROR after `dead_reckoning_max_time` |
| Topic | `<node>/<name>/pose` | `geometry_msgs/PoseWithCovarianceStamped` |
| Topic | `<node>/<name>/sources/<source>` | each source's estimate |
| Topic | `<node>/<name>/status` | `std_msgs/Float64MultiArray` |

Status: `[t, x, y, yaw, position sigma, yaw sigma, gyro bias, time without a source, odometry scale]`, then 10 per source: `new
measurement, fused, lost, re-anchored, NIS, quality, increment variance, offset x, offset y, covariance ratio`.

Covariances are not trusted blindly, and not required: a source that gives none (zeros, or a GNSS fix of unknown
covariance) is weighed with the scatter of its own increments against the odometry's, and for every source the
ratio between the deviation it reports and that scatter is published (`covariance_ratio`: well under 1,
optimistic; well over 1, pessimistic). It is a diagnostic: the filter only ever inflates a reported covariance.

## Limits

- An offset is learnt only while another source holds the pose. Learnt in poor conditions (a receiver still
  converging at the door), it is carried outside.
- With `offset_sigma` 0 the georeference is trusted: more accurate when it is right, wrong by its error when not.
- Without a source with quality nothing re-anchors the filter.
- Planar. The height comes from a hosted localizer while it is in use, else from the NavMap.
- Not tested: kidnapping, starting without a pose.
