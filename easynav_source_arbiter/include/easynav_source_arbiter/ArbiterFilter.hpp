// Copyright 2026 Intelligent Robotics Lab
//
// This file is part of the project Easy Navigation (EasyNav in short)
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/// \file
/// \brief Declaration of ArbiterFilter: evaluates, selects and fuses N localization sources
/// (absolute: a map localizer, a GNSS, a UWB system...; relative: odometries) on top of the
/// robot's odometry. Their covariances are checked without ground truth by an N-cornered hat on
/// their increments, their faults isolated from them, and the biases of the biased ones (GNSS,
/// UWB) estimated against the unbiased ones (anchors). ROS-free (also run offline by the
/// arbiter_replay tool).

#ifndef EASYNAV_SOURCE_ARBITER__ARBITERFILTER_HPP_
#define EASYNAV_SOURCE_ARBITER__ARBITERFILTER_HPP_

#include <cmath>
#include <deque>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "Eigen/Core"

namespace easynav
{
namespace arbiter
{

/// Smallest covariance that covers both a and b (same mean): a where b fits inside it, inflated
/// along the directions in which b exceeds it. a must be positive definite.
template<int N>
Eigen::Matrix<double, N, N> cover(
  const Eigen::Matrix<double, N, N> & a, const Eigen::Matrix<double, N, N> & b);

/// State of a source: in use, excluded (failed its tests), or re-seeded and being watched.
enum class Status { kActive = 0, kExcluded = 1, kReinit = 2 };

/// What a source is. Only the configuration says it: the localizers themselves are unchanged.
struct SourceConfig
{
  std::string name;
  /// Absolute: a pose in the map frame. Relative: an odometry (poses in its own frame).
  bool absolute {true};
  /// Absolute, unbiased: its estimate defines the map frame (a map localizer on that map).
  bool anchor {false};
  /// Absolute, biased: an offset estimated against the anchors, in two parts. A permanent one
  /// (GNSS: atmosphere, orbits; UWB: the anchors' survey), a slow random walk that outlasts
  /// outages: deviation when the source starts (m) and drift (m^2/s). A multipath one (GNSS
  /// multipath, UWB NLOS), Gauss-Markov, reset when the source comes back: deviation (m) and time
  /// constant (s).
  bool bias {false};
  double bias_sigma {2.0};
  double bias_drift {1e-5};
  double multipath_sigma {1.5};
  double multipath_tau {60.0};
  /// Whether it measures the heading.
  bool has_yaw {true};
  /// Relative: whether it also corrects the filter (else it only serves the hat and the checks).
  bool fuse {false};
  /// The physical sensor it uses (default: its name). Sources on the same sensor fail together:
  /// they never vouch for each other.
  std::string sensor;
  /// Position of the measured point in the robot frame (a GNSS antenna, a UWB tag).
  Eigen::Vector2d lever {Eigen::Vector2d::Zero()};
  /// Smallest deviation of its absolute measurements (m, rad).
  double min_sigma {0.05};
  double min_yaw_sigma {0.02};
  /// Health. A biased source is used (and its bias learnt) only while its reported deviation is
  /// under max_sigma (back under hysteresis * max_sigma), its own quality over quality_min, and
  /// what it scatters in increments (the hat over a window) under jitter_max times its usual.
  double max_sigma {std::numeric_limits<double>::infinity()};
  double quality_min {-1.0};
  double jitter_max {4.0};
  /// Anchor: an excluded anchor this good (its own quality) and converged re-anchors the filter
  /// without another source confirming it (negative: never on its own).
  double quality_good {-1.0};
};

/// An absolute measurement at the epoch's time: pose (x, y, yaw; the yaw ignored if the source
/// has none) of the measured point, its reported covariance, and the source's own quality
/// (NaN: none).
struct Measurement
{
  Eigen::Vector3d pose {Eigen::Vector3d::Zero()};
  Eigen::Matrix3d cov {Eigen::Matrix3d::Identity()};
  double quality {std::numeric_limits<double>::quiet_NaN()};
  /// Anchors that can say how well their data fit any pose (same scale as quality): at the
  /// filter's pose, and at the pose a kidnapping is suspected from (kidnap_pose()). NaN: none.
  double fit_at_filter {std::numeric_limits<double>::quiet_NaN()};
  double fit_at_pointed {std::numeric_limits<double>::quiet_NaN()};
  /// The best fit on a ring around the anchor's own pose minus the fit at it: near zero or
  /// above, its data fit about as well a little way off (a corridor, a facade) and where it is
  /// cannot be told from there. NaN: not asked.
  double fit_ambiguity {std::numeric_limits<double>::quiet_NaN()};
};

struct Params
{
  // The odometry (the robot's: wheels, or the local filter's): noise per metre along and across
  // its motion (m^2/m), per radian turned (rad^2/rad) and per second (rad^2/s) until the hat
  // estimates it; deviation of its distance scale error (a state) and metres before learning it
  // (from the start or a re-seed); weight of its noise model in the hat
  double odom_long_var {4e-4};
  double odom_lat_var {1e-4};
  double odom_rotation_var {1e-4};
  double heading_drift_var {1e-5};
  double odom_scale_sigma {0.03};
  double odom_scale_warmup {20.0};
  double odom_prior_weight {5.0};
  // Deviation of the starting pose at least (m, rad): a configured pose is a guess
  double initial_sigma {0.5};
  double initial_yaw_sigma {0.1};
  // N-cornered hat: increments of at least min_motion m; forgetting horizon in increments (the
  // usual scatter, for the health test: slow_window, used once it has half of them); increments
  // before trusting a pair;
  // smallest increment deviations (m, rad) of the absolute sources and of the odometries
  double min_motion {0.15};
  int window {30};
  int slow_window {300};
  int min_samples {10};
  double min_increment_sigma {0.03};
  double min_increment_yaw_sigma {0.01};
  double min_relative_sigma {0.005};
  double min_relative_yaw_sigma {0.001};
  // Health hysteresis: a biased source back under hysteresis * max_sigma
  double hysteresis {0.625};
  // Without an anchor fused, whether a biased source's bias still follows what it moves beyond
  // the odometry (its changes are observable against the odometry; its value is not), or is held
  bool track_bias_without_anchor {true};
  // Anchors against the odometry also over slide_lag s (a slow slide passes every 1 s test)
  double slide_lag {10.0};
  // Supervision: chi-square gates (99 % to stay, 95 % to come back), exclusion after fail_count
  // failures in fail_window epochs, readmission after ok_count passes in a row, exclusion of a
  // source absent for max_gap s
  double gate2 {9.21};
  double gate3 {11.34};
  double gate2_readmit {5.99};
  double gate3_readmit {7.81};
  int fail_window {5};
  int fail_count {3};
  int ok_count {3};
  double max_gap {5.0};
  // Re-seeding an excluded anchor (hint or reset): largest position deviation of the filter (m),
  // period (s), time to converge (s), deviation of its estimate to accept it (m), inflation of
  // the filter's covariance for the seed's spread
  double seed_max_sigma {3.0};
  double seed_period {10.0};
  double seed_timeout {15.0};
  double seed_converged_sigma {0.5};
  double seed_inflation {2.0};
  // Kidnapping: a healthy biased source with consistent increments that only the absolute test
  // rejects, for kidnap_time s, reporting under kidnap_max_sigma m. Resolved by the anchor (a
  // hint where it points), or without an anchor in use by re-initializing from it; without
  // hints, if its offset is no bias (beyond kidnap_gate) and kidnap_by_plausibility.
  double kidnap_time {10.0};
  double kidnap_max_sigma {3.0};
  double kidnap_gate {13.8};
  bool kidnap_by_plausibility {false};
  // An anchor's fit at two poses tells them apart when it differs by this much (it then decides
  // re-anchoring to it and a suspected kidnapping, before the other confirmations)
  double fit_margin {0.1};
};

/// Something the arbiter asks of a source (the caller does it and calls requested()).
struct Request
{
  enum class Type { kHint, kReset };
  std::size_t source {0};
  Type type {Type::kHint};
  Eigen::Vector3d pose {Eigen::Vector3d::Zero()};
  Eigen::Matrix3d cov {Eigen::Matrix3d::Identity()};
  std::string reason;
};

/// What the hat and the checks know of a source.
struct SourceState
{
  std::string name;
  Status status {Status::kActive};
  bool healthy {true};
  /// Increment covariance over an epoch (robot frame at its start: along, across, yaw), and
  /// whether the data (not the priors) resolve it
  Eigen::Matrix3d C {Eigen::Matrix3d::Zero()};
  bool resolved {false};
  /// Recent over usual increment scatter (-1: unknown)
  double jitter {-1.0};
  /// Bias estimate (permanent + multipath) and its covariance, and its parts (biased sources)
  Eigen::Vector2d bias {Eigen::Vector2d::Zero()};
  Eigen::Matrix2d bias_cov {Eigen::Matrix2d::Zero()};
  Eigen::Vector2d bias_permanent {Eigen::Vector2d::Zero()};
  Eigen::Vector2d bias_multipath {Eigen::Vector2d::Zero()};
  double quality {std::numeric_limits<double>::quiet_NaN()};
  /// Anchors with fits: the last fit at the filter's pose (NaN: none)
  double fit_at_filter {std::numeric_limits<double>::quiet_NaN()};
};

/// What happened in an epoch (diagnostics), per source in configuration order.
struct EpochReport
{
  double t {0.0};
  bool moved {false};
  std::vector<bool> present, fused;
  std::vector<double> q;          // increment test statistic (-1: not tested)
  std::vector<double> nis;        // absolute test statistic (-1: not tested)
  std::vector<bool> slide;        // anchors: failed the slide test
  bool odom_slip {false};
  int reanchored {-1};            // the anchor the filter was re-anchored to
  int kidnap_reinit {-1};         // the source the filter was re-initialized from
};

/**
 * @class ArbiterFilter
 * @brief Extended Kalman filter of the planar pose, the odometry's scale error and the biases of
 * the biased sources, driven by the odometry; corrected by the absolute sources and, optionally,
 * by other odometries (relative poses over each epoch, with a clone of the pose at its start).
 *
 * Every epoch closes a window. Over it each source moved by an increment, taken in the robot
 * frame at the window's start (along, across, yaw). The pairwise differences cancel the true
 * motion: S_ij = C_i + C_j for every pair present, and a weighted least-squares solution of all
 * pairs (the odometry's noise model as a weak prior) gives every C_i: an N-cornered hat. They are
 * the measurement noise of the sources (the absolute ones' white part) and the expected scatter
 * of the checks.
 *
 * Checks: each relative source against the odometry (the odometry slipped only if every source on
 * another sensor says so), each absolute one against the reference (the odometry and the
 * odometries fused), anchors also over slide_lag s, and every absolute value against the filter.
 * Failing epochs exclude a source, passing ones readmit it.
 *
 * Biases: permanent + multipath. A biased source is fused only while healthy; its bias is
 * learnt in absolute terms where an anchor is fused too, and otherwise follows only what the
 * source moves beyond the odometry (or is held: track_bias_without_anchor). Coming back from
 * being unusable, its multipath may be anything: its uncertainty is reset to its prior (the
 * permanent part is kept). Its own reported covariance growing (it degrades) lets the multipath
 * move faster.
 *
 * Anchors: an excluded anchor that is consistent and converged re-anchors the filter if another
 * source confirms it, its own quality is good, or it was hinted at the filter's pose and kept its
 * offset from the filter, as good as before (its own data prefer its pose: the hint asks).
 * Otherwise, while a biased source holds the filter, the anchor is re-seeded there (a hint if it
 * takes hints). A biased source rejected only in absolute terms for long suggests a kidnapping:
 * the anchor gets a hint where it points.
 */
class ArbiterFilter
{
public:
  explicit ArbiterFilter(
    const Params & params = Params(), const std::vector<SourceConfig> & sources = {});

  void initialize(double t, const Eigen::Vector3d & pose, const Eigen::Matrix3d & cov);
  bool initialized() const {return initialized_;}

  /// Odometry step: translation in the robot frame at the step's start and heading change.
  void predict(double t, const Eigen::Vector2d & d_body, double d_yaw);

  /// A pose of the relative source k, in its own frame, stamped t.
  void add_relative(std::size_t k, double t, const Eigen::Vector3d & pose);

  /// Closes a window at t with the absolute measurements at t (already moved to t by the caller),
  /// one per source in configuration order (nullopt: none, or a relative source).
  EpochReport epoch(double t, const std::vector<std::optional<Measurement>> & absolute);

  /// What a source can do: take a hint (some particles where told) or a reset (all of them).
  void set_capabilities(std::size_t k, bool hint, bool reset);
  /// What the arbiter asks now (at most one), and the caller saying it was done.
  std::optional<Request> request(double t) const;
  void requested(const Request & r, double t);

  /// Tests only: the estimate jumps by (dx, dy, dyaw) without the filter knowing it.
  void test_kidnap(const Eigen::Vector3d & jump);

  Eigen::Vector3d pose() const {return x_.head<3>();}
  Eigen::Matrix3d pose_covariance() const {return P_.topLeftCorner<3, 3>();}
  /// The pose covariance, at least the noise of the anchor in use (its error is slow).
  Eigen::Matrix3d output_covariance() const;
  double odom_scale() const {return x_(kScale);}
  Status status(std::size_t k) const {return src_[k].status;}
  bool healthy(std::size_t k) const {return src_[k].healthy;}
  std::size_t size() const {return cfg_.size();}
  const SourceConfig & config(std::size_t k) const {return cfg_[k];}
  /// The odometry (index 0) and every source as the hat sees them.
  std::vector<SourceState> sources() const;
  double time_without_source() const {return t_ - last_fused_;}
  bool kidnap_suspected() const {return kidnap_source_ >= 0;}
  /// Where the source a kidnapping is suspected from says the robot is (the filter's pose if
  /// none is suspected): an anchor's fit there and at the filter's pose decides it.
  Eigen::Vector3d kidnap_pose() const
  {
    return kidnap_source_ >= 0 ? pointed_pose(static_cast<std::size_t>(kidnap_source_)) : pose();
  }

private:
  // The odometry's own error: its distance scale
  static constexpr int kScale = 3;

  /// Supervision of a source.
  struct Source
  {
    Status status {Status::kActive};
    std::deque<bool> results;     // last epochs, true = passed
    int passes {0};               // in a row
    double last_seen {-1.0};
    double last_change {0.0};
    bool healthy {true};
    bool usable_before {false};   // fused in the last epoch it was present
    double quality {std::numeric_limits<double>::quiet_NaN()};
    double fit_at_filter {std::numeric_limits<double>::quiet_NaN()};
    Eigen::Matrix3d R {Eigen::Matrix3d::Identity()};   // measurement noise used
    Eigen::Matrix2d rate {Eigen::Matrix2d::Identity()};   // bias's motion (m^2/s), from the hat
    Eigen::Matrix2d reported {Eigen::Matrix2d::Zero()};   // its last reported covariance
    std::optional<Eigen::Vector3d> prev;     // last epoch's position (measured point moved to
                                             // the robot's reference point), absolute sources
    std::deque<std::pair<double, Eigen::Vector3d>> history;   // relative sources
    // Anchors: re-anchoring and re-seeding
    int abs_only {0};
    bool candidate {false};
    bool alone {false};
    std::optional<Measurement> last;
    double last_seed {-1e9};
    int reinit_passes {0};
    // The last seed hint: the anchor's offset from the filter then, when, and its quality then
    std::optional<Eigen::Vector2d> hint_offset;
    double hint_time {-1e9};
    double hint_quality {std::numeric_limits<double>::quiet_NaN()};
    // Biased sources: kidnapping
    double abs_only_time {0.0};
    bool hint {false};
    bool reset {false};
    void record(bool pass, const Params & p, double t);
  };

  /// Robust running second moment of a pair's increment difference.
  struct Moment
  {
    Eigen::Matrix3d S {Eigen::Matrix3d::Zero()};
    double n {0.0};
    void update(
      const Eigen::Vector3d & d, const Eigen::Matrix3d & expected, int dims, int window,
      double weight_scale = 1.0);
  };

  // Indices: 0 the odometry, 1 + k the configured source k
  bool yaw_of(std::size_t i) const {return i == 0 || cfg_[i - 1].has_yaw;}
  /// Biased source k's states: permanent bias at bias_idx_[k], multipath two after it
  Eigen::Vector2d bias_of(std::size_t k) const;
  Eigen::Matrix2d bias_cov_of(std::size_t k) const;
  void reset_multipath(Eigen::MatrixXd & P, std::size_t k) const;
  int clone_index() const {return n_ - 3;}

  void update(
    const Eigen::VectorXd & nu, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
    bool hold_biases = false, bool hold_scale = false);
  void reanchor(std::size_t k, const Measurement & m, const Eigen::Matrix3d & R, double t);
  void reinit_from(std::size_t k, double t);
  void clone();
  Eigen::Vector2d measured_point(const Eigen::VectorXd & x, std::size_t k) const;
  Eigen::MatrixXd absolute_jacobian(std::size_t k) const;
  Eigen::Vector3d pointed_pose(std::size_t k) const;
  std::optional<Eigen::Vector3d> relative_increment(std::size_t k, double a, double b) const;
  void solve_hat();
  Eigen::Matrix3d odom_model(double dist, double turn, double dt) const;
  Eigen::Matrix3d seed_covariance(int holder) const;

  Params p_;
  std::vector<SourceConfig> cfg_;
  std::vector<int> bias_idx_;     // per source: first bias state (4 of them), or -1
  int n_ {7};                     // state size
  bool initialized_ {false};
  double t_ {0.0};
  Eigen::VectorXd x_;
  Eigen::MatrixXd P_;

  // Current window: the odometry's open-loop increment (map frame)
  double win_start_ {0.0};
  double win_start_yaw_ {0.0};
  Eigen::Vector2d win_flow_ {Eigen::Vector2d::Zero()};
  double win_yaw_ {0.0};
  double win_dist_ {0.0};
  double win_turn_ {0.0};
  double scale_travel_ {0.0};

  // The hat: every pair's moment, every source's covariance (index 0 the odometry), the
  // odometry's model averaged over the epochs it was compared in; per source, its scatter
  // against the odometry recently and usually (health)
  std::map<std::pair<std::size_t, std::size_t>, Moment> moments_;
  std::vector<Eigen::Matrix3d> C_;
  std::vector<bool> resolved_;
  std::vector<Moment> jit_fast_, jit_slow_;
  Eigen::Matrix3d odom_model_avg_ {Eigen::Matrix3d::Zero()};
  double odom_model_n_ {0.0};

  // Recent windows for the slide test: t, odometry's increment and covariance (map frame), each
  // anchor's increment
  struct Window
  {
    double t;
    Eigen::Vector2d odom;
    Eigen::Matrix2d cov;
    std::vector<std::optional<Eigen::Vector2d>> abs;
  };
  std::deque<Window> recent_;

  std::vector<Source> src_;
  double last_fused_ {0.0};
  int fused_anchor_ {-1};         // the anchor fused in the last epoch
  int holder_ {-1};               // a biased source fused without an anchor in the last epoch
  int last_holder_ {-1};          // and the last one since an anchor was fused
  int kidnap_source_ {-1};
  double last_kidnap_hint_ {-1e9};
};

}  // namespace arbiter
}  // namespace easynav

#endif  // EASYNAV_SOURCE_ARBITER__ARBITERFILTER_HPP_
