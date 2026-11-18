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
/// \brief Declaration of TchFilter: fusion of N localization sources (the wheel odometry, other
/// odometries, a map localizer, a GNSS) whose covariances are estimated without ground truth by an
/// N-cornered hat on their increments, and that are supervised from them. ROS-free (it is also
/// run offline by the tch_replay tool).

#ifndef EASYNAV_HYBRID_LOCALIZER__TCHFILTER_HPP_
#define EASYNAV_HYBRID_LOCALIZER__TCHFILTER_HPP_

#include <algorithm>
#include <cmath>
#include <deque>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "Eigen/Cholesky"
#include "Eigen/Core"

namespace easynav
{
namespace tch
{

/// Smallest covariance that covers both a and b (same mean): a where b fits inside it, inflated
/// along the directions in which b exceeds it. a must be positive definite.
template<int N>
Eigen::Matrix<double, N, N> cover(
  const Eigen::Matrix<double, N, N> & a, const Eigen::Matrix<double, N, N> & b);

/// State of a source in the filter.
enum class Status { kActive = 0, kExcluded = 1, kReinit = 2 };

struct Params
{
  // The odometry that predicts (wheels): noise per metre along and across its motion (m^2/m),
  // per radian turned (rad^2/rad) and per second (heading drift, rad^2/s), until the hat
  // estimates it; deviations of its distance and turn scale errors (states); metres before
  // learning them (from the start or an AMCL re-seed); weight of the noise model in the hat (in
  // increments: with no other odometry it is all the hat knows of the wheels)
  double odom_long_var {4e-4};
  double odom_lat_var {1e-4};
  double odom_rotation_var {1e-4};
  double heading_drift_var {1e-5};
  double odom_scale_sigma {0.03};
  double odom_rot_scale_sigma {0.01};
  double odom_scale_warmup {20.0};
  double odom_prior_weight {5.0};
  // Deviation of the starting pose at least (m, rad): a configured pose is a guess
  double initial_sigma {0.5};
  double initial_yaw_sigma {0.1};
  // GNSS error = session bias (atmosphere, orbits, clocks: slow random walk) + multipath bias
  // (Gauss-Markov, tens of seconds) + white noise. Session: deviation when a receiver starts (m)
  // and drift (m^2/s). Multipath: deviation (m) and time constant (s) until the variogram of the
  // GNSS against the map localizer estimates them (adapt_multipath). The receiver's reported
  // covariance can only raise the multipath. Time offset of the fixes (s), estimated online from
  // the residual's correlation with the velocity (estimate_lag).
  double session_sigma {2.0};
  double session_drift {1e-5};
  double multipath_sigma {1.5};
  double multipath_tau {60.0};
  bool adapt_multipath {true};
  double gnss_lag {0.0};
  bool estimate_lag {false};
  // N-cornered hat: increments of at least min_motion m, forgetting horizon in increments,
  // increments before trusting a pair, smallest increment deviations (m, rad) of the absolute
  // sources and of the odometries
  double min_motion {0.15};
  int window {30};
  int min_samples {10};
  double min_increment_sigma {0.03};
  double min_increment_yaw_sigma {0.01};
  double min_relative_sigma {0.005};
  double min_relative_yaw_sigma {0.001};
  // Whether the other odometries also correct the filter (else they only serve the hat and the
  // fault isolation)
  bool fuse_odometries {true};
  // The sensor the map localizer uses
  std::string map_sensor {"lidar"};
  bool hat_skip_same_sensor {false};
  // Smallest AMCL deviation (m, rad); AMCL against the wheels also over slide_lag s
  double amcl_min_sigma {0.05};
  double amcl_min_yaw_sigma {0.02};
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
  // AMCL re-seeding: largest position deviation of the filter (m), period (s), time to converge
  // (s), deviation of the particles to accept it (m), inflation of the seed's covariance
  double seed_max_sigma {3.0};
  double seed_period {10.0};
  double seed_timeout {15.0};
  double seed_converged_sigma {0.5};
  double seed_inflation {2.0};
  // Kidnapping: a GNSS with consistent increments that the filter rejects (absolute test only)
  // for kidnap_time s, while it reports a deviation under kidnap_max_sigma m, makes the filter
  // suspect. Without the map localizer in use the filter is re-initialized from it; with it, the
  // caller asks the map (or, offline, the GNSS's offset must be beyond kidnap_gate against its
  // plausible bias).
  double kidnap_time {10.0};
  double kidnap_max_sigma {3.0};
  double kidnap_gate {13.8};
  bool kidnap_by_plausibility {false};   // without a map to ask (offline)
};

/// An AMCL estimate (x, y, yaw in the map frame) with its covariance (particle spread).
struct AmclMeasurement
{
  Eigen::Vector3d pose;
  Eigen::Matrix3d cov;
};

/// A GNSS fix: antenna position in the map frame with the receiver's reported covariance.
struct GnssMeasurement
{
  Eigen::Vector2d antenna;
  Eigen::Matrix2d cov;
};

/// What the hat knows of a source: its increment covariance over an epoch (robot frame at the
/// epoch's start: longitudinal, lateral, yaw), whether the data resolve it, and its state.
struct SourceEstimate
{
  std::string name;
  Eigen::Matrix3d C {Eigen::Matrix3d::Zero()};
  bool resolved {false};
  bool has_yaw {true};
  Status status {Status::kActive};
};

/// What happened in an epoch (diagnostics).
struct EpochReport
{
  double t {0.0};
  bool moved {false};
  bool have_amcl {false};
  bool have_gnss {false};
  // consensus statistics of each source's increment against the others' (-1: not tested), and
  // the long-lag slide statistic of AMCL
  std::vector<double> q;
  double q_amcl {-1.0};
  double q_gnss {-1.0};
  double q_slide {-1.0};
  bool odom_slip {false};
  // absolute test statistics against the filter
  double nis_amcl {-1.0};
  double nis_gnss {-1.0};
  Eigen::Vector3d nu_amcl {Eigen::Vector3d::Zero()};
  Eigen::Vector3d sd_amcl {Eigen::Vector3d::Zero()};
  bool fused_amcl {false};
  bool fused_gnss {false};
  std::vector<bool> fused_odom;     // the other odometries
  bool reanchored {false};          // the filter was re-anchored to AMCL
  bool kidnap_reinit {false};       // the filter was re-initialized from the GNSS
};

/**
 * @class TchFilter
 * @brief Extended Kalman filter of the planar pose, the wheel odometry's scale errors and the GNSS
 * session and multipath biases, driven by the wheel odometry; corrected by other odometries
 * (relative poses over each epoch, with a clone of the pose at its start), a map localizer and a
 * GNSS. Their noise is learnt, and their faults isolated, from their increments: an N-cornered hat.
 *
 * Every epoch (a GNSS fix, or every second without one) closes a window. Over it each source
 * moved by an increment, taken in the robot frame at the window's start (longitudinal, lateral,
 * yaw; the GNSS without yaw). The pairwise differences cancel the true motion:
 *   S_ij = C_i + C_j  for every pair present,
 * and a weighted least-squares solution of all pairs gives every C_i (with the wheels' noise
 * model as a weak prior: it decides only what the others cannot). One source much more precise
 * than all the others (the wheels without a second odometry) is resolved only by its prior; with
 * a second odometry of similar precision (LiDAR) both are.
 *
 * Each source's increment is tested against the consensus of the others (the worst one out
 * first, one by one: a wheel slip, a sliding AMCL, a jumping GNSS, a lost LiDAR odometry), AMCL
 * also over slide_lag s, and the absolute ones' values against the filter. Failing epochs exclude
 * them; passing ones readmit them (the GNSS with its multipath bias reset, its session bias kept).
 *
 * The GNSS's white noise and multipath (deviation, time constant) come from the variogram of its
 * residual while the map localizer holds the filter; its time offset from the residual's
 * correlation with the velocity.
 *
 * An excluded AMCL that fails only the absolute test is right and the filter wrong unless the
 * GNSS or the map say otherwise (re-anchoring); otherwise it is re-seeded from the filter. A GNSS
 * that fails only the absolute test for long, with consistent increments, makes the filter
 * suspect of a kidnapping: re-initialized from it when nothing contradicts it.
 */
class TchFilter
{
public:
  /// odometries: names of the relative sources other than the wheels; sensors: the physical
  /// sensor each one uses (default: its name). Sources of the same sensor (a LiDAR odometry and
  /// AMCL on the same LiDAR) fail together: they never vouch for each other, and their pair is
  /// left out of the hat.
  explicit TchFilter(
    const Params & params = Params(), const std::vector<std::string> & odometries = {},
    const std::vector<std::string> & sensors = {});

  void initialize(double t, const Eigen::Vector3d & pose, const Eigen::Matrix3d & cov);
  bool initialized() const {return initialized_;}

  /// Wheel odometry step: translation in the robot frame at the step's start and heading change.
  void predict(double t, const Eigen::Vector2d & d_body, double d_yaw);

  /// A pose of the odometry k (index into the constructor's list) in its own frame, stamped t.
  void add_odometry(std::size_t k, double t, const Eigen::Vector3d & pose);

  /// Closes a window at t with the absolute measurements at t (already moved to t by the caller).
  EpochReport epoch(
    double t, const std::optional<AmclMeasurement> & amcl,
    const std::optional<GnssMeasurement> & gnss);

  // AMCL re-anchoring and re-seeding
  bool amcl_reanchor_candidate() const;
  Eigen::Vector3d amcl_candidate_pose() const {return last_amcl_ ? last_amcl_->pose : pose();}
  void reanchor_to_amcl(double t);
  bool amcl_seed_due(double t) const;
  void amcl_seeded(double t);
  Eigen::Matrix3d seed_covariance() const;

  // Kidnapping: the GNSS says the filter is elsewhere
  bool kidnap_suspected() const {return kidnap_suspect_;}
  /// Chi-square of the GNSS's offset from the filter against a plausible bias (last epoch).
  double kidnap_plausibility() const {return nis_plausible_;}
  /// The pose the GNSS points at (its session bias removed, the filter's heading).
  Eigen::Vector3d kidnap_pose() const;
  void reinit_from_gnss(double t);
  /// Tests only: the localization jumps by (dx, dy, dyaw) without the filter knowing it (as if
  /// the robot had been carried elsewhere while it believed it stayed).
  void test_kidnap(const Eigen::Vector3d & jump);

  void set_antenna_offset(const Eigen::Vector2d & lever) {lever_ = lever;}

  Eigen::Vector3d pose() const {return x_.head<3>();}
  Eigen::Matrix3d pose_covariance() const {return P_.topLeftCorner<3, 3>();}
  Eigen::Matrix3d output_covariance() const;
  Eigen::Vector2d bias() const {return x_.segment<2>(kSes) + x_.segment<2>(kMp);}
  Eigen::Vector2d session_bias() const {return x_.segment<2>(kSes);}
  Eigen::Vector2d multipath_bias() const {return x_.segment<2>(kMp);}
  Eigen::Matrix2d bias_covariance() const;
  double odom_scale() const {return x_(kScale);}
  double odom_rot_scale() const {return x_(kRotScale);}
  Status amcl_status() const {return amcl_.status;}
  Status gnss_status() const {return gnss_.status;}
  Status odometry_status(std::size_t k) const {return odo_[k].status;}
  /// Every source as the hat sees it: wheels, odometries..., amcl, gnss.
  std::vector<SourceEstimate> sources() const;
  Eigen::Matrix2d amcl_increment_cov() const {return C_[amcl_index()].topLeftCorner<2, 2>();}
  Eigen::Matrix2d gnss_increment_cov() const {return C_[gnss_index()].topLeftCorner<2, 2>();}
  const Eigen::Matrix3d & amcl_noise() const {return amcl_.R;}
  const Eigen::Matrix2d & gnss_noise() const {return gnss_white_;}
  double gnss_lag() const {return lag_applied_;}
  double gnss_lag_estimate() const {return lag_est_;}
  double gnss_lag_se() const {return lag_se_;}
  double multipath_sigma() const {return mp_sigma_;}
  double multipath_tau() const {return mp_tau_;}
  double session_drift() const {return session_drift_;}
  double white_sigma() const {return std::sqrt(std::max(gnss_white_.trace() / 2.0, 0.0));}
  double odom_hat_ratio() const {return odom_hat_ratio_;}
  double time_without_source() const {return t_ - last_fused_;}

private:
  // State: x, y, yaw, distance scale error, turn scale error, session bias (2), multipath bias
  // (2), and the pose at the window's start (clone)
  static constexpr int kN = 12;
  static constexpr int kScale = 3;
  static constexpr int kRotScale = 4;
  static constexpr int kSes = 5;
  static constexpr int kMp = 7;
  static constexpr int kClone = 9;
  using Vec = Eigen::Matrix<double, kN, 1>;
  using Mat = Eigen::Matrix<double, kN, kN>;

  struct Source
  {
    Status status {Status::kActive};
    std::deque<bool> results;     // last epochs, true = passed
    int passes {0};               // in a row
    double last_seen {-1.0};
    double last_change {0.0};
    Eigen::Matrix3d R {Eigen::Matrix3d::Identity()};  // measurement noise used
    void record(bool pass, const Params & p, double t);
  };

  /// Robust running second moment of a pair's increment difference.
  struct Moment
  {
    Eigen::Matrix3d S {Eigen::Matrix3d::Zero()};
    double n {0.0};
    void update(
      const Eigen::Vector3d & d, const Eigen::Matrix3d & expected, int dims, int window);
  };

  struct Odometry
  {
    std::string name;
    std::deque<std::pair<double, Eigen::Vector3d>> history;
    Status status {Status::kActive};
    std::deque<bool> results;
    int passes {0};
    double last_change {0.0};
  };

  std::size_t amcl_index() const {return 1 + odo_.size();}
  std::size_t gnss_index() const {return 2 + odo_.size();}
  bool has_yaw(std::size_t i) const {return i != gnss_index();}

  void update(const Eigen::VectorXd & nu, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R);
  void reanchor(const AmclMeasurement & amcl, const Eigen::Matrix3d & R, double t);
  void clone();
  Eigen::Vector2d antenna(const Vec & x) const;
  Eigen::Matrix<double, 2, kN> gnss_jacobian() const;
  std::optional<Eigen::Vector3d> odometry_increment(const Odometry & o, double a, double b) const;
  void solve_hat();
  void update_variogram(double t, const Eigen::Vector2d & r);
  void fit_variogram();
  Eigen::Matrix3d wheel_model(double dist, double turn, double dt) const;

  Params p_;
  bool initialized_ {false};
  double t_ {0.0};
  Vec x_ {Vec::Zero()};
  Mat P_ {Mat::Identity()};
  Eigen::Vector2d lever_ {Eigen::Vector2d::Zero()};
  Eigen::Matrix2d gnss_reported_ {Eigen::Matrix2d::Zero()};
  Eigen::Matrix2d gnss_white_ {Eigen::Matrix2d::Identity()};
  Eigen::Matrix2d mp_rate_ {Eigen::Matrix2d::Identity()};   // m^2/s, from the hat
  double mp_sigma_ {1.5};
  double mp_tau_ {60.0};
  double session_drift_ {1e-5};   // m^2/s

  // Current window: the wheels' open-loop increment (map frame) and its model covariance
  double win_start_ {0.0};
  double win_start_yaw_ {0.0};
  Eigen::Vector2d win_flow_ {Eigen::Vector2d::Zero()};
  double win_yaw_ {0.0};
  double win_dist_ {0.0};
  double win_turn_ {0.0};
  // Last epoch's absolute positions (base; AMCL with heading)
  std::optional<Eigen::Vector3d> prev_amcl_;
  std::optional<Eigen::Vector2d> prev_gnss_;
  double scale_travel_ {0.0};

  // The hat: every pair's moment, every source's covariance (index: wheels, odometries, amcl,
  // gnss), the wheels' model averaged over the epochs it was compared in
  std::map<std::pair<std::size_t, std::size_t>, Moment> moments_;
  std::vector<Eigen::Matrix3d> C_;
  std::vector<bool> resolved_;
  Eigen::Matrix3d wheel_model_avg_ {Eigen::Matrix3d::Zero()};
  double wheel_model_n_ {0.0};
  double odom_hat_ratio_ {-1.0};

  // Recent windows for the slide test: t, wheels' increment, its covariance, AMCL increment
  struct Window
  {
    double t;
    Eigen::Vector2d odom;
    Eigen::Matrix2d cov;
    std::optional<Eigen::Vector2d> amcl;
  };
  std::deque<Window> recent_;

  std::vector<Odometry> odo_;
  std::vector<std::string> sensor_;     // per source index
  Source amcl_;
  Source gnss_;
  double last_seed_ {-1e9};
  int reinit_passes_ {0};
  double last_fused_ {0.0};
  bool amcl_alone_ {false};
  int abs_only_ {0};
  bool amcl_candidate_ {false};
  std::optional<AmclMeasurement> last_amcl_;
  Eigen::Matrix3d last_amcl_R_ {Eigen::Matrix3d::Identity()};

  // GNSS variogram (residual against the AMCL-held filter) and time offset
  std::deque<std::pair<double, Eigen::Vector2d>> resid_;
  std::vector<double> lags_ {1, 2, 4, 8, 16, 32, 64, 128};
  std::vector<double> gamma_, gamma_n_;
  int epochs_since_fit_ {0};
  Eigen::Vector2d r_lp_ {Eigen::Vector2d::Zero()};
  Eigen::Vector2d v_lp_ {Eigen::Vector2d::Zero()};
  double rv_ {0.0}, vv_ {0.0}, rr_ {0.0}, lag_n_ {0.0};
  double lag_est_ {0.0}, lag_se_ {1e9}, lag_applied_ {0.0};

  // Kidnapping
  double gnss_abs_only_time_ {0.0};
  bool kidnap_suspect_ {false};
  double nis_plausible_ {-1.0};
  std::optional<GnssMeasurement> last_gnss_;
};

}  // namespace tch
}  // namespace easynav

#endif  // EASYNAV_HYBRID_LOCALIZER__TCHFILTER_HPP_
