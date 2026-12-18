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
/// \brief Declaration of ArbiterCore: fuses N localization sources (map localizers, GNSS, UWB...)
/// on top of the odometry with one filter and three rules. ROS-free.

#ifndef EASYNAV_ARBITER_LOCALIZER__ARBITERCORE_HPP_
#define EASYNAV_ARBITER_LOCALIZER__ARBITERCORE_HPP_

#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "Eigen/Core"

namespace easynav
{
namespace arbiter
{

/// What a source is. A source gives poses (or positions) in the map frame with a covariance and,
/// optionally, a quality in [0, 1]: the share of its data that its model explains (a map
/// localizer: the share of its scan that its map explains).
struct SourceConfig
{
  std::string name;
  /// Whether it measures the heading.
  bool has_yaw {true};
  /// Position of the measured point in the robot frame (a GNSS antenna, a UWB tag).
  Eigen::Vector2d lever {Eigen::Vector2d::Zero()};
  /// Deviation of a constant offset between its frame and the map (a georeference error, a
  /// receiver's session bias), a state of the filter. 0: none (its frame is the map's).
  double offset_sigma {0.0};
  /// Its errors last this long (s): the measurements within it count as one (their covariance is
  /// inflated by how many there are).
  double correlation_time {0.0};
  /// Smallest deviation of its measurements (m, rad).
  double min_sigma {0.05};
  double min_yaw_sigma {0.01};
  /// Sources with quality: under min_quality it is lost (not fused, and re-seeded if it takes
  /// resets); from good_quality on, it re-anchors the filter if they keep disagreeing. What its
  /// model does not explain may pull its estimate by up to unexplained_pull (m).
  double min_quality {0.4};
  double good_quality {0.5};
  /// The quality of a perfect fit (a particle filter's share of hits never reaches 1).
  double full_quality {1.0};
  double unexplained_pull {0.5};
  /// Whether its moves teach the odometry's distance scale. A source with an offset should not:
  /// its moves are also its offset's (multipath).
  bool teaches_scale {true};
  /// Whether it takes resets (a pose and a covariance to start again from).
  bool takes_resets {false};
};

struct Params
{
  // Experimental alternatives to the hand-set pieces (see docs/ESTADO_ARBITRO_V2.md), off by default:
  // covariance intersection instead of the sources' correlation times (prior and measurement are
  // fused as if their correlation were unknown)
  bool covariance_intersection {false};
  // the quality as the probability that the measurement is valid (a probabilistic data association
  // update) instead of the unexplained-pull bound; lost and good are then q < 0.5 and q >= 0.5
  bool quality_as_probability {false};
  // rule 2's floor from the odometry's own noise over the increment instead of increment_floor
  bool increment_floor_from_odometry {false};
  // a source's correlation estimated from its own innovations (their lag-1 autocorrelation r gives
  // the usual variance inflation of correlated samples, (1 + r) / (1 - r)) instead of correlation_time
  bool correlation_from_innovations {false};
  // rule 2 as a three-cornered hat: where two sources and the odometry overlap, the scatter of the
  // three pairs of increments gives each one's own (V_ko + V_kj - V_jo) / 2, the odometry's
  // included: none is taken as the standard. A source's own scatter replaces its excess over the
  // floor, and the odometry's inflates the prediction (slips). Elsewhere, rule 2 as usual, with
  // the floor the hat last found for the odometry
  bool three_cornered_hat {false};

  // Odometry noise: m^2 per metre along and across the motion, rad^2 per radian turned and per
  // second; gyro bias (a state): deviation at the start (rad/s) and walk (rad^2/s^3)
  double odom_long_var {4e-4};
  double odom_lat_var {1e-4};
  double odom_rotation_var {1e-4};
  double heading_drift_var {1e-6};
  double gyro_bias_sigma {1.45e-3};      // 5 deg/min
  double gyro_bias_walk {1.4e-9};        // 1 deg/min per sqrt(min)
  // The odometry's distance scale error (a state): deviation at the start, walk (1/m)
  double odom_scale_sigma {0.05};
  double odom_scale_walk {1e-8};
  // Offsets: random walk (m^2/s)
  double offset_drift {1e-5};
  // Rule 2, the odometry as the transfer standard: a source's increments against the odometry's
  // (their mean square, smoothed by increment_alpha, over increment_floor m) inflate its noise
  double increment_floor {0.1};
  double increment_alpha {0.2};
  double increment_max_gap {2.5};        // s between two measurements to compare them
  // Gates (chi-square, 99 %): beyond them a measurement's covariance is inflated to fit
  double gate2 {9.21};
  double gate3 {11.34};
  // Rule 3, evidence wins: a source of good quality rejected this many times in a row re-anchors
  // the filter; a lost one (for lost_time s; without quality: rejected for rejected_time s) is
  // re-seeded with the filter's estimate, at most every seed_period s
  int reanchor_strikes {3};
  // ...unless another source in use (fused in the last reanchor_veto_time s) rules the jump out:
  // beyond reanchor_veto (chi-square) of what that source allows
  double reanchor_veto {50.0};
  double reanchor_veto_time {3.0};
  double lost_time {2.0};
  double rejected_time {10.0};
  double seed_period {5.0};
};

/// A measurement of a source: pose of its measured point (the yaw ignored if it has none),
/// covariance, and quality (NaN: none). A position covariance that is zero or not finite means
/// the source gives none: the scatter of its increments against the odometry's is used instead.
struct Measurement
{
  Eigen::Vector3d pose {Eigen::Vector3d::Zero()};
  Eigen::Matrix3d cov {Eigen::Matrix3d::Identity()};
  double quality {std::numeric_limits<double>::quiet_NaN()};
};

/// What happened to a measurement.
struct UpdateReport
{
  bool fused {false};
  bool lost {false};
  bool reanchored {false};
  double nis {0.0};
  double increment_var {0.0};    // rule 2's smoothed increment discrepancy (m^2)
  /// Reported over observed deviation (its position covariance against its increments' scatter):
  /// well over 1, pessimistic; well under 1, optimistic. NaN: none of them yet.
  double covariance_ratio {std::numeric_limits<double>::quiet_NaN()};
  bool covariance_estimated {false};   // it gave none: the observed one was used
};

/// A reset the arbiter asks of a source (the caller does it and calls reset_done()).
struct ResetRequest
{
  std::size_t source {0};
  Eigen::Vector3d pose {Eigen::Vector3d::Zero()};
  Eigen::Matrix3d cov {Eigen::Matrix3d::Identity()};
};

/**
 * @class ArbiterCore
 * @brief One extended Kalman filter (planar pose, gyro bias, the odometry's distance scale, a
 * constant offset per biased source)
 * driven by the odometry and corrected by every source, with three rules:
 *
 * 1. Validity bounds the covariance: a source that says what share of its data its model explains
 *    (quality q) may be off by what is left (q over its full quality): unexplained_pull (1 - q) / q.
 * 2. The odometry is the transfer standard: between two measurements a source must move as the
 *    odometry does; what it moves beyond that inflates its noise and loosens its offset, whatever
 *    covariance it reports.
 * 3. Evidence wins: a source of good quality that keeps disagreeing with the filter re-anchors it,
 *    unless another source in use rules that jump out; a lost source is re-seeded with the
 *    filter's estimate.
 */
class ArbiterCore
{
public:
  explicit ArbiterCore(
    const Params & params = Params(), const std::vector<SourceConfig> & sources = {});

  void initialize(double t, const Eigen::Vector3d & pose, const Eigen::Matrix3d & cov);
  bool initialized() const {return initialized_;}

  /// Odometry step up to t: translation in the robot frame at the step's start, heading change.
  void predict(double t, const Eigen::Vector2d & d_body, double d_yaw);

  /// A measurement of source k, valid now (after predict() up to its time).
  UpdateReport update(std::size_t k, const Measurement & m);

  /// The reset to ask now, if any, and the caller saying it was done.
  std::optional<ResetRequest> reset_request() const;
  void reset_done(std::size_t k);

  Eigen::Vector3d pose() const {return x_.head<3>();}
  Eigen::Matrix3d covariance() const {return P_.topLeftCorner<3, 3>();}
  double gyro_bias() const {return x_(3);}
  /// Three-cornered hat: the odometry's noise over its model's (1: as modelled, or no hat).
  double odom_inflation() const {return odom_inflation_;}
  /// The odometry's distance scale error: it travels (1 + this) times what it says.
  double odom_scale() const {return x_(4);}
  Eigen::Vector2d offset(std::size_t k) const;
  bool lost(std::size_t k) const {return src_[k].lost_since >= 0.0;}
  /// Seconds since a source was last fused (the whole run if none was).
  double time_without_source() const {return t_ - last_fused_;}
  std::size_t size() const {return cfg_.size();}
  const SourceConfig & config(std::size_t k) const {return cfg_[k];}

private:
  struct Source
  {
    int offset_idx {-1};
    // Rule 2: last measurement and the dead-reckoned measured point then
    bool has_prev {false};
    double prev_t {0.0};
    Eigen::Vector2d prev_z {Eigen::Vector2d::Zero()};
    Eigen::Vector2d prev_dr {Eigen::Vector2d::Zero()};
    double increment_var {0.0};
    int increments {0};
    double odom_var_since {0.0};
    // Three-cornered hat: its last measurement (base position, dead-reckoned base, time)
    Eigen::Vector2d last_base {Eigen::Vector2d::Zero()};
    Eigen::Vector2d last_dr_base {Eigen::Vector2d::Zero()};
    double last_time {-1e9};
    double hat_var {-1.0};         // its own increment scatter by the hat (m^2; < 0: none)
    double hat_time {-1e9};
    // lag-1 autocorrelation of its innovations (smoothed products)
    bool has_innovation {false};
    Eigen::Vector2d prev_innovation {Eigen::Vector2d::Zero()};
    double innovation_cross {0.0};
    double innovation_power {0.0};   // the odometry's own noise since its last measurement (m^2)
    // Rule 3
    double last_update {-1.0};
    // Rule 3's veto: when it was last fused within the gate, and its position innovation covariance
    double last_agreed {-1e9};
    Eigen::Matrix2d agreed_S {Eigen::Matrix2d::Identity()};
    int strikes {0};
    double lost_since {-1.0};
    double rejected_since {-1.0};
    double last_seed {-1e9};
  };

  Eigen::Vector2d rotated_lever(std::size_t k, double yaw) const;
  void hat(std::size_t k, const Eigen::Vector2d & base);

  /// A pair of sources' common epochs: both at the last one, and the smoothed increment scatters
  struct Pair
  {
    bool has_prev {false};
    double t {0.0};
    Eigen::Vector2d zk {Eigen::Vector2d::Zero()}, zj {Eigen::Vector2d::Zero()};
    Eigen::Vector2d dr {Eigen::Vector2d::Zero()};
    double v_ko {0.0}, v_jo {0.0}, v_kj {0.0}, dist {0.0};
    int n {0};
  };
  std::vector<Pair> pairs_;      // [k * size + j], updated at k's measurements
  double hat_odom_var_m_ {-1.0}; // the odometry's own scatter per metre by the hat (m^2/m; < 0: none)
  double odom_inflation_ {1.0};

  Params p_;
  std::vector<SourceConfig> cfg_;
  std::vector<Source> src_;
  bool initialized_ {false};
  double t_ {0.0};
  double last_fused_ {0.0};
  Eigen::VectorXd x_;
  Eigen::MatrixXd P_;
  // Open-loop dead reckoning (rule 2 compares increments in it)
  Eigen::Vector3d dr_ {Eigen::Vector3d::Zero()};
};

}  // namespace arbiter
}  // namespace easynav

#endif  // EASYNAV_ARBITER_LOCALIZER__ARBITERCORE_HPP_
