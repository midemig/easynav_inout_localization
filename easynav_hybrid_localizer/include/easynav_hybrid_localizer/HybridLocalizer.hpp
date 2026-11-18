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
/// \brief Declaration of HybridLocalizer: indoor/outdoor localization that runs a map-based
/// localizer and a GNSS one in parallel and blends them with smooth transitions.

#ifndef EASYNAV_HYBRID_LOCALIZER__HYBRIDLOCALIZER_HPP_
#define EASYNAV_HYBRID_LOCALIZER__HYBRIDLOCALIZER_HPP_

#include <array>
#include <atomic>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "Eigen/Core"
#include "geometry_msgs/msg/pose_with_covariance_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"
#include "tf2/LinearMath/Transform.hpp"
#include "tf2_ros/transform_broadcaster.hpp"

#include "easynav_common/types/NavState.hpp"
#include "easynav_core/LocalizerMethodBase.hpp"

namespace easynav
{

/**
 * @class HybridLocalizer
 * @brief Localizer for robots that move between indoors and outdoors.
 *
 * It hosts two localizers, loaded as ordinary localizer plugins and run in parallel:
 *  - "map": a map-based localizer (by default the NavMap AMCL), accurate wherever the map has
 *    structure to match, useless where it has none or once it has diverged.
 *  - "gnss": a GNSS fusion localizer (by default FusionLocalizer, dual UKF), accurate under open
 *    sky, useless indoors.
 *
 * Each one is an ordinary localizer plugin on this plugin's node, under its usual name and
 * parameters (by default "amcl" and "fusion", with publish_tf off), so EasyNav runs their callbacks
 * as those of any localizer; this plugin calls their update_rt() and update() from its own, and
 * gives each one its own NavState, where it forwards the inputs it needs (clouds, IMU, GNSS fixes,
 * maps) and from which it reads its "robot_pose". It hands poses over with their reset_pose().
 *
 * Every non-RT cycle it judges each source, with hysteresis:
 *  - GNSS: the receiver's reported deviation, the age of the fix, and a chi-square test of the
 *    fix against the current estimate (it catches multipath fixes that report a small deviation).
 *  - Map: the deviation of the map localizer's estimate, and how much of the current scan falls on
 *    occupied voxels of the map at that estimate (and at the GNSS one, to tell a diverged map
 *    localizer from an unmapped place).
 *
 * and sets a target weight for the GNSS estimate: 0 with only the map healthy, 1 with only the
 * GNSS, inverse-variance weights with both, kept as is with none (dead reckoning). The weight
 * changes at a bounded rate (soft switching). While both are healthy it also learns the offset
 * between the GNSS frame and the map frame (the receiver's bias of the day, the error of the map's
 * georeferencing), so that the GNSS estimate is consistent with the map when it takes over.
 *
 * Its output goes through a transition controller: the published pose follows the target with a
 * first-order response whose speed is bounded (max_linear_speed, max_angular_speed), so a switch or
 * a relocalization never makes map -> odom jump. It also keeps both localizers ready to take over:
 * the GNSS filter is re-seeded from the map estimate while the GNSS is unusable (indoors its fixes
 * would drag it away), and the map localizer from the GNSS estimate when it has diverged outdoors.
 */
class HybridLocalizer : public LocalizerMethodBase
{
public:
  HybridLocalizer() = default;
  ~HybridLocalizer() override;

protected:
  void on_initialize() override;
  void update_rt(NavState & nav_state) override;
  void update(NavState & nav_state) override;
  void on_last_known_pose(const geometry_msgs::msg::PoseWithCovarianceStamped & pose) override;

private:
  /// Planar pose (map frame) with its covariance (x, y, yaw).
  struct Pose2D
  {
    double x {0.0};
    double y {0.0};
    double yaw {0.0};
    Eigen::Matrix3d cov {Eigen::Matrix3d::Identity()};
  };

  /// A hosted localizer.
  struct Child
  {
    std::string role;  // "map" or "gnss"
    std::string name;  // its plugin name on our node (e.g. "amcl"): its parameters' prefix
    std::shared_ptr<LocalizerMethodBase> plugin;
    std::shared_ptr<NavState> state;
    /// Hands a pose (with its covariance) over to it: its reset_pose()
    std::function<void(const geometry_msgs::msg::PoseWithCovarianceStamped &)> reset;
    rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_pub;
    std::optional<nav_msgs::msg::Odometry> estimate;  // its last robot_pose
  };

  /// Hysteresis on a health condition: it turns on after good for t_on, off after bad for t_off.
  struct Hysteresis
  {
    bool on {false};
    double good_time {0.0};
    double bad_time {0.0};
    void update(bool good, bool bad, double dt, double t_on, double t_off);
  };

  void create_child(Child & child, const std::string & plugin_class, const std::string & name);
  void forward_inputs(const NavState & from, NavState & to) const;
  void read_estimate(Child & child);

  /// Robot pose in the map frame -> correction (map -> odom) with the odometry at its stamp.
  std::optional<Pose2D> correction_of(const nav_msgs::msg::Odometry & estimate) const;
  /// Robot pose (x, y, yaw) under a correction, with the given odometry.
  static Eigen::Vector3d robot_of(const Pose2D & correction, const tf2::Transform & odom);
  /// Correction that puts the robot at a pose (x, y, yaw), with the given odometry.
  static Pose2D correction_from(
    const Eigen::Vector3d & robot, const tf2::Transform & odom, const Eigen::Matrix3d & cov);
  std::optional<tf2::Transform> odom_at(const rclcpp::Time & stamp) const;

  void assess_gnss(const NavState & nav_state, double dt);
  void assess_map(const NavState & nav_state, double dt);
  double map_score(const NavState & nav_state, const Pose2D & correction, double z) const;
  void check_map_consistency(double dt);
  void dead_reckoning(
    const NavState & nav_state, std::optional<Pose2D> & target, double rollback);
  static std::optional<double> imu_yaw(const NavState & nav_state);
  void update_target(const NavState & nav_state, double dt);
  void reseed_children(const rclcpp::Time & now);
  void publish_status(const rclcpp::Time & now);

  bool gnss_fix_in_map(
    const NavState & nav_state, Eigen::Vector2d & p, double & sigma,
    rclcpp::Time & stamp) const;

  // Hosted localizers
  Child map_;
  Child gnss_;

  // GNSS frame origin (the GNSS localizer's latitude_origin/longitude_origin)
  double utm_origin_x_ {0.0};
  double utm_origin_y_ {0.0};
  int utm_zone_ {0};
  bool utm_northp_ {true};
  Eigen::Vector2d gnss_lever_ {Eigen::Vector2d::Zero()};

  // Parameters
  double gnss_sigma_good_ {2.5};
  double gnss_sigma_bad_ {4.0};
  double gnss_t_on_ {3.0};
  double gnss_t_off_ {1.0};
  double gnss_max_age_ {2.0};
  double gnss_nis_gate_ {9.21};
  int gnss_nis_window_ {5};
  int gnss_nis_max_fails_ {2};
  double gnss_estimate_sigma_max_ {3.0};
  double gnss_jump_min_ {1.5};
  double gnss_jump_k_ {1.0};
  double map_sigma_max_ {0.5};
  double map_yaw_sigma_max_ {0.25};
  double map_score_min_ {0.45};
  double map_score_margin_ {0.15};
  double map_t_on_ {1.0};
  double map_t_off_ {1.0};
  double map_fallback_sigma_ {1.5};
  double slide_window_ {4.0};
  double slide_min_distance_ {1.0};
  double slide_tolerance_ {0.15};
  double slide_time_off_ {1.0};
  int score_points_ {600};
  double score_min_height_ {0.3};
  double score_max_range_ {30.0};
  double score_voxel_ {0.3};
  double blend_time_ {4.0};
  double bias_time_constant_ {30.0};
  double bias_max_ {10.0};
  bool estimate_bias_ {true};
  double transition_tau_ {0.3};
  double max_linear_speed_ {0.5};
  double max_angular_speed_ {0.3};
  double relative_speed_ {0.2};
  double dr_max_time_ {30.0};
  double seed_gnss_period_ {2.0};
  double seed_gnss_score_min_ {0.5};
  double seed_gnss_map_sigma_max_ {0.5};
  double seed_gnss_sigma_ {1.0};
  double reloc_map_after_ {5.0};
  double reloc_map_min_dist_ {2.0};
  double reloc_map_period_ {10.0};

  // Health and arbitration state (non-RT cycle)
  Hysteresis gnss_health_;
  Hysteresis map_health_;
  std::deque<bool> nis_results_;
  std::optional<Eigen::Vector2d> prev_fix_;
  std::optional<tf2::Transform> prev_fix_odom_;
  // (time, map estimate's robot x, y, odometry x, y) for the sliding check
  std::deque<std::array<double, 5>> slide_samples_;
  double slide_bad_time_ {0.0};
  bool map_consistent_ {true};
  double slide_ratio_ {std::numeric_limits<double>::quiet_NaN()};
  // Dead reckoning: robot pose, odometry and IMU yaw at the last step
  std::optional<Eigen::Vector3d> dr_robot_;
  std::optional<tf2::Transform> dr_odom_;
  std::optional<double> dr_imu_yaw_;
  double dr_time_ {0.0};
  /// Our recent robot poses, to dead-reckon from before a source started to degrade
  struct HistorySample
  {
    double t;
    Eigen::Vector3d robot;
    tf2::Transform odom;
    std::optional<double> imu_yaw;
  };
  std::deque<HistorySample> history_;
  double history_length_ {10.0};
  std::atomic<bool> map_ok_rt_ {false};
  rclcpp::Time last_fix_stamp_ {0, 0, RCL_ROS_TIME};
  double gnss_sigma_ {std::numeric_limits<double>::quiet_NaN()};
  double gnss_nis_ {std::numeric_limits<double>::quiet_NaN()};
  double map_sigma_ {std::numeric_limits<double>::quiet_NaN()};
  double score_map_ {std::numeric_limits<double>::quiet_NaN()};
  double score_gnss_ {std::numeric_limits<double>::quiet_NaN()};
  double gnss_estimate_sigma_ {std::numeric_limits<double>::quiet_NaN()};
  std::optional<Pose2D> corr_map_;   // map localizer's correction
  std::optional<Pose2D> corr_gnss_;  // GNSS localizer's correction, bias removed
  // GNSS estimate - map estimate of the robot pose (x, y, yaw): a local offset, slowly varying
  Eigen::Vector3d bias_ {Eigen::Vector3d::Zero()};
  double weight_ {0.0};               // of the GNSS estimate
  double map_lost_time_ {0.0};
  rclcpp::Time last_seed_gnss_ {0, 0, RCL_ROS_TIME};
  rclcpp::Time last_reloc_map_ {0, 0, RCL_ROS_TIME};
  rclcpp::Time last_update_ {0, 0, RCL_ROS_TIME};

  // Shared between the cycles
  mutable std::mutex target_mutex_;
  std::optional<Pose2D> target_;  // correction (map -> odom) to converge to
  // 0 none, 1 map, 2 gnss, 3 both, 4 dead reckoning, 5 degraded map, 6 degraded gnss
  int mode_ {0};

  // Output (RT cycle)
  std::optional<Pose2D> output_;  // published correction (map -> odom)
  rclcpp::Time last_rt_ {0, 0, RCL_ROS_TIME};
  std::optional<tf2::Transform> last_odom_;
  rclcpp::Time last_odom_stamp_ {0, 0, RCL_ROS_TIME};
  std::optional<geometry_msgs::msg::PoseWithCovarianceStamped> last_known_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr status_pub_;
  double last_residual_ {0.0};
  std::atomic<double> out_z_ {0.0};          // written by the RT cycle
  std::atomic<double> map_z_ {std::numeric_limits<double>::quiet_NaN()};  // by the non-RT one
  std::optional<uint32_t> out_cid_;
  std::optional<std::size_t> out_surface_;
};

}  // namespace easynav

#endif  // EASYNAV_HYBRID_LOCALIZER__HYBRIDLOCALIZER_HPP_
