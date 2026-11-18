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
/// \brief Declaration of TchLocalizer: indoor/outdoor localization that fuses the odometry, a
/// hosted AMCL and the raw GNSS fixes in one filter whose noise is learnt and whose sources are
/// supervised with a Three-Cornered Hat (TchFilter).

#ifndef EASYNAV_HYBRID_LOCALIZER__TCHLOCALIZER_HPP_
#define EASYNAV_HYBRID_LOCALIZER__TCHLOCALIZER_HPP_

#include <atomic>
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

#include "easynav_hybrid_localizer/TchFilter.hpp"

namespace easynav
{

/**
 * @class TchLocalizer
 * @brief Localizer for robots that move between indoors and outdoors, built on TchFilter.
 *
 * It hosts the map localizer (by default the NavMap AMCL, an ordinary localizer plugin on this
 * plugin's node under its usual name and parameters, with publish_tf off) and reads the raw GNSS
 * fixes, the odometry (odom -> base_footprint) and the IMU's yaw. One filter (pose, odometry scale,
 * GNSS bias) fuses them: the odometry predicts, AMCL and the GNSS correct, each with the noise the
 * Three-Cornered Hat learns from their increments, each excluded while inconsistent.
 *
 * An excluded AMCL is re-seeded from the filter while the GNSS holds it and the scan fits the map
 * there. The published pose follows the filter through a transition controller (map -> odom
 * never jumps), on the NavMap surface under the robot (multi-level maps).
 */
class TchLocalizer : public LocalizerMethodBase
{
public:
  TchLocalizer() = default;
  ~TchLocalizer() override;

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

  void forward_inputs(const NavState & from, NavState & to) const;
  std::optional<tf2::Transform> odom_at(const rclcpp::Time & stamp) const;
  static Eigen::Vector3d robot_of(const Pose2D & correction, const tf2::Transform & odom);
  static Pose2D correction_from(
    const Eigen::Vector3d & robot, const tf2::Transform & odom, const Eigen::Matrix3d & cov);
  /// A pose measured at stamp, moved to now with the odometry.
  std::optional<Eigen::Vector3d> to_now(
    const Eigen::Vector3d & pose, const rclcpp::Time & stamp,
    const tf2::Transform & odom_now) const;
  std::optional<tch::AmclMeasurement> amcl_measurement(const tf2::Transform & odom_now) const;
  std::optional<tch::GnssMeasurement> gnss_measurement(
    const NavState & nav_state, const tf2::Transform & odom_now);
  static std::optional<double> imu_yaw(const NavState & nav_state);
  double map_score(const NavState & nav_state, const Eigen::Vector3d & robot, double z) const;
  std::vector<double> map_scores(
    const NavState & nav_state, const std::vector<Eigen::Vector3d> & robots, double z) const;
  void reseed_map(const NavState & nav_state, double t);
  void publish_status(const rclcpp::Time & now);

  tch::TchFilter filter_;
  tch::EpochReport report_;

  // Hosted map localizer
  std::string map_name_ {"amcl"};
  std::shared_ptr<LocalizerMethodBase> map_;
  std::shared_ptr<NavState> map_state_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr map_pose_pub_;
  std::optional<nav_msgs::msg::Odometry> map_estimate_;

  // GNSS frame (UTM-aligned map frame) and antenna
  double utm_origin_x_ {0.0};
  double utm_origin_y_ {0.0};
  int utm_zone_ {0};
  double gnss_max_age_ {2.0};
  rclcpp::Time last_fix_stamp_ {0, 0, RCL_ROS_TIME};

  // Parameters
  bool imu_heading_ {true};
  double epoch_period_ {1.0};
  double dr_max_time_ {30.0};
  double seed_score_min_ {0.45};
  double seed_score_margin_ {0.1};
  double seed_search_radius_ {4.0};
  double seed_search_step_ {0.5};
  double kidnap_gate_ {13.8};
  double kidnap_at_ {-1.0};
  std::vector<double> kidnap_offset_ {0.0, 0.0, 0.0};
  double start_time_ {-1.0};

  // Other odometries (nav_msgs/Odometry topics): their poses, queued by the callbacks
  struct OdometryPose
  {
    std::size_t k;
    double t;
    Eigen::Vector3d pose;
  };
  std::vector<rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr> odom_subs_;
  std::mutex odom_mutex_;
  std::vector<OdometryPose> odom_queue_;
  int score_points_ {600};
  double score_min_height_ {0.3};
  double score_max_range_ {30.0};
  double score_voxel_ {0.3};
  double transition_tau_ {0.3};
  double max_linear_speed_ {0.5};
  double max_angular_speed_ {0.3};
  double relative_speed_ {0.2};

  // Odometry and heading at the last prediction step
  std::optional<tf2::Transform> last_odom_step_;
  std::optional<double> last_imu_yaw_;
  double last_epoch_ {-1.0};
  double last_fix_epoch_ {-1.0};
  double seed_score_ {std::numeric_limits<double>::quiet_NaN()};
  std::optional<geometry_msgs::msg::PoseWithCovarianceStamped> last_known_;

  // Shared between the cycles
  mutable std::mutex target_mutex_;
  std::optional<Pose2D> target_;  // correction (map -> odom) to converge to

  // Output (RT cycle)
  std::optional<Pose2D> output_;
  rclcpp::Time last_rt_ {0, 0, RCL_ROS_TIME};
  std::optional<tf2::Transform> last_odom_;
  rclcpp::Time last_odom_stamp_ {0, 0, RCL_ROS_TIME};
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr status_pub_;
  std::atomic<double> out_z_ {0.0};          // written by the RT cycle
  std::atomic<double> map_z_ {std::numeric_limits<double>::quiet_NaN()};
  std::atomic<bool> map_ok_rt_ {false};
  std::optional<uint32_t> out_cid_;
  std::optional<std::size_t> out_surface_;
};

}  // namespace easynav

#endif  // EASYNAV_HYBRID_LOCALIZER__TCHLOCALIZER_HPP_
