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
/// \brief Declaration of ArbiterLocalizer: the localization sources of an EasyNav system (hosted
/// localizer plugins, NavState sensors, topics) fused by ArbiterCore.

#ifndef EASYNAV_ARBITER_LOCALIZER__ARBITERLOCALIZER_HPP_
#define EASYNAV_ARBITER_LOCALIZER__ARBITERLOCALIZER_HPP_

#include <atomic>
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

#include "easynav_arbiter_localizer/ArbiterCore.hpp"

namespace easynav
{

/**
 * @class ArbiterLocalizer
 * @brief Fuses the localization sources listed in its parameters (ArbiterCore) and publishes
 * map -> odom and "robot_pose". The odometry (odom -> base_footprint, with the IMU's turns if
 * heading is "imu") predicts. Each source comes from:
 *  - input "algorithm": an EasyNav localizer plugin hosted here (on this node, under the source's
 *    name, with its own NavState and publish_tf off). Its "robot_pose" is the estimate;
 *    "localizer.quality" (double in [0, 1], optional) its quality; "localizer.reset_pose"
 *    (PoseWithCovarianceStamped) re-seeds it.
 *  - input "navstate": the GNSS fixes of a NavState group, in the map frame (UTM-aligned at the
 *    configured origin).
 *  - input "topic": nav_msgs/Odometry or geometry_msgs/PoseWithCovarianceStamped in the map frame.
 */
class ArbiterLocalizer : public LocalizerMethodBase
{
public:
  ArbiterLocalizer() = default;
  ~ArbiterLocalizer() override;

protected:
  void on_initialize() override;
  void update_rt(NavState & nav_state) override;
  void update(NavState & nav_state) override;
  void on_last_known_pose(const geometry_msgs::msg::PoseWithCovarianceStamped & pose) override;

private:
  struct Pose2D
  {
    double x {0.0}, y {0.0}, yaw {0.0};
    Eigen::Matrix3d cov {Eigen::Matrix3d::Identity()};
  };

  enum class Input { kAlgorithm, kNavState, kTopic };

  struct Feed
  {
    Input input {Input::kTopic};
    std::string group {"gnss"};
    double max_age {1.0};
    // algorithm
    std::shared_ptr<LocalizerMethodBase> plugin;
    std::shared_ptr<NavState> state;
    double z {std::numeric_limits<double>::quiet_NaN()};
    // topic: the last message
    rclcpp::SubscriptionBase::SharedPtr sub;
    std::optional<nav_msgs::msg::Odometry> latest;
    rclcpp::Time last_stamp {0, 0, RCL_ROS_TIME};
    std::optional<arbiter::Measurement> fresh;   // a new measurement this cycle
    double quality {std::numeric_limits<double>::quiet_NaN()};
    rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pub;
  };

  void forward_inputs(const NavState & from, NavState & to) const;
  std::optional<tf2::Transform> odom_at(const rclcpp::Time & stamp) const;
  static Eigen::Vector3d robot_of(const Pose2D & correction, const tf2::Transform & odom);
  static Pose2D correction_from(
    const Eigen::Vector3d & robot, const tf2::Transform & odom, const Eigen::Matrix3d & cov);
  std::optional<Eigen::Vector3d> to_now(
    const Eigen::Vector3d & pose, const rclcpp::Time & stamp, const tf2::Transform & odom_now)
  const;
  std::optional<arbiter::Measurement> from_odometry(
    std::size_t k, const nav_msgs::msg::Odometry & m, const tf2::Transform & odom_now,
    bool only_new);
  std::optional<arbiter::Measurement> gnss_measurement(
    std::size_t k, const NavState & nav_state, const tf2::Transform & odom_now);
  std::optional<double> imu_yaw(const NavState & nav_state) const;
  void collect(NavState & nav_state, const tf2::Transform & odom_now);
  void serve_reset();
  void share(NavState & nav_state);
  void publish_status(const rclcpp::Time & now);

  arbiter::ArbiterCore core_;
  std::vector<arbiter::UpdateReport> reports_;
  std::vector<Feed> feeds_;
  std::mutex feed_mutex_;       // topic callbacks
  bool imu_heading_ {true};
  std::optional<tf2::Transform> last_odom_step_;
  std::optional<double> last_imu_yaw_;
  std::optional<geometry_msgs::msg::PoseWithCovarianceStamped> last_known_;
  std::optional<Eigen::Vector3d> initial_pose_;
  double initial_sigma_ {0.3};
  double initial_yaw_sigma_ {0.06};
  double dr_max_time_ {30.0};

  // The GNSS frame: UTM, with its origin at the map's origin
  int utm_zone_ {0};
  double utm_origin_x_ {0.0};
  double utm_origin_y_ {0.0};

  // Transition controller (RT thread) and its target (from update())
  std::mutex target_mutex_;
  std::optional<Pose2D> target_;
  std::optional<Pose2D> output_;
  rclcpp::Time last_rt_ {0, 0, RCL_ROS_TIME};
  double transition_tau_ {0.3};
  double max_linear_speed_ {0.5};
  double max_angular_speed_ {0.3};
  double relative_speed_ {0.2};
  std::optional<tf2::Transform> last_odom_;
  rclcpp::Time last_odom_stamp_ {0, 0, RCL_ROS_TIME};

  // Height: from an anchor while in use, else followed on the NavMap
  std::atomic<double> anchor_z_ {std::numeric_limits<double>::quiet_NaN()};
  std::atomic<double> out_z_ {std::numeric_limits<double>::quiet_NaN()};
  std::atomic<bool> anchor_ok_ {false};
  std::optional<uint32_t> out_cid_;
  std::size_t out_surface_ {0};

  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr status_pub_;
};

}  // namespace easynav

#endif  // EASYNAV_ARBITER_LOCALIZER__ARBITERLOCALIZER_HPP_
