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
/// \brief Declaration of SourceArbiter, the EasyNav localizer plugin around ArbiterFilter.

#ifndef EASYNAV_SOURCE_ARBITER__SOURCEARBITER_HPP_
#define EASYNAV_SOURCE_ARBITER__SOURCEARBITER_HPP_

#include <atomic>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "Eigen/Core"
#include "geometry_msgs/msg/pose_array.hpp"
#include "geometry_msgs/msg/pose_with_covariance_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"
#include "tf2/LinearMath/Transform.hpp"
#include "tf2_ros/transform_broadcaster.hpp"

#include "easynav_common/types/NavState.hpp"
#include "easynav_core/LocalizerMethodBase.hpp"

#include "easynav_source_arbiter/ArbiterFilter.hpp"

namespace easynav
{

/**
 * @class SourceArbiter
 * @brief Evaluator, selector and fuser of localization sources (ArbiterFilter), publishing
 * map -> odom and "robot_pose".
 *
 * The sources are listed in its parameters; each one comes from:
 *  - input "algorithm": an EasyNav localizer plugin hosted here, on this node under the source's
 *    name and its own parameters (publish_tf off), with its own NavState: its "robot_pose" is the
 *    source's estimate. If it publishes "localizer.quality" (NavState, double) that is its quality;
 *    if it publishes "localizer.accepts_hint" (true) it gets hints ("localizer.pose_hint": some of
 *    its hypotheses where told); "localizer.reset_pose" re-seeds it.
 *  - input "navstate": a sensor in the NavState group given (the GNSS fixes, converted to the map
 *    frame, UTM-aligned at the configured origin).
 *  - input "topic": nav_msgs/Odometry or geometry_msgs/PoseWithCovarianceStamped (a UWB system, a
 *    LiDAR odometry, another localizer in another process).
 * What each source is (absolute or relative, anchor, biased, its sensor...) is configuration only.
 *
 * The odometry predicts: odom -> base_footprint (with the IMU's turns if heading is "imu"), or the
 * local filter's estimate ("robot_pose_local") when it is the global stage of a FusionLocalizer
 * (global_filter.plugin) and odometry.source is "local_filter". It runs on its own as the node's
 * localizer, or as that global stage.
 *
 * Each source's estimate and evaluation go to the NavState ("localization.sources.<name>.pose",
 * geometry_msgs/PoseWithCovarianceStamped, and ".status", diagnostic_msgs/DiagnosticStatus).
 */
class SourceArbiter : public LocalizerMethodBase
{
public:
  SourceArbiter() = default;
  ~SourceArbiter() override;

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

  /// A source as the plugin feeds it.
  struct Feed
  {
    Input input {Input::kTopic};
    std::string group {"gnss"};
    double max_age {1.0};
    // algorithm
    std::shared_ptr<LocalizerMethodBase> plugin;
    std::shared_ptr<NavState> state;
    // topic: the last message (pose in its frame, covariance, stamp)
    rclcpp::SubscriptionBase::SharedPtr sub;
    std::optional<nav_msgs::msg::Odometry> latest;
    // relative sources: poses queued since the last cycle
    std::vector<std::pair<double, Eigen::Vector3d>> queue;
    rclcpp::Time last_stamp {0, 0, RCL_ROS_TIME};
    std::optional<arbiter::Measurement> fresh;   // a new measurement this cycle
    rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pub;
    // Fit queries (hosted anchors that answer them, "localizer.accepts_fit"): the poses asked
    // last cycle (the filter's, the kidnap pose if asked, a grid for a pending re-seed), their
    // answers, and the re-seed request waiting for the grid's
    bool fits {false};
    rclcpp::Time fit_stamp {0, 0, RCL_ROS_TIME};
    bool asked_pointed {false};
    std::size_t grid_from {0};
    std::vector<Eigen::Vector3d> grid_poses;
    std::optional<std::vector<double>> grid_fits;
    std::optional<arbiter::Request> pending;
    double pending_since {0.0};
    double skip_until {-1e9};
    double fit_at_filter {std::numeric_limits<double>::quiet_NaN()};
    double fit_at_pointed {std::numeric_limits<double>::quiet_NaN()};
    double fit_time {-1e9};
    // a ring around the anchor's own pose while it is excluded (its ambiguity)
    std::size_t ring_from {0};
    std::size_t ring_n {0};
    double fit_ambiguity {std::numeric_limits<double>::quiet_NaN()};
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
  void read_fits(Feed & f, double t);
  void ask_fits(NavState & nav_state, const rclcpp::Time & now);
  void serve_request(double t);
  void share(NavState & nav_state);
  void publish_status(const rclcpp::Time & now);

  arbiter::ArbiterFilter filter_;
  arbiter::EpochReport report_;
  std::vector<Feed> feeds_;
  std::mutex feed_mutex_;       // topic callbacks
  int clock_ {-1};              // the source whose new measurements make the epochs
  double epoch_period_ {1.0};
  double last_epoch_ {-1.0};
  double last_clock_epoch_ {-1e9};
  double start_time_ {-1.0};
  bool imu_heading_ {false};
  bool local_filter_odom_ {false};  // predict with the FusionLocalizer's local filter's estimate
  std::optional<tf2::Transform> last_odom_step_;
  std::optional<double> last_imu_yaw_;
  std::optional<geometry_msgs::msg::PoseWithCovarianceStamped> last_known_;
  std::optional<Eigen::Vector3d> initial_pose_;   // configured, for setups without an anchor
  double dr_max_time_ {30.0};
  double kidnap_at_ {-1.0};
  std::vector<double> kidnap_offset_ {8.0, -5.0, 0.3};
  int last_request_ {-1};
  // Re-seeding an anchor that answers fit queries: a grid around the filter's pose (radius and
  // step, m; 0: no grid) and the seed goes where its data fit best
  double fit_search_radius_ {4.0};
  double fit_search_step_ {0.5};
  double fit_ring_radius_ {2.0};
  double seed_period_ {10.0};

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

#endif  // EASYNAV_SOURCE_ARBITER__SOURCEARBITER_HPP_
