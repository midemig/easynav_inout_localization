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
/// \brief Implementation of HybridLocalizer.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <GeographicLib/UTMUPS.hpp>

#include "Eigen/Eigenvalues"
#include "bonxai/probabilistic_map.hpp"
#include "diagnostic_msgs/msg/diagnostic_status.hpp"
#include "lifecycle_msgs/msg/transition.hpp"
#include "navmap_core/NavMap.hpp"
#include "pluginlib/class_loader.hpp"
#include "sensor_msgs/msg/nav_sat_status.hpp"
#include "tf2/LinearMath/Matrix3x3.hpp"
#include "tf2/LinearMath/Quaternion.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

#include "easynav_common/Parameters.hpp"
#include "easynav_common/RTTFBuffer.hpp"
#include "easynav_sensors/types/GNSSPerception.hpp"
#include "easynav_sensors/types/IMUPerception.hpp"
#include "easynav_sensors/types/PointPerception.hpp"

#include "easynav_hybrid_localizer/HybridLocalizer.hpp"

namespace easynav
{

namespace
{

double wrap(double a)
{
  return std::remainder(a, 2.0 * M_PI);
}

double yaw_of(const tf2::Quaternion & q)
{
  double r, p, y;
  tf2::Matrix3x3(q).getRPY(r, p, y);
  return y;
}

/// Largest standard deviation of the position part of a planar covariance.
double position_sigma(const Eigen::Matrix3d & cov)
{
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(cov.topLeftCorner<2, 2>());
  return std::sqrt(std::max(es.eigenvalues().maxCoeff(), 0.0));
}

/// Pluginlib loader of the hosted localizers. Never destroyed: the plugin libraries register
/// NavState printers whose code must stay loaded (see PluginSwitcher::keep_libraries_loaded()).
pluginlib::ClassLoader<LocalizerMethodBase> & localizer_loader()
{
  static auto * loader = new pluginlib::ClassLoader<LocalizerMethodBase>(
    "easynav_core", "easynav::LocalizerMethodBase");
  return *loader;
}

}  // namespace

void
HybridLocalizer::Hysteresis::update(bool good, bool bad, double dt, double t_on, double t_off)
{
  good_time = good ? good_time + dt : 0.0;
  bad_time = bad ? bad_time + dt : 0.0;
  if (!on && good_time >= t_on) {
    on = true;
  } else if (on && bad_time >= t_off) {
    on = false;
  }
}

HybridLocalizer::~HybridLocalizer()
{
  for (auto * child : {&map_, &gnss_}) {
    child->reset = nullptr;
    child->plugin.reset();
    child->pose_pub.reset();
  }
}

void
HybridLocalizer::on_initialize()
{
  auto node = get_node();
  const std::string & name = get_plugin_name();

  // The hosted localizers: their names, under which they take their usual parameters
  std::string map_name = "amcl";
  std::string gnss_name = "fusion";
  std::vector<double> gnss_lever {0.0, 0.0};

  auto param = [&](const std::string & key, auto & value) {
      easynav::declare_parameter_if_absent(*node, name + "." + key, value);
      node->get_parameter(name + "." + key, value);
    };
  param("map.name", map_name);
  param("gnss.name", gnss_name);
  std::string map_plugin = "easynav_navmap_localizer/AMCLLocalizer";
  std::string gnss_plugin = "easynav_fusion_localizer/FusionLocalizer";
  easynav::declare_parameter_if_absent(*node, map_name + ".plugin", map_plugin);
  node->get_parameter(map_name + ".plugin", map_plugin);
  easynav::declare_parameter_if_absent(*node, gnss_name + ".plugin", gnss_plugin);
  node->get_parameter(gnss_name + ".plugin", gnss_plugin);
  param("gnss_health.sigma_good", gnss_sigma_good_);
  param("gnss_health.sigma_bad", gnss_sigma_bad_);
  param("gnss_health.time_on", gnss_t_on_);
  param("gnss_health.time_off", gnss_t_off_);
  param("gnss_health.max_age", gnss_max_age_);
  param("gnss_health.nis_gate", gnss_nis_gate_);
  param("gnss_health.nis_window", gnss_nis_window_);
  param("gnss_health.nis_max_fails", gnss_nis_max_fails_);
  param("gnss_health.estimate_sigma_max", gnss_estimate_sigma_max_);
  param("gnss_health.antenna_offset", gnss_lever);
  if (gnss_lever.size() >= 2) {
    gnss_lever_ = Eigen::Vector2d(gnss_lever[0], gnss_lever[1]);
  }
  param("gnss_health.jump_min", gnss_jump_min_);
  param("gnss_health.jump_k", gnss_jump_k_);
  param("map_health.sigma_max", map_sigma_max_);
  param("map_health.yaw_sigma_max", map_yaw_sigma_max_);
  param("map_health.score_min", map_score_min_);
  param("map_health.score_margin", map_score_margin_);
  param("map_health.time_on", map_t_on_);
  param("map_health.time_off", map_t_off_);
  param("map_health.fallback_sigma", map_fallback_sigma_);
  param("map_health.slide_window", slide_window_);
  param("map_health.slide_min_distance", slide_min_distance_);
  param("map_health.slide_tolerance", slide_tolerance_);
  param("map_health.slide_time_off", slide_time_off_);
  param("map_score.points", score_points_);
  param("map_score.min_height", score_min_height_);
  param("map_score.max_range", score_max_range_);
  param("map_score.voxel", score_voxel_);
  param("blend_time", blend_time_);
  param("dead_reckoning_max_time", dr_max_time_);
  param("bias.enabled", estimate_bias_);
  param("bias.time_constant", bias_time_constant_);
  param("bias.max", bias_max_);
  param("transition.tau", transition_tau_);
  param("transition.max_linear_speed", max_linear_speed_);
  param("transition.max_angular_speed", max_angular_speed_);
  param("transition.relative_speed", relative_speed_);
  param("reseed.gnss_period", seed_gnss_period_);
  param("reseed.gnss_score_min", seed_gnss_score_min_);
  param("reseed.gnss_map_sigma_max", seed_gnss_map_sigma_max_);
  param("reseed.gnss_sigma", seed_gnss_sigma_);
  param("reseed.map_after", reloc_map_after_);
  param("reseed.map_min_distance", reloc_map_min_dist_);
  param("reseed.map_period", reloc_map_period_);

  // The GNSS frame: the origin of the GNSS localizer (its own parameters)
  const auto & overrides = node->get_node_parameters_interface()->get_parameter_overrides();
  auto override_double = [&](const std::string & key, double fallback) {
      const auto it = overrides.find(gnss_name + "." + key);
      return (it != overrides.end() &&
             it->second.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE) ?
             it->second.get<double>() : fallback;
    };
  const double lat0 = override_double("latitude_origin", 0.0);
  const double lon0 = override_double("longitude_origin", 0.0);
  GeographicLib::UTMUPS::Forward(lat0, lon0, utm_zone_, utm_northp_, utm_origin_x_, utm_origin_y_);

  map_.role = "map";
  gnss_.role = "gnss";
  create_child(map_, map_plugin, map_name);
  create_child(gnss_, gnss_plugin, gnss_name);

  tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*node);
  const std::string topic_prefix =
    node->get_node_base_interface()->get_fully_qualified_name() + std::string("/") + name;
  pose_pub_ = node->create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(
    topic_prefix + "/pose", 10);
  status_pub_ = node->create_publisher<std_msgs::msg::Float64MultiArray>(
    topic_prefix + "/status", 10);

  RCLCPP_INFO(
    node->get_logger(), "HybridLocalizer: map localizer [%s] (%s), GNSS localizer [%s] (%s), GNSS "
    "origin (%.7f, %.7f)", map_name.c_str(), map_plugin.c_str(), gnss_name.c_str(),
    gnss_plugin.c_str(), lat0, lon0);
}

void
HybridLocalizer::create_child(
  Child & child, const std::string & plugin_class,
  const std::string & name)
{
  auto node = get_node();
  child.name = name;

  // On our node, under its own name: it takes its usual parameters ("<name>.*") and EasyNav runs
  // its callbacks as those of any localizer of this node. Its own NavState keeps its estimate
  // apart from ours.
  child.state = std::make_shared<NavState>();
  child.plugin = localizer_loader().createSharedInstance(plugin_class);
  child.plugin->initialize(node, name);

  // Handing a pose over (with its covariance): through its NavState, which AMCLLocalizer and
  // FusionLocalizer read ("localizer.reset_pose"), so this plugin does not link to them
  auto state = child.state;
  auto clock = node->get_clock();
  child.reset = [state, clock](const geometry_msgs::msg::PoseWithCovarianceStamped & pose) {
      auto msg = pose;
      msg.header.stamp = clock->now();  // a new stamp: a new reset
      state->set("localizer.reset_pose", msg);
    };

  child.pose_pub = node->create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(
    node->get_node_base_interface()->get_fully_qualified_name() + std::string("/") +
    get_plugin_name() + "/" + child.role + "_pose", 10);
}

void
HybridLocalizer::on_last_known_pose(const geometry_msgs::msg::PoseWithCovarianceStamped & pose)
{
  // After a reconfiguration both localizers start from where the previous localizer left
  nav_msgs::msg::Odometry odom;
  odom.header = pose.header;
  odom.pose = pose.pose;
  for (auto * child : {&map_, &gnss_}) {
    child->state->set("robot_pose", odom);
  }
  last_known_ = pose;
}

void
HybridLocalizer::forward_inputs(const NavState & from, NavState & to) const
{
  try {
    // Clouds not in a group (how the map localizers take them)
    const auto clouds = from.get_no_group<PointPerception>();
    for (std::size_t i = 0; i < clouds.size(); ++i) {
      to.set("points." + std::to_string(i), clouds[i]);
    }
    if (from.has("imu")) {
      to.set("imu", from.get_ptr<IMUPerception>("imu"));
    }
    if (from.has_group("gnss")) {
      const auto keys = from.get_group_keys("gnss");
      for (const auto & key : keys) {
        if (from.has(key)) {
          to.set(key, from.get_ptr<GNSSPerception>(key));
        }
      }
      to.set_group("gnss", keys);
    }
    if (from.has("map.navmap")) {
      to.set("map.navmap", from.get_ptr<::navmap::NavMap>("map.navmap"));
    }
    if (from.has("map.bonxai")) {
      to.set("map.bonxai", from.get_ptr<Bonxai::ProbabilisticMap>("map.bonxai"));
    }
  } catch (const std::exception & e) {
    RCLCPP_WARN_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 5000,
      "HybridLocalizer: unable to forward the inputs: %s", e.what());
  }
}

void
HybridLocalizer::read_estimate(Child & child)
{
  if (!child.state->has("robot_pose")) {
    return;
  }
  try {
    auto odom = child.state->get_safe<nav_msgs::msg::Odometry>("robot_pose");
    const auto & p = odom.pose.pose.position;
    if (std::isfinite(p.x) && std::isfinite(p.y) && rclcpp::Time(odom.header.stamp).nanoseconds()) {
      child.estimate = odom;
    }
  } catch (const std::exception &) {
  }
}

std::optional<tf2::Transform>
HybridLocalizer::odom_at(const rclcpp::Time & stamp) const
{
  const auto tf_info = RTTFBuffer::getInstance()->get_tf_info();
  geometry_msgs::msg::TransformStamped msg;
  try {
    msg = RTTFBuffer::getInstance()->lookupTransform(
      tf_info.odom_frame, tf_info.robot_footprint_frame, tf2_ros::fromRclcpp(stamp),
      tf2::durationFromSec(0.0));
  } catch (const tf2::TransformException &) {
    try {
      msg = RTTFBuffer::getInstance()->lookupTransform(
        tf_info.odom_frame, tf_info.robot_footprint_frame, tf2::TimePointZero,
        tf2::durationFromSec(0.0));
    } catch (const tf2::TransformException &) {
      return std::nullopt;
    }
  }
  tf2::Transform t;
  tf2::fromMsg(msg.transform, t);
  return t;
}

Eigen::Vector3d
HybridLocalizer::robot_of(const Pose2D & correction, const tf2::Transform & odom)
{
  const double c = std::cos(correction.yaw), s = std::sin(correction.yaw);
  const double ox = odom.getOrigin().x(), oy = odom.getOrigin().y();
  return Eigen::Vector3d(
    correction.x + c * ox - s * oy, correction.y + s * ox + c * oy,
    wrap(correction.yaw + yaw_of(odom.getRotation())));
}

HybridLocalizer::Pose2D
HybridLocalizer::correction_from(
  const Eigen::Vector3d & robot, const tf2::Transform & odom, const Eigen::Matrix3d & cov)
{
  const double ox = odom.getOrigin().x(), oy = odom.getOrigin().y();
  Pose2D c;
  c.yaw = wrap(robot.z() - yaw_of(odom.getRotation()));
  c.x = robot.x() - (std::cos(c.yaw) * ox - std::sin(c.yaw) * oy);
  c.y = robot.y() - (std::sin(c.yaw) * ox + std::cos(c.yaw) * oy);
  c.cov = cov;
  return c;
}

std::optional<HybridLocalizer::Pose2D>
HybridLocalizer::correction_of(const nav_msgs::msg::Odometry & estimate) const
{
  const auto odom = odom_at(estimate.header.stamp);
  if (!odom) {
    return std::nullopt;
  }
  const auto & p = estimate.pose.pose;
  const double yaw = yaw_of(
    tf2::Quaternion(p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w));
  const auto & cov = estimate.pose.covariance;
  Eigen::Matrix3d c;
  c << cov[0], cov[1], cov[5],
    cov[6], cov[7], cov[11],
    cov[30], cov[31], cov[35];
  return correction_from(Eigen::Vector3d(p.position.x, p.position.y, yaw), *odom, c);
}

bool
HybridLocalizer::gnss_fix_in_map(
  const NavState & nav_state, Eigen::Vector2d & p, double & sigma, rclcpp::Time & stamp) const
{
  if (!nav_state.has_group("gnss")) {
    return false;
  }
  const auto keys = nav_state.get_group_keys("gnss");
  if (keys.empty() || !nav_state.has(keys.front())) {
    return false;
  }
  const auto perception = nav_state.get_safe<GNSSPerception>(keys.front());
  const auto & fix = perception.data;
  if (fix.status.status < sensor_msgs::msg::NavSatStatus::STATUS_FIX ||
    !std::isfinite(fix.latitude) || !std::isfinite(fix.longitude) ||
    rclcpp::Time(fix.header.stamp).nanoseconds() == 0)
  {
    return false;
  }
  double x, y;
  int zone;
  bool northp;
  GeographicLib::UTMUPS::Forward(fix.latitude, fix.longitude, zone, northp, x, y, utm_zone_);
  p = Eigen::Vector2d(x - utm_origin_x_, y - utm_origin_y_);
  sigma = fix.position_covariance_type == sensor_msgs::msg::NavSatFix::COVARIANCE_TYPE_UNKNOWN ?
    std::numeric_limits<double>::infinity() :
    std::sqrt(std::max(fix.position_covariance[0], fix.position_covariance[4]));
  stamp = fix.header.stamp;
  return true;
}

void
HybridLocalizer::assess_gnss(const NavState & nav_state, double dt)
{
  const auto now = get_node()->now();
  Eigen::Vector2d fix;
  double sigma = std::numeric_limits<double>::infinity();
  rclcpp::Time stamp(0, 0, now.get_clock_type());
  const bool have = gnss_fix_in_map(nav_state, fix, sigma, stamp);
  const bool fresh = have && (now - stamp).seconds() < gnss_max_age_;
  gnss_sigma_ = have ? sigma : std::numeric_limits<double>::quiet_NaN();

  gnss_estimate_sigma_ = gnss_.estimate ?
    position_sigma(correction_of(*gnss_.estimate).value_or(Pose2D()).cov) :
    std::numeric_limits<double>::quiet_NaN();

  // Consistency of each new fix:
  //  - while the map is healthy, a chi-square test against our map-based estimate plus the
  //    learned bias (it catches multipath fixes that report a small deviation);
  //  - otherwise, a jump test: the fix's displacement since the previous one against the
  //    odometry's (it does not depend on any estimate, which may be the wrong one).
  if (have && stamp > last_fix_stamp_) {
    last_fix_stamp_ = stamp;
    const auto odom = odom_at(stamp);
    const double var = std::isfinite(sigma) ? sigma * sigma : 1e6;
    gnss_nis_ = std::numeric_limits<double>::quiet_NaN();
    bool pass = true;
    if (map_health_.on && corr_map_ && odom) {
      const Eigen::Vector3d robot = robot_of(*corr_map_, *odom) + bias_;
      const Eigen::Vector2d antenna =
        robot.head<2>() + Eigen::Rotation2Dd(robot.z()) * gnss_lever_;
      const double ref_var = std::pow(position_sigma(corr_map_->cov), 2) + 0.5 * 0.5;
      gnss_nis_ = (fix - antenna).squaredNorm() / (var + ref_var);
      pass = gnss_nis_ <= gnss_nis_gate_;
    } else if (prev_fix_ && prev_fix_odom_ && odom) {
      // The odometry's displacement, in the map frame with our heading
      double heading = 0.0;
      {
        std::lock_guard<std::mutex> lock(target_mutex_);
        heading = target_ ? target_->yaw : (corr_gnss_ ? corr_gnss_->yaw : 0.0);
      }
      const tf2::Vector3 d_odom = odom->getOrigin() - prev_fix_odom_->getOrigin();
      const Eigen::Vector2d d_map =
        Eigen::Rotation2Dd(heading) * Eigen::Vector2d(d_odom.x(), d_odom.y());
      const double jump = ((fix - *prev_fix_) - d_map).norm();
      const double gate = std::max(gnss_jump_min_, gnss_jump_k_ * std::sqrt(var));
      gnss_nis_ = std::pow(jump / gate, 2) * gnss_nis_gate_;  // on the same scale as the test
      pass = jump <= gate;
    }
    nis_results_.push_back(pass);
    while (static_cast<int>(nis_results_.size()) > gnss_nis_window_) {
      nis_results_.pop_front();
    }
    prev_fix_ = fix;
    prev_fix_odom_ = odom;
  }
  const int fails = static_cast<int>(std::count(nis_results_.begin(), nis_results_.end(), false));

  const bool estimate_ok = gnss_.estimate && std::isfinite(gnss_estimate_sigma_) &&
    gnss_estimate_sigma_ <= gnss_estimate_sigma_max_;
  const bool good = fresh && sigma <= gnss_sigma_good_ && fails <= gnss_nis_max_fails_ &&
    estimate_ok;
  const bool bad = !fresh || sigma >= gnss_sigma_bad_ || fails > gnss_nis_max_fails_ ||
    !estimate_ok;
  gnss_health_.update(good, bad, dt, gnss_t_on_, fresh ? gnss_t_off_ : 0.0);
}

double
HybridLocalizer::map_score(const NavState & nav_state, const Pose2D & correction, double z) const
{
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  if (!nav_state.has("map.bonxai")) {
    return kNaN;
  }
  std::shared_ptr<Bonxai::ProbabilisticMap> map;
  std::vector<std::shared_ptr<PointPerception>> clouds;
  try {
    map = nav_state.get_ptr<Bonxai::ProbabilisticMap>("map.bonxai");
    clouds = nav_state.get_no_group<PointPerception>();
  } catch (const std::exception &) {
    return kNaN;
  }
  if (!map) {
    return kNaN;
  }

  const auto tf_info = RTTFBuffer::getInstance()->get_tf_info();
  tf2::Quaternion attitude = tf2::Quaternion::getIdentity();
  if (nav_state.has("imu")) {
    const auto imu = nav_state.get_safe<IMUPerception>("imu");
    tf2::Quaternion q(
      imu.data.orientation.x, imu.data.orientation.y, imu.data.orientation.z,
      imu.data.orientation.w);
    if (q.length2() > 1e-12) {
      double r, p, y;
      tf2::Matrix3x3(q.normalized()).getRPY(r, p, y);
      attitude.setRPY(r, p, 0.0);
    }
  }

  std::size_t valid = 0, hits = 0;
  for (const auto & cloud : clouds) {
    if (!cloud || !cloud->valid) {
      continue;
    }
    const auto points = PointPerceptionsOpsView(*cloud).downsample(score_voxel_).as_points();
    tf2::Transform bf_sensor;
    try {
      const auto msg = RTTFBuffer::getInstance()->lookupTransform(
        tf_info.robot_footprint_frame, cloud->frame_id, tf2::TimePointZero,
        tf2::durationFromSec(0.0));
      tf2::fromMsg(msg.transform, bf_sensor);
    } catch (const tf2::TransformException &) {
      continue;
    }
    const auto odom = odom_at(cloud->stamp);
    if (!odom || points.empty()) {
      continue;
    }
    // The robot when it took the cloud: correction (+) odometry, at our surface height, with
    // the IMU's roll and pitch
    const Eigen::Vector3d robot = robot_of(correction, *odom);
    tf2::Quaternion heading;
    heading.setRPY(0.0, 0.0, robot.z());
    const tf2::Transform map_bf(heading * attitude, tf2::Vector3(robot.x(), robot.y(), z));
    const tf2::Transform map_sensor = map_bf * bf_sensor;

    const std::size_t stride = std::max<std::size_t>(1, points.size() / score_points_);
    for (std::size_t i = 0; i < points.size(); i += stride) {
      const auto & pt = points[i];
      const tf2::Vector3 p_bf = bf_sensor * tf2::Vector3(pt.x, pt.y, pt.z);
      if (p_bf.z() < score_min_height_ || p_bf.length() > score_max_range_) {
        continue;
      }
      const tf2::Vector3 w = map_sensor * tf2::Vector3(pt.x, pt.y, pt.z);
      const auto coord = map->grid().posToCoord(w.x(), w.y(), w.z());
      ++valid;
      bool hit = map->isOccupied(coord);
      for (int axis = 0; axis < 3 && !hit; ++axis) {
        for (int d : {-1, 1}) {
          Bonxai::CoordT n = coord;
          (axis == 0 ? n.x : axis == 1 ? n.y : n.z) += d;
          if (map->isOccupied(n)) {
            hit = true;
            break;
          }
        }
      }
      hits += hit ? 1 : 0;
    }
  }
  return valid >= 50 ? static_cast<double>(hits) / static_cast<double>(valid) : kNaN;
}

void
HybridLocalizer::assess_map(const NavState & nav_state, double dt)
{
  if (!corr_map_) {
    map_sigma_ = score_map_ = std::numeric_limits<double>::quiet_NaN();
    map_health_.update(false, true, dt, map_t_on_, map_t_off_);
    return;
  }
  map_sigma_ = position_sigma(corr_map_->cov);
  const double yaw_sigma = std::sqrt(std::max(corr_map_->cov(2, 2), 0.0));
  // Both scored at the map localizer's height: it follows the NavMap surface
  const double z = std::isfinite(map_z_.load()) ? map_z_.load() : out_z_.load();
  score_map_ = map_score(nav_state, *corr_map_, z);
  score_gnss_ = corr_gnss_ ? map_score(nav_state, *corr_gnss_, z) :
    std::numeric_limits<double>::quiet_NaN();
  check_map_consistency(dt);

  // The GNSS estimate fits the map clearly better, far from the map localizer's: it diverged
  const bool diverged = gnss_health_.on && corr_gnss_ && std::isfinite(score_gnss_) &&
    std::isfinite(score_map_) && score_gnss_ - score_map_ > map_score_margin_ &&
    std::hypot(corr_gnss_->x - corr_map_->x, corr_gnss_->y - corr_map_->y) > reloc_map_min_dist_;

  const bool scored = std::isfinite(score_map_);
  const bool good = map_sigma_ <= map_sigma_max_ && yaw_sigma <= map_yaw_sigma_max_ &&
    scored && score_map_ >= map_score_min_ && !diverged && map_consistent_;
  const bool bad = map_sigma_ > 1.5 * map_sigma_max_ || yaw_sigma > 1.5 * map_yaw_sigma_max_ ||
    (scored && score_map_ < map_score_min_ - 0.1) || diverged || !map_consistent_;
  map_health_.update(good, bad, dt, map_t_on_, map_t_off_);
}

void
HybridLocalizer::check_map_consistency(double dt)
{
  // The map localizer must move as the odometry does (its translation is good even when its
  // rotation is not): along a corridor without features, or in an open area, a particle filter
  // slides along the direction it cannot observe while its particles stay together and the
  // scan keeps fitting. Over a window, the distance it moved and the distance the odometry moved
  // must agree.
  if (!map_.estimate) {
    return;
  }
  const rclcpp::Time stamp(map_.estimate->header.stamp);
  const auto odom = odom_at(stamp);
  if (!odom) {
    return;
  }
  const double t = stamp.seconds();
  if (slide_samples_.empty() || t > slide_samples_.back()[0]) {
    const auto & p = map_.estimate->pose.pose.position;
    slide_samples_.push_back({t, p.x, p.y, odom->getOrigin().x(), odom->getOrigin().y()});
  }
  while (slide_samples_.size() > 2 && t - slide_samples_[1][0] >= slide_window_) {
    slide_samples_.pop_front();
  }
  const auto & a = slide_samples_.front();
  const auto & b = slide_samples_.back();
  const double d_map = std::hypot(b[1] - a[1], b[2] - a[2]);
  const double d_odom = std::hypot(b[3] - a[3], b[4] - a[4]);
  bool inconsistent = false;
  slide_ratio_ = std::numeric_limits<double>::quiet_NaN();
  if (b[0] - a[0] >= 0.5 * slide_window_ && d_odom >= slide_min_distance_) {
    slide_ratio_ = d_map / d_odom;
    inconsistent = std::abs(slide_ratio_ - 1.0) > slide_tolerance_;
  }
  slide_bad_time_ = inconsistent ? slide_bad_time_ + dt : 0.0;
  if (slide_bad_time_ >= slide_time_off_) {
    map_consistent_ = false;
  } else if (!inconsistent) {
    map_consistent_ = true;
  }
}

std::optional<double>
HybridLocalizer::imu_yaw(const NavState & nav_state)
{
  if (!nav_state.has("imu")) {
    return std::nullopt;
  }
  const auto imu = nav_state.get_safe<IMUPerception>("imu");
  tf2::Quaternion q(
    imu.data.orientation.x, imu.data.orientation.y, imu.data.orientation.z,
    imu.data.orientation.w);
  if (q.length2() < 1e-12) {
    return std::nullopt;
  }
  return yaw_of(q.normalized());
}

void
HybridLocalizer::dead_reckoning(
  const NavState & nav_state, std::optional<Pose2D> & target, double rollback)
{
  // The wheels' translation and the IMU's turns (this skid-steer robot's wheels turn far more
  // than it does): better than keeping map -> odom still, which would trust the wheels' turns
  const auto odom = odom_at(get_node()->now());
  if (!odom || !target) {
    return;
  }
  const auto yaw = imu_yaw(nav_state);
  if (!dr_robot_ || !dr_odom_) {
    // Start from our pose before the source started to degrade (it took rollback s to tell),
    // and propagate from there
    dr_robot_ = robot_of(*target, *odom);
    dr_odom_ = odom;
    dr_imu_yaw_ = yaw;
    const double t0 = get_node()->now().seconds() - rollback;
    for (auto it = history_.rbegin(); it != history_.rend(); ++it) {
      if (it->t <= t0) {
        dr_robot_ = it->robot;
        dr_odom_ = it->odom;
        dr_imu_yaw_ = it->imu_yaw;
        break;
      }
    }
  }
  const tf2::Transform delta = dr_odom_->inverseTimes(*odom);
  double dyaw = yaw_of(delta.getRotation());
  if (yaw && dr_imu_yaw_) {
    dyaw = wrap(*yaw - *dr_imu_yaw_);
  }
  const double dx = delta.getOrigin().x(), dy = delta.getOrigin().y();
  const double mid = dr_robot_->z() + 0.5 * dyaw;
  dr_robot_->x() += std::cos(mid) * dx - std::sin(mid) * dy;
  dr_robot_->y() += std::sin(mid) * dx + std::cos(mid) * dy;
  dr_robot_->z() = wrap(dr_robot_->z() + dyaw);

  Eigen::Matrix3d cov = target->cov;
  const double d = std::hypot(dx, dy);
  cov(0, 0) += std::pow(0.02 * d, 2);
  cov(1, 1) += std::pow(0.02 * d, 2);
  cov(2, 2) += std::pow(0.05 * dyaw, 2);
  target = correction_from(*dr_robot_, *odom, cov);
  dr_odom_ = odom;
  dr_imu_yaw_ = yaw;
}

void
HybridLocalizer::update_target(const NavState & nav_state, double dt)
{
  const bool use_map = map_health_.on && corr_map_.has_value();
  const bool use_gnss = gnss_health_.on && corr_gnss_.has_value();

  // Fail fast, trust slowly: a source that went bad leaves at once (the transition controller
  // smooths the output), one that became healthy enters within blend_time
  double target_weight = weight_;
  if (use_map && use_gnss) {
    const double var_map = std::max(std::pow(position_sigma(corr_map_->cov), 2), 0.05 * 0.05);
    const double var_gnss = std::max(
      {std::pow(position_sigma(corr_gnss_->cov), 2),
        std::isfinite(gnss_sigma_) ? 0.25 * gnss_sigma_ * gnss_sigma_ : 0.0, 0.3 * 0.3});
    target_weight = var_map / (var_map + var_gnss);
  } else if (use_map) {
    weight_ = target_weight = 0.0;
  } else if (use_gnss) {
    target_weight = 1.0;
    if (!corr_map_) {
      weight_ = 1.0;
    }
  }
  const double step = blend_time_ > 0.0 ? dt / blend_time_ : 1.0;
  weight_ += std::clamp(target_weight - weight_, -step, step);
  weight_ = std::clamp(weight_, 0.0, 1.0);

  std::lock_guard<std::mutex> lock(target_mutex_);
  if (!use_map && !use_gnss) {
    // Neither is healthy. In order: the map localizer if it is merely uncertain (not sliding,
    // its scan still fits), dead reckoning for a while, the GNSS if its fixes are not hopeless,
    // dead reckoning.
    // Merely uncertain, not diverged: it also agrees with where we think we are
    bool near_us = !target_;
    const auto odom_now = odom_at(get_node()->now());
    if (corr_map_ && target_ && odom_now) {
      near_us = (robot_of(*corr_map_, *odom_now) - robot_of(*target_,
          *odom_now)).head<2>().norm() <=
        map_fallback_sigma_ + 1.0;
    }
    const bool map_plausible = corr_map_ && std::isfinite(map_sigma_) &&
      map_sigma_ <= map_fallback_sigma_ && map_consistent_ && std::isfinite(score_map_) &&
      score_map_ >= map_score_min_ && near_us;
    const bool gnss_usable = corr_gnss_ && std::isfinite(gnss_sigma_) &&
      gnss_sigma_ < gnss_sigma_bad_ && (get_node()->now() - last_fix_stamp_).seconds() <
      gnss_max_age_ && std::count(nis_results_.begin(), nis_results_.end(), false) <=
      gnss_nis_max_fails_;
    if (map_plausible) {
      target_ = corr_map_;
      weight_ = 0.0;
      mode_ = 5;
      dr_robot_.reset();
      dr_time_ = 0.0;
      return;
    }
    if (target_ && (dr_time_ < dr_max_time_ || !gnss_usable)) {
      // The map (or the GNSS) degraded for its time_off before being declared unhealthy
      // (a sliding map localizer, for part of the window before that)
      const double rollback = std::max(map_health_.bad_time, gnss_health_.bad_time) + 1.0 +
        (map_consistent_ ? 0.0 : 0.5 * slide_window_);
      dead_reckoning(nav_state, target_, rollback);
      dr_time_ += dt;
      mode_ = 4;
      return;
    }
    if (gnss_usable) {
      target_ = corr_gnss_;
      weight_ = 1.0;
      mode_ = 6;
      dr_robot_.reset();
      return;
    }
    // Before any output, start from what we have
    mode_ = 0;
    if (!target_) {
      if (last_known_) {
        nav_msgs::msg::Odometry odom;
        odom.header = last_known_->header;
        odom.pose = last_known_->pose;
        target_ = correction_of(odom);
      } else if (corr_map_) {
        target_ = corr_map_;  // the map localizer's initial pose
      }
    }
    return;
  }
  dr_robot_.reset();
  dr_time_ = 0.0;
  if (use_map && use_gnss) {
    const double w = weight_;
    Pose2D t;
    t.x = (1.0 - w) * corr_map_->x + w * corr_gnss_->x;
    t.y = (1.0 - w) * corr_map_->y + w * corr_gnss_->y;
    t.yaw = wrap(corr_map_->yaw + w * wrap(corr_gnss_->yaw - corr_map_->yaw));
    t.cov = (1.0 - w) * (1.0 - w) * corr_map_->cov + w * w * corr_gnss_->cov;
    target_ = t;
    mode_ = 3;
  } else if (use_map) {
    target_ = corr_map_;
    mode_ = 1;
  } else {
    target_ = corr_gnss_;
    mode_ = 2;
  }
}

void
HybridLocalizer::reseed_children(const rclcpp::Time & now)
{
  // GNSS filter <- map: while the GNSS is unusable (indoors) its fixes would drag the filter
  // away, and its heading drifts. Kept at the map estimate (in the GNSS frame), it takes over
  // from the right pose and heading as soon as the fixes are good again.
  const bool gnss_unusable = !std::isfinite(gnss_sigma_) || gnss_sigma_ >= gnss_sigma_bad_ ||
    (now - last_fix_stamp_).seconds() > gnss_max_age_;
  if (seed_gnss_period_ > 0.0 && map_health_.on && map_consistent_ && map_.estimate &&
    gnss_unusable && std::isfinite(score_map_) && score_map_ >= seed_gnss_score_min_ &&
    map_sigma_ <= seed_gnss_map_sigma_max_ &&
    (now - last_seed_gnss_).seconds() >= seed_gnss_period_)
  {
    geometry_msgs::msg::PoseWithCovarianceStamped msg;
    msg.header = map_.estimate->header;
    msg.pose = map_.estimate->pose;
    const auto & q = msg.pose.pose.orientation;
    const double yaw = wrap(yaw_of(tf2::Quaternion(q.x, q.y, q.z, q.w)) + bias_.z());
    // Map estimate -> GNSS estimate: the learned offset
    msg.pose.pose.position.x += bias_.x();
    msg.pose.pose.position.y += bias_.y();
    msg.pose.pose.position.z = 0.0;
    tf2::Quaternion qy;
    qy.setRPY(0.0, 0.0, yaw);
    msg.pose.pose.orientation = tf2::toMsg(qy);
    // Not too confident: if the map estimate was wrong after all, fair fixes pull it back
    msg.pose.covariance[0] = std::max(msg.pose.covariance[0], seed_gnss_sigma_ * seed_gnss_sigma_);
    msg.pose.covariance[7] = std::max(msg.pose.covariance[7], seed_gnss_sigma_ * seed_gnss_sigma_);
    msg.pose.covariance[35] = std::max(msg.pose.covariance[35], 0.05 * 0.05);
    if (gnss_.reset) {
      gnss_.reset(msg);
    }
    last_seed_gnss_ = now;
  }

  // Map localizer <- GNSS: it diverged outdoors while the GNSS is healthy
  if (map_lost_time_ >= reloc_map_after_ && corr_gnss_ && corr_map_ && gnss_.estimate &&
    (now - last_reloc_map_).seconds() >= reloc_map_period_ &&
    std::hypot(corr_gnss_->x - corr_map_->x, corr_gnss_->y - corr_map_->y) >= reloc_map_min_dist_)
  {
    const auto odom = odom_at(now);
    if (!odom) {
      return;
    }
    const Eigen::Vector3d robot = robot_of(*corr_gnss_, *odom);
    const double x = robot.x(), y = robot.y(), yaw = robot.z();

    geometry_msgs::msg::PoseWithCovarianceStamped msg;
    msg.header.stamp = now;
    msg.header.frame_id = RTTFBuffer::getInstance()->get_tf_info().map_frame;
    msg.pose.pose.position.x = x;
    msg.pose.pose.position.y = y;
    msg.pose.pose.position.z = out_z_.load();  // on the level the robot is on
    tf2::Quaternion q;
    q.setRPY(0.0, 0.0, yaw);
    msg.pose.pose.orientation = tf2::toMsg(q);
    const double var = std::pow(position_sigma(corr_gnss_->cov), 2) + 0.3 * 0.3;
    msg.pose.covariance[0] = msg.pose.covariance[7] = var;
    msg.pose.covariance[35] = std::max(corr_gnss_->cov(2, 2), 0.05 * 0.05);
    if (map_.reset) {
      map_.reset(msg);
    }
    last_reloc_map_ = now;
    RCLCPP_WARN(
      get_node()->get_logger(), "HybridLocalizer: map localizer relocalized from the GNSS at "
      "(%.2f, %.2f, %.2f)", x, y, yaw);
  }
}

void
HybridLocalizer::update(NavState & nav_state)
{
  const auto now = get_node()->now();
  const double dt = last_update_.nanoseconds() ?
    std::clamp((now - last_update_).seconds(), 0.0, 1.0) : 0.0;
  last_update_ = now;

  for (auto * child : {&map_, &gnss_}) {
    forward_inputs(nav_state, *child->state);
    child->plugin->internal_update(*child->state);
    read_estimate(*child);
  }

  corr_map_ = map_.estimate ? correction_of(*map_.estimate) : std::nullopt;
  if (map_.estimate) {
    map_z_ = map_.estimate->pose.pose.position.z;
  }
  const std::optional<Pose2D> gnss_raw =
    gnss_.estimate ? correction_of(*gnss_.estimate) : std::nullopt;
  const auto odom_now = odom_at(now);
  corr_gnss_.reset();
  if (gnss_raw && odom_now) {
    // GNSS estimate -> map estimate: the learned offset removed
    corr_gnss_ = correction_from(robot_of(*gnss_raw, *odom_now) - bias_, *odom_now, gnss_raw->cov);
  }

  assess_gnss(nav_state, dt);
  assess_map(nav_state, dt);

  // GNSS frame - map frame, learned while the map is healthy and the fixes are good. The fixes'
  // own test is not required: with an unknown bias it would never pass.
  if (estimate_bias_ && map_health_.on && corr_map_ && gnss_raw && std::isfinite(gnss_sigma_) &&
    gnss_sigma_ <= gnss_sigma_good_ && (now - last_fix_stamp_).seconds() < gnss_max_age_ &&
    std::isfinite(gnss_estimate_sigma_) && gnss_estimate_sigma_ <= gnss_estimate_sigma_max_ &&
    dt > 0.0)
  {
    // The robot's position under both corrections gives the offset at the robot (the corrections
    // themselves differ also by the rotation about the odometry's origin)
    if (odom_now) {
      Eigen::Vector3d offset = robot_of(*gnss_raw, *odom_now) - robot_of(*corr_map_, *odom_now);
      offset.z() = wrap(offset.z());
      if ((offset.head<2>() - bias_.head<2>()).norm() < 3.0 * gnss_sigma_ + 2.0) {
        const double a = std::min(1.0, dt / bias_time_constant_);
        bias_.x() += a * (offset.x() - bias_.x());
        bias_.y() += a * (offset.y() - bias_.y());
        bias_.z() = wrap(bias_.z() + a * wrap(offset.z() - bias_.z()));
        if (bias_.head<2>().norm() > bias_max_) {
          bias_.head<2>() *= bias_max_ / bias_.head<2>().norm();
        }
      }
    }
  }

  map_lost_time_ = (!map_health_.on && gnss_health_.on) ? map_lost_time_ + dt : 0.0;

  map_ok_rt_ = map_health_.on && map_consistent_;
  update_target(nav_state, dt);
  {
    std::optional<Pose2D> target;
    {
      std::lock_guard<std::mutex> lock(target_mutex_);
      target = target_;
    }
    if (target && odom_now && mode_ != 4) {
      history_.push_back({now.seconds(), robot_of(*target, *odom_now), *odom_now,
          imu_yaw(nav_state)});
    }
    while (!history_.empty() && now.seconds() - history_.front().t > history_length_) {
      history_.pop_front();
    }
  }
  reseed_children(now);
  publish_status(now);

  // Diagnostic for the recovery system
  diagnostic_msgs::msg::DiagnosticStatus status;
  status.name = "localizer." + get_plugin_name();
  status.hardware_id = "localizer.hybrid";
  static const char * kModes[] = {
    "no estimate", "map", "gnss", "map+gnss", "dead reckoning", "map (degraded)",
    "gnss (degraded)"};
  status.message = std::string("source: ") + kModes[mode_];
  status.level = mode_ == 0 || mode_ >= 4 ? diagnostic_msgs::msg::DiagnosticStatus::WARN :
    diagnostic_msgs::msg::DiagnosticStatus::OK;
  if (mode_ == 4 && dr_time_ > dr_max_time_) {
    // No usable source for too long: the recovery system holds the mission and mitigates
    status.level = diagnostic_msgs::msg::DiagnosticStatus::ERROR;
    status.message += " for " + std::to_string(static_cast<int>(dr_time_)) +
      " s: no usable localization source";
  }
  const std::string key = "diagnostics.localizer." + get_plugin_name();
  nav_state.set(key, status);
  nav_state.add_to_group("diagnostics", key);
  nav_state.set("localizer.hybrid.mode", mode_);
  nav_state.set("localizer.hybrid.gnss_weight", weight_);
}

void
HybridLocalizer::update_rt(NavState & nav_state)
{
  for (auto * child : {&map_, &gnss_}) {
    forward_inputs(nav_state, *child->state);
    child->plugin->internal_update_rt(*child->state, true);
  }

  // Transition controller: the published correction follows the target with a first-order
  // response of time constant tau, at bounded linear and angular speeds of the robot pose
  std::optional<Pose2D> target;
  {
    std::lock_guard<std::mutex> lock(target_mutex_);
    target = target_;
  }
  const auto tf_info = RTTFBuffer::getInstance()->get_tf_info();
  geometry_msgs::msg::TransformStamped odom_msg;
  try {
    odom_msg = RTTFBuffer::getInstance()->lookupTransform(
      tf_info.odom_frame, tf_info.robot_footprint_frame, tf2::TimePointZero,
      tf2::durationFromSec(0.0));
  } catch (const tf2::TransformException &) {
    return;
  }
  if (!target) {
    return;
  }
  tf2::Transform odom;
  tf2::fromMsg(odom_msg.transform, odom);
  const rclcpp::Time stamp(odom_msg.header.stamp);

  const auto now = get_node()->now();
  const double dt = last_rt_.nanoseconds() ? std::clamp((now - last_rt_).seconds(), 0.0, 0.5) : 0.0;
  last_rt_ = now;

  Eigen::Vector3d robot = robot_of(*target, odom);
  if (!output_) {
    output_ = target;
    last_residual_ = 0.0;
  } else {
    const Eigen::Vector3d current = robot_of(*output_, odom);
    Eigen::Vector3d e = robot - current;
    e.z() = wrap(e.z());
    const double alpha = transition_tau_ > 0.0 ? std::min(1.0, dt / transition_tau_) : 1.0;
    Eigen::Vector3d step = alpha * e;
    // The bound grows with the error: smooth for the usual corrections, but a large one (a lost
    // localizer recovered) is not dragged at walking pace
    const double lin = step.head<2>().norm();
    const double max_lin = (max_linear_speed_ + relative_speed_ * e.head<2>().norm()) * dt;
    const double max_ang = (max_angular_speed_ + relative_speed_ * std::abs(e.z())) * dt;
    if (lin > max_lin) {
      step.head<2>() *= max_lin / lin;
    }
    step.z() = std::clamp(step.z(), -max_ang, max_ang);
    robot = current + step;
    robot.z() = wrap(robot.z());
    last_residual_ = (e - step).head<2>().norm();

    Eigen::Matrix3d cov = target->cov;
    cov(0, 0) += last_residual_ * last_residual_;
    cov(1, 1) += last_residual_ * last_residual_;
    output_ = correction_from(robot, odom, cov);
  }

  // Height: on the NavMap surface under the robot, followed from the last one; re-anchored to the
  // map localizer's height while it is healthy and there is a surface there (after a new initial
  // pose the NavMap AMCL may stand at z = 0 with no surface under it)
  if (!output_ || !std::isfinite(out_z_.load())) {
    out_z_ = std::isfinite(map_z_.load()) ? map_z_.load() : 0.0;
  }
  if (nav_state.has("map.navmap")) {
    try {
      const auto & navmap = nav_state.get<::navmap::NavMap>("map.navmap");
      std::size_t sidx;
      ::navmap::NavCelId cid;
      Eigen::Vector3f bary, hit;
      ::navmap::NavMap::LocateOpts opts;
      opts.height_eps = 0.5f;
      std::optional<std::pair<float, std::pair<::navmap::NavCelId, std::size_t>>> follow, anchor;
      if (out_cid_) {
        opts.hint_cid = *out_cid_;
        opts.hint_surface = out_surface_;
      }
      if (navmap.locate_navcel(
          Eigen::Vector3f(robot.x(), robot.y(), out_z_.load()), sidx, cid, bary, &hit, opts))
      {
        follow = {hit.z(), {cid, sidx}};
      }
      if (map_ok_rt_.load() && std::isfinite(map_z_.load())) {
        ::navmap::NavMap::LocateOpts free_opts;
        free_opts.height_eps = 0.5f;
        if (navmap.locate_navcel(
            Eigen::Vector3f(robot.x(), robot.y(), map_z_.load()), sidx, cid, bary, &hit,
            free_opts))
        {
          anchor = {hit.z(), {cid, sidx}};
        }
      }
      const auto & chosen = (anchor && (!follow || std::abs(anchor->first - follow->first) > 0.5)) ?
        anchor : follow;
      if (chosen) {
        out_z_ = chosen->first;
        out_cid_ = chosen->second.first;
        out_surface_ = chosen->second.second;
      }
    } catch (const std::exception &) {
    }
  } else if (map_ok_rt_.load() && std::isfinite(map_z_.load())) {
    out_z_ = map_z_.load();
  }
  // Roll and pitch: the IMU's (the odometry is planar)
  double roll = 0.0, pitch = 0.0;
  if (nav_state.has("imu")) {
    const auto imu = nav_state.get_safe<IMUPerception>("imu");
    tf2::Quaternion q(
      imu.data.orientation.x, imu.data.orientation.y, imu.data.orientation.z,
      imu.data.orientation.w);
    if (q.length2() > 1e-12) {
      double y;
      tf2::Matrix3x3(q.normalized()).getRPY(roll, pitch, y);
    }
  }

  tf2::Quaternion q_robot;
  q_robot.setRPY(roll, pitch, robot.z());
  const tf2::Transform map_bf(q_robot, tf2::Vector3(robot.x(), robot.y(), out_z_.load()));
  const tf2::Transform map_odom = map_bf * odom.inverse();

  geometry_msgs::msg::TransformStamped tf_msg;
  tf_msg.header.stamp = odom_msg.header.stamp;  // the hosted localizers' stamp: ours prevails
  tf_msg.header.frame_id = tf_info.map_frame;
  tf_msg.child_frame_id = tf_info.odom_frame;
  tf_msg.transform = tf2::toMsg(map_odom);
  RTTFBuffer::getInstance()->setTransform(tf_msg, "easynav", false);
  tf_broadcaster_->sendTransform(tf_msg);

  nav_msgs::msg::Odometry pose;
  pose.header.stamp = odom_msg.header.stamp;
  pose.header.frame_id = tf_info.map_frame;
  pose.child_frame_id = tf_info.robot_footprint_frame;
  tf2::toMsg(map_bf, pose.pose.pose);
  const auto & cov = output_->cov;
  const int idx[3] = {0, 1, 5};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      pose.pose.covariance[6 * idx[r] + idx[c]] = cov(r, c);
    }
  }
  pose.pose.covariance[14] = 0.01;
  pose.pose.covariance[21] = pose.pose.covariance[28] = 0.001;
  if (last_odom_ && dt > 0.0 && (stamp - last_odom_stamp_).seconds() > 0.0) {
    const tf2::Transform delta = last_odom_->inverseTimes(odom);
    const double odt = (stamp - last_odom_stamp_).seconds();
    pose.twist.twist.linear.x = delta.getOrigin().x() / odt;
    pose.twist.twist.linear.y = delta.getOrigin().y() / odt;
    pose.twist.twist.angular.z = yaw_of(delta.getRotation()) / odt;
  }
  last_odom_ = odom;
  last_odom_stamp_ = stamp;
  nav_state.set("robot_pose", pose);

  if (pose_pub_->get_subscription_count() > 0) {
    geometry_msgs::msg::PoseWithCovarianceStamped msg;
    msg.header = pose.header;
    msg.pose = pose.pose;
    pose_pub_->publish(msg);
  }
}

void
HybridLocalizer::publish_status(const rclcpp::Time & now)
{
  for (auto * child : {&map_, &gnss_}) {
    if (child->estimate && child->pose_pub->get_subscription_count() > 0) {
      geometry_msgs::msg::PoseWithCovarianceStamped msg;
      msg.header = child->estimate->header;
      msg.pose = child->estimate->pose;
      child->pose_pub->publish(msg);
    }
  }
  if (status_pub_->get_subscription_count() == 0) {
    return;
  }
  std_msgs::msg::Float64MultiArray msg;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  msg.data = {
    now.seconds(), static_cast<double>(mode_), weight_,
    map_health_.on ? 1.0 : 0.0, gnss_health_.on ? 1.0 : 0.0,
    gnss_sigma_, gnss_nis_, gnss_estimate_sigma_,
    map_sigma_, score_map_, score_gnss_,
    bias_.x(), bias_.y(), bias_.z(), last_residual_,
    corr_map_ ? corr_map_->x : nan, corr_map_ ? corr_map_->y : nan,
    corr_map_ ? corr_map_->yaw : nan,
    corr_gnss_ ? corr_gnss_->x : nan, corr_gnss_ ? corr_gnss_->y : nan,
    corr_gnss_ ? corr_gnss_->yaw : nan, out_z_.load(), slide_ratio_,
    map_consistent_ ? 1.0 : 0.0, dr_time_};
  status_pub_->publish(msg);
}

}  // namespace easynav

#include "pluginlib/class_list_macros.hpp"
PLUGINLIB_EXPORT_CLASS(easynav::HybridLocalizer, easynav::LocalizerMethodBase)
