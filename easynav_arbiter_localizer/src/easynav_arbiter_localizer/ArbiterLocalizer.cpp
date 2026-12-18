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
/// \brief Implementation of ArbiterLocalizer.

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <GeographicLib/UTMUPS.hpp>

#include "bonxai/probabilistic_map.hpp"
#include "diagnostic_msgs/msg/diagnostic_status.hpp"
#include "diagnostic_msgs/msg/key_value.hpp"
#include "navmap_core/NavMap.hpp"
#include "pluginlib/class_loader.hpp"
#include "sensor_msgs/msg/nav_sat_fix.hpp"
#include "sensor_msgs/msg/nav_sat_status.hpp"
#include "tf2/LinearMath/Matrix3x3.hpp"
#include "tf2/LinearMath/Quaternion.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

#include "easynav_common/Parameters.hpp"
#include "easynav_common/RTTFBuffer.hpp"
#include "easynav_sensors/types/GNSSPerception.hpp"
#include "easynav_sensors/types/IMUPerception.hpp"
#include "easynav_sensors/types/PointPerception.hpp"

#include "easynav_arbiter_localizer/ArbiterLocalizer.hpp"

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

/// Pluginlib loader of the hosted localizers. Never destroyed: the plugin libraries register
/// NavState printers whose code must stay loaded (see PluginSwitcher::keep_libraries_loaded()).
pluginlib::ClassLoader<LocalizerMethodBase> & localizer_loader()
{
  static auto * loader = new pluginlib::ClassLoader<LocalizerMethodBase>(
    "easynav_core", "easynav::LocalizerMethodBase");
  return *loader;
}

}  // namespace
ArbiterLocalizer::~ArbiterLocalizer()
{
  for (auto & f : feeds_) {
    f.plugin.reset();
    f.sub.reset();
  }
}

void
ArbiterLocalizer::on_initialize()
{
  auto node = get_node();
  const std::string & name = get_plugin_name();
  auto param = [&](const std::string & key, auto & value) {
      easynav::declare_parameter_if_absent(*node, name + "." + key, value);
      node->get_parameter(name + "." + key, value);
    };

  arbiter::Params p;
  param("odometry.long_var", p.odom_long_var);
  param("odometry.lat_var", p.odom_lat_var);
  param("odometry.rotation_var", p.odom_rotation_var);
  param("odometry.heading_drift_var", p.heading_drift_var);
  param("odometry.gyro_bias_sigma", p.gyro_bias_sigma);
  param("odometry.gyro_bias_walk", p.gyro_bias_walk);
  param("odometry.scale_sigma", p.odom_scale_sigma);
  param("odometry.scale_walk", p.odom_scale_walk);
  param("offset_drift", p.offset_drift);
  param("increments.floor", p.increment_floor);
  param("increments.alpha", p.increment_alpha);
  param("increments.max_gap", p.increment_max_gap);
  param("gate2", p.gate2);
  param("gate3", p.gate3);
  param("reanchor_strikes", p.reanchor_strikes);
  param("alternatives.quality_as_probability", p.quality_as_probability);
  param("alternatives.increment_floor_from_odometry", p.increment_floor_from_odometry);
  param("alternatives.correlation_from_innovations", p.correlation_from_innovations);
  param("alternatives.covariance_intersection", p.covariance_intersection);
  param("alternatives.three_cornered_hat", p.three_cornered_hat);
  param("reanchor_veto", p.reanchor_veto);
  param("reanchor_veto_time", p.reanchor_veto_time);
  param("seed.lost_time", p.lost_time);
  param("seed.rejected_time", p.rejected_time);
  param("seed.period", p.seed_period);
  param("initial_pose.sigma", initial_sigma_);
  param("initial_pose.yaw_sigma", initial_yaw_sigma_);
  param("dead_reckoning_max_time", dr_max_time_);
  param("transition.tau", transition_tau_);
  param("transition.max_linear_speed", max_linear_speed_);
  param("transition.max_angular_speed", max_angular_speed_);
  param("transition.relative_speed", relative_speed_);
  std::string heading = "imu";
  param("heading", heading);
  imu_heading_ = heading == "imu";

  std::vector<std::string> names {"amcl", "gnss"};
  param("sources", names);
  std::vector<arbiter::SourceConfig> cfg;
  feeds_.resize(names.size());
  double lat0 = std::numeric_limits<double>::quiet_NaN();
  double lon0 = std::numeric_limits<double>::quiet_NaN();
  for (std::size_t k = 0; k < names.size(); ++k) {
    const std::string & s = names[k];
    arbiter::SourceConfig c;
    c.name = s;
    std::string input = "topic", plugin, topic = "/" + s, message = "odometry";
    std::vector<double> lever {0.0, 0.0};
    param(s + ".input", input);
    param(s + ".plugin", plugin);
    param(s + ".group", feeds_[k].group);
    param(s + ".topic", topic);
    param(s + ".message", message);
    param(s + ".max_age", feeds_[k].max_age);
    param(s + ".has_yaw", c.has_yaw);
    param(s + ".lever", lever);
    param(s + ".offset_sigma", c.offset_sigma);
    param(s + ".correlation_time", c.correlation_time);
    param(s + ".min_sigma", c.min_sigma);
    param(s + ".min_yaw_sigma", c.min_yaw_sigma);
    param(s + ".min_quality", c.min_quality);
    param(s + ".good_quality", c.good_quality);
    param(s + ".full_quality", c.full_quality);
    param(s + ".unexplained_pull", c.unexplained_pull);
    c.teaches_scale = input != "navstate";
    param(s + ".teaches_scale", c.teaches_scale);
    if (lever.size() >= 2) {
      c.lever = {lever[0], lever[1]};
    }
    auto & f = feeds_[k];
    if (input == "algorithm") {
      f.input = Input::kAlgorithm;
      f.state = std::make_shared<NavState>();
      f.plugin = localizer_loader().createSharedInstance(plugin);
      f.plugin->initialize(node, s);
      c.takes_resets = true;
    } else if (input == "navstate") {
      f.input = Input::kNavState;
      c.has_yaw = false;
      param(s + ".latitude_origin", lat0);
      param(s + ".longitude_origin", lon0);
    } else {
      f.input = Input::kTopic;
      auto store = [this, k](const nav_msgs::msg::Odometry & m) {
          std::lock_guard<std::mutex> lock(feed_mutex_);
          feeds_[k].latest = m;
        };
      if (message == "pose") {
        f.sub = node->create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
          topic, rclcpp::SensorDataQoS().keep_last(50),
          [store](geometry_msgs::msg::PoseWithCovarianceStamped::ConstSharedPtr m) {
            nav_msgs::msg::Odometry o;
            o.header = m->header;
            o.pose = m->pose;
            store(o);
          });
      } else {
        f.sub = node->create_subscription<nav_msgs::msg::Odometry>(
          topic, rclcpp::SensorDataQoS().keep_last(50),
          [store](nav_msgs::msg::Odometry::ConstSharedPtr m) {store(*m);});
      }
    }
    cfg.push_back(c);
  }
  // The GNSS frame: the map frame is UTM-aligned with its origin at these coordinates (a source's
  // latitude_origin / longitude_origin, else fusion.latitude_origin / longitude_origin)
  const auto & overrides = node->get_node_parameters_interface()->get_parameter_overrides();
  auto override_of = [&](const std::string & key) {
      const auto it = overrides.find(key);
      return (it != overrides.end() &&
             it->second.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE) ?
             it->second.get<double>() : std::numeric_limits<double>::quiet_NaN();
    };
  if (!std::isfinite(lat0) || !std::isfinite(lon0)) {
    lat0 = override_of("fusion.latitude_origin");
    lon0 = override_of("fusion.longitude_origin");
  }
  if (std::isfinite(lat0) && std::isfinite(lon0)) {
    bool northp;
    GeographicLib::UTMUPS::Forward(lat0, lon0, utm_zone_, northp, utm_origin_x_, utm_origin_y_);
  }

  // A starting pose: initial_pose.x / y / yaw, else the first hosted localizer's
  // (<source>.initial_pose.*), else the first estimate of a source with heading
  {
    std::vector<std::string> from {name};
    for (std::size_t k = 0; k < names.size(); ++k) {
      if (feeds_[k].input == Input::kAlgorithm) {
        from.push_back(names[k]);
      }
    }
    const char * keys[3] = {"x", "y", "yaw"};
    for (std::size_t i = 0; i < from.size() && !initial_pose_; ++i) {
      Eigen::Vector3d ip;
      for (int j = 0; j < 3; ++j) {
        ip(j) = override_of(from[i] + ".initial_pose." + keys[j]);
      }
      if (ip.allFinite()) {
        initial_pose_ = ip;
      }
    }
  }
  core_ = arbiter::ArbiterCore(p, cfg);
  reports_.resize(cfg.size());

  tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*node);
  std::string prefix = node->get_node_base_interface()->get_fully_qualified_name() +
    std::string("/") + name;
  std::replace(prefix.begin(), prefix.end(), '.', '/');
  pose_pub_ = node->create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(
    prefix + "/pose", 10);
  status_pub_ = node->create_publisher<std_msgs::msg::Float64MultiArray>(prefix + "/status", 10);
  std::string list;
  for (std::size_t k = 0; k < feeds_.size(); ++k) {
    feeds_[k].pub = node->create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(
      prefix + "/sources/" + cfg[k].name, 10);
    list += (k ? ", " : "") + cfg[k].name + (cfg[k].offset_sigma > 0.0 ? " (with offset)" : "");
  }
  RCLCPP_INFO(
    node->get_logger(), "ArbiterLocalizer [%s]: sources %s; GNSS origin (%.7f, %.7f); heading "
    "from %s", name.c_str(), list.c_str(), lat0, lon0, imu_heading_ ? "the IMU" : "the odometry");
}

void
ArbiterLocalizer::on_last_known_pose(const geometry_msgs::msg::PoseWithCovarianceStamped & pose)
{
  nav_msgs::msg::Odometry odom;
  odom.header = pose.header;
  odom.pose = pose.pose;
  for (auto & f : feeds_) {
    if (f.state) {
      f.state->set("robot_pose", odom);
    }
  }
  last_known_ = pose;
}
void
ArbiterLocalizer::forward_inputs(const NavState & from, NavState & to) const
{
  try {
    const auto clouds = from.get_no_group<PointPerception>();
    for (std::size_t i = 0; i < clouds.size(); ++i) {
      to.set("points." + std::to_string(i), clouds[i]);
    }
    if (from.has("imu")) {
      to.set("imu", from.get_ptr<IMUPerception>("imu"));
    }
    if (from.has("map.navmap")) {
      to.set("map.navmap", from.get_ptr<::navmap::NavMap>("map.navmap"));
    }
    if (from.has("map.bonxai")) {
      to.set("map.bonxai", from.get_ptr<Bonxai::ProbabilisticMap>("map.bonxai"));
    }
    if (from.has_group("gnss")) {
      for (const auto & key : from.get_group_keys("gnss")) {
        if (from.has(key)) {
          to.set(key, from.get_ptr<GNSSPerception>(key));
          to.add_to_group("gnss", key);
        }
      }
    }
  } catch (const std::exception & e) {
    RCLCPP_WARN_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 5000,
      "ArbiterLocalizer: unable to forward the inputs: %s", e.what());
  }
}

std::optional<tf2::Transform>
ArbiterLocalizer::odom_at(const rclcpp::Time & stamp) const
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
ArbiterLocalizer::robot_of(const Pose2D & correction, const tf2::Transform & odom)
{
  const double c = std::cos(correction.yaw), s = std::sin(correction.yaw);
  const double ox = odom.getOrigin().x(), oy = odom.getOrigin().y();
  return Eigen::Vector3d(
    correction.x + c * ox - s * oy, correction.y + s * ox + c * oy,
    wrap(correction.yaw + yaw_of(odom.getRotation())));
}

ArbiterLocalizer::Pose2D
ArbiterLocalizer::correction_from(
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

std::optional<Eigen::Vector3d>
ArbiterLocalizer::to_now(
  const Eigen::Vector3d & pose, const rclcpp::Time & stamp, const tf2::Transform & odom_now) const
{
  const auto then = odom_at(stamp);
  if (!then) {
    return std::nullopt;
  }
  const tf2::Transform d = then->inverseTimes(odom_now);
  const double c = std::cos(pose.z()), s = std::sin(pose.z());
  return Eigen::Vector3d(
    pose.x() + c * d.getOrigin().x() - s * d.getOrigin().y(),
    pose.y() + s * d.getOrigin().x() + c * d.getOrigin().y(),
    wrap(pose.z() + yaw_of(d.getRotation())));
}

std::optional<arbiter::Measurement>
ArbiterLocalizer::from_odometry(
  std::size_t k, const nav_msgs::msg::Odometry & m, const tf2::Transform & odom_now,
  bool only_new)
{
  auto & f = feeds_[k];
  const auto & p = m.pose.pose;
  const rclcpp::Time stamp(m.header.stamp, RCL_ROS_TIME);
  if (!std::isfinite(p.position.x) || !std::isfinite(p.position.y) || stamp.nanoseconds() == 0 ||
    (get_node()->now() - stamp).seconds() > f.max_age || (only_new && stamp <= f.last_stamp))
  {
    return std::nullopt;
  }
  const bool has_yaw = core_.config(k).has_yaw;
  const double yaw = has_yaw ? yaw_of(tf2::Quaternion(
      p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w)) : core_.pose().z();
  const auto moved = to_now(Eigen::Vector3d(p.position.x, p.position.y, yaw), stamp, odom_now);
  if (!moved) {
    return std::nullopt;
  }
  arbiter::Measurement out;
  out.pose = *moved;
  const auto & c = m.pose.covariance;
  out.cov << c[0], c[1], c[5], c[6], c[7], c[11], c[30], c[31], c[35];
  if (!has_yaw) {
    out.cov(2, 2) = 1.0;
    out.cov(0, 2) = out.cov(2, 0) = out.cov(1, 2) = out.cov(2, 1) = 0.0;
  }
  if (!out.cov.allFinite()) {
    return std::nullopt;
  }
  if (stamp > f.last_stamp) {
    f.last_stamp = stamp;
  }
  return out;
}

std::optional<arbiter::Measurement>
ArbiterLocalizer::gnss_measurement(
  std::size_t k, const NavState & nav_state, const tf2::Transform & odom_now)
{
  auto & f = feeds_[k];
  if (!nav_state.has_group(f.group)) {
    return std::nullopt;
  }
  const auto keys = nav_state.get_group_keys(f.group);
  if (keys.empty() || !nav_state.has(keys.front())) {
    return std::nullopt;
  }
  const auto fix = nav_state.get_safe<GNSSPerception>(keys.front()).data;
  const rclcpp::Time stamp(fix.header.stamp, RCL_ROS_TIME);
  if (fix.status.status < sensor_msgs::msg::NavSatStatus::STATUS_FIX ||
    !std::isfinite(fix.latitude) || !std::isfinite(fix.longitude) || stamp.nanoseconds() == 0 ||
    stamp <= f.last_stamp || (get_node()->now() - stamp).seconds() > f.max_age)
  {
    return std::nullopt;
  }
  f.last_stamp = stamp;
  double x, y;
  int zone;
  bool northp;
  GeographicLib::UTMUPS::Forward(fix.latitude, fix.longitude, zone, northp, x, y, utm_zone_);
  // The antenna moved since the fix as the robot did (the heading is the filter's)
  const auto moved = to_now(
    Eigen::Vector3d(x - utm_origin_x_, y - utm_origin_y_, core_.pose().z()), stamp, odom_now);
  if (!moved) {
    return std::nullopt;
  }
  arbiter::Measurement m;
  m.pose = *moved;
  const bool known = fix.position_covariance_type !=
    sensor_msgs::msg::NavSatFix::COVARIANCE_TYPE_UNKNOWN;
  m.cov = Eigen::Matrix3d::Identity();
  m.cov.topLeftCorner<2, 2>() << (known ? fix.position_covariance[0] : 0.0),
    (known ? fix.position_covariance[1] : 0.0), (known ? fix.position_covariance[3] : 0.0),
    (known ? fix.position_covariance[4] : 0.0);
  return m;
}

std::optional<double>
ArbiterLocalizer::imu_yaw(const NavState & nav_state) const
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
ArbiterLocalizer::collect(NavState & nav_state, const tf2::Transform & odom_now)
{
  // Every source's new measurement, moved to now with the odometry
  std::lock_guard<std::mutex> lock(feed_mutex_);
  for (std::size_t k = 0; k < feeds_.size(); ++k) {
    auto & f = feeds_[k];
    f.fresh.reset();
    if (f.input == Input::kNavState) {
      f.fresh = gnss_measurement(k, nav_state, odom_now);
      continue;
    }
    std::optional<nav_msgs::msg::Odometry> m;
    if (f.input == Input::kAlgorithm) {
      if (f.state->has("robot_pose")) {
        try {
          m = f.state->get_safe<nav_msgs::msg::Odometry>("robot_pose");
        } catch (const std::exception &) {
        }
      }
    } else {
      m = f.latest;
    }
    if (!m) {
      continue;
    }
    f.fresh = from_odometry(k, *m, odom_now, true);
    if (f.fresh && f.input == Input::kAlgorithm) {
      if (f.state->has("localizer.quality")) {
        f.fresh->quality = f.state->get<double>("localizer.quality");
      }
      f.z = m->pose.pose.position.z;
    }
  }
}

void
ArbiterLocalizer::serve_reset()
{
  const auto rq = core_.reset_request();
  if (!rq || !feeds_[rq->source].state) {
    return;
  }
  geometry_msgs::msg::PoseWithCovarianceStamped msg;
  msg.header.stamp = get_node()->now();  // a new stamp: a new request
  msg.header.frame_id = RTTFBuffer::getInstance()->get_tf_info().map_frame;
  msg.pose.pose.position.x = rq->pose.x();
  msg.pose.pose.position.y = rq->pose.y();
  msg.pose.pose.position.z = std::isfinite(out_z_.load()) ? out_z_.load() : 0.0;
  tf2::Quaternion q;
  q.setRPY(0.0, 0.0, rq->pose.z());
  msg.pose.pose.orientation = tf2::toMsg(q);
  const int idx[3] = {0, 1, 5};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      msg.pose.covariance[6 * idx[r] + idx[c]] = rq->cov(r, c);
    }
  }
  feeds_[rq->source].state->set("localizer.reset_pose", msg);
  core_.reset_done(rq->source);
  RCLCPP_WARN(
    get_node()->get_logger(), "ArbiterLocalizer: %s re-seeded at (%.2f, %.2f, %.2f), deviation "
    "%.2f m", core_.config(rq->source).name.c_str(), rq->pose.x(), rq->pose.y(), rq->pose.z(),
    std::sqrt(0.5 * (rq->cov(0, 0) + rq->cov(1, 1))));
}

void
ArbiterLocalizer::update(NavState & nav_state)
{
  const auto now = get_node()->now();
  const double t = now.seconds();

  for (auto & f : feeds_) {
    if (f.plugin) {
      forward_inputs(nav_state, *f.state);
      f.plugin->internal_update(*f.state);
    }
  }
  const auto odom_now = odom_at(now);
  if (!odom_now) {
    return;
  }
  const auto yaw = imu_yaw(nav_state);
  collect(nav_state, *odom_now);

  if (!core_.initialized()) {
    // From the last known pose, the configured one, or the first estimate with heading
    Eigen::Matrix3d c = Eigen::Vector3d(
      initial_sigma_ * initial_sigma_, initial_sigma_ * initial_sigma_,
      initial_yaw_sigma_ * initial_yaw_sigma_).asDiagonal();
    if (last_known_) {
      const auto & p = last_known_->pose.pose;
      core_.initialize(
        t, Eigen::Vector3d(p.position.x, p.position.y, yaw_of(tf2::Quaternion(
          p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w))), c);
    } else if (initial_pose_) {
      core_.initialize(t, *initial_pose_, c);
    } else {
      for (std::size_t k = 0; k < feeds_.size() && !core_.initialized(); ++k) {
        if (feeds_[k].fresh && core_.config(k).has_yaw) {
          core_.initialize(t, feeds_[k].fresh->pose, c + feeds_[k].fresh->cov);
        }
      }
    }
    last_odom_step_ = odom_now;
    last_imu_yaw_ = yaw;
    if (!core_.initialized()) {
      return;
    }
  }

  // Prediction: the odometry's translation and its (or the IMU's) turn
  if (last_odom_step_) {
    const tf2::Transform d = last_odom_step_->inverseTimes(*odom_now);
    double d_yaw = yaw_of(d.getRotation());
    if (imu_heading_ && yaw && last_imu_yaw_) {
      d_yaw = wrap(*yaw - *last_imu_yaw_);
    }
    core_.predict(t, Eigen::Vector2d(d.getOrigin().x(), d.getOrigin().y()), d_yaw);
  }
  last_odom_step_ = odom_now;
  last_imu_yaw_ = yaw;

  bool anchor_ok = false;
  for (std::size_t k = 0; k < feeds_.size(); ++k) {
    auto & r = reports_[k];
    r.fused = r.reanchored = false;
    if (!feeds_[k].fresh) {
      continue;
    }
    r = core_.update(k, *feeds_[k].fresh);
    if (r.reanchored) {
      RCLCPP_WARN(
        get_node()->get_logger(), "ArbiterLocalizer: filter re-anchored to %s",
        core_.config(k).name.c_str());
    }
  }
  // Height: from a hosted localizer while it is not lost, else followed on the NavMap
  for (std::size_t k = 0; k < feeds_.size(); ++k) {
    if (feeds_[k].state && std::isfinite(feeds_[k].z) && !core_.lost(k) && reports_[k].nis > 0.0) {
      anchor_ok = true;
      anchor_z_ = feeds_[k].z;
    }
  }
  anchor_ok_ = anchor_ok;
  serve_reset();
  {
    std::lock_guard<std::mutex> lock(target_mutex_);
    target_ = correction_from(core_.pose(), *odom_now, core_.covariance());
  }
  share(nav_state);
  publish_status(now);
}

void
ArbiterLocalizer::update_rt(NavState & nav_state)
{
  for (auto & f : feeds_) {
    if (f.plugin) {
      forward_inputs(nav_state, *f.state);
      f.plugin->internal_update_rt(*f.state, true);
    }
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
  } else {
    const Eigen::Vector3d current = robot_of(*output_, odom);
    Eigen::Vector3d e = robot - current;
    e.z() = wrap(e.z());
    const double alpha = transition_tau_ > 0.0 ? std::min(1.0, dt / transition_tau_) : 1.0;
    Eigen::Vector3d step = alpha * e;
    // The bound grows with the error: smooth for the usual corrections, but a large one (a lost
    // source recovered) is not dragged at walking pace
    const double lin = step.head<2>().norm();
    const double max_lin = (max_linear_speed_ + relative_speed_ * e.head<2>().norm()) * dt;
    const double max_ang = (max_angular_speed_ + relative_speed_ * std::abs(e.z())) * dt;
    if (lin > max_lin) {
      step.head<2>() *= max_lin / lin;
    }
    step.z() = std::clamp(step.z(), -max_ang, max_ang);
    robot = current + step;
    robot.z() = wrap(robot.z());
    const double residual = (e - step).head<2>().norm();
    Eigen::Matrix3d cov = target->cov;
    cov(0, 0) += residual * residual;
    cov(1, 1) += residual * residual;
    output_ = correction_from(robot, odom, cov);
  }

  // Height: on the NavMap surface under the robot, followed from the last one; re-anchored to the
  // anchor's height while it is in use and there is a surface there
  if (!std::isfinite(out_z_.load())) {
    out_z_ = std::isfinite(anchor_z_.load()) ? anchor_z_.load() : 0.0;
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
      if (anchor_ok_.load() && std::isfinite(anchor_z_.load())) {
        ::navmap::NavMap::LocateOpts free_opts;
        free_opts.height_eps = 0.5f;
        if (navmap.locate_navcel(
            Eigen::Vector3f(robot.x(), robot.y(), anchor_z_.load()), sidx, cid, bary, &hit,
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
  } else if (anchor_ok_.load() && std::isfinite(anchor_z_.load())) {
    out_z_ = anchor_z_.load();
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
  geometry_msgs::msg::TransformStamped tf_msg;
  tf_msg.header.stamp = odom_msg.header.stamp;
  tf_msg.header.frame_id = tf_info.map_frame;
  tf_msg.child_frame_id = tf_info.odom_frame;
  tf_msg.transform = tf2::toMsg(map_bf * odom.inverse());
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
ArbiterLocalizer::share(NavState & nav_state)
{
  // Each source's estimate and evaluation, and the diagnostic for the recovery system
  std::string summary;
  for (std::size_t k = 0; k < feeds_.size(); ++k) {
    const auto & c = core_.config(k);
    const auto & r = reports_[k];
    const std::string base = "localization.sources." + c.name;
    if (feeds_[k].fresh) {
      geometry_msgs::msg::PoseWithCovarianceStamped pose;
      pose.header.stamp = get_node()->now();
      pose.header.frame_id = RTTFBuffer::getInstance()->get_tf_info().map_frame;
      pose.pose.pose.position.x = feeds_[k].fresh->pose.x();
      pose.pose.pose.position.y = feeds_[k].fresh->pose.y();
      tf2::Quaternion q;
      q.setRPY(0.0, 0.0, feeds_[k].fresh->pose.z());
      pose.pose.pose.orientation = tf2::toMsg(q);
      const int idx[3] = {0, 1, 5};
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          pose.pose.covariance[6 * idx[i] + idx[j]] = feeds_[k].fresh->cov(i, j);
        }
      }
      nav_state.set(base + ".pose", pose);
      if (feeds_[k].pub->get_subscription_count() > 0) {
        feeds_[k].pub->publish(pose);
      }
      feeds_[k].quality = feeds_[k].fresh->quality;
    }
    diagnostic_msgs::msg::DiagnosticStatus st;
    st.name = base;
    st.hardware_id = "localization.source";
    const bool lost = core_.lost(k);
    st.level = lost ? diagnostic_msgs::msg::DiagnosticStatus::WARN :
      diagnostic_msgs::msg::DiagnosticStatus::OK;
    st.message = lost ? "lost" : "in use";
    auto kv = [&st](const std::string & key, double v) {
        diagnostic_msgs::msg::KeyValue e;
        e.key = key;
        e.value = std::to_string(v);
        st.values.push_back(e);
      };
    kv("quality", feeds_[k].quality);
    kv("nis", r.nis);
    kv("increment_var", r.increment_var);
    kv("covariance_ratio", r.covariance_ratio);
    kv("covariance_estimated", r.covariance_estimated ? 1.0 : 0.0);
    if (c.offset_sigma > 0.0) {
      kv("offset_x", core_.offset(k).x());
      kv("offset_y", core_.offset(k).y());
    }
    nav_state.set(base + ".status", st);
    summary += (k ? ", " : "") + c.name + " " + st.message;
  }
  diagnostic_msgs::msg::DiagnosticStatus status;
  status.name = "localizer." + get_plugin_name();
  status.hardware_id = "localizer.arbiter";
  status.message = summary;
  status.level = diagnostic_msgs::msg::DiagnosticStatus::OK;
  const double blind = core_.time_without_source();
  if (blind > 5.0) {
    status.level = diagnostic_msgs::msg::DiagnosticStatus::WARN;
    status.message += ", dead reckoning for " + std::to_string(static_cast<int>(blind)) + " s";
  }
  if (blind > dr_max_time_) {
    // No usable source for too long: the recovery system holds the mission and mitigates
    status.level = diagnostic_msgs::msg::DiagnosticStatus::ERROR;
  }
  const std::string key = "diagnostics.localizer." + get_plugin_name();
  nav_state.set(key, status);
  nav_state.add_to_group("diagnostics", key);
}

void
ArbiterLocalizer::publish_status(const rclcpp::Time & now)
{
  const auto x = core_.pose();
  const auto P = core_.covariance();
  if (pose_pub_->get_subscription_count() > 0) {
    geometry_msgs::msg::PoseWithCovarianceStamped msg;
    msg.header.stamp = now;
    msg.header.frame_id = RTTFBuffer::getInstance()->get_tf_info().map_frame;
    msg.pose.pose.position.x = x.x();
    msg.pose.pose.position.y = x.y();
    msg.pose.pose.position.z = std::isfinite(out_z_.load()) ? out_z_.load() : 0.0;
    tf2::Quaternion q;
    q.setRPY(0.0, 0.0, x.z());
    msg.pose.pose.orientation = tf2::toMsg(q);
    const int idx[3] = {0, 1, 5};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        msg.pose.covariance[6 * idx[i] + idx[j]] = P(i, j);
      }
    }
    pose_pub_->publish(msg);
  }
  if (status_pub_->get_subscription_count() == 0) {
    return;
  }
  std_msgs::msg::Float64MultiArray st;
  st.data = {now.seconds(), x.x(), x.y(), x.z(), std::sqrt(P(0, 0) + P(1, 1)), std::sqrt(P(2, 2)),
    core_.gyro_bias(), core_.time_without_source(), core_.odom_scale()};
  for (std::size_t k = 0; k < feeds_.size(); ++k) {
    const auto & r = reports_[k];
    const auto o = core_.offset(k);
    for (double v : {feeds_[k].fresh ? 1.0 : 0.0, r.fused ? 1.0 : 0.0, core_.lost(k) ? 1.0 : 0.0,
        r.reanchored ? 1.0 : 0.0, r.nis, feeds_[k].quality, r.increment_var, o.x(), o.y(),
        r.covariance_ratio})
    {
      st.data.push_back(v);
    }
  }
  status_pub_->publish(st);
}

}  // namespace easynav

#include "pluginlib/class_list_macros.hpp"
PLUGINLIB_EXPORT_CLASS(easynav::ArbiterLocalizer, easynav::LocalizerMethodBase)
