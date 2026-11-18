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
/// \brief Implementation of SourceArbiter.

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

#include "easynav_source_arbiter/SourceArbiter.hpp"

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

const char * kStatus[] = {"active", "excluded", "re-seeded"};

}  // namespace

SourceArbiter::~SourceArbiter()
{
  for (auto & f : feeds_) {
    f.plugin.reset();
    f.sub.reset();
  }
}

void
SourceArbiter::on_initialize()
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
  param("odometry.scale_sigma", p.odom_scale_sigma);
  param("odometry.scale_warmup", p.odom_scale_warmup);
  param("odometry.prior_weight", p.odom_prior_weight);
  param("initial_pose.sigma", p.initial_sigma);
  param("initial_pose.yaw_sigma", p.initial_yaw_sigma);
  param("hat.min_motion", p.min_motion);
  param("hat.window", p.window);
  param("hat.slow_window", p.slow_window);
  param("hat.min_samples", p.min_samples);
  param("hat.min_increment_sigma", p.min_increment_sigma);
  param("hat.min_increment_yaw_sigma", p.min_increment_yaw_sigma);
  param("hat.min_relative_sigma", p.min_relative_sigma);
  param("hat.min_relative_yaw_sigma", p.min_relative_yaw_sigma);
  param("health.hysteresis", p.hysteresis);
  param("bias.track_without_anchor", p.track_bias_without_anchor);
  param("supervision.slide_lag", p.slide_lag);
  param("supervision.gate2", p.gate2);
  param("supervision.gate3", p.gate3);
  param("supervision.gate2_readmit", p.gate2_readmit);
  param("supervision.gate3_readmit", p.gate3_readmit);
  param("supervision.fail_window", p.fail_window);
  param("supervision.fail_count", p.fail_count);
  param("supervision.ok_count", p.ok_count);
  param("supervision.max_gap", p.max_gap);
  param("seed.max_sigma", p.seed_max_sigma);
  param("seed.period", p.seed_period);
  param("seed.timeout", p.seed_timeout);
  param("seed.converged_sigma", p.seed_converged_sigma);
  param("seed.inflation", p.seed_inflation);
  param("kidnap.time", p.kidnap_time);
  param("kidnap.max_sigma", p.kidnap_max_sigma);
  param("kidnap.gate", p.kidnap_gate);
  param("kidnap.by_plausibility", p.kidnap_by_plausibility);
  seed_period_ = p.seed_period;
  param("fit.margin", p.fit_margin);
  param("fit.search_radius", fit_search_radius_);
  param("fit.search_step", fit_search_step_);
  param("fit.ring_radius", fit_ring_radius_);
  param("test.kidnap_at", kidnap_at_);
  param("test.kidnap_offset", kidnap_offset_);
  param("epoch.period", epoch_period_);
  param("dead_reckoning_max_time", dr_max_time_);
  param("transition.tau", transition_tau_);
  param("transition.max_linear_speed", max_linear_speed_);
  param("transition.max_angular_speed", max_angular_speed_);
  param("transition.relative_speed", relative_speed_);
  std::string heading = "odom", odom_source = "tf";
  param("heading", heading);
  param("odometry.source", odom_source);
  imu_heading_ = heading == "imu";
  local_filter_odom_ = odom_source == "local_filter";

  // The GNSS frame: the map frame is UTM-aligned with its origin at these coordinates (by default
  // those of the FusionLocalizer it serves, or of one configured on the node)
  const std::string origin_from = name.find('.') != std::string::npos ?
    name.substr(0, name.find('.')) : std::string("fusion");

  std::vector<std::string> names {"amcl", "gnss"};
  param("sources", names);
  std::string clock;
  param("epoch.clock", clock);
  std::vector<arbiter::SourceConfig> cfg;
  feeds_.resize(names.size());
  double lat0 = std::numeric_limits<double>::quiet_NaN();
  double lon0 = std::numeric_limits<double>::quiet_NaN();
  for (std::size_t k = 0; k < names.size(); ++k) {
    const std::string & s = names[k];
    arbiter::SourceConfig c;
    c.name = s;
    c.sensor = s;
    std::string input = "topic", plugin, topic = "/" + s, message = "odometry";
    std::vector<double> lever {0.0, 0.0};
    double max_sigma = -1.0;
    param(s + ".input", input);
    param(s + ".plugin", plugin);
    param(s + ".group", feeds_[k].group);
    param(s + ".topic", topic);
    param(s + ".message", message);
    param(s + ".max_age", feeds_[k].max_age);
    param(s + ".absolute", c.absolute);
    param(s + ".anchor", c.anchor);
    param(s + ".bias", c.bias);
    param(s + ".has_yaw", c.has_yaw);
    param(s + ".fuse", c.fuse);
    param(s + ".sensor", c.sensor);
    param(s + ".lever", lever);
    param(s + ".min_sigma", c.min_sigma);
    param(s + ".min_yaw_sigma", c.min_yaw_sigma);
    param(s + ".max_sigma", max_sigma);
    param(s + ".quality_min", c.quality_min);
    param(s + ".quality_good", c.quality_good);
    param(s + ".jitter_max", c.jitter_max);
    param(s + ".bias_sigma", c.bias_sigma);
    param(s + ".bias_drift", c.bias_drift);
    param(s + ".multipath_sigma", c.multipath_sigma);
    param(s + ".multipath_tau", c.multipath_tau);
    if (max_sigma > 0.0) {
      c.max_sigma = max_sigma;
    }
    if (lever.size() >= 2) {
      c.lever = {lever[0], lever[1]};
    }
    auto & f = feeds_[k];
    if (input == "algorithm") {
      f.input = Input::kAlgorithm;
      f.state = std::make_shared<NavState>();
      f.plugin = localizer_loader().createSharedInstance(plugin);
      f.plugin->initialize(node, s);
    } else if (input == "navstate") {
      f.input = Input::kNavState;
      c.has_yaw = false;
      param(s + ".latitude_origin", lat0);
      param(s + ".longitude_origin", lon0);
    } else {
      f.input = Input::kTopic;
      const bool relative = !c.absolute;
      auto store = [this, k, relative](const nav_msgs::msg::Odometry & m) {
          std::lock_guard<std::mutex> lock(feed_mutex_);
          auto & fd = feeds_[k];
          if (relative) {
            const auto & q = m.pose.pose.orientation;
            fd.queue.emplace_back(rclcpp::Time(m.header.stamp).seconds(), Eigen::Vector3d(
                m.pose.pose.position.x, m.pose.pose.position.y,
                yaw_of(tf2::Quaternion(q.x, q.y, q.z, q.w))));
          } else {
            fd.latest = m;
          }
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
    if (clock.empty() ? (clock_ < 0 && c.absolute && c.bias) : clock == s) {
      clock_ = static_cast<int>(k);
    }
    cfg.push_back(c);
  }
  if (!std::isfinite(lat0) || !std::isfinite(lon0)) {
    const auto & overrides = node->get_node_parameters_interface()->get_parameter_overrides();
    auto get = [&](const std::string & key) {
        const auto it = overrides.find(origin_from + "." + key);
        return (it != overrides.end() &&
               it->second.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE) ?
               it->second.get<double>() : 0.0;
      };
    lat0 = get("latitude_origin");
    lon0 = get("longitude_origin");
  }
  bool northp;
  GeographicLib::UTMUPS::Forward(lat0, lon0, utm_zone_, northp, utm_origin_x_, utm_origin_y_);

  // A starting pose for setups without an anchor to start from: initial_pose.x / y / yaw, else
  // the map localizer's (amcl.initial_pose.*)
  {
    const auto & overrides = node->get_node_parameters_interface()->get_parameter_overrides();
    Eigen::Vector3d ip;
    bool found = true;
    const char * keys[3] = {"x", "y", "yaw"};
    for (int i = 0; i < 3; ++i) {
      double v = std::numeric_limits<double>::quiet_NaN();
      param(std::string("initial_pose.") + keys[i], v);
      if (!std::isfinite(v)) {
        const auto it = overrides.find(std::string("amcl.initial_pose.") + keys[i]);
        if (it != overrides.end() &&
          it->second.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE)
        {
          v = it->second.get<double>();
        }
      }
      found = found && std::isfinite(v);
      ip(i) = v;
    }
    if (found) {
      initial_pose_ = ip;
    }
  }
  filter_ = arbiter::ArbiterFilter(p, cfg);

  tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*node);
  std::string prefix = node->get_node_base_interface()->get_fully_qualified_name() +
    std::string("/") + name;
  std::replace(prefix.begin(), prefix.end(), '.', '/');
  pose_pub_ = node->create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(
    prefix + "/pose", 10);
  status_pub_ = node->create_publisher<std_msgs::msg::Float64MultiArray>(prefix + "/status", 10);
  for (std::size_t k = 0; k < feeds_.size(); ++k) {
    feeds_[k].pub = node->create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(
      prefix + "/sources/" + cfg[k].name, 10);
  }

  std::string list;
  for (std::size_t k = 0; k < cfg.size(); ++k) {
    const auto & c = cfg[k];
    list += (k ? ", " : "") + c.name + " (" + (!c.absolute ? "relative" :
      (c.anchor ? "anchor" : (c.bias ? "biased" : "absolute"))) + ")";
  }
  RCLCPP_INFO(
    node->get_logger(), "SourceArbiter [%s]: sources %s; epochs on %s; GNSS origin (%.7f, %.7f); "
    "heading from %s", name.c_str(), list.c_str(),
    clock_ >= 0 ? cfg[clock_].name.c_str() : "a timer", lat0, lon0,
    imu_heading_ ? "the IMU" : "the odometry");
}

void
SourceArbiter::on_last_known_pose(const geometry_msgs::msg::PoseWithCovarianceStamped & pose)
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
SourceArbiter::forward_inputs(const NavState & from, NavState & to) const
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
      "SourceArbiter: unable to forward the inputs: %s", e.what());
  }
}

std::optional<tf2::Transform>
SourceArbiter::odom_at(const rclcpp::Time & stamp) const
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
SourceArbiter::robot_of(const Pose2D & correction, const tf2::Transform & odom)
{
  const double c = std::cos(correction.yaw), s = std::sin(correction.yaw);
  const double ox = odom.getOrigin().x(), oy = odom.getOrigin().y();
  return Eigen::Vector3d(
    correction.x + c * ox - s * oy, correction.y + s * ox + c * oy,
    wrap(correction.yaw + yaw_of(odom.getRotation())));
}

SourceArbiter::Pose2D
SourceArbiter::correction_from(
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
SourceArbiter::to_now(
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
SourceArbiter::from_odometry(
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
  const bool has_yaw = filter_.config(k).has_yaw;
  const double yaw = has_yaw ? yaw_of(tf2::Quaternion(
      p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w)) : filter_.pose().z();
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
SourceArbiter::gnss_measurement(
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
    Eigen::Vector3d(x - utm_origin_x_, y - utm_origin_y_, filter_.pose().z()), stamp, odom_now);
  if (!moved) {
    return std::nullopt;
  }
  arbiter::Measurement m;
  m.pose = *moved;
  const bool known = fix.position_covariance_type !=
    sensor_msgs::msg::NavSatFix::COVARIANCE_TYPE_UNKNOWN;
  m.cov = Eigen::Matrix3d::Identity();
  m.cov.topLeftCorner<2, 2>() << (known ? fix.position_covariance[0] : 1e4),
    (known ? fix.position_covariance[1] : 0.0), (known ? fix.position_covariance[3] : 0.0),
    (known ? fix.position_covariance[4] : 1e4);
  return m;
}

std::optional<double>
SourceArbiter::imu_yaw(const NavState & nav_state) const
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
SourceArbiter::collect(NavState & nav_state, const tf2::Transform & odom_now)
{
  // Every source's measurement now: a new one (fresh), or its latest within its age
  std::lock_guard<std::mutex> lock(feed_mutex_);
  for (std::size_t k = 0; k < feeds_.size(); ++k) {
    auto & f = feeds_[k];
    const auto & c = filter_.config(k);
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
      const bool hint = f.state->has("localizer.accepts_hint") &&
        f.state->get<bool>("localizer.accepts_hint");
      filter_.set_capabilities(k, hint, true);
      f.fits = f.state->has("localizer.accepts_fit") && f.state->get<bool>("localizer.accepts_fit");
      read_fits(f, get_node()->now().seconds());
    } else {
      m = f.latest;
    }
    if (!c.absolute) {
      // Relative: its poses since the last cycle (a hosted one: its estimate, once per stamp)
      if (m && f.input == Input::kAlgorithm) {
        const rclcpp::Time stamp(m->header.stamp, RCL_ROS_TIME);
        if (stamp > f.last_stamp) {
          f.last_stamp = stamp;
          const auto & q = m->pose.pose.orientation;
          f.queue.emplace_back(stamp.seconds(), Eigen::Vector3d(
              m->pose.pose.position.x, m->pose.pose.position.y,
              yaw_of(tf2::Quaternion(q.x, q.y, q.z, q.w))));
        }
      }
      for (const auto & [t, pose] : f.queue) {
        filter_.add_relative(k, t, pose);
      }
      f.queue.clear();
      continue;
    }
    if (m) {
      const bool was_new = rclcpp::Time(m->header.stamp, RCL_ROS_TIME) > f.last_stamp;
      f.fresh = from_odometry(k, *m, odom_now, false);
      if (f.fresh && f.input == Input::kAlgorithm && f.state->has("localizer.quality")) {
        f.fresh->quality = f.state->get<double>("localizer.quality");
      }
      if (f.fresh && f.fits) {
        f.fresh->fit_at_filter = f.fit_at_filter;
        f.fresh->fit_at_pointed = f.fit_at_pointed;
        f.fresh->fit_ambiguity = f.fit_ambiguity;
      }
      if (static_cast<int>(k) == clock_ && !was_new) {
        f.fresh.reset();          // the clock ticks on new measurements only
      }
      if (c.anchor && filter_.status(k) == arbiter::Status::kActive) {
        anchor_z_ = m->pose.pose.position.z;
      }
    }
  }
}

void
SourceArbiter::read_fits(Feed & f, double t)
{
  // The answer to the poses asked last cycle (the stamp says which request), from the clouds
  // the anchor scored this cycle, like its quality; an answer older than a second is forgotten
  if (f.fits && f.state->has("localizer.fit")) {
    const auto & a = f.state->get<std_msgs::msg::Float64MultiArray>("localizer.fit");
    if (!a.data.empty() && std::abs(a.data[0] - f.fit_stamp.seconds()) < 1e-6) {
      f.fit_at_filter = a.data.size() > 1 ? a.data[1] : std::numeric_limits<double>::quiet_NaN();
      f.fit_at_pointed = f.asked_pointed && a.data.size() > 2 ? a.data[2] :
        std::numeric_limits<double>::quiet_NaN();
      f.fit_ambiguity = std::numeric_limits<double>::quiet_NaN();
      if (f.ring_n > 0 && a.data.size() >= 1 + f.ring_from + f.ring_n) {
        const double at = a.data[1 + f.ring_from];
        double best = -std::numeric_limits<double>::infinity();
        for (std::size_t i = 1; i < f.ring_n; ++i) {
          best = std::max(best, a.data[1 + f.ring_from + i]);
        }
        if (std::isfinite(at) && std::isfinite(best)) {
          f.fit_ambiguity = best - at;
        }
      }
      if (!f.grid_poses.empty() && a.data.size() > f.grid_from + f.grid_poses.size()) {
        f.grid_fits = std::vector<double>(
          a.data.begin() + 1 + f.grid_from, a.data.begin() + 1 + f.grid_from + f.grid_poses.size());
      }
      f.fit_time = t;
    }
  }
  if (t - f.fit_time > 1.0) {
    f.fit_at_filter = f.fit_at_pointed = f.fit_ambiguity = std::numeric_limits<double>::quiet_NaN();
  }
}

void
SourceArbiter::ask_fits(NavState & nav_state, const rclcpp::Time & now)
{
  // The poses an anchor that answers fit queries is asked about: the filter's, where a
  // suspected kidnapping points, a ring around its own pose while it is excluded, and a grid
  // around a pending re-seed's pose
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
  const double z = std::isfinite(out_z_.load()) ? out_z_.load() : 0.0;
  for (auto & f : feeds_) {
    if (!f.fits || !f.state) {
      continue;
    }
    std::vector<Eigen::Vector3d> poses {filter_.pose()};
    f.asked_pointed = filter_.kidnap_suspected();
    if (f.asked_pointed) {
      poses.push_back(filter_.kidnap_pose());
    }
    const auto k = static_cast<std::size_t>(&f - feeds_.data());
    f.ring_n = 0;
    if (fit_ring_radius_ > 0.0 && f.fresh && filter_.status(k) != arbiter::Status::kActive) {
      // Do its data fit about as well a little way off, along or across its heading? (then where
      // it is cannot be told from there: it re-anchors nothing)
      const Eigen::Vector3d a = f.fresh->pose;
      f.ring_from = poses.size();
      poses.push_back(a);
      for (const double d : {0.5 * fit_ring_radius_, fit_ring_radius_}) {
        for (int q = 0; q < 4; ++q) {
          const double h = a.z() + q * M_PI / 2.0;
          poses.emplace_back(a.x() + d * std::cos(h), a.y() + d * std::sin(h), a.z());
        }
      }
      f.ring_n = poses.size() - f.ring_from;
    }
    if (f.pending && !f.grid_fits && f.grid_poses.empty() && fit_search_step_ > 0.0) {
      // As far as the filter may be off (three deviations of the seed), within one and two radii
      const auto & c = f.pending->cov;
      const double radius = std::clamp(
        3.0 * std::sqrt(std::max(c(0, 0), c(1, 1))), fit_search_radius_, 2.0 * fit_search_radius_);
      const int n = static_cast<int>(std::floor(radius / fit_search_step_ + 1e-9));
      for (int i = -n; i <= n; ++i) {
        for (int j = -n; j <= n; ++j) {
          f.grid_poses.emplace_back(
            f.pending->pose.x() + i * fit_search_step_, f.pending->pose.y() + j * fit_search_step_,
            f.pending->pose.z());
        }
      }
      f.grid_from = poses.size();
      poses.insert(poses.end(), f.grid_poses.begin(), f.grid_poses.end());
    }
    geometry_msgs::msg::PoseArray msg;
    msg.header.stamp = now;
    msg.header.frame_id = RTTFBuffer::getInstance()->get_tf_info().map_frame;
    for (const auto & p : poses) {
      tf2::Quaternion heading;
      heading.setRPY(0.0, 0.0, p.z());
      geometry_msgs::msg::Pose pose;
      pose.position.x = p.x();
      pose.position.y = p.y();
      pose.position.z = z;
      pose.orientation = tf2::toMsg(heading * attitude);
      msg.poses.push_back(pose);
    }
    f.state->set("localizer.fit_poses", msg);
    f.fit_stamp = now;
  }
}

void
SourceArbiter::serve_request(double t)
{
  auto rq = filter_.request(t);
  for (auto & f : feeds_) {
    if (f.pending && (!rq || rq->source != f.pending->source || rq->reason != f.pending->reason)) {
      f.pending.reset();        // the request is gone
      f.grid_poses.clear();
      f.grid_fits.reset();
    }
  }
  if (!rq) {
    return;
  }
  auto & f = feeds_[rq->source];
  if (!f.state) {
    return;
  }
  if (f.fits && fit_search_step_ > 0.0 && rq->reason.rfind("re-seed", 0) == 0) {
    // The seed goes where the anchor's data fit best around the filter's pose, asked over a
    // cycle; nowhere if they fit nowhere (the anchor cannot localize there)
    if (t < f.skip_until) {
      return;
    }
    if (!f.pending) {
      f.pending = rq;
      f.pending_since = t;
      return;
    }
    if (!f.grid_fits) {
      if (t - f.pending_since < 1.0) {
        return;
      }
    } else {
      const auto & fits = *f.grid_fits;
      std::size_t best = 0;
      for (std::size_t i = 1; i < fits.size(); ++i) {
        if (std::isnan(fits[best]) || fits[i] > fits[best]) {
          best = i;
        }
      }
      const double min = filter_.config(rq->source).quality_min;
      if (fits.empty() || std::isnan(fits[best]) || fits[best] < min) {
        RCLCPP_WARN(
          get_node()->get_logger(),
          "SourceArbiter: %s not re-seeded, its data fit nowhere around the filter (best %.2f)",
          filter_.config(rq->source).name.c_str(), fits.empty() ? 0.0 : fits[best]);
        f.skip_until = t + seed_period_;
        f.pending.reset();
        f.grid_poses.clear();
        f.grid_fits.reset();
        return;
      }
      rq->pose = f.grid_poses[best];
      rq->reason += ", fit " + std::to_string(fits[best]);
    }
    f.pending.reset();
    f.grid_poses.clear();
    f.grid_fits.reset();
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
  const bool hint = rq->type == arbiter::Request::Type::kHint;
  f.state->set(hint ? "localizer.pose_hint" : "localizer.reset_pose", msg);
  filter_.requested(*rq, t);
  last_request_ = static_cast<int>(rq->source);
  RCLCPP_WARN(
    get_node()->get_logger(), "SourceArbiter: %s %s at (%.2f, %.2f, %.2f), deviation %.2f m (%s)",
    filter_.config(rq->source).name.c_str(), hint ? "hinted" : "re-seeded", rq->pose.x(),
    rq->pose.y(), rq->pose.z(), std::sqrt(0.5 * (rq->cov(0, 0) + rq->cov(1, 1))),
    rq->reason.c_str());
}

void
SourceArbiter::update(NavState & nav_state)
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
  // The odometry that predicts: the TF's, or the local filter's
  std::optional<tf2::Transform> step = odom_now;
  if (local_filter_odom_ && nav_state.has("robot_pose_local")) {
    const auto lo = nav_state.get_safe<nav_msgs::msg::Odometry>("robot_pose_local");
    tf2::Transform l;
    tf2::fromMsg(lo.pose.pose, l);
    step = l;
  }
  collect(nav_state, *odom_now);
  std::vector<std::optional<arbiter::Measurement>> abs(feeds_.size());
  for (std::size_t k = 0; k < feeds_.size(); ++k) {
    abs[k] = feeds_[k].fresh;
  }

  if (!filter_.initialized()) {
    // From an anchor's estimate, or the last known pose
    filter_.epoch(t, abs);
    bool anchors = false;
    for (std::size_t k = 0; k < feeds_.size(); ++k) {
      anchors |= filter_.config(k).anchor;
    }
    if (!filter_.initialized() && !last_known_ && !anchors && initial_pose_) {
      filter_.initialize(t, *initial_pose_, Eigen::Matrix3d::Zero());
    }
    if (!filter_.initialized() && last_known_) {
      const auto & p = last_known_->pose.pose;
      Eigen::Matrix3d c;
      const auto & cv = last_known_->pose.covariance;
      c << cv[0], cv[1], cv[5], cv[6], cv[7], cv[11], cv[30], cv[31], cv[35];
      filter_.initialize(
        t, Eigen::Vector3d(p.position.x, p.position.y, yaw_of(tf2::Quaternion(
          p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w))), c);
    }
    if (filter_.initialized()) {
      last_epoch_ = t;
      start_time_ = t;
      last_odom_step_ = step;
      last_imu_yaw_ = yaw;
    }
    return;
  }

  // Test: the localization is kidnapped (the filter and the hosted anchors jump, the sensors do
  // not)
  if (kidnap_at_ > 0.0 && start_time_ > 0.0 && t - start_time_ >= kidnap_at_ &&
    kidnap_offset_.size() >= 3)
  {
    kidnap_at_ = -1.0;
    const Eigen::Vector3d jump(kidnap_offset_[0], kidnap_offset_[1], kidnap_offset_[2]);
    filter_.test_kidnap(jump);
    const Eigen::Vector3d at = filter_.pose();
    geometry_msgs::msg::PoseWithCovarianceStamped msg;
    msg.header.stamp = now;
    msg.header.frame_id = RTTFBuffer::getInstance()->get_tf_info().map_frame;
    msg.pose.pose.position.x = at.x();
    msg.pose.pose.position.y = at.y();
    msg.pose.pose.position.z = std::isfinite(out_z_.load()) ? out_z_.load() : 0.0;
    tf2::Quaternion qk;
    qk.setRPY(0.0, 0.0, at.z());
    msg.pose.pose.orientation = tf2::toMsg(qk);
    msg.pose.covariance[0] = msg.pose.covariance[7] = 0.05 * 0.05;
    msg.pose.covariance[35] = 0.02 * 0.02;
    for (std::size_t k = 0; k < feeds_.size(); ++k) {
      if (feeds_[k].state && filter_.config(k).anchor) {
        feeds_[k].state->set("localizer.reset_pose", msg);
      }
    }
    RCLCPP_ERROR(get_node()->get_logger(), "SourceArbiter: TEST kidnapping by (%.1f, %.1f, %.2f)",
      jump.x(), jump.y(), jump.z());
  }

  // Prediction: the odometry's translation and its (or the IMU's) turn
  if (last_odom_step_) {
    const tf2::Transform d = last_odom_step_->inverseTimes(*step);
    double d_yaw = yaw_of(d.getRotation());
    if (imu_heading_ && yaw && last_imu_yaw_) {
      d_yaw = wrap(*yaw - *last_imu_yaw_);
    }
    filter_.predict(t, Eigen::Vector2d(d.getOrigin().x(), d.getOrigin().y()), d_yaw);
  }
  last_odom_step_ = step;
  last_imu_yaw_ = yaw;

  // An epoch at each new measurement of the clock source, or every epoch.period s without them
  const bool tick = clock_ >= 0 && abs[clock_].has_value();
  if (tick) {
    last_clock_epoch_ = t;
  }
  if (tick || (t - last_clock_epoch_ >= 1.5 * epoch_period_ && t - last_epoch_ >= epoch_period_)) {
    report_ = filter_.epoch(t, abs);
    last_epoch_ = t;
    if (report_.reanchored >= 0) {
      RCLCPP_WARN(
        get_node()->get_logger(), "SourceArbiter: filter re-anchored to %s",
        filter_.config(report_.reanchored).name.c_str());
    }
    if (report_.kidnap_reinit >= 0) {
      RCLCPP_ERROR(
        get_node()->get_logger(), "SourceArbiter: kidnapping: filter re-initialized from %s",
        filter_.config(report_.kidnap_reinit).name.c_str());
    }
  }
  last_request_ = -1;
  serve_request(t);
  ask_fits(nav_state, now);

  bool anchor_ok = false;
  for (std::size_t k = 0; k < feeds_.size(); ++k) {
    anchor_ok |= filter_.config(k).anchor && filter_.status(k) == arbiter::Status::kActive;
  }
  anchor_ok_ = anchor_ok;
  {
    std::lock_guard<std::mutex> lock(target_mutex_);
    target_ = correction_from(filter_.pose(), *odom_now, filter_.output_covariance());
  }
  share(nav_state);
  publish_status(now);
}

void
SourceArbiter::share(NavState & nav_state)
{
  // Each source's estimate and evaluation, and the diagnostic for the recovery system
  const auto src = filter_.sources();
  std::string summary;
  for (std::size_t k = 0; k < feeds_.size(); ++k) {
    const auto & s = src[k + 1];
    const std::string base = "localization.sources." + s.name;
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
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          pose.pose.covariance[6 * idx[r] + idx[c]] = feeds_[k].fresh->cov(r, c);
        }
      }
      nav_state.set(base + ".pose", pose);
      if (feeds_[k].pub->get_subscription_count() > 0) {
        feeds_[k].pub->publish(pose);
      }
    }
    diagnostic_msgs::msg::DiagnosticStatus st;
    st.name = base;
    st.hardware_id = "localization.source";
    st.level = s.status == arbiter::Status::kActive && s.healthy ?
      diagnostic_msgs::msg::DiagnosticStatus::OK : diagnostic_msgs::msg::DiagnosticStatus::WARN;
    st.message = std::string(kStatus[static_cast<int>(s.status)]) + (s.healthy ? "" : ", unhealthy");
    auto kv = [&st](const std::string & key, double v) {
        diagnostic_msgs::msg::KeyValue e;
        e.key = key;
        e.value = std::to_string(v);
        st.values.push_back(e);
      };
    kv("increment_var_long", s.C(0, 0));
    kv("increment_var_lat", s.C(1, 1));
    kv("increment_var_yaw", s.C(2, 2));
    kv("resolved", s.resolved ? 1.0 : 0.0);
    kv("quality", s.quality);
    kv("fit_at_filter", s.fit_at_filter);
    kv("fit_ambiguity", feeds_[k].fit_ambiguity);
    kv("jitter", s.jitter);
    if (filter_.config(k).bias) {
      kv("bias_x", s.bias.x());
      kv("bias_y", s.bias.y());
      kv("bias_permanent_x", s.bias_permanent.x());
      kv("bias_permanent_y", s.bias_permanent.y());
    }
    nav_state.set(base + ".status", st);
    summary += (k ? ", " : "") + s.name + " " + st.message;
  }
  diagnostic_msgs::msg::DiagnosticStatus status;
  status.name = "localizer." + get_plugin_name();
  status.hardware_id = "localizer.arbiter";
  status.message = summary;
  status.level = diagnostic_msgs::msg::DiagnosticStatus::OK;
  const double blind = filter_.time_without_source();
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
SourceArbiter::update_rt(NavState & nav_state)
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
SourceArbiter::publish_status(const rclcpp::Time & now)
{
  if (status_pub_->get_subscription_count() == 0) {
    return;
  }
  // [0 t, 1-3 x y yaw, 4 position sigma, 5 yaw sigma, 6 odometry scale, 7 time without a
  // source, 8 odometry slip, 9 re-anchored to (source index or -1), 10 re-initialized from,
  // 11 kidnapping suspected, 12 request served to, 13-15 odometry's increment var long/lat/yaw],
  // then per source (18 each): status, healthy, present, fused, q, nis, quality, increment var
  // long/lat/yaw, resolved, jitter, bias x/y, permanent bias x/y, fit at the filter's pose, fit
  // at the kidnap pose
  const auto x = filter_.pose();
  const auto P = filter_.output_covariance();
  const auto src = filter_.sources();
  const auto & r = report_;
  std_msgs::msg::Float64MultiArray msg;
  msg.data = {now.seconds(), x.x(), x.y(), x.z(), std::sqrt(0.5 * (P(0, 0) + P(1, 1))),
    std::sqrt(P(2, 2)), filter_.odom_scale(), filter_.time_without_source(),
    r.odom_slip ? 1.0 : 0.0, static_cast<double>(r.reanchored),
    static_cast<double>(r.kidnap_reinit), filter_.kidnap_suspected() ? 1.0 : 0.0,
    static_cast<double>(last_request_), src[0].C(0, 0), src[0].C(1, 1), src[0].C(2, 2)};
  for (std::size_t k = 0; k < feeds_.size(); ++k) {
    const auto & s = src[k + 1];
    const bool have = k < r.present.size();
    msg.data.insert(msg.data.end(), {static_cast<double>(s.status), s.healthy ? 1.0 : 0.0,
        have && r.present[k] ? 1.0 : 0.0, have && r.fused[k] ? 1.0 : 0.0, have ? r.q[k] : -1.0,
        have ? r.nis[k] : -1.0, s.quality, s.C(0, 0), s.C(1, 1), s.C(2, 2),
        s.resolved ? 1.0 : 0.0, s.jitter, s.bias.x(), s.bias.y(), s.bias_permanent.x(),
        s.bias_permanent.y(), feeds_[k].fit_at_filter, feeds_[k].fit_at_pointed});
  }
  status_pub_->publish(msg);
}

}  // namespace easynav

#include "pluginlib/class_list_macros.hpp"
PLUGINLIB_EXPORT_CLASS(easynav::SourceArbiter, easynav::LocalizerMethodBase)
