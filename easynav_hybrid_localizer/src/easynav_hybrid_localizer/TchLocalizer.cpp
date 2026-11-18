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
/// \brief Implementation of TchLocalizer.

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <GeographicLib/UTMUPS.hpp>

#include "Eigen/Eigenvalues"
#include "bonxai/probabilistic_map.hpp"
#include "diagnostic_msgs/msg/diagnostic_status.hpp"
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

#include "easynav_hybrid_localizer/TchLocalizer.hpp"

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

/// Pluginlib loader of the hosted localizer. Never destroyed: the plugin libraries register
/// NavState printers whose code must stay loaded (see PluginSwitcher::keep_libraries_loaded()).
pluginlib::ClassLoader<LocalizerMethodBase> & localizer_loader()
{
  static auto * loader = new pluginlib::ClassLoader<LocalizerMethodBase>(
    "easynav_core", "easynav::LocalizerMethodBase");
  return *loader;
}

}  // namespace

TchLocalizer::~TchLocalizer()
{
  map_.reset();
  map_pose_pub_.reset();
}

void
TchLocalizer::on_initialize()
{
  auto node = get_node();
  const std::string & name = get_plugin_name();
  auto param = [&](const std::string & key, auto & value) {
      easynav::declare_parameter_if_absent(*node, name + "." + key, value);
      node->get_parameter(name + "." + key, value);
    };

  tch::Params p;
  param("odometry.long_var", p.odom_long_var);
  param("odometry.lat_var", p.odom_lat_var);
  param("odometry.rotation_var", p.odom_rotation_var);
  param("odometry.rot_scale_sigma", p.odom_rot_scale_sigma);
  param("odometry.prior_weight", p.odom_prior_weight);
  param("odometry.heading_drift_var", p.heading_drift_var);
  param("odometry.scale_sigma", p.odom_scale_sigma);
  param("odometry.scale_warmup", p.odom_scale_warmup);
  param("initial_pose.sigma", p.initial_sigma);
  param("initial_pose.yaw_sigma", p.initial_yaw_sigma);
  param("gnss.session_sigma", p.session_sigma);
  param("gnss.session_drift", p.session_drift);
  param("gnss.multipath_sigma", p.multipath_sigma);
  param("gnss.multipath_tau", p.multipath_tau);
  param("gnss.adapt_multipath", p.adapt_multipath);
  param("gnss.lag", p.gnss_lag);
  param("gnss.estimate_lag", p.estimate_lag);
  param("kidnap.time", p.kidnap_time);
  param("kidnap.max_sigma", p.kidnap_max_sigma);
  param("kidnap.gate", p.kidnap_gate);
  param("test.kidnap_at", kidnap_at_);
  param("test.kidnap_offset", kidnap_offset_);
  param("odometries.fuse", p.fuse_odometries);
  param("map.sensor", p.map_sensor);
  std::vector<std::string> odometries;
  param("odometries.names", odometries);
  std::vector<std::string> sensors;
  odometries.erase(std::remove(odometries.begin(), odometries.end(), std::string()),
    odometries.end());
  for (const auto & o : odometries) {
    std::string topic = "/" + o + "_odom", sensor = o;
    param("odometries." + o + ".topic", topic);
    param("odometries." + o + ".sensor", sensor);
    sensors.push_back(sensor);
    const std::size_t k = sensors.size() - 1;
    odom_subs_.push_back(node->create_subscription<nav_msgs::msg::Odometry>(
        topic, rclcpp::SensorDataQoS().keep_last(50),
        [this, k](nav_msgs::msg::Odometry::ConstSharedPtr m) {
          std::lock_guard<std::mutex> lock(odom_mutex_);
          const auto & q = m->pose.pose.orientation;
          odom_queue_.push_back({k, rclcpp::Time(m->header.stamp).seconds(),
            Eigen::Vector3d(m->pose.pose.position.x, m->pose.pose.position.y,
            yaw_of(tf2::Quaternion(q.x, q.y, q.z, q.w)))});
        }));
  }
  param("hat.min_motion", p.min_motion);
  param("hat.window", p.window);
  param("hat.min_samples", p.min_samples);
  param("hat.min_increment_sigma", p.min_increment_sigma);
  param("hat.min_increment_yaw_sigma", p.min_increment_yaw_sigma);
  param("map.min_sigma", p.amcl_min_sigma);
  param("map.min_yaw_sigma", p.amcl_min_yaw_sigma);
  param("map.slide_lag", p.slide_lag);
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
  param("seed.score_min", seed_score_min_);
  param("seed.score_margin", seed_score_margin_);
  param("seed.search_radius", seed_search_radius_);
  param("seed.search_step", seed_search_step_);
  param("hat.epoch_period", epoch_period_);
  param("gnss.max_age", gnss_max_age_);
  param("dead_reckoning_max_time", dr_max_time_);
  param("map_score.points", score_points_);
  param("map_score.min_height", score_min_height_);
  param("map_score.max_range", score_max_range_);
  param("map_score.voxel", score_voxel_);
  param("transition.tau", transition_tau_);
  param("transition.max_linear_speed", max_linear_speed_);
  param("transition.max_angular_speed", max_angular_speed_);
  param("transition.relative_speed", relative_speed_);
  std::string heading = "imu";
  param("heading", heading);
  imu_heading_ = heading != "odom";
  std::vector<double> lever {0.0, 0.0};
  param("gnss.antenna_offset", lever);
  param("map.name", map_name_);

  // The GNSS frame: the map frame is UTM-aligned with its origin at these coordinates (by
  // default those of a FusionLocalizer's configuration, as the datasets' files give them)
  std::string origin_from = "fusion";
  double lat0 = std::numeric_limits<double>::quiet_NaN();
  double lon0 = std::numeric_limits<double>::quiet_NaN();
  param("gnss.origin_from", origin_from);
  param("gnss.latitude_origin", lat0);
  param("gnss.longitude_origin", lon0);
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
  if (lat0 == 0.0 && lon0 == 0.0) {
    RCLCPP_ERROR(
      node->get_logger(), "TchLocalizer: no GNSS frame origin (%s.gnss.latitude_origin / "
      "longitude_origin, or %s.latitude_origin / longitude_origin): the fixes cannot be used",
      name.c_str(), origin_from.c_str());
  }
  bool northp;
  GeographicLib::UTMUPS::Forward(lat0, lon0, utm_zone_, northp, utm_origin_x_, utm_origin_y_);

  filter_ = tch::TchFilter(p, odometries, sensors);
  kidnap_gate_ = p.kidnap_gate;
  if (lever.size() >= 2) {
    filter_.set_antenna_offset({lever[0], lever[1]});
  }

  // The map localizer: on our node, under its own name and parameters, with its own NavState
  std::string map_plugin = "easynav_navmap_localizer/AMCLLocalizer";
  easynav::declare_parameter_if_absent(*node, map_name_ + ".plugin", map_plugin);
  node->get_parameter(map_name_ + ".plugin", map_plugin);
  map_state_ = std::make_shared<NavState>();
  map_ = localizer_loader().createSharedInstance(map_plugin);
  map_->initialize(node, map_name_);

  tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*node);
  const std::string prefix =
    node->get_node_base_interface()->get_fully_qualified_name() + std::string("/") + name;
  pose_pub_ = node->create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(
    prefix + "/pose", 10);
  map_pose_pub_ = node->create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(
    prefix + "/map_pose", 10);
  status_pub_ = node->create_publisher<std_msgs::msg::Float64MultiArray>(prefix + "/status", 10);

  RCLCPP_INFO(
    node->get_logger(), "TchLocalizer: map localizer [%s] (%s), GNSS origin (%.7f, %.7f), "
    "antenna (%.2f, %.2f), heading from %s", map_name_.c_str(), map_plugin.c_str(), lat0, lon0,
    lever.size() >= 2 ? lever[0] : 0.0, lever.size() >= 2 ? lever[1] : 0.0,
    imu_heading_ ? "the IMU" : "the odometry");
}

void
TchLocalizer::on_last_known_pose(const geometry_msgs::msg::PoseWithCovarianceStamped & pose)
{
  nav_msgs::msg::Odometry odom;
  odom.header = pose.header;
  odom.pose = pose.pose;
  map_state_->set("robot_pose", odom);
  last_known_ = pose;
}

void
TchLocalizer::forward_inputs(const NavState & from, NavState & to) const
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
  } catch (const std::exception & e) {
    RCLCPP_WARN_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 5000,
      "TchLocalizer: unable to forward the inputs: %s", e.what());
  }
}

std::optional<tf2::Transform>
TchLocalizer::odom_at(const rclcpp::Time & stamp) const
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
TchLocalizer::robot_of(const Pose2D & correction, const tf2::Transform & odom)
{
  const double c = std::cos(correction.yaw), s = std::sin(correction.yaw);
  const double ox = odom.getOrigin().x(), oy = odom.getOrigin().y();
  return Eigen::Vector3d(
    correction.x + c * ox - s * oy, correction.y + s * ox + c * oy,
    wrap(correction.yaw + yaw_of(odom.getRotation())));
}

TchLocalizer::Pose2D
TchLocalizer::correction_from(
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
TchLocalizer::to_now(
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

std::optional<tch::AmclMeasurement>
TchLocalizer::amcl_measurement(const tf2::Transform & odom_now) const
{
  if (!map_estimate_) {
    return std::nullopt;
  }
  const auto & p = map_estimate_->pose.pose;
  const Eigen::Vector3d pose(
    p.position.x, p.position.y,
    yaw_of(tf2::Quaternion(p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w)));
  const auto moved = to_now(pose, map_estimate_->header.stamp, odom_now);
  if (!moved) {
    return std::nullopt;
  }
  tch::AmclMeasurement m;
  m.pose = *moved;
  const auto & c = map_estimate_->pose.covariance;
  m.cov << c[0], c[1], c[5], c[6], c[7], c[11], c[30], c[31], c[35];
  if (!m.cov.allFinite()) {
    return std::nullopt;
  }
  return m;
}

std::optional<tch::GnssMeasurement>
TchLocalizer::gnss_measurement(const NavState & nav_state, const tf2::Transform & odom_now)
{
  if (!nav_state.has_group("gnss")) {
    return std::nullopt;
  }
  const auto keys = nav_state.get_group_keys("gnss");
  if (keys.empty() || !nav_state.has(keys.front())) {
    return std::nullopt;
  }
  const auto fix = nav_state.get_safe<GNSSPerception>(keys.front()).data;
  const rclcpp::Time stamp(fix.header.stamp, RCL_ROS_TIME);
  if (fix.status.status < sensor_msgs::msg::NavSatStatus::STATUS_FIX ||
    !std::isfinite(fix.latitude) || !std::isfinite(fix.longitude) || stamp.nanoseconds() == 0 ||
    stamp <= last_fix_stamp_ || (get_node()->now() - stamp).seconds() > gnss_max_age_)
  {
    return std::nullopt;
  }
  last_fix_stamp_ = stamp;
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
  tch::GnssMeasurement m;
  m.antenna = moved->head<2>();
  const bool known = fix.position_covariance_type !=
    sensor_msgs::msg::NavSatFix::COVARIANCE_TYPE_UNKNOWN;
  m.cov << (known ? fix.position_covariance[0] : 1e4), (known ? fix.position_covariance[1] : 0.0),
    (known ? fix.position_covariance[3] : 0.0), (known ? fix.position_covariance[4] : 1e4);
  return m;
}

std::optional<double>
TchLocalizer::imu_yaw(const NavState & nav_state)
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

double
TchLocalizer::map_score(const NavState & nav_state, const Eigen::Vector3d & robot, double z) const
{
  return map_scores(nav_state, {robot}, z).front();
}

std::vector<double>
TchLocalizer::map_scores(
  const NavState & nav_state, const std::vector<Eigen::Vector3d> & robots, double z) const
{
  // Fraction of the scan's points (above min_height, within max_range) on occupied voxels of the
  // Bonxai map (or next to one), with the robot at each of these poses now
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> out(robots.size(), kNaN);
  if (!nav_state.has("map.bonxai")) {
    return out;
  }
  std::shared_ptr<Bonxai::ProbabilisticMap> map;
  std::vector<std::shared_ptr<PointPerception>> clouds;
  try {
    map = nav_state.get_ptr<Bonxai::ProbabilisticMap>("map.bonxai");
    clouds = nav_state.get_no_group<PointPerception>();
  } catch (const std::exception &) {
    return out;
  }
  const auto odom_now = odom_at(get_node()->now());
  if (!map || !odom_now) {
    return out;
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
  // The scans' points in the robot frame (once), with the odometry at their stamps
  struct Scan
  {
    std::vector<tf2::Vector3> points;
    tf2::Transform odom;
  };
  std::vector<Scan> scans;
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
    Scan scan{{}, *odom};
    const std::size_t stride = std::max<std::size_t>(1, points.size() / score_points_);
    for (std::size_t i = 0; i < points.size(); i += stride) {
      const auto & pt = points[i];
      const tf2::Vector3 p_bf = bf_sensor * tf2::Vector3(pt.x, pt.y, pt.z);
      if (p_bf.z() >= score_min_height_ && p_bf.length() <= score_max_range_) {
        scan.points.push_back(p_bf);
      }
    }
    scans.push_back(std::move(scan));
  }
  for (std::size_t k = 0; k < robots.size(); ++k) {
    const Pose2D correction = correction_from(robots[k], *odom_now, Eigen::Matrix3d::Identity());
    std::size_t valid = 0, hits = 0;
    for (const auto & scan : scans) {
      const Eigen::Vector3d at = robot_of(correction, scan.odom);
      tf2::Quaternion heading;
      heading.setRPY(0.0, 0.0, at.z());
      const tf2::Transform map_bf(heading * attitude, tf2::Vector3(at.x(), at.y(), z));
      for (const auto & p_bf : scan.points) {
        const tf2::Vector3 w = map_bf * p_bf;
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
    out[k] = valid >= 50 ? static_cast<double>(hits) / static_cast<double>(valid) : kNaN;
  }
  return out;
}

void
TchLocalizer::reseed_map(const NavState & nav_state, double t)
{
  // AMCL excluded but consistent and converged: the map says who is right. The scan fitting
  // clearly better at AMCL's pose than at the filter's: the filter is re-anchored to AMCL.
  if (filter_.amcl_reanchor_candidate()) {
    const double z = out_z_.load();
    const double at_amcl = map_score(nav_state, filter_.amcl_candidate_pose(), z);
    const double at_filter = map_score(nav_state, filter_.pose(), z);
    if (std::isfinite(at_amcl) && at_amcl >= seed_score_min_ &&
      (!std::isfinite(at_filter) || at_amcl - at_filter >= seed_score_margin_))
    {
      filter_.reanchor_to_amcl(t);
      RCLCPP_WARN(
        get_node()->get_logger(), "TchLocalizer: filter re-anchored to the map localizer (scan on "
        "the map %.2f there, %.2f at the filter)", at_amcl, at_filter);
      return;
    }
  }
  // Kidnapping: the GNSS says the filter (and the AMCL it follows) are elsewhere. The map
  // decides: the scan fitting clearly better where the GNSS says (or, with no scan to fit, an
  // offset no GNSS bias can explain) re-initializes the filter there; AMCL is then re-seeded.
  if (filter_.kidnap_suspected() && filter_.amcl_status() == tch::Status::kActive) {
    const double z = out_z_.load();
    const double at_gnss = map_score(nav_state, filter_.kidnap_pose(), z);
    const double at_filter = map_score(nav_state, filter_.pose(), z);
    const bool by_map = std::isfinite(at_gnss) && std::isfinite(at_filter) &&
      at_gnss - at_filter >= seed_score_margin_;
    const bool by_offset = (!std::isfinite(at_gnss) || !std::isfinite(at_filter)) &&
      filter_.kidnap_plausibility() > kidnap_gate_;
    if (by_map || by_offset) {
      filter_.reinit_from_gnss(t);
      RCLCPP_ERROR(
        get_node()->get_logger(), "TchLocalizer: kidnapping: filter re-initialized from the "
        "GNSS (scan on the map %.2f there, %.2f at the filter)", at_gnss, at_filter);
    }
  }
  // AMCL excluded, the filter held by the GNSS: re-seed AMCL there if the scan fits the map
  if (!filter_.amcl_seed_due(t)) {
    return;
  }
  Eigen::Vector3d pose = filter_.pose();
  seed_score_ = map_score(nav_state, pose, out_z_.load());
  if ((!std::isfinite(seed_score_) || seed_score_ < seed_score_min_) && seed_search_radius_ > 0.0) {
    // Not there: with AMCL out, the filter's position is only as good as its GNSS bias, which
    // may have absorbed an error AMCL had (a constant offset the GNSS alone cannot see). Look for
    // the scan's fit around it, within search_radius
    std::vector<Eigen::Vector3d> grid;
    const int n = static_cast<int>(std::floor(seed_search_radius_ / seed_search_step_));
    for (int i = -n; i <= n; ++i) {
      for (int j = -n; j <= n; ++j) {
        if ((i != 0 || j != 0) && std::hypot(i, j) * seed_search_step_ <= seed_search_radius_) {
          grid.emplace_back(pose.x() + i * seed_search_step_, pose.y() + j * seed_search_step_,
            pose.z());
        }
      }
    }
    const auto scores = map_scores(nav_state, grid, out_z_.load());
    for (std::size_t k = 0; k < grid.size(); ++k) {
      if (std::isfinite(scores[k]) && (!std::isfinite(seed_score_) || scores[k] > seed_score_)) {
        seed_score_ = scores[k];
        pose = grid[k];
      }
    }
  }
  if (!std::isfinite(seed_score_) || seed_score_ < seed_score_min_) {
    return;
  }
  const Eigen::Matrix3d cov = filter_.seed_covariance();
  geometry_msgs::msg::PoseWithCovarianceStamped msg;
  msg.header.stamp = get_node()->now();  // a new stamp: a new reset
  msg.header.frame_id = RTTFBuffer::getInstance()->get_tf_info().map_frame;
  msg.pose.pose.position.x = pose.x();
  msg.pose.pose.position.y = pose.y();
  msg.pose.pose.position.z = out_z_.load();  // on the level the robot is on
  tf2::Quaternion q;
  q.setRPY(0.0, 0.0, pose.z());
  msg.pose.pose.orientation = tf2::toMsg(q);
  const int idx[3] = {0, 1, 5};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      msg.pose.covariance[6 * idx[r] + idx[c]] = cov(r, c);
    }
  }
  map_state_->set("localizer.reset_pose", msg);
  filter_.amcl_seeded(t);
  RCLCPP_WARN(
    get_node()->get_logger(), "TchLocalizer: map localizer re-seeded at (%.2f, %.2f, %.2f), "
    "deviation %.2f m, scan on the map %.2f", pose.x(), pose.y(), pose.z(),
    std::sqrt(0.5 * (cov(0, 0) + cov(1, 1))), seed_score_);
}

void
TchLocalizer::update(NavState & nav_state)
{
  const auto now = get_node()->now();
  const double t = now.seconds();

  forward_inputs(nav_state, *map_state_);
  map_->internal_update(*map_state_);
  if (map_state_->has("robot_pose")) {
    try {
      auto odom = map_state_->get_safe<nav_msgs::msg::Odometry>("robot_pose");
      const auto & p = odom.pose.pose.position;
      if (std::isfinite(p.x) && std::isfinite(p.y) &&
        rclcpp::Time(odom.header.stamp).nanoseconds())
      {
        map_estimate_ = odom;
        map_z_ = p.z;
      }
    } catch (const std::exception &) {
    }
  }

  const auto odom_now = odom_at(now);
  if (!odom_now) {
    return;
  }
  const auto yaw = imu_yaw(nav_state);

  if (!filter_.initialized()) {
    // From the map localizer's initial pose (or the last known one)
    auto amcl = amcl_measurement(*odom_now);
    if (!amcl && last_known_) {
      nav_msgs::msg::Odometry o;
      o.header = last_known_->header;
      o.pose = last_known_->pose;
      map_estimate_ = o;
      amcl = amcl_measurement(*odom_now);
    }
    if (amcl) {
      filter_.epoch(t, amcl, std::nullopt);
      last_epoch_ = t;
      start_time_ = t;
      last_odom_step_ = odom_now;
      last_imu_yaw_ = yaw;
    }
    return;
  }

  // The other odometries' poses since the last cycle
  {
    std::lock_guard<std::mutex> lock(odom_mutex_);
    for (const auto & o : odom_queue_) {
      filter_.add_odometry(o.k, o.t, o.pose);
    }
    odom_queue_.clear();
  }
  // Test: the localization is kidnapped (the filter and AMCL jump, the sensors do not)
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
    msg.pose.pose.position.z = out_z_.load();
    tf2::Quaternion qk;
    qk.setRPY(0.0, 0.0, at.z());
    msg.pose.pose.orientation = tf2::toMsg(qk);
    msg.pose.covariance[0] = msg.pose.covariance[7] = 0.05 * 0.05;
    msg.pose.covariance[35] = 0.02 * 0.02;
    map_state_->set("localizer.reset_pose", msg);
    RCLCPP_ERROR(get_node()->get_logger(), "TchLocalizer: TEST kidnapping by (%.1f, %.1f, %.2f)",
      jump.x(), jump.y(), jump.z());
  }
  // Prediction: the wheels' translation and the IMU's (or the odometry's) turn
  if (last_odom_step_) {
    const tf2::Transform d = last_odom_step_->inverseTimes(*odom_now);
    double d_yaw = yaw_of(d.getRotation());
    if (imu_heading_ && yaw && last_imu_yaw_) {
      d_yaw = wrap(*yaw - *last_imu_yaw_);
    }
    filter_.predict(t, Eigen::Vector2d(d.getOrigin().x(), d.getOrigin().y()), d_yaw);
  }
  last_odom_step_ = odom_now;
  last_imu_yaw_ = yaw;

  // An epoch at each new fix, or every epoch_period s without them
  const auto gnss = gnss_measurement(nav_state, *odom_now);
  if (gnss) {
    last_fix_epoch_ = t;
  }
  if (gnss || (t - last_fix_epoch_ >= 1.5 * epoch_period_ && t - last_epoch_ >= epoch_period_)) {
    report_ = filter_.epoch(t, amcl_measurement(*odom_now), gnss);
    last_epoch_ = t;
    if (report_.reanchored) {
      RCLCPP_WARN(
        get_node()->get_logger(), "TchLocalizer: filter re-anchored to the map localizer "
        "(consistent, converged, confirmed by the GNSS)");
    }
    if (report_.kidnap_reinit) {
      RCLCPP_ERROR(
        get_node()->get_logger(), "TchLocalizer: kidnapping: filter re-initialized from the "
        "GNSS (nothing held it)");
    }
  }
  reseed_map(nav_state, t);

  map_ok_rt_ = filter_.amcl_status() == tch::Status::kActive;
  {
    std::lock_guard<std::mutex> lock(target_mutex_);
    target_ = correction_from(filter_.pose(), *odom_now, filter_.output_covariance());
  }
  publish_status(now);

  // Diagnostic for the recovery system
  static const char * kStatus[] = {"active", "excluded", "re-seeded"};
  diagnostic_msgs::msg::DiagnosticStatus status;
  status.name = "localizer." + get_plugin_name();
  status.hardware_id = "localizer.tch";
  const double blind = filter_.time_without_source();
  status.message = std::string("map ") + kStatus[static_cast<int>(filter_.amcl_status())] +
    ", gnss " + kStatus[static_cast<int>(filter_.gnss_status())];
  status.level = diagnostic_msgs::msg::DiagnosticStatus::OK;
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
  nav_state.set("localizer.tch.amcl_status", static_cast<int>(filter_.amcl_status()));
  nav_state.set("localizer.tch.gnss_status", static_cast<int>(filter_.gnss_status()));
}

void
TchLocalizer::update_rt(NavState & nav_state)
{
  forward_inputs(nav_state, *map_state_);
  map_->internal_update_rt(*map_state_, true);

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
  // map localizer's height while it is in use and there is a surface there
  if (!std::isfinite(out_z_.load())) {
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
TchLocalizer::publish_status(const rclcpp::Time & now)
{
  if (map_estimate_ && map_pose_pub_->get_subscription_count() > 0) {
    geometry_msgs::msg::PoseWithCovarianceStamped msg;
    msg.header = map_estimate_->header;
    msg.pose = map_estimate_->pose;
    map_pose_pub_->publish(msg);
  }
  if (status_pub_->get_subscription_count() == 0) {
    return;
  }
  const auto x = filter_.pose();
  const auto P = filter_.output_covariance();
  const auto b = filter_.bias();
  const auto ca = filter_.amcl_increment_cov();
  const auto cg = filter_.gnss_increment_cov();
  const auto & r = report_;
  const auto src = filter_.sources();
  std_msgs::msg::Float64MultiArray msg;
  msg.data = {
    now.seconds(), static_cast<double>(filter_.amcl_status()),
    static_cast<double>(filter_.gnss_status()), r.fused_amcl ? 1.0 : 0.0,
    r.fused_gnss ? 1.0 : 0.0, r.q_amcl, r.q_gnss, r.q.size() > 3 ? r.q[1] : -1.0, r.q_slide,
    r.nis_amcl, r.nis_gnss,
    b.x(), b.y(), filter_.odom_scale(), std::sqrt(0.5 * (P(0, 0) + P(1, 1))),
    std::sqrt(P(2, 2)), ca(0, 0), ca(1, 1), cg(0, 0), cg(1, 1), filter_.odom_hat_ratio(),
    seed_score_, filter_.time_without_source(), out_z_.load(), r.t, x.x(), x.y(), x.z(),
    r.reanchored ? 1.0 : 0.0, r.kidnap_reinit ? 1.0 : 0.0, filter_.kidnap_suspected() ? 1.0 : 0.0,
    filter_.session_bias().x(), filter_.session_bias().y(), filter_.multipath_bias().x(),
    filter_.multipath_bias().y(), filter_.white_sigma(), filter_.multipath_sigma(),
    filter_.multipath_tau(), filter_.session_drift(), filter_.odom_rot_scale(),
    filter_.gnss_lag_estimate(), filter_.gnss_lag_se(), src[0].C(0, 0), src[0].C(1, 1),
    src[0].C(2, 2), src[0].resolved ? 1.0 : 0.0,
    !r.fused_odom.empty() && r.fused_odom[0] ? 1.0 : 0.0,
    src.size() > 3 ? src[1].C(0, 0) : -1.0, src.size() > 3 ? src[1].C(1, 1) : -1.0,
    src.size() > 3 ? src[1].C(2, 2) : -1.0};
  status_pub_->publish(msg);
}

}  // namespace easynav

#include "pluginlib/class_list_macros.hpp"
PLUGINLIB_EXPORT_CLASS(easynav::TchLocalizer, easynav::LocalizerMethodBase)
