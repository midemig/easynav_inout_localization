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
/// \brief Implementation of the localizer switching recovery plugins.

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "rcl_interfaces/msg/log.hpp"
#include "sensor_msgs/msg/nav_sat_fix.hpp"
#include "sensor_msgs/msg/nav_sat_status.hpp"

#include "easynav_common/Parameters.hpp"
#include "easynav_core/SystemActions.hpp"
#include "easynav_sensors/types/GNSSPerception.hpp"

#include "easynav_hybrid_localizer/LocalizerSwitching.hpp"

namespace easynav
{

namespace
{

constexpr char kHardwareId[] = "localizer.source";
constexpr char kActiveKey[] = "localizer_switch.active";
constexpr char kRequestKey[] = "localizer_switch.request";

std::string value_of(const diagnostic_msgs::msg::DiagnosticStatus & status, const std::string & key)
{
  for (const auto & kv : status.values) {
    if (kv.key == key) {
      return kv.value;
    }
  }
  return "";
}

}  // namespace

// ---------------------------------------------------------------- LocalizationSourceEvaluator

void
LocalizationSourceEvaluator::on_initialize()
{
  auto node = get_node();
  const std::string & name = get_plugin_name();
  auto param = [&](const std::string & key, auto & value) {
      easynav::declare_parameter_if_absent(*node, name + "." + key, value);
      node->get_parameter(name + "." + key, value);
    };
  param("map_localizer", map_localizer_);
  param("gnss_localizer", gnss_localizer_);
  param("sigma_good", sigma_good_);
  param("sigma_bad", sigma_bad_);
  param("time_on", time_on_);
  param("time_off", time_off_);
  param("max_age", max_age_);
}

void
LocalizationSourceEvaluator::update(NavState & nav_state)
{
  using diagnostic_msgs::msg::DiagnosticStatus;
  const auto now = get_node()->now();
  const double dt = last_update_.nanoseconds() ?
    std::clamp((now - last_update_).seconds(), 0.0, 1.0) : 0.0;
  last_update_ = now;

  // The GNSS conditions: the receiver's reported deviation and the age of its fix
  double sigma = std::numeric_limits<double>::infinity();
  bool fresh = false;
  if (nav_state.has_group("gnss")) {
    const auto keys = nav_state.get_group_keys("gnss");
    if (!keys.empty() && nav_state.has(keys.front())) {
      const auto fix = nav_state.get_safe<GNSSPerception>(keys.front()).data;
      const rclcpp::Time stamp(fix.header.stamp, now.get_clock_type());
      fresh = fix.status.status >= sensor_msgs::msg::NavSatStatus::STATUS_FIX &&
        stamp.nanoseconds() > 0 && (now - stamp).seconds() < max_age_;
      if (fresh && fix.position_covariance_type !=
        sensor_msgs::msg::NavSatFix::COVARIANCE_TYPE_UNKNOWN)
      {
        sigma = std::sqrt(std::max(fix.position_covariance[0], fix.position_covariance[4]));
      }
    }
  }
  good_time_ = (fresh && sigma <= sigma_good_) ? good_time_ + dt : 0.0;
  bad_time_ = (!fresh || sigma >= sigma_bad_) ? bad_time_ + dt : 0.0;

  const std::string active = nav_state.has(kActiveKey) ?
    nav_state.get<std::string>(kActiveKey) : map_localizer_;

  DiagnosticStatus status;
  status.name = get_plugin_name();
  status.hardware_id = kHardwareId;
  status.level = DiagnosticStatus::OK;
  status.message = "localizer [" + active + "] suits the GNSS conditions";
  std::string target;
  if (active != gnss_localizer_ && good_time_ >= time_on_) {
    target = gnss_localizer_;
    status.message = "good GNSS for " + std::to_string(good_time_) + " s: switch to [" +
      target + "]";
  } else if (active == gnss_localizer_ && bad_time_ >= time_off_) {
    target = map_localizer_;
    status.message = "no usable GNSS for " + std::to_string(bad_time_) + " s: switch to [" +
      target + "]";
  }
  if (!target.empty()) {
    status.level = DiagnosticStatus::ERROR;
    diagnostic_msgs::msg::KeyValue kv;
    kv.key = "target";
    kv.value = target;
    status.values.push_back(kv);
  }
  diagnostic_msgs::msg::KeyValue sigma_kv;
  sigma_kv.key = "gnss_sigma";
  sigma_kv.value = std::to_string(sigma);
  status.values.push_back(sigma_kv);
  publish_diagnostic(nav_state, status);
}

// ---------------------------------------------------------------- LocalizerSwitchMitigation

void
LocalizerSwitchMitigation::on_initialize()
{
}

bool
LocalizerSwitchMitigation::can_handle(const diagnostic_msgs::msg::DiagnosticStatus & status) const
{
  return status.hardware_id == kHardwareId &&
         status.level >= diagnostic_msgs::msg::DiagnosticStatus::ERROR &&
         !value_of(status, "target").empty();
}

void
LocalizerSwitchMitigation::on_start(NavState & nav_state)
{
  // The diagnostic that selected us is in the "diagnostics" group
  std::string target;
  if (nav_state.has_group("diagnostics")) {
    for (const auto & key : nav_state.get_group_keys("diagnostics")) {
      if (!nav_state.has(key)) {
        continue;
      }
      try {
        const auto status = nav_state.get_safe<diagnostic_msgs::msg::DiagnosticStatus>(key);
        if (can_handle(status)) {
          target = value_of(status, "target");
          break;
        }
      } catch (const std::exception &) {
      }
    }
  }
  if (target.empty()) {
    return;
  }
  report(
    nav_state, rcl_interfaces::msg::Log::WARN,
    "LocalizerSwitchMitigation [" + get_plugin_name() + "]: switching the localizer to [" +
    target + "]");
  nav_state.set(kRequestKey, target);
}

easynav_diagnostic_recovery::RecoveryStatus
LocalizerSwitchMitigation::on_cycle(NavState & nav_state)
{
  const bool pending = nav_state.has(kRequestKey) &&
    !nav_state.get<std::string>(kRequestKey).empty();
  return pending ? easynav_diagnostic_recovery::RecoveryStatus::RUNNING :
         easynav_diagnostic_recovery::RecoveryStatus::SUCCEEDED;
}

// ---------------------------------------------------------------- SwitchingRecoveryManager

void
SwitchingRecoveryManager::update(NavState & nav_state)
{
  DiagnosticRecoveryManager::update(nav_state);

  if (!nav_state.has(kRequestKey)) {
    return;
  }
  const std::string target = nav_state.get<std::string>(kRequestKey);
  if (target.empty()) {
    return;
  }
  nav_state.set(kRequestKey, std::string());
  const std::vector<ParameterChange> changes {
    {"localizer_node", rclcpp::Parameter("localizer_types", std::vector<std::string>{target})}};
  if (request_reconfigure(changes, "switch the localizer to [" + target + "]")) {
    nav_state.set(kActiveKey, target);
  } else {
    RCLCPP_ERROR(
      get_node()->get_logger(), "SwitchingRecoveryManager: switch to [%s] rejected",
      target.c_str());
  }
}

}  // namespace easynav

#include "pluginlib/class_list_macros.hpp"
PLUGINLIB_EXPORT_CLASS(
  easynav::LocalizationSourceEvaluator, easynav_diagnostic_recovery::RecoveryEvaluatorBase)
PLUGINLIB_EXPORT_CLASS(
  easynav::LocalizerSwitchMitigation, easynav_diagnostic_recovery::RecoveryMitigationBase)
PLUGINLIB_EXPORT_CLASS(easynav::SwitchingRecoveryManager, easynav::RecoveryManagerBase)
