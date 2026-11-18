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
/// \brief Switching the localizer plugin (AMCL <-> FusionLocalizer) with EasyNav's recovery system
/// and its run-time reconfiguration.
///
/// The three pieces talk through NavState only:
///  - LocalizationSourceEvaluator diagnoses (hardware_id "localizer.source") when the localizer in
///    use is not the right one for the GNSS conditions: the GNSS one under open sky, the map one
///    elsewhere. The diagnostic carries the localizer to switch to ("target").
///  - LocalizerSwitchMitigation handles it: it writes the request "localizer_switch.request".
///  - SwitchingRecoveryManager (DiagnosticRecoveryManager plus this request) turns it into
///    SystemActions::request_reconfigure() of localizer_node's "localizer_types", and keeps the
///    localizer in use in "localizer_switch.active" (NavState outlives the reconfiguration).
///
/// EasyNav reconfigures between cycles: every node goes active -> inactive -> unconfigured and
/// back, and the new localizer starts from the last pose the previous one left in NavState.

#ifndef EASYNAV_HYBRID_LOCALIZER__LOCALIZERSWITCHING_HPP_
#define EASYNAV_HYBRID_LOCALIZER__LOCALIZERSWITCHING_HPP_

#include <string>

#include "diagnostic_msgs/msg/diagnostic_status.hpp"
#include "rclcpp/rclcpp.hpp"

#include "easynav_diagnostic_recovery/DiagnosticRecoveryManager.hpp"
#include "easynav_diagnostic_recovery/RecoveryEvaluatorBase.hpp"
#include "easynav_diagnostic_recovery/RecoveryMitigationBase.hpp"

namespace easynav
{

/// @brief Diagnoses when the localizer in use does not suit the GNSS conditions.
class LocalizationSourceEvaluator : public easynav_diagnostic_recovery::RecoveryEvaluatorBase
{
public:
  void on_initialize() override;

protected:
  void update(NavState & nav_state) override;

private:
  std::string map_localizer_ {"amcl"};
  std::string gnss_localizer_ {"fusion"};
  double sigma_good_ {2.5};
  double sigma_bad_ {5.0};
  double time_on_ {5.0};
  double time_off_ {3.0};
  double max_age_ {3.0};
  double good_time_ {0.0};
  double bad_time_ {0.0};
  rclcpp::Time last_update_ {0, 0, RCL_ROS_TIME};
};

/// @brief Requests the switch to the localizer a "localizer.source" diagnostic asks for.
class LocalizerSwitchMitigation : public easynav_diagnostic_recovery::RecoveryMitigationBase
{
public:
  void on_initialize() override;
  bool can_handle(const diagnostic_msgs::msg::DiagnosticStatus & status) const override;

protected:
  void on_start(NavState & nav_state) override;
  easynav_diagnostic_recovery::RecoveryStatus on_cycle(NavState & nav_state) override;
};

/// @brief DiagnosticRecoveryManager that also applies "localizer_switch.request".
class SwitchingRecoveryManager : public easynav_diagnostic_recovery::DiagnosticRecoveryManager
{
protected:
  void update(NavState & nav_state) override;
};

}  // namespace easynav

#endif  // EASYNAV_HYBRID_LOCALIZER__LOCALIZERSWITCHING_HPP_
