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
/// \brief Fixes the inputs of a robot whose drivers publish data the localizers cannot use as is.
///
/// - GNSS: the receiver's clock is not synchronized (the stamps of the Summit XL's NavSatFix are
///   93 s behind the rest of the robot), and robot_localization drops measurements older than its
///   state. The fix is republished stamped with its reception time (`gnss.stamp_offset` seconds
///   earlier, its latency).
/// - IMU (optional): the absolute yaw of the orientation jumps tens of degrees indoors (a
///   magnetometer disturbed by the building). The IMU is republished with the same roll and pitch
///   and the yaw integrated from the gyro, which only drifts slowly.

#include <cmath>
#include <memory>
#include <optional>
#include <string>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "sensor_msgs/msg/nav_sat_fix.hpp"
#include "tf2/LinearMath/Matrix3x3.hpp"
#include "tf2/LinearMath/Quaternion.hpp"

namespace easynav
{

class SensorConditioner : public rclcpp::Node
{
public:
  explicit SensorConditioner(const rclcpp::NodeOptions & options = rclcpp::NodeOptions())
  : Node("sensor_conditioner", options)
  {
    const auto gnss_in = declare_parameter<std::string>("gnss.input", "/gps/fix");
    const auto gnss_out = declare_parameter<std::string>("gnss.output", "/gps/fix_restamped");
    gnss_offset_ = declare_parameter<double>("gnss.stamp_offset", 0.0);
    const bool imu_enabled = declare_parameter<bool>("imu.enabled", false);
    const auto imu_in = declare_parameter<std::string>("imu.input", "/imu/data");
    const auto imu_out = declare_parameter<std::string>("imu.output", "/imu/data_gyro_yaw");

    gnss_pub_ = create_publisher<sensor_msgs::msg::NavSatFix>(gnss_out, rclcpp::QoS(10));
    gnss_sub_ = create_subscription<sensor_msgs::msg::NavSatFix>(
      gnss_in, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::NavSatFix::UniquePtr msg) {
        msg->header.stamp = now() - rclcpp::Duration::from_seconds(gnss_offset_);
        gnss_pub_->publish(std::move(msg));
      });

    if (imu_enabled) {
      imu_pub_ = create_publisher<sensor_msgs::msg::Imu>(imu_out, rclcpp::QoS(10));
      imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
        imu_in, rclcpp::SensorDataQoS(),
        std::bind(&SensorConditioner::imu_callback, this, std::placeholders::_1));
    }
  }

private:
  void imu_callback(sensor_msgs::msg::Imu::UniquePtr msg)
  {
    const rclcpp::Time stamp(msg->header.stamp);
    tf2::Quaternion q(
      msg->orientation.x, msg->orientation.y, msg->orientation.z, msg->orientation.w);
    if (q.length2() < 1e-12) {
      return;
    }
    q.normalize();
    double roll, pitch, yaw;
    tf2::Matrix3x3(q).getRPY(roll, pitch, yaw);

    if (!last_stamp_) {
      gyro_yaw_ = yaw;  // Starts where the IMU was: only its changes matter
    } else {
      const double dt = (stamp - *last_stamp_).seconds();
      if (dt > 0.0 && dt < 1.0) {
        // The rate of turn about the vertical, from the body rates (roll and pitch kept)
        const double wz = (std::sin(roll) * msg->angular_velocity.y +
          std::cos(roll) * msg->angular_velocity.z) / std::max(std::cos(pitch), 1e-3);
        gyro_yaw_ = std::remainder(gyro_yaw_ + wz * dt, 2.0 * M_PI);
      }
    }
    last_stamp_ = stamp;

    tf2::Quaternion out;
    out.setRPY(roll, pitch, gyro_yaw_);
    msg->orientation.x = out.x();
    msg->orientation.y = out.y();
    msg->orientation.z = out.z();
    msg->orientation.w = out.w();
    imu_pub_->publish(std::move(msg));
  }

  double gnss_offset_ {0.0};
  double gyro_yaw_ {0.0};
  std::optional<rclcpp::Time> last_stamp_;

  rclcpp::Publisher<sensor_msgs::msg::NavSatFix>::SharedPtr gnss_pub_;
  rclcpp::Subscription<sensor_msgs::msg::NavSatFix>::SharedPtr gnss_sub_;
  rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr imu_pub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
};

}  // namespace easynav

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<easynav::SensorConditioner>());
  rclcpp::shutdown();
  return 0;
}
