# Copyright 2026 Intelligent Robotics Lab
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""EasyNav with an indoor/outdoor localization configuration, plus the sensor conditioner.

    ros2 launch easynav_hybrid_localizer hybrid_localizer.launch.py localizer:=hybrid

localizer: hybrid (HybridLocalizer), amcl, fusion or switch (recovery-based switching).
dataset: empty for the URJC bags, or an i2Nav-Robot sequence (e.g. building01, parking00): its
configuration in config/i2nav (sensors, maps, GNSS origin, initial pose).
Replaying a bag: play it with --clock (use_sim_time is on in the configuration files).
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_nodes(context):
    share = get_package_share_directory('easynav_hybrid_localizer')
    config = os.path.join(share, 'config')
    localizer = LaunchConfiguration('localizer').perform(context)
    gyro_yaw = LaunchConfiguration('imu_gyro_yaw').perform(context).lower() == 'true'
    indoor_map = LaunchConfiguration('indoor_map').perform(context).lower() == 'true'
    dataset = LaunchConfiguration('dataset').perform(context)

    if dataset:
        params = [os.path.join(config, 'i2nav', 'common.params.yaml')]
    else:
        params = [os.path.join(config, 'common.params.yaml')]
    if localizer == 'hybrid':
        # The hosted localizers keep their usual parameters
        params += [os.path.join(config, 'amcl.params.yaml'),
                   os.path.join(config, 'fusion.params.yaml')]
    params.append(os.path.join(config, localizer + '.params.yaml'))
    if gyro_yaw:
        params.append(os.path.join(config, 'imu_gyro_yaw.params.yaml'))
    if indoor_map and not dataset:
        params.append(os.path.join(config, 'indoor_map.params.yaml'))
    if dataset:
        params += [os.path.join(config, 'i2nav', 'overrides.params.yaml'),
                   os.path.join(config, 'i2nav', dataset + '.params.yaml')]
        if indoor_map:
            params.append(os.path.join(config, 'i2nav', dataset + '_indoor_map.params.yaml'))

    return [
        Node(
            package='easynav_hybrid_localizer', executable='sensor_conditioner',
            output='screen',
            parameters=[{'use_sim_time': True, 'imu.enabled': gyro_yaw}]),
        Node(
            package='easynav_system', executable='system_main', output='screen',
            parameters=params),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'localizer', default_value='hybrid',
            description='hybrid, amcl, fusion or switch'),
        DeclareLaunchArgument(
            'imu_gyro_yaw', default_value='true',
            description='Give the localizers the IMU with the yaw integrated from the gyro'),
        DeclareLaunchArgument(
            'indoor_map', default_value='false',
            description='Use the 3D map of the indoor scans only'),
        DeclareLaunchArgument(
            'dataset', default_value='',
            description='Empty (URJC bags) or an i2Nav-Robot sequence: building01, parking00...'),
        OpaqueFunction(function=generate_nodes),
    ])
