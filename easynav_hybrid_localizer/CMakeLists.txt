cmake_minimum_required(VERSION 3.20)
project(easynav_hybrid_localizer)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(easynav_common REQUIRED)
find_package(easynav_core REQUIRED)
find_package(easynav_localizer REQUIRED)
find_package(easynav_sensors REQUIRED)
find_package(easynav_bonxai_maps_manager REQUIRED)
find_package(easynav_diagnostic_recovery REQUIRED)
find_package(navmap_core REQUIRED)
find_package(navmap_ros REQUIRED)
find_package(navmap_ros_interfaces REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(PCL REQUIRED COMPONENTS common io filters)
# GeographicLib installs FindGeographicLib.cmake to this non-standard location
set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "/usr/share/cmake/geographiclib/")
find_package(GeographicLib REQUIRED)

# Localizer plugin
add_library(${PROJECT_NAME} SHARED
  src/easynav_hybrid_localizer/HybridLocalizer.cpp
  src/easynav_hybrid_localizer/TchFilter.cpp
  src/easynav_hybrid_localizer/TchLocalizer.cpp
)
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
  ${GeographicLib_INCLUDE_DIRS}
)
target_link_libraries(${PROJECT_NAME} PUBLIC
  easynav_common::easynav_common
  easynav_core::easynav_core
  easynav_localizer::easynav_localizer
  easynav_sensors::easynav_sensors
  easynav_bonxai_maps_manager::easynav_bonxai_maps_manager
  navmap_core::navmap_core
  pluginlib::pluginlib
  rclcpp::rclcpp
  rclcpp_lifecycle::rclcpp_lifecycle
  tf2::tf2
  tf2_ros::tf2_ros
  Eigen3::Eigen
  ${GeographicLib_LIBRARIES}
  ${tf2_geometry_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${diagnostic_msgs_TARGETS}
  ${std_msgs_TARGETS}
)
# Localizer switching with the recovery system and the run-time reconfiguration
add_library(easynav_localizer_switching SHARED
  src/easynav_hybrid_localizer/LocalizerSwitching.cpp
)
target_include_directories(easynav_localizer_switching PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
)
target_link_libraries(easynav_localizer_switching PUBLIC
  easynav_common::easynav_common
  easynav_core::easynav_core
  easynav_sensors::easynav_sensors
  easynav_diagnostic_recovery::easynav_diagnostic_recovery
  pluginlib::pluginlib
  rclcpp::rclcpp
  ${sensor_msgs_TARGETS}
  ${diagnostic_msgs_TARGETS}
)

install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
install(TARGETS ${PROJECT_NAME} easynav_localizer_switching
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)
pluginlib_export_plugin_description_file(easynav_core easynav_hybrid_localizer_plugins.xml)
pluginlib_export_plugin_description_file(
  easynav_diagnostic_recovery easynav_hybrid_localizer_recovery_plugins.xml)

# Tools
add_executable(navmap_from_viewpoints src/tools/navmap_from_viewpoints.cpp)
target_include_directories(navmap_from_viewpoints PRIVATE ${PCL_INCLUDE_DIRS})
target_link_libraries(navmap_from_viewpoints
  navmap_core::navmap_core
  navmap_ros::navmap_ros
  ${navmap_ros_interfaces_TARGETS}
  ${PCL_LIBRARIES}
)

add_executable(sensor_conditioner src/tools/sensor_conditioner.cpp)
target_link_libraries(sensor_conditioner
  rclcpp::rclcpp
  tf2::tf2
  ${sensor_msgs_TARGETS}
)

# TchFilter offline, on recorded inputs (no ROS)
add_executable(tch_replay
  src/tools/tch_replay.cpp
  src/easynav_hybrid_localizer/TchFilter.cpp
)
target_include_directories(tch_replay PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tch_replay Eigen3::Eigen)

install(TARGETS navmap_from_viewpoints sensor_conditioner tch_replay
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS scripts/lidar_odometry.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY config launch maps
  DESTINATION share/${PROJECT_NAME}
)

ament_export_include_directories("include/${PROJECT_NAME}")
ament_export_libraries(${PROJECT_NAME} easynav_localizer_switching)
ament_export_targets(export_${PROJECT_NAME})
ament_export_dependencies(
  easynav_common easynav_core easynav_localizer easynav_sensors easynav_bonxai_maps_manager
  easynav_diagnostic_recovery
  navmap_core pluginlib rclcpp rclcpp_lifecycle tf2 tf2_ros tf2_geometry_msgs geometry_msgs
  nav_msgs sensor_msgs diagnostic_msgs std_msgs Eigen3)

ament_package()
