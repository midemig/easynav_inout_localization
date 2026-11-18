cmake_minimum_required(VERSION 3.20)
project(easynav_source_arbiter)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(easynav_common REQUIRED)
find_package(easynav_core REQUIRED)
find_package(easynav_localizer REQUIRED)
find_package(easynav_sensors REQUIRED)
find_package(easynav_bonxai_maps_manager REQUIRED)
find_package(navmap_core REQUIRED)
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
# GeographicLib installs FindGeographicLib.cmake to this non-standard location
set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "/usr/share/cmake/geographiclib/")
find_package(GeographicLib REQUIRED)

# The arbiter's core: ROS-free
add_library(arbiter_filter STATIC src/easynav_source_arbiter/ArbiterFilter.cpp)
set_target_properties(arbiter_filter PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(arbiter_filter PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
)
target_link_libraries(arbiter_filter PUBLIC Eigen3::Eigen)

# The localizer plugin
add_library(${PROJECT_NAME} SHARED src/easynav_source_arbiter/SourceArbiter.cpp)
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
  ${GeographicLib_INCLUDE_DIRS}
)
target_link_libraries(${PROJECT_NAME} PUBLIC
  arbiter_filter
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
  ${GeographicLib_LIBRARIES}
  ${tf2_geometry_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${diagnostic_msgs_TARGETS}
  ${std_msgs_TARGETS}
)
pluginlib_export_plugin_description_file(easynav_core easynav_source_arbiter_plugins.xml)

# Offline replay of recorded inputs
add_executable(arbiter_replay src/tools/arbiter_replay.cpp)
target_link_libraries(arbiter_replay arbiter_filter)

install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
install(TARGETS arbiter_filter ${PROJECT_NAME} EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(TARGETS arbiter_replay RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_arbiter_filter test/test_arbiter_filter.cpp)
  target_link_libraries(test_arbiter_filter arbiter_filter)
endif()

ament_export_include_directories(include/${PROJECT_NAME})
ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(easynav_common easynav_core easynav_localizer easynav_sensors
  navmap_core pluginlib rclcpp tf2 tf2_ros Eigen3)
ament_package()
