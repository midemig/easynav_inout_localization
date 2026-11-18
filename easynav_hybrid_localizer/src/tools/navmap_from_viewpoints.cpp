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
/// \brief Builds the NavMap and the Bonxai cloud of a mapping run from a cloud whose points keep
/// the position of the sensor that saw them (pcl::PointWithViewpoint).
///
/// - NavMap: navmap_ros::from_points() with viewpoints (free-space carving and faces seen only
///   from below dropped).
/// - Bonxai: one point (the centroid) per occupied voxel of the cloud cleaned with free-space
///   carving only: ceilings stay, as they are obstacles in 3D and help the AMCL.

#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>

#include "pcl/filters/voxel_grid.h"
#include "pcl/io/pcd_io.h"
#include "pcl/point_cloud.h"
#include "pcl/point_types.h"

#include "navmap_ros/conversions.hpp"
#include "navmap_ros/navmap_io.hpp"

namespace
{

struct Args
{
  std::string input;
  std::string navmap;
  std::string bonxai;
  navmap_ros::BuildParams params;
  float bonxai_voxel {0.2f};
  std::string check_map;    // --check-route: NavMap to check
  std::string check_route;  // CSV of x y z ground positions
  std::string export_obj;   // --check-map's NavMap as a Wavefront OBJ (e.g. a simulator's ground)
};

bool parse_args(int argc, char * argv[], Args & args)
{
  args.params.resolution = 0.3f;
  args.params.max_dz = 0.35f;
  args.params.max_slope_deg = 40.0f;
  args.params.max_hole_area = 10.0f;
  args.params.min_surface_area = 4.0f;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (i + 1 >= argc) {
      std::cerr << "Missing value for " << arg << "\n";
      return false;
    }
    const std::string value = argv[++i];
    if (arg == "--input") {
      args.input = value;
    } else if (arg == "--navmap") {
      args.navmap = value;
    } else if (arg == "--bonxai") {
      args.bonxai = value;
    } else if (arg == "--resolution") {
      args.params.resolution = std::stof(value);
    } else if (arg == "--max-dz") {
      args.params.max_dz = std::stof(value);
    } else if (arg == "--max-slope-deg") {
      args.params.max_slope_deg = std::stof(value);
    } else if (arg == "--max-hole-area") {
      args.params.max_hole_area = std::stof(value);
    } else if (arg == "--min-surface-area") {
      args.params.min_surface_area = std::stof(value);
    } else if (arg == "--bonxai-voxel") {
      args.bonxai_voxel = std::stof(value);
    } else if (arg == "--check-map") {
      args.check_map = value;
    } else if (arg == "--check-route") {
      args.check_route = value;
    } else if (arg == "--export-obj") {
      args.export_obj = value;
    } else {
      std::cerr << "Unknown argument " << arg << "\n";
      return false;
    }
  }
  if (!args.check_map.empty()) {
    return !args.check_route.empty() || !args.export_obj.empty();
  }
  return !args.input.empty() && (!args.navmap.empty() || !args.bonxai.empty());
}

/// Fraction of a route (ground positions) on the map, and on which surfaces.
int check_route(const Args & args)
{
  navmap::NavMap nm;
  if (!navmap_ros::io::load_from_file(args.check_map, nm)) {
    std::cerr << "Unable to read " << args.check_map << "\n";
    return 1;
  }
  std::ifstream in(args.check_route);
  std::string line;
  std::size_t total = 0, on_map = 0;
  std::map<std::size_t, std::size_t> per_surface;
  double sum_dz = 0.0, sum_signed_dz = 0.0;
  long last_surface = -2;
  navmap::NavMap::LocateOpts opts;
  opts.height_eps = 0.5f;
  while (std::getline(in, line)) {
    std::istringstream ss(line);
    float x, y, z;
    if (!(ss >> x >> y >> z)) {continue;}
    ++total;
    std::size_t sidx;
    navmap::NavCelId cid;
    Eigen::Vector3f bary, hit;
    long surface = -1;
    if (nm.locate_navcel(Eigen::Vector3f(x, y, z), sidx, cid, bary, &hit, opts)) {
      ++on_map;
      ++per_surface[sidx];
      sum_dz += std::abs(hit.z() - z);
      sum_signed_dz += hit.z() - z;
      surface = static_cast<long>(sidx);
    }
    if (surface != last_surface) {
      std::cout << "  #" << total - 1 << " (" << x << ", " << y << ", " << z << "): " <<
      (surface < 0 ? std::string("off the map") : "surface " + std::to_string(surface)) << "\n";
      last_surface = surface;
    }
  }
  std::cout << "Route: " << on_map << " of " << total << " positions on the map (" <<
    (total ? 100.0 * on_map / total : 0.0) << " %), mean |dz| " <<
    (on_map ? sum_dz / on_map : 0.0) << " m, mean map - route " <<
    (on_map ? sum_signed_dz / on_map : 0.0) << " m\n";
  for (const auto & [s, n] : per_surface) {
    std::cout << "  surface " << s << ": " << n << " positions\n";
  }
  return 0;
}

/// The NavMap's triangles (all surfaces) as a Wavefront OBJ, one group per surface.
int export_obj(const Args & args)
{
  navmap::NavMap nm;
  if (!navmap_ros::io::load_from_file(args.check_map, nm)) {
    std::cerr << "Unable to read " << args.check_map << "\n";
    return 1;
  }
  std::ofstream out(args.export_obj);
  out << "# " << args.check_map << ": " << nm.navcels.size() << " navcels\n";
  for (std::size_t i = 0; i < nm.positions.size(); ++i) {
    out << "v " << nm.positions.x[i] << " " << nm.positions.y[i] << " " << nm.positions.z[i] << "\n";
  }
  for (std::size_t s = 0; s < nm.surfaces.size(); ++s) {
    out << "g surface_" << s << "\n";
    for (const auto cid : nm.surfaces[s].navcels) {
      const auto & c = nm.navcels[cid];
      out << "f " << c.v[0] + 1 << " " << c.v[1] + 1 << " " << c.v[2] + 1 << "\n";
    }
  }
  std::cout << "Wrote " << args.export_obj << ": " << nm.positions.size() << " vertices, " <<
    nm.navcels.size() << " triangles, " << nm.surfaces.size() << " surfaces\n";
  return 0;
}

}  // namespace

int main(int argc, char * argv[])
{
  Args args;
  const bool args_ok = parse_args(argc, argv, args);
  if (args_ok && !args.check_map.empty()) {
    if (!args.export_obj.empty() && export_obj(args) != 0) {
      return 1;
    }
    return args.check_route.empty() ? 0 : check_route(args);
  }
  if (!args_ok) {
    std::cerr << "usage: navmap_from_viewpoints --input <cloud_with_viewpoints.pcd> "
      "[--navmap <map.navmap>] [--bonxai <bonxai.pcd>] [--resolution 0.3] [--max-dz 0.35] "
      "[--max-slope-deg 40] [--max-hole-area 10] [--min-surface-area 4] [--bonxai-voxel 0.2]\n"
      "       navmap_from_viewpoints --check-map <map.navmap> [--check-route <route.txt>] "
      "[--export-obj <ground.obj>]\n";
    return 1;
  }

  pcl::PointCloud<pcl::PointWithViewpoint> cloud;
  if (pcl::io::loadPCDFile<pcl::PointWithViewpoint>(args.input, cloud) != 0) {
    std::cerr << "Unable to read " << args.input << "\n";
    return 1;
  }
  std::cout << "Loaded " << cloud.size() << " points with viewpoints\n";

  if (!args.navmap.empty()) {
    navmap_ros_interfaces::msg::NavMap msg;
    const navmap::NavMap nm = navmap_ros::from_points(cloud, msg, args.params);
    std::cout << "NavMap: " << nm.navcels.size() << " navcels, " << nm.surfaces.size() <<
      " surfaces\n";
    if (!navmap_ros::io::save_to_file(nm, args.navmap)) {
      std::cerr << "Unable to write " << args.navmap << "\n";
      return 1;
    }
  }

  if (!args.bonxai.empty()) {
    navmap_ros::BuildParams carve_only = args.params;
    carve_only.drop_seen_from_below = false;
    carve_only.carve_voxel = args.bonxai_voxel;
    navmap_ros::ViewpointFilterStats stats;
    const auto cleaned = navmap_ros::filter_with_viewpoints(cloud, carve_only, &stats);
    std::cout << "Bonxai: " << stats.carved << " of " << stats.input << " points carved\n";

    pcl::PointCloud<pcl::PointXYZ>::Ptr in(new pcl::PointCloud<pcl::PointXYZ>(cleaned));
    pcl::PointCloud<pcl::PointXYZ> voxels;
    pcl::VoxelGrid<pcl::PointXYZ> grid;
    grid.setInputCloud(in);
    grid.setLeafSize(args.bonxai_voxel, args.bonxai_voxel, args.bonxai_voxel);
    grid.filter(voxels);
    std::cout << "Bonxai: " << voxels.size() << " occupied voxels of " << args.bonxai_voxel <<
      " m\n";
    if (pcl::io::savePCDFileBinary(args.bonxai, voxels) != 0) {
      std::cerr << "Unable to write " << args.bonxai << "\n";
      return 1;
    }
  }
  return 0;
}
