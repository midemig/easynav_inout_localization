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
/// \brief arbiter_replay: runs ArbiterFilter offline on recorded inputs, an events file with one
/// line per input in time order (datasets/i2nav_tools/analysis/tch_data.py writes it):
///   "# antenna <lx> <ly>"                         header: the GNSS antenna offset
///   O,t,x,y,yaw                                   odometry pose (odom frame)
///   H,t,yaw                                       heading source (IMU)
///   A,t,x,y,yaw,c00..c22[,quality]                map localizer (AMCL) estimate, covariance, quality
///   G,t,x,y,sx,sy                                 GNSS antenna position (map frame), deviations
///   L,t,x,y,yaw                                   LiDAR odometry pose (its own frame)
///   U,t,x,y,sx,sy                                 UWB position (map frame), deviations
/// Sources: amcl (anchor), gnss (biased), and optionally lidar (relative) and uwb (biased).
/// Writes <out>_pose.csv (10 Hz) and <out>_epochs.csv.
///
/// usage: arbiter_replay <events.csv> <out prefix> [key=value ...]
///   heading=imu|odom, lidar=0|1, uwb=0|1, gnss=0|1, amcl=0|1, epoch=gnss|uwb|1s,
///   kidnap_at=<s> kidnap_dx= kidnap_dy= kidnap_dyaw=, any Params field by name, and
///   <source>.<field> for the source settings (e.g. gnss.max_sigma=4 lidar.fuse=1)

#include <cmath>
#include <cstdio>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "Eigen/Geometry"

#include "easynav_source_arbiter/ArbiterFilter.hpp"

using easynav::arbiter::ArbiterFilter;
using easynav::arbiter::Measurement;
using easynav::arbiter::Params;
using easynav::arbiter::SourceConfig;
using easynav::arbiter::Status;

namespace
{

double wrap(double a)
{
  return std::remainder(a, 2.0 * M_PI);
}

struct Odom
{
  double t, x, y, yaw;
};

Eigen::Vector3d relative(const Odom & a, const Odom & b)
{
  const double c = std::cos(a.yaw), s = std::sin(a.yaw);
  const double dx = b.x - a.x, dy = b.y - a.y;
  return {c * dx + s * dy, -s * dx + c * dy, wrap(b.yaw - a.yaw)};
}

bool set_param(Params & p, const std::string & k, double v)
{
  std::map<std::string, double *> d = {
    {"odom_long_var", &p.odom_long_var}, {"odom_lat_var", &p.odom_lat_var},
    {"odom_rotation_var", &p.odom_rotation_var}, {"heading_drift_var", &p.heading_drift_var},
    {"odom_scale_sigma", &p.odom_scale_sigma}, {"odom_scale_warmup", &p.odom_scale_warmup},
    {"odom_prior_weight", &p.odom_prior_weight}, {"initial_sigma", &p.initial_sigma},
    {"initial_yaw_sigma", &p.initial_yaw_sigma}, {"min_motion", &p.min_motion},
    {"min_increment_sigma", &p.min_increment_sigma},
    {"min_increment_yaw_sigma", &p.min_increment_yaw_sigma},
    {"min_relative_sigma", &p.min_relative_sigma},
    {"min_relative_yaw_sigma", &p.min_relative_yaw_sigma}, {"hysteresis", &p.hysteresis},
    {"slide_lag", &p.slide_lag}, {"gate2", &p.gate2}, {"gate3", &p.gate3},
    {"gate2_readmit", &p.gate2_readmit}, {"gate3_readmit", &p.gate3_readmit},
    {"max_gap", &p.max_gap}, {"seed_max_sigma", &p.seed_max_sigma},
    {"seed_period", &p.seed_period}, {"seed_timeout", &p.seed_timeout},
    {"seed_converged_sigma", &p.seed_converged_sigma}, {"seed_inflation", &p.seed_inflation},
    {"kidnap_time", &p.kidnap_time}, {"kidnap_max_sigma", &p.kidnap_max_sigma},
    {"kidnap_gate", &p.kidnap_gate}};
  std::map<std::string, int *> i = {
    {"window", &p.window}, {"slow_window", &p.slow_window}, {"min_samples", &p.min_samples},
    {"fail_window", &p.fail_window}, {"fail_count", &p.fail_count}, {"ok_count", &p.ok_count}};
  if (d.count(k)) {
    *d[k] = v;
    return true;
  }
  if (i.count(k)) {
    *i[k] = static_cast<int>(v);
    return true;
  }
  if (k == "kidnap_by_plausibility") {
    p.kidnap_by_plausibility = v != 0.0;
    return true;
  }
  if (k == "track_bias_without_anchor") {
    p.track_bias_without_anchor = v != 0.0;
    return true;
  }
  return false;
}

bool set_source(SourceConfig & c, const std::string & k, double v)
{
  std::map<std::string, double *> d = {
    {"bias_sigma", &c.bias_sigma}, {"bias_drift", &c.bias_drift},
    {"multipath_sigma", &c.multipath_sigma}, {"multipath_tau", &c.multipath_tau},
    {"min_sigma", &c.min_sigma},
    {"min_yaw_sigma", &c.min_yaw_sigma}, {"max_sigma", &c.max_sigma},
    {"quality_min", &c.quality_min}, {"jitter_max", &c.jitter_max},
    {"quality_good", &c.quality_good}};
  if (d.count(k)) {
    *d[k] = v;
    return true;
  }
  if (k == "fuse") {
    c.fuse = v != 0.0;
    return true;
  }
  return false;
}

}  // namespace

int main(int argc, char ** argv)
{
  if (argc < 3) {
    std::cerr << "usage: arbiter_replay <events.csv> <out prefix> [key=value ...]\n";
    return 1;
  }
  Params params;
  params.kidnap_by_plausibility = true;    // no anchor to take hints offline
  bool imu_heading = true;
  std::map<std::string, bool> use = {{"amcl", true}, {"gnss", true}, {"lidar", false},
    {"uwb", false}};
  std::string epoch_by = "gnss";
  double kidnap_at = -1.0;
  Eigen::Vector3d kidnap(0.0, 0.0, 0.0);

  // The sources this tool knows (the plugin takes them from its configuration)
  std::map<std::string, SourceConfig> known;
  {
    SourceConfig a;
    a.name = "amcl";
    a.anchor = true;
    a.sensor = "lidar";
    known["amcl"] = a;
    SourceConfig g;
    g.name = "gnss";
    g.bias = true;
    g.has_yaw = false;
    g.bias_sigma = 2.0;
    g.bias_drift = 1e-5;
    g.multipath_sigma = 1.5;
    g.multipath_tau = 60.0;
    g.min_sigma = 0.03;
    g.max_sigma = 4.0;
    known["gnss"] = g;
    SourceConfig l;
    l.name = "lidar";
    l.absolute = false;
    l.sensor = "lidar";
    known["lidar"] = l;
    SourceConfig u;
    u.name = "uwb";
    u.bias = true;
    u.has_yaw = false;
    u.bias_sigma = 0.3;
    u.bias_drift = 1e-6;
    u.multipath_sigma = 0.3;
    u.multipath_tau = 10.0;
    u.min_sigma = 0.03;
    u.max_sigma = 1.0;
    known["uwb"] = u;
  }

  for (int a = 3; a < argc; ++a) {
    const std::string arg = argv[a];
    const auto eq = arg.find('=');
    if (eq == std::string::npos) {
      continue;
    }
    const std::string k = arg.substr(0, eq), v = arg.substr(eq + 1);
    const auto dot = k.find('.');
    if (k == "heading") {
      imu_heading = (v == "imu");
    } else if (use.count(k)) {
      use[k] = std::stod(v) != 0.0;
    } else if (k == "epoch") {
      epoch_by = v;
    } else if (k == "kidnap_at") {
      kidnap_at = std::stod(v);
    } else if (k == "kidnap_dx") {
      kidnap.x() = std::stod(v);
    } else if (k == "kidnap_dy") {
      kidnap.y() = std::stod(v);
    } else if (k == "kidnap_dyaw") {
      kidnap.z() = std::stod(v);
    } else if (dot != std::string::npos && known.count(k.substr(0, dot))) {
      if (!set_source(known[k.substr(0, dot)], k.substr(dot + 1), std::stod(v))) {
        std::cerr << "unknown source setting " << k << "\n";
        return 1;
      }
    } else if (!set_param(params, k, std::stod(v))) {
      std::cerr << "unknown parameter " << k << "\n";
      return 1;
    }
  }

  std::ifstream in(argv[1]);
  std::string line;
  std::getline(in, line);
  {
    std::istringstream hs(line);
    std::string hash, word;
    double lx = 0.0, ly = 0.0;
    hs >> hash >> word >> lx >> ly;
    known["gnss"].lever = {lx, ly};
  }
  std::vector<SourceConfig> cfg;
  std::map<std::string, std::size_t> index;
  for (const char * name : {"amcl", "gnss", "lidar", "uwb"}) {
    if (use[name]) {
      index[name] = cfg.size();
      cfg.push_back(known[name]);
    }
  }
  ArbiterFilter filter(params, cfg);
  const std::size_t ns = cfg.size();
  auto idx = [&](const std::string & n) {
      return index.count(n) ? static_cast<int>(index[n]) : -1;
    };
  const int ia = idx("amcl"), ig = idx("gnss"), il = idx("lidar"), iu = idx("uwb");

  std::FILE * fp = std::fopen((std::string(argv[2]) + "_pose.csv").c_str(), "w");
  std::FILE * fe = std::fopen((std::string(argv[2]) + "_epochs.csv").c_str(), "w");
  std::fprintf(fp, "t,x,y,yaw,pxx,pxy,pyy,pyaw,amcl_status,gnss_status,scale");
  for (const auto & c : cfg) {
    std::fprintf(fp, ",st_%s,ok_%s", c.name.c_str(), c.name.c_str());
    if (c.bias) {
      std::fprintf(fp, ",bx_%s,by_%s", c.name.c_str(), c.name.c_str());
    }
  }
  std::fprintf(fp, "\n");
  std::fprintf(fe, "t,moved,slip,reanchored,kidnap_reinit,kidnap_suspect,kidnapped,request");
  for (const auto & c : cfg) {
    const char * n = c.name.c_str();
    std::fprintf(
      fe, ",have_%s,q_%s,nis_%s,fused_%s,status_%s,ok_%s,jit_%s,C_%s_long,C_%s_lat,C_%s_yaw,res_%s,"
      "slide_%s", n, n, n, n, n, n, n, n, n, n, n, n);
  }
  std::fprintf(fe, ",C_odometry_long,C_odometry_lat,C_odometry_yaw,res_odometry\n");

  std::deque<Odom> odom;          // recent odometry (to move estimates to an epoch)
  std::optional<Odom> last_odom;
  std::optional<double> heading, last_heading;
  // Last absolute estimate of each source and its time
  std::vector<std::optional<std::pair<double, Measurement>>> last(ns);
  double last_epoch = -1.0, last_clock = -1.0, last_out = -1.0, t_start = -1.0;
  bool kidnapped = false;
  Eigen::Vector3d kidnap_origin(0.0, 0.0, 0.0);

  // The kidnapped map localizer: the same motion, displaced and turned about where it was
  // kidnapped
  auto displace = [&](Measurement m) {
      if (!kidnapped) {
        return m;
      }
      const Eigen::Vector2d rel = m.pose.head<2>() - kidnap_origin.head<2>();
      m.pose.head<2>() = kidnap_origin.head<2>() + Eigen::Rotation2Dd(kidnap.z()) * rel +
        kidnap.head<2>();
      m.pose.z() = wrap(m.pose.z() + kidnap.z());
      return m;
    };

  // A source's last estimate moved to t with the odometry
  auto at = [&](int k, double t, double max_age) -> std::optional<Measurement> {
      if (k < 0 || !last[k] || odom.empty() || t - last[k]->first > max_age) {
        return std::nullopt;
      }
      const Odom * a = nullptr;
      for (auto it = odom.rbegin(); it != odom.rend(); ++it) {
        if (it->t <= last[k]->first) {
          a = &*it;
          break;
        }
      }
      Measurement m = last[k]->second;
      if (a) {
        const Eigen::Vector3d d = relative(*a, odom.back());
        const double yaw = cfg[k].has_yaw ? m.pose.z() : filter.pose().z();
        const double c = std::cos(yaw), s = std::sin(yaw);
        m.pose.x() += c * d.x() - s * d.y();
        m.pose.y() += s * d.x() + c * d.y();
        m.pose.z() = wrap(m.pose.z() + d.z());
      }
      return k == ia ? displace(m) : m;
    };

  auto run_epoch = [&](double t, int fresh) {
      std::vector<std::optional<Measurement>> abs(ns);
      for (std::size_t k = 0; k < ns; ++k) {
        if (!cfg[k].absolute) {
          continue;
        }
        // The epoch's clock source: this very measurement; the others moved to t
        abs[k] = (static_cast<int>(k) == fresh) ? std::optional<Measurement>(last[k]->second) :
          at(static_cast<int>(k), t, cfg[k].anchor ? 1.0 : 0.6);
      }
      const auto r = filter.epoch(t, abs);
      last_epoch = t;
      if (!filter.initialized()) {
        return;
      }
      // Offline nothing takes a request; it is recorded
      const auto rq = filter.request(t);
      std::fprintf(
        fe, "%.3f,%d,%d,%d,%d,%d,%d,%d", t, r.moved, r.odom_slip, r.reanchored, r.kidnap_reinit,
        filter.kidnap_suspected(), kidnapped, rq ? static_cast<int>(rq->source) : -1);
      const auto src = filter.sources();
      for (std::size_t k = 0; k < ns; ++k) {
        const auto & s = src[k + 1];
        std::fprintf(
          fe, ",%d,%.4g,%.4g,%d,%d,%d,%.4g,%.4g,%.4g,%.4g,%d,%d", r.present[k] ? 1 : 0, r.q[k],
          r.nis[k], r.fused[k] ? 1 : 0, static_cast<int>(s.status), s.healthy ? 1 : 0, s.jitter,
          s.C(0, 0), s.C(1, 1), s.C(2, 2), s.resolved ? 1 : 0, r.slide[k] ? 1 : 0);
      }
      std::fprintf(
        fe, ",%.4g,%.4g,%.4g,%d\n", src[0].C(0, 0), src[0].C(1, 1), src[0].C(2, 2),
        src[0].resolved ? 1 : 0);
    };

  const int clock = epoch_by == "gnss" ? ig : (epoch_by == "uwb" ? iu : -1);

  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::vector<double> v;
    std::istringstream ls(line.substr(2));
    std::string tok;
    while (std::getline(ls, tok, ',')) {
      v.push_back(std::stod(tok));
    }
    const char kind = line[0];
    const double t = v[0];
    if (t_start < 0.0) {
      t_start = t;
    }
    if (kidnap_at >= 0.0 && !kidnapped && t - t_start >= kidnap_at && filter.initialized()) {
      // The localization is kidnapped: the map localizer from now on, and the filter now, jump
      kidnapped = true;
      kidnap_origin = filter.pose();
      filter.test_kidnap(kidnap);
    }
    if (kind == 'H') {
      heading = v[1];
    } else if (kind == 'A' && ia < 0) {
      // Without the map localizer as a source: its first estimate is the configured initial pose
      if (!filter.initialized()) {
        Eigen::Matrix3d c;
        for (int k = 0; k < 9; ++k) {
          c(k / 3, k % 3) = v[4 + k];
        }
        filter.initialize(t, Eigen::Vector3d(v[1], v[2], v[3]), c);
        last_epoch = t;
      }
    } else if (kind == 'A' && ia >= 0) {
      Measurement m;
      m.pose = {v[1], v[2], v[3]};
      for (int k = 0; k < 9; ++k) {
        m.cov(k / 3, k % 3) = v[4 + k];
      }
      if (v.size() > 13) {
        m.quality = v[13];        // its own quality, if recorded
      }
      last[ia] = std::make_pair(t, m);
      if (!filter.initialized()) {
        std::vector<std::optional<Measurement>> abs(ns);
        abs[ia] = m;
        filter.epoch(t, abs);
        last_epoch = t;
      }
    } else if (kind == 'L') {
      if (il >= 0) {
        filter.add_relative(il, t, Eigen::Vector3d(v[1], v[2], v[3]));
      }
    } else if (kind == 'O') {
      const Odom o {t, v[1], v[2], v[3]};
      if (last_odom && filter.initialized()) {
        const Eigen::Vector3d d = relative(*last_odom, o);
        double d_yaw = d.z();
        if (imu_heading && heading && last_heading) {
          d_yaw = wrap(*heading - *last_heading);
        }
        filter.predict(t, d.head<2>(), d_yaw);
      }
      last_odom = o;
      last_heading = heading;
      odom.push_back(o);
      while (odom.size() > 2 && t - odom.front().t > 3.0) {
        odom.pop_front();
      }
      // Without the clock source, an epoch every second
      if (filter.initialized() && t - last_clock >= 1.5 && t - last_epoch >= 1.0) {
        run_epoch(t, -1);
      }
      if (filter.initialized() && t - last_out >= 0.1) {
        const auto x = filter.pose();
        const auto P = filter.output_covariance();
        std::fprintf(
          fp, "%.3f,%.4f,%.4f,%.5f,%.5g,%.5g,%.5g,%.5g,%d,%d,%.5f", t, x.x(), x.y(), x.z(),
          P(0, 0), P(0, 1), P(1, 1), P(2, 2),
          ia >= 0 ? static_cast<int>(filter.status(ia)) : 1,
          ig >= 0 ? static_cast<int>(filter.status(ig)) : 1, filter.odom_scale());
        const auto src = filter.sources();
        for (std::size_t k = 0; k < ns; ++k) {
          std::fprintf(fp, ",%d,%d", static_cast<int>(src[k + 1].status), src[k + 1].healthy);
          if (cfg[k].bias) {
            std::fprintf(fp, ",%.4f,%.4f", src[k + 1].bias.x(), src[k + 1].bias.y());
          }
        }
        std::fprintf(fp, "\n");
        last_out = t;
      }
    } else if ((kind == 'G' && ig >= 0) || (kind == 'U' && iu >= 0)) {
      const int k = kind == 'G' ? ig : iu;
      Measurement m;
      m.pose = {v[1], v[2], 0.0};
      m.cov = Eigen::Vector3d(v[3] * v[3], v[4] * v[4], 1.0).asDiagonal();
      last[k] = std::make_pair(t, m);
      if (filter.initialized() && k == clock) {
        run_epoch(t, k);
        last_clock = t;
      }
    }
  }
  std::fclose(fp);
  std::fclose(fe);
  return 0;
}
