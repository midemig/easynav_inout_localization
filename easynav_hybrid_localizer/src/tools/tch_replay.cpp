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
/// \brief Runs TchFilter offline on recorded inputs, as TchLocalizer does online.
///
/// usage: tch_replay <events.csv> <out prefix> [param=value ...]
///   events (time order; datasets/i2nav_tools/analysis/tch_data.py and tch_lidar.py write them):
///     O,t,x,y,yaw            wheel odometry (odom frame)
///     H,t,yaw                heading source (IMU yaw)
///     A,t,x,y,yaw,c00..c22   AMCL estimate and covariance
///     G,t,x,y,sx,sy          GNSS fix (antenna, map frame) and reported deviations
///     L,t,x,y,yaw            LiDAR odometry (its own frame)
///   first line "# lever lx ly" (base -> antenna)
///   params: the TchFilter::Params names; heading=imu|odom; lidar=0|1 (use the L lines);
///     kidnap_at=<s after the start>, kidnap_dx, kidnap_dy, kidnap_dyaw: the localization is
///     kidnapped (AMCL and the filter jump by that much, the sensors do not)
///   writes <out prefix>_pose.csv (10 Hz) and <out prefix>_epochs.csv
///
/// AMCL is replayed as recorded (open loop): a re-seed asked for by the filter is not applied,
/// and with no map to ask, a kidnapping is judged by the GNSS's plausibility.

#include <cmath>
#include <cstdio>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "Eigen/Geometry"

#include "easynav_hybrid_localizer/TchFilter.hpp"

using easynav::tch::AmclMeasurement;
using easynav::tch::GnssMeasurement;
using easynav::tch::Params;
using easynav::tch::TchFilter;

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

/// Pose b relative to a, in a's frame (x, y, yaw).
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
    {"odom_scale_sigma", &p.odom_scale_sigma}, {"odom_rot_scale_sigma", &p.odom_rot_scale_sigma},
    {"odom_scale_warmup", &p.odom_scale_warmup}, {"odom_prior_weight", &p.odom_prior_weight},
    {"initial_sigma", &p.initial_sigma}, {"initial_yaw_sigma", &p.initial_yaw_sigma},
    {"session_sigma", &p.session_sigma}, {"session_drift", &p.session_drift},
    {"multipath_sigma", &p.multipath_sigma}, {"multipath_tau", &p.multipath_tau},
    {"gnss_lag", &p.gnss_lag}, {"min_motion", &p.min_motion},
    {"min_increment_sigma", &p.min_increment_sigma},
    {"min_increment_yaw_sigma", &p.min_increment_yaw_sigma},
    {"min_relative_sigma", &p.min_relative_sigma},
    {"min_relative_yaw_sigma", &p.min_relative_yaw_sigma},
    {"amcl_min_sigma", &p.amcl_min_sigma}, {"amcl_min_yaw_sigma", &p.amcl_min_yaw_sigma},
    {"slide_lag", &p.slide_lag}, {"gate2", &p.gate2}, {"gate3", &p.gate3},
    {"gate2_readmit", &p.gate2_readmit}, {"gate3_readmit", &p.gate3_readmit},
    {"max_gap", &p.max_gap}, {"seed_max_sigma", &p.seed_max_sigma},
    {"kidnap_time", &p.kidnap_time}, {"kidnap_max_sigma", &p.kidnap_max_sigma},
    {"kidnap_gate", &p.kidnap_gate}};
  std::map<std::string, int *> i = {
    {"window", &p.window}, {"min_samples", &p.min_samples}, {"fail_window", &p.fail_window},
    {"fail_count", &p.fail_count}, {"ok_count", &p.ok_count}};
  std::map<std::string, bool *> b = {
    {"adapt_multipath", &p.adapt_multipath}, {"estimate_lag", &p.estimate_lag},
    {"kidnap_by_plausibility", &p.kidnap_by_plausibility}, {"fuse_odometries", &p.fuse_odometries},
    {"hat_skip_same_sensor", &p.hat_skip_same_sensor}};
  if (d.count(k)) {
    *d[k] = v;
    return true;
  }
  if (i.count(k)) {
    *i[k] = static_cast<int>(v);
    return true;
  }
  if (b.count(k)) {
    *b[k] = v != 0.0;
    return true;
  }
  return false;
}

}  // namespace

int main(int argc, char ** argv)
{
  if (argc < 3) {
    std::cerr << "usage: tch_replay <events.csv> <out prefix> [param=value ...]\n";
    return 1;
  }
  Params params;
  params.kidnap_by_plausibility = true;    // no map to ask offline
  bool imu_heading = true, use_lidar = false;
  double kidnap_at = -1.0;
  Eigen::Vector3d kidnap(0.0, 0.0, 0.0);
  for (int a = 3; a < argc; ++a) {
    const std::string arg = argv[a];
    const auto eq = arg.find('=');
    if (eq == std::string::npos) {
      continue;
    }
    const std::string k = arg.substr(0, eq), v = arg.substr(eq + 1);
    if (k == "heading") {
      imu_heading = (v == "imu");
    } else if (k == "lidar") {
      use_lidar = std::stod(v) != 0.0;
    } else if (k == "kidnap_at") {
      kidnap_at = std::stod(v);
    } else if (k == "kidnap_dx") {
      kidnap.x() = std::stod(v);
    } else if (k == "kidnap_dy") {
      kidnap.y() = std::stod(v);
    } else if (k == "kidnap_dyaw") {
      kidnap.z() = std::stod(v);
    } else if (!set_param(params, k, std::stod(v))) {
      std::cerr << "unknown parameter " << k << "\n";
      return 1;
    }
  }

  std::ifstream in(argv[1]);
  TchFilter filter(params, use_lidar ? std::vector<std::string>{"lidar"} :
    std::vector<std::string>{});
  std::string line;
  std::getline(in, line);
  {
    std::istringstream hs(line);
    std::string hash, word;
    double lx = 0.0, ly = 0.0;
    hs >> hash >> word >> lx >> ly;
    filter.set_antenna_offset({lx, ly});
  }

  std::FILE * fp = std::fopen((std::string(argv[2]) + "_pose.csv").c_str(), "w");
  std::FILE * fe = std::fopen((std::string(argv[2]) + "_epochs.csv").c_str(), "w");
  std::fprintf(
    fp, "t,x,y,yaw,pxx,pxy,pyy,pyaw,bx,by,pbx,pby,amcl_status,gnss_status,scale,rot_scale,"
    "bsx,bsy,bmx,bmy\n");
  const auto names = filter.sources();
  std::fprintf(
    fe, "t,moved,have_amcl,have_gnss,q_amcl,q_gnss,q_slide,slip,nis_amcl,nis_gnss,fused_amcl,"
    "fused_gnss,amcl_status,gnss_status,ra_xx,ra_yy,ra_yaw,odom_hat,seed_due,nu_ax,nu_ay,nu_ayaw,"
    "sd_ax,sd_ay,sd_ayaw,reanchored,kidnap_reinit,kidnap_suspect,plausibility,white,mp_sigma,"
    "mp_tau,lag_est,lag_se,lag_applied,kidnapped,session_drift");
  for (const auto & s : names) {
    std::fprintf(
      fe, ",q_%s,C_%s_long,C_%s_lat,C_%s_yaw,res_%s", s.name.c_str(), s.name.c_str(),
      s.name.c_str(), s.name.c_str(), s.name.c_str());
  }
  std::fprintf(fe, ",fused_lidar\n");

  std::deque<Odom> odom;          // recent odometry (to move AMCL's estimate to an epoch)
  std::optional<Odom> last_odom;
  std::optional<double> heading, last_heading;
  std::optional<std::pair<double, AmclMeasurement>> amcl;   // last AMCL estimate and its time
  double last_epoch = -1.0, last_fix = -1.0, last_out = -1.0, t_start = -1.0;
  bool kidnapped = false;
  Eigen::Vector3d kidnap_origin(0.0, 0.0, 0.0);

  // The kidnapped AMCL: the same motion, displaced and turned about where it was kidnapped
  auto displace = [&](AmclMeasurement m) {
      if (!kidnapped) {
        return m;
      }
      const Eigen::Vector2d rel = m.pose.head<2>() - kidnap_origin.head<2>();
      m.pose.head<2>() = kidnap_origin.head<2>() + Eigen::Rotation2Dd(kidnap.z()) * rel +
        kidnap.head<2>();
      m.pose.z() = wrap(m.pose.z() + kidnap.z());
      return m;
    };

  // AMCL's last estimate moved to t with the odometry
  auto amcl_at = [&](double t) -> std::optional<AmclMeasurement> {
      if (!amcl || odom.empty() || t - amcl->first > 1.0) {
        return std::nullopt;
      }
      const Odom * a = nullptr;
      for (auto it = odom.rbegin(); it != odom.rend(); ++it) {
        if (it->t <= amcl->first) {
          a = &*it;
          break;
        }
      }
      AmclMeasurement m = amcl->second;
      if (a) {
        const Eigen::Vector3d d = relative(*a, odom.back());
        const double c = std::cos(m.pose.z()), s = std::sin(m.pose.z());
        m.pose.x() += c * d.x() - s * d.y();
        m.pose.y() += s * d.x() + c * d.y();
        m.pose.z() = wrap(m.pose.z() + d.z());
      }
      return displace(m);
    };

  auto run_epoch = [&](double t, const std::optional<GnssMeasurement> & gnss) {
      const auto am = amcl_at(t);
      const auto r = filter.epoch(t, am, gnss);
      last_epoch = t;
      if (!filter.initialized()) {
        return;
      }
      const auto & ra = filter.amcl_noise();
      std::fprintf(
        fe, "%.3f,%d,%d,%d,%.4g,%.4g,%.4g,%d,%.4g,%.4g,%d,%d,%d,%d,%.4g,%.4g,%.4g,%.4g,%d,%.4g,%.4g,"
        "%.4g,%.4g,%.4g,%.4g,%d,%d,%d,%.4g,%.4g,%.4g,%.4g,%.4g,%.4g,%.4g,%d,%.4g", t, r.moved,
        r.have_amcl, r.have_gnss, r.q_amcl, r.q_gnss, r.q_slide, r.odom_slip, r.nis_amcl,
        r.nis_gnss, r.fused_amcl, r.fused_gnss, static_cast<int>(filter.amcl_status()),
        static_cast<int>(filter.gnss_status()), ra(0, 0), ra(1, 1), ra(2, 2),
        filter.odom_hat_ratio(), filter.amcl_seed_due(t), r.nu_amcl.x(), r.nu_amcl.y(),
        r.nu_amcl.z(), r.sd_amcl.x(), r.sd_amcl.y(), r.sd_amcl.z(), r.reanchored,
        r.kidnap_reinit, filter.kidnap_suspected(), filter.kidnap_plausibility(),
        filter.white_sigma(), filter.multipath_sigma(), filter.multipath_tau(),
        filter.gnss_lag_estimate(), filter.gnss_lag_se(), filter.gnss_lag(), kidnapped,
        filter.session_drift());
      const auto src = filter.sources();
      for (std::size_t i = 0; i < src.size(); ++i) {
        std::fprintf(
          fe, ",%.4g,%.4g,%.4g,%.4g,%d", r.q[i], src[i].C(0, 0), src[i].C(1, 1), src[i].C(2, 2),
          src[i].resolved);
      }
      std::fprintf(fe, ",%d\n", !r.fused_odom.empty() && r.fused_odom[0] ? 1 : 0);
    };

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
      // The localization is kidnapped: AMCL from now on, and the filter now, jump together
      kidnapped = true;
      kidnap_origin = filter.pose();
      filter.test_kidnap(kidnap);
    }
    if (kind == 'H') {
      heading = v[1];
    } else if (kind == 'A') {
      AmclMeasurement m;
      m.pose = {v[1], v[2], v[3]};
      for (int k = 0; k < 9; ++k) {
        m.cov(k / 3, k % 3) = v[4 + k];
      }
      amcl = std::make_pair(t, m);
      if (!filter.initialized()) {
        filter.epoch(t, m, std::nullopt);
        last_epoch = t;
      }
    } else if (kind == 'L') {
      if (use_lidar) {
        filter.add_odometry(0, t, Eigen::Vector3d(v[1], v[2], v[3]));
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
      // Without fixes, an epoch every second (as TchLocalizer does)
      if (filter.initialized() && t - last_fix >= 1.5 && t - last_epoch >= 1.0) {
        run_epoch(t, std::nullopt);
      }
      if (filter.initialized() && t - last_out >= 0.1) {
        const auto x = filter.pose();
        const auto P = filter.output_covariance();
        const auto b = filter.bias();
        const auto Pb = filter.bias_covariance();
        const auto bs = filter.session_bias(), bm = filter.multipath_bias();
        std::fprintf(
          fp, "%.3f,%.4f,%.4f,%.5f,%.5g,%.5g,%.5g,%.5g,%.4f,%.4f,%.5g,%.5g,%d,%d,%.5f,%.5f,"
          "%.4f,%.4f,%.4f,%.4f\n", t, x.x(), x.y(), x.z(), P(0, 0), P(0, 1), P(1, 1), P(2, 2),
          b.x(), b.y(), Pb(0, 0), Pb(1, 1), static_cast<int>(filter.amcl_status()),
          static_cast<int>(filter.gnss_status()), filter.odom_scale(), filter.odom_rot_scale(),
          bs.x(), bs.y(), bm.x(), bm.y());
        last_out = t;
      }
    } else if (kind == 'G') {
      GnssMeasurement g;
      g.antenna = {v[1], v[2]};
      g.cov = Eigen::Vector2d(v[3] * v[3], v[4] * v[4]).asDiagonal();
      if (filter.initialized()) {
        run_epoch(t, g);
        last_fix = t;
      }
    }
  }
  std::fclose(fp);
  std::fclose(fe);
  return 0;
}
