// ArbiterCore behind a line protocol, for the offline evaluation (tools/bench_eval): a map
// localizer (source 0: quality, resets) and a GNSS (source 1).
//   I t x y yaw sxy syaw | P t dx dy dyaw | R k (reset done)
//   A t x y yaw c00 c11 c22 q -> "fused lost reanch req rx ry ryaw rxx ryy ryawyaw"
//   G t x y vxx vyy vxy       -> "fused"
//   Q                         -> x y yaw pxx pyy pyaw
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>

#include "easynav_arbiter_localizer/ArbiterCore.hpp"

using namespace easynav::arbiter;

int main(int argc, char ** argv)
{
  Params p;
  SourceConfig a, g;
  a.name = "map"; a.takes_resets = true; a.correlation_time = 2.0; a.min_sigma = 0.03; a.min_yaw_sigma = 0.005;
  g.name = "gnss"; g.has_yaw = false; g.lever = Eigen::Vector2d(-0.24, 0.095); g.offset_sigma = 2.0;
  g.correlation_time = 10.0; g.min_sigma = 0.3; g.teaches_scale = false;
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    const auto eq = s.find('=');
    const std::string k = s.substr(0, eq);
    const double v = std::stod(s.substr(eq + 1));
    if (k == "offset_sigma") {g.offset_sigma = v;} else if (k == "gnss_corr") {g.correlation_time = v;} else if (k == "map_corr") {a.correlation_time = v;} else if (k == "increment_floor") {p.increment_floor = v;} else if (k == "scale_sigma") {p.odom_scale_sigma = v;} else if (k == "gnss_teaches") {g.teaches_scale = v != 0.0;} else if (k == "hat") {p.three_cornered_hat = v != 0.0;} else if (k == "acorr") {p.correlation_from_innovations = v != 0.0;} else if (k == "ci") {p.covariance_intersection = v != 0.0;} else if (k == "pda") {p.quality_as_probability = v != 0.0;} else if (k == "autofloor") {p.increment_floor_from_odometry = v != 0.0;} else if (k == "full_quality") {a.full_quality = v;} else if (k == "resets") {a.takes_resets = v != 0.0;} else if (k == "min_quality") {a.min_quality = v;} else if (k == "pull") {a.unexplained_pull = v;} else if (k == "good_quality") {a.good_quality = v;}
  }
  ArbiterCore f(p, {a, g});
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream ls(line);
    char c;
    double t;
    ls >> c >> t;
    if (c == 'I') {
      double x, y, yaw, s, sy;
      ls >> x >> y >> yaw >> s >> sy;
      f.initialize(t, {x, y, yaw}, Eigen::Vector3d(s * s, s * s, sy * sy).asDiagonal());
    } else if (c == 'P') {
      double dx, dy, dyaw;
      ls >> dx >> dy >> dyaw;
      f.predict(t, {dx, dy}, dyaw);
    } else if (c == 'R') {
      f.reset_done(static_cast<std::size_t>(t));
    } else if (c == 'A') {
      Measurement m;
      double v[7];
      for (double & x : v) {ls >> x;}
      m.pose = {v[0], v[1], v[2]};
      m.cov = Eigen::Vector3d(v[3], v[4], v[5]).asDiagonal();
      m.quality = v[6];
      const auto r = f.update(0, m);
      const auto rq = f.reset_request();
      std::printf("%d %d %d ", r.fused, r.lost, r.reanchored);
      if (rq) {
        std::printf(
          "1 %.4f %.4f %.5f %.5g %.5g %.5g\n", rq->pose.x(), rq->pose.y(), rq->pose.z(),
          rq->cov(0, 0), rq->cov(1, 1), rq->cov(2, 2));
      } else {
        std::printf("0 0 0 0 0 0 0\n");
      }
      std::fflush(stdout);
    } else if (c == 'G') {
      Measurement m;
      double v[5];
      for (double & x : v) {ls >> x;}
      m.pose = {v[0], v[1], 0.0};
      m.cov << v[2], v[4], 0.0, v[4], v[3], 0.0, 0.0, 0.0, 1.0;
      f.update(1, m);
    } else if (c == 'Q') {
      const auto x = f.pose();
      const auto P = f.covariance();
      std::printf("%.4f %.4f %.5f %.5g %.5g %.5g\n", x.x(), x.y(), x.z(), P(0, 0), P(1, 1), P(2, 2));
      std::fflush(stdout);
    }
  }
  return 0;
}
