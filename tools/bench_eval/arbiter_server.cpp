// The existing ArbiterFilter (easynav_source_arbiter) behind a line protocol, to run it in closed loop from
// the offline evaluation (an anchor that takes resets + a GNSS). Build: see Makefile.
//   I t x y yaw sxy syaw            initialize
//   P t dx dy dyaw                  odometry step
//   E t a ax ay ayaw c00 c11 c22 q  g gx gy vxx vyy     epoch (a, g: 1 if present)
//     -> x y yaw pxx pyy pyaw amcl_status gnss_healthy bx by req(0/1) rx ry ryaw rxx ryy ryawyaw
//   R t                             the last request was served
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "easynav_source_arbiter/ArbiterFilter.hpp"

using namespace easynav::arbiter;

int main(int argc, char ** argv)
{
  Params p;
  SourceConfig a;
  a.name = "amcl"; a.anchor = true; a.sensor = "lidar"; a.quality_min = 0.3; a.quality_good = 0.6;
  SourceConfig g;
  g.name = "gnss"; g.bias = true; g.has_yaw = false; g.sensor = "gnss"; g.min_sigma = 0.03;
  g.max_sigma = 4.0; g.lever = Eigen::Vector2d(-0.24, 0.095);
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    const auto eq = s.find('=');
    const std::string k = s.substr(0, eq);
    const double v = std::stod(s.substr(eq + 1));
    if (k == "quality_min") {a.quality_min = v;} else if (k == "quality_good") {a.quality_good = v;} else if (k == "max_sigma") {g.max_sigma = v;}
  }
  ArbiterFilter f(p, {a, g});
  f.set_capabilities(0, false, true);
  std::optional<Request> last;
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
      if (last) {f.requested(*last, t);}
    } else if (c == 'E') {
      std::vector<std::optional<Measurement>> abs(2);
      int has;
      double v[7];
      ls >> has;
      for (double & x : v) {ls >> x;}
      if (has) {
        Measurement m;
        m.pose = {v[0], v[1], v[2]};
        m.cov = Eigen::Vector3d(v[3], v[4], v[5]).asDiagonal();
        m.quality = v[6];
        abs[0] = m;
      }
      double w[4];
      ls >> has;
      for (double & x : w) {ls >> x;}
      if (has) {
        Measurement m;
        m.pose = {w[0], w[1], 0.0};
        m.cov = Eigen::Vector3d(w[2], w[3], 1.0).asDiagonal();
        abs[1] = m;
      }
      const auto rep = f.epoch(t, abs);
      if (std::getenv("ARB_DEBUG")) {std::fprintf(stderr, "%.1f reanch %d kidnap_reinit %d slip %d q %.2f %.2f nis %.2f %.2f fused %d %d susp %d\n", t, rep.reanchored, rep.kidnap_reinit, rep.odom_slip, rep.q[0], rep.q[1], rep.nis[0], rep.nis[1], (int)rep.fused[0], (int)rep.fused[1], (int)f.kidnap_suspected());}
      const auto x = f.pose();
      const auto P = f.output_covariance();
      const auto src = f.sources();
      last = f.request(t);
      std::printf(
        "%.4f %.4f %.5f %.5g %.5g %.5g %d %d %.3f %.3f ", x.x(), x.y(), x.z(), P(0, 0), P(1, 1), P(2, 2),
        static_cast<int>(f.status(0)), f.healthy(1) ? 1 : 0, src[2].bias.x(), src[2].bias.y());
      if (last) {
        std::printf(
          "1 %.4f %.4f %.5f %.5g %.5g %.5g\n", last->pose.x(), last->pose.y(), last->pose.z(),
          last->cov(0, 0), last->cov(1, 1), last->cov(2, 2));
      } else {
        std::printf("0 0 0 0 0 0 0\n");
      }
      std::fflush(stdout);
    } else if (c == 'Q') {
      const auto x = f.pose();
      const auto P = f.output_covariance();
      std::printf("%.4f %.4f %.5f %.5g %.5g\n", x.x(), x.y(), x.z(), P(0, 0), P(1, 1));
      std::fflush(stdout);
    }
  }
  return 0;
}
