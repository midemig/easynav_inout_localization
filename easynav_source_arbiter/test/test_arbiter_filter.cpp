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
/// \brief ArbiterFilter on a synthetic run: a robot driving a 20 m square at 1 m/s with exact
/// odometry, an anchor (noise 5 cm) and a biased source (constant offset, 30 cm noise).

#include <cmath>
#include <optional>
#include <random>
#include <vector>

#include "Eigen/Geometry"
#include "gtest/gtest.h"

#include "easynav_source_arbiter/ArbiterFilter.hpp"

using easynav::arbiter::ArbiterFilter;
using easynav::arbiter::Measurement;
using easynav::arbiter::Params;
using easynav::arbiter::SourceConfig;
using easynav::arbiter::Status;

namespace
{

struct Sim
{
  double t {0.0};
  Eigen::Vector3d pose {Eigen::Vector3d::Zero()};
  std::mt19937 rng {7};
  std::normal_distribution<double> n {0.0, 1.0};

  /// One 0.1 s step along the square: (body translation, turn)
  std::pair<Eigen::Vector2d, double> step()
  {
    const double dt = 0.1;
    const double side = std::fmod(t, 20.0);
    double turn = 0.0;
    if (side + dt > 20.0 - 1e-9) {
      turn = M_PI / 2;            // a corner at the end of each side
    }
    const Eigen::Vector2d d(dt * 1.0, 0.0);
    pose.head<2>() += Eigen::Rotation2Dd(pose.z()).toRotationMatrix() * d;
    pose.z() = std::remainder(pose.z() + turn, 2.0 * M_PI);
    t += dt;
    return {d, turn};
  }

  Measurement measure(double sigma, const Eigen::Vector2d & offset, double yaw_sigma)
  {
    Measurement m;
    m.pose = pose;
    m.pose.x() += offset.x() + sigma * n(rng);
    m.pose.y() += offset.y() + sigma * n(rng);
    m.pose.z() += yaw_sigma * n(rng);
    m.cov = Eigen::Vector3d(sigma * sigma, sigma * sigma, yaw_sigma * yaw_sigma).asDiagonal();
    return m;
  }
};

std::vector<SourceConfig> sources()
{
  SourceConfig a;
  a.name = "map";
  a.anchor = true;
  SourceConfig g;
  g.name = "gnss";
  g.bias = true;
  g.has_yaw = false;
  g.max_sigma = 4.0;
  return {a, g};
}

}  // namespace

TEST(ArbiterFilter, LearnsTheBiasAgainstTheAnchor)
{
  ArbiterFilter f(Params(), sources());
  Sim sim;
  const Eigen::Vector2d offset(1.0, -0.5);
  f.epoch(0.0, {sim.measure(0.05, Eigen::Vector2d::Zero(), 0.01), std::nullopt});
  ASSERT_TRUE(f.initialized());
  // The bias (permanent + multipath) over the last 100 s: its multipath part follows the source's
  // noise from epoch to epoch, its mean and its permanent part the offset
  Eigen::Vector2d mean = Eigen::Vector2d::Zero();
  int n = 0;
  for (int i = 0; i < 3000; ++i) {
    const auto [d, turn] = sim.step();
    f.predict(sim.t, d, turn);
    if (i % 10 == 9) {
      f.epoch(sim.t, {sim.measure(0.05, Eigen::Vector2d::Zero(), 0.01),
          sim.measure(0.3, offset, 1.0)});
      if (i >= 2000) {
        mean += f.sources()[2].bias;
        ++n;
      }
    }
  }
  mean /= n;
  const auto s = f.sources();
  EXPECT_NEAR(mean.x(), offset.x(), 0.2);
  EXPECT_NEAR(mean.y(), offset.y(), 0.2);
  EXPECT_NEAR(s[2].bias_permanent.x(), offset.x(), 0.3);
  EXPECT_NEAR(s[2].bias_permanent.y(), offset.y(), 0.3);
  EXPECT_LT((f.pose().head<2>() - sim.pose.head<2>()).norm(), 0.2);
  EXPECT_EQ(f.status(0), Status::kActive);
  EXPECT_EQ(f.status(1), Status::kActive);
}

TEST(ArbiterFilter, UnhealthySourceIsNotUsed)
{
  ArbiterFilter f(Params(), sources());
  Sim sim;
  f.epoch(0.0, {sim.measure(0.05, Eigen::Vector2d::Zero(), 0.01), std::nullopt});
  bool fused = false;
  for (int i = 0; i < 600; ++i) {
    const auto [d, turn] = sim.step();
    f.predict(sim.t, d, turn);
    if (i % 10 == 9) {
      auto g = sim.measure(0.3, Eigen::Vector2d(5.0, 5.0), 1.0);
      g.cov.topLeftCorner<2, 2>() = 10.0 * 10.0 * Eigen::Matrix2d::Identity();   // says 10 m
      const auto r = f.epoch(sim.t, {sim.measure(0.05, Eigen::Vector2d::Zero(), 0.01), g});
      fused |= r.fused[1];
    }
  }
  EXPECT_FALSE(fused);
  EXPECT_FALSE(f.healthy(1));
}

TEST(ArbiterFilter, AnchorFitDecidesReanchoring)
{
  // The anchor and the biased source are away for 40 s, during which the filter's estimate is
  // moved 3 m without it knowing (as when a biased source's bias absorbed an anchor's error).
  // Back at the true pose, the anchor is excluded (absolute test, the filter confident) and
  // nothing else confirms it (quality_good unset, no other source): it re-anchors the filter only
  // because its data fit its own pose better than the filter's. The jump is not taken for an
  // odometry scale error (the odometry is exact here). Nor is it taken while the anchor's data fit
  // as well a little way off (fit_ambiguity)
  double scale = 0.0;
  auto run = [&scale](bool with_fit, bool ambiguous = false) {
      auto cfg = sources();
      cfg[0].quality_min = 0.3;
      ArbiterFilter f(Params(), cfg);
      Sim sim;
      f.epoch(0.0, {sim.measure(0.05, Eigen::Vector2d::Zero(), 0.01), std::nullopt});
      double t_back = -1.0;
      double err_after = -1.0;
      for (int i = 0; i < 2000; ++i) {
        const auto [d, turn] = sim.step();
        const bool away = i >= 600 && i < 1000;
        f.predict(sim.t, d, turn);
        if (i == 800) {
          f.test_kidnap(Eigen::Vector3d(2.5, -1.5, 0.0));
        }
        if (i % 10 != 9) {
          continue;
        }
        std::optional<Measurement> a, g;
        if (!away) {
          a = sim.measure(0.05, Eigen::Vector2d::Zero(), 0.01);
          a->quality = 0.7;
          if (with_fit) {
            // Its scan fits where it is; at the filter's pose only if that is where it is
            const double off = (f.pose().head<2>() - sim.pose.head<2>()).norm();
            a->fit_at_filter = off < 0.5 ? 0.7 : 0.2;
            // In a corridor its data would fit as well a little way along it
            a->fit_ambiguity = ambiguous ? 0.0 : -0.4;
          }
        }
        if (i < 600) {
          g = sim.measure(0.3, Eigen::Vector2d(1.0, -0.5), 1.0);
        }
        if (i >= 1000 && t_back < 0.0) {
          t_back = sim.t;
        }
        f.epoch(sim.t, {a, g});
        if (t_back > 0.0 && sim.t >= t_back + 20.0 && err_after < 0.0) {
          err_after = (f.pose().head<2>() - sim.pose.head<2>()).norm();
          scale = f.odom_scale();
        }
      }
      return err_after;
    };
  EXPECT_GT(run(false), 1.0);
  EXPECT_LT(run(true), 0.5);
  EXPECT_LT(std::abs(scale), 0.01);
  // An anchor whose data fit as well a little way off re-anchors nothing, however well it fits
  EXPECT_GT(run(true, true), 1.0);
}

TEST(ArbiterFilter, KidnappingWithoutAnchorReinitializesFromTheBiasedSource)
{
  ArbiterFilter f(Params(), sources());
  Sim sim;
  f.epoch(0.0, {sim.measure(0.05, Eigen::Vector2d::Zero(), 0.01), std::nullopt});
  int reinit = -1;
  double t_reinit = -1.0;
  for (int i = 0; i < 2000; ++i) {
    const auto [d, turn] = sim.step();
    f.predict(sim.t, d, turn);
    if (i == 1000) {
      f.test_kidnap(Eigen::Vector3d(8.0, -5.0, 0.0));
    }
    if (i % 10 == 9) {
      // the anchor is gone after the first 60 s (the filter held by the biased source)
      std::optional<Measurement> a;
      if (i < 600) {
        a = sim.measure(0.05, Eigen::Vector2d::Zero(), 0.01);
      }
      const auto r = f.epoch(sim.t, {a, sim.measure(0.3, Eigen::Vector2d(1.0, -0.5), 1.0)});
      if (r.kidnap_reinit >= 0 && reinit < 0) {
        reinit = r.kidnap_reinit;
        t_reinit = sim.t;
      }
    }
  }
  EXPECT_EQ(reinit, 1);
  EXPECT_LT(t_reinit, 100.0 + 15.0);
  EXPECT_LT((f.pose().head<2>() - sim.pose.head<2>()).norm(), 1.0);
}

TEST(ArbiterFilter, ExcludedAnchorIsReseededWhileDeadReckoning)
{
  // The only source, an anchor that takes hints, is lost after 30 s: once the filter has been
  // without a source for a while (seed_timeout), the anchor is asked to look around the
  // filter's pose
  ArbiterFilter f(Params(), {sources()[0]});
  f.set_capabilities(0, true, false);
  Sim sim;
  f.epoch(0.0, {sim.measure(0.05, Eigen::Vector2d::Zero(), 0.01)});
  double t_request = -1.0;
  for (int i = 0; i < 800; ++i) {
    const auto [d, turn] = sim.step();
    f.predict(sim.t, d, turn);
    if (i % 10 != 9) {
      continue;
    }
    std::optional<Measurement> a;
    if (i < 300) {
      a = sim.measure(0.05, Eigen::Vector2d::Zero(), 0.01);
    }
    f.epoch(sim.t, {a});
    const auto rq = f.request(sim.t);
    if (rq && t_request < 0.0) {
      t_request = sim.t;
      EXPECT_EQ(rq->source, 0u);
      EXPECT_LT((rq->pose.head<2>() - sim.pose.head<2>()).norm(), 1.0);
      f.requested(*rq, sim.t);
    }
  }
  EXPECT_GT(t_request, 30.0 + Params().seed_timeout - 1.0);
  EXPECT_LT(t_request, 30.0 + Params().seed_timeout + 5.0);
}
