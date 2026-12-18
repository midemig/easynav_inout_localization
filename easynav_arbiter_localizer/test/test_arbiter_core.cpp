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

#include <cmath>

#include "gtest/gtest.h"

#include "easynav_arbiter_localizer/ArbiterCore.hpp"

using easynav::arbiter::ArbiterCore;
using easynav::arbiter::Measurement;
using easynav::arbiter::Params;
using easynav::arbiter::SourceConfig;

namespace
{

// A robot driving along x at 1 m/s (10 Hz), a map localizer (0) and a GNSS (1)
struct Rig
{
  explicit Rig(double offset_sigma = 2.0)
  {
    SourceConfig map, gnss;
    map.name = "map";
    map.takes_resets = true;
    map.correlation_time = 2.0;
    gnss.name = "gnss";
    gnss.has_yaw = false;
    gnss.offset_sigma = offset_sigma;
    gnss.correlation_time = 10.0;
    gnss.min_sigma = 0.3;
    gnss.teaches_scale = false;
    core = ArbiterCore(Params(), {map, gnss});
    core.initialize(0.0, {0.0, 0.0, 0.0}, Eigen::Vector3d(0.09, 0.09, 0.0036).asDiagonal());
  }

  void step(double gyro_error = 0.0, double odom_scale = 1.0)
  {
    t += 0.1;
    truth += 0.1;
    core.predict(t, {0.1 * odom_scale, 0.0}, gyro_error * 0.1);
  }

  Measurement map_at(double x, double y, double quality) const
  {
    Measurement m;
    m.pose = {x, y, 0.0};
    m.cov = Eigen::Vector3d(0.0025, 0.0025, 0.0004).asDiagonal();
    m.quality = quality;
    return m;
  }

  Measurement gnss_at(double x, double y, double sigma = 0.5) const
  {
    Measurement m;
    m.pose = {x, y, 0.0};
    m.cov = Eigen::Vector3d(sigma * sigma, sigma * sigma, 1.0).asDiagonal();
    return m;
  }

  ArbiterCore core;
  double t {0.0};
  double truth {0.0};
};

}  // namespace

TEST(ArbiterCore, FollowsAGoodLocalizerAndLearnsTheOffset)
{
  Rig r;
  for (int i = 0; i < 600; ++i) {
    r.step();
    if (i % 2 == 0) {
      r.core.update(0, r.map_at(r.truth, 0.0, 0.9));
    }
    if (i % 10 == 0) {
      r.core.update(1, r.gnss_at(r.truth + 3.0, -2.0));     // a georeference error
    }
  }
  EXPECT_NEAR(r.core.pose().x(), r.truth, 0.05);
  EXPECT_NEAR(r.core.pose().y(), 0.0, 0.05);
  EXPECT_NEAR(r.core.offset(1).x(), 3.0, 0.5);
  EXPECT_NEAR(r.core.offset(1).y(), -2.0, 0.5);
}

TEST(ArbiterCore, HandsOverWithoutAJumpAndKeepsTheOffset)
{
  Rig r;
  for (int i = 0; i < 600; ++i) {
    r.step();
    if (i % 2 == 0) {
      r.core.update(0, r.map_at(r.truth, 0.0, 0.9));
    }
    if (i % 10 == 0) {
      r.core.update(1, r.gnss_at(r.truth + 3.0, -2.0));
    }
  }
  // The robot leaves the map: the localizer is lost, the GNSS (with its offset) holds the pose
  double worst_jump = 0.0;
  for (int i = 0; i < 600; ++i) {
    const Eigen::Vector3d before = r.core.pose();
    r.step();
    if (i % 2 == 0) {
      const auto rep = r.core.update(0, r.map_at(r.truth + 4.0, 3.0, 0.05));
      EXPECT_TRUE(rep.lost);
      EXPECT_FALSE(rep.fused);
    }
    if (i % 10 == 0) {
      r.core.update(1, r.gnss_at(r.truth + 3.0, -2.0));
    }
    worst_jump = std::max(worst_jump, (r.core.pose() - before).head<2>().norm() - 0.1);
  }
  EXPECT_LT(worst_jump, 0.1);
  EXPECT_NEAR(r.core.pose().x(), r.truth, 0.6);
  EXPECT_NEAR(r.core.pose().y(), 0.0, 0.6);
  EXPECT_TRUE(r.core.lost(0));
}

TEST(ArbiterCore, ALostLocalizerIsReseededWithTheEstimate)
{
  Rig r;
  for (int i = 0; i < 50; ++i) {
    r.step();
    if (i % 2 == 0) {
      r.core.update(0, r.map_at(r.truth, 0.0, 0.05));
    }
  }
  const auto rq = r.core.reset_request();
  ASSERT_TRUE(rq.has_value());
  EXPECT_EQ(rq->source, 0u);
  EXPECT_NEAR(rq->pose.x(), r.core.pose().x(), 1e-9);
  r.core.reset_done(0);
  EXPECT_FALSE(r.core.reset_request().has_value());      // not before seed_period
}

TEST(ArbiterCore, AConfidentLocalizerReanchorsTheFilter)
{
  Rig r;
  // Dead reckoning with a wrong start; then a localizer that explains its data, 5 m away
  for (int i = 0; i < 100; ++i) {
    r.step();
  }
  bool reanchored = false;
  for (int i = 0; i < 40; ++i) {
    r.step();
    if (i % 2 == 0) {
      reanchored |= r.core.update(0, r.map_at(r.truth + 5.0, 4.0, 0.95)).reanchored;
    }
  }
  EXPECT_TRUE(reanchored);
  EXPECT_NEAR(r.core.pose().x(), r.truth + 5.0, 0.2);
  EXPECT_NEAR(r.core.pose().y(), 4.0, 0.2);
}

TEST(ArbiterCore, AJumpAnotherSourceRulesOutDoesNotReanchor)
{
  // A GNSS in use for a minute; then a localizer sure of a look-alike place 50 m away
  Rig r(0.0);
  for (int i = 0; i < 600; ++i) {
    r.step();
    if (i % 10 == 0) {
      r.core.update(1, r.gnss_at(r.truth, 0.0));
    }
  }
  for (int i = 0; i < 150; ++i) {
    r.step();
    if (i % 2 == 0) {
      EXPECT_FALSE(r.core.update(0, r.map_at(r.truth + 40.0, 30.0, 0.95)).reanchored);
    }
    if (i % 10 == 0) {
      r.core.update(1, r.gnss_at(r.truth, 0.0));
    }
  }
  EXPECT_NEAR(r.core.pose().x(), r.truth, 2.0);
  EXPECT_NEAR(r.core.pose().y(), 0.0, 2.0);
  EXPECT_TRUE(r.core.reset_request().has_value());      // rejected for long: re-seeded
}

TEST(ArbiterCore, APoorLocalizerDoesNotReanchor)
{
  // With a trusted georeference: a GNSS whose offset is unknown has no authority over a localizer
  Rig r(0.0);
  for (int i = 0; i < 100; ++i) {
    r.step();
    if (i % 10 == 0) {
      r.core.update(1, r.gnss_at(r.truth, 0.0));
    }
  }
  for (int i = 0; i < 100; ++i) {
    r.step();
    if (i % 2 == 0) {
      EXPECT_FALSE(r.core.update(0, r.map_at(r.truth + 5.0, 4.0, 0.42)).reanchored);
    }
    if (i % 10 == 0) {
      r.core.update(1, r.gnss_at(r.truth, 0.0));
    }
  }
  // (it is still fused: nothing but a source of good quality overrides the filter at once)
}

TEST(ArbiterCore, ASourceThatMovesBeyondTheOdometryIsDistrusted)
{
  // A GNSS drifting 1 m/s sideways (multipath) while reporting 0.3 m: rule 2 keeps the pose
  Rig r(0.0);
  for (int i = 0; i < 300; ++i) {
    r.step();
    if (i % 10 == 0) {
      r.core.update(1, r.gnss_at(r.truth, 0.0, 0.3));
    }
  }
  double var = 0.0;
  for (int i = 0; i < 100; ++i) {
    r.step();
    if (i % 10 == 0) {
      var = r.core.update(1, r.gnss_at(r.truth, 0.1 * (i + 10), 0.3)).increment_var;
    }
  }
  EXPECT_GT(var, 0.2);
  EXPECT_LT(std::abs(r.core.pose().y()), 4.0);     // the GNSS went 10 m away
}

TEST(ArbiterCore, ASourceWithoutCovarianceGetsTheObservedOne)
{
  Rig r(0.0);
  easynav::arbiter::UpdateReport rep;
  for (int i = 0; i < 300; ++i) {
    r.step();
    if (i % 10 == 0) {
      Measurement m = r.gnss_at(r.truth + ((i / 10) % 2 ? 0.4 : -0.4), 0.0);
      m.cov.setZero();
      rep = r.core.update(1, m);
    }
  }
  EXPECT_TRUE(rep.fused);
  EXPECT_TRUE(rep.covariance_estimated);
  EXPECT_NEAR(rep.increment_var, 0.32, 0.15);       // increments of +-0.8 m along x
  EXPECT_NEAR(r.core.pose().x(), r.truth, 0.5);
}

TEST(ArbiterCore, TellsOptimisticFromPessimisticCovariances)
{
  Rig a(0.0), b(0.0);
  easynav::arbiter::UpdateReport ra, rb;
  for (int i = 0; i < 300; ++i) {
    a.step();
    b.step();
    if (i % 10 == 0) {
      const double e = (i / 10) % 2 ? 0.4 : -0.4;
      ra = a.core.update(1, a.gnss_at(a.truth + e, 0.0, 0.05));
      rb = b.core.update(1, b.gnss_at(b.truth + e, 0.0, 5.0));
    }
  }
  EXPECT_LT(ra.covariance_ratio, 0.3);
  EXPECT_GT(rb.covariance_ratio, 3.0);
}

TEST(ArbiterCore, LearnsTheGyroBias)
{
  Rig r;
  const double bias = -3.0 * M_PI / 180.0 / 60.0;     // -3 deg/min
  for (int i = 0; i < 1200; ++i) {
    r.step(bias);
    if (i % 2 == 0) {
      r.core.update(0, r.map_at(r.truth, 0.0, 0.9));
    }
  }
  EXPECT_NEAR(r.core.gyro_bias(), bias, 0.3 * std::abs(bias));
}

TEST(ArbiterCore, TheHatBlamesTheOdometryWhenItSlips)
{
  // A localizer and a GNSS that agree; the wheels report jittery distances (slipping)
  Params p;
  p.three_cornered_hat = true;
  SourceConfig map, gnss;
  map.name = "map";
  gnss.name = "gnss";
  gnss.has_yaw = false;
  gnss.min_sigma = 0.3;
  gnss.teaches_scale = false;
  ArbiterCore core(p, {map, gnss});
  core.initialize(0.0, {0.0, 0.0, 0.0}, Eigen::Vector3d(0.09, 0.09, 0.0036).asDiagonal());
  double t = 0.0, truth = 0.0;
  easynav::arbiter::UpdateReport rg;
  for (int i = 0; i < 1200; ++i) {
    t += 0.1;
    truth += 0.1;
    const double slip = (i / 10) % 2 ? 1.6 : 0.4;        // the wheels: +-60 %, second by second
    core.predict(t, {0.1 * slip, 0.0}, 0.0);
    if (i % 2 == 1) {
      Measurement m;
      m.pose = {truth, 0.0, 0.0};
      m.cov = Eigen::Vector3d(0.0025, 0.0025, 0.0004).asDiagonal();
      m.quality = 0.9;
      core.update(0, m);
    }
    if (i % 10 == 9) {
      Measurement g;
      g.pose = {truth, 0.0, 0.0};
      g.cov = Eigen::Vector3d(0.09, 0.09, 1.0).asDiagonal();
      rg = core.update(1, g);
    }
  }
  EXPECT_GT(core.odom_inflation(), 5.0);       // the odometry's noise is found far over its model
  EXPECT_NEAR(core.pose().x(), truth, 0.3);
}

TEST(ArbiterCore, LearnsTheOdometryScale)
{
  Rig r;
  for (int i = 0; i < 600; ++i) {
    r.step(0.0, 0.95);          // the wheels say 5 % less than travelled
    if (i % 2 == 0) {
      r.core.update(0, r.map_at(r.truth, 0.0, 0.9));
    }
  }
  EXPECT_NEAR(r.core.odom_scale(), 1.0 / 0.95 - 1.0, 0.01);
  // then alone: dead reckoning with the scale learnt
  for (int i = 0; i < 300; ++i) {
    r.step(0.0, 0.95);
  }
  EXPECT_NEAR(r.core.pose().x(), r.truth, 0.3);     // 1.5 m off without it
}

int main(int argc, char ** argv)
{
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
