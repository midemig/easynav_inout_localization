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
/// \brief Implementation of ArbiterCore.

#include "easynav_arbiter_localizer/ArbiterCore.hpp"

#include <algorithm>
#include <cmath>

#include "Eigen/Dense"

namespace easynav
{
namespace arbiter
{

namespace
{

constexpr int kBase = 5;      // x, y, yaw, gyro bias, odometry scale

double wrap(double a)
{
  return std::remainder(a, 2.0 * M_PI);
}

Eigen::Matrix2d rot(double a)
{
  const double c = std::cos(a), s = std::sin(a);
  Eigen::Matrix2d r;
  r << c, -s, s, c;
  return r;
}

}  // namespace

ArbiterCore::ArbiterCore(const Params & params, const std::vector<SourceConfig> & sources)
: p_(params), cfg_(sources), src_(sources.size())
{
  int n = kBase;
  for (std::size_t k = 0; k < cfg_.size(); ++k) {
    if (cfg_[k].offset_sigma > 0.0) {
      src_[k].offset_idx = n;
      n += 2;
    }
  }
  x_ = Eigen::VectorXd::Zero(n);
  P_ = Eigen::MatrixXd::Zero(n, n);
  pairs_.assign(cfg_.size() * cfg_.size(), Pair());
}

void ArbiterCore::initialize(double t, const Eigen::Vector3d & pose, const Eigen::Matrix3d & cov)
{
  x_.setZero();
  P_.setZero();
  x_.head<3>() = pose;
  P_.topLeftCorner<3, 3>() = cov;
  P_(3, 3) = p_.gyro_bias_sigma * p_.gyro_bias_sigma;
  P_(4, 4) = p_.odom_scale_sigma * p_.odom_scale_sigma;
  for (std::size_t k = 0; k < cfg_.size(); ++k) {
    const int i = src_[k].offset_idx;
    const auto cfg_idx = i;
    src_[k] = Source();
    src_[k].offset_idx = cfg_idx;
    if (i >= 0) {
      P_.block<2, 2>(i, i) = Eigen::Matrix2d::Identity() * cfg_[k].offset_sigma * cfg_[k].offset_sigma;
    }
  }
  dr_.setZero();
  t_ = last_fused_ = t;
  initialized_ = true;
}

void ArbiterCore::predict(double t, const Eigen::Vector2d & d_body, double d_yaw)
{
  if (!initialized_) {
    return;
  }
  const double dt = std::max(t - t_, 0.0);
  t_ = t;
  // Open loop
  dr_.head<2>() += rot(dr_(2)) * d_body;
  dr_(2) += d_yaw;

  const int n = static_cast<int>(x_.size());
  const double c = std::cos(x_(2)), s = std::sin(x_(2));
  Eigen::MatrixXd F = Eigen::MatrixXd::Identity(n, n);
  const Eigen::Vector2d d = d_body * (1.0 + x_(4));
  F(0, 2) = -s * d.x() - c * d.y();
  F(1, 2) = c * d.x() - s * d.y();
  F(0, 4) = c * d_body.x() - s * d_body.y();
  F(1, 4) = s * d_body.x() + c * d_body.y();
  F(2, 3) = -dt;
  x_(0) += c * d.x() - s * d.y();
  x_(1) += s * d.x() + c * d.y();
  x_(2) += d_yaw - x_(3) * dt;

  const double dist = d_body.norm(), turn = std::abs(d_yaw);
  Eigen::Matrix2d Qb = Eigen::Matrix2d::Zero();
  Qb(0, 0) = p_.odom_long_var * dist * odom_inflation_ + 1e-8;
  Qb(1, 1) = p_.odom_lat_var * dist * odom_inflation_ + 1e-8;
  Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(n, n);
  Q.topLeftCorner<2, 2>() = rot(x_(2)) * Qb * rot(x_(2)).transpose();
  Q(2, 2) = p_.odom_rotation_var * turn + p_.heading_drift_var * dt;
  Q(3, 3) = p_.gyro_bias_walk * dt;
  Q(4, 4) = p_.odom_scale_walk * dist;
  for (auto & s_k : src_) {
    s_k.odom_var_since += 0.5 * (p_.odom_long_var + p_.odom_lat_var) * dist;
  }
  for (const auto & s_k : src_) {
    if (s_k.offset_idx >= 0) {
      Q.block<2, 2>(s_k.offset_idx, s_k.offset_idx) =
        Eigen::Matrix2d::Identity() * p_.offset_drift * dt;
    }
  }
  P_ = F * P_ * F.transpose() + Q;
}

Eigen::Vector2d ArbiterCore::rotated_lever(std::size_t k, double yaw) const
{
  return rot(yaw) * cfg_[k].lever;
}

Eigen::Vector2d ArbiterCore::offset(std::size_t k) const
{
  const int i = src_[k].offset_idx;
  return i >= 0 ? Eigen::Vector2d(x_.segment<2>(i)) : Eigen::Vector2d(Eigen::Vector2d::Zero());
}

void ArbiterCore::hat(std::size_t k, const Eigen::Vector2d & base)
{
  // Common epochs of k (now) with every source j measured just before (its estimate moved here
  // by the little the odometry did since): increments of k, j and the odometry over them
  auto & s = src_[k];
  const Eigen::Matrix2d to_map = rot(x_(2) - dr_(2));
  const Eigen::Vector2d dr_base = dr_.head<2>();
  const double model_m = 0.5 * (p_.odom_long_var + p_.odom_lat_var);
  double own = 0.0, odo_m = 0.0;
  int found = 0;
  for (std::size_t j = 0; j < src_.size(); ++j) {
    if (j == k || t_ - src_[j].last_time > 0.5 * p_.increment_max_gap / 2.5) {
      continue;
    }
    auto & pr = pairs_[k * src_.size() + j];
    const Eigen::Vector2d zj = src_[j].last_base + to_map * (dr_base - src_[j].last_dr_base);
    if (pr.has_prev && t_ - pr.t < p_.increment_max_gap) {
      const Eigen::Vector2d d_o = to_map * (dr_base - pr.dr) * (1.0 + x_(4));
      const Eigen::Vector2d d_k = base - pr.zk, d_j = zj - pr.zj;
      const double a = p_.increment_alpha;
      pr.v_ko += a * (std::min((d_k - d_o).squaredNorm() / 2.0, 25.0) - pr.v_ko);
      pr.v_jo += a * (std::min((d_j - d_o).squaredNorm() / 2.0, 25.0) - pr.v_jo);
      pr.v_kj += a * (std::min((d_k - d_j).squaredNorm() / 2.0, 25.0) - pr.v_kj);
      pr.dist += a * (d_o.norm() - pr.dist);
      ++pr.n;
    } else {
      pr.n = 0;
    }
    pr.has_prev = true;
    pr.t = t_;
    pr.zk = base;
    pr.zj = zj;
    pr.dr = dr_base;
    if (pr.n >= 5) {
      own += std::max(0.5 * (pr.v_ko + pr.v_kj - pr.v_jo), 0.0);
      if (pr.dist > 0.05) {
        odo_m += std::max(0.5 * (pr.v_ko + pr.v_jo - pr.v_kj), 0.0) / pr.dist;
      } else {
        odo_m += model_m;
      }
      ++found;
    }
  }
  s.last_base = base;
  s.last_dr_base = dr_base;
  s.last_time = t_;
  if (found > 0) {
    s.hat_var = own / found;
    s.hat_time = t_;
    hat_odom_var_m_ = odo_m / found;
    odom_inflation_ = std::clamp(hat_odom_var_m_ / model_m, 1.0, 100.0);
  } else if (t_ - s.hat_time > p_.increment_max_gap) {
    s.hat_var = -1.0;
  }
}

UpdateReport ArbiterCore::update(std::size_t k, const Measurement & m)
{
  UpdateReport rep;
  if (!initialized_) {
    return rep;
  }
  const auto & c = cfg_[k];
  auto & s = src_[k];
  const int n = static_cast<int>(x_.size());
  const int dim = c.has_yaw ? 3 : 2;
  const bool has_quality = std::isfinite(m.quality);

  // Rule 2: its increment against the odometry's since its last measurement
  const Eigen::Vector2d dr_point = dr_.head<2>() + rot(dr_(2)) * c.lever;
  if (s.has_prev && t_ - s.prev_t < p_.increment_max_gap) {
    const Eigen::Vector2d d =
      (m.pose.head<2>() - s.prev_z) -
      rot(x_(2) - dr_(2)) * (dr_point - s.prev_dr) * (1.0 + x_(4));
    s.increment_var += p_.increment_alpha * (std::min(d.squaredNorm() / 2.0, 25.0) - s.increment_var);
    ++s.increments;
  }
  s.has_prev = true;
  s.prev_t = t_;
  s.prev_z = m.pose.head<2>();
  s.prev_dr = dr_point;
  double floor_var = p_.increment_floor_from_odometry ? s.odom_var_since :
    p_.increment_floor * p_.increment_floor;
  if (p_.three_cornered_hat) {
    hat(k, m.pose.head<2>() - rot(x_(2)) * c.lever);
    // without a third corner: the odometry's share as the hat last found it (else as modelled)
    floor_var = s.odom_var_since * odom_inflation_;
  }
  s.odom_var_since = 0.0;
  double extra = std::max(s.increment_var - floor_var, 0.0);
  if (p_.three_cornered_hat && s.hat_var >= 0.0) {
    extra = s.hat_var;
  }
  rep.increment_var = s.increment_var;
  // Its covariance: the reported one, or (none given) what its increments scatter
  const Eigen::Matrix2d reported = m.cov.topLeftCorner<2, 2>();
  const bool has_cov = reported.allFinite() && reported.trace() > 1e-12;
  const bool observed = s.increments >= 5;
  if (has_cov && observed && s.increment_var > 1e-12) {
    rep.covariance_ratio = std::sqrt(0.5 * reported.trace() / s.increment_var);
  }
  if (!has_cov && !observed) {
    return rep;                  // nothing to weigh it with yet
  }
  if (s.offset_idx >= 0) {
    P_.block<2, 2>(s.offset_idx, s.offset_idx) += Eigen::Matrix2d::Identity() * extra;
  }

  // Rule 1: a lost source says so
  const double min_quality = p_.quality_as_probability ? 0.5 : c.min_quality;
  const double good_quality = p_.quality_as_probability ? 0.5 : c.good_quality;
  if (has_quality && m.quality < min_quality) {
    rep.lost = true;
    if (s.lost_since < 0.0) {
      s.lost_since = t_;
    }
    s.strikes = 0;
    s.rejected_since = -1.0;
    return rep;
  }
  s.lost_since = -1.0;

  // Measurement model: the measured point (+ its offset), the heading
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(dim, n);
  const Eigen::Vector2d lev = rotated_lever(k, x_(2));
  H(0, 0) = H(1, 1) = 1.0;
  H(0, 2) = -lev.y();
  H(1, 2) = lev.x();
  Eigen::VectorXd nu(dim);
  nu.head<2>() = m.pose.head<2>() - x_.head<2>() - lev;
  if (s.offset_idx >= 0) {
    H(0, s.offset_idx) = H(1, s.offset_idx + 1) = 1.0;
    nu.head<2>() -= x_.segment<2>(s.offset_idx);
  }
  if (c.has_yaw) {
    H(2, 2) = 1.0;
    nu(2) = wrap(m.pose.z() - x_(2));
  }
  Eigen::MatrixXd R = m.cov.topLeftCorner(dim, dim);
  if (!has_cov) {
    R.setZero();
    R(0, 0) = R(1, 1) = s.increment_var;
    extra = 0.0;
    rep.covariance_estimated = true;
  }
  if (c.has_yaw && !(std::isfinite(R(2, 2)) && R(2, 2) > 0.0)) {
    R.row(2).setZero();
    R.col(2).setZero();
  }
  double bound = 0.0;
  if (has_quality && !p_.quality_as_probability) {
    const double q = std::clamp(m.quality / c.full_quality, 1e-3, 1.0);
    bound = c.unexplained_pull * (1.0 - q) / q;
  }
  R(0, 0) += c.min_sigma * c.min_sigma + bound * bound + extra;
  R(1, 1) += c.min_sigma * c.min_sigma + bound * bound + extra;
  if (c.has_yaw) {
    R(2, 2) += c.min_yaw_sigma * c.min_yaw_sigma + bound * bound / 25.0;
  }
  if (p_.correlation_from_innovations) {
    const Eigen::Vector2d v = nu.head<2>();
    if (s.has_innovation) {
      s.innovation_cross += 0.05 * (v.dot(s.prev_innovation) - s.innovation_cross);
      s.innovation_power += 0.05 * (0.5 * (v.squaredNorm() + s.prev_innovation.squaredNorm()) -
        s.innovation_power);
    }
    s.has_innovation = true;
    s.prev_innovation = v;
    const double r = s.innovation_power > 1e-12 ?
      std::clamp(s.innovation_cross / s.innovation_power, 0.0, 0.98) : 0.0;
    R *= (1.0 + r) / (1.0 - r);
  } else if (p_.covariance_intersection) {
    // nothing here: the weights of prior and measurement are chosen at the update
  } else if (s.last_update >= 0.0 && t_ > s.last_update) {
    R *= std::max(c.correlation_time / (t_ - s.last_update), 1.0);
  } else {
    R *= std::max(c.correlation_time, 1.0);
  }
  s.last_update = t_;

  const double gate = c.has_yaw ? p_.gate3 : p_.gate2;
  auto nis_of = [&]() {
      const Eigen::MatrixXd S = H * P_ * H.transpose() + R;
      return nu.dot(S.ldlt().solve(nu));
    };
  double nis = nis_of();
  rep.nis = nis;
  if (nis > gate) {
    ++s.strikes;
    if (s.rejected_since < 0.0) {
      s.rejected_since = t_;
    }
  } else {
    s.strikes = 0;
    s.rejected_since = -1.0;
  }
  // Rule 3: evidence wins
  // (not where a source that agrees with the filter says the robot cannot be)
  bool vetoed = false;
  for (std::size_t j = 0; j < src_.size(); ++j) {
    if (j != k && t_ - src_[j].last_agreed <= p_.reanchor_veto_time) {
      const Eigen::Vector2d jump = nu.head<2>();
      vetoed |= jump.dot(src_[j].agreed_S.ldlt().solve(jump)) > p_.reanchor_veto;
    }
  }
  if (s.strikes >= p_.reanchor_strikes && has_quality && m.quality >= good_quality && !vetoed) {
    Eigen::Vector3d d = Eigen::Vector3d::Zero();
    d.head(dim) = nu;
    P_.topLeftCorner<3, 3>() += d * d.transpose();
    s.strikes = 0;
    s.rejected_since = -1.0;
    rep.reanchored = true;
    nis = nis_of();
  }
  if (nis > gate) {
    R *= (nis / gate) * (nis / gate);
  }
  if (nis <= gate) {
    s.last_agreed = t_;
    s.agreed_S = (H * P_ * H.transpose() + R).topLeftCorner<2, 2>();
  }
  // Covariance intersection: prior over w and measurement over (1 - w), with the w that leaves the
  // smallest pose covariance (golden section)
  double w = 1.0;
  Eigen::MatrixXd Pp = P_, Rm = R;
  if (p_.covariance_intersection) {
    // (only the pose is discounted: the slow states, which no measurement observes alone, would
    // otherwise lose information at every update)
    auto discounted = [&](double v) {
        Eigen::VectorXd d = Eigen::VectorXd::Ones(n);
        d.head<3>().setConstant(1.0 / std::sqrt(v));
        return Eigen::MatrixXd(d.asDiagonal() * P_ * d.asDiagonal());
      };
    auto cost = [&](double v) {
        const Eigen::MatrixXd Pv = discounted(v), Rv = R / (1.0 - v);
        const Eigen::MatrixXd Kv = Pv * H.transpose() * (H * Pv * H.transpose() + Rv).inverse();
        return ((Eigen::MatrixXd::Identity(n, n) - Kv * H) * Pv).topLeftCorner<2, 2>().trace();
      };
    double lo = 0.02, hi = 0.98;
    const double g = 0.6180339887;
    double a1 = hi - g * (hi - lo), a2 = lo + g * (hi - lo);
    double f1 = cost(a1), f2 = cost(a2);
    for (int it = 0; it < 12; ++it) {
      if (f1 < f2) {
        hi = a2; a2 = a1; f2 = f1; a1 = hi - g * (hi - lo); f1 = cost(a1);
      } else {
        lo = a1; a1 = a2; f1 = f2; a2 = lo + g * (hi - lo); f2 = cost(a2);
      }
    }
    w = 0.5 * (lo + hi);
    Pp = discounted(w);
    Rm = R / (1.0 - w);
  }
  const Eigen::MatrixXd S = H * Pp * H.transpose() + Rm;
  Eigen::MatrixXd K = Pp * H.transpose() * S.inverse();
  if (!c.teaches_scale) {
    K.row(4).setZero();
  }
  const Eigen::MatrixXd A = Eigen::MatrixXd::Identity(n, n) - K * H;
  const Eigen::MatrixXd Pu = A * Pp * A.transpose() + K * Rm * K.transpose();
  const Eigen::VectorXd dx = K * nu;
  if (p_.quality_as_probability && has_quality) {
    // valid with probability q: the update weighed by q, plus the spread between both cases
    const double q = std::clamp(m.quality, 0.0, 1.0);
    x_ += q * dx;
    P_ = q * Pu + (1.0 - q) * P_ + q * (1.0 - q) * dx * dx.transpose();
  } else {
    x_ += dx;
    P_ = Pu;
  }
  x_(2) = wrap(x_(2));
  rep.fused = true;
  last_fused_ = t_;
  return rep;
}

std::optional<ResetRequest> ArbiterCore::reset_request() const
{
  if (!initialized_) {
    return std::nullopt;
  }
  for (std::size_t k = 0; k < cfg_.size(); ++k) {
    const auto & s = src_[k];
    if (!cfg_[k].takes_resets || t_ - s.last_seed < p_.seed_period) {
      continue;
    }
    const bool lost = s.lost_since >= 0.0 && t_ - s.lost_since >= p_.lost_time;
    const bool rejected = s.rejected_since >= 0.0 && t_ - s.rejected_since >= p_.rejected_time;
    if (lost || rejected) {
      ResetRequest r;
      r.source = k;
      r.pose = x_.head<3>();
      r.cov = P_.topLeftCorner<3, 3>();
      r.cov.diagonal() += Eigen::Vector3d(0.01, 0.01, 0.0004);
      return r;
    }
  }
  return std::nullopt;
}

void ArbiterCore::reset_done(std::size_t k)
{
  auto & s = src_[k];
  s.last_seed = t_;
  s.has_prev = false;
  s.strikes = 0;
  s.rejected_since = -1.0;
}

}  // namespace arbiter
}  // namespace easynav
