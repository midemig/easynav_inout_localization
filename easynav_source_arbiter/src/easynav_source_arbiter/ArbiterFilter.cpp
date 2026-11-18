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
/// \brief Implementation of ArbiterFilter.

#include <algorithm>
#include <cmath>
#include <limits>

#include "Eigen/Cholesky"
#include "Eigen/Eigenvalues"
#include "Eigen/Geometry"
#include "Eigen/LU"

#include "easynav_source_arbiter/ArbiterFilter.hpp"

namespace easynav
{
namespace arbiter
{

namespace
{

double wrap(double a)
{
  return std::remainder(a, 2.0 * M_PI);
}

Eigen::Matrix2d rot(double yaw)
{
  return Eigen::Rotation2Dd(yaw).toRotationMatrix();
}

/// Largest eigenvalue of a symmetric 2x2 matrix.
double max_eigen(const Eigen::Matrix2d & m)
{
  return Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d>(0.5 * (m + m.transpose())).eigenvalues()(1);
}

/// Squared Mahalanobis norm of v under S (infinite if S is singular).
template<typename V, typename M>
double mahalanobis2(const V & v, const M & S)
{
  const auto ldlt = S.ldlt();
  if (ldlt.info() != Eigen::Success) {
    return std::numeric_limits<double>::infinity();
  }
  return v.dot(ldlt.solve(v));
}

/// Square diagonal matrix of three deviations.
Eigen::Matrix3d diag3(double sxy, double syaw)
{
  return Eigen::Vector3d(sxy * sxy, sxy * sxy, syaw * syaw).asDiagonal();
}

}  // namespace

template<int N>
Eigen::Matrix<double, N, N> cover(
  const Eigen::Matrix<double, N, N> & a, const Eigen::Matrix<double, N, N> & b)
{
  using M = Eigen::Matrix<double, N, N>;
  Eigen::LLT<M> llt(0.5 * (a + a.transpose()));
  if (llt.info() != Eigen::Success) {
    return a + b;
  }
  // In the coordinates where a is the identity, b's eigenvalues under 1 are raised to 1
  const M L = llt.matrixL();
  const M Li = L.inverse();
  const M w = Li * (0.5 * (b + b.transpose())) * Li.transpose();
  Eigen::SelfAdjointEigenSolver<M> es(w);
  const auto ev = es.eigenvalues().cwiseMax(1.0);
  return L * es.eigenvectors() * ev.asDiagonal() * es.eigenvectors().transpose() *
         L.transpose();
}

template Eigen::Matrix<double, 2, 2> cover<2>(
  const Eigen::Matrix<double, 2, 2> &, const Eigen::Matrix<double, 2, 2> &);
template Eigen::Matrix<double, 3, 3> cover<3>(
  const Eigen::Matrix<double, 3, 3> &, const Eigen::Matrix<double, 3, 3> &);

void
ArbiterFilter::Source::record(bool pass, const Params & p, double t)
{
  results.push_back(pass);
  while (static_cast<int>(results.size()) > p.fail_window) {
    results.pop_front();
  }
  passes = pass ? passes + 1 : 0;
  const int fails = static_cast<int>(std::count(results.begin(), results.end(), false));
  if (status == Status::kActive && fails >= p.fail_count) {
    status = Status::kExcluded;
    results.clear();
    last_change = t;
  } else if (status == Status::kExcluded && passes >= p.ok_count) {
    status = Status::kActive;
    results.clear();
    last_change = t;
  }
}

void
ArbiterFilter::Moment::update(
  const Eigen::Vector3d & d, const Eigen::Matrix3d & expected, int dims, int window,
  double weight_scale)
{
  // Beyond the 99 % gate the weight falls as (gate / q)^2: a jump counts as one at the gate at
  // most, a gross fault (a slide, a lost source) as an ordinary increment
  const double gate = dims == 2 ? 9.21 : 11.34;
  const double q = dims == 2 ?
    mahalanobis2(Eigen::Vector2d(d.head<2>()), Eigen::Matrix2d(expected.topLeftCorner<2, 2>())) :
    mahalanobis2(d, expected);
  const double w = weight_scale *
    (!std::isfinite(q) ? 0.0 : (q > gate ? (gate / q) * (gate / q) : 1.0));
  Eigen::Vector3d dd = d;
  if (dims == 2) {
    dd.z() = 0.0;
  }
  n += 1.0;
  const double lambda = 1.0 / std::min(n, static_cast<double>(window));
  S += lambda * (w * dd * dd.transpose() - S);
}

ArbiterFilter::ArbiterFilter(const Params & params, const std::vector<SourceConfig> & sources)
: p_(params), cfg_(sources)
{
  int next = kScale + 1;
  for (auto & c : cfg_) {
    if (c.sensor.empty()) {
      c.sensor = c.name;
    }
    if (!c.absolute) {
      c.anchor = c.bias = false;
    }
    if (c.anchor) {
      c.bias = false;
    }
    bias_idx_.push_back(c.bias ? next : -1);
    next += c.bias ? 4 : 0;
  }
  n_ = next + 3;
  x_ = Eigen::VectorXd::Zero(n_);
  P_ = Eigen::MatrixXd::Identity(n_, n_);
  src_.assign(cfg_.size(), Source());
  const std::size_t n = cfg_.size() + 1;
  C_.assign(n, Eigen::Matrix3d::Identity() * 1e-2);
  resolved_.assign(n, false);
  jit_fast_.assign(cfg_.size(), Moment());
  jit_slow_.assign(cfg_.size(), Moment());
  C_[0] = odom_model(1.0, 0.0, 1.0);
  for (std::size_t k = 0; k < cfg_.size(); ++k) {
    if (!cfg_[k].has_yaw) {
      C_[k + 1](2, 2) = 1.0;
    }
  }
}

Eigen::Matrix3d
ArbiterFilter::odom_model(double dist, double turn, double dt) const
{
  // The odometry's noise model over a stretch: per metre along and across, per radian and second
  Eigen::Matrix3d m = Eigen::Matrix3d::Zero();
  m(0, 0) = p_.odom_long_var * dist;
  m(1, 1) = p_.odom_lat_var * dist;
  m(2, 2) = p_.odom_rotation_var * turn + p_.heading_drift_var * dt;
  return m;
}

void
ArbiterFilter::initialize(double t, const Eigen::Vector3d & pose, const Eigen::Matrix3d & cov)
{
  x_.setZero();
  x_.head<3>() = pose;
  P_.setZero();
  P_.topLeftCorner<3, 3>() = cover<3>(diag3(p_.initial_sigma, p_.initial_yaw_sigma), cov);
  P_(kScale, kScale) = p_.odom_scale_sigma * p_.odom_scale_sigma;
  for (std::size_t k = 0; k < cfg_.size(); ++k) {
    const int b = bias_idx_[k];
    if (b >= 0) {
      const double s2 = cfg_[k].bias_sigma * cfg_[k].bias_sigma;
      const double m2 = cfg_[k].multipath_sigma * cfg_[k].multipath_sigma;
      P_.block<2, 2>(b, b) = s2 * Eigen::Matrix2d::Identity();
      P_.block<2, 2>(b + 2, b + 2) = m2 * Eigen::Matrix2d::Identity();
      src_[k].rate = 2.0 * m2 / cfg_[k].multipath_tau * Eigen::Matrix2d::Identity();
    }
    src_[k].prev.reset();
  }
  t_ = win_start_ = last_fused_ = t;
  win_start_yaw_ = pose.z();
  win_flow_.setZero();
  win_yaw_ = win_dist_ = win_turn_ = 0.0;
  scale_travel_ = 0.0;
  recent_.clear();
  clone();
  initialized_ = true;
}

void
ArbiterFilter::clone()
{
  const int c = clone_index();
  x_.segment<3>(c) = x_.head<3>();
  P_.block(c, 0, 3, n_) = P_.block(0, 0, 3, n_);
  P_.block(0, c, n_, 3) = P_.block(0, 0, n_, 3);
  P_.block<3, 3>(c, c) = P_.block<3, 3>(0, 0);
}

Eigen::Vector2d
ArbiterFilter::measured_point(const Eigen::VectorXd & x, std::size_t k) const
{
  Eigen::Vector2d p = x.head<2>() + rot(x(2)) * cfg_[k].lever;
  if (bias_idx_[k] >= 0) {
    p += x.segment<2>(bias_idx_[k]) + x.segment<2>(bias_idx_[k] + 2);
  }
  return p;
}

Eigen::Vector2d
ArbiterFilter::bias_of(std::size_t k) const
{
  const int b = bias_idx_[k];
  return b < 0 ? Eigen::Vector2d::Zero() : Eigen::Vector2d(x_.segment<2>(b) + x_.segment<2>(b + 2));
}

Eigen::Matrix2d
ArbiterFilter::bias_cov_of(std::size_t k) const
{
  const int b = bias_idx_[k];
  if (b < 0) {
    return Eigen::Matrix2d::Zero();
  }
  return P_.block<2, 2>(b, b) + P_.block<2, 2>(b + 2, b + 2) + P_.block<2, 2>(b, b + 2) +
         P_.block<2, 2>(b + 2, b);
}

void
ArbiterFilter::reset_multipath(Eigen::MatrixXd & P, std::size_t k) const
{
  // Its multipath may be anything a multipath of it can be
  const int m = bias_idx_[k] + 2;
  const double m2 = cfg_[k].multipath_sigma * cfg_[k].multipath_sigma;
  P.block<2, 2>(m, m) = cover<2>(
    Eigen::Matrix2d(m2 * Eigen::Matrix2d::Identity()), Eigen::Matrix2d(P.block<2, 2>(m, m)));
}

Eigen::MatrixXd
ArbiterFilter::absolute_jacobian(std::size_t k) const
{
  const int rows = cfg_[k].has_yaw ? 3 : 2;
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(rows, n_);
  H.block<2, 2>(0, 0) = Eigen::Matrix2d::Identity();
  const double c = std::cos(x_(2)), s = std::sin(x_(2));
  const Eigen::Vector2d & l = cfg_[k].lever;
  H(0, 2) = -s * l.x() - c * l.y();
  H(1, 2) = c * l.x() - s * l.y();
  if (bias_idx_[k] >= 0) {
    H.block<2, 2>(0, bias_idx_[k]) = Eigen::Matrix2d::Identity();
    H.block<2, 2>(0, bias_idx_[k] + 2) = Eigen::Matrix2d::Identity();
  }
  if (rows == 3) {
    H(2, 2) = 1.0;
  }
  return H;
}

void
ArbiterFilter::predict(double t, const Eigen::Vector2d & d_body, double d_yaw)
{
  if (!initialized_) {
    return;
  }
  const double dt = std::max(0.0, t - t_);
  t_ = std::max(t, t_);
  const double turn = std::abs(d_yaw);

  const double mid = x_(2) + 0.5 * d_yaw;
  const Eigen::Vector2d dp_raw = rot(mid) * d_body;
  const Eigen::Vector2d dp = (1.0 + x_(kScale)) * dp_raw;
  const double dist = d_body.norm();

  Eigen::MatrixXd F = Eigen::MatrixXd::Identity(n_, n_);
  F(0, 2) = -dp.y();
  F(1, 2) = dp.x();
  scale_travel_ += dist;
  if (scale_travel_ >= p_.odom_scale_warmup) {
    F(0, kScale) = dp_raw.x();
    F(1, kScale) = dp_raw.y();
  }

  // The odometry's noise along and across the motion (the hat's once it resolves it)
  Eigen::Matrix3d m = odom_model(dist, turn, dt);
  if (resolved_[0] && odom_model_n_ > 0.0) {
    for (int a = 0; a < 3; ++a) {
      m(a, a) *= std::clamp(C_[0](a, a) / std::max(odom_model_avg_(a, a), 1e-12), 0.25, 4.0);
    }
  }
  Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(n_, n_);
  const Eigen::Matrix2d Rm = rot(mid);
  Q.topLeftCorner<2, 2>() = Rm * m.topLeftCorner<2, 2>() * Rm.transpose();
  Q(2, 2) = m(2, 2);
  // Each bias: the permanent part a slow random walk; the multipath Gauss-Markov, moving at most
  // as fast as the hat sees its source move, faster if its source says it is degrading
  for (std::size_t k = 0; k < cfg_.size(); ++k) {
    const int b = bias_idx_[k];
    if (b < 0) {
      continue;
    }
    Q.block<2, 2>(b, b) = cfg_[k].bias_drift * dt * Eigen::Matrix2d::Identity();
    const int mp = b + 2;
    const double phi = std::exp(-dt / cfg_[k].multipath_tau);
    F(mp, mp) = F(mp + 1, mp + 1) = phi;
    const double m2 = cfg_[k].multipath_sigma * cfg_[k].multipath_sigma;
    const double q = std::min(m2 * (1.0 - phi * phi), 0.5 * src_[k].rate.trace() * dt);
    // (only while it is reporting: an old report says nothing of now)
    const bool reporting = src_[k].last_seen >= 0.0 && t_ - src_[k].last_seen <= 2.0;
    Q.block<2, 2>(mp, mp) = cover<2>(
      Eigen::Matrix2d(std::max(q, 1e-12) * Eigen::Matrix2d::Identity()),
      Eigen::Matrix2d((reporting ? src_[k].reported : Eigen::Matrix2d::Zero().eval()) *
      (1.0 - phi * phi)));
    x_.segment<2>(mp) *= phi;
  }

  x_.head<2>() += dp;
  x_(2) = wrap(x_(2) + d_yaw);
  P_ = F * P_ * F.transpose() + Q;
  P_ = 0.5 * (P_ + P_.transpose());

  win_flow_ += dp;
  win_yaw_ += d_yaw;
  win_dist_ += dist;
  win_turn_ += turn;
}

void
ArbiterFilter::add_relative(std::size_t k, double t, const Eigen::Vector3d & pose)
{
  if (k >= cfg_.size() || cfg_[k].absolute) {
    return;
  }
  auto & h = src_[k].history;
  if (!h.empty() && t <= h.back().first) {
    return;
  }
  h.emplace_back(t, pose);
  while (h.size() > 2 && t - h.front().first > 30.0) {
    h.pop_front();
  }
}

std::optional<Eigen::Vector3d>
ArbiterFilter::relative_increment(std::size_t k, double a, double b) const
{
  // Its pose at a and b (linear interpolation), its increment in its own frame at a
  const auto & h = src_[k].history;
  if (h.size() < 2 || h.front().first > a + 0.05 || h.back().first < b - 0.25) {
    return std::nullopt;
  }
  auto at = [&h](double t) -> std::optional<Eigen::Vector3d> {
      auto it = std::lower_bound(
        h.begin(), h.end(), t, [](const auto & e, double v) {return e.first < v;});
      if (it == h.end()) {
        // After its last pose (it comes a scan late): its last motion, carried on
        const auto & p1 = h.back();
        const auto & p0 = *(h.end() - 2);
        const double dt = p1.first - p0.first;
        if (dt <= 0.0 || dt > 1.0) {
          return std::nullopt;
        }
        const double s = (t - p1.first) / dt;
        Eigen::Vector3d r = p1.second + s * (p1.second - p0.second);
        r.z() = p1.second.z() + s * wrap(p1.second.z() - p0.second.z());
        return r;
      }
      if (it == h.begin()) {
        return it->second;
      }
      const auto & p1 = *it;
      const auto & p0 = *(it - 1);
      if (p1.first - p0.first > 1.0) {
        return std::nullopt;
      }
      const double s = (t - p0.first) / (p1.first - p0.first);
      Eigen::Vector3d r = p0.second + s * (p1.second - p0.second);
      r.z() = p0.second.z() + s * wrap(p1.second.z() - p0.second.z());
      return r;
    };
  const auto pa = at(a), pb = at(b);
  if (!pa || !pb) {
    return std::nullopt;
  }
  const Eigen::Vector2d d = rot(-pa->z()) * (pb->head<2>() - pa->head<2>());
  return Eigen::Vector3d(d.x(), d.y(), wrap(pb->z() - pa->z()));
}

void
ArbiterFilter::update(
  const Eigen::VectorXd & nu, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
  bool hold_biases, bool hold_scale)
{
  const Eigen::MatrixXd S = H * P_ * H.transpose() + R;
  Eigen::MatrixXd K = P_ * H.transpose() * S.inverse();
  // What is held is not learnt (its uncertainty counts): the Joseph form keeps the covariance
  // right for this gain
  if (hold_biases) {
    for (int b : bias_idx_) {
      if (b >= 0) {
        K.middleRows(b, 4).setZero();
      }
    }
  }
  if (hold_scale) {
    K.row(kScale).setZero();
  }
  x_ += K * nu;
  x_(2) = wrap(x_(2));
  x_(clone_index() + 2) = wrap(x_(clone_index() + 2));
  const Eigen::MatrixXd IKH = Eigen::MatrixXd::Identity(n_, n_) - K * H;
  P_ = IKH * P_ * IKH.transpose() + K * R * K.transpose();
  P_ = 0.5 * (P_ + P_.transpose());
}

void
ArbiterFilter::solve_hat()
{
  // Every pair's moment S_ij = C_i + C_j, solved entry by entry by weighted least squares
  // (weight: the sampling information of a second moment), with the odometry's model as a weak
  // prior and every source's previous value as a much weaker one (what no pair determines stays)
  const std::size_t n = C_.size();
  std::vector<Eigen::Matrix3d> out = C_;
  std::vector<double> rel_se(n, std::numeric_limits<double>::infinity());
  const Eigen::Matrix3d M = odom_model_n_ > 0.0 ? odom_model_avg_ : odom_model(1.0, 0.0, 1.0);
  for (int r = 0; r < 3; ++r) {
    for (int c = r; c < 3; ++c) {
      const bool yaw = (r == 2 || c == 2);
      std::vector<Eigen::VectorXd> rows;
      std::vector<double> rhs, w;
      for (const auto & [key, m] : moments_) {
        const auto [i, j] = key;
        if (m.n < p_.min_samples || (yaw && (!yaw_of(i) || !yaw_of(j)))) {
          continue;
        }
        Eigen::VectorXd a = Eigen::VectorXd::Zero(n);
        a(i) = 1.0;
        a(j) = 1.0;
        rows.push_back(a);
        rhs.push_back(m.S(r, c));
        const double var = (m.S(r, r) * m.S(c, c) + m.S(r, c) * m.S(r, c)) /
          std::min(m.n, static_cast<double>(p_.window));
        w.push_back(1.0 / std::max(var, 1e-18));
      }
      Eigen::VectorXd a0 = Eigen::VectorXd::Zero(n);
      a0(0) = 1.0;
      rows.push_back(a0);
      rhs.push_back(M(r, c));
      w.push_back(p_.odom_prior_weight / std::max(M(r, r) * M(c, c) + M(r, c) * M(r, c), 1e-18));
      const double wmax = *std::max_element(w.begin(), w.end());
      for (std::size_t i = 0; i < n; ++i) {
        Eigen::VectorXd a = Eigen::VectorXd::Zero(n);
        a(i) = 1.0;
        rows.push_back(a);
        if (yaw && !yaw_of(i)) {   // no yaw: pinned
          rhs.push_back(0.0);
          w.push_back(wmax);
        } else {
          rhs.push_back(C_[i](r, c));
          w.push_back(1e-6 * wmax);
        }
      }
      Eigen::MatrixXd A(rows.size(), n);
      Eigen::VectorXd b(rows.size()), W(rows.size());
      for (std::size_t k = 0; k < rows.size(); ++k) {
        A.row(k) = rows[k].transpose();
        b(k) = rhs[k];
        W(k) = w[k];
      }
      const Eigen::MatrixXd N = A.transpose() * W.asDiagonal() * A;
      const Eigen::VectorXd sol = N.ldlt().solve(A.transpose() * W.asDiagonal() * b);
      const Eigen::MatrixXd V = N.inverse();
      for (std::size_t i = 0; i < n; ++i) {
        if (yaw && !yaw_of(i)) {
          continue;
        }
        out[i](r, c) = out[i](c, r) = sol(i);
        if (r == 0 && c == 0) {
          rel_se[i] = std::sqrt(std::max(V(i, i), 0.0)) / std::max(std::abs(sol(i)), 1e-12);
        }
      }
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    const bool relative = i == 0 || !cfg_[i - 1].absolute;
    const double f = relative ? p_.min_relative_sigma : p_.min_increment_sigma;
    const double fy = relative ? p_.min_relative_yaw_sigma : p_.min_increment_yaw_sigma;
    if (!yaw_of(i)) {
      out[i](0, 2) = out[i](2, 0) = out[i](1, 2) = out[i](2, 1) = 0.0;
      out[i](2, 2) = fy * fy;
    }
    C_[i] = cover<3>(diag3(f, fy), out[i]);
    // Resolved when the data, not the priors, fix it within a factor of two
    resolved_[i] = rel_se[i] < 0.5;
  }
}

EpochReport
ArbiterFilter::epoch(double t, const std::vector<std::optional<Measurement>> & absolute)
{
  const std::size_t ns = cfg_.size(), n = ns + 1;
  EpochReport r;
  r.t = t;
  r.present.assign(ns, false);
  r.fused.assign(ns, false);
  r.q.assign(ns, -1.0);
  r.nis.assign(ns, -1.0);
  r.slide.assign(ns, false);
  std::vector<std::optional<Measurement>> meas(ns);
  for (std::size_t k = 0; k < ns && k < absolute.size(); ++k) {
    if (cfg_[k].absolute && absolute[k]) {
      meas[k] = absolute[k];
      r.present[k] = true;
    }
  }
  if (!initialized_) {
    // From the first anchor with a heading
    for (std::size_t k = 0; k < ns; ++k) {
      if (meas[k] && cfg_[k].anchor && cfg_[k].has_yaw) {
        initialize(t, meas[k]->pose, meas[k]->cov);
        break;
      }
    }
    return r;
  }
  t_ = std::max(t, t_);
  const double dt_win = std::max(t - win_start_, 1e-3);

  // A source absent for long is out: it has to prove itself again when it comes back
  for (std::size_t k = 0; k < ns; ++k) {
    auto & s = src_[k];
    if (r.present[k]) {
      s.last_seen = t;
      s.last = meas[k];
      s.quality = meas[k]->quality;
      s.fit_at_filter = meas[k]->fit_at_filter;
      s.reported = meas[k]->cov.topLeftCorner<2, 2>();
    } else if (cfg_[k].absolute && s.last_seen >= 0.0 && t - s.last_seen > p_.max_gap) {
      if (s.status == Status::kActive) {
        s.status = Status::kExcluded;
        s.results.clear();
        s.passes = 0;
        s.last_change = t;
      }
      s.usable_before = false;
    }
  }

  // Increments over the window, in the robot frame at its start (the filter's heading). Absolute
  // sources: their measured point moved to the robot's reference point with the filter's heading
  r.moved = win_dist_ >= p_.min_motion;
  const double ya = win_start_yaw_;
  std::vector<std::optional<Eigen::Vector3d>> inc(n);
  {
    const Eigen::Vector2d d = rot(-ya) * win_flow_;
    inc[0] = Eigen::Vector3d(d.x(), d.y(), win_yaw_);
  }
  std::vector<std::optional<Eigen::Vector3d>> base(ns);
  for (std::size_t k = 0; k < ns; ++k) {
    if (!cfg_[k].absolute) {
      inc[k + 1] = relative_increment(k, win_start_, t);
      continue;
    }
    if (!meas[k]) {
      continue;
    }
    const Eigen::Vector2d b = meas[k]->pose.head<2>() - rot(x_(2)) * cfg_[k].lever;
    base[k] = Eigen::Vector3d(b.x(), b.y(), meas[k]->pose.z());
    if (src_[k].prev) {
      const Eigen::Vector2d d = rot(-ya) * (b - src_[k].prev->head<2>());
      inc[k + 1] = Eigen::Vector3d(
        d.x(), d.y(), cfg_[k].has_yaw ? wrap(base[k]->z() - src_[k].prev->z()) : 0.0);
    }
  }

  // What each increment should scatter: the hat's estimate once resolved, else what the source
  // says of itself (absolute: twice its covariance) or a generous guess (odometries). The
  // odometry: its model at this window, scaled by what the hat learnt of it.
  const Eigen::Matrix3d model = odom_model(win_dist_, win_turn_, dt_win);
  std::vector<Eigen::Matrix3d> Ce(C_.begin(), C_.end());
  {
    Eigen::Matrix3d m = model;
    if (resolved_[0] && odom_model_n_ > 0.0) {
      for (int a = 0; a < 3; ++a) {
        m(a, a) *= std::clamp(C_[0](a, a) / std::max(odom_model_avg_(a, a), 1e-12), 0.25, 4.0);
      }
    }
    if (scale_travel_ >= p_.odom_scale_warmup) {
      m(0, 0) += P_(kScale, kScale) * win_dist_ * win_dist_;
    }
    // the filter's heading at the window's start: the absolute sources' increments use it
    m(1, 1) += P_(clone_index() + 2, clone_index() + 2) * win_dist_ * win_dist_;
    Ce[0] = cover<3>(diag3(p_.min_relative_sigma, p_.min_relative_yaw_sigma), m);
  }
  const Eigen::Matrix3d floor3 = diag3(p_.min_increment_sigma, p_.min_increment_yaw_sigma);
  for (std::size_t k = 0; k < ns; ++k) {
    if (resolved_[k + 1]) {
      continue;
    }
    if (cfg_[k].absolute && meas[k]) {
      Eigen::Matrix3d c = 2.0 * meas[k]->cov;
      if (!cfg_[k].has_yaw) {
        c(2, 2) = floor3(2, 2);
        c(0, 2) = c(2, 0) = c(1, 2) = c(2, 1) = 0.0;
      }
      Ce[k + 1] = cover<3>(floor3, c);
    } else if (!cfg_[k].absolute) {
      Ce[k + 1] = cover<3>(Ce[k + 1], diag3(0.05, 0.01));
    }
  }

  // Health of the absolute sources: reported deviation, own quality, recent scatter
  for (std::size_t k = 0; k < ns; ++k) {
    auto & s = src_[k];
    if (!cfg_[k].absolute || !meas[k]) {
      continue;
    }
    bool ok = true;
    const double sigma = std::sqrt(max_eigen(meas[k]->cov.topLeftCorner<2, 2>()));
    if (std::isfinite(cfg_[k].max_sigma)) {
      ok = sigma <= (s.healthy ? 1.0 : p_.hysteresis) * cfg_[k].max_sigma;
    }
    if (cfg_[k].quality_min > 0.0 && std::isfinite(meas[k]->quality)) {
      ok = ok && meas[k]->quality >= cfg_[k].quality_min;
    }
    if (cfg_[k].bias && jit_slow_[k].n >= 0.5 * p_.slow_window &&
      jit_fast_[k].n >= p_.min_samples)
    {
      const double usual = jit_slow_[k].S.topLeftCorner<2, 2>().trace();
      const double recent = jit_fast_[k].S.topLeftCorner<2, 2>().trace();
      ok = ok && (usual <= 0.0 || recent <= cfg_[k].jitter_max * usual);
    }
    s.healthy = ok;
  }

  // Fault isolation. The reference is the odometry and every other odometry fused that agrees
  // with it. An odometry that disagrees with it is the faulty one, unless every source on
  // another sensor sides with it (then the odometry slipped). Each absolute source is tested
  // against the reference. Without another odometry, the odometry slipped only if every absolute
  // source disagrees with it and they all agree with each other.
  auto usable = [&](std::size_t i) {
      if (!inc[i]) {
        return false;
      }
      if (i == 0) {
        return true;
      }
      const auto & s = src_[i - 1];
      return s.status != Status::kExcluded && (!cfg_[i - 1].absolute || s.healthy);
    };
  auto sensor_of = [&](std::size_t i) {
      return i == 0 ? std::string("odometry") : cfg_[i - 1].sensor;
    };
  // q / gate of the difference between two sources' increments
  auto pair_ratio = [&](std::size_t i, std::size_t j, double * q_out = nullptr) {
      Eigen::Vector3d d = *inc[i] - *inc[j];
      d.z() = wrap(d.z());
      const Eigen::Matrix3d S = Ce[i] + Ce[j];
      double q, gate;
      if (yaw_of(i) && yaw_of(j)) {
        q = mahalanobis2(d, S);
        gate = p_.gate3;
      } else {
        q = mahalanobis2(Eigen::Vector2d(d.head<2>()), Eigen::Matrix2d(S.topLeftCorner<2, 2>()));
        gate = p_.gate2;
      }
      if (q_out) {
        *q_out = q;
      }
      return q / gate;
    };
  std::vector<bool> flagged(n, false);
  std::vector<double> q(n, -1.0);
  Eigen::Vector2d consensus_xy = inc[0]->head<2>();
  bool fused_relatives = false;
  if (r.moved) {
    std::vector<std::size_t> absolutes;
    for (std::size_t k = 0; k < ns; ++k) {
      if (cfg_[k].absolute && usable(k + 1)) {
        absolutes.push_back(k + 1);
      }
    }
    bool odom_out = false;
    for (std::size_t k = 0; k < ns; ++k) {
      const std::size_t i = k + 1;
      if (cfg_[k].absolute || !inc[i]) {
        continue;
      }
      if (pair_ratio(i, 0, &q[i]) <= 1.0 || !cfg_[k].fuse) {
        flagged[i] = q[i] > p_.gate3;
        continue;
      }
      // Only a source on another sensor can tell (a map localizer slides with a LiDAR odometry),
      // and only clearly: it rejects the odometry and accepts this one
      int for_k = 0, judges = 0;
      for (auto a : absolutes) {
        if (sensor_of(a) == sensor_of(i)) {
          continue;
        }
        ++judges;
        for_k += (pair_ratio(a, 0) > 1.0 && pair_ratio(a, i) <= 1.0) ? 1 : 0;
      }
      if (judges > 0 && for_k == judges && usable(i)) {
        odom_out = true;
      } else {
        flagged[i] = true;
      }
    }
    // The reference: the odometry (unless it slipped) and the odometries fused in agreement
    Eigen::Matrix2d Wxy = Eigen::Matrix2d::Zero();
    Eigen::Vector2d sxy = Eigen::Vector2d::Zero();
    double wy = 0.0, sy = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      const bool relative = j == 0 || !cfg_[j - 1].absolute;
      if (!relative || !inc[j] || flagged[j] || (j == 0 && odom_out) || !usable(j) ||
        (j > 0 && !cfg_[j - 1].fuse))
      {
        continue;
      }
      fused_relatives |= j > 0;
      const Eigen::Matrix2d W = Ce[j].topLeftCorner<2, 2>().inverse();
      Wxy += W;
      sxy += W * inc[j]->head<2>();
      wy += 1.0 / Ce[j](2, 2);
      sy += inc[j]->z() / Ce[j](2, 2);
    }
    auto test_absolutes = [&]() {
        if (Wxy.determinant() <= 0.0) {
          return;
        }
        const Eigen::Matrix2d Mxy = Wxy.inverse();
        consensus_xy = Mxy * sxy;
        for (std::size_t k = 0; k < ns; ++k) {
          const std::size_t a = k + 1;
          if (!cfg_[k].absolute || !inc[a]) {
            continue;
          }
          const Eigen::Vector2d dxy = inc[a]->head<2>() - consensus_xy;
          double qa = mahalanobis2(dxy, Eigen::Matrix2d(Ce[a].topLeftCorner<2, 2>() + Mxy));
          double gate = p_.gate2;
          if (yaw_of(a) && wy > 0.0) {
            const double dyw = wrap(inc[a]->z() - sy / wy);
            qa += dyw * dyw / (Ce[a](2, 2) + 1.0 / wy);
            gate = p_.gate3;
          }
          q[a] = qa;
          flagged[a] = qa > gate;
        }
      };
    test_absolutes();
    // Without another odometry to tell: every usable absolute source against the odometry, and
    // all of them with each other (at least two, on different sensors)
    if (!odom_out && !fused_relatives && absolutes.size() >= 2) {
      bool all = true;
      for (std::size_t x = 0; x < absolutes.size() && all; ++x) {
        all = flagged[absolutes[x]];
        for (std::size_t y = x + 1; y < absolutes.size() && all; ++y) {
          all = sensor_of(absolutes[x]) != sensor_of(absolutes[y]) &&
            pair_ratio(absolutes[x], absolutes[y]) <= 1.0;
        }
      }
      if (all) {
        odom_out = true;
        consensus_xy.setZero();
        for (auto a : absolutes) {
          flagged[a] = false;
          consensus_xy += inc[a]->head<2>() / static_cast<double>(absolutes.size());
        }
      }
    }
    if (odom_out) {
      flagged[0] = true;
      q[0] = 1e3;
    } else {
      q[0] = 0.0;
    }
  }
  if (flagged[0]) {
    // The odometry slipped: the filter's position is less certain by what it lost
    r.odom_slip = true;
    const Eigen::Vector2d lost = rot(ya) * (consensus_xy - inc[0]->head<2>());
    P_.topLeftCorner<2, 2>() += lost * lost.transpose();
  }
  for (std::size_t k = 0; k < ns; ++k) {
    r.q[k] = q[k + 1];
  }

  // Anchors against the odometry over slide_lag s: a slow slide passes every one-second test
  {
    Window w;
    w.t = t;
    w.odom = rot(ya) * inc[0]->head<2>();
    w.cov = rot(ya) * Ce[0].topLeftCorner<2, 2>() * rot(ya).transpose();
    w.abs.resize(ns);
    for (std::size_t k = 0; k < ns; ++k) {
      if (cfg_[k].anchor && inc[k + 1]) {
        w.abs[k] = rot(ya) * inc[k + 1]->head<2>();
      }
    }
    recent_.push_back(w);
    while (!recent_.empty() && t - recent_.front().t > p_.slide_lag) {
      recent_.pop_front();
    }
  }
  std::vector<bool> slide_fail(ns, false);
  for (std::size_t k = 0; k < ns; ++k) {
    if (!cfg_[k].anchor || !meas[k] || !inc[k + 1] || recent_.size() < 2 ||
      t - recent_.front().t < 0.7 * p_.slide_lag)
    {
      continue;
    }
    Eigen::Vector2d d = Eigen::Vector2d::Zero(), travel = Eigen::Vector2d::Zero();
    Eigen::Matrix2d s = Eigen::Matrix2d::Zero();
    bool complete = true;
    for (const auto & w : recent_) {
      if (!w.abs[k]) {
        complete = false;
        break;
      }
      d += *w.abs[k] - w.odom;
      s += w.cov;
      travel += w.odom;
    }
    if (complete && travel.norm() >= 1.0) {
      const Eigen::Matrix2d r_abs = cover<2>(
        Eigen::Matrix2d(cfg_[k].min_sigma * cfg_[k].min_sigma * Eigen::Matrix2d::Identity()),
        Eigen::Matrix2d(meas[k]->cov.topLeftCorner<2, 2>()));
      s += 2.0 * r_abs + Ce[k + 1].topLeftCorner<2, 2>();
      slide_fail[k] = mahalanobis2(d, s) > p_.gate2;
      r.slide[k] = slide_fail[k];
    }
  }

  // Measurement noise. Anchors: their reported covariance, at least min_sigma, at least half
  // their increment covariance. Biased: the white part, a quarter of their increment covariance
  // (the other half of what moves between epochs is the bias moving). Relative sources: their
  // increment covariance (their noise as relative measurements).
  for (std::size_t k = 0; k < ns; ++k) {
    if (!cfg_[k].absolute || !meas[k]) {
      continue;
    }
    const Eigen::Matrix3d fl = diag3(cfg_[k].min_sigma, cfg_[k].min_yaw_sigma);
    Eigen::Matrix3d R;
    if (cfg_[k].bias) {
      R = cover<3>(cover<3>(fl, meas[k]->cov), Eigen::Matrix3d(0.5 * Ce[k + 1]));
      R.topLeftCorner<2, 2>() = cover<2>(
        Eigen::Matrix2d(0.25 * fl.topLeftCorner<2, 2>()),
        Eigen::Matrix2d(0.25 * Ce[k + 1].topLeftCorner<2, 2>()));
      if (resolved_[k + 1]) {
        src_[k].rate = 0.5 * Ce[k + 1].topLeftCorner<2, 2>() / dt_win;
      }
    } else {
      R = cover<3>(cover<3>(fl, meas[k]->cov), Eigen::Matrix3d(0.5 * Ce[k + 1]));
    }
    if (!cfg_[k].has_yaw) {
      R(0, 2) = R(2, 0) = R(1, 2) = R(2, 1) = 0.0;
    }
    src_[k].R = R;
  }

  // Absolute tests, against the prediction (no source judges another)
  std::vector<bool> abs_fail(ns, false);
  for (std::size_t k = 0; k < ns; ++k) {
    if (!cfg_[k].absolute || !meas[k]) {
      continue;
    }
    const int rows = cfg_[k].has_yaw ? 3 : 2;
    const Eigen::MatrixXd H = absolute_jacobian(k);
    Eigen::VectorXd nu(rows);
    nu.head<2>() = meas[k]->pose.head<2>() - measured_point(x_, k);
    if (rows == 3) {
      nu(2) = wrap(meas[k]->pose.z() - x_(2));
    }
    const Eigen::MatrixXd R = src_[k].R.topLeftCorner(rows, rows);
    Eigen::MatrixXd S;
    if (cfg_[k].anchor) {
      // Its error is slow: the filter's estimate, made of it, errs at least as much as it
      const Eigen::MatrixXd Sp = H * P_ * H.transpose();
      S = (rows == 3 ?
        Eigen::MatrixXd(cover<3>(Eigen::Matrix3d(Sp), Eigen::Matrix3d(R))) :
        Eigen::MatrixXd(cover<2>(Eigen::Matrix2d(Sp), Eigen::Matrix2d(R)))) + R;
    } else {
      Eigen::MatrixXd P = P_;
      if (bias_idx_[k] >= 0 && !src_[k].usable_before) {
        reset_multipath(P, k);      // coming back
      }
      S = H * P * H.transpose() + R;
    }
    r.nis[k] = mahalanobis2(nu, S);
    const bool active = src_[k].status == Status::kActive;
    const double gate = rows == 3 ?
      (active ? p_.gate3 : p_.gate3_readmit) : (active ? p_.gate2 : p_.gate2_readmit);
    abs_fail[k] = r.nis[k] > gate;
  }

  // Who is wrong when an excluded anchor disagrees with the filter only in absolute terms: the
  // filter (its confidence came from the anchor before it) if another source confirms the
  // anchor, or the anchor's own quality is good
  for (std::size_t k = 0; k < ns; ++k) {
    auto & s = src_[k];
    s.alone = false;
    s.candidate = false;
    if (!cfg_[k].anchor || !meas[k] || s.status != Status::kExcluded) {
      s.abs_only = 0;
      continue;
    }
    const bool converged = std::sqrt(max_eigen(meas[k]->cov.topLeftCorner<2, 2>())) <=
      p_.seed_converged_sigma;
    bool confirmed = cfg_[k].quality_good > 0.0 && std::isfinite(meas[k]->quality) &&
      meas[k]->quality >= cfg_[k].quality_good;
    // Its own data fit its pose and the filter's: decisive when they tell them apart
    bool decided = false;
    if (std::isfinite(meas[k]->fit_at_filter) && std::isfinite(meas[k]->quality)) {
      const double diff = meas[k]->quality - meas[k]->fit_at_filter;
      if (diff >= p_.fit_margin) {
        confirmed = meas[k]->quality >= cfg_[k].quality_min;
        decided = true;
      } else if (diff <= -p_.fit_margin) {
        confirmed = false;
        decided = true;
      }
    }
    // Hinted at the filter's pose a while ago, it kept its offset from the filter (it did not move
    // there), as good as it was
    if (!decided && !confirmed && s.hint_offset && t - s.hint_time >= 3.0 &&
      t - s.hint_time <= p_.seed_timeout &&
      std::isfinite(meas[k]->quality) && std::isfinite(s.hint_quality))
    {
      const Eigen::Vector2d now = meas[k]->pose.head<2>() - x_.head<2>();
      const double d2 = s.hint_offset->squaredNorm();
      const double floor = std::max(cfg_[k].min_sigma, 0.1);
      confirmed = d2 > 9.0 * floor * floor && now.dot(*s.hint_offset) >= 0.7 * d2 &&
        meas[k]->quality >= std::max(cfg_[k].quality_min, 0.9 * s.hint_quality);
    }
    for (std::size_t j = 0; j < ns && !confirmed && !decided; ++j) {
      if (j == k || !cfg_[j].absolute || !meas[j] || cfg_[j].sensor == cfg_[k].sensor ||
        src_[j].status != Status::kActive || !src_[j].healthy || flagged[j + 1])
      {
        continue;
      }
      // Where source j would measure if the anchor were right (with j's bias)
      Eigen::VectorXd xa = x_;
      xa.head<3>() = meas[k]->pose;
      const Eigen::Vector2d at = measured_point(xa, j);
      Eigen::Matrix2d S = src_[j].R.topLeftCorner<2, 2>() + s.R.topLeftCorner<2, 2>();
      S += bias_cov_of(j);
      confirmed = mahalanobis2(Eigen::Vector2d(meas[j]->pose.head<2>() - at), S) <= p_.gate2;
    }
    // Told apart by its own data, its increments need not agree with the odometry's (the filter
    // is off: so may be its heading, and with it how it sees them)
    const bool fits_better = decided && confirmed;
    // Nor while its data fit about as well a little way off (a corridor, a facade: hinted near a
    // wrong filter, it stays wrong along them, and a biased source "confirms" it within its bias)
    const bool ambiguous = meas[k]->fit_ambiguity > -p_.fit_margin;     // NaN: not asked
    s.candidate = converged && !ambiguous && (fits_better || !flagged[k + 1]);
    s.alone = s.candidate && confirmed && (fits_better || !slide_fail[k]);
    // (nor need the absolute test fail: an unsure filter passes it by chance)
    s.abs_only = (s.alone && (abs_fail[k] || fits_better)) ? s.abs_only + 1 : 0;
    if (s.abs_only >= p_.ok_count && r.reanchored < 0) {
      reanchor(k, *meas[k], s.R, t);
      abs_fail[k] = false;      // fused below
      r.reanchored = static_cast<int>(k);
    }
  }

  // Kidnapping: a healthy biased source that says it is fine, travels the distance the odometry
  // does (a kidnapping may have turned the filter's heading, and then its increments, seen with
  // it, look turned), kept out only by the absolute test
  kidnap_source_ = -1;
  for (std::size_t k = 0; k < ns; ++k) {
    auto & s = src_[k];
    if (!cfg_[k].bias || !meas[k]) {
      continue;
    }
    bool distance_ok = false;
    if (inc[k + 1] && r.moved) {
      const double dd = inc[k + 1]->head<2>().norm() - inc[0]->head<2>().norm();
      distance_ok = dd * dd / (Ce[k + 1](0, 0) + Ce[0](0, 0)) <= 6.63;
    }
    if (s.healthy && distance_ok && abs_fail[k] && r.moved &&
      std::sqrt(max_eigen(meas[k]->cov.topLeftCorner<2, 2>())) <= p_.kidnap_max_sigma)
    {
      s.abs_only_time += dt_win;
    } else {
      s.abs_only_time = 0.0;
    }
    if (s.abs_only_time >= p_.kidnap_time && kidnap_source_ < 0) {
      kidnap_source_ = static_cast<int>(k);
    }
  }
  if (kidnap_source_ >= 0) {
    const std::size_t k = static_cast<std::size_t>(kidnap_source_);
    bool anchor_active = false, anchor_hint = false;
    // An anchor's data fit where the source points and at the filter's pose: decisive
    bool believed = false, refuted = false;
    for (std::size_t a = 0; a < ns; ++a) {
      if (cfg_[a].anchor && src_[a].status == Status::kActive) {
        anchor_active = true;
        anchor_hint |= src_[a].hint;
      }
      if (cfg_[a].anchor && meas[a] && std::isfinite(meas[a]->fit_at_pointed) &&
        std::isfinite(meas[a]->fit_at_filter))
      {
        const double diff = meas[a]->fit_at_pointed - meas[a]->fit_at_filter;
        believed |= diff >= p_.fit_margin;
        refuted |= diff <= -p_.fit_margin;
      }
    }
    if (refuted && !believed) {
      // The filter is right where it is: the source is off by more than a bias can be
      src_[k].abs_only_time = 0.0;
      kidnap_source_ = -1;
    }
    bool implausible = false;
    if (p_.kidnap_by_plausibility && !anchor_hint) {
      // How plausible its offset is as a bias at all
      const Eigen::Vector2d off = meas[k]->pose.head<2>() -
        (x_.head<2>() + rot(x_(2)) * cfg_[k].lever);
      const double s2 = cfg_[k].bias_sigma * cfg_[k].bias_sigma +
        cfg_[k].multipath_sigma * cfg_[k].multipath_sigma;
      const Eigen::Matrix2d B = s2 * Eigen::Matrix2d::Identity() +
        src_[k].R.topLeftCorner<2, 2>() + P_.topLeftCorner<2, 2>();
      implausible = mahalanobis2(off, cover<2>(B, Eigen::Matrix2d(
          meas[k]->cov.topLeftCorner<2, 2>()))) > p_.kidnap_gate;
    }
    if (kidnap_source_ >= 0 && (!anchor_active || implausible || believed)) {
      // Nothing holds the filter (or the offset is no bias, or the anchor's data fit better
      // where the source points): the source is believed
      reinit_from(k, t);
      r.kidnap_reinit = static_cast<int>(k);
      abs_fail[k] = false;
    }
  }

  // Supervision
  std::vector<bool> pass(ns, false);
  for (std::size_t k = 0; k < ns; ++k) {
    auto & s = src_[k];
    if (!cfg_[k].absolute) {
      if (!inc[k + 1] || !r.moved) {
        continue;
      }
      pass[k] = !flagged[k + 1];
      s.record(pass[k], p_, t);
      continue;
    }
    if (!meas[k] || (r.kidnap_reinit >= 0 && cfg_[k].anchor)) {
      continue;
    }
    pass[k] = !flagged[k + 1] && !slide_fail[k] && !abs_fail[k];
    if (s.status == Status::kReinit) {
      const bool converged = std::sqrt(max_eigen(meas[k]->cov.topLeftCorner<2, 2>())) <=
        p_.seed_converged_sigma;
      if (pass[k] && converged && r.moved) {
        ++s.reinit_passes;
      } else if (!pass[k]) {
        s.reinit_passes = 0;
      }
      if (s.reinit_passes >= p_.ok_count) {
        s.status = Status::kActive;
        s.results.clear();
        s.last_change = t;
      } else if (t - s.last_seed > p_.seed_timeout) {
        s.status = Status::kExcluded;
        s.results.clear();
        s.passes = 0;
        s.last_change = t;
      }
    } else {
      s.record(pass[k], p_, t);
    }
  }

  // The hat learns from the pairs of sources in use (not only from this epoch's consistent ones:
  // that would leave their larger errors out and shrink them; the robust weights keep gross
  // faults from becoming their usual noise). The health test's scatter: recent always, usual
  // only while healthy and passing.
  if (r.moved && !r.odom_slip) {
    auto in_use = [&](std::size_t i) {
        if (!inc[i]) {
          return false;
        }
        if (i == 0) {
          return true;
        }
        const auto & s = src_[i - 1];
        return s.status == Status::kActive && (!cfg_[i - 1].absolute || s.healthy);
      };
    bool odom_compared = false;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = i + 1; j < n; ++j) {
        if (!in_use(i) || !in_use(j)) {
          continue;
        }
        Eigen::Vector3d d = *inc[i] - *inc[j];
        d.z() = wrap(d.z());
        const int dims = (yaw_of(i) && yaw_of(j)) ? 3 : 2;
        moments_[{i, j}].update(d, Ce[i] + Ce[j], dims, p_.window);
        odom_compared |= (i == 0);
      }
    }
    for (std::size_t k = 0; k < ns; ++k) {
      if (!cfg_[k].bias || !inc[k + 1]) {
        continue;
      }
      Eigen::Vector3d d = *inc[k + 1] - *inc[0];
      d.z() = 0.0;
      jit_fast_[k].update(d, Ce[k + 1] + Ce[0], 2, p_.window);
      if (src_[k].healthy && pass[k] && src_[k].status == Status::kActive) {
        jit_slow_[k].update(d, Ce[k + 1] + Ce[0], 2, p_.slow_window);
      }
    }
    if (odom_compared) {
      odom_model_n_ += 1.0;
      const double lambda = 1.0 / std::min(odom_model_n_, static_cast<double>(p_.window));
      odom_model_avg_ += lambda * (model - odom_model_avg_);
      solve_hat();
    }
  }

  // Fusion: the relative sources (relative to the window's start), the anchors (they hold the
  // position in the map), the biased sources (their biases learnt only with an anchor fused)
  const int c0 = clone_index();
  for (std::size_t k = 0; k < ns; ++k) {
    if (cfg_[k].absolute || !cfg_[k].fuse || !pass[k] || src_[k].status != Status::kActive ||
      !inc[k + 1] || r.kidnap_reinit >= 0 || r.reanchored >= 0)
    {
      continue;
    }
    const double c = std::cos(x_(c0 + 2)), s = std::sin(x_(c0 + 2));
    const Eigen::Vector2d dx = x_.head<2>() - x_.segment<2>(c0);
    const Eigen::Vector3d h(c * dx.x() + s * dx.y(), -s * dx.x() + c * dx.y(),
      wrap(x_(2) - x_(c0 + 2)));
    Eigen::VectorXd nu = *inc[k + 1] - h;
    nu(2) = wrap(nu(2));
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, n_);
    H(0, 0) = c;
    H(0, 1) = s;
    H(1, 0) = -s;
    H(1, 1) = c;
    H(2, 2) = 1.0;
    H(0, c0) = -c;
    H(0, c0 + 1) = -s;
    H(1, c0) = s;
    H(1, c0 + 1) = -c;
    H(0, c0 + 2) = -s * dx.x() + c * dx.y();
    H(1, c0 + 2) = -c * dx.x() - s * dx.y();
    H(2, c0 + 2) = -1.0;
    update(nu, H, cover<3>(diag3(p_.min_relative_sigma, p_.min_relative_yaw_sigma), Ce[k + 1]));
    r.fused[k] = true;
  }
  fused_anchor_ = -1;
  holder_ = -1;
  auto fuse_absolute = [&](std::size_t k, bool hold) {
      const int rows = cfg_[k].has_yaw ? 3 : 2;
      const Eigen::MatrixXd H = absolute_jacobian(k);
      Eigen::VectorXd nu(rows);
      nu.head<2>() = meas[k]->pose.head<2>() - measured_point(x_, k);
      if (rows == 3) {
        nu(2) = wrap(meas[k]->pose.z() - x_(2));
      }
      // A biased source's moves are also its bias's (a canyon's multipath changes every few
      // metres): they do not teach the odometry's scale
      update(nu, H, src_[k].R.topLeftCorner(rows, rows), hold, cfg_[k].bias);
      r.fused[k] = true;
    };
  for (std::size_t k = 0; k < ns; ++k) {
    if (cfg_[k].anchor && meas[k] && pass[k] && src_[k].healthy &&
      src_[k].status == Status::kActive)
    {
      fuse_absolute(k, false);
      if (fused_anchor_ < 0) {
        fused_anchor_ = static_cast<int>(k);
      }
    }
  }
  for (std::size_t k = 0; k < ns; ++k) {
    if (!cfg_[k].absolute || cfg_[k].anchor || !meas[k] || !pass[k] || !src_[k].healthy ||
      src_[k].status != Status::kActive)
    {
      continue;
    }
    if (bias_idx_[k] >= 0 && !src_[k].usable_before) {
      reset_multipath(P_, k);     // back from being unusable: the permanent part holds
    }
    const bool alone = fused_anchor_ < 0;
    fuse_absolute(k, alone && !p_.track_bias_without_anchor);
    if (alone && holder_ < 0) {
      holder_ = static_cast<int>(k);
    }
  }
  if (fused_anchor_ >= 0) {
    last_holder_ = -1;
  } else if (holder_ >= 0) {
    last_holder_ = holder_;
  }
  bool any = r.reanchored >= 0 || r.kidnap_reinit >= 0;
  for (std::size_t k = 0; k < ns; ++k) {
    if (r.present[k]) {
      src_[k].usable_before = r.fused[k];
    }
    any |= cfg_[k].absolute && r.fused[k];
  }
  if (any) {
    last_fused_ = t;
  }

  // Next window
  win_start_ = t;
  win_start_yaw_ = x_(2);
  win_flow_.setZero();
  win_yaw_ = win_dist_ = win_turn_ = 0.0;
  for (std::size_t k = 0; k < ns; ++k) {
    if (cfg_[k].absolute) {
      src_[k].prev = base[k];
    }
  }
  clone();
  return r;
}

void
ArbiterFilter::reanchor(std::size_t k, const Measurement & m, const Eigen::Matrix3d & R, double t)
{
  // The filter's pose covariance widened to cover its disagreement with the anchor, the anchor
  // back in use
  Eigen::Vector3d nu = m.pose - x_.head<3>();
  nu.z() = wrap(nu.z());
  const Eigen::Matrix3d P_pose = P_.topLeftCorner<3, 3>();
  P_.topLeftCorner<3, 3>() = cover<3>(P_pose, Eigen::Matrix3d(nu * nu.transpose() + R));
  // The jump is not the odometry's own error: its scale keeps its value (the biases do move
  // with the pose: they were learnt against it)
  const double scale_var = P_(kScale, kScale);
  P_.row(kScale).setZero();
  P_.col(kScale).setZero();
  P_(kScale, kScale) = scale_var;
  auto & s = src_[k];
  s.status = Status::kActive;
  s.results.clear();
  s.passes = 0;
  s.last_change = t;
  s.abs_only = 0;
  s.candidate = false;
  s.hint_offset.reset();
  scale_travel_ = 0.0;
}

Eigen::Vector3d
ArbiterFilter::pointed_pose(std::size_t k) const
{
  // Where source k says the robot is: its last measurement without its permanent bias (its
  // multipath unknown) and lever arm, with the filter's heading
  if (!src_[k].last) {
    return pose();
  }
  Eigen::Vector2d p = src_[k].last->pose.head<2>() - rot(x_(2)) * cfg_[k].lever;
  if (bias_idx_[k] >= 0) {
    p -= x_.segment<2>(bias_idx_[k]);
  }
  return Eigen::Vector3d(p.x(), p.y(), x_(2));
}

void
ArbiterFilter::reinit_from(std::size_t k, double t)
{
  // The filter starts again where source k says (its bias kept), as uncertain as a bias of it
  // can be; the anchors have to be re-seeded
  const Eigen::Vector3d at = pointed_pose(k);
  const double yaw_var = std::max(P_(2, 2), 0.2 * 0.2);
  x_.head<3>() = at;
  std::vector<int> reset_rows = {0, 1, 2};
  const int mp = bias_idx_[k] >= 0 ? bias_idx_[k] + 2 : -1;
  if (mp >= 0) {
    x_.segment<2>(mp).setZero();
    reset_rows.insert(reset_rows.end(), {mp, mp + 1});
  }
  for (int i : reset_rows) {
    P_.row(i).setZero();
    P_.col(i).setZero();
  }
  const double m2 = cfg_[k].multipath_sigma * cfg_[k].multipath_sigma;
  const double s2 = cfg_[k].bias_sigma * cfg_[k].bias_sigma + m2;
  P_(0, 0) = P_(1, 1) = s2;
  P_(2, 2) = yaw_var;
  if (mp >= 0) {
    P_(mp, mp) = P_(mp + 1, mp + 1) = m2;
  }
  for (std::size_t a = 0; a < cfg_.size(); ++a) {
    auto & s = src_[a];
    if (cfg_[a].anchor) {
      s.status = Status::kExcluded;
      s.results.clear();
      s.passes = 0;
      s.last_change = t;
      s.prev.reset();
    }
    s.abs_only_time = 0.0;
  }
  src_[k].status = Status::kActive;
  src_[k].results.clear();
  kidnap_source_ = -1;
  scale_travel_ = 0.0;
  recent_.clear();
  last_fused_ = t;
  clone();
}

void
ArbiterFilter::test_kidnap(const Eigen::Vector3d & jump)
{
  for (int base : {0, clone_index()}) {
    x_(base) += jump.x();
    x_(base + 1) += jump.y();
    x_(base + 2) = wrap(x_(base + 2) + jump.z());
  }
}

void
ArbiterFilter::set_capabilities(std::size_t k, bool hint, bool reset)
{
  if (k < src_.size()) {
    src_[k].hint = hint;
    src_[k].reset = reset;
  }
}

Eigen::Matrix3d
ArbiterFilter::seed_covariance(int holder) const
{
  // Spread enough for the anchor to find its fit around the filter's estimate. Held (now, or
  // last) by a biased source, the filter's position is only as good as that bias, which may have
  // taken in an error the anchor had (a constant offset that source alone cannot see): its prior
  // counts.
  Eigen::Matrix3d c = cover<3>(diag3(0.3, 0.1),
      Eigen::Matrix3d(p_.seed_inflation * P_.topLeftCorner<3, 3>()));
  if (holder >= 0 && cfg_[holder].bias) {
    const double s = cfg_[holder].bias_sigma;
    c = cover<3>(c, Eigen::Matrix3d(Eigen::Vector3d(s * s, s * s, 0.0).asDiagonal()));
  }
  return c;
}

std::optional<Request>
ArbiterFilter::request(double t) const
{
  if (!initialized_) {
    return std::nullopt;
  }
  // A kidnapping suspected while an anchor is in use: it gets a hint where the biased source
  // points (it moves there only if its own measurements fit there better)
  if (kidnap_source_ >= 0 && t - last_kidnap_hint_ >= p_.seed_period) {
    const std::size_t k = static_cast<std::size_t>(kidnap_source_);
    for (std::size_t a = 0; a < cfg_.size(); ++a) {
      if (cfg_[a].anchor && src_[a].status == Status::kActive && src_[a].hint) {
        Request rq;
        rq.source = a;
        rq.type = Request::Type::kHint;
        rq.pose = pointed_pose(k);
        Eigen::Matrix3d c = Eigen::Matrix3d::Zero();
        c.topLeftCorner<2, 2>() = src_[k].R.topLeftCorner<2, 2>();
        if (bias_idx_[k] >= 0) {
          const double m2 = cfg_[k].multipath_sigma * cfg_[k].multipath_sigma;
          c.topLeftCorner<2, 2>() += P_.block<2, 2>(bias_idx_[k], bias_idx_[k]) +
            m2 * Eigen::Matrix2d::Identity();
        }
        c(2, 2) = std::max(P_(2, 2), 0.2 * 0.2);
        rq.cov = cover<3>(diag3(0.5, 0.2), c);
        rq.reason = "kidnapping suspected from " + cfg_[k].name;
        return rq;
      }
    }
  }
  // An excluded anchor while a biased source holds the filter, or no source has for a while
  // (dead reckoning: the filter's pose is all there is): re-seeded at the filter's pose
  const bool unheld = holder_ < 0 && fused_anchor_ < 0 && t - last_fused_ > p_.seed_timeout;
  for (std::size_t a = 0; a < cfg_.size(); ++a) {
    const auto & s = src_[a];
    if (!cfg_[a].anchor || s.status != Status::kExcluded || (!s.hint && !s.reset) || s.alone ||
      (holder_ < 0 && !unheld) || t - s.last_change < 2.0 || t - s.last_seed < p_.seed_period ||
      std::sqrt(max_eigen(P_.topLeftCorner<2, 2>())) > p_.seed_max_sigma)
    {
      continue;
    }
    Request rq;
    rq.source = a;
    rq.type = s.hint ? Request::Type::kHint : Request::Type::kReset;
    rq.pose = pose();
    rq.cov = seed_covariance(holder_ >= 0 ? holder_ : last_holder_);
    rq.reason = holder_ >= 0 ? "re-seed, filter held by " + cfg_[holder_].name :
      "re-seed, no source in use";
    return rq;
  }
  return std::nullopt;
}

void
ArbiterFilter::requested(const Request & rq, double t)
{
  auto & s = src_[rq.source];
  s.last_seed = t;
  if (rq.reason.rfind("kidnapping", 0) == 0) {
    last_kidnap_hint_ = t;
    for (auto & o : src_) {
      o.abs_only_time = 0.0;
    }
    kidnap_source_ = -1;
    return;
  }
  if (rq.type == Request::Type::kHint && s.last) {
    s.hint_offset = Eigen::Vector2d(s.last->pose.head<2>() - x_.head<2>());
    s.hint_time = t;
    s.hint_quality = s.quality;
  }
  if (rq.type == Request::Type::kReset) {
    // Its estimate jumps: watched until it converges consistently, no increment across the seed
    s.status = Status::kReinit;
    s.last_change = t;
    s.reinit_passes = 0;
    s.prev.reset();
    recent_.clear();
    scale_travel_ = 0.0;
  }
}

Eigen::Matrix3d
ArbiterFilter::output_covariance() const
{
  const Eigen::Matrix3d P = P_.topLeftCorner<3, 3>();
  if (fused_anchor_ >= 0 && src_[fused_anchor_].status == Status::kActive) {
    return cover<3>(P, src_[fused_anchor_].R);
  }
  return P;
}

std::vector<SourceState>
ArbiterFilter::sources() const
{
  std::vector<SourceState> out;
  SourceState o;
  o.name = "odometry";
  o.C = C_[0];
  o.resolved = resolved_[0];
  out.push_back(o);
  for (std::size_t k = 0; k < cfg_.size(); ++k) {
    SourceState s;
    s.name = cfg_[k].name;
    s.status = src_[k].status;
    s.healthy = src_[k].healthy;
    s.C = C_[k + 1];
    s.resolved = resolved_[k + 1];
    s.quality = src_[k].quality;
    s.fit_at_filter = src_[k].fit_at_filter;
    if (cfg_[k].bias && jit_slow_[k].n >= 0.5 * p_.slow_window) {
      const double usual = jit_slow_[k].S.topLeftCorner<2, 2>().trace();
      s.jitter = usual > 0.0 ? jit_fast_[k].S.topLeftCorner<2, 2>().trace() / usual : -1.0;
    }
    if (bias_idx_[k] >= 0) {
      s.bias = bias_of(k);
      s.bias_cov = bias_cov_of(k);
      s.bias_permanent = x_.segment<2>(bias_idx_[k]);
      s.bias_multipath = x_.segment<2>(bias_idx_[k] + 2);
    }
    out.push_back(s);
  }
  return out;
}

}  // namespace arbiter
}  // namespace easynav
