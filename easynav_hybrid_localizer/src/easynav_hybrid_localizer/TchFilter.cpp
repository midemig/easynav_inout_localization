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
/// \brief Implementation of TchFilter.

#include <algorithm>
#include <cmath>
#include <limits>

#include "Eigen/Cholesky"
#include "Eigen/Eigenvalues"
#include "Eigen/LU"

#include "easynav_hybrid_localizer/TchFilter.hpp"

namespace easynav
{
namespace tch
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
TchFilter::Source::record(bool pass, const Params & p, double t)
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
TchFilter::Moment::update(
  const Eigen::Vector3d & d, const Eigen::Matrix3d & expected, int dims, int window)
{
  // Beyond the 99 % gate the weight falls as (gate / q)^2: a jump counts as one at the gate at
  // most, a gross fault (a slide, a lost source) as an ordinary increment
  const double gate = dims == 2 ? 9.21 : 11.34;
  const double q = dims == 2 ?
    mahalanobis2(Eigen::Vector2d(d.head<2>()), Eigen::Matrix2d(expected.topLeftCorner<2, 2>())) :
    mahalanobis2(d, expected);
  const double w = !std::isfinite(q) ? 0.0 : (q > gate ? (gate / q) * (gate / q) : 1.0);
  Eigen::Vector3d dd = d;
  if (dims == 2) {
    dd.z() = 0.0;
  }
  n += 1.0;
  const double lambda = 1.0 / std::min(n, static_cast<double>(window));
  S += lambda * (w * dd * dd.transpose() - S);
}

TchFilter::TchFilter(
  const Params & params, const std::vector<std::string> & odometries,
  const std::vector<std::string> & sensors)
: p_(params), mp_sigma_(params.multipath_sigma), mp_tau_(params.multipath_tau),
  session_drift_(params.session_drift), lag_applied_(params.gnss_lag)
{
  sensor_.push_back("wheels");
  for (std::size_t k = 0; k < odometries.size(); ++k) {
    Odometry o;
    o.name = odometries[k];
    odo_.push_back(o);
    sensor_.push_back(k < sensors.size() ? sensors[k] : odometries[k]);
  }
  sensor_.push_back(p_.map_sensor);
  sensor_.push_back("gnss");
  const std::size_t n = 3 + odo_.size();
  C_.assign(n, Eigen::Matrix3d::Identity() * 1e-2);
  resolved_.assign(n, false);
  C_[0] = wheel_model(1.0, 0.0, 1.0);
  C_[gnss_index()](2, 2) = 1.0;
  gamma_.assign(lags_.size(), 0.0);
  gamma_n_.assign(lags_.size(), 0.0);
}

Eigen::Matrix3d
TchFilter::wheel_model(double dist, double turn, double dt) const
{
  // The wheels' noise model over a stretch: per metre along and across, per radian and second
  Eigen::Matrix3d m = Eigen::Matrix3d::Zero();
  m(0, 0) = p_.odom_long_var * dist;
  m(1, 1) = p_.odom_lat_var * dist;
  m(2, 2) = p_.odom_rotation_var * turn + p_.heading_drift_var * dt;
  return m;
}

void
TchFilter::initialize(double t, const Eigen::Vector3d & pose, const Eigen::Matrix3d & cov)
{
  x_.setZero();
  x_.head<3>() = pose;
  P_.setZero();
  P_.topLeftCorner<3, 3>() = cover<3>(
    Eigen::Vector3d(
      p_.initial_sigma * p_.initial_sigma, p_.initial_sigma * p_.initial_sigma,
      p_.initial_yaw_sigma * p_.initial_yaw_sigma).asDiagonal(), cov);
  P_(kScale, kScale) = p_.odom_scale_sigma * p_.odom_scale_sigma;
  P_(kRotScale, kRotScale) = p_.odom_rot_scale_sigma * p_.odom_rot_scale_sigma;
  P_.block<2, 2>(kSes, kSes) = p_.session_sigma * p_.session_sigma * Eigen::Matrix2d::Identity();
  P_.block<2, 2>(kMp, kMp) = mp_sigma_ * mp_sigma_ * Eigen::Matrix2d::Identity();
  mp_rate_ = 2.0 * mp_sigma_ * mp_sigma_ / mp_tau_ * Eigen::Matrix2d::Identity();
  gnss_white_ = 0.1 * 0.1 * Eigen::Matrix2d::Identity();
  t_ = win_start_ = last_fused_ = t;
  win_start_yaw_ = pose.z();
  win_flow_.setZero();
  win_yaw_ = win_dist_ = win_turn_ = 0.0;
  scale_travel_ = 0.0;
  prev_amcl_.reset();
  prev_gnss_.reset();
  recent_.clear();
  clone();
  initialized_ = true;
}

void
TchFilter::clone()
{
  x_.segment<3>(kClone) = x_.head<3>();
  P_.block<3, kN>(kClone, 0) = P_.block<3, kN>(0, 0);
  P_.block<kN, 3>(0, kClone) = P_.block<kN, 3>(0, 0);
  P_.block<3, 3>(kClone, kClone) = P_.block<3, 3>(0, 0);
}

Eigen::Vector2d
TchFilter::antenna(const Vec & x) const
{
  return x.head<2>() + rot(x(2)) * lever_ + x.segment<2>(kSes) + x.segment<2>(kMp);
}

Eigen::Matrix<double, 2, TchFilter::kN>
TchFilter::gnss_jacobian() const
{
  Eigen::Matrix<double, 2, kN> H = Eigen::Matrix<double, 2, kN>::Zero();
  H.leftCols<2>() = Eigen::Matrix2d::Identity();
  const double c = std::cos(x_(2)), s = std::sin(x_(2));
  H(0, 2) = -s * lever_.x() - c * lever_.y();
  H(1, 2) = c * lever_.x() - s * lever_.y();
  H.block<2, 2>(0, kSes) = Eigen::Matrix2d::Identity();
  H.block<2, 2>(0, kMp) = Eigen::Matrix2d::Identity();
  return H;
}

Eigen::Matrix2d
TchFilter::bias_covariance() const
{
  return P_.block<2, 2>(kSes, kSes) + P_.block<2, 2>(kMp, kMp) + P_.block<2, 2>(kSes, kMp) +
         P_.block<2, 2>(kMp, kSes);
}

void
TchFilter::predict(double t, const Eigen::Vector2d & d_body, double d_yaw)
{
  if (!initialized_) {
    return;
  }
  const double dt = std::max(0.0, t - t_);
  t_ = std::max(t, t_);

  const double dyaw = (1.0 + x_(kRotScale)) * d_yaw;
  const double mid = x_(2) + 0.5 * dyaw;
  const Eigen::Vector2d dp_raw = rot(mid) * d_body;
  const Eigen::Vector2d dp = (1.0 + x_(kScale)) * dp_raw;
  const double dist = d_body.norm();
  const double phi = std::exp(-dt / mp_tau_);

  Mat F = Mat::Identity();
  F(0, 2) = -dp.y();
  F(1, 2) = dp.x();
  scale_travel_ += dist;
  if (scale_travel_ >= p_.odom_scale_warmup) {
    F(0, kScale) = dp_raw.x();
    F(1, kScale) = dp_raw.y();
    F(2, kRotScale) = d_yaw;
  }
  F(kMp, kMp) = F(kMp + 1, kMp + 1) = phi;

  // The wheels' noise along and across the motion (the hat's once it resolves them), in the map
  // frame
  Eigen::Matrix3d m = wheel_model(dist, std::abs(dyaw), dt);
  if (resolved_[0] && wheel_model_n_ > 0.0) {
    for (int a = 0; a < 3; ++a) {
      m(a, a) *= std::clamp(C_[0](a, a) / std::max(wheel_model_avg_(a, a), 1e-12), 0.25, 4.0);
    }
  }
  Mat Q = Mat::Zero();
  const Eigen::Matrix2d Rm = rot(mid);
  Q.topLeftCorner<2, 2>() = Rm * m.topLeftCorner<2, 2>() * Rm.transpose();
  Q(2, 2) = m(2, 2);
  Q.block<2, 2>(kSes, kSes) = session_drift_ * dt * Eigen::Matrix2d::Identity();
  // The multipath moves at most as fast as the hat sees the GNSS move, and decays with tau; the
  // receiver may say it is degrading (multipath, a roof)
  const double q_mp = std::min(
    mp_sigma_ * mp_sigma_ * (1.0 - phi * phi), 0.5 * mp_rate_.trace() * dt);
  Q.block<2, 2>(kMp, kMp) = cover<2>(
    Eigen::Matrix2d(std::max(q_mp, 1e-12) * Eigen::Matrix2d::Identity()),
    Eigen::Matrix2d(gnss_reported_ * (1.0 - phi * phi)));

  x_.head<2>() += dp;
  x_(2) = wrap(x_(2) + dyaw);
  x_.segment<2>(kMp) *= phi;
  P_ = F * P_ * F.transpose() + Q;
  P_ = 0.5 * (P_ + P_.transpose());

  win_flow_ += dp;
  win_yaw_ += dyaw;
  win_dist_ += dist;
  win_turn_ += std::abs(dyaw);
}

void
TchFilter::add_odometry(std::size_t k, double t, const Eigen::Vector3d & pose)
{
  if (k >= odo_.size()) {
    return;
  }
  auto & h = odo_[k].history;
  if (!h.empty() && t <= h.back().first) {
    return;
  }
  h.emplace_back(t, pose);
  while (h.size() > 2 && t - h.front().first > 30.0) {
    h.pop_front();
  }
}

std::optional<Eigen::Vector3d>
TchFilter::odometry_increment(const Odometry & o, double a, double b) const
{
  // Its pose at a and b (linear interpolation), its increment in its own frame at a
  const auto & h = o.history;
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
TchFilter::update(const Eigen::VectorXd & nu, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R)
{
  const Eigen::MatrixXd S = H * P_ * H.transpose() + R;
  const Eigen::MatrixXd K = P_ * H.transpose() * S.inverse();
  x_ += K * nu;
  x_(2) = wrap(x_(2));
  x_(kClone + 2) = wrap(x_(kClone + 2));
  const Mat IKH = Mat::Identity() - K * H;
  P_ = IKH * P_ * IKH.transpose() + K * R * K.transpose();
  P_ = 0.5 * (P_ + P_.transpose());
}

void
TchFilter::solve_hat()
{
  // Every pair's moment S_ij = C_i + C_j, solved entry by entry by weighted least squares
  // (weight: the sampling information of a second moment), with the wheels' model as a weak
  // prior and every source's previous value as a much weaker one (what no pair determines stays)
  const std::size_t n = C_.size();
  const std::size_t g = gnss_index();
  std::vector<Eigen::Matrix3d> out = C_;
  std::vector<double> rel_se(n, std::numeric_limits<double>::infinity());
  const Eigen::Matrix3d M = wheel_model_n_ > 0.0 ? wheel_model_avg_ : wheel_model(1.0, 0.0, 1.0);
  for (int r = 0; r < 3; ++r) {
    for (int c = r; c < 3; ++c) {
      const bool yaw = (r == 2 || c == 2);
      std::vector<Eigen::VectorXd> rows;
      std::vector<double> rhs, w;
      for (const auto & [key, m] : moments_) {
        const auto [i, j] = key;
        if (m.n < p_.min_samples || (yaw && (i == g || j == g)) || (p_.hat_skip_same_sensor && sensor_[i] == sensor_[j])) {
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
        if (yaw && i == g) {
          continue;
        }
        Eigen::VectorXd a = Eigen::VectorXd::Zero(n);
        a(i) = 1.0;
        rows.push_back(a);
        rhs.push_back(C_[i](r, c));
        w.push_back(1e-6 * wmax);
      }
      if (yaw) {           // the GNSS has no yaw: pinned
        Eigen::VectorXd a = Eigen::VectorXd::Zero(n);
        a(g) = 1.0;
        rows.push_back(a);
        rhs.push_back(0.0);
        w.push_back(wmax);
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
        if (yaw && i == g) {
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
    const bool relative = i < amcl_index();
    const double f = relative ? p_.min_relative_sigma : p_.min_increment_sigma;
    const double fy = relative ? p_.min_relative_yaw_sigma : p_.min_increment_yaw_sigma;
    if (i == g) {
      out[i](0, 2) = out[i](2, 0) = out[i](1, 2) = out[i](2, 1) = 0.0;
      out[i](2, 2) = fy * fy;
    }
    C_[i] = cover<3>(Eigen::Matrix3d(Eigen::Vector3d(f * f, f * f, fy * fy).asDiagonal()), out[i]);
    // Resolved when the data, not the priors, fix it within a factor of two
    resolved_[i] = rel_se[i] < 0.5;
  }
  if (M(0, 0) > 0.0) {
    odom_hat_ratio_ = C_[0](0, 0) / M(0, 0);
  }
}

void
TchFilter::update_variogram(double t, const Eigen::Vector2d & r)
{
  // Semivariance of the GNSS residual against the AMCL-held filter at several lags: the white
  // noise is its floor, the multipath its rise, its time constant where it levels off
  if (!resid_.empty() && t - resid_.back().first > 5.0) {
    resid_.clear();               // no lag across an outage
  }
  resid_.emplace_back(t, r);
  while (!resid_.empty() && t - resid_.front().first > 1.5 * lags_.back()) {
    resid_.pop_front();
  }
  for (std::size_t k = 0; k < lags_.size(); ++k) {
    const double target = t - lags_[k];
    const double tol = std::max(0.3, 0.1 * lags_[k]);
    const auto it = std::lower_bound(
      resid_.begin(), resid_.end(), target, [](const auto & e, double v) {return e.first < v;});
    for (auto c : {it, it == resid_.begin() ? it : it - 1}) {
      if (c != resid_.end() && std::abs(c->first - target) <= tol && c->first < t - 0.5) {
        const double sv = 0.25 * (r - c->second).squaredNorm();   // per axis, half the square
        gamma_n_[k] += 1.0;
        const double lambda = 1.0 / std::min(gamma_n_[k], 600.0);
        gamma_[k] += lambda * (sv - gamma_[k]);
        break;
      }
    }
  }
  if (++epochs_since_fit_ >= 10) {
    epochs_since_fit_ = 0;
    fit_variogram();
  }
}

void
TchFilter::fit_variogram()
{
  // gamma(L) = white^2 + sigma^2 (1 - exp(-L / tau)) + q L / 2: white noise, multipath (Gauss-
  // Markov, tau up to two minutes) and the session bias's drift (a random walk: what varies more
  // slowly than that is the atmosphere's, not multipath). For each tau on a grid, non-negative
  // least squares in white^2, sigma^2 and q (weights: counts / gamma^2); the best tau wins.
  std::vector<std::size_t> use;
  for (std::size_t k = 0; k < lags_.size(); ++k) {
    if (gamma_n_[k] >= 30 && gamma_[k] > 0.0) {
      use.push_back(k);
    }
  }
  if (use.size() < 5 || gamma_n_[6] < 30 || !p_.adapt_multipath) {
    return;
  }
  double best = std::numeric_limits<double>::infinity();
  Eigen::Vector3d bsol = Eigen::Vector3d::Zero();
  double btau = mp_tau_;
  for (int gi = 0; gi < 30; ++gi) {
    const double tau = 3.0 * std::pow(40.0, gi / 29.0);   // 3 .. 120 s
    Eigen::Matrix3d N = Eigen::Matrix3d::Zero();
    Eigen::Vector3d b = Eigen::Vector3d::Zero();
    for (auto k : use) {
      const Eigen::Vector3d a(1.0, 1.0 - std::exp(-lags_[k] / tau), 0.5 * lags_[k]);
      const double w = std::min(gamma_n_[k], 600.0) / (gamma_[k] * gamma_[k]);
      N += w * a * a.transpose();
      b += w * a * gamma_[k];
    }
    // Non-negative: the best of the 7 active sets
    for (int mask = 1; mask < 8; ++mask) {
      std::vector<int> idx;
      for (int j = 0; j < 3; ++j) {
        if (mask & (1 << j)) {
          idx.push_back(j);
        }
      }
      Eigen::MatrixXd Ns(idx.size(), idx.size());
      Eigen::VectorXd bs(idx.size());
      for (std::size_t u = 0; u < idx.size(); ++u) {
        bs(u) = b(idx[u]);
        for (std::size_t v = 0; v < idx.size(); ++v) {
          Ns(u, v) = N(idx[u], idx[v]);
        }
      }
      const Eigen::VectorXd xs = Ns.ldlt().solve(bs);
      if ((xs.array() < 0.0).any()) {
        continue;
      }
      Eigen::Vector3d sol = Eigen::Vector3d::Zero();
      for (std::size_t u = 0; u < idx.size(); ++u) {
        sol(idx[u]) = xs(u);
      }
      double e = 0.0;
      for (auto k : use) {
        const double m = sol(0) + sol(1) * (1.0 - std::exp(-lags_[k] / tau)) + 0.5 * sol(2) * lags_[k];
        const double w = std::min(gamma_n_[k], 600.0) / (gamma_[k] * gamma_[k]);
        e += w * (gamma_[k] - m) * (gamma_[k] - m);
      }
      if (e < best) {
        best = e;
        bsol = sol;
        btau = tau;
      }
    }
  }
  mp_sigma_ = std::clamp(std::sqrt(bsol(1)), 0.2, 10.0);
  mp_tau_ = btau;
  session_drift_ = std::clamp(bsol(2), 1e-7, 0.05);
  const double f = 0.25 * p_.min_increment_sigma * p_.min_increment_sigma;
  gnss_white_ = std::max(bsol(0), f) * Eigen::Matrix2d::Identity();
}

EpochReport
TchFilter::epoch(
  double t, const std::optional<AmclMeasurement> & amcl,
  const std::optional<GnssMeasurement> & gnss_in)
{
  EpochReport r;
  r.t = t;
  r.have_amcl = amcl.has_value();
  r.have_gnss = gnss_in.has_value();
  const std::size_t n = C_.size(), ia = amcl_index(), ig = gnss_index();
  r.q.assign(n, -1.0);
  r.fused_odom.assign(odo_.size(), false);
  if (!initialized_) {
    if (amcl) {
      initialize(t, amcl->pose, amcl->cov);
    }
    return r;
  }
  t_ = std::max(t, t_);
  const double dt_win = std::max(t - win_start_, 1e-3);

  // A source absent for long is out: it has to prove itself again when it comes back
  for (auto * s : {&amcl_, &gnss_}) {
    const bool present = (s == &amcl_) ? r.have_amcl : r.have_gnss;
    if (present) {
      s->last_seen = t;
    } else if (s->status == Status::kActive && s->last_seen >= 0.0 &&
      t - s->last_seen > p_.max_gap)
    {
      s->status = Status::kExcluded;
      s->results.clear();
      s->passes = 0;
      s->last_change = t;
    }
  }
  // The GNSS's time offset: a fix stamped late by L was taken L s back along the motion
  const Eigen::Vector2d velocity = win_flow_ / dt_win;
  std::optional<GnssMeasurement> gnss = gnss_in;
  if (gnss) {
    gnss_reported_ = gnss->cov;
    gnss->antenna += velocity * lag_applied_;
    last_gnss_ = gnss;
  }

  // Increments over the window, in the robot frame at its start (the filter's heading)
  r.moved = win_dist_ >= p_.min_motion;
  const double ya = win_start_yaw_;
  std::vector<std::optional<Eigen::Vector3d>> inc(n);
  {
    const Eigen::Vector2d d = rot(-ya) * win_flow_;
    inc[0] = Eigen::Vector3d(d.x(), d.y(), win_yaw_);
  }
  for (std::size_t k = 0; k < odo_.size(); ++k) {
    inc[1 + k] = odometry_increment(odo_[k], win_start_, t);
  }
  std::optional<Eigen::Vector3d> amcl_pose;
  if (amcl) {
    amcl_pose = amcl->pose;
    if (prev_amcl_) {
      const Eigen::Vector2d d = rot(-ya) * (amcl->pose.head<2>() - prev_amcl_->head<2>());
      inc[ia] = Eigen::Vector3d(d.x(), d.y(), wrap(amcl->pose.z() - prev_amcl_->z()));
    }
  }
  if (gnss && prev_gnss_) {
    const Eigen::Vector2d base = gnss->antenna - rot(x_(2)) * lever_;
    const Eigen::Vector2d d = rot(-ya) * (base - *prev_gnss_);
    inc[ig] = Eigen::Vector3d(d.x(), d.y(), 0.0);
  }

  // What each increment should scatter: the hat's estimate once resolved, else what the source
  // says of itself (absolute: twice its covariance) or a generous guess (odometries). The
  // wheels: their model at this window, scaled by what the hat learnt of them.
  const Eigen::Matrix3d model = wheel_model(win_dist_, win_turn_, dt_win);
  std::vector<Eigen::Matrix3d> Ce(C_.begin(), C_.end());
  {
    Eigen::Matrix3d m = model;
    if (resolved_[0] && wheel_model_n_ > 0.0) {
      for (int a = 0; a < 3; ++a) {
        m(a, a) *= std::clamp(C_[0](a, a) / std::max(wheel_model_avg_(a, a), 1e-12), 0.25, 4.0);
      }
    }
    if (scale_travel_ >= p_.odom_scale_warmup) {
      m(0, 0) += P_(kScale, kScale) * win_dist_ * win_dist_;
      m(2, 2) += P_(kRotScale, kRotScale) * win_turn_ * win_turn_;
    }
    // the filter's heading at the window's start: the absolute sources' increments use it
    m(1, 1) += P_(kClone + 2, kClone + 2) * win_dist_ * win_dist_;
    const double f = p_.min_relative_sigma * p_.min_relative_sigma;
    Ce[0] = cover<3>(Eigen::Matrix3d(Eigen::Vector3d(f, f,
      p_.min_relative_yaw_sigma * p_.min_relative_yaw_sigma).asDiagonal()), m);
  }
  const double fl = p_.min_increment_sigma * p_.min_increment_sigma;
  const double fly = p_.min_increment_yaw_sigma * p_.min_increment_yaw_sigma;
  const Eigen::Matrix3d floor3 = Eigen::Vector3d(fl, fl, fly).asDiagonal();
  if (!resolved_[ia] && amcl) {
    Ce[ia] = cover<3>(floor3, Eigen::Matrix3d(2.0 * amcl->cov));
  }
  if (!resolved_[ig] && gnss) {
    Ce[ig] = floor3;
    Ce[ig].topLeftCorner<2, 2>() = cover<2>(
      Eigen::Matrix2d(fl * Eigen::Matrix2d::Identity()), Eigen::Matrix2d(2.0 * gnss->cov));
  }
  for (std::size_t k = 0; k < odo_.size(); ++k) {
    if (!resolved_[1 + k]) {
      Ce[1 + k] = cover<3>(Ce[1 + k], Eigen::Matrix3d(
          Eigen::Vector3d(0.05 * 0.05, 0.05 * 0.05, 0.01 * 0.01).asDiagonal()));
    }
  }

  // Fault isolation. The reference is the odometry: the wheels and every other odometry that
  // agrees with them. An odometry that disagrees with the wheels is the faulty one, unless the
  // absolute sources side with it (then the wheels slipped). Each absolute source is tested
  // against the reference. Without another odometry, the wheels slipped only if both absolute
  // sources disagree with them and agree with each other.
  auto usable = [&](std::size_t i) {
      if (!inc[i]) {
        return false;
      }
      if (i == ia) {return amcl_.status != Status::kExcluded;}
      if (i == ig) {return gnss_.status != Status::kExcluded;}
      if (i > 0) {return odo_[i - 1].status != Status::kExcluded;}
      return true;
    };
  // q / gate of the difference between two sources' increments
  auto pair_ratio = [&](std::size_t i, std::size_t j, double * q_out = nullptr) {
      Eigen::Vector3d d = *inc[i] - *inc[j];
      d.z() = wrap(d.z());
      const Eigen::Matrix3d S = Ce[i] + Ce[j];
      double q;
      double gate;
      if (has_yaw(i) && has_yaw(j)) {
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
  Eigen::Vector2d consensus_xy = inc[0]->head<2>();
  if (r.moved) {
    std::vector<std::size_t> absolutes;
    for (std::size_t a : {ia, ig}) {
      if (usable(a)) {
        absolutes.push_back(a);
      }
    }
    bool wheels_out = false;
    for (std::size_t k = 1; k < ia; ++k) {
      if (!inc[k]) {
        continue;
      }
      if (pair_ratio(k, 0, &r.q[k]) <= 1.0 || !p_.fuse_odometries) {
        flagged[k] = r.q[k] > p_.gate3;
        continue;
      }
      // Only a source on another sensor can tell (AMCL slides with a LiDAR odometry)
      // and only clearly: it rejects the wheels and accepts the other odometry
      int for_k = 0, judges = 0;
      for (auto a : absolutes) {
        if (sensor_[a] == sensor_[k]) {
          continue;
        }
        ++judges;
        for_k += (pair_ratio(a, 0) > 1.0 && pair_ratio(a, k) <= 1.0) ? 1 : 0;
      }
      if (judges > 0 && for_k == judges && usable(k)) {
        wheels_out = true;
      } else {
        flagged[k] = true;
      }
    }
    // The reference: the wheels (unless they slipped) and the odometries in agreement
    Eigen::Matrix2d Wxy = Eigen::Matrix2d::Zero();
    Eigen::Vector2d sxy = Eigen::Vector2d::Zero();
    double wy = 0.0, sy = 0.0;
    for (std::size_t j = 0; j < ia; ++j) {
      if (!inc[j] || flagged[j] || (j == 0 && wheels_out) || !usable(j) ||
        (j > 0 && !p_.fuse_odometries))
      {
        continue;
      }
      const Eigen::Matrix2d W = Ce[j].topLeftCorner<2, 2>().inverse();
      Wxy += W;
      sxy += W * inc[j]->head<2>();
      wy += 1.0 / Ce[j](2, 2);
      sy += inc[j]->z() / Ce[j](2, 2);
    }
    if (Wxy.determinant() > 0.0) {
      const Eigen::Matrix2d Mxy = Wxy.inverse();
      consensus_xy = Mxy * sxy;
      for (std::size_t a : {ia, ig}) {
        if (!inc[a]) {
          continue;
        }
        const Eigen::Vector2d dxy = inc[a]->head<2>() - consensus_xy;
        double q = mahalanobis2(dxy, Eigen::Matrix2d(Ce[a].topLeftCorner<2, 2>() + Mxy));
        double gate = p_.gate2;
        if (has_yaw(a) && wy > 0.0) {
          const double dyw = wrap(inc[a]->z() - sy / wy);
          q += dyw * dyw / (Ce[a](2, 2) + 1.0 / wy);
          gate = p_.gate3;
        }
        r.q[a] = q;
        flagged[a] = q > gate;
      }
    }
    // Without another odometry to tell: both absolute sources against the wheels, and with each
    // other
    if (!wheels_out && ia == 1 && inc[ia] && inc[ig] && flagged[ia] && flagged[ig] &&
      usable(ia) && usable(ig) && pair_ratio(ia, ig) <= 1.0)
    {
      wheels_out = true;
      flagged[ia] = flagged[ig] = false;
      consensus_xy = 0.5 * (inc[ia]->head<2>() + inc[ig]->head<2>());
    }
    if (wheels_out) {
      flagged[0] = true;
      if (ia > 1) {
        // the absolutes against the odometries that are left
        for (std::size_t a : {ia, ig}) {
          if (inc[a] && Wxy.determinant() > 0.0) {
            flagged[a] = r.q[a] > (has_yaw(a) ? p_.gate3 : p_.gate2);
          }
        }
      }
    }
    r.q[0] = wheels_out ? 1e3 : 0.0;
  }
  if (flagged[0]) {
    // The wheels slipped: the filter's position is less certain by what they lost
    r.odom_slip = true;
    const Eigen::Vector2d lost = rot(ya) * (consensus_xy - inc[0]->head<2>());
    P_.topLeftCorner<2, 2>() += lost * lost.transpose();
  }
  r.q_amcl = r.q[ia];
  r.q_gnss = r.q[ig];
  const bool amcl_inc_fail = flagged[ia];
  const bool gnss_inc_fail = flagged[ig];

  // AMCL against the wheels over slide_lag s: a slow slide passes every one-second test
  recent_.push_back({t, rot(ya) * inc[0]->head<2>(),
      Eigen::Matrix2d(rot(ya) * Ce[0].topLeftCorner<2, 2>() * rot(ya).transpose()),
      inc[ia] ? std::optional<Eigen::Vector2d>(rot(ya) * inc[ia]->head<2>()) : std::nullopt});
  while (!recent_.empty() && t - recent_.front().t > p_.slide_lag) {
    recent_.pop_front();
  }
  bool slide_fail = false;
  if (amcl && inc[ia] && recent_.size() >= 2 && t - recent_.front().t >= 0.7 * p_.slide_lag) {
    Eigen::Vector2d d = Eigen::Vector2d::Zero(), travel = Eigen::Vector2d::Zero();
    Eigen::Matrix2d s = Eigen::Matrix2d::Zero();
    bool complete = true;
    for (const auto & w : recent_) {
      if (!w.amcl) {
        complete = false;
        break;
      }
      d += *w.amcl - w.odom;
      s += w.cov;
      travel += w.odom;
    }
    if (complete && travel.norm() >= 1.0) {
      const Eigen::Matrix2d r_abs = cover<2>(
        Eigen::Matrix2d(p_.amcl_min_sigma * p_.amcl_min_sigma * Eigen::Matrix2d::Identity()),
        Eigen::Matrix2d(amcl->cov.topLeftCorner<2, 2>()));
      s += 2.0 * r_abs + Ce[ia].topLeftCorner<2, 2>();
      r.q_slide = mahalanobis2(d, s);
      slide_fail = r.q_slide > p_.gate2;
    }
  }

  // Measurement noise. AMCL: its particle spread, at least amcl_min_sigma, at least half its
  // increment covariance. GNSS: white noise from the variogram once fitted, else half of what it
  // moves from one epoch to the next (the other half is the multipath moving). Odometries: their
  // increment covariance, which is their noise as relative measurements.
  Eigen::Matrix3d R_amcl = Eigen::Matrix3d::Identity();
  if (amcl) {
    const Eigen::Matrix3d amcl_floor = Eigen::Vector3d(
      p_.amcl_min_sigma * p_.amcl_min_sigma, p_.amcl_min_sigma * p_.amcl_min_sigma,
      p_.amcl_min_yaw_sigma * p_.amcl_min_yaw_sigma).asDiagonal();
    R_amcl = cover<3>(cover<3>(amcl_floor, amcl->cov), Eigen::Matrix3d(0.5 * Ce[ia]));
    amcl_.R = R_amcl;
  }
  if (gnss) {
    if (resolved_[ig]) {
      mp_rate_ = 0.5 * Ce[ig].topLeftCorner<2, 2>() / dt_win;
    }
    const bool fitted = p_.adapt_multipath && gamma_n_[3] >= 30;
    if (!fitted) {
      gnss_white_ = 0.25 * Ce[ig].topLeftCorner<2, 2>();
    }
  }

  // Absolute tests, both against the prediction (neither source judges the other)
  bool amcl_abs_fail = false, gnss_abs_fail = false;
  if (amcl) {
    Eigen::Vector3d nu = amcl->pose - x_.head<3>();
    nu.z() = wrap(nu.z());
    // AMCL's error is slow: the filter's estimate, made of it, errs at least as much as AMCL
    const Eigen::Matrix3d S =
      cover<3>(Eigen::Matrix3d(P_.topLeftCorner<3, 3>()), R_amcl) + R_amcl;
    r.nis_amcl = mahalanobis2(nu, S);
    r.nu_amcl = nu;
    r.sd_amcl = S.diagonal().cwiseSqrt();
    amcl_abs_fail = r.nis_amcl > (amcl_.status == Status::kActive ? p_.gate3 : p_.gate3_readmit);
  }
  nis_plausible_ = -1.0;
  if (gnss) {
    const auto H = gnss_jacobian();
    Mat P = P_;
    if (gnss_.status != Status::kActive) {
      // Coming back: its multipath may be anything a multipath can be
      P.block<2, 2>(kMp, kMp) = cover<2>(
        Eigen::Matrix2d(mp_sigma_ * mp_sigma_ * Eigen::Matrix2d::Identity()),
        Eigen::Matrix2d(P.block<2, 2>(kMp, kMp)));
    }
    const Eigen::Vector2d nu = gnss->antenna - antenna(x_);
    r.nis_gnss = mahalanobis2(nu, Eigen::Matrix2d(H * P * H.transpose() + gnss_white_));
    gnss_abs_fail = r.nis_gnss > (gnss_.status == Status::kActive ? p_.gate2 : p_.gate2_readmit);
    // How plausible its offset is as a bias at all (session and multipath from their priors)
    const Eigen::Vector2d off = gnss->antenna - (x_.head<2>() + rot(x_(2)) * lever_);
    const Eigen::Matrix2d B = (p_.session_sigma * p_.session_sigma + mp_sigma_ * mp_sigma_) *
      Eigen::Matrix2d::Identity() + gnss_white_ + P_.topLeftCorner<2, 2>();
    nis_plausible_ = mahalanobis2(off, cover<2>(B, gnss->cov));
  }

  // Who is wrong when AMCL disagrees with the filter only in absolute terms (see the class)
  amcl_alone_ = false;
  amcl_candidate_ = false;
  if (amcl && amcl_.status == Status::kExcluded) {
    const bool converged = std::sqrt(max_eigen(amcl->cov.topLeftCorner<2, 2>())) <=
      p_.seed_converged_sigma;
    amcl_candidate_ = !amcl_inc_fail && converged;
    last_amcl_ = *amcl;
    last_amcl_R_ = R_amcl;
    // Without the map to ask (the caller does that), only a GNSS in use that agrees with AMCL
    // (within what its bias can be) vouches for it: no GNSS, no confirmation
    bool confirmed = false;
    if (gnss && gnss_.status == Status::kActive && !gnss_inc_fail) {
      const Eigen::Vector2d at = amcl->pose.head<2>() + rot(amcl->pose.z()) * lever_ +
        x_.segment<2>(kSes) + x_.segment<2>(kMp);
      const Eigen::Matrix2d s = gnss_white_ + bias_covariance() + R_amcl.topLeftCorner<2, 2>();
      confirmed = mahalanobis2(Eigen::Vector2d(gnss->antenna - at), s) <= p_.gate2;
    }
    amcl_alone_ = !amcl_inc_fail && !slide_fail && converged && confirmed;
    abs_only_ = (amcl_alone_ && amcl_abs_fail) ? abs_only_ + 1 : 0;
    if (abs_only_ >= p_.ok_count) {
      reanchor(*amcl, R_amcl, t);
      amcl_abs_fail = false;      // fused below
      r.reanchored = true;
    }
  } else {
    abs_only_ = 0;
  }

  // Kidnapping: a consistent GNSS that says it is fine, kept out only by the absolute test
  // (consistent in distance travelled: a kidnapping may have turned the filter's heading, and
  // then the GNSS's increments, seen with it, look turned)
  bool gnss_distance_ok = false;
  if (gnss && inc[ig] && r.moved) {
    const double dd = inc[ig]->head<2>().norm() - inc[0]->head<2>().norm();
    gnss_distance_ok = dd * dd / (Ce[ig](0, 0) + Ce[0](0, 0)) <= 6.63;
  }
  if (gnss && gnss_distance_ok && gnss_abs_fail && r.moved &&
    std::sqrt(max_eigen(gnss->cov)) <= p_.kidnap_max_sigma)
  {
    gnss_abs_only_time_ += dt_win;
  } else if (gnss) {
    gnss_abs_only_time_ = 0.0;
  }
  kidnap_suspect_ = gnss_abs_only_time_ >= p_.kidnap_time;
  if (kidnap_suspect_ && (amcl_.status != Status::kActive ||
    (p_.kidnap_by_plausibility && nis_plausible_ > p_.kidnap_gate)))
  {
    // Nothing holds the filter (or, offline, the offset is no bias): the GNSS is believed
    reinit_from_gnss(t);
    r.kidnap_reinit = true;
    gnss_abs_fail = false;
  }

  const bool amcl_pass = amcl && !amcl_inc_fail && !slide_fail && !amcl_abs_fail &&
    !r.kidnap_reinit;
  const bool gnss_pass = gnss && !gnss_inc_fail && !gnss_abs_fail;

  // Supervision
  if (amcl && !r.kidnap_reinit) {
    if (amcl_.status == Status::kReinit) {
      const bool converged = std::sqrt(max_eigen(amcl->cov.topLeftCorner<2, 2>())) <=
        p_.seed_converged_sigma;
      if (amcl_pass && converged && r.moved) {
        ++reinit_passes_;
      } else if (!amcl_pass) {
        reinit_passes_ = 0;
      }
      if (reinit_passes_ >= p_.ok_count) {
        amcl_.status = Status::kActive;
        amcl_.results.clear();
        amcl_.last_change = t;
      } else if (t - last_seed_ > p_.seed_timeout) {
        amcl_.status = Status::kExcluded;
        amcl_.results.clear();
        amcl_.passes = 0;
        amcl_.last_change = t;
      }
    } else {
      amcl_.record(amcl_pass, p_, t);
    }
  }
  if (gnss) {
    const Status before = gnss_.status;
    gnss_.record(gnss_pass, p_, t);
    if (before != Status::kActive && gnss_.status == Status::kActive) {
      // Back: the session bias (the atmosphere's) still holds; the multipath may be anything
      P_.block<2, 2>(kMp, kMp) = cover<2>(
        Eigen::Matrix2d(mp_sigma_ * mp_sigma_ * Eigen::Matrix2d::Identity()),
        Eigen::Matrix2d(P_.block<2, 2>(kMp, kMp)));
    }
  }
  std::vector<bool> odo_pass(odo_.size(), false);
  for (std::size_t k = 0; k < odo_.size(); ++k) {
    if (!inc[1 + k] || !r.moved) {
      continue;
    }
    odo_pass[k] = !flagged[1 + k];
    Source s;
    s.status = odo_[k].status;
    s.results = odo_[k].results;
    s.passes = odo_[k].passes;
    s.last_change = odo_[k].last_change;
    s.record(odo_pass[k], p_, t);
    odo_[k].status = s.status;
    odo_[k].results = s.results;
    odo_[k].passes = s.passes;
    odo_[k].last_change = s.last_change;
  }

  // The hat learns from the pairs of sources in use (not only from this epoch's consistent ones:
  // that would leave their larger errors out and shrink them; the robust weights keep gross
  // faults from becoming their usual noise)
  if (r.moved && !r.odom_slip) {
    auto in_use = [&](std::size_t i) {
        if (!inc[i]) {return false;}
        if (i == ia) {return amcl_.status == Status::kActive;}
        if (i == ig) {return gnss_.status == Status::kActive;}
        if (i > 0) {return odo_[i - 1].status == Status::kActive;}
        return true;
      };
    bool wheels_compared = false;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = i + 1; j < n; ++j) {
        if (!in_use(i) || !in_use(j)) {
          continue;
        }
        Eigen::Vector3d d = *inc[i] - *inc[j];
        d.z() = wrap(d.z());
        const int dims = (i == ig || j == ig) ? 2 : 3;
        moments_[{i, j}].update(d, Ce[i] + Ce[j], dims, p_.window);
        wheels_compared |= (i == 0);
      }
    }
    if (wheels_compared) {
      wheel_model_n_ += 1.0;
      const double lambda = 1.0 / std::min(wheel_model_n_, static_cast<double>(p_.window));
      wheel_model_avg_ += lambda * (model - wheel_model_avg_);
      solve_hat();
    }
  }

  // Fusion: the other odometries (relative to the window's start), AMCL (it holds the position
  // in the map), the GNSS (mostly its biases)
  for (std::size_t k = 0; k < odo_.size(); ++k) {
    if (!p_.fuse_odometries || !odo_pass[k] || odo_[k].status != Status::kActive ||
      r.kidnap_reinit || r.reanchored)
    {
      continue;
    }
    const double c = std::cos(x_(kClone + 2)), s = std::sin(x_(kClone + 2));
    const Eigen::Vector2d dx = x_.head<2>() - x_.segment<2>(kClone);
    const Eigen::Vector3d h(c * dx.x() + s * dx.y(), -s * dx.x() + c * dx.y(),
      wrap(x_(2) - x_(kClone + 2)));
    Eigen::VectorXd nu = *inc[1 + k] - h;
    nu(2) = wrap(nu(2));
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, kN);
    H(0, 0) = c;
    H(0, 1) = s;
    H(1, 0) = -s;
    H(1, 1) = c;
    H(2, 2) = 1.0;
    H(0, kClone) = -c;
    H(0, kClone + 1) = -s;
    H(1, kClone) = s;
    H(1, kClone + 1) = -c;
    H(0, kClone + 2) = -s * dx.x() + c * dx.y();
    H(1, kClone + 2) = -c * dx.x() - s * dx.y();
    H(2, kClone + 2) = -1.0;
    const double f = p_.min_relative_sigma * p_.min_relative_sigma;
    const double fy = p_.min_relative_yaw_sigma * p_.min_relative_yaw_sigma;
    update(nu, H, cover<3>(Eigen::Matrix3d(Eigen::Vector3d(f, f, fy).asDiagonal()), Ce[1 + k]));
    r.fused_odom[k] = true;
  }
  if (amcl_pass && amcl_.status == Status::kActive) {
    Eigen::VectorXd nu = amcl->pose - x_.head<3>();
    nu(2) = wrap(nu(2));
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, kN);
    H.leftCols<3>() = Eigen::Matrix3d::Identity();
    update(nu, H, R_amcl);
    r.fused_amcl = true;
  }
  if (gnss && r.fused_amcl && r.moved && gnss_pass &&
    std::sqrt(max_eigen(gnss->cov)) <= p_.kidnap_max_sigma)
  {
    // The GNSS against the AMCL-held filter: its variogram and its time offset (only while it
    // is consistent and says it is fine: entering a roof it degrades with a trend)
    const Eigen::Vector2d res = gnss->antenna - velocity * lag_applied_ -
      (x_.head<2>() + rot(x_(2)) * lever_);
    update_variogram(t, res);
    if (velocity.norm() > 0.3) {
      const double a = std::min(1.0, dt_win / 30.0);
      r_lp_ += a * (res - r_lp_);
      v_lp_ += a * (velocity - v_lp_);
      const Eigen::Vector2d rh = res - r_lp_, vh = velocity - v_lp_;
      lag_n_ += 1.0;
      const double lambda = 1.0 / std::min(lag_n_, 600.0);
      rv_ += lambda * (rh.dot(vh) - rv_);
      vv_ += lambda * (vh.dot(vh) - vv_);
      rr_ += lambda * (rh.dot(rh) - rr_);
      if (vv_ > 1e-6) {
        lag_est_ = -rv_ / vv_;
        const double resid = std::max(rr_ - lag_est_ * lag_est_ * vv_, 0.0);
        lag_se_ = std::sqrt(resid / (std::min(lag_n_, 600.0) * vv_));
        if (p_.estimate_lag && lag_n_ >= 100 && lag_se_ < 0.03 &&
          std::abs(lag_est_) > 2.0 * lag_se_)
        {
          lag_applied_ = p_.gnss_lag + lag_est_;
        }
      }
    }
  }
  if (gnss_pass && gnss_.status == Status::kActive) {
    const Eigen::VectorXd nu = gnss->antenna - antenna(x_);
    update(nu, gnss_jacobian(), gnss_white_);
    r.fused_gnss = true;
  }
  if (r.fused_amcl || r.fused_gnss || r.reanchored || r.kidnap_reinit) {
    last_fused_ = t;
  }

  // Next window
  win_start_ = t;
  win_start_yaw_ = x_(2);
  win_flow_.setZero();
  win_yaw_ = win_dist_ = win_turn_ = 0.0;
  prev_amcl_ = amcl_pose;
  prev_gnss_ = gnss ? std::optional<Eigen::Vector2d>(gnss->antenna - rot(x_(2)) * lever_) :
    std::nullopt;
  clone();
  return r;
}

void
TchFilter::reanchor(const AmclMeasurement & amcl, const Eigen::Matrix3d & R, double t)
{
  // The filter's pose covariance widened to cover its disagreement with AMCL, AMCL back in use
  Eigen::Vector3d nu = amcl.pose - x_.head<3>();
  nu.z() = wrap(nu.z());
  const Eigen::Matrix3d P_pose = P_.topLeftCorner<3, 3>();
  P_.topLeftCorner<3, 3>() = cover<3>(P_pose, Eigen::Matrix3d(nu * nu.transpose() + R));
  amcl_.status = Status::kActive;
  amcl_.results.clear();
  amcl_.passes = 0;
  amcl_.last_change = t;
  abs_only_ = 0;
  amcl_candidate_ = false;
  scale_travel_ = 0.0;
}

bool
TchFilter::amcl_reanchor_candidate() const
{
  return amcl_.status == Status::kExcluded && amcl_candidate_ && last_amcl_.has_value();
}

void
TchFilter::reanchor_to_amcl(double t)
{
  if (!amcl_reanchor_candidate()) {
    return;
  }
  const AmclMeasurement amcl = *last_amcl_;
  const Eigen::Matrix3d R = last_amcl_R_;
  reanchor(amcl, R, t);
  Eigen::VectorXd nu = amcl.pose - x_.head<3>();
  nu(2) = wrap(nu(2));
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, kN);
  H.leftCols<3>() = Eigen::Matrix3d::Identity();
  update(nu, H, R);
  last_fused_ = t;
  clone();
}

Eigen::Vector3d
TchFilter::kidnap_pose() const
{
  if (!last_gnss_) {
    return pose();
  }
  const Eigen::Vector2d base = last_gnss_->antenna - x_.segment<2>(kSes) - rot(x_(2)) * lever_;
  return Eigen::Vector3d(base.x(), base.y(), x_(2));
}

void
TchFilter::reinit_from_gnss(double t)
{
  // The filter starts again where the GNSS says (without its session bias, which the atmosphere
  // keeps), as uncertain as a GNSS bias can be; AMCL has to be re-seeded
  const Eigen::Vector3d at = kidnap_pose();
  const double yaw_var = std::max(P_(2, 2), 0.2 * 0.2);
  x_.head<3>() = at;
  x_.segment<2>(kMp).setZero();
  for (int i : {0, 1, 2, kMp, kMp + 1}) {
    P_.row(i).setZero();
    P_.col(i).setZero();
  }
  const double s2 = p_.session_sigma * p_.session_sigma + mp_sigma_ * mp_sigma_;
  P_(0, 0) = P_(1, 1) = s2;
  P_(2, 2) = yaw_var;
  P_(kMp, kMp) = P_(kMp + 1, kMp + 1) = mp_sigma_ * mp_sigma_;
  amcl_.status = Status::kExcluded;
  amcl_.results.clear();
  amcl_.passes = 0;
  amcl_.last_change = t;
  gnss_.status = Status::kActive;
  gnss_.results.clear();
  gnss_abs_only_time_ = 0.0;
  kidnap_suspect_ = false;
  scale_travel_ = 0.0;
  prev_amcl_.reset();
  recent_.clear();
  last_fused_ = t;
  clone();
}

void
TchFilter::test_kidnap(const Eigen::Vector3d & jump)
{
  for (int base : {0, kClone}) {
    x_(base) += jump.x();
    x_(base + 1) += jump.y();
    x_(base + 2) = wrap(x_(base + 2) + jump.z());
  }
}

std::vector<SourceEstimate>
TchFilter::sources() const
{
  std::vector<SourceEstimate> out;
  for (std::size_t i = 0; i < C_.size(); ++i) {
    SourceEstimate s;
    s.C = C_[i];
    s.resolved = resolved_[i];
    s.has_yaw = has_yaw(i);
    if (i == 0) {
      s.name = "wheels";
    } else if (i == amcl_index()) {
      s.name = "amcl";
      s.status = amcl_.status;
    } else if (i == gnss_index()) {
      s.name = "gnss";
      s.status = gnss_.status;
    } else {
      s.name = odo_[i - 1].name;
      s.status = odo_[i - 1].status;
    }
    out.push_back(s);
  }
  return out;
}

Eigen::Matrix3d
TchFilter::output_covariance() const
{
  const Eigen::Matrix3d P = P_.topLeftCorner<3, 3>();
  return amcl_.status == Status::kActive ? cover<3>(P, amcl_.R) : P;
}

bool
TchFilter::amcl_seed_due(double t) const
{
  return initialized_ && amcl_.status == Status::kExcluded && gnss_.status == Status::kActive &&
         !amcl_alone_ && t - amcl_.last_change >= 2.0 && t - last_seed_ >= p_.seed_period &&
         std::sqrt(max_eigen(P_.topLeftCorner<2, 2>())) <= p_.seed_max_sigma;
}

void
TchFilter::amcl_seeded(double t)
{
  amcl_.status = Status::kReinit;
  amcl_.last_change = t;
  last_seed_ = t;
  reinit_passes_ = 0;
  prev_amcl_.reset();           // its estimate jumps: no increment across the seed
  recent_.clear();
  scale_travel_ = 0.0;          // while it converges, its corrections are not the odometry's
}

Eigen::Matrix3d
TchFilter::seed_covariance() const
{
  // Spread enough for the particles to find the scan's fit around the filter's estimate
  const Eigen::Matrix3d floor = Eigen::Vector3d(0.3 * 0.3, 0.3 * 0.3, 0.1 * 0.1).asDiagonal();
  return cover<3>(floor, Eigen::Matrix3d(p_.seed_inflation * P_.topLeftCorner<3, 3>()));
}

}  // namespace tch
}  // namespace easynav
