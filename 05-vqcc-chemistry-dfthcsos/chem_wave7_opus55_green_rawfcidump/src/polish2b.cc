// Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
// SPDX-License-Identifier: Apache-2.0
//
// Exact incremental coordinate descent on the two-body angle words.
//
// State: D = X X^T - G (P x P, packed, sqrt2 off-diagonal), X rows = packed copies x_rc,
// weights w (fixed during a sweep), current grid angles of every two-body row.
// A move changes one word (b, t) -> m.  The decoded row is the circle
// u(x) = a + b cos x + c sin x restricted to the support S of (a,b,c); the projector
// change dp = pack(u'u'^T) - pack(uu^T) lives on the pairs of S.  With
// y = sum_c w_bc x_c and alpha = sum_c w_bc^2 the exact change of e2^2 is
//   2<D,E> + ||E||^2,  E = dp y^T + y dp^T + alpha dp dp^T,
//   <D,E> = 2 dp.(D y) + alpha dp^T D_SS dp,
//   ||E||^2 = 2|dp|^2|y|^2 + 2(dp.y)^2 + 4 alpha (dp.y)|dp|^2 + alpha^2 |dp|^4.
// Accepted moves update D, X, y and D y exactly (rank-3 / sparse updates).
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

extern "C" {

struct Ctx {
  int R, B, C, N, T, L, P;
  const int* fidx;      // N x L
  const int* pair;      // N x N
  const double* scale;  // P
};

static void row_factors(const Ctx& z, const double* th, std::vector<double>& cs, std::vector<double>& f) {
  int T = z.T;
  for (int t = 0; t < T; ++t) { cs[t] = std::cos(th[t]); cs[T + t] = std::sin(th[t]); }
  cs[2 * T] = 1.0;
  for (int k = 0; k < z.N; ++k)
    for (int l = 0; l < z.L; ++l) f[k * z.L + l] = cs[z.fidx[k * z.L + l]];
}

// returns number of accepted moves; stats[0] += total predicted delta
int polish_sweep(int R, int B, int C, int N, int T, int L, int P,
                 double* D, double* X, const double* w, double* theta, int* words,
                 const int* fidx, const int* pair, const double* scale,
                 int brot, int radius, double tol, const int* order, int norder,
                 const uint8_t* frozen, double* stats) {
  Ctx z{R, B, C, N, T, L, P, fidx, pair, scale};
  const int Q = 1 << (brot - 1);
  const double hstep = M_PI / Q;
  std::vector<double> cs(2 * T + 1), f(N * L), y(P), Dy(P), u(N), a(N), bb(N), cc(N);
  std::vector<int> S; S.reserve(N);
  std::vector<int> PS; std::vector<double> psc; std::vector<int> pi_, pj_;
  std::vector<double> DSS, dp, up, ucur, best_dp, tmp(P);
  // slot lists per angle
  std::vector<std::vector<std::pair<int,int>>> cos_slot(T), sin_slot(T);
  for (int k = 0; k < N; ++k)
    for (int l = 0; l < L; ++l) {
      int q = fidx[k * L + l];
      if (q < T) cos_slot[q].push_back({k, l});
      else if (q < 2 * T) sin_slot[q - T].push_back({k, l});
    }
  int accepted = 0;
  double total = 0.0;
  for (int oi = 0; oi < norder; ++oi) {
    int v = order[oi];             // row index in [0, R*B)
    int r = v / B;
    const double* wv = w + (size_t)v * C;
    double* th = theta + (size_t)v * T;
    int* wd = words + (size_t)v * T;
    // y = sum_c w_bc x_rc, alpha
    std::fill(y.begin(), y.end(), 0.0);
    double alpha = 0.0;
    for (int c = 0; c < C; ++c) {
      double wc = wv[c];
      if (wc == 0.0) continue;
      alpha += wc * wc;
      const double* xr = X + (size_t)(r * C + c) * P;
      for (int p = 0; p < P; ++p) y[p] += wc * xr[p];
    }
    if (alpha == 0.0) continue;
    // Dy
    for (int p = 0; p < P; ++p) {
      const double* Dp = D + (size_t)p * P;
      double s = 0.0;
      for (int q = 0; q < P; ++q) s += Dp[q] * y[q];
      Dy[p] = s;
    }
    double yy = 0.0;
    for (int p = 0; p < P; ++p) yy += y[p] * y[p];
    for (int t = 0; t < T; ++t) {
      if (frozen && frozen[(size_t)v * T + t]) continue;
      row_factors(z, th, cs, f);
      // full product u and circle coefficients for angle t
      for (int k = 0; k < N; ++k) {
        double pr = 1.0;
        for (int l = 0; l < L; ++l) pr *= f[k * L + l];
        u[k] = pr; a[k] = pr; bb[k] = 0.0; cc[k] = 0.0;
      }
      for (auto& kl : cos_slot[t]) {
        int k = kl.first, ls = kl.second; double pr = 1.0;
        for (int l = 0; l < L; ++l) if (l != ls) pr *= f[k * L + l];
        bb[k] = pr; a[k] = 0.0;
      }
      for (auto& kl : sin_slot[t]) {
        int k = kl.first, ls = kl.second; double pr = 1.0;
        for (int l = 0; l < L; ++l) if (l != ls) pr *= f[k * L + l];
        cc[k] = pr; a[k] = 0.0;
      }
      // support
      S.clear();
      bool live = false;
      for (int k = 0; k < N; ++k) {
        if (bb[k] != 0.0 || cc[k] != 0.0) live = true;
        if (a[k] != 0.0 || bb[k] != 0.0 || cc[k] != 0.0) S.push_back(k);
      }
      if (!live) continue;
      int s = (int)S.size();
      PS.clear(); psc.clear(); pi_.clear(); pj_.clear();
      for (int i = 0; i < s; ++i)
        for (int j = 0; j <= i; ++j) {
          int pidx = pair[S[i] * N + S[j]];
          PS.push_back(pidx); psc.push_back(scale[pidx]); pi_.push_back(S[i]); pj_.push_back(S[j]);
        }
      int np_ = (int)PS.size();
      DSS.resize((size_t)np_ * np_);
      for (int i = 0; i < np_; ++i) {
        const double* Dp = D + (size_t)PS[i] * P;
        for (int j = 0; j < np_; ++j) DSS[(size_t)i * np_ + j] = Dp[PS[j]];
      }
      ucur.resize(np_);
      for (int i = 0; i < np_; ++i) ucur[i] = u[pi_[i]] * u[pj_[i]] * psc[i];
      int cur = wd[t];
      double bestd = -tol; int bestm = -1;
      dp.resize(np_); best_dp.resize(np_);
      int lo = radius < 0 ? 0 : -radius, hi = radius < 0 ? 2 * Q - 1 : radius;
      for (int o = lo; o <= hi; ++o) {
        int m = radius < 0 ? o : ((cur + o) % (2 * Q) + 2 * Q) % (2 * Q);
        if (m == cur) continue;
        double x = hstep * m, co = std::cos(x), si = std::sin(x);
        double dpdy = 0.0, dpy = 0.0, dpn = 0.0;
        for (int i = 0; i < np_; ++i) {
          int ki = pi_[i], kj = pj_[i];
          double ui = a[ki] + bb[ki] * co + cc[ki] * si;
          double uj = a[kj] + bb[kj] * co + cc[kj] * si;
          double d = ui * uj * psc[i] - ucur[i];
          dp[i] = d;
          dpdy += d * Dy[PS[i]];
          dpy += d * y[PS[i]];
          dpn += d * d;
        }
        double q2 = 0.0;
        for (int i = 0; i < np_; ++i) {
          if (dp[i] == 0.0) continue;
          const double* Di = &DSS[(size_t)i * np_];
          double sacc = 0.0;
          for (int j = 0; j < np_; ++j) sacc += Di[j] * dp[j];
          q2 += dp[i] * sacc;
        }
        double delta = 2.0 * (2.0 * dpdy + alpha * q2) + 2.0 * dpn * yy + 2.0 * dpy * dpy
                       + 4.0 * alpha * dpy * dpn + alpha * alpha * dpn * dpn;
        if (delta < bestd) { bestd = delta; bestm = m; std::copy(dp.begin(), dp.end(), best_dp.begin()); }
      }
      if (bestm < 0) continue;
      // apply move.  First D dp from the (old, symmetric) rows of D.
      std::fill(tmp.begin(), tmp.end(), 0.0);
      for (int i = 0; i < np_; ++i) {
        double d = best_dp[i];
        if (d == 0.0) continue;
        const double* Dp = D + (size_t)PS[i] * P;
        for (int q = 0; q < P; ++q) tmp[q] += d * Dp[q];
      }
      // D += dp y^T + y dp^T + alpha dp dp^T   (y = old y)
      for (int i = 0; i < np_; ++i) {
        double d = best_dp[i];
        if (d == 0.0) continue;
        double* Dp = D + (size_t)PS[i] * P;
        for (int q = 0; q < P; ++q) Dp[q] += d * y[q];
      }
      for (int q = 0; q < P; ++q) {
        double* Dq = D + (size_t)q * P;
        double yq = y[q];
        for (int i = 0; i < np_; ++i) Dq[PS[i]] += yq * best_dp[i];
      }
      for (int i = 0; i < np_; ++i)
        for (int j = 0; j < np_; ++j) D[(size_t)PS[i] * P + PS[j]] += alpha * best_dp[i] * best_dp[j];
      // y' = y + alpha dp;  Dy' = Dy + alpha D dp + dp (y.y') + y (dp.y') + alpha dp (dp.y')
      double ydp = 0.0, dpn2 = 0.0;
      for (int i = 0; i < np_; ++i) { ydp += best_dp[i] * y[PS[i]]; dpn2 += best_dp[i] * best_dp[i]; }
      double yyp = yy + alpha * ydp;          // y.y'
      double dpyp = ydp + alpha * dpn2;       // dp.y'
      for (int q = 0; q < P; ++q) Dy[q] += alpha * tmp[q] + y[q] * dpyp;
      for (int i = 0; i < np_; ++i) Dy[PS[i]] += best_dp[i] * (yyp + alpha * dpyp);
      for (int i = 0; i < np_; ++i) y[PS[i]] += alpha * best_dp[i];
      yy = 0.0;
      for (int p = 0; p < P; ++p) yy += y[p] * y[p];
      // X update: x_rc += w_bc dp
      for (int c = 0; c < C; ++c) {
        double wc = wv[c];
        if (wc == 0.0) continue;
        double* xr = X + (size_t)(r * C + c) * P;
        for (int i = 0; i < np_; ++i) xr[PS[i]] += wc * best_dp[i];
      }
      wd[t] = bestm;
      th[t] = hstep * bestm;
      total += bestd;
      ++accepted;
    }
  }
  stats[0] += total;
  stats[1] += accepted;
  return accepted;
}

}  // extern "C"
