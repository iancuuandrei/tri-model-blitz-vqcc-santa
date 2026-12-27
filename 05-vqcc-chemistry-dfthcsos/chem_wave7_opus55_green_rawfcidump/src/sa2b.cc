// Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
// SPDX-License-Identifier: Apache-2.0
//
// Simulated annealing on the two-body words with exact error_2^2 deltas, without a dense residual.
//   D = X X^T - G is never formed.  For a move of row b (group r) with projector change dp on the
//   support pairs PS:
//     dp.Dy     = (X^T dp).(X^T y) - dp.(G y)
//     dp^T D dp = |X^T dp|^2 - dp^T G dp
//   with y = sum_c w_bc x_c, X^T y = K[:, r-block] w_b, |y|^2 = w_b^T K_rr w_b (K = X X^T, kept exact).
//   delta = 2(2 dp.Dy + a dp^T D dp) + 2|dp|^2|y|^2 + 2(dp.y)^2 + 4a(dp.y)|dp|^2 + a^2|dp|^4,  a = |w_b|^2.
// Accepted moves update the r-block rows of X and the corresponding rows/columns of K.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>

extern "C" {

double sa_twobody(int R, int B, int C, int N, int T, int L, int P, int brot,
                  const double* G, double* X, double* K, double* GX, double trunc, const double* w, int* words,
                  const int* fidx, const int* pair, const double* scale,
                  long long nsteps, double T0, double T1, int max_step, unsigned long long seed,
                  double e2sq0, double* best_e2sq, int* best_words, double amp_thr, long long* stats) {
  const int Q = 1 << (brot - 1);
  const double hstep = M_PI / Q;
  const int RC = R * C;
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  std::vector<double> cs(2 * T + 1), f((size_t)N * L), u(N), un(N), y(P), XTdp(RC), XTy(RC), dp, Gy;
  std::vector<int> PS, PI, PJ, S1, inS1(N), inS(N);
  std::vector<std::pair<int,int>> slots;  // (k,l) of the moved angle
  double cur = e2sq0, best = e2sq0;
  std::memcpy(best_words, words, sizeof(int) * (size_t)R * B * T);
  long long acc = 0, tried = 0;
  for (long long s = 0; s < nsteps; ++s) {
    double temp = T0 * std::pow(T1 / T0, (double)s / (double)nsteps);
    int b = (int)(U(rng) * (R * B)) % (R * B);
    int r = b / B;
    int t = (int)(U(rng) * T) % T;
    int step = 1 + (int)(U(rng) * max_step) % max_step;
    if (U(rng) < 0.5) step = -step;
    int* wb = words + (size_t)b * T;
    int oldw = wb[t];
    int neww = ((oldw + step) % (2 * Q) + 2 * Q) % (2 * Q);
    // decode current row and the moved row (only components containing angle t change)
    for (int q = 0; q < T; ++q) { double x = hstep * wb[q]; cs[q] = std::cos(x); cs[T + q] = std::sin(x); }
    cs[2 * T] = 1.0;
    double co_n = std::cos(hstep * neww), si_n = std::sin(hstep * neww);
    double co_o = cs[t], si_o = cs[T + t];
    double maxd = 0.0;
    S1.clear();
    for (int k = 0; k < N; ++k) {
      double p = 1.0, pn = 1.0;
      for (int l = 0; l < L; ++l) {
        int q = fidx[k * L + l];
        double fv = cs[q];
        p *= fv;
        if (q == t) fv = co_n; else if (q == T + t) fv = si_n;
        pn *= fv;
      }
      u[k] = p; un[k] = pn;
      double d = std::fabs(pn - p);
      if (d > 0.0) { S1.push_back(k); if (d > maxd) maxd = d; }
    }
    if (S1.empty() || maxd < amp_thr) continue;
    // support of dp: pairs (i>=j) with i or j in S1 and both in supp(u) U supp(un)
    std::fill(inS1.begin(), inS1.end(), 0);
    for (int k : S1) inS1[k] = 1;
    PS.clear(); PI.clear(); PJ.clear();
    std::vector<int> Sall;
    for (int k = 0; k < N; ++k) if (u[k] != 0.0 || un[k] != 0.0) Sall.push_back(k);
    for (int a = 0; a < (int)Sall.size(); ++a)
      for (int c2 = 0; c2 <= a; ++c2) {
        int i = Sall[a], j = Sall[c2];
        if (!inS1[i] && !inS1[j]) continue;
        PS.push_back(pair[i * N + j]); PI.push_back(i); PJ.push_back(j);
      }
    int np0 = (int)PS.size();
    dp.resize(np0);
    double dpdp = 0.0;
    int np_ = 0;
    for (int e = 0; e < np0; ++e) {
      int i = PI[e], j = PJ[e];
      double v = (un[i] * un[j] - u[i] * u[j]) * scale[PS[e]];
      if (std::fabs(v) <= trunc) continue;
      dp[np_] = v; PS[np_] = PS[e]; ++np_;
      dpdp += v * v;
    }
    if (dpdp == 0.0) continue;
    ++tried;
    const double* wv = w + (size_t)b * C;
    double alpha = 0.0;
    for (int c = 0; c < C; ++c) alpha += wv[c] * wv[c];
    // X^T dp (all copies), X^T y = K[:, rblock] w_b, |y|^2
    for (int k2 = 0; k2 < RC; ++k2) {
      const double* xk = X + (size_t)k2 * P;
      double sacc = 0.0;
      for (int e = 0; e < np_; ++e) sacc += xk[PS[e]] * dp[e];
      XTdp[k2] = sacc;
      const double* Kk = K + (size_t)k2 * RC + r * C;
      double s2 = 0.0;
      for (int c = 0; c < C; ++c) s2 += Kk[c] * wv[c];
      XTy[k2] = s2;
    }
    double yy = 0.0;
    for (int c = 0; c < C; ++c) yy += wv[c] * XTy[r * C + c];
    double dpy = 0.0;
    for (int c = 0; c < C; ++c) dpy += wv[c] * XTdp[r * C + c];
    // (G y) on PS via cached G x_c, and dp^T G dp
    double dpGy = 0.0, dpGdp = 0.0;
    for (int c = 0; c < C; ++c) {
      double wc = wv[c];
      if (wc == 0.0) continue;
      const double* gx = GX + (size_t)(r * C + c) * P;
      double sacc = 0.0;
      for (int e = 0; e < np_; ++e) sacc += gx[PS[e]] * dp[e];
      dpGy += wc * sacc;
    }
    for (int e = 0; e < np_; ++e) {
      const double* Gr = G + (size_t)PS[e] * P;
      double s3 = 0.0;
      for (int e2 = 0; e2 < np_; ++e2) s3 += Gr[PS[e2]] * dp[e2];
      dpGdp += dp[e] * s3;
    }
    double xdx = 0.0, xdy = 0.0;
    for (int k2 = 0; k2 < RC; ++k2) { xdx += XTdp[k2] * XTdp[k2]; xdy += XTdp[k2] * XTy[k2]; }
    double dpDy = xdy - dpGy;
    double dpDdp = xdx - dpGdp;
    double delta = 2.0 * (2.0 * dpDy + alpha * dpDdp) + 2.0 * dpdp * yy + 2.0 * dpy * dpy
                   + 4.0 * alpha * dpy * dpdp + alpha * alpha * dpdp * dpdp;
    if (delta < 0.0 || U(rng) < std::exp(-delta / temp)) {
      // G dp (rows of symmetric G) and GX rows of group r
      std::fill(y.begin(), y.end(), 0.0);
      for (int e = 0; e < np_; ++e) {
        const double* Gr = G + (size_t)PS[e] * P;
        double d = dp[e];
        for (int p = 0; p < P; ++p) y[p] += d * Gr[p];
      }
      for (int c = 0; c < C; ++c) {
        double wc = wv[c];
        if (wc == 0.0) continue;
        double* gx = GX + (size_t)(r * C + c) * P;
        for (int p = 0; p < P; ++p) gx[p] += wc * y[p];
      }
      // X rows of group r: x_c += w_bc dp
      for (int c = 0; c < C; ++c) {
        double wc = wv[c];
        if (wc == 0.0) continue;
        double* xr = X + (size_t)(r * C + c) * P;
        for (int e = 0; e < np_; ++e) xr[PS[e]] += wc * dp[e];
      }
      // K update: K[c,:] += w_c XTdp^T, K[:,c] += XTdp w_c, K[c,c'] += w_c w_c' dpdp  (c,c' in r)
      for (int c = 0; c < C; ++c) {
        double wc = wv[c];
        if (wc == 0.0) continue;
        double* Kc = K + (size_t)(r * C + c) * RC;
        for (int k2 = 0; k2 < RC; ++k2) Kc[k2] += wc * XTdp[k2];
      }
      for (int k2 = 0; k2 < RC; ++k2) {
        double* Kk = K + (size_t)k2 * RC + r * C;
        for (int c = 0; c < C; ++c) Kk[c] += wv[c] * XTdp[k2];
      }
      for (int c = 0; c < C; ++c)
        for (int c2 = 0; c2 < C; ++c2)
          K[(size_t)(r * C + c) * RC + r * C + c2] += wv[c] * wv[c2] * dpdp;
      wb[t] = neww;
      cur += delta;
      ++acc;
      if (cur < best) { best = cur; std::memcpy(best_words, words, sizeof(int) * (size_t)R * B * T); }
    }
  }
  stats[0] = acc; stats[1] = tried;
  *best_e2sq = best;
  return cur;
}

}  // extern "C"
