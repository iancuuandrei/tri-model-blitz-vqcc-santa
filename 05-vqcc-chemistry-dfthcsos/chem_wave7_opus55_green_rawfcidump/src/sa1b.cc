// Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
// SPDX-License-Identifier: Apache-2.0
//
// Simulated annealing on the one-body words with exact error_1^2 deltas.
//   H = sum_j lam_j v_j v_j^T - h1'   (lam_j = matched eigenvalue, fixed during a run)
//   single move (j,t,m):  d = 2 lam (v'Hv' - vHv) + 2 lam^2 (1 - (v.v')^2)
//   pair move (j,k):      d = d_j + d_k + 2 lam_j lam_k [(vj'.vk')^2 - (vj'.vk)^2 - (vj.vk')^2 + (vj.vk)^2]
// Rows are decoded with the closed-form Givens product (fidx: N x L into [cos T, sin T, 1]).
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>

extern "C" {

static int gN, gT, gL, gQ;
static const int* gF;

static void decode_row(const int* words, double* v, double hstep) {
  std::vector<double> cs(2 * gT + 1);
  for (int t = 0; t < gT; ++t) { double x = hstep * words[t]; cs[t] = std::cos(x); cs[gT + t] = std::sin(x); }
  cs[2 * gT] = 1.0;
  for (int k = 0; k < gN; ++k) {
    double p = 1.0;
    for (int l = 0; l < gL; ++l) p *= cs[gF[k * gL + l]];
    v[k] = p;
  }
}

static double quad(const double* H, const double* a, int n) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) {
    const double* Hi = H + (size_t)i * n;
    double r = 0.0;
    for (int j = 0; j < n; ++j) r += Hi[j] * a[j];
    s += a[i] * r;
  }
  return s;
}

static double dot(const double* a, const double* b, int n) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

static void apply_row(double* H, const double* vo, const double* vn, double lam, int n) {
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) H[(size_t)i * n + j] += lam * (vn[i] * vn[j] - vo[i] * vo[j]);
}

// words (N x T) in/out, H (N x N) in/out, lam (N), cluster id per row (N),
// returns final e1^2; best words written to best_words.
double sa_onebody(int N, int T, int L, int brot, const int* fidx, int* words, int* best_words, double* H,
                  const double* lam, const int* cluster, long long nsteps, double T0, double T1,
                  double pair_frac, int max_step, unsigned long long seed, double e1sq0) {
  gN = N; gT = T; gL = L; gQ = 1 << (brot - 1); gF = fidx;
  const double hstep = M_PI / gQ;
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  std::vector<double> V((size_t)N * N), vn(N), vn2(N);
  for (int j = 0; j < N; ++j) decode_row(words + (size_t)j * T, &V[(size_t)j * N], hstep);
  std::vector<std::vector<int>> members;
  int ncl = 0;
  for (int j = 0; j < N; ++j) ncl = std::max(ncl, cluster[j] + 1);
  members.resize(ncl);
  for (int j = 0; j < N; ++j) members[cluster[j]].push_back(j);
  double cur = e1sq0, best = e1sq0;
  std::memcpy(best_words, words, sizeof(int) * N * T);
  std::vector<int> tmpw(T);
  for (long long s = 0; s < nsteps; ++s) {
    double frac = (double)s / (double)nsteps;
    double temp = T0 * std::pow(T1 / T0, frac);
    bool pair = U(rng) < pair_frac;
    int j = (int)(U(rng) * N) % N;
    if (lam[j] == 0.0) continue;
    if (!pair) {
      int t = (int)(U(rng) * T) % T;
      int step = 1 + (int)(U(rng) * max_step) % max_step;
      if (U(rng) < 0.5) step = -step;
      int* wj = words + (size_t)j * T;
      int old = wj[t];
      wj[t] = ((old + step) % (2 * gQ) + 2 * gQ) % (2 * gQ);
      decode_row(wj, vn.data(), hstep);
      const double* vo = &V[(size_t)j * N];
      double d = 2.0 * lam[j] * (quad(H, vn.data(), N) - quad(H, vo, N));
      double c = dot(vo, vn.data(), N);
      d += 2.0 * lam[j] * lam[j] * (1.0 - c * c);
      if (d < 0.0 || U(rng) < std::exp(-d / temp)) {
        apply_row(H, vo, vn.data(), lam[j], N);
        std::memcpy(&V[(size_t)j * N], vn.data(), sizeof(double) * N);
        cur += d;
        if (cur < best) { best = cur; std::memcpy(best_words, words, sizeof(int) * N * T); }
      } else {
        wj[t] = old;
      }
    } else {
      const auto& mem = members[cluster[j]];
      if (mem.size() < 2) continue;
      int k = mem[(size_t)(U(rng) * mem.size()) % mem.size()];
      if (k == j || lam[k] == 0.0) continue;
      int t1 = (int)(U(rng) * T) % T, t2 = (int)(U(rng) * T) % T;
      int s1 = (U(rng) < 0.5 ? -1 : 1) * (1 + (int)(U(rng) * max_step) % max_step);
      int s2 = (U(rng) < 0.5 ? -1 : 1) * (1 + (int)(U(rng) * max_step) % max_step);
      int* wj = words + (size_t)j * T;
      int* wk = words + (size_t)k * T;
      int oj = wj[t1], ok = wk[t2];
      wj[t1] = ((oj + s1) % (2 * gQ) + 2 * gQ) % (2 * gQ);
      wk[t2] = ((ok + s2) % (2 * gQ) + 2 * gQ) % (2 * gQ);
      decode_row(wj, vn.data(), hstep);
      decode_row(wk, vn2.data(), hstep);
      const double* vj = &V[(size_t)j * N];
      const double* vk = &V[(size_t)k * N];
      double dj = 2.0 * lam[j] * (quad(H, vn.data(), N) - quad(H, vj, N));
      double cj = dot(vj, vn.data(), N);
      dj += 2.0 * lam[j] * lam[j] * (1.0 - cj * cj);
      double dk = 2.0 * lam[k] * (quad(H, vn2.data(), N) - quad(H, vk, N));
      double ck = dot(vk, vn2.data(), N);
      dk += 2.0 * lam[k] * lam[k] * (1.0 - ck * ck);
      double a1 = dot(vn.data(), vn2.data(), N), a2 = dot(vn.data(), vk, N), a3 = dot(vj, vn2.data(), N), a4 = dot(vj, vk, N);
      double d = dj + dk + 2.0 * lam[j] * lam[k] * (a1 * a1 - a2 * a2 - a3 * a3 + a4 * a4);
      if (d < 0.0 || U(rng) < std::exp(-d / temp)) {
        apply_row(H, vj, vn.data(), lam[j], N);
        apply_row(H, vk, vn2.data(), lam[k], N);
        std::memcpy(&V[(size_t)j * N], vn.data(), sizeof(double) * N);
        std::memcpy(&V[(size_t)k * N], vn2.data(), sizeof(double) * N);
        cur += d;
        if (cur < best) { best = cur; std::memcpy(best_words, words, sizeof(int) * N * T); }
      } else {
        wj[t1] = oj; wk[t2] = ok;
      }
    }
  }
  return best;
}

}  // extern "C"
