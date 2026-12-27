// SPDX-License-Identifier: Apache-2.0
// Subtree prune-and-regraft search over full binary trees on 76 leaves.
// Node cost with H = k_b m_b (m_b = subtree mass), summed over rows b:
//   sat = 0:  log2(H + floor) + lin * H     sat > 0:  H / (1 + H / sat) + lin * H     sat < 0:  (H + floor)^(-sat)
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

static inline float lg(float x) {  // log2, relative error about 1e-4 bits
  uint32_t i;
  std::memcpy(&i, &x, 4);
  int e = int(i >> 23) - 127;
  i = (i & 0x7fffff) | 0x3f800000;
  float m;
  std::memcpy(&m, &i, 4);
  float t = m - 1.0f;
  float p = t * (1.4426898f + t * (-0.7211659f + t * (0.4778983f + t * (-0.3473046f + t * (0.2425070f + t * (-0.1230389f + t * 0.0284143f))))));
  return float(e) + p;
}

static inline float ex(float x) {  // 2^x for |x| < 100, relative error about 1e-4
  int i = int(x + 128.0f) - 128;
  float t = x - float(i);
  float p = 1.0f + t * (0.6931472f + t * (0.2402265f + t * (0.0555041f + t * (0.0096181f + t * 0.0014420f))));
  uint32_t b = uint32_t(i + 127) << 23;
  float e;
  std::memcpy(&e, &b, 4);
  return p * e;
}

struct Search {
  int rows, nodes = 151;
  float lin, flo, sat;
  std::vector<float> m, red;  // node masses already multiplied by k_b
  int kid[151][2], par[151], root;
  double cost[151];

  double cst(const float* a, const float* x) const {
    float s = 0;
    double t = 0;
    for (int i = 0; i < rows; i += 128) {
      int e = i + 128 < rows ? i + 128 : rows;
      s = 0;
      if (sat < 0) {
        for (int j = i; j < e; j++) {
          float v = a[j] + (x ? x[j] : 0.f);
          v = v > 0 ? v : 0;
          s += ex(-sat * lg(v + flo));
        }
        t += 1e2 * s;
        continue;
      }
      if (sat > 0) {
        for (int j = i; j < e; j++) {
          float v = a[j] + (x ? x[j] : 0.f);
          v = v > 0 ? v : 0;
          s += v * sat / (v + sat) + lin * v;
        }
        t += 1e4 * s;
        continue;
      }
      for (int j = i; j < e; j++) {
        float v = a[j] + (x ? x[j] : 0.f);
        v = v > 0 ? v : 0;
        s += lg(v + flo) + lin * v;
      }
      t += s;
    }
    return t;
  }
  float* at(int v) { return &m[size_t(v) * rows]; }
  void fill(int v) {
    if (v < 76) return;
    fill(kid[v][0]);
    fill(kid[v][1]);
    float *a = at(kid[v][0]), *b = at(kid[v][1]), *o = at(v);
    for (int i = 0; i < rows; i++) o[i] = a[i] + b[i];
  }
  void prepare() {
    fill(root);
    std::memset(par, -1, sizeof par);
    for (int v = 76; v < nodes; v++) par[kid[v][0]] = par[kid[v][1]] = v;
    par[root] = -1;
    for (int v = 76; v < nodes; v++) cost[v] = cst(at(v), nullptr);
  }
  double total() const {
    double t = 0;
    for (int v = 76; v < nodes; v++) t += cost[v];
    return t;
  }
  // Best move for subtree x: returns change and target node.
  double best(int x, int& target) {
    int p = par[x];
    if (p < 0) return 0;
    int sib = kid[p][0] == x ? kid[p][1] : kid[p][0];
    const float* mx = at(x);
    std::vector<char> anc(nodes, 0);
    std::vector<double> cur(nodes, 0.0);
    std::vector<float> buf(size_t(12) * rows);
    std::vector<const float*> mass(nodes);
    for (int v = 0; v < nodes; v++) mass[v] = at(v), cur[v] = v >= 76 ? cost[v] : 0;
    double base = -cost[p];
    std::vector<std::vector<float>> keep;
    for (int y = par[p]; y >= 0; y = par[y]) {
      keep.emplace_back(rows);
      float* o = keep.back().data();
      const float* a = at(y);
      for (int i = 0; i < rows; i++) o[i] = a[i] - mx[i] > 0 ? a[i] - mx[i] : 0;
      mass[y] = o;
      cur[y] = cst(o, nullptr);
      base += cur[y] - cost[y];
    }
    double top = -1e-3;
    target = -1;
    std::vector<std::pair<int, double>> st{{root == p ? sib : root, 0.0}};
    while (!st.empty()) {
      auto [y, acc] = st.back();
      st.pop_back();
      double put = cst(mass[y], mx);
      if (y != sib && base + acc + put < top) top = base + acc + put, target = y;
      if (y >= 76) {
        double down = acc + put - cur[y];
        for (int c : {kid[y][0], kid[y][1]}) {
          int z = c == p ? sib : c;
          if (z != x) st.push_back({z, down});
        }
      }
    }
    return target < 0 ? 0 : top;
  }
  void move(int x, int z) {
    int p = par[x], sib = kid[p][0] == x ? kid[p][1] : kid[p][0], g = par[p];
    if (g >= 0) kid[g][kid[g][0] == p ? 0 : 1] = sib;
    else root = sib;
    par[sib] = g;
    int pz = par[z];
    kid[p][0] = z;
    kid[p][1] = x;
    if (pz < 0) root = p;
    else kid[pz][kid[pz][0] == z ? 0 : 1] = p;
    prepare();
  }
  double descend() {
    for (int it = 0; it < 2000; it++) {
      double val[151];
      int tgt[151];
#pragma omp parallel for schedule(dynamic, 2)
      for (int x = 0; x < nodes; x++) val[x] = best(x, tgt[x]);
      int b = 0;
      for (int x = 1; x < nodes; x++)
        if (val[x] < val[b]) b = x;
      if (val[b] >= -1e-2) break;
      move(b, tgt[b]);
    }
    return total();
  }
};

// mass: rows x 76, already times k_b. kids: 75 x 2 in/out (nodes 76..150), root in/out.
extern "C" __declspec(dllexport) double regraft(const float* mass, int rows, float lin, float flo, float sat, int32_t* kids, int32_t* root, int kicks, int strength, uint32_t seed) {
  Search s;
  s.rows = rows;
  s.lin = lin;
  s.flo = flo;
  s.sat = sat;
  s.m.assign(size_t(151) * rows, 0.f);
  for (int v = 0; v < 76; v++)
    for (int b = 0; b < rows; b++) s.m[size_t(v) * rows + b] = mass[size_t(b) * 76 + v];
  for (int i = 0; i < 75; i++) s.kid[76 + i][0] = kids[2 * i], s.kid[76 + i][1] = kids[2 * i + 1];
  s.root = *root;
  s.prepare();
  double best = s.descend();
  Search top = s;
  std::mt19937 rng(seed);
  for (int k = 0; k < kicks; k++) {
    s = top;
    for (int j = 0; j < strength; j++) {  // random regrafts
      int x = rng() % 151, z = rng() % 151;
      int y = z, bad = x == s.root || s.par[x] == s.root || z == s.root || s.par[x] == z || s.par[z] == s.par[x];
      for (; y >= 0; y = s.par[y]) bad |= y == x;
      if (!bad) s.move(x, z);
    }
    double v = s.descend();
    if (v < best - 1e-2) best = v, top = s;
  }
  for (int i = 0; i < 75; i++) kids[2 * i] = top.kid[76 + i][0], kids[2 * i + 1] = top.kid[76 + i][1];
  *root = top.root;
  return best;
}
