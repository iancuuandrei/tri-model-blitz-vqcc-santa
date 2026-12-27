// SPDX-License-Identifier: Apache-2.0
// Row kernels for the ordered Givens tree and packed symmetric projectors.
// Packed order is the row-major lower triangle; off-diagonals carry sqrt(2).
#include <cmath>
#include <cstdint>
#include <vector>

static const double S2 = std::sqrt(2.0);

template <class T>
static void frames(const T* th, const int32_t* e, int64_t rows, int n, T* u, T* t) {
#pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < rows; b++) {
    const T* a = th + b * (n - 1);
    T* x = u + b * n;
    T* f = t ? t + b * (n - 1) * n : nullptr;
    for (int i = 0; i < n; i++) x[i] = 0;
    if (f) for (int64_t i = 0; i < int64_t(n - 1) * n; i++) f[i] = 0;
    x[0] = 1;
    for (int k = 0; k < n - 1; k++) {
      int p = e[2 * k], q = e[2 * k + 1];
      T c = std::cos(a[k]), s = std::sin(a[k]), v = x[p];
      x[p] = c * v;
      x[q] = s * v;
      if (f) {
        for (int j = 0; j < k; j++) {
          T* g = f + j * n;
          T h = g[p];
          g[p] = c * h;
          g[q] = s * h;
        }
        f[k * n + p] = -s * v;
        f[k * n + q] = c * v;
      }
    }
  }
}

// out[b] = pack(u u^T)
template <class T>
static void project(const T* u, int64_t rows, int n, T* out) {
  const T r2 = T(S2);
  const int64_t d = int64_t(n) * (n + 1) / 2;
#pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < rows; b++) {
    const T* x = u + b * n;
    T* o = out + b * d;
    for (int i = 0; i < n; i++) {
      T s = r2 * x[i];
      for (int j = 0; j < i; j++) o[j] = s * x[j];
      o[i] = x[i] * x[i];
      o += i + 1;
    }
  }
}

// out[b] = pack(v u^T + u v^T)
template <class T>
static void dproject(const T* u, const T* v, int64_t rows, int n, T* out) {
  const T r2 = T(S2);
  const int64_t d = int64_t(n) * (n + 1) / 2;
#pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < rows; b++) {
    const T *x = u + b * n, *y = v + b * n;
    T* o = out + b * d;
    for (int i = 0; i < n; i++) {
      T s = r2 * x[i], t = r2 * y[i];
      for (int j = 0; j < i; j++) o[j] = s * y[j] + t * x[j];
      o[i] = 2 * x[i] * y[i];
      o += i + 1;
    }
  }
}

// g[b] = d<z_b, pack(u u^T)>/du = 2 * unpack(z_b) u_b
template <class T>
static void pull(const T* u, const T* z, int64_t rows, int n, T* g) {
  const T r2 = T(S2);
  const int64_t d = int64_t(n) * (n + 1) / 2;
#pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < rows; b++) {
    const T *x = u + b * n, *o = z + b * d;
    T* h = g + b * n;
    for (int i = 0; i < n; i++) h[i] = 0;
    for (int i = 0; i < n; i++) {
      T s = r2 * x[i], acc = 0;
      for (int j = 0; j < i; j++) {
        acc += o[j] * x[j];
        h[j] += o[j] * s;
      }
      h[i] += r2 * acc + 2 * o[i] * x[i];
      o += i + 1;
    }
  }
}

template <class T>
static void tangent(const T* t, const T* d, int64_t rows, int n, T* v) {
#pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < rows; b++) {
    T* o = v + b * n;
    for (int i = 0; i < n; i++) o[i] = 0;
    for (int k = 0; k < n - 1; k++) {
      const T* f = t + (b * (n - 1) + k) * n;
      T s = d[b * (n - 1) + k];
      for (int i = 0; i < n; i++) o[i] += s * f[i];
    }
  }
}

template <class T>
static void cotangent(const T* t, const T* g, int64_t rows, int n, T* d) {
#pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < rows; b++)
    for (int k = 0; k < n - 1; k++) {
      const T *f = t + (b * (n - 1) + k) * n, *x = g + b * n;
      T s = 0;
      for (int i = 0; i < n; i++) s += f[i] * x[i];
      d[b * (n - 1) + k] = s;
    }
}

#define EXPORT extern "C" __declspec(dllexport) void
#define BOTH(T, X)                                                                                            \
  EXPORT frames_##X(const T* th, const int32_t* e, int64_t r, int n, T* u, T* t) { frames(th, e, r, n, u, t); } \
  EXPORT project_##X(const T* u, int64_t r, int n, T* o) { project(u, r, n, o); }                              \
  EXPORT dproject_##X(const T* u, const T* v, int64_t r, int n, T* o) { dproject(u, v, r, n, o); }             \
  EXPORT pull_##X(const T* u, const T* z, int64_t r, int n, T* g) { pull(u, z, r, n, g); }                     \
  EXPORT tangent_##X(const T* t, const T* d, int64_t r, int n, T* v) { tangent(t, d, r, n, v); }               \
  EXPORT cotangent_##X(const T* t, const T* g, int64_t r, int n, T* d) { cotangent(t, g, r, n, d); }
BOTH(float, f4)
BOTH(double, f8)
