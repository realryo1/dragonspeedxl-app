// LoRA の合成の切り詰め（lora_mix.h）。Kotlin の LowRank.truncate / SymEigen（LoraMixer.kt）をそのまま移したもの。
// 重いのは Gram（r×r の内積）と、新しい a・b の組み立て（r 行の線形結合）で、どちらも float の NEON で計算する（内積は塊ごとに double へ足す）。
// 小さい行列（r×r。Cholesky と固有値分解）は double のまま。
#include "engine/lora_mix.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace dsxl {
namespace {

// x・y。float で 16 要素ずつ積み、1024 要素ごとに double へ足す（長いベクトルでも誤差をためない）
double Dot(const float* x, const float* y, int n) {
  double s = 0.0;
  int i = 0;
#if defined(__aarch64__)
  while (i + 16 <= n) {
    const int end = std::min(n - (n - i) % 16, i + 1024);
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, a2 = a0, a3 = a0;
    for (; i < end; i += 16) {
      a0 = vfmaq_f32(a0, vld1q_f32(x + i), vld1q_f32(y + i));
      a1 = vfmaq_f32(a1, vld1q_f32(x + i + 4), vld1q_f32(y + i + 4));
      a2 = vfmaq_f32(a2, vld1q_f32(x + i + 8), vld1q_f32(y + i + 8));
      a3 = vfmaq_f32(a3, vld1q_f32(x + i + 12), vld1q_f32(y + i + 12));
    }
    s += static_cast<double>(vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))));
  }
#endif
  for (; i < n; ++i) s += static_cast<double>(x[i]) * y[i];
  return s;
}

// y += c * x
void Axpy(float c, const float* x, float* y, int n) {
  int i = 0;
#if defined(__aarch64__)
  const float32x4_t cv = vdupq_n_f32(c);
  for (; i + 8 <= n; i += 8) {
    vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), cv, vld1q_f32(x + i)));
    vst1q_f32(y + i + 4, vfmaq_f32(vld1q_f32(y + i + 4), cv, vld1q_f32(x + i + 4)));
  }
#endif
  for (; i < n; ++i) y[i] += c * x[i];
}

std::vector<double> Gram(const float* v, int r, int n) {
  std::vector<double> g(static_cast<size_t>(r) * r);
  for (int p = 0; p < r; ++p)
    for (int q = 0; q <= p; ++q) {
      const double s = Dot(v + static_cast<size_t>(p) * n, v + static_cast<size_t>(q) * n, n);
      g[p * r + q] = s;
      g[q * r + p] = s;
    }
  return g;
}

// 実対称行列の固有値分解（Householder の三重対角化 + 陰的 QL）。a は n×n（行優先）で、終わると列 i が固有値 d[i] の固有ベクトル
void Tred2(std::vector<double>& a, int n, std::vector<double>& d, std::vector<double>& e) {
  auto A = [&](int i, int j) -> double& { return a[static_cast<size_t>(i) * n + j]; };
  for (int i = n - 1; i >= 1; --i) {
    const int l = i - 1;
    double h = 0.0;
    if (l > 0) {
      double scale = 0.0;
      for (int k = 0; k <= l; ++k) scale += std::fabs(A(i, k));
      if (scale == 0.0) {
        e[i] = A(i, l);
      } else {
        for (int k = 0; k <= l; ++k) { A(i, k) /= scale; h += A(i, k) * A(i, k); }
        double f = A(i, l);
        double g = f >= 0.0 ? -std::sqrt(h) : std::sqrt(h);
        e[i] = scale * g;
        h -= f * g;
        A(i, l) = f - g;
        f = 0.0;
        for (int j = 0; j <= l; ++j) {
          A(j, i) = A(i, j) / h;
          g = 0.0;
          for (int k = 0; k <= j; ++k) g += A(j, k) * A(i, k);
          for (int k = j + 1; k <= l; ++k) g += A(k, j) * A(i, k);
          e[j] = g / h;
          f += e[j] * A(i, j);
        }
        const double hh = f / (h + h);
        for (int j = 0; j <= l; ++j) {
          f = A(i, j);
          g = e[j] - hh * f;
          e[j] = g;
          for (int k = 0; k <= j; ++k) A(j, k) -= (f * e[k] + g * A(i, k));
        }
      }
    } else {
      e[i] = A(i, l);
    }
    d[i] = h;
  }
  d[0] = 0.0;
  e[0] = 0.0;
  for (int i = 0; i < n; ++i) {
    const int l = i - 1;
    if (d[i] != 0.0) {
      for (int j = 0; j <= l; ++j) {
        double g = 0.0;
        for (int k = 0; k <= l; ++k) g += A(i, k) * A(k, j);
        for (int k = 0; k <= l; ++k) A(k, j) -= g * A(k, i);
      }
    }
    d[i] = A(i, i);
    A(i, i) = 1.0;
    for (int j = 0; j <= l; ++j) { A(j, i) = 0.0; A(i, j) = 0.0; }
  }
}

bool Tqli(std::vector<double>& d, std::vector<double>& e, std::vector<double>& z, int n) {
  auto Z = [&](int i, int j) -> double& { return z[static_cast<size_t>(i) * n + j]; };
  for (int i = 1; i < n; ++i) e[i - 1] = e[i];
  if (n > 0) e[n - 1] = 0.0;
  for (int l = 0; l < n; ++l) {
    int iter = 0;
    int m;
    do {
      for (m = l; m < n - 1; ++m) {
        const double dd = std::fabs(d[m]) + std::fabs(d[m + 1]);
        if (std::fabs(e[m]) <= 1e-15 * dd) break;
      }
      if (m != l) {
        if (iter++ >= 60) return false;   // 収束しない
        double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
        double r = std::hypot(g, 1.0);
        g = d[m] - d[l] + e[l] / (g + (g >= 0 ? std::fabs(r) : -std::fabs(r)));
        double s = 1.0, c = 1.0, p = 0.0;
        int i = m - 1;
        bool early = false;
        for (; i >= l; --i) {
          double f = s * e[i];
          const double b = c * e[i];
          r = std::hypot(f, g);
          e[i + 1] = r;
          if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; early = true; break; }
          s = f / r;
          c = g / r;
          g = d[i + 1] - p;
          r = (d[i] - g) * s + 2.0 * c * b;
          p = s * r;
          d[i + 1] = g + p;
          g = c * r - b;
          for (int k = 0; k < n; ++k) {
            f = Z(k, i + 1);
            Z(k, i + 1) = s * Z(k, i) + c * f;
            Z(k, i) = c * Z(k, i) - s * f;
          }
        }
        if (early) continue;
        d[l] -= p;
        e[l] = g;
        e[m] = 0.0;
      }
    } while (m != l);
  }
  return true;
}

}  // namespace

int LowRankTruncate(const float* a, const float* b, int r, int in_c, int out_c, int k, float* out_a, float* out_b) {
  if (r <= 0 || k <= 0) return 0;
  const std::vector<double> ga = Gram(a, r, in_c);
  const std::vector<double> gb = Gram(b, r, out_c);
  // Cholesky（上三角 R。Ga = Rᵀ R）。残りが小さい行は落とす（ほかの行の組み合わせ）
  double max_diag = 0.0;
  for (int i = 0; i < r; ++i) max_diag = std::max(max_diag, ga[i * r + i]);
  const double tol = 1e-10 * max_diag;
  std::vector<double> rr(static_cast<size_t>(r) * r, 0.0);
  std::vector<int> kept;
  for (int j = 0; j < r; ++j) {
    double s = ga[j * r + j];
    for (int i : kept) s -= rr[i * r + j] * rr[i * r + j];
    if (s <= tol) continue;
    const double dj = std::sqrt(s);
    rr[j * r + j] = dj;
    for (int l = j + 1; l < r; ++l) {
      double v = ga[j * r + l];
      for (int i : kept) v -= rr[i * r + j] * rr[i * r + l];
      rr[j * r + l] = v / dj;
    }
    kept.push_back(j);
  }
  const int m = static_cast<int>(kept.size());
  if (m == 0) return 0;
  auto RK = [&](int p, int q) { return rr[static_cast<size_t>(kept[p]) * r + q]; };   // m × r
  // S = Rk Gb Rkᵀ（m × m）
  std::vector<double> tm(static_cast<size_t>(m) * r);
  for (int p = 0; p < m; ++p)
    for (int q = 0; q < r; ++q) {
      double s = 0.0;
      for (int l = 0; l < r; ++l) s += RK(p, l) * gb[l * r + q];
      tm[p * r + q] = s;
    }
  std::vector<double> sm(static_cast<size_t>(m) * m);
  for (int p = 0; p < m; ++p)
    for (int q = 0; q < m; ++q) {
      double s = 0.0;
      for (int l = 0; l < r; ++l) s += tm[p * r + l] * RK(q, l);
      sm[p * m + q] = s;
    }
  for (int p = 0; p < m; ++p)
    for (int q = 0; q < p; ++q) {
      const double v = 0.5 * (sm[p * m + q] + sm[q * m + p]);
      sm[p * m + q] = v;
      sm[q * m + p] = v;
    }
  std::vector<double> d(m), e(m);
  Tred2(sm, m, d, e);
  if (!Tqli(d, e, sm, m)) return -1;
  std::vector<int> order(m);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return d[x] > d[y]; });
  auto VEC = [&](int i, int kk) { return sm[static_cast<size_t>(kk) * m + order[i]]; };   // i 番目（大きい順）の固有ベクトルの kk 成分
  const double top = std::max(d[order[0]], 1e-300);
  int kk = 0;
  while (kk < std::min(k, m) && d[order[kk]] > 1e-14 * top) ++kk;

  std::vector<double> x(m), z(r);
  for (int l = 0; l < kk; ++l) {
    // a の新しい行: X = Rk_KK⁻¹ y（上三角の後退代入）、行 = Σ_j X[j] · a[kept[j]]
    for (int p = m - 1; p >= 0; --p) {
      double s = VEC(l, p);
      for (int q = p + 1; q < m; ++q) s -= RK(p, kept[q]) * x[q];
      x[p] = s / RK(p, kept[p]);
    }
    float* row = out_a + static_cast<size_t>(l) * in_c;
    std::fill(row, row + in_c, 0.f);
    for (int j = 0; j < m; ++j)
      if (x[j] != 0.0) Axpy(static_cast<float>(x[j]), a + static_cast<size_t>(kept[j]) * in_c, row, in_c);
    // b の新しい列: B Rkᵀ y。係数 z = Rkᵀ y（長さ r）
    float* col = out_b + static_cast<size_t>(l) * out_c;
    std::fill(col, col + out_c, 0.f);
    for (int q = 0; q < r; ++q) {
      double s = 0.0;
      for (int p = 0; p < m; ++p) s += RK(p, q) * VEC(l, p);
      z[q] = s;
      if (s != 0.0) Axpy(static_cast<float>(s), b + static_cast<size_t>(q) * out_c, col, out_c);
    }
    // 数値の誤差で単位ノルムからずれた分は b へ移す（積は変わらない）
    const double nrm = std::sqrt(Dot(row, row, in_c));
    if (nrm > 0) {
      const float inv = static_cast<float>(1.0 / nrm), mul = static_cast<float>(nrm);
      for (int i = 0; i < in_c; ++i) row[i] *= inv;
      for (int o = 0; o < out_c; ++o) col[o] *= mul;
    }
  }
  return kk;
}

}  // namespace dsxl
