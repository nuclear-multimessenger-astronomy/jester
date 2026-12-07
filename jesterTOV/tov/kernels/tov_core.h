// The GR TOV equations with tides for one star, as jesterTOV.tov.gr.GRTOVSolver.solve computes them.
//
// The integration follows diffrax's Dopri5 with a PIDController(rtol, atol) at its default coefficients (an
// I-controller), so that the steps are those of the JAX solver: the Dormand-Prince tableau with first-same-as-last,
// the error scaled by atol + rtol max(|y0|, |y1|) and reduced by its RMS over the four states, a step factor of
// 0.9 err^(-1/5) clipped to [1, 10] after an accepted step and to [0.2, 0.9] after a rejected one, and diffrax's rule
// at the end of the interval. The state is integrated in the enthalpy h from h0 down to 0.
//
// The same code is compiled for the CPU (tov_cpu.cc) and, with nvcc, for the GPU (tov_gpu.cu).
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define JTOV_HD __host__ __device__ __forceinline__
#else
#define JTOV_HD inline
#endif

namespace jtov {

#if !defined(__CUDA_ARCH__)
using std::isfinite;
using std::isnan;
#endif

constexpr int kMaxSteps = 4096;   // diffeqsolve's default max_steps: attempted steps, accepted or not

// A view of the tables of one EOS: log h, log e, log p (for the log-log interpolations), h and d log e / d log p.
template <typename T>
struct Table {
  const T* log_h;
  const T* log_e;
  const T* log_p;
  const T* h;
  const T* dloge_dlogp;
  int n;
};

// The number of nodes xs[i] <= x (numpy's searchsorted with side="right"), by a binary search without branches on
// the data: the steps are powers of two, so the search takes the same path length for every x.
template <typename T>
JTOV_HD int count_le(const T* xs, int n, T x) {
  int lo = 0;
  int step = 1;
  while (step * 2 <= n) step *= 2;
  for (; step > 0; step >>= 1) {
    const int cand = lo + step;
    const bool take = (cand <= n) && (xs[cand <= n ? cand - 1 : 0] <= x);
    lo = take ? cand : lo;
  }
  return lo;
}

// jnp.interp(x, xp, fp) with the interval i of x given: i is clip(count_le(xp, x), 1, n - 1).
template <typename T>
JTOV_HD T interp_at(int i, T x, const T* xp, const T* fp, int n) {
  const T dx = xp[i] - xp[i - 1];
  // jnp.interp's guard against a zero interval: np.spacing(np.finfo(dtype).eps)
  const T eps = sizeof(T) == 8 ? T(4.930380657631324e-32) : T(1.4210854715202004e-14);
  T f = (dx < T(0) ? -dx : dx) <= eps ? fp[i - 1] : fp[i - 1] + ((x - xp[i - 1]) / dx) * (fp[i] - fp[i - 1]);
  f = x < xp[0] ? fp[0] : f;
  f = x > xp[n - 1] ? fp[n - 1] : f;
  return f;
}

template <typename T>
JTOV_HD int interval(const T* xp, int n, T x) {
  int i = count_le(xp, n, x);
  i = i < 1 ? 1 : i;
  return i > n - 1 ? n - 1 : i;
}

// jnp.interp(x, xp, fp)
template <typename T>
JTOV_HD T interp(T x, const T* xp, const T* fp, int n) {
  return interp_at(interval(xp, n, x), x, xp, fp, n);
}

template <typename T>
JTOV_HD void rhs(T h, const T y[4], const Table<T>& t, T out[4]) {
  const T pi = T(3.14159265358979323846);
  const T h_safe = h > t.h[0] ? h : t.h[0];
  const T log_h = log(h_safe);
  const int i = interval(t.log_h, t.n, log_h);   // the same interval of h as of log h
  const T e = exp(interp_at(i, log_h, t.log_h, t.log_e, t.n));
  const T p = exp(interp_at(i, log_h, t.log_h, t.log_p, t.n));
  const T dedp = e / p * interp_at(i, h_safe, t.h, t.dloge_dlogp, t.n);

  const T r = y[0], m = y[1], H = y[2], b = y[3];
  const T A = T(1) / (T(1) - T(2) * m / r);
  const T C1 = T(2) / r + A * (T(2) * m / (r * r) + T(4) * pi * r * (p - e));
  const T q = T(2) * (m + T(4) * pi * r * r * r * p) / (r * (r - T(2) * m));
  const T C0 = A * (T(-6) / (r * r) + T(4) * pi * (e + p) * dedp + T(4) * pi * (T(5) * e + T(9) * p)) - q * q;
  const T drdh = -r * (r - T(2) * m) / (m + T(4) * pi * r * r * r * p);
  out[0] = drdh;
  out[1] = T(4) * pi * r * r * e * drdh;
  out[2] = b * drdh;
  out[3] = -(C0 * H + C1 * b) * drdh;
}

template <typename T>
JTOV_HD T calc_k2(T R, T M, T H, T b) {
  const T y = R * b / H;
  const T C = M / R;
  const T C2 = C * C, C3 = C2 * C, C4 = C3 * C, C5 = C4 * C;
  const T one2C = T(1) - T(2) * C;
  const T common = T(2) * C * (y - T(1)) - y + T(2);
  const T num = T(1.6) * one2C * one2C * C5 * common;
  T den = T(2) * C *
          (T(4) * (y + T(1)) * C4 + (T(6) * y - T(4)) * C3 + (T(26) - T(22) * y) * C2 + T(3) * (T(5) * y - T(8)) * C -
           T(3) * y + T(6));
  den -= T(3) * one2C * one2C * common * log(T(1) / one2C);
  return num / den;
}

// One star of central pressure pc: the integration of GRTOVSolver.solve. Returns M and R in geometric units and
// k2; where the integration does not reach the surface within kMaxSteps (or the inputs are not finite), M and R
// are inf and k2 NaN, as diffrax with throw=False leaves them.
template <typename T>
JTOV_HD void solve_star(T pc, const Table<T>& t, T rtol, T atol, T* M_out, T* R_out, T* k2_out, int* steps_out) {
  const T pi = T(3.14159265358979323846);
  const T inf = T(INFINITY);
  // Dormand-Prince 5(4), as diffrax's _dopri5_tableau
  const T c2 = T(1) / 5, c3 = T(3) / 10, c4 = T(4) / 5, c5 = T(8) / 9;
  const T a21 = T(1) / 5;
  const T a31 = T(3) / 40, a32 = T(9) / 40;
  const T a41 = T(44) / 45, a42 = T(-56) / 15, a43 = T(32) / 9;
  const T a51 = T(19372) / 6561, a52 = T(-25360) / 2187, a53 = T(64448) / 6561, a54 = T(-212) / 729;
  const T a61 = T(9017) / 3168, a62 = T(-355) / 33, a63 = T(46732) / 5247, a64 = T(49) / 176,
          a65 = T(-5103) / 18656;
  const T b1 = T(35) / 384, b3 = T(500) / 1113, b4 = T(125) / 192, b5 = T(-2187) / 6784, b6 = T(11) / 84;
  const T e1 = T(35) / 384 - T(1951) / 21600, e3 = T(500) / 1113 - T(22642) / 50085,
          e4 = T(125) / 192 - T(451) / 720, e5 = T(-2187) / 6784 - T(-12231) / 42400,
          e6 = T(11) / 84 - T(649) / 6300, e7 = T(-1) / 60;

  // central values and the series expansion near the centre
  const T log_pc = log(pc);
  const T hc = exp(interp(log_pc, t.log_p, t.log_h, t.n));
  const T ec = exp(interp(log(hc), t.log_h, t.log_e, t.n));
  const T dedp_c = ec / pc * interp(hc, t.h, t.dloge_dlogp, t.n);
  const T dhdp_c = T(1) / (ec + pc);
  const T dedh_c = dedp_c / dhdp_c;
  const T dh = T(-1e-3) * hc;
  const T h0 = hc + dh;
  T r0 = sqrt(T(3) * (-dh) / T(2) / pi / (ec + T(3) * pc));
  r0 *= T(1) - T(0.25) * (ec - T(3) * pc - T(0.6) * dedh_c) * (-dh) / (ec + T(3) * pc);
  T m0 = T(4) * pi * ec * r0 * r0 * r0 / T(3);
  m0 *= T(1) - T(0.6) * dedh_c * (-dh) / ec;

  T y[4] = {r0, m0, r0 * r0, T(2) * r0};
  bool finite = isfinite(h0) && isfinite(r0) && isfinite(m0) && h0 > T(0);
  if (!finite) {
    *M_out = inf;
    *R_out = inf;
    *k2_out = T(NAN);
    *steps_out = 0;
    return;
  }

  // diffrax integrates in tau = -h, from -h0 up to 0, with dy/dtau = -f(h). A step dtau > 0 is dh = -dtau.
  T tau = -h0;
  T tau_next = tau + (-dh);
  if (tau_next > T(0)) tau_next = T(0);
  T k1[4];
  rhs(h0, y, t, k1);
  int steps = 0;
  bool done = false;
  while (steps < kMaxSteps) {
    const T dt = tau_next - tau;   // > 0
    const T s = -dt;               // the step in h
    const T h = -tau;
    T yt[4], k2[4], k3[4], k4[4], k5[4], k6[4], k7[4], y1[4];
    for (int j = 0; j < 4; ++j) yt[j] = y[j] + s * (a21 * k1[j]);
    rhs(h + s * c2, yt, t, k2);
    for (int j = 0; j < 4; ++j) yt[j] = y[j] + s * (a31 * k1[j] + a32 * k2[j]);
    rhs(h + s * c3, yt, t, k3);
    for (int j = 0; j < 4; ++j) yt[j] = y[j] + s * (a41 * k1[j] + a42 * k2[j] + a43 * k3[j]);
    rhs(h + s * c4, yt, t, k4);
    for (int j = 0; j < 4; ++j) yt[j] = y[j] + s * (a51 * k1[j] + a52 * k2[j] + a53 * k3[j] + a54 * k4[j]);
    rhs(h + s * c5, yt, t, k5);
    for (int j = 0; j < 4; ++j)
      yt[j] = y[j] + s * (a61 * k1[j] + a62 * k2[j] + a63 * k3[j] + a64 * k4[j] + a65 * k5[j]);
    rhs(h + s, yt, t, k6);
    for (int j = 0; j < 4; ++j)
      y1[j] = y[j] + s * (b1 * k1[j] + b3 * k3[j] + b4 * k4[j] + b5 * k5[j] + b6 * k6[j]);
    rhs(h + s, y1, t, k7);

    // the error, scaled as diffrax's PIDController does, with a NaN error counting as infinite
    bool y1_nan = false;
    for (int j = 0; j < 4; ++j) y1_nan |= isnan(y1[j]);
    T sum = T(0);
    for (int j = 0; j < 4; ++j) {
      T err = s * (e1 * k1[j] + e3 * k3[j] + e4 * k4[j] + e5 * k5[j] + e6 * k6[j] + e7 * k7[j]);
      err = isnan(err) ? inf : err;
      const T y1j = y1_nan ? y[j] : y1[j];
      const T ay0 = fabs(y[j]), ay1 = fabs(y1j);
      const T scaled = err / (atol + (ay0 > ay1 ? ay0 : ay1) * rtol);
      sum += scaled * scaled;
    }
    const T scaled_error = sqrt(sum / T(4));
    const bool keep = scaled_error < T(1);
    T factor = T(0.9) * pow(T(1) / scaled_error, T(0.2));
    const T fmin = keep ? T(1) : T(0.2);
    const T fmax = keep ? T(10) : T(0.9);
    factor = isnan(factor) ? fmin : factor;
    factor = factor < fmin ? fmin : (factor > fmax ? fmax : factor);
    const T dt_new = dt * factor;
    ++steps;

    if (keep) {
      for (int j = 0; j < 4; ++j) {
        y[j] = y1[j];
        k1[j] = k7[j];
      }
      if (tau_next >= T(0)) {
        done = true;
        break;
      }
      tau = tau_next;
    }
    T next = tau + dt_new;
    if (next > T(0)) next = keep ? T(0) : tau + T(0.5) * (T(0) - tau);
    tau_next = next;
  }

  *steps_out = steps;
  if (!done) {
    *M_out = inf;
    *R_out = inf;
    *k2_out = T(NAN);
    return;
  }
  *R_out = y[0];
  *M_out = y[1];
  *k2_out = calc_k2(y[0], y[1], y[2], y[3]);
}

}  // namespace jtov
