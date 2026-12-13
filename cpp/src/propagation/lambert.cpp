// Lambert's problem after Izzo (2015), "Revisiting Lambert's problem", Celest. Mech. Dyn. Astr. 121.
//
// Everything is nondimensional in Izzo's variables: lambda (the geometry of r1 and r2, in [-1, 1]), T (the time
// of flight scaled by sqrt(2 mu / s^3)) and x (the unknown; x < 1 ellipses, x = 1 parabola, x > 1
// hyperbolas). T(x) is solved for x by Householder iterations, and the velocities follow in closed form.
#include "tag/propagation/lambert.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace tag::propagation {

namespace {

constexpr double pi = std::numbers::pi;

Vec3 scaled(const Vec3 &a, double k) noexcept { return {k * a[0], k * a[1], k * a[2]}; }

Vec3 add_scaled(const Vec3 &a, const Vec3 &b, double k) noexcept {
  return {a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]};
}

// The Lambert problem in Izzo's variables, plus what the velocity reconstruction needs.
struct IzzoVariables {
  double lambda;
  double one_minus_lambda2; // 1 - lambda^2 = c / s, kept exact rather than recomputed from lambda
  double T;                 // nondimensional time of flight
  double time_scale;        // T / tof = sqrt(2 mu / s^3)
  double r1_norm;
  double r2_norm;
  Vec3 ir1; // radial unit vectors
  Vec3 ir2;
  Vec3 it1; // transverse unit vectors, in the direction of motion
  Vec3 it2;
  double gamma; // sqrt(mu s / 2)
  double rho;   // (|r1| - |r2|) / c
  double sigma; // sqrt(1 - rho^2)
};

// The cancellation-prone quantities are taken from half-angle forms: with theta the angle between r1
// and r2 in [0, pi], cos(theta / 2) = |ir1 + ir2| / 2 and sin(theta / 2) = |ir2 - ir1| / 2, so
// lambda = sqrt(r1 r2) cos(theta / 2) / s and sigma = 2 sqrt(r1 r2) sin(theta / 2) / c stay accurate at
// 0 and 180 deg. The plane's normal comes from ir1 and the part of ir2 perpendicular to it, which keeps
// r2 in the plane to rounding even when the transfer angle is near 0 or 180 deg.
IzzoVariables izzo_variables(const Vec3 &r1, const Vec3 &r2, double tof, const Vec3 &normal, double mu,
                             bool retrograde) noexcept {
  IzzoVariables g{};
  g.r1_norm = norm(r1);
  g.r2_norm = norm(r2);
  g.ir1 = scaled(r1, 1.0 / g.r1_norm);
  g.ir2 = scaled(r2, 1.0 / g.r2_norm);
  const double c = norm(add_scaled(r2, r1, -1.0));
  const double s = 0.5 * (g.r1_norm + g.r2_norm + c);
  const Vec3 reference = retrograde ? scaled(normal, -1.0) : normal;

  const double cos_half = 0.5 * norm(add_scaled(g.ir1, g.ir2, 1.0));
  const double sin_half = 0.5 * norm(add_scaled(g.ir2, g.ir1, -1.0));
  const double lambda_abs = std::sqrt(g.r1_norm * g.r2_norm) * cos_half / s;

  const Vec3 perpendicular = add_scaled(g.ir2, g.ir1, -dot(g.ir1, g.ir2));
  Vec3 ih;
  bool below_180;
  if (norm(perpendicular) >= lambert_collinear_tolerance) {
    const Vec3 h = cross(g.ir1, perpendicular);
    ih = scaled(h, 1.0 / norm(h));
    below_180 = dot(ih, reference) >= 0.0;
    if (!below_180) {
      ih = scaled(ih, -1.0);
    }
  } else {
    const Vec3 projected = add_scaled(reference, g.ir1, -dot(reference, g.ir1));
    ih = scaled(projected, 1.0 / norm(projected));
    // 180 deg: lambda ~ 0 and its sign is immaterial. Same direction: 0 deg, a radial arc (a conic
    // returns to the same radius after 360 deg, so no other arc joins different radii).
    below_180 = true;
  }
  g.lambda = below_180 ? lambda_abs : -lambda_abs;
  g.one_minus_lambda2 = c / s;
  g.it1 = cross(ih, g.ir1);
  g.it2 = cross(ih, g.ir2);
  g.time_scale = std::sqrt(2.0 * mu / (s * s * s));
  g.T = g.time_scale * tof;
  g.gamma = std::sqrt(0.5 * mu * s);
  g.rho = (g.r1_norm - g.r2_norm) / c;
  g.sigma = 2.0 * std::sqrt(g.r1_norm * g.r2_norm) * sin_half / c;
  return g;
}

// Gauss's hypergeometric 2F1(3, 1; 5/2; z), for Battin's series near the parabola.
double hypergeometric(double z) noexcept {
  double sum = 1.0;
  double term = 1.0;
  for (int j = 0; j < 100 && std::abs(term) > 1e-17 * std::abs(sum); ++j) {
    term *= (3.0 + j) * (1.0 + j) / (2.5 + j) * z / (j + 1);
    sum += term;
  }
  return sum;
}

// T(x) for `revs` complete revolutions: Lagrange's form at a moderate distance from the parabola,
// Battin's series near it, and Lancaster's form elsewhere (Izzo's choice, which avoids each form's
// cancellation).
double time_of_flight(double x, double lambda, double one_minus_lambda2, int revs) noexcept {
  const double distance = std::abs(x - 1.0);
  const double lambda2 = lambda * lambda;
  if (distance > 0.01 && distance < 0.2) {
    const double one_minus_x2 = 1.0 - x * x; // 1 / a
    if (one_minus_x2 > 0.0) {
      const double alpha = 2.0 * std::acos(x);
      const double beta = std::copysign(2.0 * std::asin(std::sqrt(lambda2 * one_minus_x2)), lambda);
      const double a = 1.0 / one_minus_x2;
      return 0.5 * a * std::sqrt(a) * ((alpha - std::sin(alpha)) - (beta - std::sin(beta)) + 2.0 * pi * revs);
    }
    const double alpha = 2.0 * std::acosh(x);
    const double beta = std::copysign(2.0 * std::asinh(std::sqrt(-lambda2 * one_minus_x2)), lambda);
    const double minus_a = -1.0 / one_minus_x2;
    return 0.5 * minus_a * std::sqrt(minus_a) * ((beta - std::sinh(beta)) - (alpha - std::sinh(alpha)));
  }
  const double E = x * x - 1.0;
  const double z = std::sqrt(one_minus_lambda2 + lambda2 * x * x); // sqrt(1 + lambda^2 E)
  if (distance <= 0.01) {
    const double eta = z - lambda * x;
    const double s1 = 0.5 * (1.0 - lambda - x * eta);
    const double q = 4.0 / 3.0 * hypergeometric(s1);
    return 0.5 * (eta * eta * eta * q + 4.0 * lambda * eta) + revs * pi / std::pow(std::abs(E), 1.5);
  }
  // Lancaster's form. With f = y (z - lambda x), f^2 + g^2 = 1 for ellipses (cos d = g, sin d = f) and
  // g^2 - f^2 = 1 for hyperbolas, so d = atan2(f, g) rather than acos(g), which loses half the digits
  // near transfer angles of 0 and 360 deg, where g -> +-1. When lambda x > 0, z - lambda x and x - lambda z
  // cancel as lambda^2 -> 1; their rationalized forms use 1 - lambda^2 exactly.
  const double y = std::sqrt(std::abs(E));
  const double g = x * z - lambda * E;
  const bool cancels = lambda * x > 0.0;
  const double z_minus_lx = cancels ? one_minus_lambda2 / (z + lambda * x) : z - lambda * x;
  const double x_minus_lz =
      cancels ? one_minus_lambda2 * (x * x * (1.0 + lambda2) - lambda2) / (x + lambda * z) : x - lambda * z;
  const double f = y * z_minus_lx;
  const double d = E < 0.0 ? revs * pi + std::atan2(f, g) : std::log(f + g);
  return (x_minus_lz - d / y) / E;
}

struct Derivatives {
  double d1;
  double d2;
  double d3;
};

// dT/dx, d2T/dx2 and d3T/dx3 at x, given T = T(x) (Izzo's eq. 22).
Derivatives derivatives(double x, double T, double lambda, double one_minus_lambda2) noexcept {
  const double lambda2 = lambda * lambda;
  const double lambda3 = lambda2 * lambda;
  const double one_minus_x2 = 1.0 - x * x;
  const double y = std::sqrt(one_minus_lambda2 + lambda2 * x * x);
  const double y2 = y * y;
  const double y3 = y2 * y;
  const double d1 = (3.0 * T * x - 2.0 + 2.0 * lambda3 * x / y) / one_minus_x2;
  const double d2 = (3.0 * T + 5.0 * x * d1 + 2.0 * one_minus_lambda2 * lambda3 / y3) / one_minus_x2;
  const double d3 =
      (7.0 * x * d2 + 8.0 * d1 - 6.0 * one_minus_lambda2 * lambda2 * lambda3 * x / (y3 * y2)) / one_minus_x2;
  return {d1, d2, d3};
}

// Izzo's starter for zero revolutions (eq. 30), from T at x = 0 (T00) and at the parabola x = 1 (T1).
// Long arcs use the paper's (T00 / T)^(2/3) - 1, which has the right asymptote as x -> -1; pykep's
// later -(T - T00) / (T - T00 + 4) lands so close to -1 for T >> T00 (arcs of years) that the steps
// overshoot out of the domain.
double zero_revolution_guess(double T, double lambda, double one_minus_lambda2) noexcept {
  const double lambda3 = lambda * lambda * lambda;
  const double T00 = std::acos(lambda) + lambda * std::sqrt(one_minus_lambda2);
  const double T1 = 2.0 / 3.0 * (1.0 - lambda3);
  if (T >= T00) {
    return std::pow(T00 / T, 2.0 / 3.0) - 1.0;
  }
  if (T <= T1) {
    return T1 * (T1 - T) / (0.4 * (1.0 - lambda * lambda * lambda3) * T) + 1.0;
  }
  return std::pow(T / T00, std::numbers::ln2 / std::log(T1 / T00)) - 1.0;
}

// Which side of the minimum-time x an iteration must stay on: anywhere for zero revolutions, below it
// (dT/dx < 0, short_period) or above it (dT/dx > 0, long_period) otherwise.
enum class Side { any, below, above };

// Householder iterations on T(x) = T from x. Returns the number of steps taken, or -1 if the cap was
// hit (or a step went non-finite) before converging: a step of at most lambert_x_tolerance, or T(x)
// within lambert_t_tolerance of T. A step out of the domain (x <= -1; also x >= 1 when revs >= 1), or
// an iterate on the wrong side of the minimum, is replaced by one halfway to the side's domain edge and
// never counts as converged.
int householder(double T, double &x, const IzzoVariables &g, int revs, Side side, int max_iterations) noexcept {
  const double edge = side == Side::above ? 1.0 : -1.0;
  for (int iteration = 1; iteration <= max_iterations; ++iteration) {
    const double tof = time_of_flight(x, g.lambda, g.one_minus_lambda2, revs);
    const double delta = tof - T;
    if (std::abs(delta) <= lambert_t_tolerance * T) {
      return iteration;
    }
    const auto [d1, d2, d3] = derivatives(x, tof, g.lambda, g.one_minus_lambda2);
    if ((side == Side::below && !(d1 < 0.0)) || (side == Side::above && !(d1 > 0.0))) {
      x = 0.5 * (x + edge); // on the other branch's side (or d1 not finite)
      continue;
    }
    const double d1_2 = d1 * d1;
    double x_new = x - delta * (d1_2 - 0.5 * delta * d2) / (d1 * (d1_2 - delta * d2) + d3 * delta * delta / 6.0);
    // T(x) is so steep near x = -1 (long arcs) and, with revolutions, near x = 1 that a step can
    // overshoot out of the domain: go halfway to the side's boundary instead.
    const bool overshot = x_new <= -1.0 || (revs > 0 && x_new >= 1.0);
    if (overshot) {
      x_new = 0.5 * (x + edge);
    }
    if (!std::isfinite(x_new)) {
      return -1;
    }
    const double step = std::abs(x_new - x);
    x = x_new;
    if (step <= lambert_x_tolerance && !overshot) {
      return iteration;
    }
  }
  return -1;
}

struct MinimumTime {
  bool converged;
  double x;  // where dT/dx = 0
  double T;  // T(x), the minimum nondimensional time of flight for the revolution count
  double d2; // d2T/dx2 there
};

// The minimum of T(x) for revs >= 1: Halley's method on dT/dx = 0, safeguarded by bisection. dT/dx = -2
// at x = 0 and T -> infinity as x -> 1, so the minimum lies in (0, 1); T isn't convex there for lambda near
// -1 (transfer angles near 360 deg), where unguarded Halley steps from x = 0 leave the domain.
MinimumTime minimum_time(const IzzoVariables &g, int revs) noexcept {
  double lo = 0.0; // dT/dx < 0 here
  double hi = 1.0; // dT/dx > 0 here
  double x = 0.0;
  double T = time_of_flight(x, g.lambda, g.one_minus_lambda2, revs);
  for (int iteration = 0; iteration < lambert_minimum_time_max_iterations; ++iteration) {
    const auto [d1, d2, d3] = derivatives(x, T, g.lambda, g.one_minus_lambda2);
    (d1 < 0.0 ? lo : hi) = x;
    double x_new = x - d1 * d2 / (d2 * d2 - 0.5 * d1 * d3);
    if (!(x_new > lo && x_new < hi)) {
      x_new = 0.5 * (lo + hi);
    }
    const double step = std::abs(x_new - x);
    x = x_new;
    T = time_of_flight(x, g.lambda, g.one_minus_lambda2, revs);
    if (step <= lambert_x_tolerance) {
      return {true, x, T, derivatives(x, T, g.lambda, g.one_minus_lambda2).d2};
    }
  }
  return {false, x, T, 0.0};
}

} // namespace

bool lambert_collinear(const Vec3 &r1, const Vec3 &r2) noexcept {
  const Vec3 ir1 = scaled(r1, 1.0 / norm(r1));
  const Vec3 ir2 = scaled(r2, 1.0 / norm(r2));
  return norm(add_scaled(ir2, ir1, -dot(ir1, ir2))) < lambert_collinear_tolerance;
}

LambertSolution solve_lambert(const Vec3 &r1, const Vec3 &r2, double tof, const Vec3 &normal, double mu,
                              bool retrograde, int revs, LambertBranch branch, int max_iterations) noexcept {
  const IzzoVariables g = izzo_variables(r1, r2, tof, normal, mu, retrograde);
  double x;
  Side side = Side::any;
  if (revs == 0) {
    x = zero_revolution_guess(g.T, g.lambda, g.one_minus_lambda2);
  } else {
    const bool short_period = branch == LambertBranch::short_period;
    side = short_period ? Side::below : Side::above;
    const double T00 = std::acos(g.lambda) + g.lambda * std::sqrt(g.one_minus_lambda2);
    if (g.T < T00 + revs * pi) {
      // T(0) exceeds the request, so the minimum might too: find it, and start from the parabola fitted
      // there, which also stays good as T approaches the minimum and both branches merge.
      const MinimumTime minimum = minimum_time(g, revs);
      if (!minimum.converged) {
        return {{}, {}, LambertStatus::did_not_converge, lambert_minimum_time_max_iterations, 0.0};
      }
      if (g.T < minimum.T) {
        return {{}, {}, LambertStatus::tof_below_minimum, 0, minimum.T / g.time_scale};
      }
      const double offset = std::sqrt(2.0 * (g.T - minimum.T) / minimum.d2);
      x = short_period ? std::max(minimum.x - offset, 0.5 * (minimum.x - 1.0))
                       : std::min(minimum.x + offset, 0.5 * (minimum.x + 1.0));
    } else {
      // Izzo's starters for the two branches (as in pykep).
      const double k = short_period ? std::pow((revs * pi + pi) / (8.0 * g.T), 2.0 / 3.0)
                                    : std::pow(8.0 * g.T / (revs * pi), 2.0 / 3.0);
      x = (k - 1.0) / (k + 1.0);
    }
  }
  const int iterations = householder(g.T, x, g, revs, side, max_iterations);
  if (iterations < 0) {
    return {{}, {}, LambertStatus::did_not_converge, max_iterations, 0.0};
  }

  // Terminal velocities (Izzo's Algorithm 1, step 4).
  const double y = std::sqrt(g.one_minus_lambda2 + g.lambda * g.lambda * x * x);
  const double ly_minus_x = g.lambda * y - x;
  const double ly_plus_x = g.lambda * y + x;
  const double vr1 = g.gamma * (ly_minus_x - g.rho * ly_plus_x) / g.r1_norm;
  const double vr2 = -g.gamma * (ly_minus_x + g.rho * ly_plus_x) / g.r2_norm;
  const double vt = g.gamma * g.sigma * (y + g.lambda * x);
  const Vec3 v1 = add_scaled(scaled(g.ir1, vr1), g.it1, vt / g.r1_norm);
  const Vec3 v2 = add_scaled(scaled(g.ir2, vr2), g.it2, vt / g.r2_norm);
  return {v1, v2, LambertStatus::converged, iterations, 0.0};
}

} // namespace tag::propagation
