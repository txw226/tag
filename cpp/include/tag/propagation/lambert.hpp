#pragma once

#include "tag/propagation/cartesian.hpp"

namespace tag::propagation {

// Of two Lambert arcs with the same revolution count (>= 1) and direction: the one on the tighter,
// smaller orbit, or the one on the wider orbit. Ignored when the revolution count is 0.
enum class LambertBranch { short_period, long_period };

enum class LambertStatus {
  converged,
  // The iteration cap was hit before convergence; v1 and v2 are zero, not an answer.
  did_not_converge,
  // revs >= 1 and tof is below the minimum time of flight for that count (min_tof); v1 and v2 are zero.
  tof_below_minimum,
};

struct LambertSolution {
  Vec3 v1; // velocity at r1, on the arc
  Vec3 v2; // velocity at r2, on the arc
  LambertStatus status;
  int iterations;
  double min_tof; // for tof_below_minimum: the minimum time of flight for revs (units of tof); else 0
};

// The iteration on Izzo's x stops once a step changes it by at most this much, or once T(x) matches the
// time of flight to rounding (relative lambert_t_tolerance), which near the minimum time of flight of a
// multi-revolution arc (dT/dx -> 0) is reached while rounding still moves x by more than the former.
inline constexpr double lambert_x_tolerance = 1e-13;
inline constexpr double lambert_t_tolerance = 1e-14;
inline constexpr int lambert_max_iterations = 20;
// Cap on the search for the minimum time of flight of a multi-revolution arc (Halley with bisection as a
// fallback, so it gets more room; typically 3-5 steps).
inline constexpr int lambert_minimum_time_max_iterations = 60;
// Below this sine of the transfer angle, r1 and r2 count as collinear (transfer angle 0, 180 or 360
// deg): the arc's plane is then the one through r1 perpendicular to the projection of the normal.
// r2 is then off that plane by at most this fraction of |r2|, well inside the solver's accuracy.
inline constexpr double lambert_collinear_tolerance = 1e-12;

// Whether r1 and r2 are collinear in the sense above. Precondition: r1, r2 finite and nonzero.
[[nodiscard]] bool lambert_collinear(const Vec3 &r1, const Vec3 &r2) noexcept;

// Solves Lambert's problem with Izzo's algorithm (Izzo 2015, "Revisiting Lambert's problem"): the
// velocities at both ends of the two-body arc from r1 to r2 in time of flight tof, making `revs` complete
// revolutions on the given branch. Hyperbolic arcs are valid output.
//
// Direction: prograde arcs have angular momentum along `normal`, retrograde ones against it. When r1 and
// r2 are collinear (see lambert_collinear), the arc's plane contains r1 and the normal's projection
// perpendicular to it. Collinear r1 and r2 pointing the same way give a radial (rectilinear) arc, the only
// zero-revolution arc between them, since a conic returns to the same radius after 360 deg.
//
// Revolutions: for revs >= 1 there are two elliptic arcs above a minimum time of flight, which merge at
// it: `branch` picks the one on the smaller orbit (short_period; x below the x of minimum time) or the
// larger one (long_period). Only the requested arc is solved. The minimum is found (Halley on dT/dx = 0)
// only when tof is below T(x = 0), the only case where it can exceed tof; tof below it gives
// tof_below_minimum with min_tof set.
//
// The iteration (Householder, third order, on Izzo's x) stops when |dx| <= lambert_x_tolerance or the
// time-of-flight residual is within lambert_t_tolerance; if max_iterations steps don't get there (or a
// step isn't finite), status is did_not_converge. A step out of the domain (x <= -1, or x >= 1 for
// revs >= 1) or onto the other branch's side of the minimum is replaced by one halfway to the branch's
// domain edge and never counts as converged. Typical arcs take 2-4 steps; arcs much faster than escape
// speed (|x| > ~1e3, thousands of km/s at LEO) may fail, since rounding then keeps |dx| above the
// tolerance.
//
// Precondition (unchecked; the bindings validate): every input finite; r1, r2 nonzero and distinct;
// tof > 0; mu > 0; normal nonzero and, when r1 and r2 are collinear, not parallel to r1; revs >= 0, and
// for revs >= 1 r1 and r2 not collinear pointing the same way.
[[nodiscard]] LambertSolution solve_lambert(const Vec3 &r1, const Vec3 &r2, double tof, const Vec3 &normal, double mu,
                                            bool retrograde = false, int revs = 0,
                                            LambertBranch branch = LambertBranch::short_period,
                                            int max_iterations = lambert_max_iterations) noexcept;

} // namespace tag::propagation
