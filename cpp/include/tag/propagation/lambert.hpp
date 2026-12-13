#pragma once

#include "tag/propagation/cartesian.hpp"

namespace tag::propagation {

// Of two Lambert arcs with the same revolution count (>= 1) and direction: the one on the tighter,
// smaller orbit, or the one on the wider orbit. Ignored when the revolution count is 0.
enum class LambertBranch { short_period, long_period };

enum class LambertStatus {
  converged,
  // The iteration cap was hit before |dx| <= lambert_x_tolerance; v1 and v2 are zero, not an answer.
  did_not_converge,
};

struct LambertSolution {
  Vec3 v1; // velocity at r1, on the arc
  Vec3 v2; // velocity at r2, on the arc
  LambertStatus status;
  int iterations;
};

// The iteration on Izzo's x stops once a step changes it by at most this much.
inline constexpr double lambert_x_tolerance = 1e-13;
inline constexpr int lambert_max_iterations = 20;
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
// The iteration (Householder, third order, on Izzo's x) stops when |dx| <= lambert_x_tolerance; if
// max_iterations steps don't get there (or a step isn't finite), status is did_not_converge. Typical
// arcs take 2-4 steps; arcs much faster than escape speed (|x| > ~1e3, thousands of km/s at LEO) may
// fail, since rounding then keeps |dx| above the tolerance.
//
// Precondition (unchecked; the bindings validate): every input finite; r1, r2 nonzero and distinct;
// tof > 0; mu > 0; normal nonzero and, when r1 and r2 are collinear, not parallel to r1; revs == 0
// (multi-revolution arcs are not implemented yet).
[[nodiscard]] LambertSolution solve_lambert(const Vec3 &r1, const Vec3 &r2, double tof, const Vec3 &normal, double mu,
                                            bool retrograde = false, int revs = 0,
                                            LambertBranch branch = LambertBranch::short_period,
                                            int max_iterations = lambert_max_iterations) noexcept;

} // namespace tag::propagation
