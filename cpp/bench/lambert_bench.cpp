#include <cstddef>
#include <random>
#include <vector>

#include <nanobench.h>

#include "tag/propagation/lambert.hpp"

namespace {

namespace tp = tag::propagation;

struct Case {
  const char *name;
  tp::Vec3 r1;
  tp::Vec3 r2;
  double tof;    // the middle of the times of flight drawn
  double spread; // times of flight are drawn within +-spread of tof, relative
  int revs = 0;
  tp::LambertBranch branch = tp::LambertBranch::short_period;
};
constexpr tp::Vec3 leo1{7000.0, 0.0, 0.0};
constexpr tp::Vec3 leo2{0.0, 7100.0, 500.0}; // 90 deg on: minimum times 6692 s (1 rev), 25468 s (5), 48767 s (10)
constexpr auto short_period = tp::LambertBranch::short_period;
constexpr auto long_period = tp::LambertBranch::long_period;
const Case cases[] = {
    {"zero rev LEO 90 deg", leo1, leo2, 1500.0, 0.2},
    {"zero rev LEO 250 deg", leo1, {-2428.343, -6671.818, -300.0}, 4000.0, 0.2},
    {"zero rev GTO 175 deg", {6678.0, 0.0, 0.0}, {-42003.553, 3674.835, 100.0}, 18000.0, 0.2},
    {"zero rev hyperbolic", leo1, {0.0, 7000.0, 0.0}, 300.0, 0.2},
    {"zero rev proximity", leo1, {6999.9, 1.0, 0.2}, 100.0, 0.2},
    // Multi-revolution, LEO 90 deg: the times of flight stay above the minimum (+-5%).
    {"1 rev short-period", leo1, leo2, 8000.0, 0.05, 1, short_period},
    {"1 rev long-period", leo1, leo2, 8000.0, 0.05, 1, long_period},
    {"5 rev short-period", leo1, leo2, 30000.0, 0.05, 5, short_period},
    {"5 rev long-period", leo1, leo2, 30000.0, 0.05, 5, long_period},
    {"10 rev short-period", leo1, leo2, 56000.0, 0.05, 10, short_period},
    {"10 rev long-period", leo1, leo2, 56000.0, 0.05, 10, long_period},
    // Just above the minimum: below T(x = 0), so the minimum time is searched for first.
    {"5 rev near minimum tof", leo1, leo2, 25500.0, 0.001, 5, long_period},
};

} // namespace

void bench_lambert() {
  // Times of flight drawn within each case's spread, so the iteration count varies as in a sweep.
  constexpr std::size_t n = 4096;
  std::mt19937_64 rng(42);
  std::uniform_real_distribution<double> unit(-1.0, 1.0);
  std::vector<double> draws(n);
  for (double &u : draws) {
    u = unit(rng);
  }

  const tp::Vec3 normal{0.0, 0.0, 1.0};
  ankerl::nanobench::Bench bench;
  bench.title("Lambert solve").unit("solve").warmup(10000).minEpochIterations(100000).relative(true);
  for (const Case &c : cases) {
    std::size_t i = 0;
    bench.run(c.name, [&] {
      ankerl::nanobench::doNotOptimizeAway(tp::solve_lambert(c.r1, c.r2, c.tof * (1.0 + c.spread * draws[i++ % n]),
                                                             normal, tp::earth_mu, false, c.revs, c.branch));
    });
  }
}
