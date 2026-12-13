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
  double tof; // the middle of the times of flight drawn
};
const Case cases[] = {
    {"zero rev LEO 90 deg", {7000.0, 0.0, 0.0}, {0.0, 7100.0, 500.0}, 1500.0},
    {"zero rev LEO 250 deg", {7000.0, 0.0, 0.0}, {-2428.343, -6671.818, -300.0}, 4000.0},
    {"zero rev GTO 175 deg", {6678.0, 0.0, 0.0}, {-42003.553, 3674.835, 100.0}, 18000.0},
    {"zero rev hyperbolic", {7000.0, 0.0, 0.0}, {0.0, 7000.0, 0.0}, 300.0},
    {"zero rev proximity", {7000.0, 0.0, 0.0}, {6999.9, 1.0, 0.2}, 100.0},
};

} // namespace

void bench_lambert() {
  // Times of flight drawn within +-20% of each case's, so the iteration count varies as in a sweep.
  constexpr std::size_t n = 4096;
  std::mt19937_64 rng(42);
  std::uniform_real_distribution<double> scale(0.8, 1.2);
  std::vector<double> scales(n);
  for (double &k : scales) {
    k = scale(rng);
  }

  const tp::Vec3 normal{0.0, 0.0, 1.0};
  ankerl::nanobench::Bench bench;
  bench.title("Lambert solve").unit("solve").warmup(10000).minEpochIterations(100000).relative(true);
  for (const Case &c : cases) {
    std::size_t i = 0;
    bench.run(c.name, [&] {
      ankerl::nanobench::doNotOptimizeAway(
          tp::solve_lambert(c.r1, c.r2, c.tof * scales[i++ % n], normal, tp::earth_mu));
    });
  }
}
