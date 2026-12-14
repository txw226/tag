# Missions run as a synchronous fixed-tick loop split into a world and flight software

A mission simulation (`tag.mission`, spec #70) flies 2–4 satellites that act only on their own estimates, so the run must be closed-loop: what a satellite estimates at one time decides what it does next. We built it as a synchronous fixed-tick loop with a strict split between one **world**, the only holder of truth, and one **flight software** per satellite, which sees only its own measurements, the initial knowledge it was handed at reset, and its own commands. Satellites exchange no information. A **referee** outside every flight software scores and ends episodes from truth, and a passive recorder logs the run. We chose this shape because it closes the loop with the least machinery, gives strict time sync for free, and maps one-to-one onto the PettingZoo Parallel API that multi-agent reinforcement learning will sit on; BSK-RL takes the same approach.

## Considered Options

- **Extending the batch pipeline** (today's formation sim: all truth first, then measurements, then a filter over the arrays): can't close the loop, since nothing can react during a run to what it has estimated. The manoeuvre-planning example had to simulate twice and read true states to plan, the cheat a real spacecraft can't make.
- **Discrete-event simulation**: handles awkward, unrelated rates naturally, but ties between simultaneous events need explicit breaking, the mapping to a lockstep RL step is harder, and there is more room for subtle ordering bugs. Kept as a possible later hybrid between decision points if a real case of awkward rates appears.
- **Message bus / publish-subscribe**: a lot of plumbing for components that are called in a fixed order anyway, and satellites exchange nothing to publish.
- **Entity-component-system**: awkward when each satellite runs different estimators and guidance. Kept only as a possible later speed-up for how the world stores truth.

## Decisions

- **One tick, k → k+1, in fixed phases.** (1) Execute: the world applies the pending commanded manoeuvres that fall in (t_k, t_{k+1}] at their exact times within the tick, turning each into an executed manoeuvre through an execution-error model (none by default; #56), then propagates the truth to t_{k+1} with that tick's noise draw. (2) Measure: sensors due at k+1 measure the truth snapshot at t_{k+1}. (3) Flight software due at k+1 runs: each filter takes its buffered measurements in time order, predicting to each over that interval's own length and splitting at commanded burns, then guidance emits its pending commands; outputs are buffered. (4) Commit, score, record: command lists go to the world, the referee scores, the recorder logs.
- **Invariants.** Read-then-write: every flight software reads the same snapshot and its outputs are applied only in phase 4, so results don't depend on the order the flight software runs in, and adding a satellite never changes the others. Only frozen values with read-only arrays cross the world/flight-software boundary. Causality is checked: a command at or before the current time is an error, so there is no burn at t = 0 (a scenario wanting one starts from the post-burn state), and at most one manoeuvre per satellite per base tick. Time is an integer tick count, so it never drifts.
- **What crosses the boundary.** In: initial knowledge per tracked satellite (an estimate and covariance the world draws from the truth at reset; a filter may instead start cold from its first fix) and timestamped measurements. Out: the full list of pending commanded manoeuvres, which replaces the one the world holds for that satellite (so cancelling and replanning are just a new list), and a report for the recorder. A RIC burn is rotated to ECI with the flight software's own estimate, so pointing errors come from estimation error. The filter predicts with the commanded manoeuvre while the world applies the executed one. The world's true sensor models and each flight software's assumed models are separate objects, built from the same parameters by default.
- **Rate groups on an explicit base tick.** The base tick Δ is set explicitly, never inferred. Every period (sensor, filter wake, decision, log) is given in seconds and must be a whole multiple of Δ to a relative 1e-9, otherwise a `ValueError` names it; periods are then stored as integer tick counts. Samples landing on the same tick are processed in the declared sensor order, so runs are deterministic. Idle ticks may be skipped as long as the results equal visiting every tick.
- **Truth noise is a continuous white-noise acceleration** with spectral density q (km²/s³ per axis), drawn per base tick as the exact correlated position/velocity kick with covariance q·[[Δ³/3·I, Δ²/2·I], [Δ²/2·I, Δ·I]]. Today's acceleration held constant over each sim step makes the truth's statistics depend on the step size, which only looked right while truth and filter steps were equal. With white-noise acceleration the truth is the same process at any tick, and the filter's process noise over any interval follows from the same q. Noise is drawn per base tick, never per event, and each satellite's truth noise, each sensor's noise and each initial-knowledge draw come from its own random stream, so adding a sensor or changing a rate leaves the truth's noise path for a seed unchanged. This is the only orbit truth noise model; the projectile, drag and rocket sims keep their piecewise-constant gusts, which are their model by construction.
- **Two-body truth, deliberately.** Fast and simple; the many unmodelled manoeuvres of the RL scenarios are meant to be the challenge to estimation, not force-model mismatch. The world and the filter share one burn-step propagation (propagate to the burn, add Δv, propagate the rest), so neither depends on the other.

## Assumptions

One shared clock with no per-satellite clock error; no computation latency, ground segment or communication delay; a flight software's outputs take effect from the next tick; impulsive manoeuvres.

## Deferred

- **Inter-satellite links** (cooperative ranging, shared estimates). A message would be delivered at tick k+1 or later, so it would carry its time of validity, and the receiver would propagate it, with the sender's announced manoeuvres in the gap, before use.
- A discrete-event hybrid for awkward rates, per-satellite clocks, different decision periods per RL policy, and manoeuvre detection for a target's unmodelled burns (building on gating, #12).
- Speed work (C++ truth stepping, batched truth, a C++ EKF step, vectorizing across episodes) waits for the benchmark; the world step stays a function of arrays so none of it needs an API change.

## Consequences

Residual risks we accept:

- With no manoeuvres the filter's model is exact (the same two-body dynamics and process-noise formula as the truth), so consistency results are optimistic by design.
- Separate filters per target ignore the correlation with the observer's own estimate; the relative-navigation phase (#55) decides between separate and joint filters, and joint or consider states are likely needed.
- Information hiding is a convention in Python. A test that perturbs another satellite's truth with the measurements held fixed and checks a flight software's outputs are unchanged covers it only partly.
- Pure-Python RL throughput (on the order of a million steps per core-hour) may need the speed work before large-scale training.
