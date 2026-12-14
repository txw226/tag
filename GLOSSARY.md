# Tag

Satellite orbit propagation and Kalman filtering: predicting where a satellite will be, and estimating where it is from noisy measurements.

## Language

### Propagation

**Propagation**:
Computing a satellite's state at another time from its state at an epoch, using a gravity model.
_Avoid_: Integration (propagation here is analytical, not numerical), prediction (reserved for the filter's predict step)

**Epoch**:
The reference time an orbit's state is given at. Propagation times are seconds relative to it. See also calendar epoch.

**Two-body**:
The gravity model in which the satellite feels only a point-mass central body, so the orbit is a fixed Keplerian ellipse.
_Avoid_: Keplerian propagation, unperturbed

**Secular J2**:
The gravity model that adds the Earth's oblateness (J2) as steady drifts in the node, argument of perigee and mean anomaly of the mean elements.
_Avoid_: Analytical J2, J2 propagation (ambiguous with numerically integrated J2)

**Short-period terms**:
The oscillations, on the timescale of one orbit, that J2 adds on top of the secular drift. They are the difference between osculating and mean elements.

**Osculating elements**:
The orbital elements of the instantaneous two-body orbit through the actual position and velocity. Measurements and Cartesian states are osculating.
_Avoid_: True elements, instantaneous elements

**Mean elements**:
Orbital elements with the short-period terms averaged out, as defined by the Brouwer–Lyddane theory. Secular J2 drifts are applied to these.

**Keplerian elements**:
The classical element set (a, e, i, Ω, ω, anomaly). Undefined for circular or equatorial orbits.
_Avoid_: Classical elements, COEs

**Equinoctial elements**:
A non-singular element set that stays well defined for circular and equatorial orbits.

**State transition matrix**:
The 6×6 sensitivity of a propagated Cartesian state to the initial Cartesian state.
_Avoid_: STM in prose, Jacobian (reserved for the filter's `F_jac`/`H_jac`)

**Satellite**:
A spacecraft's identity (its name, and later its fixed properties), never its states over time.

**Ephemeris**:
A satellite's states over a time grid, with covariances when it is an estimate. Held beside the satellite, not inside it.
_Avoid_: Track (a filtering term for fixes attributed to one object)

**Manoeuvre**:
An instantaneous change Δv in a satellite's velocity at a given time, its position continuous. A satellite's state at the manoeuvre's time is the post-manoeuvre state.
_Avoid_: Burn (prose only), impulse, Δv (the size of a manoeuvre, not the event)

**Hyperbolic orbit**:
An orbit with eccentricity ≥ 1, i.e. one that escapes. Outside the propagator's domain.
_Avoid_: Open orbit, escape trajectory

### Filtering

**Rejected update**:
A measurement update the filter discarded after computing it, keeping the prior, because the posterior was physically invalid (e.g. a hyperbolic orbit).
_Avoid_: Skipped update (a skip is a missing measurement), failed update

**Gating**:
Discarding a measurement before the update because its innovation is statistically implausible (NIS above a chi-squared threshold).
_Avoid_: Outlier rejection (ambiguous with rejected update)

**Divergence**:
The estimate's actual error growing well beyond what its covariance claims, i.e. the filter is wrong and overconfident.

**Lock-out**:
Divergence that sustains itself because the filter keeps refusing measurements (by gating or rejected updates) as judged against its own wrong estimate.
_Avoid_: Divergence (lock-out is a specific mechanism of it)

### Relative motion

**Chief**:
The orbit the RIC frame is built from and centred on, whether or not a satellite flies it.
_Avoid_: Reference satellite, target (reserved for observation geometry), leader

**Virtual chief**:
A chief that no satellite occupies: a reference orbit, such as a chief satellite's orbit before it manoeuvred. A virtual chief never manoeuvres.
_Avoid_: Reference satellite, ghost

**Deputy**:
A satellite flying in formation with a chief satellite. A word for prose only: in a relative view every satellite is simply drawn about the chief.
_Avoid_: Follower, secondary

**ECI**:
Earth-centred inertial: the non-rotating frame centred on the Earth that orbit states, the Sun direction and every non-relative vector are given in (mean equator and equinox of date where it matters).
_Avoid_: Inertial frame, inertial axes (say ECI)

**ECI state**:
A satellite's position and velocity in ECI. Say "ECI state" or "RIC state" wherever both frames are in play: "state" on its own is ambiguous there.

**RIC frame**:
The rectilinear frame centred on the chief with axes R along the chief's position, C along its orbit normal (r × v) and I = C × R completing the triad (along the velocity for a circular orbit).
_Avoid_: RSW, LVLH, Hill frame, RTN (same or similar frames under other names or axis orders)

**RIC state**:
A satellite's position and velocity relative to the chief as seen from the rotating RIC frame: the velocity is the rate of change of the RIC position, not the relative ECI velocity merely rotated into RIC axes. A satellite on a circular chief's orbit, offset only in phase, has a constant RIC position and zero RIC velocity.
_Avoid_: Relative state (ambiguous about the velocity), LVLH state

### Manoeuvre planning

**Lambert arc**:
The two-body conic that carries a satellite from one position to another in a given time of flight.
_Avoid_: Transfer on its own (say Lambert arc or transfer arc), trajectory

**Revolution count**:
The number of complete revolutions a Lambert arc makes around the Earth before reaching its end point.
_Avoid_: Multi-rev count, N on its own in prose

**Branch**:
Which of the two Lambert arcs with the same revolution count and direction: the short-period branch lies on the tighter, smaller orbit, the long-period branch on the wider one. Only arcs of one or more revolutions have branches.
_Avoid_: Left/right branch, short way/long way (those choose the transfer angle, i.e. the direction)

**Prograde**:
Of a Lambert arc: travelling around the Earth in the same sense as the departing satellite's own orbit. Retrograde is the opposite sense.
_Avoid_: Prograde as "eastward" or "inclination below 90°" (the ECI meaning, which is undefined for polar orbits)

**Intercept**:
A plan of one manoeuvre that puts the satellite at a target position at a given time, whatever its velocity on arrival.
_Avoid_: Transfer (the arc, not the plan)

**Rendezvous**:
A plan of two manoeuvres, one at departure and one on arrival, that puts the satellite at a target position with a target velocity at a given time.
_Avoid_: Docking, station-keeping

**Closing-speed intercept**:
A plan of two manoeuvres that puts the satellite at a target position at a given time, the second changing only its closing speed there, to a target value.
_Avoid_: Intercept on its own (that is the one-manoeuvre plan)

**Closing speed**:
The magnitude of a satellite's RIC velocity: its speed relative to the chief as seen from the rotating RIC frame.
_Avoid_: Range rate (the rate of change of the distance to the chief, which differs unless the motion is straight toward or away from it)

### Observation geometry

**Calendar epoch**:
An epoch given as an absolute UTC date and time, needed wherever the Sun's position matters.
_Avoid_: Absolute epoch, start date

**Observer**:
The satellite whose instruments look at another satellite. Two satellites can each be an observer of the other.

**Target**:
The satellite an observer looks at.
_Avoid_: Chief, deputy (those are relative-motion roles, not observation roles)

**Sun angle**:
The angle at the observer between the line of sight to the target and the direction to the Sun: 0° puts the Sun in the observer's face, 180° at its back.
_Avoid_: Phase angle (measured at the target, roughly 180° minus the sun angle), solar exclusion angle

### Mission simulation

**World**:
The single holder of every satellite's true state, which carries out manoeuvres and produces measurements but never decides anything.
_Avoid_: Plant, environment (reserved for the reinforcement-learning interface), simulator

**Flight software**:
One satellite's decision-making, which sees only its own measurements and commands, never the world's truth. In reinforcement learning, an agent is a flight software whose guidance is a learned policy.
_Avoid_: Agent (outside reinforcement learning), controller, onboard (as a noun in prose)

**Commanded manoeuvre**:
A manoeuvre as the flight software ordered it, pointed with its own estimate of the satellite's state.
_Avoid_: Planned manoeuvre, nominal burn

**Command schedule**:
A flight software's time-ordered future manoeuvres, all after now and at most one per base tick. At every wake it emits all of them as commanded manoeuvres, replacing what the world holds, so cancelling and replanning are just a new list.
_Avoid_: Command queue, burn plan (a manoeuvre plan is what gets queued)

**Executed manoeuvre**:
The manoeuvre the world actually applied for a commanded one, after execution errors.
_Avoid_: Realized manoeuvre, actual burn

**Execution error**:
How far an executed manoeuvre's Δv scatters about the commanded one: a relative magnitude error and a pointing error (a small tilt, isotropic about the burn). The world draws it; a filter that knows the burn only as commanded adds its covariance to the process noise at the burn.
_Avoid_: Thruster noise, burn error (ambiguous with a planning miss)

**Referee**:
The part of a mission simulation that scores and ends an episode from the world's truth, outside every flight software. A policy only ever sees its reward, never the truth it was computed from.
_Avoid_: Judge, reward function (one thing the referee computes)

**Time of validity**:
The time an estimate or measurement describes, as opposed to when it was made or received.
_Avoid_: Timestamp (ambiguous between the two), age

**Base tick**:
The mission's one time step, set explicitly: time is an integer count of base ticks, and every period (sensor, wake, log) is a whole multiple of it.
_Avoid_: Time step on its own (ambiguous with a filter's predict interval), frame, sim step

**Rate group**:
Everything that runs every so many base ticks: a sensor sampling at its period, or a flight software waking at its wake period. Periods are given in seconds and held as whole tick counts; samples on one tick are taken, and filtered, in the declared sensor order.
_Avoid_: Frequency (periods are what's set), task rate

**Relative sensor**:
A sensor on an observer measuring a target (e.g. range and bearing), so what it measures depends on both their states. Its measurement goes to the observer's flight software.
_Avoid_: Inter-satellite measurement (suggests a link between the two)

**Joint filter**:
One filter on a flight software's own state and those of the satellites it tracks, stacked, so a relative sensor's information is shared between observer and target through their cross-covariance.
_Avoid_: Relative filter (it estimates absolute states), separate filters (one per target, which ignore the observer's own uncertainty)

**Initial knowledge**:
A flight software's starting estimate and covariance of one satellite, drawn by the world from the truth at reset and handed over across the boundary.
_Avoid_: Prior (the filter's predicted state at any step), initial guess

**Log grid**:
The times a mission log is kept at: every log period from t = 0. Truth is sampled there, and an estimate lands on the row of its time of validity (one off the grid is not logged).
_Avoid_: Output grid, sample times

**White-noise acceleration**:
The truth's unmodelled forces: a continuous random acceleration with spectral density q per axis (km²/s³), so the velocity variance grows by q every second whatever the step. The truth draws its exact position/velocity kick per base tick and a filter's process noise over any interval follows from the same q.
_Avoid_: Gusts (the projectile sims' piecewise-constant acceleration, which depends on the step), process noise (the filter's model of it)
