"""Orbit propagation, backed by a compiled C++ core.

Units are whatever the caller uses consistently with ``mu``; the default ``EARTH_MU`` is in km^3/s^2,
so states are then in km and km/s and times in seconds.
"""

from typing import Literal

from tag.propagation._propagation import (
    EARTH_J2,
    EARTH_MU,
    EARTH_RE,
    EQ_A,
    EQ_H,
    EQ_K,
    EQ_LAMBDA,
    EQ_P,
    EQ_Q,
    KEP_A,
    KEP_ANOMALY,
    KEP_ARGP,
    KEP_E,
    KEP_I,
    KEP_RAAN,
    HyperbolicOrbitError,
    LambertError,
    TwoBodyOrbit,
    cartesian_to_equinoctial,
    cartesian_to_keplerian,
    eccentric_anomaly,
    equinoctial_to_cartesian,
    keplerian_to_cartesian,
    mean_to_osculating,
    osculating_to_mean,
    propagate_kicked,
    propagate_many,
    solve_lambert,
)
from tag.propagation.burn_step import propagate_burn_step, propagate_burn_step_with_stm
from tag.propagation.ephemeris import Ephemeris, Satellite
from tag.propagation.execution_error import ExecutionErrorModel
from tag.propagation.geometry import inter_satellite_range, sun_angle
from tag.propagation.manoeuvre import Manoeuvre, ManoeuvreFrame, check_manoeuvre_times
from tag.propagation.planning import ManoeuvrePlan, plan_closing_speed_intercept, plan_intercept, plan_rendezvous
from tag.propagation.ric import (
    covariance_to_ric,
    eci_to_ric,
    ric_basis,
    ric_relative_position,
    ric_to_eci,
    vector_from_ric,
    vector_to_ric,
)
from tag.propagation.sun import sun_direction
from tag.propagation.white_noise import WhiteNoiseAcceleration, white_noise_acceleration_covariance

# The anomaly kinds the Keplerian converters accept.
type AnomalyKind = Literal["mean", "true", "eccentric"]
# The branches of a Lambert arc of one or more revolutions (see solve_lambert).
type LambertBranch = Literal["short_period", "long_period"]

__all__ = [
    "EARTH_J2",
    "EARTH_MU",
    "EARTH_RE",
    "EQ_A",
    "EQ_H",
    "EQ_K",
    "EQ_LAMBDA",
    "EQ_P",
    "EQ_Q",
    "KEP_A",
    "KEP_ANOMALY",
    "KEP_ARGP",
    "KEP_E",
    "KEP_I",
    "KEP_RAAN",
    "AnomalyKind",
    "Ephemeris",
    "ExecutionErrorModel",
    "HyperbolicOrbitError",
    "LambertBranch",
    "LambertError",
    "Manoeuvre",
    "ManoeuvreFrame",
    "ManoeuvrePlan",
    "Satellite",
    "TwoBodyOrbit",
    "WhiteNoiseAcceleration",
    "cartesian_to_equinoctial",
    "cartesian_to_keplerian",
    "check_manoeuvre_times",
    "covariance_to_ric",
    "eccentric_anomaly",
    "eci_to_ric",
    "equinoctial_to_cartesian",
    "inter_satellite_range",
    "keplerian_to_cartesian",
    "mean_to_osculating",
    "osculating_to_mean",
    "plan_closing_speed_intercept",
    "plan_intercept",
    "plan_rendezvous",
    "propagate_burn_step",
    "propagate_burn_step_with_stm",
    "propagate_kicked",
    "propagate_many",
    "ric_basis",
    "ric_relative_position",
    "ric_to_eci",
    "solve_lambert",
    "sun_angle",
    "sun_direction",
    "vector_from_ric",
    "vector_to_ric",
    "white_noise_acceleration_covariance",
]
