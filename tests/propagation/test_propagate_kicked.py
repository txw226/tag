"""propagate_kicked: many states stepped over many equal intervals, an additive kick after each (a noisy truth)."""

import numpy as np
import pytest

from tag.propagation import HyperbolicOrbitError, WhiteNoiseAcceleration, propagate_kicked, propagate_many

LEO = [6778.0, 0.0, 0.0, 0.0, 4.72, 6.04]
MOLNIYA = [-1500.0, -6300.0, 2200.0, 8.2, -2.4, 4.9]
GEO = [42164.1696, 0.0, 0.0, 0.0, 3.0746761, 0.0]
STATES = np.array([LEO, MOLNIYA, GEO])


def _kicks(ticks: int, dt: float, q: float = 1e-11) -> np.ndarray:
    rng = np.random.default_rng(7)
    return WhiteNoiseAcceleration(q, dt).draw(rng, ticks * len(STATES)).reshape(ticks, len(STATES), 6)


def _stepped_one_tick_at_a_time(states: np.ndarray, dt: float, kicks: np.ndarray, mu: float) -> np.ndarray:
    for kick in kicks:
        states = propagate_many(states, [dt], mu)[:, 0] + kick
    return states


@pytest.mark.parametrize("dt", [1.0, 0.1, 10.0])
def test_equals_one_batched_propagation_plus_a_kick_per_tick_bit_for_bit(dt: float) -> None:
    kicks = _kicks(200, dt)
    mu = 398600.0  # not the default, to check it is passed through
    result = propagate_kicked(STATES, dt, kicks, mu)
    assert result.dtype == np.float64 and result.shape == (3, 6)
    np.testing.assert_array_equal(result, _stepped_one_tick_at_a_time(STATES, dt, kicks, mu))


def test_ticks_can_be_grouped_any_way() -> None:
    kicks = _kicks(30, 1.0)
    split = propagate_kicked(propagate_kicked(STATES, 1.0, kicks[:11]), 1.0, kicks[11:])
    np.testing.assert_array_equal(split, propagate_kicked(STATES, 1.0, kicks))


def test_no_ticks_returns_a_copy_of_the_states() -> None:
    result = propagate_kicked(STATES, 1.0, np.zeros((0, 3, 6)))
    np.testing.assert_array_equal(result, STATES)
    result[0, 0] = 0.0
    assert STATES[0, 0] == LEO[0]


def test_zero_kicks_are_plain_two_body_steps() -> None:
    result = propagate_kicked(STATES[:1].tolist(), 2.0, np.zeros((5, 1, 6)))
    np.testing.assert_array_equal(
        result, _stepped_one_tick_at_a_time(STATES[:1], 2.0, np.zeros((5, 1, 6)), 398600.4418)
    )


def test_a_kick_onto_an_escape_orbit_raises_naming_the_tick_and_row() -> None:
    kicks = np.zeros((4, 3, 6))
    kicks[2, 1, 3:] = 20.0  # km/s: Molniya escapes after tick 2, so tick 3 can't start from it
    with pytest.raises(HyperbolicOrbitError, match=r"tick 3, rvs\[1\]"):
        propagate_kicked(STATES, 1.0, kicks)


@pytest.mark.parametrize(
    ("states", "dt", "kicks", "mu", "match"),
    [
        (STATES[:, :5], 1.0, np.zeros((1, 3, 6)), 398600.4418, r"rvs must have shape \(M, 6\)"),
        (STATES, 1.0, np.zeros((1, 2, 6)), 398600.4418, r"kicks must have shape \(K, 3, 6\), got \(1, 2, 6\)"),
        (STATES, 1.0, np.full((1, 3, 6), np.nan), 398600.4418, r"kicks must be finite"),
        (STATES, np.nan, np.zeros((1, 3, 6)), 398600.4418, "dt must be finite"),
        (STATES, 1.0, np.zeros((1, 3, 6)), -1.0, "mu must be finite and positive"),
    ],
)
def test_bad_input_raises(states: np.ndarray, dt: float, kicks: np.ndarray, mu: float, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        propagate_kicked(states, dt, kicks, mu)
