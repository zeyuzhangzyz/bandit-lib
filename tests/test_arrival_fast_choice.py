"""The cached-cdf arrival draw equals ``RandomState.choice(n, p=...)`` draw for draw."""

import numpy as np
import pytest

from bandit_lib.envs.arrival import create_arrival


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("zipf", {"s": 1.0}),
        ("zipf", {"s": 0.0}),
        ("zipf", {"s": 2.5}),
    ],
)
def test_zipf_matches_numpy_choice(name, kwargs):
    arrival = create_arrival(name, n_users=37, seed=5, **kwargs)
    reference = np.random.RandomState(5)
    probs = arrival._probs
    draws = [arrival.next_user() for _ in range(20000)]
    expected = [int(reference.choice(37, p=probs)) for _ in range(20000)]
    assert draws == expected


def test_random_probabilities_match_numpy_choice():
    rng = np.random.RandomState(0)
    for n in (1, 2, 9, 200):
        probs = rng.dirichlet(np.ones(n) * 0.3)
        arrival = create_arrival("zipf", n_users=n, seed=11)
        arrival._probs = probs
        reference = np.random.RandomState(11)
        got = [arrival.next_user() for _ in range(5000)]
        assert got == [int(reference.choice(n, p=probs)) for _ in range(5000)]


def test_invalid_probabilities_still_rejected():
    arrival = create_arrival("zipf", n_users=3, seed=0)
    arrival._probs = np.array([0.5, 0.6, -0.1])
    with pytest.raises(ValueError):
        arrival.next_user()
