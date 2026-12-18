"""Tests for the repeated ultimatum game."""

import numpy as np
import pytest

from tfm.envs import UltimatumGameEnv

P0, P1 = "player_0", "player_1"


def test_offer_values():
    env = UltimatumGameEnv(pie=10.0, num_levels=5)
    np.testing.assert_allclose(env.offer_values, [0.0, 2.5, 5.0, 7.5, 10.0])
    assert env.offer_values[-1] == 10.0
    assert env.action_space(P0).n == env.action_space(P1).n == 5


@pytest.mark.parametrize(
    ("offer", "threshold", "expected"),
    [
        (2, 2, {P0: 5.0, P1: 5.0}),  # offer equal to threshold is accepted
        (3, 2, {P0: 2.5, P1: 7.5}),
        (1, 2, {P0: 0.0, P1: 0.0}),  # rejected
        (0, 0, {P0: 10.0, P1: 0.0}),  # threshold 0 accepts everything
        (4, 4, {P0: 0.0, P1: 10.0}),
    ],
)
def test_payoffs_fixed_roles(offer, threshold, expected):
    env = UltimatumGameEnv(pie=10.0, num_levels=5, roles="fixed")
    env.reset(seed=0)
    assert env.proposer == P0 and env.responder == P1
    _, rewards, _, _, infos = env.step({P0: offer, P1: threshold})
    assert rewards == expected
    assert infos[P0]["accepted"] is (offer >= threshold)
    assert infos[P0]["offer"] == env.offer_values[offer]


def test_alternating_roles():
    env = UltimatumGameEnv(roles="alternate", num_rounds=6)
    env.reset(seed=0)
    proposers = []
    while env.agents:
        proposers.append(env.proposer)
        # The proposer offers everything (level 10); the responder accepts any offer (level 0).
        actions = {env.proposer: 10, env.responder: 0}
        _, rewards, _, _, infos = env.step(actions)
        assert infos[P0]["proposer"] == proposers[-1]
        expected = {P0: 0.0, P1: 1.0} if proposers[-1] == P0 else {P0: 1.0, P1: 0.0}
        assert rewards == expected
    assert proposers == [P0, P1, P0, P1, P0, P1]


def test_random_roles_are_seeded_and_mixed():
    def proposers(seed):
        env = UltimatumGameEnv(roles="random", num_rounds=200)
        env.reset(seed=seed)
        result = []
        while env.agents:
            result.append(env.proposer)
            env.step({P0: 5, P1: 5})
        return result

    first = proposers(7)
    assert first == proposers(7)
    assert 60 < first.count(P0) < 140


def test_observation_encoding():
    n = 3
    env = UltimatumGameEnv(num_levels=n, roles="alternate", num_rounds=4)
    obs, _ = env.reset(seed=0)
    slot_size = 1 + 2 + 2 * n + 1
    assert obs[P0].shape == (2 + slot_size,)
    empty_slot = np.zeros(slot_size)
    empty_slot[0] = 1.0
    np.testing.assert_array_equal(obs[P0], np.concatenate([[1, 0], empty_slot]))
    np.testing.assert_array_equal(obs[P1], np.concatenate([[0, 1], empty_slot]))

    obs, *_ = env.step({P0: 1, P1: 2})  # P0 offers level 1, P1 demands level 2: rejected
    # Next round P1 proposes. Slot: [flag, was_prop, was_resp, offer(3), threshold(3), accepted]
    np.testing.assert_array_equal(obs[P0], [0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0])
    np.testing.assert_array_equal(obs[P1], [1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0])

    obs, *_ = env.step({P0: 0, P1: 2})  # P1 offers level 2, P0 demands 0: accepted
    np.testing.assert_array_equal(obs[P0], [1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pie": 0.0},
        {"pie": float("nan")},
        {"num_levels": 1},
        {"num_levels": 2.0},
        {"roles": "swap"},
    ],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        UltimatumGameEnv(**kwargs)
