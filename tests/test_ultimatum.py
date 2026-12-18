"""Tests for both versions of the repeated ultimatum game."""

import numpy as np
import pytest

from tfm.envs import ACCEPT, REJECT, WAIT, SequentialUltimatumGameEnv, UltimatumGameEnv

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


# --------------------------------------------------------- sequential version
def play_round(env, offer_level, response):
    """Play both steps of a round; return the outputs of the respond step."""
    first = env.step({env.proposer: offer_level, env.responder: WAIT})
    second = env.step({env.proposer: WAIT, env.responder: response})
    return first, second


@pytest.mark.parametrize(
    ("offer", "response", "expected"),
    [
        (3, ACCEPT, {P0: 2.5, P1: 7.5}),
        (3, REJECT, {P0: 0.0, P1: 0.0}),
        (0, ACCEPT, {P0: 10.0, P1: 0.0}),
        (4, ACCEPT, {P0: 0.0, P1: 10.0}),
    ],
)
def test_sequential_payoffs(offer, response, expected):
    env = SequentialUltimatumGameEnv(pie=10.0, num_levels=5, roles="fixed")
    env.reset(seed=0)
    first, second = play_round(env, offer, response)
    assert first[1] == {P0: 0.0, P1: 0.0}  # no reward after the proposal
    assert second[1] == expected
    infos = second[4]
    assert infos[P0]["accepted"] is (response == ACCEPT)
    assert infos[P0]["offer_level"] == offer
    assert infos[P0]["actions"] == {P0: offer, P1: response}


def test_sequential_phases_masks_and_rounds():
    env = SequentialUltimatumGameEnv(num_levels=4, roles="alternate", num_rounds=2)
    _, infos = env.reset(seed=0)
    assert env.phase == "propose" and env.proposer == P0
    np.testing.assert_array_equal(infos[P0]["action_mask"], [1, 1, 1, 1])
    np.testing.assert_array_equal(infos[P1]["action_mask"], [1, 0, 0, 0])
    assert infos[P0]["action_mask"].dtype == np.int8

    *_, truncs, infos = env.step({P0: 2, P1: WAIT})
    assert env.phase == "respond" and env.pending_offer_level == 2
    assert env.round == 0 and env.history == [] and truncs == {P0: False, P1: False}
    assert infos[P0]["phase"] == "respond" and infos[P0]["round"] == 0
    np.testing.assert_array_equal(infos[P0]["action_mask"], [1, 0, 0, 0])
    np.testing.assert_array_equal(infos[P1]["action_mask"], [1, 1, 0, 0])

    *_, truncs, infos = env.step({P0: WAIT, P1: ACCEPT})
    assert env.round == 1 and len(env.history) == 1 and env.phase == "propose"
    assert env.proposer == P1 and env.pending_offer_level is None
    np.testing.assert_array_equal(infos[P1]["action_mask"], [1, 1, 1, 1])
    assert truncs == {P0: False, P1: False}

    _, (*_, truncs, infos) = play_round(env, 1, REJECT)
    assert truncs == {P0: True, P1: True} and env.agents == []
    assert [r.extra["proposer"] for r in env.history] == [P0, P1]


@pytest.mark.parametrize(
    ("actions", "phase"),
    [
        ({P0: 2, P1: 1}, "propose"),  # the responder must wait
        ({P0: 1, P1: 1}, "respond"),  # the proposer must wait
        ({P0: 0, P1: 2}, "respond"),  # 2 is neither accept nor reject
    ],
)
def test_sequential_masked_actions_raise(actions, phase):
    env = SequentialUltimatumGameEnv(num_levels=4, roles="fixed")
    env.reset(seed=0)
    if phase == "respond":
        env.step({P0: 2, P1: WAIT})
    with pytest.raises(ValueError, match="not allowed"):
        env.step(actions)
    assert env.phase == phase  # a rejected step changes nothing


def test_sequential_observations():
    n = 3
    env = SequentialUltimatumGameEnv(num_levels=n, roles="alternate", num_rounds=3)
    obs, _ = env.reset(seed=0)
    context_size, slot_size = 4 + n, 1 + 2 + n + 1
    assert obs[P0].shape == (context_size + slot_size,)
    empty_slot = [1, 0, 0, 0, 0, 0, 0]
    # Context: [is_proposer, is_responder, propose_step, respond_step, current offer (3)].
    np.testing.assert_array_equal(obs[P0], [1, 0, 1, 0, 0, 0, 0] + empty_slot)
    np.testing.assert_array_equal(obs[P1], [0, 1, 1, 0, 0, 0, 0] + empty_slot)

    obs, *_ = env.step({P0: 1, P1: WAIT})  # the responder now sees offer level 1
    np.testing.assert_array_equal(obs[P1], [0, 1, 0, 1, 0, 1, 0] + empty_slot)
    np.testing.assert_array_equal(obs[P0], [1, 0, 0, 1, 0, 1, 0] + empty_slot)

    obs, *_ = env.step({P0: WAIT, P1: REJECT})
    # Next round P1 proposes. Slot: [flag, was_proposer, was_responder, offer (3), accepted].
    np.testing.assert_array_equal(obs[P0], [0, 1, 1, 0, 0, 0, 0] + [0, 1, 0, 0, 1, 0, 0])
    np.testing.assert_array_equal(obs[P1], [1, 0, 1, 0, 0, 0, 0] + [0, 0, 1, 0, 1, 0, 0])


def test_sequential_random_roles_are_seeded():
    def proposers(seed):
        env = SequentialUltimatumGameEnv(roles="random", num_rounds=100)
        env.reset(seed=seed)
        result = []
        while env.agents:
            result.append(env.proposer)
            play_round(env, 5, ACCEPT)
        return result

    first = proposers(4)
    assert first == proposers(4)
    assert 25 < first.count(P0) < 75


def test_sequential_render():
    env = SequentialUltimatumGameEnv(num_levels=5, roles="fixed", render_mode="ansi")
    env.reset(seed=0)
    env.step({P0: 2, P1: WAIT})
    assert env.render() == "Round 1/100: player_0 offers 0.5; waiting for player_1."
    env.step({P0: WAIT, P1: ACCEPT})
    assert env.render() == (
        "Round 1/100: player_0: offers 0.5 (reward 0.5), player_1: accepts (reward 0.5)"
    )
