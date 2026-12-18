"""Tests for the generic matrix game, IPD, matching pennies and chicken."""

import itertools

import numpy as np
import pytest

from tfm.envs import (
    COOPERATE,
    DEFECT,
    HEADS,
    STRAIGHT,
    SWERVE,
    TAILS,
    IteratedChicken,
    IteratedMatchingPennies,
    IteratedPrisonersDilemma,
    MatrixGameEnv,
)

P0, P1 = "player_0", "player_1"


def play(env, a0, a1):
    return env.step({P0: a0, P1: a1})


# --------------------------------------------------------------- generic game
def test_rewards_follow_payoff_matrices():
    row = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    col = -10 * row
    env = MatrixGameEnv(row, col, num_rounds=10)
    env.reset(seed=0)
    for i, j in itertools.product(range(2), range(3)):
        _, rewards, *_ = play(env, i, j)
        assert rewards == {P0: row[i, j], P1: col[i, j]}
    assert env.action_space(P0).n == 2 and env.action_space(P1).n == 3


def test_payoff_matrix_perspective():
    row = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    col = row + 100
    env = MatrixGameEnv(row, col)
    np.testing.assert_array_equal(env.payoff_matrix(P0), row)
    np.testing.assert_array_equal(env.payoff_matrix(P1), col.T)
    # Copies: mutating the result must not change the game.
    env.payoff_matrix(P0)[0, 0] = 99
    assert env.payoffs(0, 0) == (1.0, 101.0)


def test_observation_encodes_joint_action_from_each_perspective():
    row = np.zeros((2, 3))
    env = MatrixGameEnv(row, row, num_rounds=5, memory=1)
    obs, _ = env.reset(seed=0)
    expected_start = np.zeros(7)
    expected_start[0] = 1.0
    for agent in (P0, P1):
        np.testing.assert_array_equal(obs[agent], expected_start)
    obs, *_ = play(env, 1, 2)
    # player_0: own=1, other=2, index 1*3 + 2 = 5. player_1: own=2, other=1, index 2*2 + 1 = 5.
    np.testing.assert_array_equal(obs[P0], np.eye(7)[1 + 5])
    np.testing.assert_array_equal(obs[P1], np.eye(7)[1 + 5])
    obs, *_ = play(env, 0, 1)
    # player_0: index 0*3 + 1 = 1. player_1: index 1*2 + 0 = 2.
    np.testing.assert_array_equal(obs[P0], np.eye(7)[1 + 1])
    np.testing.assert_array_equal(obs[P1], np.eye(7)[1 + 2])


def test_memory_two_orders_rounds_most_recent_first():
    env = IteratedPrisonersDilemma(memory=2, num_rounds=5)
    obs, _ = env.reset(seed=0)
    empty = np.array([1, 0, 0, 0, 0])
    np.testing.assert_array_equal(obs[P0], np.concatenate([empty, empty]))
    obs, *_ = play(env, COOPERATE, DEFECT)  # P0 sees CD
    cd = np.array([0, 0, 1, 0, 0])
    dc = np.array([0, 0, 0, 1, 0])
    np.testing.assert_array_equal(obs[P0], np.concatenate([cd, empty]))
    obs, *_ = play(env, DEFECT, COOPERATE)  # P0 sees DC
    np.testing.assert_array_equal(obs[P0], np.concatenate([dc, cd]))
    np.testing.assert_array_equal(obs[P1], np.concatenate([cd, dc]))
    obs, *_ = play(env, DEFECT, DEFECT)
    dd = np.array([0, 0, 0, 0, 1])
    np.testing.assert_array_equal(obs[P0], np.concatenate([dd, dc]))


def test_memory_zero_gives_empty_observation():
    env = IteratedPrisonersDilemma(memory=0)
    obs, _ = env.reset(seed=0)
    assert obs[P0].shape == (0,)
    obs, *_ = play(env, COOPERATE, COOPERATE)
    assert obs[P0].shape == (0,)


def test_noise_zero_and_one():
    env = IteratedPrisonersDilemma(noise=0.0, num_rounds=50)
    env.reset(seed=0)
    for _ in range(50):
        _, _, _, _, infos = play(env, COOPERATE, DEFECT)
        assert infos[P0]["actions"] == {P0: COOPERATE, P1: DEFECT}
    env = IteratedPrisonersDilemma(noise=1.0, num_rounds=50)
    env.reset(seed=0)
    for _ in range(50):
        _, rewards, _, _, infos = play(env, COOPERATE, DEFECT)
        assert infos[P0]["intended_actions"] == {P0: COOPERATE, P1: DEFECT}
        assert infos[P0]["actions"] == {P0: DEFECT, P1: COOPERATE}
        assert rewards == {P0: 5.0, P1: 0.0}  # rewards use executed actions


def test_noise_rate_and_reproducibility():
    def run(seed):
        env = IteratedPrisonersDilemma(noise=0.1, num_rounds=20_000)
        env.reset(seed=seed)
        flips = 0
        while env.agents:
            *_, infos = play(env, COOPERATE, COOPERATE)
            flips += sum(a == DEFECT for a in infos[P0]["actions"].values())
        return flips

    flips = run(3)
    assert flips == run(3)
    rate = flips / 40_000
    assert abs(rate - 0.1) < 0.01  # ~6.7 standard deviations


def test_noise_with_three_actions_never_returns_intended_action():
    env = MatrixGameEnv(np.zeros((3, 3)), np.zeros((3, 3)), noise=1.0, num_rounds=300)
    env.reset(seed=0)
    seen = set()
    while env.agents:
        *_, infos = play(env, 0, 0)
        assert infos[P0]["actions"][P0] != 0
        seen.add(infos[P0]["actions"][P0])
    assert seen == {1, 2}


def test_actions_are_validated():
    env = IteratedPrisonersDilemma()
    env.reset(seed=0)
    for bad in (2, -1):
        with pytest.raises(ValueError, match="Invalid action"):
            play(env, bad, 0)
    _, rewards, *_ = play(env, np.int64(1), np.int64(1))  # NumPy integers are fine
    assert rewards == {P0: 1.0, P1: 1.0}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"payoff_row": np.zeros((2, 2)), "payoff_col": np.zeros((2, 3))},
        {"payoff_row": np.zeros(2), "payoff_col": np.zeros(2)},
        {"payoff_row": [[np.nan, 0], [0, 0]], "payoff_col": np.zeros((2, 2))},
        {"payoff_row": np.zeros((2, 2)), "payoff_col": np.zeros((2, 2)), "noise": 1.5},
        {
            "payoff_row": np.zeros((2, 2)),
            "payoff_col": np.zeros((2, 2)),
            "action_names": (["a"], ["b", "c"]),
        },
    ],
)
def test_matrix_game_validation(kwargs):
    with pytest.raises(ValueError):
        MatrixGameEnv(**kwargs)


# ------------------------------------------------------- Prisoner's Dilemma
def test_ipd_payoffs():
    env = IteratedPrisonersDilemma()
    assert env.payoffs(COOPERATE, COOPERATE) == (3.0, 3.0)
    assert env.payoffs(COOPERATE, DEFECT) == (0.0, 5.0)
    assert env.payoffs(DEFECT, COOPERATE) == (5.0, 0.0)
    assert env.payoffs(DEFECT, DEFECT) == (1.0, 1.0)


def test_ipd_defection_dominates_in_stage_game():
    matrix = IteratedPrisonersDilemma().payoff_matrix(P0)
    assert np.all(matrix[DEFECT] > matrix[COOPERATE])


def test_ipd_lola_payoffs_are_valid():
    env = IteratedPrisonersDilemma(reward=-1, sucker=-3, temptation=0, punishment=-2)
    assert env.payoffs(COOPERATE, DEFECT) == (-3.0, 0.0)


@pytest.mark.parametrize(
    "payoffs",
    [
        {"reward": 3, "sucker": 0, "temptation": 2, "punishment": 1},  # T < R
        {"reward": 3, "sucker": 2, "temptation": 5, "punishment": 1},  # S > P
        {"reward": 3, "sucker": 0, "temptation": 7, "punishment": 1},  # 2R < T + S
    ],
)
def test_ipd_rejects_invalid_payoffs(payoffs):
    with pytest.raises(ValueError):
        IteratedPrisonersDilemma(**payoffs)


# ---------------------------------------------------------- Matching pennies
def test_matching_pennies_payoffs_are_zero_sum():
    env = IteratedMatchingPennies(stake=2.0)
    assert env.payoffs(HEADS, HEADS) == (2.0, -2.0)
    assert env.payoffs(TAILS, TAILS) == (2.0, -2.0)
    assert env.payoffs(HEADS, TAILS) == (-2.0, 2.0)
    assert env.payoffs(TAILS, HEADS) == (-2.0, 2.0)
    row, col = env.payoff_matrices
    np.testing.assert_array_equal(row + col, np.zeros((2, 2)))


def test_matching_pennies_has_no_pure_equilibrium():
    row, col = IteratedMatchingPennies().payoff_matrices
    for i, j in itertools.product(range(2), range(2)):
        is_equilibrium = row[i, j] >= row[:, j].max() and col[i, j] >= col[i, :].max()
        assert not is_equilibrium


@pytest.mark.parametrize("stake", [0.0, -1.0, float("inf")])
def test_matching_pennies_rejects_invalid_stake(stake):
    with pytest.raises(ValueError):
        IteratedMatchingPennies(stake=stake)


# -------------------------------------------------------------------- Chicken
def test_chicken_payoffs():
    env = IteratedChicken()
    assert env.payoffs(SWERVE, SWERVE) == (0.0, 0.0)
    assert env.payoffs(SWERVE, STRAIGHT) == (-1.0, 1.0)
    assert env.payoffs(STRAIGHT, SWERVE) == (1.0, -1.0)
    assert env.payoffs(STRAIGHT, STRAIGHT) == (-10.0, -10.0)


def test_chicken_pure_equilibria_are_asymmetric():
    row, col = IteratedChicken().payoff_matrices
    equilibria = {
        (i, j)
        for i, j in itertools.product(range(2), range(2))
        if row[i, j] >= row[:, j].max() and col[i, j] >= col[i, :].max()
    }
    assert equilibria == {(SWERVE, STRAIGHT), (STRAIGHT, SWERVE)}


def test_chicken_rejects_prisoners_dilemma_ordering():
    with pytest.raises(ValueError):
        IteratedChicken(reward=3, sucker=0, temptation=5, punishment=1)
