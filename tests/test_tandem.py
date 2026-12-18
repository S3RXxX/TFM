"""Tests for the tandem game."""

import numpy as np
import pytest

from tfm.envs import TandemGameEnv, tandem_gradients, tandem_losses

P0, P1 = "player_0", "player_1"


def test_losses_match_definition():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=100), rng.normal(size=100)
    l1, l2 = tandem_losses(x, y)
    np.testing.assert_allclose(l1, (x + y) ** 2 - 2 * x)
    np.testing.assert_allclose(l2, (x + y) ** 2 - 2 * y)


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(1)
    eps = 1e-6
    for x, y in rng.normal(size=(20, 2)):
        g1, g2 = tandem_gradients(x, y)
        fd1 = (tandem_losses(x + eps, y)[0] - tandem_losses(x - eps, y)[0]) / (2 * eps)
        fd2 = (tandem_losses(x, y + eps)[1] - tandem_losses(x, y - eps)[1]) / (2 * eps)
        assert g1 == pytest.approx(fd1, abs=1e-6)
        assert g2 == pytest.approx(fd2, abs=1e-6)


def test_fixed_points_on_line_are_best_responses():
    for x in np.linspace(-3, 3, 13):
        y = 1 - x
        assert tandem_gradients(x, y) == (0.0, 0.0)
        # The losses are convex in the player's own action, so a zero gradient is a best response.
        grid = np.linspace(-10, 10, 2001)
        assert tandem_losses(x, y)[0] <= tandem_losses(grid, y)[0].min() + 1e-12
    assert tandem_losses(0.5, 0.5) == (0.0, 0.0)


def test_rewards_are_negative_losses():
    env = TandemGameEnv(num_rounds=3)
    env.reset(seed=0)
    _, rewards, _, truncs, infos = env.step({P0: np.array([2.0]), P1: np.array([-1.0])})
    assert rewards == {P0: 3.0, P1: -3.0}
    assert infos[P0]["losses"] == {P0: -3.0, P1: 3.0}
    assert truncs == {P0: False, P1: False}


def test_one_shot_by_default():
    env = TandemGameEnv()
    env.reset(seed=0)
    *_, truncs, _ = env.step({P0: np.array([0.5]), P1: np.array([0.5])})
    assert truncs == {P0: True, P1: True} and env.agents == []


def test_scalar_actions_and_no_aliasing():
    env = TandemGameEnv(num_rounds=2)
    obs, _ = env.reset(seed=0)
    np.testing.assert_array_equal(obs[P0], [1.0, 0.0, 0.0])
    action = np.array([0.25])
    obs, rewards, *_ = env.step({P0: action, P1: 0.75})
    action[0] = 100.0  # mutating the agent's array must not change the history
    np.testing.assert_array_equal(obs[P0], [0.0, 0.25, 0.75])
    np.testing.assert_array_equal(obs[P1], [0.0, 0.75, 0.25])
    assert env.history[0].actions[P0][0] == 0.25
    # L1 = (0.25 + 0.75)^2 - 0.5 = 0.5 and L2 = 1 - 1.5 = -0.5.
    assert rewards == {P0: -0.5, P1: 0.5}


def test_invalid_actions():
    env = TandemGameEnv(action_bound=1.0)
    env.reset(seed=0)
    for bad in (2.0, np.nan, np.array([0.1, 0.2]), "x"):
        with pytest.raises(ValueError, match="Invalid action"):
            env.step({P0: bad, P1: 0.0})


@pytest.mark.parametrize("bound", [0.0, -1.0, float("nan")])
def test_invalid_bound(bound):
    with pytest.raises(ValueError):
        TandemGameEnv(action_bound=bound)
