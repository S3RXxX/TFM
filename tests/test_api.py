"""API compliance tests shared by every environment."""

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test, parallel_seed_test

from tfm.envs import ENVIRONMENTS, make


def test_pettingzoo_parallel_api(env_name):
    parallel_api_test(make(env_name), num_cycles=300)


def test_pettingzoo_seed_determinism(env_name):
    parallel_seed_test(lambda: make(env_name))


def test_episode_length_and_spaces(env_name):
    env = make(env_name, num_rounds=7)
    obs, infos = env.reset(seed=1)
    assert env.agents == env.possible_agents == ["player_0", "player_1"]
    assert all(infos[a]["round"] == 0 for a in env.agents)
    for agent in env.agents:
        assert env.observation_space(agent).contains(obs[agent])
    for step in range(1, 8):
        actions = {a: env.action_space(a).sample() for a in env.agents}
        obs, rewards, terms, truncs, infos = env.step(actions)
        for agent in env.possible_agents:
            assert env.observation_space(agent).contains(obs[agent])
            assert isinstance(rewards[agent], float)
            assert terms[agent] is False
            assert truncs[agent] is (step == 7)
            assert infos[agent]["round"] == step
    assert env.agents == []
    assert len(env.history) == 7


def test_step_after_episode_end_raises(env_name):
    env = make(env_name, num_rounds=1)
    env.reset(seed=0)
    env.step({a: env.action_space(a).sample() for a in env.agents})
    with pytest.raises(RuntimeError):
        env.step({a: env.action_space(a).sample() for a in env.possible_agents})


def test_missing_or_unknown_actions_raise(env_name):
    env = make(env_name)
    env.reset(seed=0)
    action = env.action_space("player_0").sample()
    with pytest.raises(ValueError, match="Missing"):
        env.step({"player_0": action})
    with pytest.raises(ValueError, match="not live"):
        env.step({"player_0": action, "player_1": action, "player_2": action})


def test_reset_clears_history(env_name):
    env = make(env_name, num_rounds=3)
    first_obs, _ = env.reset(seed=0)
    env.step({a: env.action_space(a).sample() for a in env.agents})
    obs, _ = env.reset()
    assert env.round == 0 and env.history == []
    for agent in env.possible_agents:
        np.testing.assert_array_equal(obs[agent], first_obs[agent])


def test_memory_zero_and_two(env_name):
    for memory in (0, 2):
        env = make(env_name, memory=memory, num_rounds=4)
        obs, _ = env.reset(seed=0)
        while env.agents:
            for agent in env.possible_agents:
                assert env.observation_space(agent).contains(obs[agent])
            obs, *_ = env.step({a: env.action_space(a).sample() for a in env.agents})


@pytest.mark.parametrize("kwargs", [{"num_rounds": 0}, {"num_rounds": 2.5}, {"memory": -1}])
def test_invalid_common_arguments(env_name, kwargs):
    with pytest.raises(ValueError):
        make(env_name, **kwargs)


def test_render(env_name):
    env = make(env_name, render_mode="ansi")
    env.reset(seed=0)
    assert "no rounds played" in env.render()
    env.step({a: env.action_space(a).sample() for a in env.agents})
    assert env.render().startswith("Round 1/")
    with pytest.raises(ValueError):
        make(env_name, render_mode="human")


def test_unknown_environment():
    with pytest.raises(ValueError, match="Unknown environment"):
        make("mario_kart")
    assert set(ENVIRONMENTS) == {"ipd", "matching_pennies", "chicken", "ultimatum", "tandem"}
