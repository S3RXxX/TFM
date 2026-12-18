"""API compliance tests shared by every environment."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import data_equivalence
from pettingzoo.test import parallel_api_test, parallel_seed_test

from tfm.envs import ENVIRONMENTS, make

NOISY = {"ipd", "matching_pennies", "chicken"}


def sample_actions(env, infos):
    """Random valid actions, respecting action masks when the environment provides them."""
    return {
        agent: env.action_space(agent).sample(mask=infos[agent].get("action_mask"))
        for agent in env.agents
    }


def test_pettingzoo_parallel_api(env_name):
    parallel_api_test(make(env_name), num_cycles=300)


def test_pettingzoo_seed_determinism(env_name):
    # PettingZoo's parallel seed test samples actions without action masks.
    _, infos = make(env_name).reset(seed=0)
    if any("action_mask" in info for info in infos.values()):
        pytest.skip("uses action masks; covered by test_seed_determinism_with_masks")
    parallel_seed_test(lambda: make(env_name))


def test_seed_determinism_with_masks(env_name):
    """Same seeds (environment and action sampling) must give identical episodes."""

    def run(seed):
        env = make(env_name, num_rounds=20, noise=0.1) if env_name in NOISY else make(env_name)
        obs, infos = env.reset(seed=seed)
        for i, agent in enumerate(env.possible_agents):
            env.action_space(agent).seed(seed + 100 * i)
        trace = [(obs, infos)]
        while env.agents:
            outputs = env.step(sample_actions(env, infos))
            infos = outputs[4]
            trace.append(outputs)
        return trace

    first, second, other = run(3), run(3), run(4)
    assert data_equivalence(first, second)
    assert len(first) > 1
    assert not data_equivalence(first, other)


def test_episode_length_and_spaces(env_name):
    env = make(env_name, num_rounds=7)
    stages = env.stages_per_round
    obs, infos = env.reset(seed=1)
    assert env.agents == env.possible_agents == ["player_0", "player_1"]
    assert all(infos[a]["round"] == 0 for a in env.agents)
    for agent in env.agents:
        assert env.observation_space(agent).contains(obs[agent])
    num_steps = 7 * stages
    for step in range(1, num_steps + 1):
        obs, rewards, terms, truncs, infos = env.step(sample_actions(env, infos))
        for agent in env.possible_agents:
            assert env.observation_space(agent).contains(obs[agent])
            assert isinstance(rewards[agent], float)
            assert terms[agent] is False
            assert truncs[agent] is (step == num_steps)
            assert infos[agent]["round"] == step // stages
    assert env.agents == []
    assert len(env.history) == 7


def test_step_after_episode_end_raises(env_name):
    env = make(env_name, num_rounds=1)
    _, infos = env.reset(seed=0)
    while env.agents:
        *_, infos = env.step(sample_actions(env, infos))
    with pytest.raises(RuntimeError):
        env.step({a: env.action_space(a).sample() for a in env.possible_agents})


def test_missing_or_unknown_actions_raise(env_name):
    env = make(env_name)
    _, infos = env.reset(seed=0)
    actions = sample_actions(env, infos)
    with pytest.raises(ValueError, match="Missing"):
        env.step({"player_0": actions["player_0"]})
    with pytest.raises(ValueError, match="not live"):
        env.step({**actions, "player_2": actions["player_0"]})


def test_reset_clears_history(env_name):
    env = make(env_name, num_rounds=3)
    first_obs, first_infos = env.reset(seed=0)
    infos = first_infos
    for _ in range(env.stages_per_round):
        *_, infos = env.step(sample_actions(env, infos))
    assert len(env.history) == 1
    obs, infos = env.reset()
    assert env.round == 0 and env.history == []
    for agent in env.possible_agents:
        np.testing.assert_array_equal(obs[agent], first_obs[agent])
        assert infos[agent].keys() == first_infos[agent].keys()


def test_memory_zero_and_two(env_name):
    for memory in (0, 2):
        env = make(env_name, memory=memory, num_rounds=4)
        obs, infos = env.reset(seed=0)
        while env.agents:
            for agent in env.possible_agents:
                assert env.observation_space(agent).contains(obs[agent])
            obs, _, _, _, infos = env.step(sample_actions(env, infos))


@pytest.mark.parametrize("kwargs", [{"num_rounds": 0}, {"num_rounds": 2.5}, {"memory": -1}])
def test_invalid_common_arguments(env_name, kwargs):
    with pytest.raises(ValueError):
        make(env_name, **kwargs)


def test_render(env_name):
    env = make(env_name, render_mode="ansi")
    _, infos = env.reset(seed=0)
    assert "no rounds played" in env.render()
    for _ in range(env.stages_per_round):
        *_, infos = env.step(sample_actions(env, infos))
    assert env.render().startswith("Round 1/")
    with pytest.raises(ValueError):
        make(env_name, render_mode="human")


def test_unknown_environment():
    with pytest.raises(ValueError, match="Unknown environment"):
        make("mario_kart")
    assert set(ENVIRONMENTS) == {
        "ipd",
        "matching_pennies",
        "chicken",
        "ultimatum",
        "ultimatum_sequential",
        "tandem",
    }
