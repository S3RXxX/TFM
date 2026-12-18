"""Tests for the Agent interface, its wrappers and run_episode."""

import numpy as np
import pytest

from tfm.agents import Agent, PolicyAgent, StrategyAgent
from tfm.envs import IteratedPrisonersDilemma, SequentialUltimatumGameEnv, make
from tfm.evaluation import run_episode
from tfm.opponents import STRATEGIES, TitForTat, make_strategy, play_episode

P0, P1 = "player_0", "player_1"


@pytest.mark.parametrize("name_0", sorted(STRATEGIES))
@pytest.mark.parametrize("name_1", ["tft", "random", "gtft", "wsls"])
def test_run_episode_with_strategy_agents_matches_play_episode(name_0, name_1):
    """Both runners use the same seeding scheme, so the episodes must be identical."""
    env = IteratedPrisonersDilemma(num_rounds=60, noise=0.1)
    reference = play_episode(env, {P0: make_strategy(name_0), P1: make_strategy(name_1)}, seed=9)
    agents = {P0: StrategyAgent(make_strategy(name_0)), P1: StrategyAgent(make_strategy(name_1))}
    outcome = run_episode(env, agents, seed=9)
    executed = np.array([[r[P0], r[P1]] for r in outcome.round_actions])
    np.testing.assert_array_equal(executed, reference.actions)
    assert outcome.returns == {P0: reference.returns[0], P1: reference.returns[1]}
    assert outcome.num_steps == 60


def test_policy_agent_is_seeded_and_receives_observation_and_info():
    seen = []

    def policy(observation, info, rng):
        seen.append((observation.copy(), dict(info)))
        return int(rng.integers(2))

    def actions(seed):
        agent = PolicyAgent(policy, name="coin")
        agent.reset(seed=seed, agent_id=P0)
        return [agent.act(np.zeros(5), {}) for _ in range(50)]

    assert actions(1) == actions(1) and actions(1) != actions(2)
    assert PolicyAgent(policy, name="coin").name == "coin"
    with pytest.raises(TypeError):
        PolicyAgent("not callable")

    env = make("ipd", num_rounds=3)
    seen.clear()
    run_episode(env, {P0: PolicyAgent(policy), P1: PolicyAgent(policy)}, seed=0)
    assert len(seen) == 6
    assert seen[0][0].shape == env.observation_space(P0).shape
    assert seen[0][1] == {"round": 0}


def test_strategy_agent_needs_executed_actions():
    agent = StrategyAgent(TitForTat())
    agent.reset(seed=0, agent_id=P0)
    assert agent.act(np.zeros(5), {}) == 0
    with pytest.raises(ValueError, match="info\\['actions'\\]"):
        agent.observe(0, 0.0, np.zeros(5), {"round": 1}, False)
    with pytest.raises(ValueError, match="Cannot find"):
        agent.observe(0, 0.0, np.zeros(5), {"actions": {P1: 0, "player_2": 1}}, False)
    with pytest.raises(TypeError):
        StrategyAgent("tft")
    assert StrategyAgent(TitForTat()).name == "tft"
    assert StrategyAgent(TitForTat(), name="custom").name == "custom"


def test_run_episode_validation():
    env = make("ipd")
    agent = StrategyAgent(TitForTat())
    with pytest.raises(ValueError, match="exactly"):
        run_episode(env, {P0: agent})
    with pytest.raises(ValueError, match="own Agent"):
        run_episode(env, {P0: agent, P1: agent})


def test_run_episode_in_sequential_ultimatum_with_masks():
    def fair(observation, info, rng):
        if info["action_mask"].sum() == 1:
            return 0  # WAIT
        if info["phase"] == "propose":
            return 5
        offer_level = int(np.argmax(observation[4:15]))
        return int(offer_level >= 3)

    env = SequentialUltimatumGameEnv(num_rounds=4)
    outcome = run_episode(env, {P0: PolicyAgent(fair), P1: PolicyAgent(fair)}, seed=0)
    assert outcome.num_steps == 8
    assert outcome.returns == {P0: 2.0, P1: 2.0}  # four accepted 50/50 splits
    assert len(outcome.round_actions) == 4


class CountingAgent(Agent):
    name = "counter"

    def _on_reset(self, seed):
        self.steps = 0
        self.dones = []

    def act(self, observation, info):
        return 0

    def observe(self, action, reward, observation, info, done):
        self.steps += 1
        self.dones.append(done)


def test_custom_agent_receives_every_step_and_done_flag():
    agents = {P0: CountingAgent(), P1: CountingAgent()}
    run_episode(make("chicken", num_rounds=4), agents, seed=0)
    for seat, agent in agents.items():
        assert agent.agent_id == seat and agent.steps == 4
        assert agent.dones == [False, False, False, True]
