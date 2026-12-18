"""Tests for the round-robin tournament."""

import csv
import math

import numpy as np
import pytest

from tfm.agents import Agent
from tfm.envs import SequentialUltimatumGameEnv, UltimatumGameEnv, make
from tfm.evaluation import (
    LEARNED,
    STATIC,
    Participant,
    run_round_robin,
    static_participants,
)


def ipd(num_rounds=10, **kwargs):
    return lambda: make("ipd", num_rounds=num_rounds, **kwargs)


# Policies reading the memory-one IPD observation [first_round, CC, CD, DC, DD].
def tft_from_observation(observation, info, rng):
    if observation[0] == 1:
        return 0
    joint = int(np.argmax(observation[1:5]))  # own * 2 + opponent
    return joint % 2  # copy the opponent's last action


def always_defect_policy(observation, info, rng):
    return 1


def test_known_payoff_matrix():
    participants = static_participants(["all_c", "all_d", "tft", "grim"])
    result = run_round_robin(ipd(10), participants, seed=0)
    # Mean reward per round over 10 rounds, (R, S, T, P) = (3, 0, 5, 1).
    expected = np.array(
        [
            # all_c  all_d  tft   grim
            [3.0, 0.0, 3.0, 3.0],  # all_c
            [5.0, 1.0, 1.4, 1.4],  # all_d: T + 9P = 14 against tft / grim
            [3.0, 0.9, 3.0, 3.0],  # tft:   S + 9P = 9 against all_d
            [3.0, 0.9, 3.0, 3.0],  # grim
        ]
    )
    np.testing.assert_allclose(result.payoff_matrix(), expected)
    np.testing.assert_allclose(
        result.cooperation_matrix(),
        [[1, 1, 1, 1], [0, 0, 0, 0], [1, 0.1, 1, 1], [1, 0.1, 1, 1]],
    )
    scores = result.scores()
    assert scores["all_c"] == pytest.approx(9 / 4)
    assert scores["all_d"] == pytest.approx(8.8 / 4)
    assert [name for name, _ in result.ranking()] == ["tft", "grim", "all_c", "all_d"]
    assert result.scores(exclude_self=True)["all_c"] == pytest.approx(6 / 3)


def test_every_ordered_pair_and_repetition_is_played():
    participants = static_participants(["all_c", "tft", "random"])
    result = run_round_robin(ipd(5), participants, repetitions=4, seed=0)
    assert len(result.records) == 3 * 3 * 4
    pairs = {(r.player_0, r.player_1) for r in result.records}
    assert pairs == {(a, b) for a in ["all_c", "tft", "random"] for b in ["all_c", "tft", "random"]}
    assert sorted({r.repetition for r in result.records}) == [0, 1, 2, 3]
    assert len({r.seed for r in result.records}) == len(result.records)

    no_self = run_round_robin(ipd(5), participants, repetitions=2, self_play=False, seed=0)
    assert len(no_self.records) == 3 * 2 * 2
    assert np.all(np.isnan(np.diag(no_self.payoff_matrix())))
    assert not np.any(np.isnan(no_self.payoff_matrix()[~np.eye(3, dtype=bool)]))


def test_results_are_averaged_over_both_seats():
    # Matching pennies is asymmetric: player_0 wins on a match, player_1 on a mismatch.
    # all_c always plays heads (0) and all_d tails (1): they never match, so player_1
    # always wins (+1) and player_0 always loses (-1), whoever sits where.
    participants = static_participants(["all_c", "all_d"])
    result = run_round_robin(lambda: make("matching_pennies", num_rounds=10), participants)
    np.testing.assert_allclose(result.payoff_matrix()[0, 1], 0.0)
    np.testing.assert_allclose(result.payoff_matrix()[1, 0], 0.0)
    # In self-play the coins always match: player_0 gets +1 and player_1 -1, averaging 0.
    np.testing.assert_allclose(np.diag(result.payoff_matrix()), [0.0, 0.0])
    returns = {(r.player_0, r.player_1): r.returns for r in result.records}
    assert returns[("all_c", "all_d")] == (-10.0, 10.0)
    assert returns[("all_d", "all_c")] == (-10.0, 10.0)


def test_learned_and_static_agents_in_all_combinations():
    participants = static_participants(["all_c", "all_d", "tft"]) + [
        Participant.from_policy("learned_tft", tft_from_observation),
        Participant.from_policy("learned_defector", always_defect_policy),
    ]
    result = run_round_robin(ipd(10), participants, seed=0)
    names = result.names
    assert result.groups == {
        "all_c": STATIC,
        "all_d": STATIC,
        "tft": STATIC,
        "learned_tft": LEARNED,
        "learned_defector": LEARNED,
    }
    assert len(result.records) == 25  # every ordered pair, learned and static, plus self-play
    matrix = result.payoff_matrix()
    # The observation-based TFT behaves exactly like the fixed TFT, and the learned
    # defector exactly like AllD, against everybody.
    tft, learned_tft = names.index("tft"), names.index("learned_tft")
    all_d, defector = names.index("all_d"), names.index("learned_defector")
    np.testing.assert_allclose(matrix[learned_tft], matrix[tft])
    np.testing.assert_allclose(matrix[:, learned_tft], matrix[:, tft])
    np.testing.assert_allclose(matrix[defector], matrix[all_d])

    groups = result.group_payoffs()
    assert set(groups) == {
        (LEARNED, LEARNED),
        (LEARNED, STATIC),
        (STATIC, LEARNED),
        (STATIC, STATIC),
    }
    learned = [names.index("learned_tft"), defector]
    static = [names.index("all_c"), all_d, tft]
    for (group_a, group_b), rows, cols in [
        ((LEARNED, STATIC), learned, static),
        ((STATIC, LEARNED), static, learned),
        ((LEARNED, LEARNED), learned, learned),
        ((STATIC, STATIC), static, static),
    ]:
        assert groups[(group_a, group_b)] == pytest.approx(matrix[np.ix_(rows, cols)].mean())
    # learned vs static by hand: learned_tft vs (all_c, all_d, tft) gets 3, 0.9, 3;
    # the defector gets 5, 1, 1.4.
    assert groups[(LEARNED, STATIC)] == pytest.approx(((3 + 0.9 + 3) + (5 + 1 + 1.4)) / 6)
    excluded = result.group_payoffs(exclude_self=True)[(LEARNED, LEARNED)]
    assert excluded == pytest.approx(
        (matrix[learned_tft, defector] + matrix[defector, learned_tft]) / 2
    )


def test_learned_agents_only_in_a_game_without_fixed_strategies():
    def make_policy(offer_level, min_accept_level):
        def policy(observation, info, rng):
            if info["action_mask"].sum() == 1:
                return 0  # WAIT
            if info["phase"] == "propose":
                return offer_level
            return int(np.argmax(observation[4:15]) >= min_accept_level)

        return policy

    participants = [
        Participant.from_policy("fair", make_policy(5, 3)),
        Participant.from_policy("greedy", make_policy(1, 0)),
    ]
    # Two rounds with alternating roles: each player proposes once.
    result = run_round_robin(lambda: SequentialUltimatumGameEnv(num_rounds=2), participants)
    # fair vs greedy: fair's 0.5 offer is accepted (0.5 each); greedy's 0.1 offer is
    # rejected (0 each) -> 0.25 per round each. fair vs fair: 0.5 per round.
    # greedy vs greedy: 0.9 + 0.1 over two rounds -> 0.5 per round.
    np.testing.assert_allclose(result.payoff_matrix(), [[0.5, 0.25], [0.25, 0.5]])
    assert np.all(np.isnan(result.cooperation_matrix()))


def test_reproducibility():
    participants = static_participants(["random", "gtft", "wsls"])
    first = run_round_robin(ipd(50, noise=0.05), participants, repetitions=3, seed=7)
    second = run_round_robin(ipd(50, noise=0.05), participants, repetitions=3, seed=7)
    other = run_round_robin(ipd(50, noise=0.05), participants, repetitions=3, seed=8)
    assert first.records == second.records
    assert first.records != other.records


def test_from_strategy_options():
    participant = Participant.from_strategy("gtft", name="gtft_0.1", generosity=0.1)
    agent = participant.make_agent()
    assert participant.name == agent.name == "gtft_0.1"
    assert participant.group == STATIC
    assert agent.strategy.generosity == 0.1
    assert participant.make_agent() is not agent  # fresh agent every time
    with pytest.raises(ValueError, match="Unknown strategy"):
        Participant.from_strategy("pavlov2")
    assert len(static_participants()) == 9


def test_validation():
    tft = Participant.from_strategy("tft")
    with pytest.raises(ValueError, match="unique"):
        run_round_robin(ipd(), [tft, Participant.from_strategy("tft")])
    with pytest.raises(ValueError, match="repetitions"):
        run_round_robin(ipd(), [tft], repetitions=0)
    with pytest.raises(ValueError, match="Not enough"):
        run_round_robin(ipd(), [tft], self_play=False)
    with pytest.raises(ValueError, match="two-action matrix game"):
        run_round_robin(lambda: UltimatumGameEnv(), [tft])
    with pytest.raises(TypeError, match="Agent"):
        run_round_robin(ipd(), [Participant("bad", make_agent=lambda: "agent")])

    class NotAnEnv:
        pass

    with pytest.raises(ValueError, match="two-player"):
        run_round_robin(NotAnEnv, [tft])


def test_custom_agent_subclass_can_participate():
    class Alternator(Agent):
        name = "alternator"

        def _on_reset(self, seed):
            self.next_action = 0

        def act(self, observation, info):
            action = self.next_action
            self.next_action = 1 - action
            return action

    participants = [Participant("alternator", Alternator, group=LEARNED)]
    participants += static_participants(["all_c"])
    result = run_round_robin(ipd(10), participants, seed=0)
    # Against all_c: alternating C, D gives (3 + 5) / 2 = 4 per round.
    assert result.payoff_matrix()[0, 1] == pytest.approx(4.0)
    assert result.cooperation_matrix()[0, 1] == pytest.approx(0.5)


def test_exports(tmp_path):
    participants = static_participants(["tft", "all_d"]) + [
        Participant.from_policy("learned_tft", tft_from_observation)
    ]
    result = run_round_robin(ipd(10), participants, repetitions=2, seed=0)
    rows = result.to_rows()
    assert len(rows) == 3 * 3 * 2
    assert rows[0]["group_0"] == STATIC

    result.save_csv(tmp_path / "out")
    with open(tmp_path / "out" / "matches.csv") as file:
        saved = list(csv.DictReader(file))
    assert len(saved) == len(rows)
    assert float(saved[0]["mean_reward_0"]) == rows[0]["mean_reward_0"]
    with open(tmp_path / "out" / "payoff_matrix.csv") as file:
        matrix_rows = list(csv.reader(file))
    assert matrix_rows[0] == ["row_vs_column", "tft", "all_d", "learned_tft"]
    np.testing.assert_allclose(
        [[float(v) for v in row[1:]] for row in matrix_rows[1:]], result.payoff_matrix()
    )

    table = result.format_table()
    assert "learned_tft" in table and "[learned]" in table and "[static]" in table
    assert not math.isnan(result.scores()["tft"])
