"""Tests for the fixed-strategy opponents."""

import itertools

import numpy as np
import pytest

from tfm.envs import IteratedChicken, IteratedPrisonersDilemma, UltimatumGameEnv, make
from tfm.envs.matrix_game import MatrixGameEnv
from tfm.opponents import (
    STRATEGIES,
    AlwaysCooperate,
    AlwaysDefect,
    GenerousTitForTat,
    GrimTrigger,
    MemoryOneStrategy,
    RandomStrategy,
    SuspiciousTitForTat,
    TitForTat,
    TitForTwoTats,
    WinStayLoseShift,
    make_strategy,
    play_episode,
)

C, D = 0, 1
P0, P1 = "player_0", "player_1"


def drive(strategy, opponent_actions, own_actions=None):
    """Feed a scripted opponent to ``strategy``; return the strategy's chosen actions.

    If ``own_actions`` is given, those (instead of the chosen ones) are reported
    as the strategy's executed actions, to simulate execution errors.
    """
    strategy.reset(seed=0)
    chosen = []
    for t, opponent in enumerate(opponent_actions):
        action = strategy.act()
        chosen.append(action)
        executed = action if own_actions is None else own_actions[t]
        strategy.observe(executed, opponent)
    return chosen


# ----------------------------------------- independent reference implementations
def ref_tft(own, opp):
    return C if not opp else opp[-1]


def ref_stft(own, opp):
    return D if not opp else opp[-1]


def ref_tf2t(own, opp):
    return D if opp[-2:] == [D, D] else C


def ref_grim(own, opp):
    return D if D in opp else C


def ref_wsls(own, opp):
    if not opp:
        return C
    return C if own[-1] == opp[-1] else D


REFERENCES = {
    TitForTat: ref_tft,
    SuspiciousTitForTat: ref_stft,
    TitForTwoTats: ref_tf2t,
    GrimTrigger: ref_grim,
    WinStayLoseShift: ref_wsls,
    AlwaysCooperate: lambda own, opp: C,
    AlwaysDefect: lambda own, opp: D,
}


@pytest.mark.parametrize("strategy_cls", list(REFERENCES), ids=lambda c: c.name)
def test_deterministic_strategies_match_reference(strategy_cls):
    """Compare with the reference on random opponents, including own execution errors."""
    reference = REFERENCES[strategy_cls]
    rng = np.random.default_rng(0)
    strategy = strategy_cls()
    for _ in range(200):
        length = int(rng.integers(1, 25))
        opponent = rng.integers(0, 2, size=length).tolist()
        errors = rng.random(length) < 0.2
        strategy.reset()
        own_executed = []
        for t in range(length):
            action = strategy.act()
            assert action == reference(own_executed, opponent[:t])
            executed = 1 - action if errors[t] else action
            strategy.observe(executed, opponent[t])
            own_executed.append(executed)


def test_all_exhaustive_short_histories_match_reference():
    """Every opponent sequence of length <= 6 (no execution errors)."""
    for length in range(7):
        for opponent in itertools.product((C, D), repeat=length):
            for strategy_cls, reference in REFERENCES.items():
                strategy = strategy_cls()
                chosen = drive(strategy, list(opponent))
                expected = []
                for t in range(length):
                    expected.append(reference(expected[:t], list(opponent[:t])))
                assert chosen == expected, (strategy_cls.name, opponent)


# ---------------------------------------------------- behaviour of each strategy
def test_tit_for_tat_copies_previous_action():
    assert drive(TitForTat(), [C, D, D, C, C]) == [C, C, D, D, C]


def test_suspicious_tit_for_tat_starts_with_defection():
    assert drive(SuspiciousTitForTat(), [C, C, D]) == [D, C, C]


def test_grim_trigger_never_forgives_and_resets():
    strategy = GrimTrigger()
    assert drive(strategy, [C, C, D, C, C, C]) == [C, C, C, D, D, D]
    assert strategy.triggered
    strategy.reset()
    assert not strategy.triggered and strategy.act() == C


def test_tit_for_two_tats_tolerates_single_defections():
    assert drive(TitForTwoTats(), [D, C, D, C, D, D, D, C, C]) == [C, C, C, C, C, C, D, D, C]


def test_wsls_against_all_defect_alternates():
    # CD (lose) -> D; DD (lose) -> C; ...
    assert drive(WinStayLoseShift(), [D] * 6) == [C, D, C, D, C, D]


def test_wsls_exploits_unconditional_cooperators_after_an_error():
    # After an accidental defection against AllC, DC is a "win", so WSLS keeps defecting.
    chosen = drive(WinStayLoseShift(), [C] * 5, own_actions=[C, D, D, D, D])
    assert chosen == [C, C, D, D, D]


def test_error_recovery_tft_echo_vs_wsls_recovery():
    """A single error makes two TFTs alternate defections; two WSLS recover in two rounds."""

    def self_play(strategy_cls, rounds=8, error_round=2):
        a, b = strategy_cls(), strategy_cls()
        a.reset(), b.reset()
        played = []
        for t in range(rounds):
            x, y = a.act(), b.act()
            if t == error_round:
                x = 1 - x  # player a makes an execution error
            a.observe(x, y)
            b.observe(y, x)
            played.append((x, y))
        return played

    tft = self_play(TitForTat)
    assert tft == [(C, C), (C, C), (D, C), (C, D), (D, C), (C, D), (D, C), (C, D)]
    wsls = self_play(WinStayLoseShift)
    assert wsls == [(C, C), (C, C), (D, C), (D, D), (C, C), (C, C), (C, C), (C, C)]


def test_generous_tft_forgives_at_the_right_rate():
    strategy = GenerousTitForTat(generosity=0.3)
    strategy.reset(seed=1)
    strategy.observe(C, C)
    assert strategy.cooperation_probability() == 1.0
    strategy.observe(C, D)
    assert strategy.cooperation_probability() == pytest.approx(0.3)

    chosen = drive(GenerousTitForTat(generosity=0.3), [D] * 20_000)
    forgiveness = np.mean(np.array(chosen[1:]) == C)
    assert abs(forgiveness - 0.3) < 0.015  # about 4.6 standard deviations
    assert drive(GenerousTitForTat(generosity=0.3), [C] * 50) == [C] * 50


def test_generous_tft_optimal_generosity():
    assert GenerousTitForTat.optimal_generosity(3, 0, 5, 1) == pytest.approx(1 / 3)
    # (R, S, T, P) = (3, 0, 4, 1): min(1 - 1/3, 2/3) = 2/3.
    assert GenerousTitForTat.optimal_generosity(3, 0, 4, 1) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        GenerousTitForTat.optimal_generosity(3, 0, 2, 1)


def test_random_strategy_rate_and_seeding():
    def actions(seed):
        strategy = RandomStrategy(p_cooperate=0.7)
        strategy.reset(seed=seed)
        result = []
        for _ in range(20_000):
            action = strategy.act()
            strategy.observe(action, C)
            result.append(action)
        return result

    first = actions(5)
    assert first == actions(5) and first != actions(6)
    assert abs(np.mean(np.array(first) == C) - 0.7) < 0.015


def test_deterministic_strategies_do_not_consume_random_numbers():
    for strategy_cls in REFERENCES:
        strategy = strategy_cls()
        strategy.reset(seed=0)
        state = strategy.rng.bit_generator.state
        drive_without_reset = [strategy.act() for _ in range(3)]
        assert len(drive_without_reset) == 3
        assert strategy.rng.bit_generator.state == state


# ---------------------------------------------------------------- memory-one
def test_memory_one_representations():
    expected = {
        AlwaysCooperate: (1, (1, 1, 1, 1)),
        AlwaysDefect: (0, (0, 0, 0, 0)),
        TitForTat: (1, (1, 0, 1, 0)),
        SuspiciousTitForTat: (0, (1, 0, 1, 0)),
        WinStayLoseShift: (1, (1, 0, 0, 1)),
    }
    for strategy_cls, (initial, probabilities) in expected.items():
        strategy = strategy_cls()
        assert strategy.initial == initial
        np.testing.assert_array_equal(strategy.probabilities, probabilities)
    gtft = GenerousTitForTat(0.25)
    np.testing.assert_array_equal(gtft.probabilities, (1, 0.25, 1, 0.25))


def test_memory_one_uses_own_perspective_outcome():
    # Cooperate only after DC (I defected, the opponent cooperated).
    strategy = MemoryOneStrategy(initial=0.0, probabilities=(0, 0, 1, 0))
    strategy.reset()
    for own, opponent, expected in [(C, C, D), (C, D, D), (D, C, C), (D, D, D)]:
        strategy.observe(own, opponent)
        assert strategy.act() == expected


@pytest.mark.parametrize(
    ("initial", "probabilities"),
    [(1.5, (1, 1, 1, 1)), (1, (1, 1, 1)), (1, (1, 1, 1, -0.1)), (np.nan, (1, 1, 1, 1))],
)
def test_memory_one_validation(initial, probabilities):
    with pytest.raises(ValueError):
        MemoryOneStrategy(initial, probabilities)


def test_observe_validates_actions():
    strategy = TitForTat()
    strategy.reset()
    with pytest.raises(ValueError):
        strategy.observe(2, C)
    with pytest.raises(ValueError):
        strategy.observe(C, -1)


def test_reset_clears_history():
    strategy = TitForTat()
    drive(strategy, [D, D])
    assert strategy.history
    strategy.reset()
    assert strategy.history == [] and strategy.act() == C


# --------------------------------------------------------------- registry
def test_registry():
    assert set(STRATEGIES) == {
        "all_c",
        "all_d",
        "random",
        "tft",
        "stft",
        "gtft",
        "tf2t",
        "grim",
        "wsls",
    }
    for name, strategy_cls in STRATEGIES.items():
        strategy = make_strategy(name)
        assert isinstance(strategy, strategy_cls) and strategy.name == name
    assert make_strategy("gtft", generosity=0.1).generosity == 0.1
    with pytest.raises(ValueError, match="Unknown strategy"):
        make_strategy("pavlov2")


# ------------------------------------------------------------ playing episodes
def episode(name_0, name_1, num_rounds=10, seed=0, **env_kwargs):
    env = IteratedPrisonersDilemma(num_rounds=num_rounds, **env_kwargs)
    strategies = {P0: make_strategy(name_0), P1: make_strategy(name_1)}
    return play_episode(env, strategies, seed=seed)


@pytest.mark.parametrize(
    ("pair", "returns"),
    [
        (("tft", "tft"), (30, 30)),  # 10 x R
        (("tft", "all_d"), (9, 14)),  # S + 9P vs T + 9P
        (("all_c", "all_d"), (0, 50)),  # 10 x S vs 10 x T
        (("grim", "all_d"), (9, 14)),
        (("tft", "stft"), (25, 25)),  # CD, DC, CD, ... five S and five T each
        (("wsls", "all_d"), (5, 30)),  # S, P, S, P, ...: 5 x 0 + 5 x 1; T, P, ...
        (("tf2t", "all_d"), (8, 18)),  # S, S, then P x 8; T, T, then P x 8
    ],
)
def test_known_ipd_returns(pair, returns):
    result = episode(*pair)
    np.testing.assert_array_equal(result.returns, returns)


def test_episode_result_shapes_and_rates():
    result = episode("tft", "all_d", num_rounds=10)
    assert result.actions.shape == result.intended_actions.shape == result.rewards.shape == (10, 2)
    np.testing.assert_allclose(result.cooperation_rates, [0.1, 0.0])
    np.testing.assert_allclose(result.mean_rewards, [0.9, 1.4])


def test_strategies_respond_to_executed_actions_under_noise():
    result = episode("tft", "all_c", num_rounds=500, seed=3, noise=0.1)
    assert np.any(result.actions != result.intended_actions)
    # TFT copies the opponent's *executed* previous action.
    np.testing.assert_array_equal(result.intended_actions[1:, 0], result.actions[:-1, 1])


def test_play_episode_is_reproducible():
    first = episode("gtft", "random", num_rounds=200, seed=11, noise=0.05)
    second = episode("gtft", "random", num_rounds=200, seed=11, noise=0.05)
    other = episode("gtft", "random", num_rounds=200, seed=12, noise=0.05)
    np.testing.assert_array_equal(first.actions, second.actions)
    assert not np.array_equal(first.actions, other.actions)


def test_play_episode_in_chicken():
    env = IteratedChicken(num_rounds=5)
    result = play_episode(env, {P0: TitForTat(), P1: AlwaysDefect()}, seed=0)
    # Swerve vs straight (S = -1), then crashes (P = -10).
    np.testing.assert_array_equal(result.returns, (-1 - 4 * 10, 1 - 4 * 10))


def test_play_episode_validation():
    strategies = {P0: TitForTat(), P1: TitForTat()}
    with pytest.raises(TypeError):
        play_episode(UltimatumGameEnv(), strategies)
    with pytest.raises(ValueError, match="two actions"):
        play_episode(MatrixGameEnv(np.zeros((3, 2)), np.zeros((3, 2))), strategies)
    with pytest.raises(ValueError, match="exactly"):
        play_episode(make("ipd"), {P0: TitForTat()})
    shared = TitForTat()
    with pytest.raises(ValueError, match="separate"):
        play_episode(make("ipd"), {P0: shared, P1: shared})
