import numpy as np
import pytest

from experiments.train import train
from negotiation.agents.concession import ConcederAgent
from negotiation.agents.qlearning import ACTIONS, PlannerAgent, QLearningAgent, QTable
from negotiation.scenario import generate_scenarios
from negotiation.session import Move, run_session


def test_update_rule():
    table = QTable(learning_rate=0.5)
    table.values[:] = 0
    table.values[1, 5, 0] = [0.2, 0.8, 0, 0, 0]
    table.update((0, 5, 0), 2, reward=0.0, next_state=(1, 5, 0))
    assert table.values[0, 5, 0, 2] == pytest.approx(0.5 * 0.8)
    table.update((0, 5, 0), 2, reward=1.0, next_state=None)
    assert table.values[0, 5, 0, 2] == pytest.approx(0.4 + 0.5 * (1.0 - 0.4))


def test_greedy_policy_picks_the_best_action(rng):
    table = QTable()
    table.values[0, 20, 0, 3] = 1
    assert all(table.choose((0, 20, 0), rng) == 3 for _ in range(20))


def test_demand_never_rises_or_drops_below_reservation(rng):
    table = QTable()
    table.values[..., len(ACTIONS) - 1] = 1  # always concede the most
    agent = QLearningAgent(table)
    preferences = generate_scenarios(1, 0)[0].buyer
    agent.start("buyer", preferences, 20, rng)
    targets = [agent.next_target(turn) for turn in range(0, 20, 2)]
    assert targets == sorted(targets, reverse=True)
    assert targets[-1] == pytest.approx(preferences.reservation)


def test_state_tracks_opponent_concession(rng):
    preferences = generate_scenarios(1, 0)[0].buyer
    agent = QLearningAgent(QTable())
    agent.start("buyer", preferences, 20, rng)
    outcomes = preferences.domain.outcomes
    worst = tuple(outcomes[preferences.all_utilities.argmin()])
    best = tuple(outcomes[preferences.all_utilities.argmax()])
    agent.observe(1, Move(offer=worst))
    assert agent._state(1)[2] == 0
    agent.observe(3, Move(offer=best))
    assert agent._state(3)[2] == 2


def test_playing_does_not_change_the_table_unless_training():
    table = QTable()
    scenario = generate_scenarios(1, 0)[0]
    before = table.values.copy()
    run_session(scenario, QLearningAgent(table), ConcederAgent())
    assert np.array_equal(before, table.values)
    run_session(scenario, QLearningAgent(table, training=True), ConcederAgent())
    assert not np.array_equal(before, table.values)


def test_training_improves_on_an_untrained_table():
    trained, _ = train(QLearningAgent, episodes=4000)

    def score(table):
        scenarios = generate_scenarios(60, first_seed=700)
        return np.mean(
            [
                run_session(s, QLearningAgent(table), ConcederAgent(), seed=i).utility(s, "buyer")
                for i, s in enumerate(scenarios)
            ]
        )

    untrained = QTable()
    untrained.values = np.random.default_rng(0).random(untrained.values.shape)
    assert score(trained) > score(untrained)


def test_planner_combines_both_parts(rng):
    agent = PlannerAgent(QTable())
    agent.start("seller", generate_scenarios(1, 0)[0].seller, 20, rng)
    before = agent.opponent_model.posterior
    agent.act(1, Move(offer=(0, 0, 0, 0, 3)))
    assert agent.first_received is not None
    assert not np.array_equal(before, agent.opponent_model.posterior)
