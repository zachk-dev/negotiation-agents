import csv

import numpy as np
import pytest

from negotiation.agents.concession import TitForTatAgent
from negotiation.registry import OFFLINE_AGENTS
from negotiation.scenario import generate_scenarios
from negotiation.session import Move
from negotiation.stats import compare_agents, format_table, holm, mean_ci, summary_table
from negotiation.tournament import play_tournament, save_records

SCENARIOS = generate_scenarios(12, first_seed=0)
AGENTS = {name: OFFLINE_AGENTS[name] for name in ("random", "boulware", "conceder")}


@pytest.fixture(scope="module")
def records():
    return play_tournament(AGENTS, SCENARIOS)


def test_everyone_plays_everyone_in_both_roles(records):
    assert len(records) == 12 * 6 * 2
    boulware = {(r.opponent, r.role) for r in records if r.agent == "boulware"}
    assert boulware == {(o, r) for o in ("random", "conceder") for r in ("buyer", "seller")}


def test_each_game_is_recorded_from_both_sides(records):
    for first, second in zip(records[::2], records[1::2]):
        assert first.utility == second.opponent_utility
        assert first.welfare == second.welfare <= 1 + 1e-9


def test_workers_do_not_change_results(records):
    assert play_tournament(AGENTS, SCENARIOS, workers=4) == records


def test_summary_and_comparison(records):
    table = summary_table(records)
    assert {row["agent"] for row in table} == set(AGENTS)
    assert table[0]["utility"] >= table[-1]["utility"]
    assert "boulware" in format_table(table)
    comparison = compare_agents(records, "boulware", ["random"])[0]
    utilities = {row["agent"]: row["utility"] for row in table}
    assert comparison.difference == pytest.approx(utilities["boulware"] - utilities["random"])


def test_holm_by_hand():
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_mean_ci_contains_mean():
    mean, low, high = mean_ci(np.random.default_rng(0).normal(5, 1, 100))
    assert low < mean < high


def test_records_are_saved(records, tmp_path):
    save_records(records, tmp_path / "games.csv")
    with open(tmp_path / "games.csv") as file:
        assert len(list(csv.DictReader(file))) == len(records)


def test_tit_for_tat_matches_the_opponents_concession(rng):
    preferences = SCENARIOS[0].buyer
    agent = TitForTatAgent()
    agent.start("buyer", preferences, 20, rng)
    ranked = preferences.domain.outcomes[np.argsort(preferences.all_utilities)]
    worst, better = tuple(ranked[0]), tuple(ranked[300])
    agent.observe(1, Move(offer=worst))
    assert agent.next_target(1) == 1
    agent.observe(3, Move(offer=better))
    conceded = preferences.utility(better) - preferences.utility(worst)
    assert agent.next_target(3) == pytest.approx(1 - conceded)
