import json

import pytest

from demo.game import HumanGame, make_scenario, watch
from demo.server import Demo
from negotiation.agents.bluffer import BluffingAgent
from negotiation.agents.concession import BoulwareAgent
from negotiation.agents.hybrid import HybridAgent
from negotiation.registry import OFFLINE_AGENTS

SCENARIO = make_scenario(1, "medium")


def best_terms(role):
    preferences = SCENARIO.preferences(role)
    return SCENARIO.domain.describe(SCENARIO.domain.outcomes[preferences.all_utilities.argmax()])


def test_agent_accepts_its_perfect_deal():
    game = HumanGame(HybridAgent(), SCENARIO, "buyer", seed=0)
    state = game.play(False, best_terms("seller"), "")
    assert state["reply"]["accept"]
    assert state["result"]["agreement"] == best_terms("seller")
    with pytest.raises(ValueError):
        game.play(False, best_terms("seller"), "")


def test_human_can_accept_and_secrets_stay_hidden_until_the_end():
    game = HumanGame(HybridAgent(), SCENARIO, "buyer", seed=0)
    with pytest.raises(ValueError):
        game.play(True, None, "")
    state = game.play(False, best_terms("buyer"), "Price is our top priority")
    assert state["result"] is None
    final = game.play(True, None, "")
    assert final["result"]["agreement"] == state["reply"]["offer"]


def test_stubborn_human_runs_out_of_time():
    game = HumanGame(BoulwareAgent(), SCENARIO, "seller", seed=0)
    turns = 0
    while not game.over:
        state = game.play(False, best_terms("seller"), "")
        turns += 1
    assert turns == 10
    # Boulware may take a poor deal on the last turn, but never one below its limit.
    if game.agreement:
        assert SCENARIO.buyer.utility(game.agreement) >= SCENARIO.buyer.reservation
    else:
        assert state["result"]["point"] is None


def test_watch_returns_the_whole_game():
    game = watch(HybridAgent, BluffingAgent, SCENARIO, seed=1)
    assert [m["role"] for m in game["moves"][:2]] == ["buyer", "seller"]
    assert game["moves"][0]["thinking"] and not game["moves"][1]["thinking"]


def test_everything_sent_to_the_page_is_valid_json():
    demo = Demo(OFFLINE_AGENTS)
    new = demo.new({"agent": "hybrid", "role": "buyer", "difficulty": "easy", "seed": "3"})
    moved = demo.move({"id": new["id"], "accept": False, "offer": best_terms("buyer")})
    watched = demo.watch({"buyer": "hybrid", "seller": "random", "difficulty": "hard", "seed": 2})
    json.dumps([demo.options({}), new, moved, watched])
