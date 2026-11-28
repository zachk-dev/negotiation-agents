import pytest

from negotiation.agents.concession import BoulwareAgent, ConcederAgent, RandomAgent
from negotiation.scenario import ROLES, generate_scenarios
from negotiation.session import Move, run_session

SCENARIOS = generate_scenarios(30, first_seed=0)


@pytest.mark.parametrize("buyer", [RandomAgent, BoulwareAgent, ConcederAgent])
@pytest.mark.parametrize("seller", [RandomAgent, BoulwareAgent, ConcederAgent])
def test_baselines_never_end_below_their_reservation(buyer, seller):
    for seed, scenario in enumerate(SCENARIOS):
        result = run_session(scenario, buyer(), seller(), seed=seed)
        for role in ROLES:
            assert result.utility(scenario, role) >= scenario.preferences(role).reservation


def test_boulware_holds_out_longer_than_conceder(rng):
    boulware, conceder = BoulwareAgent(), ConcederAgent()
    for agent in (boulware, conceder):
        agent.start("buyer", SCENARIOS[0].buyer, 20, rng)
    assert boulware.next_target(0) == conceder.next_target(0) == 1
    assert all(boulware.next_target(t) > conceder.next_target(t) for t in range(1, 19))
    assert boulware.next_target(19) == pytest.approx(SCENARIOS[0].buyer.reservation)


def test_offers_are_worth_at_least_the_target(rng):
    agent = BoulwareAgent()
    agent.start("buyer", SCENARIOS[0].buyer, 20, rng)
    for target in (1.0, 0.9, 0.6, 0.4):
        assert agent.preferences.utility(agent.choose_offer(target)) >= target - 1e-9


def test_last_turn_accepts_any_deal_above_reservation(rng):
    preferences = SCENARIOS[0].buyer
    agent = BoulwareAgent()
    agent.start("buyer", preferences, 20, rng)
    just_enough = agent.choose_offer(preferences.reservation)
    assert not agent.act(10, Move(offer=just_enough)).accept
    assert agent.act(19, Move(offer=just_enough)).accept


def test_same_seed_gives_the_same_negotiation():
    results = [run_session(SCENARIOS[1], RandomAgent(), BoulwareAgent(), seed=5) for _ in range(2)]
    assert results[0] == results[1]
