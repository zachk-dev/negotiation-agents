import numpy as np
import pytest

from negotiation.agents.base import Agent
from negotiation.analysis import compute_benchmarks, pareto_mask
from negotiation.domain import BUSINESS_DOMAIN
from negotiation.preferences import Preferences
from negotiation.scenario import generate_scenario
from negotiation.session import Move, run_session


class Scripted(Agent):
    """Plays a fixed list of moves."""

    def __init__(self, *moves):
        self.moves = list(moves)

    def act(self, turn, incoming):
        return self.moves.pop(0)


DEAL = (0, 0, 0, 0, 0)
OTHER_DEAL = (4, 4, 3, 3, 3)


def test_outcomes_lists_every_deal_once():
    outcomes = BUSINESS_DOMAIN.outcomes
    assert outcomes.shape == (5 * 5 * 4 * 4 * 4, 5)
    assert len(np.unique(outcomes, axis=0)) == len(outcomes)


def test_describe_and_parse_are_inverses():
    assert BUSINESS_DOMAIN.parse(BUSINESS_DOMAIN.describe((1, 2, 3, 0, 1))) == (1, 2, 3, 0, 1)


def test_all_utilities_matches_utility():
    buyer = generate_scenario(1, 0.5).buyer
    for row in (0, 17, 1599):
        outcome = tuple(BUSINESS_DOMAIN.outcomes[row])
        assert buyer.all_utilities[row] == pytest.approx(buyer.utility(outcome))


def test_preferences_reject_bad_weights():
    values = [np.linspace(0, 1, len(i.values)) for i in BUSINESS_DOMAIN.issues]
    with pytest.raises(ValueError):
        Preferences(BUSINESS_DOMAIN, [1, 1, 1, 1, 1], values, 0.3)


@pytest.mark.parametrize("conflict", [0.0, 0.5, 1.0])
def test_scenarios_span_zero_to_one_and_are_repeatable(conflict):
    for seed in range(20):
        scenario = generate_scenario(seed, conflict)
        for preferences in (scenario.buyer, scenario.seller):
            assert preferences.weights.sum() == pytest.approx(1)
            assert preferences.all_utilities.max() == pytest.approx(1)
            assert preferences.all_utilities.min() >= 0
        again = generate_scenario(seed, conflict)
        assert np.array_equal(scenario.buyer.weights, again.buyer.weights)


def test_easy_scenarios_have_more_room_for_trades_than_hard_ones():
    def mean_welfare(conflict):
        return np.mean(
            [compute_benchmarks(generate_scenario(s, conflict)).best_welfare for s in range(50)]
        )

    assert mean_welfare(0.0) > mean_welfare(0.5) > mean_welfare(1.0)


def test_pareto_mask_matches_brute_force():
    points = np.random.default_rng(0).random((200, 2)).round(1)
    unique = np.unique(points, axis=0)
    expected = [
        not any((q >= p).all() and (q > p).any() for q in unique) for p in unique
    ]
    assert pareto_mask(unique).tolist() == expected


def test_accepting_agrees_on_the_other_sides_offer():
    scenario = generate_scenario(0, 0.5)
    result = run_session(scenario, Scripted(Move(offer=DEAL)), Scripted(Move(accept=True)))
    assert result.agreement == DEAL
    assert result.turns == 2
    assert result.utility(scenario, "buyer") == pytest.approx(scenario.buyer.utility(DEAL))


def test_no_deal_is_worth_the_reservation_value():
    scenario = generate_scenario(0, 0.5)
    buyer = Scripted(Move(offer=DEAL), Move(offer=DEAL))
    seller = Scripted(Move(offer=OTHER_DEAL), Move(offer=OTHER_DEAL))
    result = run_session(scenario, buyer, seller, max_turns=4)
    assert result.agreement is None
    assert result.utility(scenario, "seller") == scenario.seller.reservation


def test_seller_can_go_first():
    result = run_session(
        generate_scenario(0, 0.5),
        Scripted(Move(accept=True)),
        Scripted(Move(offer=DEAL)),
        first="seller",
    )
    assert [event.role for event in result.history] == ["seller", "buyer"]


@pytest.mark.parametrize("move", [Move(accept=True), Move(), Move(offer=(9, 0, 0, 0, 0))])
def test_illegal_first_moves_are_rejected(move):
    with pytest.raises(ValueError):
        run_session(generate_scenario(0, 0.5), Scripted(move), Scripted())
