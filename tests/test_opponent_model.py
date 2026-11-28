import numpy as np
import pytest

from negotiation.agents.bayesian import BayesianAgent
from negotiation.agents.concession import BoulwareAgent, ConcederAgent
from negotiation.domain import BUSINESS_DOMAIN, Domain, Issue
from negotiation.opponent_model import MAX_HYPOTHESES, OpponentModel
from negotiation.scenario import generate_scenarios
from negotiation.session import run_session

PRICE = 0


def test_prior_is_uniform_and_posterior_sums_to_one():
    model = OpponentModel(BUSINESS_DOMAIN)
    assert len(model.posterior) == 29160
    assert np.allclose(model.posterior, 1 / 29160)
    model.observe_offer((4, 4, 3, 3, 0), 0.0)
    assert model.posterior.sum() == pytest.approx(1)


def test_update_matches_bayes_rule_by_hand():
    """One issue with two values: the only question is which value they like."""
    domain = Domain("tiny", (Issue("price", ("low", "high")),))
    model = OpponentModel(domain)
    model.observe_offer((1,), 0.0)
    # Offering "high" at the start rules out "prefers low" (utility 0, expected 1).
    likelihood = np.exp(-((np.array([0, 1, 1]) - 1.0) ** 2) / (2 * 0.12**2))
    assert np.allclose(model.posterior, likelihood / likelihood.sum())


def test_learns_direction_from_offers():
    """A seller that keeps asking for a high price probably likes high prices."""
    model = OpponentModel(BUSINESS_DOMAIN)
    for turn, offer in enumerate([(4, 4, 3, 3, 0), (4, 3, 3, 3, 0), (4, 2, 3, 2, 0)]):
        model.observe_offer(offer, turn / 10)
    utilities = model.expected_utilities()
    by_price = [utilities[BUSINESS_DOMAIN.outcomes[:, PRICE] == v].mean() for v in range(5)]
    assert by_price[4] > by_price[0]
    assert model.expected_weights()[PRICE] > model.expected_weights()[1]


def test_expected_utilities_match_direct_sum():
    model = OpponentModel(BUSINESS_DOMAIN)
    model.observe_offer((4, 2, 3, 3, 0), 0.1)
    row = 1234
    outcome = BUSINESS_DOMAIN.outcomes[row]
    direct = sum(
        model._weights[:, i] * model._shape_scores[i][model._shapes[:, i], outcome[i]]
        for i in range(5)
    )
    assert model.expected_utilities()[row] == pytest.approx(model.posterior @ direct)


def test_repeated_offers_and_claims_count_once():
    model = OpponentModel(BUSINESS_DOMAIN)
    model.observe_offer((4, 4, 3, 3, 0), 0.0)
    model.observe_claim("price")
    before = model.posterior
    model.observe_offer((4, 4, 3, 3, 0), 0.5)
    model.observe_claim("price")
    assert np.array_equal(before, model.posterior)


def test_large_domains_use_a_sample():
    domain = Domain("big", tuple(Issue(str(i), ("a", "b", "c")) for i in range(7)))
    model = OpponentModel(domain)
    assert len(model.posterior) == MAX_HYPOTHESES
    assert np.allclose(model.expected_weights().sum(), 1)


def test_model_predicts_real_opponents_better_than_chance():
    correlations = []
    for seed, scenario in enumerate(generate_scenarios(30, first_seed=500)):
        agent = BayesianAgent()
        run_session(scenario, agent, BoulwareAgent(), seed=seed)
        guess = agent.opponent_model.expected_utilities()
        correlations.append(np.corrcoef(guess, scenario.seller.all_utilities)[0, 1])
    assert np.mean(correlations) > 0.7


def test_opponent_model_gives_better_joint_deals():
    """Same concession schedule, with and without the model."""
    from negotiation.agents.concession import TimeDependentAgent

    def welfare(make_agent):
        total = 0
        for seed, scenario in enumerate(generate_scenarios(30, first_seed=500)):
            result = run_session(scenario, make_agent(), ConcederAgent(), seed=seed)
            total += result.utility(scenario, "buyer") + result.utility(scenario, "seller")
        return total

    assert welfare(BayesianAgent) > welfare(lambda: TimeDependentAgent(0.5))
