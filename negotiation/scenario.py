"""Random buyer/seller scenarios with adjustable difficulty."""

from dataclasses import dataclass

import numpy as np

from negotiation.domain import BUSINESS_DOMAIN, Domain
from negotiation.preferences import Preferences

BUYER, SELLER = "buyer", "seller"
ROLES = (BUYER, SELLER)

# Issues where the buyer prefers the last value in the list (later payment).
# For every other issue the buyer prefers the first (low price, fast delivery, ...).
# The seller always prefers the opposite end.
BUYER_PREFERS_HIGH = {"payment"}

# Conflict levels used for the easy, medium and hard scenarios.
DIFFICULTIES = {"easy": 0.0, "medium": 0.5, "hard": 1.0}


@dataclass(frozen=True)
class Scenario:
    name: str
    domain: Domain
    buyer: Preferences
    seller: Preferences
    group: str = ""  # easy, medium, hard or anac; used to break down the results

    def preferences(self, role: str) -> Preferences:
        return self.buyer if role == BUYER else self.seller


def generate_scenario(seed: int, conflict: float, group: str = "") -> Scenario:
    """Create a random scenario on the business domain.

    conflict = 0: the buyer's most important issue is the seller's least
                  important one, so there are many trades that help both.
    conflict = 1: both sides care about the same issues, so one side's gain is
                  mostly the other side's loss.
    """
    rng = np.random.default_rng(seed)
    domain = BUSINESS_DOMAIN

    buyer_weights = rng.dirichlet(np.full(len(domain.issues), 1.5))
    seller_weights = conflict * buyer_weights + (1 - conflict) * _reverse_ranking(buyer_weights)

    buyer_values, seller_values = [], []
    for issue in domain.issues:
        rising = issue.name in BUYER_PREFERS_HIGH
        buyer_values.append(_monotone_scores(rng, len(issue.values), rising))
        seller_values.append(_monotone_scores(rng, len(issue.values), not rising))

    # Half of the buyers need a specific quantity instead of "as few as possible".
    if rng.random() < 0.5:
        volume = [issue.name for issue in domain.issues].index("volume")
        buyer_values[volume] = _target_scores(rng, len(domain.issues[volume].values))

    return Scenario(
        f"seed{seed}-conflict{conflict:g}",
        domain,
        Preferences(domain, buyer_weights, buyer_values, rng.uniform(0.2, 0.4)),
        Preferences(domain, seller_weights, seller_values, rng.uniform(0.2, 0.4)),
        group,
    )


def generate_scenarios(count: int, first_seed: int) -> list[Scenario]:
    """Scenarios that cycle through easy, medium and hard."""
    levels = list(DIFFICULTIES.items())
    scenarios = []
    for i in range(count):
        group, conflict = levels[i % len(levels)]
        scenarios.append(generate_scenario(first_seed + i, conflict, group))
    return scenarios


def _reverse_ranking(weights: np.ndarray) -> np.ndarray:
    """Give the largest weight to the issue that had the smallest, and so on."""
    order = np.argsort(weights)
    reversed_weights = np.empty_like(weights)
    reversed_weights[order] = weights[order[::-1]]
    return reversed_weights


def _monotone_scores(rng, count: int, rising: bool) -> np.ndarray:
    """Scores from 0 to 1 that only go one way, with a random curve."""
    curve = np.exp(rng.uniform(-np.log(2), np.log(2)))
    scores = np.linspace(0, 1, count) ** curve
    return scores if rising else scores[::-1]


def _target_scores(rng, count: int) -> np.ndarray:
    """Scores that peak at one middle value and fall off on both sides."""
    peak = rng.integers(1, count - 1)
    distance = np.abs(np.arange(count) - peak)
    return 1 - distance / distance.max()
