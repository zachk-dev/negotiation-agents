"""Bayesian model of what the opponent cares about.

Based on Hindriks and Tykhonov (2008). Each hypothesis is one complete guess:
  - a ranking of the issues from most to least important, and
  - for each issue, whether the opponent likes low values, high values, or
    something in the middle.
Every offer makes some hypotheses more likely and others less likely.
"""

from functools import lru_cache
from itertools import permutations, product
from math import factorial

import numpy as np

from negotiation.domain import Domain, Outcome

# With 5 issues there are 5! rankings * 3^5 shapes = 29,160 hypotheses. Bigger
# domains use a random sample of this many instead.
MAX_HYPOTHESES = 30_000

# The opponent is assumed to start at utility 1 and drop by this much by the deadline.
ASSUMED_CONCESSION = 0.4
# How far (standard deviation) real offers may be from that assumption.
OFFER_NOISE = 0.12

# How much more likely a hypothesis becomes if it ranks first the issue that the
# opponent claims is its priority. Kept small because the claim may be a lie.
CLAIM_LIKELIHOOD_RATIO = 1.5


class OpponentModel:
    def __init__(self, domain: Domain):
        self.domain = domain
        self._weights, self._shapes = _hypotheses(domain)
        self._shape_scores = [_shape_scores(len(issue.values)) for issue in domain.issues]
        self._log_posterior = np.zeros(len(self._weights))
        self._seen_offers: set[Outcome] = set()
        self._heard_claims: set[str] = set()

    def observe_offer(self, offer: Outcome, time: float) -> None:
        """Bayes' rule: P(h | offer) is proportional to P(offer | h) * P(h).

        An offer is likely under h if h gives it about the utility we expect
        the opponent to ask for at this time (0 = start, 1 = deadline).
        Repeating an offer adds no new information, so repeats are skipped.
        """
        if offer in self._seen_offers:
            return
        self._seen_offers.add(offer)

        utilities = np.zeros(len(self._weights))
        for issue, value in enumerate(offer):
            scores = self._shape_scores[issue][:, value]
            utilities += self._weights[:, issue] * scores[self._shapes[:, issue]]
        expected = 1 - ASSUMED_CONCESSION * time
        self._log_posterior -= (utilities - expected) ** 2 / (2 * OFFER_NOISE**2)

    def observe_claim(self, issue_name: str) -> None:
        """Weak evidence from the opponent saying which issue matters most to it.

        Each issue only counts once, so repeating a lie does not make it stronger.
        """
        if issue_name in self._heard_claims:
            return
        self._heard_claims.add(issue_name)
        issue = [i.name for i in self.domain.issues].index(issue_name)
        ranked_first = self._weights.argmax(axis=1) == issue
        self._log_posterior += np.log(CLAIM_LIKELIHOOD_RATIO) * ranked_first

    @property
    def posterior(self) -> np.ndarray:
        """Probability of each hypothesis."""
        probabilities = np.exp(self._log_posterior - self._log_posterior.max())
        return probabilities / probabilities.sum()

    def expected_weights(self) -> np.ndarray:
        """Average guess of how much each issue matters to the opponent."""
        return self.posterior @ self._weights

    def expected_utilities(self) -> np.ndarray:
        """Average guess of the opponent's utility for every row of domain.outcomes."""
        posterior = self.posterior
        total = np.zeros(len(self.domain.outcomes))
        for issue, column in enumerate(self.domain.outcomes.T):
            # Combine all hypotheses that give this issue the same shape.
            weight_per_shape = np.bincount(
                self._shapes[:, issue], posterior * self._weights[:, issue], minlength=3
            )
            total += (weight_per_shape @ self._shape_scores[issue])[column]
        return total


def _shape_scores(count: int) -> np.ndarray:
    """Rows: prefers low, prefers high, prefers the middle. Columns: issue values."""
    rising = np.linspace(0, 1, count)
    middle = 1 - np.abs(2 * rising - 1)
    return np.array([rising[::-1], rising, middle / middle.max() if middle.max() else rising])


@lru_cache(maxsize=32)
def _hypotheses(domain: Domain) -> tuple[np.ndarray, np.ndarray]:
    """Issue weights and shape index per hypothesis, one row each."""
    count = len(domain.issues)
    # Weights by rank, e.g. 5/15, 4/15, 3/15, 2/15, 1/15 for five issues.
    rank_weights = np.arange(count, 0, -1) / (count * (count + 1) / 2)

    if factorial(count) * 3**count <= MAX_HYPOTHESES:
        rankings = np.array(list(permutations(range(count))))
        shapes = np.array(list(product(range(3), repeat=count)))
        ranking_rows = np.repeat(rankings, len(shapes), axis=0)
        shape_rows = np.tile(shapes, (len(rankings), 1))
    else:
        rng = np.random.default_rng(0)
        ranking_rows = rng.permuted(np.tile(np.arange(count), (MAX_HYPOTHESES, 1)), axis=1)
        shape_rows = rng.integers(3, size=(MAX_HYPOTHESES, count))
    return rank_weights[ranking_rows], shape_rows
