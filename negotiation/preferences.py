"""How much one side likes each deal."""

from functools import cached_property

import numpy as np

from negotiation.domain import Domain, Outcome


class Preferences:
    """Weighted-sum utility from 0 (worst) to 1 (best).

    weights:     how much each issue matters; they sum to 1.
    values:      for each issue, a score from 0 to 1 for each possible value.
    reservation: the utility of walking away. A deal below this is a bad deal.
    """

    def __init__(self, domain: Domain, weights, values, reservation: float):
        self.domain = domain
        self.weights = np.asarray(weights, dtype=float)
        self.values = [np.asarray(v, dtype=float) for v in values]
        self.reservation = float(reservation)

        if not np.isclose(self.weights.sum(), 1):
            raise ValueError("weights must sum to 1")
        if [len(v) for v in self.values] != [len(i.values) for i in domain.issues]:
            raise ValueError("need one score per issue value")

    def utility(self, outcome: Outcome) -> float:
        scores = [table[index] for table, index in zip(self.values, outcome, strict=True)]
        return float(self.weights @ scores)

    @cached_property
    def all_utilities(self) -> np.ndarray:
        """Utility of every row of domain.outcomes."""
        columns = self.domain.outcomes.T
        return sum(
            weight * table[column]
            for weight, table, column in zip(self.weights, self.values, columns, strict=True)
        )
