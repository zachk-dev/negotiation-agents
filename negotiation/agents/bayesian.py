"""Agent that learns what the opponent wants and offers deals it should like."""

import numpy as np

from negotiation.agents.concession import TimeDependentAgent, to_outcome
from negotiation.opponent_model import OpponentModel


class OpponentModelMixin:
    """Adds a Bayesian opponent model to any TargetAgent."""

    def start(self, role, preferences, max_turns, rng):
        super().start(role, preferences, max_turns, rng)
        self.opponent_model = OpponentModel(preferences.domain)

    def observe(self, turn, incoming):
        super().observe(turn, incoming)
        self.opponent_model.observe_offer(incoming.offer, turn / (self.max_turns - 1))

    def choose_offer(self, target):
        """Out of all deals that reach our target, pick the opponent's favourite."""
        utilities = self.preferences.all_utilities
        good_enough = np.flatnonzero(utilities >= min(target, utilities.max()) - 1e-9)
        opponent_utilities = self.opponent_model.expected_utilities()[good_enough]
        return to_outcome(self.domain.outcomes[good_enough[opponent_utilities.argmax()]])


class BayesianAgent(OpponentModelMixin, TimeDependentAgent):
    """Fairly tough concession schedule, with offers chosen by the opponent model."""

    def __init__(self, e: float = 0.5):
        super().__init__(e)
