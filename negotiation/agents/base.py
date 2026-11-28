"""The interface every agent follows."""

from abc import ABC, abstractmethod

import numpy as np

from negotiation.domain import Outcome
from negotiation.preferences import Preferences
from negotiation.session import Move


class Agent(ABC):
    def start(self, role: str, preferences: Preferences, max_turns: int, rng: np.random.Generator):
        """Called once before each negotiation. Resets anything learned about the opponent."""
        self.role = role
        self.preferences = preferences
        self.domain = preferences.domain
        self.max_turns = max_turns
        self.rng = rng

    @abstractmethod
    def act(self, turn: int, incoming: Move | None) -> Move:
        """Reply to the opponent's last move (None if going first)."""

    def finish(self, agreement: Outcome | None) -> None:
        """Called once when the negotiation ends."""
