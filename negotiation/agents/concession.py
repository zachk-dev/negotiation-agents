"""Agents that aim for a target utility each turn, and the simple baselines."""

from abc import abstractmethod

import numpy as np

from negotiation.agents.base import Agent
from negotiation.domain import Outcome
from negotiation.session import Move

# Offers are picked from deals worth between target and target + OFFER_BAND.
OFFER_BAND = 0.05


class RandomAgent(Agent):
    """Offers and accepts any deal that beats walking away."""

    def start(self, role, preferences, max_turns, rng):
        super().start(role, preferences, max_turns, rng)
        self.acceptable = np.flatnonzero(preferences.all_utilities >= preferences.reservation)

    def act(self, turn, incoming):
        if incoming and self.preferences.utility(incoming.offer) >= self.preferences.reservation:
            # Accept half the time so that games are not always over at once.
            if turn == self.max_turns - 1 or self.rng.random() < 0.5:
                return Move(accept=True)
        row = self.rng.choice(self.acceptable)
        return Move(offer=to_outcome(self.domain.outcomes[row]))


class TargetAgent(Agent):
    """Accepts anything worth at least its current target, otherwise counters.

    Subclasses decide how the target moves and which deal to offer.
    """

    def act(self, turn, incoming):
        if incoming:
            self.observe(turn, incoming)
        target = self.next_target(turn)
        if incoming:
            # Nobody can answer an offer made on the last turn, so on that turn
            # any deal that beats walking away is worth taking.
            last_turn = turn == self.max_turns - 1
            needed = self.preferences.reservation if last_turn else target
            if self.preferences.utility(incoming.offer) >= needed:
                return Move(accept=True)
        return Move(offer=self.choose_offer(target))

    def observe(self, turn: int, incoming: Move) -> None:
        """Learn from the opponent's move. Does nothing by default."""

    @abstractmethod
    def next_target(self, turn: int) -> float:
        """The utility to aim for this turn (never below the reservation value)."""

    def choose_offer(self, target: float) -> Outcome:
        """A random deal worth about the target."""
        utilities = self.preferences.all_utilities
        rows = np.flatnonzero((utilities >= target) & (utilities <= target + OFFER_BAND))
        if len(rows) == 0:  # nothing that close, so take the cheapest deal above the target
            enough = np.flatnonzero(utilities >= min(target, utilities.max()))
            rows = enough[[utilities[enough].argmin()]]
        return to_outcome(self.domain.outcomes[self.rng.choice(rows)])


class TimeDependentAgent(TargetAgent):
    """Concedes from 1 down to its reservation value as the deadline nears.

    target(t) = reservation + (1 - reservation) * (1 - t^(1/e)),  t from 0 to 1
    e < 1 holds out until the end; e > 1 gives in early (Faratin et al., 1998).
    """

    def __init__(self, e: float):
        self.e = e

    def next_target(self, turn):
        time = turn / (self.max_turns - 1)
        reservation = self.preferences.reservation
        return reservation + (1 - reservation) * (1 - time ** (1 / self.e))


class BoulwareAgent(TimeDependentAgent):
    """Tough: barely moves until the deadline is close."""

    def __init__(self):
        super().__init__(e=0.2)


class ConcederAgent(TimeDependentAgent):
    """Soft: makes most of its concessions early."""

    def __init__(self):
        super().__init__(e=2.0)


class TitForTatAgent(TargetAgent):
    """Concedes as much as the opponent has conceded to it (Faratin et al., 1998).

    The Q-learning agents never train against this one, so it shows how they do
    against a strategy they have not seen before.
    """

    def start(self, role, preferences, max_turns, rng):
        super().start(role, preferences, max_turns, rng)
        self.received: list[float] = []

    def observe(self, turn, incoming):
        self.received.append(self.preferences.utility(incoming.offer))

    def next_target(self, turn):
        conceded = max(self.received) - self.received[0] if self.received else 0.0
        return max(self.preferences.reservation, 1 - conceded)


def to_outcome(row) -> Outcome:
    return tuple(int(index) for index in row)
