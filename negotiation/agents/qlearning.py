"""Agents that learn how fast to concede with tabular Q-learning.

State:  (time left, how demanding I currently am, how much the opponent has conceded)
Action: how much to lower my demand this turn
Reward: 0 until the end, then the share of the possible gain I got
        (0 = no better than walking away, 1 = my perfect deal)
"""

from pathlib import Path

import numpy as np

from negotiation.agents.bayesian import OpponentModelMixin
from negotiation.agents.concession import TargetAgent

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"

TIME_BUCKETS = 10
# "Demand" is the target as a share of the gain over walking away, in steps of 5%.
DEMAND_LEVELS = 20
# Opponent concession: none (below the first value), some, or a lot (above the second).
CONCESSION_EDGES = (0.05, 0.2)
# Each action lowers the demand by this many levels.
ACTIONS = (0, 1, 2, 4, 6)

State = tuple[int, int, int]


class QTable:
    """Q(state, action) values, with an epsilon-greedy policy and the learning rule."""

    def __init__(self, learning_rate: float = 0.1):
        # Start optimistic so that every action gets tried.
        self.values = np.full(
            (TIME_BUCKETS, DEMAND_LEVELS + 1, len(CONCESSION_EDGES) + 1, len(ACTIONS)), 0.5
        )
        self.learning_rate = learning_rate
        self.epsilon = 0.0  # chance of a random action; only above 0 during training

    def choose(self, state: State, rng: np.random.Generator) -> int:
        if self.epsilon and rng.random() < self.epsilon:
            return int(rng.integers(len(ACTIONS)))
        return int(self.values[state].argmax())

    def update(self, state: State, action: int, reward: float, next_state: State | None) -> None:
        """Q(s,a) += learning_rate * (reward + max Q(s',.) - Q(s,a)). No discounting."""
        future = 0.0 if next_state is None else self.values[next_state].max()
        error = reward + future - self.values[state][action]
        self.values[state][action] += self.learning_rate * error

    def save(self, name: str) -> None:
        MODELS_DIR.mkdir(exist_ok=True)
        np.save(MODELS_DIR / f"{name}.npy", self.values)

    @classmethod
    def load(cls, name: str) -> "QTable":
        path = MODELS_DIR / f"{name}.npy"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python -m experiments.train")
        table = cls()
        table.values = np.load(path)
        return table


class QLearningAgent(TargetAgent):
    """Learned concession, random choice among deals worth the target."""

    model_name = "qlearning"

    def __init__(self, table: QTable | None = None, training: bool = False):
        self.table = table if table is not None else QTable.load(self.model_name)
        self.training = training

    def start(self, role, preferences, max_turns, rng):
        super().start(role, preferences, max_turns, rng)
        self.demand = DEMAND_LEVELS
        self.first_received = None
        self.last_received = None
        self.previous = None  # (state, action) of my last turn

    def observe(self, turn, incoming):
        super().observe(turn, incoming)
        self.last_received = self.preferences.utility(incoming.offer)
        if self.first_received is None:
            self.first_received = self.last_received

    def next_target(self, turn):
        state = self._state(turn)
        if self.training and self.previous:
            self.table.update(*self.previous, reward=0.0, next_state=state)
        action = self.table.choose(state, self.rng)
        self.previous = (state, action)
        self.demand = max(0, self.demand - ACTIONS[action])
        reservation = self.preferences.reservation
        return reservation + (1 - reservation) * self.demand / DEMAND_LEVELS

    def finish(self, agreement):
        if self.training and self.previous:
            reward = 0.0
            if agreement is not None:
                reservation = self.preferences.reservation
                reward = (self.preferences.utility(agreement) - reservation) / (1 - reservation)
            self.table.update(*self.previous, reward=reward, next_state=None)

    def _state(self, turn: int) -> State:
        conceded = 0.0
        if self.first_received is not None:
            conceded = self.last_received - self.first_received
        return (
            turn * TIME_BUCKETS // self.max_turns,
            self.demand,
            int(np.digitize(conceded, CONCESSION_EDGES)),
        )


class PlannerAgent(OpponentModelMixin, QLearningAgent):
    """Q-learning decides how much to concede, the Bayesian model decides which deal.

    This is the decision-making half of the hybrid agent.
    """

    model_name = "planner"
