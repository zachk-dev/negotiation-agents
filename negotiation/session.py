"""The negotiation itself: two agents take turns until a deal or the deadline."""

from dataclasses import dataclass

import numpy as np

from negotiation.domain import Outcome
from negotiation.scenario import BUYER, ROLES, SELLER, Scenario

DEFAULT_MAX_TURNS = 20  # 10 turns for each side


@dataclass(frozen=True)
class Move:
    """One turn: accept the other side's last offer, or make a new one."""

    accept: bool = False
    offer: Outcome | None = None
    message: str = ""


@dataclass(frozen=True)
class Event:
    """A move, recorded with who made it and when."""

    turn: int
    role: str
    move: Move


@dataclass(frozen=True)
class SessionResult:
    agreement: Outcome | None
    turns: int
    history: tuple[Event, ...]

    def utility(self, scenario: Scenario, role: str) -> float:
        """What this side ended up with. No deal is worth its reservation value."""
        preferences = scenario.preferences(role)
        if self.agreement is None:
            return preferences.reservation
        return preferences.utility(self.agreement)


def run_session(
    scenario: Scenario,
    buyer,
    seller,
    seed: int = 0,
    max_turns: int = DEFAULT_MAX_TURNS,
    first: str = BUYER,
) -> SessionResult:
    """Run one negotiation. Each agent only ever sees its own preferences."""
    agents = {BUYER: buyer, SELLER: seller}
    for index, role in enumerate(ROLES):
        rng = np.random.default_rng([seed, index])
        agents[role].start(role, scenario.preferences(role), max_turns, rng)

    order = (first, SELLER if first == BUYER else BUYER)
    history: list[Event] = []
    agreement = None

    for turn in range(max_turns):
        role = order[turn % 2]
        incoming = history[-1].move if history else None
        move = agents[role].act(turn, incoming)
        _check_move(move, incoming, scenario)
        history.append(Event(turn, role, move))
        if move.accept:
            agreement = incoming.offer
            break

    for agent in agents.values():
        agent.finish(agreement)
    return SessionResult(agreement, len(history), tuple(history))


def _check_move(move: Move, incoming: Move | None, scenario: Scenario) -> None:
    if move.accept:
        if incoming is None:
            raise ValueError("cannot accept before any offer has been made")
        return
    sizes = [len(issue.values) for issue in scenario.domain.issues]
    valid = (
        move.offer is not None
        and len(move.offer) == len(sizes)
        and all(0 <= index < size for index, size in zip(move.offer, sizes))
    )
    if not valid:
        raise ValueError(f"invalid offer: {move.offer}")
