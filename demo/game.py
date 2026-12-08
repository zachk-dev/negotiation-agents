"""Game logic behind the demo page, separate from the web server."""

import numpy as np

from negotiation.agents.base import Agent
from negotiation.analysis import compute_benchmarks, outcome_point
from negotiation.registry import AgentFactory
from negotiation.scenario import BUYER, DIFFICULTIES, ROLES, SELLER, Scenario, generate_scenario
from negotiation.session import DEFAULT_MAX_TURNS, Move, run_session


def other(role: str) -> str:
    return SELLER if role == BUYER else BUYER


def describe_thinking(agent: Agent) -> dict | None:
    """What an agent with an opponent model currently believes about the other side."""
    model = getattr(agent, "opponent_model", None)
    if model is None:
        return None
    names = [issue.name for issue in agent.domain.issues]
    return {"beliefs": dict(zip(names, model.expected_weights().tolist()))}


def describe_preferences(scenario: Scenario, role: str) -> dict:
    """Points table for one side, out of 100."""
    preferences = scenario.preferences(role)
    return {
        "reservation": 100 * preferences.reservation,
        "weights": dict(
            zip([i.name for i in scenario.domain.issues], preferences.weights.tolist())
        ),
        "points": {
            issue.name: (100 * weight * scores).tolist()
            for issue, weight, scores in zip(
                scenario.domain.issues, preferences.weights, preferences.values
            )
        },
    }


def describe_result(scenario: Scenario, agreement) -> dict:
    """Everything shown once a game is over, including both sides' secrets."""
    benchmarks = compute_benchmarks(scenario)
    frontier = benchmarks.pareto[benchmarks.pareto[:, 0].argsort()]
    return {
        "agreement": scenario.domain.describe(agreement) if agreement else None,
        "point": outcome_point(scenario, agreement) if agreement else None,
        "pareto": frontier.tolist(),
        "nash": benchmarks.nash.tolist(),
        "preferences": {role: describe_preferences(scenario, role) for role in ROLES},
    }


def make_scenario(seed: int, difficulty: str) -> Scenario:
    return generate_scenario(seed, DIFFICULTIES[difficulty], difficulty)


def describe_domain(scenario: Scenario) -> list[dict]:
    return [{"name": i.name, "values": list(i.values)} for i in scenario.domain.issues]


class HumanGame:
    """A person negotiating against one agent. The person always goes first."""

    def __init__(self, agent: Agent, scenario: Scenario, human_role: str, seed: int):
        self.agent, self.scenario, self.human_role = agent, scenario, human_role
        self.agent_role = other(human_role)
        self.turn = 0
        self.last_offer = None  # the agent's latest offer
        self.agreement = None
        self.over = False
        agent.start(
            self.agent_role,
            scenario.preferences(self.agent_role),
            DEFAULT_MAX_TURNS,
            np.random.default_rng(seed),
        )

    def start_info(self) -> dict:
        return {
            "role": self.human_role,
            "max_turns": DEFAULT_MAX_TURNS,
            "issues": describe_domain(self.scenario),
            "you": describe_preferences(self.scenario, self.human_role),
        }

    def play(self, accept: bool, terms: dict[str, str] | None, message: str) -> dict:
        """Make the person's move and return the agent's reply."""
        if self.over:
            raise ValueError("this negotiation is already over")
        if accept:
            if self.last_offer is None:
                raise ValueError("there is no offer to accept yet")
            return self._end(self.last_offer, None)

        offer = self.scenario.domain.parse(terms)
        reply = self.agent.act(self.turn + 1, Move(offer=offer, message=message))
        self.turn += 2
        if reply.accept:
            return self._end(offer, reply)
        self.last_offer = reply.offer
        if self.turn >= DEFAULT_MAX_TURNS:
            return self._end(None, reply)
        return self._state(reply)

    def _end(self, agreement, reply: Move | None) -> dict:
        self.over, self.agreement = True, agreement
        self.agent.finish(agreement)
        return self._state(reply) | {"result": describe_result(self.scenario, agreement)}

    def _state(self, reply: Move | None) -> dict:
        return {
            "turn": self.turn,
            "reply": reply and describe_move(self.scenario, reply),
            "thinking": describe_thinking(self.agent),
            "result": None,
        }


def describe_move(scenario: Scenario, move: Move) -> dict:
    return {
        "accept": move.accept,
        "offer": scenario.domain.describe(move.offer) if move.offer else None,
        "message": move.message,
        "point": outcome_point(scenario, move.offer) if move.offer else None,
    }


class _Watched(Agent):
    """Passes everything through to an agent and notes its thinking after each move."""

    def __init__(self, agent: Agent):
        self.agent = agent
        self.thoughts: list[dict | None] = []

    def start(self, *args):
        self.agent.start(*args)

    def act(self, turn, incoming):
        move = self.agent.act(turn, incoming)
        self.thoughts.append(describe_thinking(self.agent))
        return move

    def finish(self, agreement):
        self.agent.finish(agreement)


def watch(buyer: AgentFactory, seller: AgentFactory, scenario: Scenario, seed: int) -> dict:
    """Play two agents against each other and return the whole game."""
    agents = {BUYER: _Watched(buyer()), SELLER: _Watched(seller())}
    result = run_session(scenario, agents[BUYER], agents[SELLER], seed=seed)
    thoughts = {role: iter(agent.thoughts) for role, agent in agents.items()}
    return {
        "issues": describe_domain(scenario),
        "moves": [
            {"role": event.role, "thinking": next(thoughts[event.role])}
            | describe_move(scenario, event.move)
            for event in result.history
        ],
        "result": describe_result(scenario, result.agreement),
    }
