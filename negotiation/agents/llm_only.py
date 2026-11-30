"""Agent where the language model makes every decision itself."""

from negotiation.agents.base import Agent
from negotiation.llm import LLM, object_schema
from negotiation.session import Move

SYSTEM = """You are a professional negotiator representing the {role} in a business deal.
Get the best deal you can for your own side, as measured by your points table.

Rules:
- The two sides take turns. On your turn you either accept the other side's last offer or make a new offer covering every issue.
- The negotiation ends with no deal if nobody has accepted after {max_turns} turns in total.
- No deal is worth {reservation:.0f} points to you, so a deal below that is worse than walking away.
- The other side has its own points table, which you cannot see.

Your points table (a deal's score is the sum over all issues, at most 100):
{points}

Reply with your decision, your offer, and a message of one to three sentences to the other side. If you accept, the offer field is ignored."""


class LLMAgent(Agent):
    """Told its preferences in the prompt; chooses its own offers and messages.

    There are deliberately no safety checks on what it accepts or offers. How
    well the model decides on its own is what the experiments measure.
    """

    def __init__(self, llm: LLM):
        self.llm = llm

    def start(self, role, preferences, max_turns, rng):
        super().start(role, preferences, max_turns, rng)
        self.transcript: list[str] = []
        self.system = SYSTEM.format(
            role=role,
            max_turns=max_turns,
            reservation=100 * preferences.reservation,
            points=self._points_table(),
        )
        offer = {
            issue.name: {"type": "string", "enum": list(issue.values)}
            for issue in self.domain.issues
        }
        self.schema = object_schema(
            {
                "decision": {"type": "string", "enum": ["accept", "offer"]},
                "offer": object_schema(offer),
                "message": {"type": "string"},
            }
        )

    def act(self, turn, incoming):
        if incoming:
            self._record("Them", incoming)
        history = "\n".join(self.transcript) or "(nothing yet, you go first)"
        prompt = (
            f"Negotiation so far:\n{history}\n\n"
            f"It is turn {turn + 1} of {self.max_turns}, and it is your turn."
        )
        answer = self.llm.complete(self.system, prompt, self.schema)
        if answer["decision"] == "accept" and incoming:
            return Move(accept=True, message=answer["message"])
        move = Move(offer=self.domain.parse(answer["offer"]), message=answer["message"])
        self._record("You", move)
        return move

    def _record(self, speaker: str, move: Move) -> None:
        terms = ", ".join(f"{k}: {v}" for k, v in self.domain.describe(move.offer).items())
        message = f' "{move.message}"' if move.message else ""
        self.transcript.append(f"{speaker}: [{terms}]{message}")

    def _points_table(self) -> str:
        lines = []
        for issue, weight, scores in zip(
            self.domain.issues, self.preferences.weights, self.preferences.values
        ):
            options = ", ".join(
                f"{value} = {100 * weight * score:.0f}"
                for value, score in zip(issue.values, scores)
            )
            lines.append(f"- {issue.name}: {options}")
        return "\n".join(lines)
