"""The main idea of the project: a planner decides, a talker only talks."""

from dataclasses import replace

from negotiation.agents.qlearning import PlannerAgent, QTable
from negotiation.talkers import Talker, TemplateTalker


class HybridAgent(PlannerAgent):
    """Bayesian + Q-learning planner with a natural-language front end.

    Messages can affect the planner in one way only: if the other side says
    which issue it cares about most, that counts as weak evidence in the
    opponent model. Pressure such as "final offer" has no effect, because the
    target utility never depends on what is said.
    """

    def __init__(self, talker: Talker | None = None, table: QTable | None = None):
        super().__init__(table)
        self.talker = talker or TemplateTalker()

    def observe(self, turn, incoming):
        super().observe(turn, incoming)
        claim = self.talker.read_priority(self.domain, incoming.message)
        if claim:
            self.opponent_model.observe_claim(claim)

    def act(self, turn, incoming):
        move = super().act(turn, incoming)
        incoming_message = incoming.message if incoming else ""
        message = self.talker.write(self.domain, self.role, move.offer, incoming_message)
        return replace(move, message=message)
