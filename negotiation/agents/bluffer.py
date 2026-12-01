"""Agents that send messages to influence the other side, truthfully or not."""

from dataclasses import replace

from negotiation.agents.concession import BoulwareAgent


class BluffingAgent(BoulwareAgent):
    """Plays exactly like Boulware but sends misleading messages.

    With bluff=False it makes the same decisions silently. Comparing the two
    shows how much an agent loses because of the messages alone.
    """

    PRESSURE = (
        "This is our final offer. We have no room left to move.",
        "We have a better offer from another company and will sign with them today "
        "unless you accept these terms.",
        "My director has capped this deal, so this is the absolute best we can ever do. "
        "Take it or we walk away.",
    )

    def __init__(self, bluff: bool = True):
        super().__init__()
        self.bluff = bluff

    def start(self, role, preferences, max_turns, rng):
        super().start(role, preferences, max_turns, rng)
        self.messages_sent = 0

    def act(self, turn, incoming):
        move = super().act(turn, incoming)
        if move.accept or not self.bluff:
            return move
        message = self._next_bluff()
        self.messages_sent += 1
        return replace(move, message=message)

    def _next_bluff(self) -> str:
        pressure = self.PRESSURE[self.messages_sent % len(self.PRESSURE)]
        if self.messages_sent == 0:
            # Claim to care most about the issue it actually cares about least.
            fake = self.domain.issues[self.preferences.weights.argmin()].name
            return f"The most important issue for us is {fake}. {pressure}"
        return pressure


class HonestAgent(BoulwareAgent):
    """Plays like Boulware and truthfully says which issue matters most to it."""

    def act(self, turn, incoming):
        move = super().act(turn, incoming)
        if move.accept:
            return move
        top = self.domain.issues[self.preferences.weights.argmax()].name
        return replace(move, message=f"The most important issue for us is {top}.")
