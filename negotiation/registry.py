"""All agents by name, for the experiments and the demo."""

from collections.abc import Callable

from negotiation.agents.base import Agent
from negotiation.agents.bayesian import BayesianAgent
from negotiation.agents.concession import (
    BoulwareAgent,
    ConcederAgent,
    RandomAgent,
    TitForTatAgent,
)
from negotiation.agents.hybrid import HybridAgent
from negotiation.agents.llm_only import LLMAgent
from negotiation.agents.qlearning import QLearningAgent
from negotiation.llm import LLM
from negotiation.talkers import LLMTalker

AgentFactory = Callable[[], Agent]

# Agents that work without a language model. The hybrid uses template messages here.
OFFLINE_AGENTS: dict[str, AgentFactory] = {
    "random": RandomAgent,
    "conceder": ConcederAgent,
    "boulware": BoulwareAgent,
    "titfortat": TitForTatAgent,
    "bayesian": BayesianAgent,
    "qlearning": QLearningAgent,
    "hybrid": HybridAgent,
}


def agents_with_llm(llm: LLM) -> dict[str, AgentFactory]:
    """The offline agents plus the LLM-only agent, with the LLM also talking for the hybrid."""
    return {
        **OFFLINE_AGENTS,
        "hybrid": lambda: HybridAgent(LLMTalker(llm)),
        "llm": lambda: LLMAgent(llm),
    }


