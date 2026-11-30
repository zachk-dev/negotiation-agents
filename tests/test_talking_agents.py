import json

import numpy as np
import pytest

from negotiation.agents.bluffer import BluffingAgent
from negotiation.agents.hybrid import HybridAgent
from negotiation.agents.llm_only import LLMAgent
from negotiation.agents.qlearning import PlannerAgent
from negotiation.domain import BUSINESS_DOMAIN
from negotiation.llm import ClaudeLLM
from negotiation.scenario import generate_scenarios
from negotiation.session import Move, run_session
from negotiation.talkers import LLMTalker, TemplateTalker

SCENARIOS = generate_scenarios(12, first_seed=0)
DEAL = (2, 2, 1, 1, 1)


class ScriptedLLM:
    """Stands in for the language model: returns fixed answers and keeps the prompts."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []

    def complete(self, system, prompt, schema):
        self.prompts.append(f"{system}\n{prompt}")
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


def llm_answer(decision, offer=DEAL, message="Hello."):
    return {"decision": decision, "offer": BUSINESS_DOMAIN.describe(offer), "message": message}


def test_llm_agent_makes_the_offer_the_model_chose(rng):
    llm = ScriptedLLM(llm_answer("offer"))
    agent = LLMAgent(llm)
    agent.start("buyer", SCENARIOS[0].buyer, 20, rng)
    assert agent.act(0, None) == Move(offer=DEAL, message="Hello.")


def test_llm_agent_sees_the_messages_and_its_own_points(rng):
    llm = ScriptedLLM(llm_answer("accept"))
    agent = LLMAgent(llm)
    agent.start("seller", SCENARIOS[0].seller, 20, rng)
    move = agent.act(1, Move(offer=DEAL, message="This is our final offer."))
    assert move.accept
    assert "This is our final offer." in llm.prompts[0]
    assert "turn 2 of 20" in llm.prompts[0]
    best_price = 100 * SCENARIOS[0].seller.weights[0]
    assert f"$120 = {best_price:.0f}" in llm.prompts[0]


def test_llm_agent_cannot_accept_before_an_offer(rng):
    agent = LLMAgent(ScriptedLLM(llm_answer("accept")))
    agent.start("buyer", SCENARIOS[0].buyer, 20, rng)
    assert agent.act(0, None).offer == DEAL


def test_hybrid_decides_exactly_like_the_planner():
    """The talker changes the words, never the deal."""
    for seed, scenario in enumerate(SCENARIOS):
        talker = LLMTalker(ScriptedLLM({"message": "Nice to meet you.", "priority": "none"}))
        hybrid = run_session(scenario, HybridAgent(talker), BluffingAgent(), seed=seed)
        planner = run_session(scenario, PlannerAgent(), BluffingAgent(), seed=seed)
        assert hybrid.agreement == planner.agreement
        assert hybrid.turns == planner.turns
        assert hybrid.history[0].move.message == "Nice to meet you."


def test_pressure_does_not_change_the_hybrids_target(rng):
    targets = []
    for message in ("", BluffingAgent.PRESSURE[0]):
        agent = HybridAgent()
        agent.start("buyer", SCENARIOS[0].buyer, 20, np.random.default_rng(0))
        agent.act(1, Move(offer=(4, 4, 3, 3, 0), message=message))
        targets.append((agent.demand, agent.opponent_model.posterior.tolist()))
    assert targets[0] == targets[1]


def test_talker_is_never_given_private_information():
    llm = ScriptedLLM({"message": "ok", "priority": "none"})
    scenario = SCENARIOS[0]
    run_session(scenario, HybridAgent(LLMTalker(llm)), BluffingAgent(), seed=0)
    secrets = [f"{scenario.buyer.reservation:.2f}", f"{100 * scenario.buyer.reservation:.0f} "]
    assert not any(secret in prompt for prompt in llm.prompts for secret in secrets)


def test_template_talker_reads_claimed_priorities():
    talker = TemplateTalker()
    read = lambda message: talker.read_priority(BUSINESS_DOMAIN, message)
    assert read("The most important issue for us is delivery. Final offer.") == "delivery"
    assert read("Payment matters most to us") == "payment"
    assert read("We propose price: $100.") is None
    assert read("") is None


def test_bluffer_and_its_silent_twin_make_the_same_offers():
    for seed, scenario in enumerate(SCENARIOS):
        loud = run_session(scenario, PlannerAgent(), BluffingAgent(), seed=seed)
        silent = run_session(scenario, PlannerAgent(), BluffingAgent(bluff=False), seed=seed)
        assert [e.move.offer for e in loud.history] == [e.move.offer for e in silent.history]
        assert all(e.move.message for e in loud.history if e.role == "seller" and e.move.offer)
        assert not any(e.move.message for e in silent.history)


def test_claude_replies_are_cached(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    pytest.importorskip("anthropic")
    llm = ClaudeLLM(cache_dir=tmp_path / "cache")
    requests = []

    class Block:
        type, text = "text", json.dumps({"message": "hi"})

    class Response:
        stop_reason, content = "end_turn", [Block]

        class usage:
            input_tokens, output_tokens = 10, 5

    class FakeClient:
        class messages:
            @staticmethod
            def create(**request):
                requests.append(request)
                return Response

    llm._client = FakeClient
    assert llm.complete("s", "p", {}) == llm.complete("s", "p", {}) == {"message": "hi"}
    assert len(requests) == 1
    assert (llm.calls, llm.input_tokens, llm.output_tokens) == (1, 10, 5)
