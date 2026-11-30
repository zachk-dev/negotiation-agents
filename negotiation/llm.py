"""Access to the language model, kept behind one small interface.

Agents only need complete(system, prompt, schema) -> dict, so tests can use a
scripted stand-in and another provider could be added without touching agents.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Protocol

DEFAULT_MODEL = "claude-opus-5-5"
CACHE_DIR = Path(__file__).resolve().parents[1] / ".llm_cache"


class LLMError(RuntimeError):
    """The model did not return a usable answer."""


class LLM(Protocol):
    def complete(self, system: str, prompt: str, schema: dict) -> dict:
        """Answer the prompt with JSON that matches the schema."""


class ClaudeLLM:
    """Calls the Claude API. Replies are cached on disk.

    The cache makes experiments repeatable and means a run that is interrupted
    can continue without paying for the same calls again.
    """

    def __init__(self, model: str | None = None, cache_dir: Path = CACHE_DIR):
        import anthropic  # imported here so the other agents work without it

        self.model = model or os.environ.get("NEGOTIATION_MODEL", DEFAULT_MODEL)
        self.cache_dir = cache_dir
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self._client = anthropic.Anthropic(max_retries=5)

    def complete(self, system: str, prompt: str, schema: dict) -> dict:
        request = {
            "model": self.model,
            "max_tokens": 4000,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {
                "effort": "low",
                "format": {"type": "json_schema", "schema": schema},
            },
        }
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        cached = self.cache_dir / f"{key}.json"
        if cached.exists():
            return json.loads(cached.read_text())

        response = self._client.messages.create(**request)
        self.calls += 1
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens
        if response.stop_reason != "end_turn":
            raise LLMError(f"model stopped early: {response.stop_reason}")
        text = next(block.text for block in response.content if block.type == "text")
        answer = json.loads(text)

        self.cache_dir.mkdir(exist_ok=True)
        cached.write_text(json.dumps(answer))
        return answer


def object_schema(properties: dict) -> dict:
    """JSON schema for an object where every property is required."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
