"""Runs the language model experiments from start to finish with a stand-in model."""

import sys

import pytest

from experiments import bluff, llm_tournament


class FakeClaude:
    """Fills in any schema, always picking the first allowed option except for accepting."""

    model = "fake"
    calls = input_tokens = output_tokens = 0

    def __init__(self, model=None):
        pass

    def complete(self, system, prompt, schema):
        return self._fill(schema)

    def _fill(self, schema):
        if schema["type"] == "object":
            return {key: self._fill(value) for key, value in schema["properties"].items()}
        return next((option for option in schema.get("enum", ["Hi."]) if option != "accept"), "Hi.")


@pytest.mark.parametrize(
    "experiment, arguments, output",
    [(llm_tournament, [], "llm_tournament"), (bluff, ["--llm"], "bluff_llm")],
)
def test_llm_experiment_runs(experiment, arguments, output, monkeypatch, tmp_path):
    monkeypatch.setattr(experiment, "ClaudeLLM", FakeClaude)
    monkeypatch.setattr(experiment, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["experiment", "--scenarios", "3", *arguments])
    experiment.main()
    assert "llm" in (tmp_path / f"{output}.txt").read_text()
    assert (tmp_path / f"{output}.csv").exists()
