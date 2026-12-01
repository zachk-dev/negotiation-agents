"""Settings shared by all experiments."""

import argparse
from pathlib import Path

from negotiation.llm import ClaudeLLM
from negotiation.scenario import Scenario, generate_scenarios
from negotiation.stats import format_table

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# Test scenarios. Training uses seeds from 1,000,000 up and settings were tried
# out on seeds from 9,000 up, so none of these were used to build the agents.
TEST_SEED = 0
TEST_SCENARIOS = 120

# Games with the language model cost money, so by default they use fewer scenarios.
LLM_SCENARIOS = 30
LLM_WORKERS = 8


def test_scenarios(count: int = TEST_SCENARIOS) -> list[Scenario]:
    return generate_scenarios(count, TEST_SEED)


def llm_arguments(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", help="Claude model to use (default: see negotiation/llm.py)")
    parser.add_argument("--scenarios", type=int, default=LLM_SCENARIOS)
    return parser


def report(title: str, rows: list[dict], path: Path) -> None:
    """Print a table and save it as text next to the raw results."""
    text = f"{title}\n\n{format_table(rows)}\n"
    print(text)
    path.parent.mkdir(exist_ok=True)
    path.write_text(text)


def print_usage(llm: ClaudeLLM) -> None:
    print(f"{llm.model}: {llm.calls} new calls, {llm.input_tokens} tokens in, {llm.output_tokens} out")
