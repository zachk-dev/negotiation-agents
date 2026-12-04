"""Add the LLM-only agent to the tournament. Needs API access and costs money.

The LLM-only agent plays every other agent on the first few test scenarios. The
other agents' games against each other are replayed on the same scenarios, so
everyone is compared on equal terms.

    python -m experiments.llm_tournament --scenarios 3    # small test first
    python -m experiments.llm_tournament
"""

from itertools import permutations

from experiments.common import (
    LLM_WORKERS,
    RESULTS_DIR,
    llm_arguments,
    print_usage,
    report,
    test_scenarios,
)
from experiments.tournament import comparison_rows
from negotiation.llm import ClaudeLLM
from negotiation.registry import OFFLINE_AGENTS, agents_with_llm
from negotiation.stats import summary_table
from negotiation.tournament import play_tournament, save_records


def main():
    args = llm_arguments(__doc__).parse_args()
    llm = ClaudeLLM(args.model)
    agents = agents_with_llm(llm)
    scenarios = test_scenarios(args.scenarios)

    llm_pairs = [pair for pair in permutations(agents, 2) if "llm" in pair]
    records = play_tournament(agents, scenarios, llm_pairs, LLM_WORKERS)
    # The other agents ignore messages, so the hybrid can use free template messages here.
    records += play_tournament(OFFLINE_AGENTS, scenarios)

    save_records(records, RESULTS_DIR / "llm_tournament.csv")
    report(f"Tournament with {llm.model}", summary_table(records), RESULTS_DIR / "llm_tournament.txt")
    report(
        "Hybrid compared to each agent (paired Wilcoxon, Holm-corrected)",
        comparison_rows(records, "hybrid"),
        RESULTS_DIR / "llm_tournament_significance.txt",
    )
    print_usage(llm)


if __name__ == "__main__":
    main()
