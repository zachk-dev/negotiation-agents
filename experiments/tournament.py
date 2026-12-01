"""Round-robin tournament between all agents that do not need a language model.

    python -m experiments.tournament           # 120 generated scenarios
    python -m experiments.tournament --anac    # 4 ANAC scenarios
"""

import argparse

from experiments.common import RESULTS_DIR, report, test_scenarios
from negotiation.registry import OFFLINE_AGENTS
from negotiation.stats import compare_agents, scores_by_scenario, summary_table
from negotiation.tournament import Record, play_tournament, save_records

# Each ANAC scenario is replayed so that agents with random choices get a fair average.
ANAC_REPEATS = 10


def comparison_rows(records: list[Record], agent: str) -> list[dict]:
    others = sorted({record.agent for record in records} - {agent})
    return [
        {"agent": agent, "compared_to": c.other, "difference": c.difference, "p_value": f"{c.p_value:.2g}"}
        for c in compare_agents(records, agent, others)
    ]


def rows_by_group(records: list[Record]) -> list[dict]:
    """Mean utility of each agent on easy, medium and hard scenarios."""
    groups = list(dict.fromkeys(record.group for record in records))
    rows = []
    for agent in dict.fromkeys(record.agent for record in records):
        row = {"agent": agent}
        for group in groups:
            subset = [record for record in records if record.group == group]
            row[group] = float(scores_by_scenario(subset, agent).mean())
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Round-robin tournament")
    parser.add_argument("--anac", action="store_true", help="use the ANAC scenarios")
    args = parser.parse_args()

    if args.anac:
        from negotiation.anac import load_scenarios

        # sorted() puts repeats of a scenario next to each other, so each one is
        # played with both the buyer and the seller going first.
        scenarios = sorted(load_scenarios() * ANAC_REPEATS, key=lambda s: s.name)
        records = play_tournament(OFFLINE_AGENTS, scenarios)
        save_records(records, RESULTS_DIR / "anac.csv")
        # Four scenarios are too few for a significance test, so only means are reported.
        report("ANAC scenarios", summary_table(records), RESULTS_DIR / "anac.txt")
        return

    records = play_tournament(OFFLINE_AGENTS, test_scenarios())
    save_records(records, RESULTS_DIR / "tournament.csv")
    report("Tournament", summary_table(records), RESULTS_DIR / "tournament.txt")
    report(
        "Mean utility by difficulty", rows_by_group(records), RESULTS_DIR / "tournament_by_difficulty.txt"
    )
    report(
        "Hybrid compared to each agent (paired Wilcoxon, Holm-corrected)",
        comparison_rows(records, "hybrid"),
        RESULTS_DIR / "tournament_significance.txt",
    )


if __name__ == "__main__":
    main()
