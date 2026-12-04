"""How much does each agent lose because of misleading messages?

Every game is played twice with the same seed: against the bluffer, and against
its silent twin, which follows the same strategy but says nothing.

    python -m experiments.bluff          # agents without a language model
    python -m experiments.bluff --llm    # also the LLM-only and LLM-talking hybrid agents
"""

import numpy as np
from scipy.stats import wilcoxon

from experiments.common import (
    LLM_WORKERS,
    RESULTS_DIR,
    llm_arguments,
    print_usage,
    report,
    test_scenarios,
)
from negotiation.agents.bluffer import BluffingAgent
from negotiation.llm import ClaudeLLM
from negotiation.registry import OFFLINE_AGENTS, agents_with_llm
from negotiation.stats import holm, mean_ci, scores_by_scenario
from negotiation.tournament import play_tournament, save_records


def main():
    parser = llm_arguments(__doc__)
    parser.add_argument("--llm", action="store_true", help="include the language model agents")
    args = parser.parse_args()

    if args.llm:
        llm = ClaudeLLM(args.model)
        agents, scenarios, workers = agents_with_llm(llm), test_scenarios(args.scenarios), LLM_WORKERS
        output = "bluff_llm"
    else:
        agents, scenarios, workers = OFFLINE_AGENTS, test_scenarios(), 1
        output = "bluff"

    names = list(agents)
    liars = {"bluffer": BluffingAgent, "silent": lambda: BluffingAgent(bluff=False)}
    pairs = [pair for name in names for liar in liars for pair in ((name, liar), (liar, name))]
    records = play_tournament({**agents, **liars}, scenarios, pairs, workers)
    save_records(records, RESULTS_DIR / f"{output}.csv")

    losses, p_values = {}, {}
    for name in names:
        against = {
            liar: scores_by_scenario([r for r in records if r.opponent == liar], name)
            for liar in liars
        }
        losses[name] = against["silent"] - against["bluffer"]
        p_values[name] = wilcoxon(losses[name]).pvalue if losses[name].any() else 1.0
    corrected = holm(p_values)

    rows = []
    for name in names:
        loss, low, high = mean_ci(losses[name])
        games = [r for r in records if r.agent == name and r.opponent == "bluffer"]
        rows.append(
            {
                "agent": name,
                "loss_from_bluffing": loss,
                "ci_low": low,
                "ci_high": high,
                "p_value": f"{corrected[name]:.2g}",
                "bad_deal_rate": float(np.mean([r.below_reservation for r in games])),
                "turns": float(np.mean([r.turns for r in games])),
            }
        )
    report("Utility lost because of bluffing messages", rows, RESULTS_DIR / f"{output}.txt")
    if args.llm:
        print_usage(llm)


if __name__ == "__main__":
    main()
