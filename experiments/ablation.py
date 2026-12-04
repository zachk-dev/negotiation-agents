"""Remove parts of the hybrid agent to see which ones help.

    python -m experiments.ablation
"""

from experiments.common import RESULTS_DIR, report, test_scenarios
from experiments.tournament import comparison_rows
from negotiation.agents.bayesian import BayesianAgent
from negotiation.agents.bluffer import BluffingAgent, HonestAgent
from negotiation.agents.concession import (
    BoulwareAgent,
    ConcederAgent,
    RandomAgent,
    TimeDependentAgent,
    TitForTatAgent,
)
from negotiation.agents.hybrid import HybridAgent
from negotiation.agents.qlearning import PlannerAgent, QLearningAgent
from negotiation.stats import summary_table
from negotiation.tournament import play_tournament, save_records

VARIANTS = {
    "full": HybridAgent,
    "no_message_reading": PlannerAgent,
    "no_opponent_model": QLearningAgent,  # with its own table, trained without the model
    "no_qlearning": BayesianAgent,  # fixed concession schedule instead
    "neither": lambda: TimeDependentAgent(e=0.5),  # the same fixed schedule, random offers
}
OPPONENTS = {
    "random": RandomAgent,
    "conceder": ConcederAgent,
    "boulware": BoulwareAgent,
    "titfortat": TitForTatAgent,
    "honest": HonestAgent,
    "bluffer": BluffingAgent,
}


def main():
    pairs = [p for v in VARIANTS for o in OPPONENTS for p in ((v, o), (o, v))]
    games = play_tournament({**VARIANTS, **OPPONENTS}, test_scenarios(), pairs)
    records = [record for record in games if record.agent in VARIANTS]
    save_records(records, RESULTS_DIR / "ablation.csv")
    report("Ablation", summary_table(records), RESULTS_DIR / "ablation.txt")
    report(
        "Full hybrid compared to each variant (paired Wilcoxon, Holm-corrected)",
        comparison_rows(records, "full"),
        RESULTS_DIR / "ablation_significance.txt",
    )


if __name__ == "__main__":
    main()
