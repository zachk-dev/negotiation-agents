"""How close are the Bayesian agent's guesses, and how fast do they improve?

    python -m experiments.opponent_accuracy
"""

import csv

import numpy as np

from experiments.common import RESULTS_DIR, report, test_scenarios
from negotiation.agents.concession import to_outcome
from negotiation.opponent_model import OpponentModel
from negotiation.registry import OFFLINE_AGENTS
from negotiation.scenario import ROLES
from negotiation.session import DEFAULT_MAX_TURNS, Move

OPPONENTS = ("random", "conceder", "boulware", "bayesian", "qlearning")


def offers_made_alone(agent, role, preferences, seed: int) -> list[tuple[float, tuple]]:
    """The offers an opponent makes when it keeps getting its own worst deal back.

    Using a fixed reply keeps every game at full length, so that each number of
    offers is measured over the same set of scenarios.
    """
    worst = Move(offer=to_outcome(preferences.domain.outcomes[preferences.all_utilities.argmin()]))
    agent.start(role, preferences, DEFAULT_MAX_TURNS, np.random.default_rng(seed))
    offers = []
    for turn in range(0, DEFAULT_MAX_TURNS, 2):
        move = agent.act(turn, worst if turn else None)
        offers.append((turn / (DEFAULT_MAX_TURNS - 1), move.offer))
    return offers


def main():
    rows = []
    for name in OPPONENTS:
        for index, scenario in enumerate(test_scenarios()):
            role = ROLES[index % 2]
            truth = scenario.preferences(role)
            model = OpponentModel(scenario.domain)
            offers = offers_made_alone(OFFLINE_AGENTS[name](), role, truth, index)
            for count, (time, offer) in enumerate([(None, None), *offers]):
                if count:
                    model.observe_offer(offer, time)
                weights = model.expected_weights()
                # Before any offer all issues are tied, so a guess is right 1 time in 5.
                top_correct = (
                    float(weights.argmax() == truth.weights.argmax()) if count else 1 / len(weights)
                )
                rows.append(
                    {
                        "opponent": name,
                        "scenario": scenario.name,
                        "offers_seen": count,
                        "correlation": _correlation(model.expected_utilities(), truth.all_utilities),
                        "weight_error": float(np.abs(weights - truth.weights).mean()),
                        "top_issue_correct": top_correct,
                    }
                )

    with open(RESULTS_DIR / "opponent_accuracy.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for name in OPPONENTS:
        for count in (0, 1, 3, 5, 10):
            subset = [r for r in rows if r["opponent"] == name and r["offers_seen"] == count]
            summary.append(
                {"opponent": name, "offers_seen": count}
                | {
                    key: float(np.mean([row[key] for row in subset]))
                    for key in ("correlation", "weight_error", "top_issue_correct")
                }
            )
    report("Opponent model accuracy", summary, RESULTS_DIR / "opponent_accuracy.txt")


def _correlation(guess: np.ndarray, truth: np.ndarray) -> float:
    """Pearson correlation; 0 if the guess is the same for every deal."""
    return float(np.corrcoef(guess, truth)[0, 1]) if guess.std() > 1e-9 else 0.0


if __name__ == "__main__":
    main()
