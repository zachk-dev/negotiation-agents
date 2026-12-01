"""Train the two Q-learning agents and save their tables in models/.

    python -m experiments.train
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from negotiation.agents.bayesian import BayesianAgent
from negotiation.agents.concession import BoulwareAgent, ConcederAgent, RandomAgent
from negotiation.agents.qlearning import PlannerAgent, QLearningAgent, QTable
from negotiation.scenario import ROLES, generate_scenarios
from negotiation.session import run_session

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# Training scenarios use seeds from here up. Test scenarios use seeds from 0,
# so the agents are never tested on a scenario they trained on.
TRAINING_SEED = 1_000_000
TRAINING_SCENARIOS = 2_000
OPPONENTS = (RandomAgent, BoulwareAgent, ConcederAgent, BayesianAgent)


def train(agent_class, episodes: int) -> tuple[QTable, list[tuple[int, float]]]:
    """Play many games against a random mix of opponents.

    Returns the table and a learning curve of (episode, mean utility).
    """
    rng = np.random.default_rng(TRAINING_SEED)
    scenarios = generate_scenarios(TRAINING_SCENARIOS, TRAINING_SEED)
    table = QTable()
    learner = agent_class(table, training=True)
    utilities, curve = [], []
    report_every = max(1, episodes // 50)

    for episode in range(episodes):
        # Explore a lot at first, then settle down to 2% random actions.
        table.epsilon = max(0.02, 0.5 * (1 - episode / (0.8 * episodes)))
        scenario = scenarios[rng.integers(len(scenarios))]
        role, other = rng.permutation(ROLES)
        opponent = OPPONENTS[rng.integers(len(OPPONENTS))]()
        result = run_session(
            scenario,
            **{role: learner, other: opponent},
            seed=TRAINING_SEED + episode,
            first=str(rng.choice(ROLES)),
        )
        utilities.append(result.utility(scenario, role))
        if len(utilities) == report_every:
            curve.append((episode + 1, float(np.mean(utilities))))
            utilities.clear()

    table.epsilon = 0.0
    return table, curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=60_000)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "training.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["agent", "episode", "mean_utility"])
        for agent_class in (QLearningAgent, PlannerAgent):
            table, curve = train(agent_class, args.episodes)
            table.save(agent_class.model_name)
            writer.writerows([agent_class.model_name, *point] for point in curve)
            print(f"{agent_class.model_name}: {curve[0][1]:.3f} -> {curve[-1][1]:.3f}")


if __name__ == "__main__":
    main()
