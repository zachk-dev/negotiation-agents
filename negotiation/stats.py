"""Summaries and significance tests for tournament results."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.stats import wilcoxon

from negotiation.tournament import Record


def mean_ci(values, samples: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% bootstrap confidence interval."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(samples, len(values))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def scores_by_scenario(records: list[Record], agent: str) -> np.ndarray:
    """The agent's mean utility on each scenario, sorted by scenario name.

    Games on the same scenario are related to each other, so the scenario and
    not the single game is the unit for confidence intervals and tests.
    """
    games = defaultdict(list)
    for record in records:
        if record.agent == agent:
            games[record.scenario].append(record.utility)
    return np.array([np.mean(games[name]) for name in sorted(games)])


@dataclass(frozen=True)
class Comparison:
    other: str
    difference: float
    p_value: float  # corrected for making several comparisons


def compare_agents(records: list[Record], agent: str, others: list[str]) -> list[Comparison]:
    """Paired Wilcoxon signed-rank tests of one agent against each of the others.

    P-values use the Holm correction, because testing many pairs makes it more
    likely that one looks significant by luck.
    """
    own = scores_by_scenario(records, agent)
    differences = {other: own - scores_by_scenario(records, other) for other in others}
    raw = {other: wilcoxon(diff).pvalue if diff.any() else 1.0 for other, diff in differences.items()}
    corrected = holm(raw)
    return [Comparison(o, float(differences[o].mean()), corrected[o]) for o in others]


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm correction: multiply the smallest p by n, the next by n-1, and so on."""
    corrected, running_max = {}, 0.0
    for rank, name in enumerate(sorted(p_values, key=p_values.get)):
        running_max = max(running_max, min(1.0, p_values[name] * (len(p_values) - rank)))
        corrected[name] = running_max
    return corrected


def summary_table(records: list[Record]) -> list[dict]:
    """One row per agent, best mean utility first."""
    rows = []
    for agent in dict.fromkeys(record.agent for record in records):
        own = [record for record in records if record.agent == agent]
        deals = [record for record in own if record.agreement]
        mean, low, high = mean_ci(scores_by_scenario(records, agent))
        rows.append(
            {
                "agent": agent,
                "utility": mean,
                "ci_low": low,
                "ci_high": high,
                "deal_rate": np.mean([r.agreement for r in own]),
                "bad_deal_rate": np.mean([r.below_reservation for r in own]),
                "welfare": np.mean([r.welfare for r in own]),
                "pareto_distance": np.mean([r.pareto_distance for r in deals]),
                "nash_distance": np.mean([r.nash_distance for r in deals]),
                "turns": np.mean([r.turns for r in own]),
            }
        )
    return sorted(rows, key=lambda row: -row["utility"])


def format_table(rows: list[dict]) -> str:
    """Plain-text table with numbers rounded to three decimals."""
    cells = [list(rows[0])]
    cells += [[f"{v:.3f}" if isinstance(v, float) else str(v) for v in row.values()] for row in rows]
    widths = [max(len(line[i]) for line in cells) for i in range(len(cells[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(line, widths)).rstrip() for line in cells)
