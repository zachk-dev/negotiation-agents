"""Draw the graphs for the report from the files in results/.

    python -m experiments.plots
"""

import csv
from collections import defaultdict

import matplotlib
import numpy as np

from experiments.common import RESULTS_DIR, test_scenarios
from negotiation.agents.concession import BoulwareAgent
from negotiation.agents.hybrid import HybridAgent
from negotiation.analysis import compute_benchmarks, outcome_point
from negotiation.scenario import BUYER, SELLER
from negotiation.session import run_session
from negotiation.stats import mean_ci

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 (the backend has to be set first)

FIGURES_DIR = RESULTS_DIR / "figures"

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"

plt.rcParams.update(
    {
        "figure.dpi": 200,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c2c2c2",
        "axes.labelcolor": MUTED,
        "axes.titlelocation": "left",
        "axes.titlesize": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "lines.linewidth": 2,
    }
)


def read(name: str) -> list[dict]:
    with open(RESULTS_DIR / f"{name}.csv") as file:
        return list(csv.DictReader(file))


def save(figure, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES_DIR / f"{name}.png", bbox_inches="tight")
    plt.close(figure)


def scenario_means(rows: list[dict]) -> dict[str, list[float]]:
    """Each agent's mean utility on each scenario."""
    games = defaultdict(lambda: defaultdict(list))
    for row in rows:
        games[row["agent"]][row["scenario"]].append(float(row["utility"]))
    return {agent: [np.mean(u) for u in by.values()] for agent, by in games.items()}


def plot_ranking(source: str, highlight: str, title: str) -> None:
    """Mean utility and 95% confidence interval for each agent."""
    stats = {agent: mean_ci(values) for agent, values in scenario_means(read(source)).items()}
    order = sorted(stats, key=lambda agent: stats[agent][0])
    figure, axes = plt.subplots(figsize=(5.5, 0.35 * len(order) + 0.9))
    for y, agent in enumerate(order):
        mean, low, high = stats[agent]
        color = BLUE if agent == highlight else "#8a8a8a"
        axes.plot([low, high], [y, y], color=color)
        axes.plot(mean, y, "o", color=color, markersize=7)
        axes.annotate(f"{mean:.3f}", (high, y), (6, 0), textcoords="offset points", va="center")
    axes.set_yticks(range(len(order)), [name.replace("_", " ") for name in order], color=INK)
    axes.grid(axis="y", visible=False)
    axes.margins(x=0.12)
    axes.set_xlabel("Mean utility (0 to 1), with 95% confidence interval")
    axes.set_title(title)
    save(figure, source)


def plot_head_to_head() -> None:
    rows = read("tournament")
    agents = sorted({r["agent"] for r in rows}, key=lambda a: -np.mean(scenario_means(rows)[a]))
    games = defaultdict(list)
    for row in rows:
        games[row["agent"], row["opponent"]].append(float(row["utility"]))
    grid = np.array([[np.mean(games[a, b]) if a != b else np.nan for b in agents] for a in agents])

    blues = matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#cce3fd", BLUE, "#0e3d7e"])
    figure, axes = plt.subplots(figsize=(5.5, 4.2))
    image = axes.imshow(grid, cmap=blues, aspect="auto")
    middle = (np.nanmin(grid) + np.nanmax(grid)) / 2
    for (y, x), value in np.ndenumerate(grid):
        if not np.isnan(value):
            color = "white" if value > middle else INK
            axes.text(x, y, f"{value:.2f}", ha="center", va="center", color=color)
    axes.set_xticks(range(len(agents)), agents, rotation=35, ha="right")
    axes.set_yticks(range(len(agents)), agents)
    axes.grid(visible=False)
    axes.set_xlabel("Opponent")
    axes.set_ylabel("Agent")
    axes.set_title("Mean utility of each agent against each opponent")
    figure.colorbar(image, label="Agent's utility").outline.set_visible(False)
    save(figure, "head_to_head")


def plot_lines(axes, series: dict[str, tuple[list, list]]) -> None:
    for color, (name, (x, y)) in zip((BLUE, ORANGE, AQUA, YELLOW, MAGENTA), series.items()):
        axes.plot(x, y, color=color, label=name)
    axes.legend(loc="center left", bbox_to_anchor=(1, 0.5), labelcolor=INK)


def plot_opponent_accuracy() -> None:
    games = defaultdict(lambda: defaultdict(list))
    for row in read("opponent_accuracy"):
        games[row["opponent"]][int(row["offers_seen"])].append(float(row["correlation"]))
    series = {
        name: (list(by_count), [np.mean(v) for v in by_count.values()])
        for name, by_count in games.items()
    }
    figure, axes = plt.subplots(figsize=(5.5, 3))
    plot_lines(axes, series)
    axes.set_xlabel("Offers seen")
    axes.set_ylabel("Correlation with true utility")
    axes.set_ylim(0, 1)
    axes.set_title("Accuracy of the Bayesian opponent model, by opponent")
    save(figure, "opponent_accuracy")


def plot_training() -> None:
    series = defaultdict(lambda: ([], []))
    for row in read("training"):
        label = {"qlearning": "Q-learning", "planner": "Q-learning +\nopponent model"}[row["agent"]]
        series[label][0].append(int(row["episode"]) / 1000)
        series[label][1].append(float(row["mean_utility"]))
    figure, axes = plt.subplots(figsize=(5.5, 2.8))
    plot_lines(axes, series)
    axes.set_xlabel("Training games (thousands)")
    axes.set_ylabel("Mean utility")
    axes.set_title("Learning curves (including random exploration moves)")
    save(figure, "training")


def plot_example(index: int = 0) -> None:
    """One negotiation drawn on the map of all possible deals."""
    scenario = test_scenarios()[index]
    benchmarks = compute_benchmarks(scenario)
    result = run_session(scenario, HybridAgent(), BoulwareAgent(), seed=index)
    figure, axes = plt.subplots(figsize=(5.5, 4))
    axes.scatter(
        scenario.buyer.all_utilities, scenario.seller.all_utilities, s=4, color="#d0d0d0", label="Possible deals"
    )
    frontier = benchmarks.pareto[benchmarks.pareto[:, 0].argsort()]
    axes.plot(*frontier.T, color=MUTED, linewidth=1, label="Pareto frontier")
    for role, name, color in ((BUYER, "Hybrid (buyer)", BLUE), (SELLER, "Boulware (seller)", ORANGE)):
        offers = [e.move.offer for e in result.history if e.role == role and e.move.offer]
        points = np.array([outcome_point(scenario, offer) for offer in offers])
        axes.plot(*points.T, "-o", color=color, markersize=5, linewidth=1, label=f"{name} offers")
    axes.plot(*benchmarks.nash, "D", color=AQUA, markersize=8, markeredgecolor="white", label="Nash solution")
    if result.agreement is not None:
        point = outcome_point(scenario, result.agreement)
        axes.plot(*point, "*", color=INK, markersize=14, markeredgecolor="white", label="Agreement")
    axes.set_xlabel("Buyer's utility")
    axes.set_ylabel("Seller's utility")
    axes.set_title("Example negotiation")
    axes.legend(loc="center left", bbox_to_anchor=(1, 0.5), labelcolor=INK)
    save(figure, "example")


def plot_bluff() -> None:
    """Needs the language model results from: python -m experiments.bluff --llm"""
    losses = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in read("bluff_llm"):
        if row["opponent"] in ("bluffer", "silent"):
            losses[row["agent"]][row["scenario"]][row["opponent"]].append(float(row["utility"]))
    stats = {
        agent: mean_ci([np.mean(g["silent"]) - np.mean(g["bluffer"]) for g in by_scenario.values()])
        for agent, by_scenario in losses.items()
    }
    figure, axes = plt.subplots(figsize=(5.5, 0.35 * len(stats) + 0.9))
    for y, (agent, (mean, low, high)) in enumerate(stats.items()):
        color = {"hybrid": BLUE, "llm": ORANGE}.get(agent, "#8a8a8a")
        axes.plot([low, high], [y, y], color=color)
        axes.plot(mean, y, "o", color=color, markersize=7)
    axes.axvline(0, color="#c2c2c2", linewidth=1)
    axes.set_yticks(range(len(stats)), list(stats), color=INK)
    axes.grid(axis="y", visible=False)
    axes.set_xlabel("Utility lost because of the messages, with 95% confidence interval")
    axes.set_title("Effect of bluffing on each agent")
    save(figure, "bluff_llm")


def main():
    plot_ranking("tournament", "hybrid", "Tournament on 120 generated scenarios")
    plot_ranking("anac", "hybrid", "Tournament on 4 ANAC scenarios")
    plot_ranking("ablation", "full", "Hybrid agent with parts removed")
    plot_head_to_head()
    plot_opponent_accuracy()
    plot_training()
    plot_example()
    if (RESULTS_DIR / "llm_tournament.csv").exists():
        plot_ranking("llm_tournament", "hybrid", "Tournament including the LLM-only agent")
    if (RESULTS_DIR / "bluff_llm.csv").exists():
        plot_bluff()
    print(f"Saved figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
