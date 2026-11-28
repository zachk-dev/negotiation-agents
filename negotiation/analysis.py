"""Best possible deals in a scenario, used to judge the deals agents reach."""

from dataclasses import dataclass

import numpy as np

from negotiation.domain import Outcome
from negotiation.scenario import Scenario


@dataclass(frozen=True)
class Benchmarks:
    """Points are (buyer utility, seller utility)."""

    pareto: np.ndarray  # deals where neither side can gain without the other losing
    nash: np.ndarray  # the fairest efficient deal (Nash bargaining solution)
    best_welfare: float  # highest possible sum of both utilities

    def pareto_distance(self, point) -> float:
        """Distance from a deal to the closest Pareto-efficient deal."""
        return float(np.linalg.norm(self.pareto - np.asarray(point), axis=1).min())

    def nash_distance(self, point) -> float:
        return float(np.linalg.norm(self.nash - np.asarray(point)))


def compute_benchmarks(scenario: Scenario) -> Benchmarks:
    points = np.column_stack([scenario.buyer.all_utilities, scenario.seller.all_utilities])
    gains = points - [scenario.buyer.reservation, scenario.seller.reservation]
    nash_product = np.where((gains >= 0).all(axis=1), gains.prod(axis=1), -1)
    return Benchmarks(
        pareto=points[pareto_mask(points)],
        nash=points[nash_product.argmax()],
        best_welfare=float(points.sum(axis=1).max()),
    )


def pareto_mask(points: np.ndarray) -> np.ndarray:
    """True for each point that no other point beats.

    Going from the best buyer utility to the worst, a point is efficient only
    if it gives the seller more than every point already seen.
    """
    order = np.lexsort((-points[:, 1], -points[:, 0]))
    best_seller = -np.inf
    mask = np.zeros(len(points), dtype=bool)
    for index in order:
        if points[index, 1] > best_seller + 1e-12:
            mask[index] = True
            best_seller = points[index, 1]
    return mask


def outcome_point(scenario: Scenario, outcome: Outcome) -> tuple[float, float]:
    return scenario.buyer.utility(outcome), scenario.seller.utility(outcome)
