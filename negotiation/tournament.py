"""Play agents against each other and record how every game went."""

import csv
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from itertools import permutations
from pathlib import Path

from negotiation.analysis import Benchmarks, compute_benchmarks, outcome_point
from negotiation.registry import AgentFactory
from negotiation.scenario import BUYER, ROLES, SELLER, Scenario
from negotiation.session import SessionResult, run_session


@dataclass(frozen=True)
class Record:
    """One game from one side's point of view. Every game gives two records."""

    scenario: str
    group: str
    agent: str
    opponent: str
    role: str
    agreement: int  # 1 if a deal was reached
    utility: float  # the reservation value if there was no deal
    opponent_utility: float
    below_reservation: int  # 1 if this side signed a deal worse than walking away
    welfare: float  # sum of both utilities / the best possible sum
    pareto_distance: float | None  # None if there was no deal
    nash_distance: float | None
    turns: int


def play_tournament(
    agents: dict[str, AgentFactory],
    scenarios: list[Scenario],
    pairs: Iterable[tuple[str, str]] | None = None,
    workers: int = 1,
) -> list[Record]:
    """Play every (buyer, seller) pair on every scenario.

    By default each agent meets every other agent in both roles. The side that
    goes first alternates between scenarios. Use several workers only to wait
    for a language model; the other agents do not get faster.
    """
    pairs = list(pairs if pairs is not None else permutations(agents, 2))
    benchmarks = [compute_benchmarks(scenario) for scenario in scenarios]

    def play(game: tuple[int, tuple[str, str]]) -> list[Record]:
        index, (buyer, seller) = game
        result = run_session(
            scenarios[index],
            agents[buyer](),
            agents[seller](),
            seed=index,
            first=ROLES[index % len(ROLES)],
        )
        return make_records(scenarios[index], benchmarks[index], result, buyer, seller)

    games = [(index, pair) for index in range(len(scenarios)) for pair in pairs]
    with ThreadPoolExecutor(workers) as pool:
        return [record for records in pool.map(play, games) for record in records]


def make_records(
    scenario: Scenario, benchmarks: Benchmarks, result: SessionResult, buyer: str, seller: str
) -> list[Record]:
    names = {BUYER: buyer, SELLER: seller}
    utilities = {role: result.utility(scenario, role) for role in ROLES}
    pareto = nash = None
    if result.agreement is not None:
        point = outcome_point(scenario, result.agreement)
        pareto, nash = benchmarks.pareto_distance(point), benchmarks.nash_distance(point)

    records = []
    for role, other in ((BUYER, SELLER), (SELLER, BUYER)):
        reservation = scenario.preferences(role).reservation
        records.append(
            Record(
                scenario=scenario.name,
                group=scenario.group,
                agent=names[role],
                opponent=names[other],
                role=role,
                agreement=int(result.agreement is not None),
                utility=utilities[role],
                opponent_utility=utilities[other],
                below_reservation=int(utilities[role] < reservation - 1e-9),
                welfare=sum(utilities.values()) / benchmarks.best_welfare,
                pareto_distance=pareto,
                nash_distance=nash,
                turns=result.turns,
            )
        )
    return records


def save_records(records: list[Record], path: Path) -> None:
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(
            file, [field.name for field in fields(Record)], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)
