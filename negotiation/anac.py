"""Standard scenarios from the Automated Negotiating Agents Competition (ANAC).

NegMAS can read these files but does not include them in its pip package, so
they are downloaded once from a fixed version of the NegMAS repository:

    python -m negotiation.anac
"""

from pathlib import Path
from urllib.request import urlopen

import numpy as np

from negotiation.domain import Domain, Issue
from negotiation.preferences import Preferences
from negotiation.scenario import Scenario

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "anac"
SOURCE = (
    "https://raw.githubusercontent.com/yasserfarouk/negmas/"
    "9d0542aa8412565dec8e9b724fd7d3510ebe05b4/"
    "external/genius10.4/src/main/resources/genius/templates/anac"
)

# name: (folder, domain file, buyer file, seller file)
# Grocery has two shoppers instead of a buyer and a seller, so its roles are arbitrary.
FILES = {
    "ItexVsCypress": (
        "y2010/ItexvsCypress",
        "ItexvsCypress_domain.xml",
        "ItexvsCypress_Cypress.xml",
        "ItexvsCypress_Itex.xml",
    ),
    "Laptop": (
        "y2011/Laptop",
        "laptop_domain.xml",
        "laptop_buyer_utility.xml",
        "laptop_seller_utility.xml",
    ),
    "Camera": (
        "y2011/Camera",
        "camera_domain.xml",
        "camera_buyer_utility.xml",
        "camera_seller_utility.xml",
    ),
    "Grocery": (
        "y2011/Grocery",
        "Grocery_domain.xml",
        "Grocery_domain_mary.xml",
        "Grocery_domain_sam.xml",
    ),
}


def download() -> None:
    """Fetch any scenario files that are not there yet."""
    for folder, *names in FILES.values():
        for name in names:
            path = DATA_DIR / folder / name
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with urlopen(f"{SOURCE}/{folder}/{name}", timeout=30) as response:
                    path.write_bytes(response.read())


def load_scenarios() -> list[Scenario]:
    return [_load(name, files) for name, files in FILES.items()]


def _load(name: str, files: tuple[str, ...]) -> Scenario:
    from negmas.inout import Scenario as NegmasScenario

    folder, domain_file, buyer_file, seller_file = files
    directory = DATA_DIR / folder
    if not (directory / domain_file).exists():
        raise FileNotFoundError("ANAC files are missing. Run: python -m negotiation.anac")
    loaded = NegmasScenario.from_genius_files(
        directory / domain_file,
        [directory / buyer_file, directory / seller_file],
        ignore_discount=True,
    )
    domain = Domain(
        name,
        tuple(
            Issue(issue.name, tuple(str(value) for value in issue.all))
            for issue in loaded.outcome_space.issues
        ),
    )
    buyer, seller = (
        convert_preferences(domain, ufun, ufun.reserved_value) for ufun in loaded.ufuns
    )
    return Scenario(name, domain, buyer, seller, "anac")


def convert_preferences(domain: Domain, utility, reservation: float) -> Preferences:
    """Rebuild a weighted-sum utility function in this project's 0-to-1 format.

    Because the function is a sum over issues, changing one issue at a time
    from a fixed starting deal shows exactly what each value is worth.
    """
    start = [issue.values[0] for issue in domain.issues]
    worth = []
    for position, issue in enumerate(domain.issues):
        deals = [(*start[:position], value, *start[position + 1 :]) for value in issue.values]
        worth.append(np.array([float(utility(deal)) for deal in deals]))

    ranges = np.array([column.max() - column.min() for column in worth])
    values = [
        (column - column.min()) / (spread or 1.0) for column, spread in zip(worth, ranges)
    ]
    start_utility = float(utility(tuple(start)))
    lowest = start_utility + sum(column.min() - start_utility for column in worth)
    scaled = (reservation - lowest) / ranges.sum() if np.isfinite(reservation) else 0.0
    return Preferences(domain, ranges / ranges.sum(), values, max(0.0, scaled))


if __name__ == "__main__":
    download()
    for scenario in load_scenarios():
        print(f"{scenario.name}: {len(scenario.domain.outcomes)} possible deals")
