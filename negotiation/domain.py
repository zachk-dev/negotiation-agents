"""What is being negotiated: the issues and every possible deal."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

# A deal, stored as one value index per issue, e.g. (0, 3, 1, 2, 0).
Outcome = tuple[int, ...]


@dataclass(frozen=True)
class Issue:
    """One thing to agree on (e.g. price) and the values it can take."""

    name: str
    values: tuple[str, ...]


@dataclass(frozen=True)
class Domain:
    """A named set of issues."""

    name: str
    issues: tuple[Issue, ...]

    @cached_property
    def outcomes(self) -> np.ndarray:
        """Every possible deal, one per row, as value indices."""
        sizes = [len(issue.values) for issue in self.issues]
        return np.indices(sizes).reshape(len(sizes), -1).T

    def describe(self, outcome: Outcome) -> dict[str, str]:
        """Turn value indices into readable terms."""
        return {
            issue.name: issue.values[index]
            for issue, index in zip(self.issues, outcome, strict=True)
        }

    def parse(self, terms: dict[str, str]) -> Outcome:
        """Inverse of describe(). Raises if an issue or value is not valid."""
        return tuple(issue.values.index(terms[issue.name]) for issue in self.issues)


BUSINESS_DOMAIN = Domain(
    "Business deal",
    (
        Issue("price", ("$80", "$90", "$100", "$110", "$120")),
        Issue("volume", ("1,000 units", "2,000 units", "3,000 units", "4,000 units", "5,000 units")),
        Issue("delivery", ("1 week", "2 weeks", "4 weeks", "8 weeks")),
        Issue("contract", ("6 months", "1 year", "2 years", "3 years")),
        Issue("payment", ("on delivery", "net 30", "net 60", "net 90")),
    ),
)
