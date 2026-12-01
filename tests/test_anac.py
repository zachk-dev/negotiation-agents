import numpy as np
import pytest

from negotiation.anac import DATA_DIR, convert_preferences, load_scenarios
from negotiation.domain import Domain, Issue
from negotiation.registry import OFFLINE_AGENTS
from negotiation.tournament import play_tournament


def test_conversion_keeps_the_utility_function():
    domain = Domain("toy", (Issue("a", ("x", "y")), Issue("b", ("p", "q", "r"))))
    points = {"x": 0.1, "y": 0.4, "p": 0.6, "q": 0.2, "r": 0.3}
    preferences = convert_preferences(domain, lambda deal: sum(points[v] for v in deal), 0.5)
    # The original goes from 0.3 (x, q) to 1.0 (y, p) and is rescaled to 0..1.
    for outcome in domain.outcomes:
        original = sum(points[v] for v in domain.describe(outcome).values())
        assert preferences.utility(outcome) == pytest.approx((original - 0.3) / 0.7)
    assert preferences.reservation == pytest.approx(0.2 / 0.7)


@pytest.mark.skipif(not DATA_DIR.exists(), reason="ANAC files not downloaded")
def test_real_scenarios_load_and_can_be_played():
    pytest.importorskip("negmas")
    scenarios = load_scenarios()
    for scenario in scenarios:
        for preferences in (scenario.buyer, scenario.seller):
            assert np.isclose(preferences.all_utilities.max(), 1)
            assert np.isclose(preferences.all_utilities.min(), 0)
    agents = {name: OFFLINE_AGENTS[name] for name in ("hybrid", "boulware")}
    assert len(play_tournament(agents, scenarios)) == 4 * 2 * 2
