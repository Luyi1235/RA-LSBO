import numpy as np
import pytest

from experiments.aircraft_two_step_risk_ei import acquisition as acq


@pytest.mark.parametrize('incumbent, expected_primary, expected_secondary', [
    (None, [1., 1.], [10000., 0.]),
    (45000., [5000., 5000.], [0., 0.]),
    (35000., [0., 0.], [0., 0.]),
])
def test_rollout_uses_fantasy_as_followup_incumbent(monkeypatch, incumbent, expected_primary, expected_secondary):
    # Both designs complete and are feasible. The high-energy first design can
    # be improved by the second design. The low-energy first design cannot.
    monkeypatch.setattr(acq, 'deficit_edges', lambda *_: np.array([0.]))
    means = np.log(np.array([50000., 40000.]) / acq.ENERGY_SCALE_WH)
    sure = (np.full(2, -100.), np.ones(2), np.full(2, 100.), np.ones(2))
    rho = np.zeros((2, 2))
    primary, secondary = acq.rollout(incumbent, [None, None], None, sure, sure, rho, rho,
                                     means, np.ones(2)*1e-10, rho)
    np.testing.assert_allclose(primary, expected_primary, atol=1e-4)
    np.testing.assert_allclose(secondary, expected_secondary, atol=1e-4)
