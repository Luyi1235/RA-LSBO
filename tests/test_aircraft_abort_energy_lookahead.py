import numpy as np

from experiments.aircraft_two_step_risk_ei import acquisition as acq


def test_lower_bound_changes_followup_ei_only_through_energy_correlation():
    mean = np.zeros(3)
    sd = np.full(3, .2)
    baseline = 40000.
    rho = np.array([.8, 0., -.8])
    unconditioned = acq.expected_improvement(baseline, mean, sd)
    conditioned = acq.lower_bound_ei(baseline, np.array([45000.]), 0., .2, mean, sd, rho)[0]
    assert conditioned[0] < unconditioned[0]
    np.testing.assert_allclose(conditioned[1], unconditioned[1])
    assert conditioned[2] > unconditioned[2]


def test_cold_abort_branch_cannot_change_feasibility_only_reward(monkeypatch):
    monkeypatch.setattr(acq, 'deficit_edges', lambda *_: np.array([0.]))
    group = (np.zeros(2), np.ones(2), np.zeros(2), np.full(2, .5))
    rho = np.zeros((2, 2))
    args = ([None, None], None, group, group, rho, rho, np.zeros(2), np.ones(2)*.2, rho)
    original = acq.rollout(None, *args)
    def no_incumbent(*_):
        raise AssertionError('Aborted first query leaves no energy incumbent')
    updated = acq.rollout(None, *args, abort_bounds=no_incumbent)
    np.testing.assert_array_equal(updated, original)
