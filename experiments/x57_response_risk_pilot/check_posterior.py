"""Numerical tests of the differentiable acquisition path, without RCAIDE."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ra_lsbo.risk_core.observations import OutputObservation
from ra_lsbo.x57_response_energy import Component, REMAINING_SETTINGS, CRUISE_SETTINGS


def check_moments(component, query, moments=None):
    # Compare against the fitted NumPy/SciPy GP, not another call to the Torch path.
    mean, variance = component.moments(query) if moments is None else moments
    reference = component.model.predict(query.detach().cpu().numpy())
    np.testing.assert_allclose(mean.detach().cpu().numpy(), reference["mean"], rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(variance.detach().cpu().numpy(), reference["variance"], rtol=1e-6, atol=1e-10)


def run_checks():
    x = torch.tensor([[0., .1], [.5, .1], [1., .1]], dtype=torch.double)
    q = torch.tensor([[.25, .1], [.5, .1], [.75, .1]], dtype=torch.double)
    exact = [OutputObservation("exact", str(i), value=y) for i, y in enumerate((.11, .17, .15))]
    interval = [OutputObservation("interval", str(i), lower=y) for i, y in enumerate((.09, .16, .14))]
    missing = [OutputObservation("missing", str(i), reason="test") for i in range(len(x))]
    evidence = [exact, interval, [exact[0], interval[1], exact[2]], missing]
    checks = 0
    for hierarchical, settings in (
        (False, REMAINING_SETTINGS),
        (False, replace(REMAINING_SETTINGS, length_scale=(.3, .8))),
        (False, CRUISE_SETTINGS),
        (True, CRUISE_SETTINGS),
    ):
        a, b = x, q
        if hierarchical:
            tags = x.new_tensor([[0., 0., 0.], [1., 1., 1.], [1.5, 1., 2.]])
            a, b = torch.cat((x, tags), 1), torch.cat((q, tags), 1)
        for observations in evidence:
            # Keep synthetic responses near the component prior.
            offset = settings.prior_mean - REMAINING_SETTINGS.prior_mean
            obs = [replace(o, value=o.value + offset) if o.kind == "exact" else
                   replace(o, lower=o.lower + offset) if o.kind == "interval" else o for o in observations]
            c = Component(a, obs, 7, settings, hierarchy=hierarchical)
            query = b.clone().requires_grad_(True)
            check_moments(c, query)
            if observations is not missing:
                mean, variance = c.moments(query.unsqueeze(0))
                (mean + variance).sum().backward()
                if not torch.isfinite(query.grad).all():
                    raise FloatingPointError("Non-finite acquisition gradient")
            checks += 1
    return checks


if __name__ == "__main__":
    print("VERIFIED_RESPONSE_GP_PARITY", run_checks())
