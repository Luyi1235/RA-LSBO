"""A bounded exploration adjustment for a fitted feasibility factor.

For probability p the ranking weight is p (1 + p (1-p)). Its derivative
(1-p)(1+3p) is positive inside (0,1). The maximum relative bonus is 25%.
The predictive model, calibration labels and feasibility thresholds do not
use this adjustment. Keep neutral factors outside the fitted product.
"""


def log_bonus(log_p):
    """Add to a log score once per event group. Accept torch or NumPy inputs."""
    if hasattr(log_p, "exp"):
        return (-log_p.exp() * log_p.expm1()).log1p()
    import numpy as np
    return np.log1p(-np.exp(log_p) * np.expm1(log_p))
