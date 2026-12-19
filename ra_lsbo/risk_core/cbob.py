"""Wang & Li, AAAI 2024, EICB equations (6), (7), (10), arXiv:2312.03212.

The adjusted weight belongs only in candidate ranking. Use the original
Gaussian probability for forecasts and for any subsequent calibration.
"""

BETA = 1.96


def log_weight(z, *, supported=None, beta=BETA):
    """Log dynamic weight for z = (limit - mean) / posterior standard deviation.

    A missing model can have the same z as a well-supported boundary point.
    Only apply the adjustment where a predictive distribution was fitted.
    """
    import torch
    log_p = torch.special.log_ndtr(z)
    if beta == 0:
        return log_p
    # Symmetry avoids subtracting two nearly unit CDFs for large positive z.
    distance = z.abs()
    rho = torch.special.ndtr(beta - distance) - torch.special.ndtr(-beta - distance)
    weighted = (log_p + torch.log1p(rho)).clamp_max(0.)
    return weighted if supported is None else torch.where(supported, weighted, log_p)
