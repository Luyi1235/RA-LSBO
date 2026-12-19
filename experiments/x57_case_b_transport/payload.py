"""X-57-derived transport sizing at the specified design payload, in kg."""
from math import isfinite
from types import FunctionType

from experiments.x57_case_c_payload import mass
from experiments.x57_case_c_payload.mass import require

REFERENCE = 41.0
FIXED = mass.BASE_KG - REFERENCE
LEVELS = {"light": 0.5*REFERENCE, "near": REFERENCE-1., "control": REFERENCE, "high": 1.5*REFERENCE}
CRUISE_KM = 47.5*1.852


def payload(p, *, bounds=None):
    lo,hi=(LEVELS["light"],LEVELS["high"]) if bounds is None else bounds
    require(type(p) in (int, float) and isfinite(p) and lo <= p <= hi,
            "Outside the Case B design-payload range")
    return float(p)


def sizing(original, p):
    """Retain the calibrated coefficient. Resize each wing for its own design load."""
    p = payload(p)
    mass.sizing_function(original, 0.)  # checks frozen reference and fixed-mass convention
    model = FunctionType(original.__code__, dict(original.__globals__, _FIXED_MASS=FIXED+p))

    def ledger(wing):
        require(isfinite(wing) and wing > 0, "Bad wing mass")
        total = FIXED + p + wing
        # nominal_kg is the legacy intermediate read by the shared hook before correction.
        return dict(fixed_excluding_payload_kg=FIXED, payload_kg=p, wing_kg=wing,
                    nominal_kg=mass.BASE_KG+wing, design_mass_kg=total, mission_kg=total)
    return model, ledger


def install(task, audit):
    p = payload(task["payload_kg"])
    require(LEVELS[task["mode"]] == p, "Payload/level mismatch")
    mass.install(task["mode"], audit, sizing=lambda original: sizing(original, p))


def efficiency(p, stored_wh, *, bounds=None):
    """Useful mass per total mission kWh. A fixed reference distance only rescales it."""
    p = payload(p,bounds=bounds)
    if stored_wh is None:
        return None
    require(isfinite(stored_wh) and stored_wh > 0, "Invalid completed energy")
    return p * 1000. / stored_wh
