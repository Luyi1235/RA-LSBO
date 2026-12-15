"""Case C concept sizing. One fresh process per operating point; no source edits."""
from math import isclose, isfinite, pi
from types import FunctionType

import numpy as np

BASE_KG = 1156.0                    # calibrated lump, not an empty weight
DELTA_KG = 13.255                   # 1% of the 1325.5 kg calibration, sensitivity only
LOADS = {"control": (0., 0.), "normal": (DELTA_KG, 0.), "heavy": (DELTA_KG, DELTA_KG)}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sizing_function(original, allowance):
    """Reuse the original fixed-point iteration. Calibration keeps its original globals."""
    require(isfinite(allowance) and allowance >= 0, "Invalid design increment")
    namespace = original.__globals__
    require(namespace["_FIXED_MASS"] == BASE_KG and
            namespace["_REF"]["MTOW"] == 1325.5 and namespace["_REF"]["W_wing"] == 169.5,
            "Unrecognized Torenbeek calibration")
    return FunctionType(original.__code__, dict(namespace, _FIXED_MASS=BASE_KG + allowance))


def ledger(wing, allowance, extra):
    require(all(isfinite(v) for v in (wing, allowance, extra)) and wing > 0 and
            0 <= extra <= allowance, "Outside the sized mass envelope")
    nominal = BASE_KG + wing
    return dict(fixed_reference_kg=BASE_KG, wing_kg=wing, sizing_increment_kg=allowance,
                operating_increment_kg=extra, nominal_kg=nominal,
                design_mass_kg=nominal + allowance, mission_kg=nominal + extra)


def structure(config, continuous, mass):
    """Same root-moment proxy as v49. Use actual half-wing mass, never the payload."""
    wing = config.wings.main_wing
    root = 3.75 * mass["design_mass_kg"] * 9.81 * float(wing.spans.projected) / (6 * pi)
    depth = .8 * float(continuous["thickness_to_chord"]) * float(wing.chords.root)
    return root / (4892. * max(mass["wing_kg"] / 2., 1.) * max(depth, 1e-6))


def apply_mass(candidate, mass):
    base = candidate.vehicle_configurations.base
    cg = np.asarray(base.mass_properties.center_of_gravity, dtype=float).reshape(3)
    require(np.isfinite(cg).all(), "Invalid baseline CG")
    # A point load at each design's nominal CG isolates mass from trim-arm effects.
    mass.update(cg_m=cg.tolist(), load_station="nominal_cg_point_mass")
    vehicles = list(candidate.vehicle_configurations)
    for a in candidate.analyses:
        vehicles.extend([a.weights.vehicle, a.energy.vehicle])
    for v in vehicles:
        v.mass_properties.max_takeoff = mass["design_mass_kg"]
        v.mass_properties.takeoff = mass["mission_kg"]
        v.mass_properties.center_of_gravity = [cg.tolist()]
        v.wings.main_wing.mass_properties.mass = mass["wing_kg"]


def check_segment(segment, audit):
    values = np.asarray(segment.state.conditions.weights.total_mass, dtype=float)
    target = audit["mass"]["mission_kg"]
    require(values.size and np.isfinite(values).all() and np.max(abs(values-target)) <= 1e-6,
            "Actual flight mass disagrees with task")
    audit["segments"].append(dict(tag=str(segment.tag), minimum_kg=float(values.min()),
                                  maximum_kg=float(values.max())))


def install(mode, audit, *, sizing=None):
    """Install before the energy stop hook. Runs in the frozen worker's cwd."""
    from problems.x57 import propulsion_research, mission_solver
    import sys
    if sizing is None:
        allowance, extra = LOADS[mode]

        def sizing(original):
            return sizing_function(original, allowance), lambda w: ledger(w, allowance, extra)

    native_install = propulsion_research.install
    native_solver = mission_solver.install_mission_solver

    def with_mass(evaluator, nexus, diagnostics, settings):
        proc = sys.modules["Procedure"]
        native = proc._compute_wing_mass_torenbeek
        resized, make_record = sizing(native)
        proc._compute_wing_mass_torenbeek = resized
        native_install(evaluator, nexus, diagnostics, settings)
        weights = nexus.procedure.weights
        post = nexus.procedure.post_process

        def weight(candidate):
            result = weights(candidate)
            base = candidate.vehicle_configurations.base
            w = float(base.wings.main_wing.mass_properties.mass)
            mass = make_record(w)
            require(isclose(base.mass_properties.max_takeoff, mass["nominal_kg"],
                            abs_tol=1e-7, rel_tol=0), "Unexpected native mass calculation")
            audit["mass"] = mass
            apply_mass(candidate, mass)
            # The native propulsion audit compares this field with flown segment masses.
            diagnostics["propulsion_research"]["weight"].update(
                configured_mission_mass_kg=mass["mission_kg"],
                constraint_mass_kg=mass["mission_kg"], design_mass_kg=mass["design_mass_kg"])
            return result

        def operating_post(candidate):
            # The two legacy low-speed checks read max_takeoff. Present the operating
            # weight there only during their evaluation, then restore structural sizing.
            props = candidate.vehicle_configurations.base.mass_properties
            design = props.max_takeoff
            try:
                props.max_takeoff = audit["mass"]["mission_kg"]
                return post(candidate)
            finally:
                props.max_takeoff = design

        def ratio(config, continuous):
            require(isclose(config.mass_properties.max_takeoff, audit["mass"]["design_mass_kg"]),
                    "Design mass changed before structure check")
            return structure(config, continuous, audit["mass"])

        evaluator._structural_ratio = ratio
        nexus.procedure.weights = weight
        nexus.procedure.post_process = operating_post

    def solver(nexus, diagnostics):
        native_solver(nexus, diagnostics)
        for seg in nexus.missions.base_mission.segments.values():
            seg.process.post_process["case_c_mass_audit"] = lambda s: check_segment(s, audit)

    propulsion_research.install = with_mass
    mission_solver.install_mission_solver = solver
