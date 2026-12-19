"""Case B P0.6. Cross total auxiliary design thrust with an installation model."""
from copy import deepcopy
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess

from ra_lsbo.budget import digest
from . import current, domain, recheck

require = domain.mass.require
SOURCE = "259941980b96b85a767ae400fd838fe3e562e657"
FOLDER = "x57-arch-b-current-4a867df438-n12"
LEDGER = "80d4471ba9bc88f25d304399e72e6f1e6263ef882c4f25f9f5e9947e04c7ae6d"
SETTINGS = "06c5409feb3beff5e388feb75d6b274e48f8798567485dd5e9830d58a0ff78b5"
ANCHORS = (1, 4, 7, 10)
# Original thrust + original installation is the P0.5 control.
MODES = {"matched": (True, False), "retrofit": (False, True), "joint": (True, True)}
CELLS = [(i, mode) for i in ANCHORS for mode in MODES]
SPEC = dict(source=SOURCE, ledger_sha256=LEDGER, cells=CELLS, matched_total_N=630.,
            reference_W=6412.605388816617, reference_N=105., reference_diameter_m=.48,
            motor_kg=2.34, motor_Nm=24., motor_W=13000., sizing_factor=1.20,
            nacelle_in=6.36, prop_in=22.67, fold_lbf=.38, speed_kt=150., altitude_ft=8000.,
            low_speed="current", grids=list(current.a.GRIDS), diagnostic_only=True)


def load(home):
    path = Path(home)/"runs"/FOLDER[:-4]/FOLDER/"calls.jsonl.gz"
    if path.exists():
        return path.read_bytes()
    return subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parents[2]),
                                    "cat-file", "blob", SOURCE+":results/"+FOLDER+"/calls.jsonl.gz"])


def matrix(plan, p, anchor):
    points = current.matrix(p, anchor)
    settings = {k: plan[k] for k in ("config", "assumptions", "section_tc", "variables")}
    settings["rosters"] = {"0": dict(points=points)}
    require(digest(settings) == SETTINGS, "P0.5 contract mismatch")
    return [deepcopy(points[i-1]) for i, mode in CELLS]


def fold_coefficient():
    # NTRS 20200002658, tables 1, 3 and 4. Increment for one fully external folded rotor.
    h = SPEC["altitude_ft"]*.3048
    rho = 1.225*(1-.0065*h/288.15)**(9.80665/(287.05287*.0065)-1)
    q = .5*rho*(SPEC["speed_kt"]*1852/3600)**2
    return SPEC["fold_lbf"]*4.4482216152605/q/(math.pi*(SPEC["prop_in"]*.0254)**2/4)


def power_estimate(thrust, diameter=None):
    """Scale the actual P0.5 BEM anchor by the ratio of ideal actuator disk powers."""
    v = domain.ASSUMPTIONS["auxiliary_design_speed_mps"]
    area = math.pi*SPEC["reference_diameter_m"]**2/4
    disk = area if diameter is None else math.pi*diameter**2/4
    def ideal(t, a):
        return .5*t*(v+math.sqrt(v*v+2*t/(1.225*a)))
    return SPEC["reference_W"]*ideal(thrust, disk)/ideal(SPEC["reference_N"], area)


def model(point, i):
    anchor, mode = CELLS[i-1]
    c, d = point["continuous"], point["discrete"]
    n = d["lift_count"]
    require(d["prop_layout"] == domain.DUAL and n == (4 if anchor in (1, 7) else 8)
            and c["wing_area"] == (10.5 if anchor <= 4 else 11.)
            and c["lift_diameter"] == SPEC["reference_diameter_m"] and c["lift_rpm"] == 5200.
            and d["lift_blades"] == 5, "Outside P0.6 design block")
    return _size(point, anchor, mode)


def survey_model(point):
    c, d = point["continuous"], point["discrete"]
    require(d["prop_layout"] == domain.DUAL and d["lift_count"] == 4 and d["lift_blades"] == 5
            and c["lift_diameter"] == SPEC["reference_diameter_m"] and c["lift_rpm"] == 5200.
            and c["lift_spread"] == .97 and c["depart_command"] == .93 and c["climb_command"] == .94,
            "Outside P0.7 auxiliary hardware")
    return _size(point, None, "joint")


def atlas_model(point, variant):
    """P0.9 auxiliary variants retain the P0.6 diameter, RPM and sizing reference."""
    c, d = point["continuous"], point["discrete"]
    if variant == "envelope":
        return envelope_model(point)
    count, spread, total = ATLAS_LIFT[variant]
    require(d["prop_layout"] == domain.DUAL and d["lift_count"] == count and d["lift_blades"] == 5
            and c["lift_diameter"] == SPEC["reference_diameter_m"] and c["lift_rpm"] == 5200.
            and c["lift_spread"] == spread and c["depart_command"] == .93 and c["climb_command"] == .94,
            "Outside P0.9 auxiliary hardware")
    return _size(point, None, "joint", total)


# Number of auxiliary propulsors, spread and total design thrust (N).
ATLAS_LIFT = {"ref": (4, .97, 630.), "small": (4, .97, 630.), "large": (4, .97, 630.),
              "light": (4, .97, 420.), "light_small": (4, .97, 420.),
              "eight": (8, .97, 630.), "inboard": (4, .78, 630.)}


def envelope_model(point):
    """Size the same motor, rotor and installation that the mission will fly."""
    c, d = point["continuous"], point["discrete"]
    require(d["prop_layout"] == domain.DUAL and d["lift_count"] in (4, 8, 12)
            and .45 <= c["lift_diameter"] <= .69 and 4500. <= c["lift_rpm"] <= 5900.,
            "Outside auxiliary geometry range")
    if "lift_total_N" not in c:
        return _size(point, None, "joint", SPEC["matched_total_N"], diameter=c["lift_diameter"])
    thrust = c["lift_total_N"]
    require(domain.R2_THRUST[0] <= thrust <= domain.R2_THRUST[1] and
            domain.R2_DER[0] <= c["depart_command"] <= domain.R2_DER[1] and
            d["lift_count"] in domain.R2_COUNTS and "climb_command" not in c,
            "Invalid R2 auxiliary configuration")
    spec = _size(point, None, "joint", thrust, diameter=c["lift_diameter"])
    # Sensitivity assumption. Scale motor housing diameter with installed motor
    # volume, retaining a packaging floor. Keep length, pylon and folding losses.
    ratio = spec["motor_each_kg"] / SPEC["motor_kg"]
    scale = max(R2_INSTALLATION["min_diameter_ratio"], ratio**(1./3.))
    return dict(spec, nacelle_m=spec["nacelle_m"]*scale, diameter_ratio=scale)


def _motor_factor(power, torque):
    return SPEC["sizing_factor"]*max(torque/SPEC["motor_Nm"], power/SPEC["motor_W"])


def _size(point, anchor, mode, total=None, *, diameter=None):
    matched, revised = MODES[mode]
    c, n = point["continuous"], point["discrete"]["lift_count"]
    if total is None:
        total = SPEC["matched_total_N"] if matched else SPEC["reference_N"]*n
    power = power_estimate(total/n, diameter)
    torque = power/(c["lift_rpm"]*math.pi/30)
    factor = _motor_factor(power, torque) if revised else 1.
    require(0 < factor <= 1., "Outside reference motor size")
    return dict(anchor=anchor, mode=mode, revised=revised, total_N=total, each_N=total/n,
                predicted_W=power, predicted_Nm=torque, motor_each_kg=SPEC["motor_kg"]*factor,
                screen_W=SPEC["motor_W"]*factor, screen_Nm=SPEC["motor_Nm"]*factor,
                nacelle_m=SPEC["nacelle_in"]*.0254 if revised else None,
                folded_m2=n*math.pi*c["lift_diameter"]**2/4*fold_coefficient()
                if revised else domain.stopped_area(point))


def installation(nominal, point, spec):
    hardware = deepcopy(nominal)
    motors = point["discrete"]["lift_count"]*spec["motor_each_kg"]
    hardware["delta_kg"] += motors - nominal["lift"]["motor_kg"]
    hardware["lift"]["motor_kg"] = motors
    return hardware


def task_for(task, i):
    limit = 648 if "atlas_probe" in task else 36 if task.get("survey_probe") else len(CELLS)
    require(1 <= i <= limit and task["mode"] == "arch_B" and task["key"] == f"0/shared/{i:03d}",
            "Wrong hardware task")
    if "atlas_probe" in task:
        require(task.get("survey_probe") and task["atlas_probe"]["layout"] == domain.DUAL,
                "Invalid atlas request")
        spec = atlas_model(task["point"], task["atlas_probe"]["variant"])
    else:
        spec = survey_model(task["point"]) if task.get("survey_probe") else model(task["point"], i)
    return dict(task, current_probe=True, hardware_probe=spec,
                installed=installation(task["installed"], task["point"], spec))


# Common evaluator for qualification, ablation and subsequent external replay.
CASE_B = dict(wingtip_fraction=1., leading_edge_fraction=.8, main_exposed_fraction=.8,
              aux_exposed_fraction=.8, total_N=SPEC["matched_total_N"], sizing="envelope",
              official="current", reference_alpha_deg=8., current="verified_48x5")


R2_INSTALLATION = dict(CASE_B, total_N=None, total_from="lift_total_N",
                       sizing="envelope_motor_volume", min_diameter_ratio=.80,
                       ica_command=domain.R2_ICA, revision=domain.R2)


R3_INSTALLATION = dict(R2_INSTALLATION,revision=domain.R3,
                       main_sizing="max_power_and_torque",main_power_floor_kg=40.)


def installation_rule(revision):
    return {None:CASE_B,domain.R2:R2_INSTALLATION,domain.R3:R3_INSTALLATION}[revision]


def enable_motor_screen(p):
    """Enforce the existing reference motor limit before any online evaluation."""
    require(p.case == "B", "Wrong case for auxiliary motor sizing")
    native = p.problem.precheck

    def screen(candidate):
        checks = native(candidate)
        x = p.space.canonical(candidate)
        if x.discrete["prop_layout"] == domain.DUAL:
            total = x.continuous.get("lift_total_N", CASE_B["total_N"])
            power = power_estimate(total/x.discrete["lift_count"], x.continuous["lift_diameter"])
            ratio = _motor_factor(power, power/(x.continuous["lift_rpm"]*math.pi/30))
            # Fixed-branch SLSQP requires the same vector on both sides of the limit.
            if p.revision in (domain.R2, domain.R3) or ratio > 1.:
                return dict(checks, auxiliary_motor_size=ratio-1.)
        return checks
    p.problem.precheck = screen


def case_b_task(task):
    require(task["mode"] == "arch_B" and not any(k.endswith("_probe") for k in task),
            "Unexpected diagnostic treatment in Case B")
    x = task["point"]
    if x["discrete"]["prop_layout"] != domain.DUAL:
        return task
    spec = envelope_model(x)
    rule = installation_rule(task.get("study_revision",domain.R2)) if "lift_total_N" in x["continuous"] else CASE_B
    return dict(task, case_b_installation=rule, hardware_probe=spec,
                installed=installation(task["installed"], x, spec))


def check_task(task, nominal):
    if "case_b_installation" in task:
        original = {k:v for k,v in task.items() if k not in ("hardware_probe", "case_b_installation")}
        expected = case_b_task(dict(original, installed=nominal))
        require(task == expected, "Changed Case B installation")
        return expected["installed"]
    if "hardware_probe" not in task:
        return nominal
    expected = task_for(dict(task, installed=nominal), int(task["task"]))
    require(expected == task and "cost_probe" not in task and "nacelle_probe" not in task,
            "Unplanned hardware or overlapping interventions")
    return expected["installed"]


def resize(nacelle, diameter):
    """Change transverse dimensions before native loft integration. Preserve length."""
    sections = list(nacelle.segments)
    old = math.sqrt(max(float(s.width)*float(s.height) for s in sections))
    require(0 < old < 1 and 0 < diameter < 1, "Invalid nacelle section")
    for s in sections:
        s.width *= diameter/old
        s.height *= diameter/old
    nacelle.diameter = diameter


def controls(plan, p, data):
    require(plan["stage"] == "hardware" and plan["case"] == "B"
            and hashlib.sha256(data).hexdigest() == LEDGER, "Incorrect P0.5 archive")
    rows = list(map(json.loads, gzip.decompress(data).splitlines()))
    require([r["evaluation"] for r in rows] == list(range(1, 13)), "Missing P0.5 calls")
    selected = {}
    for j, (i, mode) in enumerate(CELLS):
        r = rows[i-1]
        x = plan["rosters"]["0"]["points"][j]
        t = p.request(dict(candidate=x), plan["code"], 0, "shared", i)
        m = r["worker_result"]["metrics"]
        require(x == r["candidate"] and r["candidate_id"] == t["candidate_id"]
                and r["call_id"] == t["key"] and t["precheck"] == r["precheck"]
                and r["feedback"]["completion"] is True and m["shadow_current"]["status"] == "ok"
                and m["mission_profile"] == plan["config"]["mission"]
                and recheck.same_masses(r["hardware"]["mass"], t["installed"]), "Wrong P0.5 anchor")
        ledger = domain.expected(p.base, t)[t["design"]][t["mode"]]
        require(all(abs(r["mass"][k]-v) < 1.e-6 for k, v in ledger.items()), "Wrong P0.5 mass")
        selected[i] = r
    current.summarize(list(selected.values()))
    return selected


def cell(row, point, anchor, mode):
    """Keep the three-grid Current assessment separate from official feedback."""
    x = row["candidate"]
    m, f = row["worker_result"]["metrics"], row["feedback"]
    n = x["discrete"]["lift_count"]
    old = mode == "original"
    done = f["completion"] is True
    hw = row["hardware"]
    if old:
        spec = dict(total_N=n*SPEC["reference_N"], each_N=SPEC["reference_N"],
                    motor_each_kg=SPEC["motor_kg"], folded_m2=domain.stopped_area(x),
                    nacelle_m=None, predicted_W=SPEC["reference_W"], screen_W=SPEC["motor_W"],
                    screen_Nm=SPEC["motor_Nm"])
    else:
        if "atlas_probe" in row:
            spec = atlas_model(x, row["atlas_probe"]["variant"])
        else:
            spec = survey_model(x) if row.get("survey_probe") else model(x, row["evaluation"])
        require(spec == row["hardware_probe"] and spec["mode"] == mode and spec["anchor"] == anchor,
                "Changed hardware treatment")
    require(math.isclose(hw["mass"]["lift"]["motor_kg"], n*spec["motor_each_kg"])
            and math.isclose(row["mass"]["propulsion_delta_kg"], hw["mass"]["delta_kg"]),
            "Installed mass mismatch")
    peaks_W, peaks_Nm = [], []
    for phase in hw["phases"]:
        active = phase["segment"] in ("DER", "ICA")
        require(math.isclose(phase["residual_CdA_m2"], 0. if active else spec["folded_m2"],
                             rel_tol=0., abs_tol=1.e-10), "Folded drag mismatch")
        if active and not old:
            for v in phase["drives"]:
                require(0 < v["peak_W"] < math.inf and 0 < v["peak_Nm"] < math.inf, "Invalid load")
                peaks_W.append(v["peak_W"])
                peaks_Nm.append(v["peak_Nm"])
    data = dict(point, anchor=anchor, mode=mode, source="P0.5" if old else "P0.6",
                total_N=spec["total_N"], each_N=spec["each_N"], motor_each_kg=spec["motor_each_kg"],
                installed_aux_kg=sum(hw["mass"]["lift"].values()), mission_kg=row["mass"]["mission_kg"],
                folded_m2=spec["folded_m2"], predicted_W=spec["predicted_W"],
                screen_W=spec["screen_W"], screen_Nm=spec["screen_Nm"], design_W=None,
                diameter_nacelle_m=None, wetted_each_m2=None, max_load_fraction=None,
                peak_mission_W=max(peaks_W, default=None), peak_mission_Nm=max(peaks_Nm, default=None),
                delta_cl_needed=None, current_min_delta_cl=None, current_screen=None,
                screen_kg_per_kWh=None)
    if not done:
        require(data["stored_Wh"] is None, "Unexpected objective for incomplete mission")
        return data
    def auxiliary(records):
        selected = {v["tag"]: v for v in records if v["tag"].startswith("lift_prop_")}
        require(len(selected) == n, "Auxiliary components missing")
        return selected
    motors = auxiliary(m["propulsion_research"]["components"])
    shapes = auxiliary(m["component_scaling"]["components"])
    require(motors.keys() == shapes.keys(), "Hardware identity mismatch")
    fraction = row.get("atlas_probe", {}).get("aux_exposed_fraction", 1.)
    require(fraction in (.8, 1.), "Unexpected auxiliary exposure")
    shapes_list = list(shapes.values())
    d = shapes_list[0]["applied_diameter_m"]
    wet = shapes_list[0]["effective_wetted_m2"]
    require(d > 0 and wet > 0 and all(math.isclose(v["applied_diameter_m"], d)
            and math.isclose(v["effective_wetted_m2"], wet) and v["exposed_fraction"] == fraction
            for v in shapes_list), "Inconsistent geometry")
    if spec["nacelle_m"] is not None:
        require(math.isclose(d, spec["nacelle_m"]), "Nacelle diameter changed")
    if not old:
        require(len(peaks_W) == 2*n, "Missing powered segments")
        for phase in hw["phases"]:
            obs = phase["aero"]
            require(math.isclose(obs["aux_wetted_m2"], n*wet) and
                    math.isclose(obs["wing_ref_m2"], point["area"]) and
                    obs["max_frontal_rel_error"] is not None and obs["max_frontal_rel_error"] < 1.e-6,
                    "Aerodynamic installation mismatch")
    for v in motors.values():
        require(math.isclose(v["rotor_design_thrust_N"], spec["each_N"])
                and 0 < v["rotor_design_power_W"] < math.inf, "Wrong BEM design")
        peaks_W.append(v["rotor_design_power_W"])
        peaks_Nm.append(v["rotor_design_power_W"]/(x["continuous"]["lift_rpm"]*math.pi/30))
    data.update(design_W=max(v["rotor_design_power_W"] for v in motors.values()),
                diameter_nacelle_m=d, wetted_each_m2=wet)
    if old:
        require(math.isclose(data["design_W"], SPEC["reference_W"]), "Wrong power anchor")
    if point["status"] != "ok" or point["current_min_margin_mps"] is None:
        return data
    shadow = m["shadow_current"]
    low = auxiliary(shadow["control"]["electrical"]["components"])
    require(low.keys() == shapes.keys(), "Incorrect selected drives")
    peaks_W.extend(v["shaft_W"] for v in low.values())
    peaks_Nm.extend(v["torque_Nm"] for v in low.values())
    if not old:
        data["max_load_fraction"] = max(max(peaks_W)/spec["screen_W"], max(peaks_Nm)/spec["screen_Nm"])
    lift = m["simplified_powered_lift"]
    data["delta_cl_needed"] = lift["dry_clmax"]*((lift["dry_stall_speed_mps"]/31.4)**2-1)
    data["current_min_delta_cl"] = min(g["current"]["delta_cl"] for g in shadow["grids"])
    passes = (point["current"] == "pass" and point["other_violations"] == ""
              and not f.get("stall_quarantine"))
    data["current_screen"] = bool(passes)
    if passes and not old and data["max_load_fraction"] <= 1:
        data["screen_kg_per_kWh"] = point["kg_per_kWh"]
    return data


def difference(a, b):
    return None if a is None or b is None else a-b


def summarize(controls, rows):
    require(set(controls) == set(ANCHORS) and [r["evaluation"] for r in rows] == list(range(1, 13)),
            "Missing or reordered hardware calls")
    report, files = current.summarize(rows)
    base, _ = current.summarize([controls[i] for i in ANCHORS])
    cells = [cell(controls[i], point, i, "original") for i, point in zip(ANCHORS, base["points"])]
    for r, point, (i, mode) in zip(rows, report["points"], CELLS):
        require(r["candidate"] == controls[i]["candidate"] and
                r["candidate_id"] == controls[i]["candidate_id"], "Mismatched P0.5 geometry")
        cells.append(cell(r, point, i, mode))
    by = {(v["anchor"], v["mode"]): v for v in cells}
    pairs, effects = [], []
    for i in ANCHORS:
        a, b, c, d = [by[i, k] for k in ("original", "matched", "retrofit", "joint")]
        for metric in ("stored_Wh", "terminal_Wh", "final_soc", "current_min_margin_mps", "mission_kg"):
            original, matched, retrofit, joint = [v[metric] for v in (a, b, c, d)]
            effects.append(dict(anchor=i, metric=metric, thrust_only=difference(matched, original),
                                package_only=difference(retrofit, original), both=difference(joint, original),
                                interaction=difference(difference(joint, matched), difference(retrofit, original))))
    for i in (1, 7):
        for mode in ("original", *MODES):
            left, right = by[i, mode], by[i+3, mode]
            pairs.append(dict(area=left["area"], mode=mode, four_N=left["total_N"], eight_N=right["total_N"],
                              **{k: difference(right[k], left[k]) for k in (
                                  "stored_Wh", "terminal_Wh", "mission_kg", "installed_aux_kg",
                                  "current_min_margin_mps", "final_soc", "screen_kg_per_kWh")}))
    aero = [dict(i=r["evaluation"], segment=s["segment"], **s["aero"])
            for r in rows for s in r["hardware"]["phases"]]
    report.update(reused_calls=4, source=SOURCE, completed=sum(r["feedback"]["completion"] is True for r in rows),
                  load_exceeded=[v["i"] for v in cells if v["max_load_fraction"] is not None
                                 and v["max_load_fraction"] > 1.],
                  screened=[v["i"] for v in cells if v["screen_kg_per_kWh"] is not None],
                  equal_thrust_pairs=[v for v in pairs if v["four_N"] == v["eight_N"]])
    files.update({"cells.csv": cells, "pairs.csv": pairs, "effects.csv": effects, "aero.csv": aero})
    return report, files
