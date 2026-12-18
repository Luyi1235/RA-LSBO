"""P0.14. Paired angle transfer at controlled shaft speeds, outside optimizer feedback."""
import json
import math
import traceback

import numpy as np

from ra_lsbo.budget import digest
from . import allocation, domain, exposure, recheck, refinement as q

require = q.require
DUAL = domain.DUAL
ADDED = (40, 22, 34, 54)
BLOCKS = q.BLOCKS + ADDED
COUNT = q.COUNT + 3*len(ADDED)
ANGLES = (8., 10., 12.)
GRIDS = tuple((n, 5) for n in allocation.GRIDS) + q.EXTRA
SPEC = dict(angles_deg=ANGLES, grids=GRIDS, added=ADDED, limit_mps=31.4, diagnostic_only=True,
            reference="eight_degree_rpm_split_downscale_only_to_respect_own_terminal_cap",
            transfer="replace_8deg_delta_per_grid_at_10_and_12_no_direct_thrust_credit",
            trim_validated=False, validated_CLmax=False, shares_optimizer_feedback=False)


def build(plan, p, home):
    require(plan["stage"] == "liftmap" and p.case == "B", "Case B lift map only")
    prev = dict(plan, stage="refinement")
    q.build(prev, p, home)
    plan.update(prev, stage="liftmap", liftmap=SPEC, total_budget=COUNT, expected_calls=COUNT, checkpoints=[COUNT])
    points = json.loads(exposure.read(home, "plan.json"))["rosters"]["0"]["points"]
    for k in ADDED:
        for j, f in enumerate(domain.LAYOUTS):
            q.add(plan, p, points[3*(k-1)+j], k, f, "ref")
    for slot in plan["slots"]:
        slot.update(liftmap=True)
    require(len(plan["slots"]) == COUNT and not plan["arms"], "Unexpected lift roster")


def controls(plan, p, home):
    check_plan(plan)
    return q.controls(plan, p, home)


def check_plan(plan):
    expected = [(k, f, "ref") for k in q.BLOCKS for f in domain.LAYOUTS]
    expected += [(k, DUAL, "envelope") for k in q.ANCHORS for _ in q.VARIATIONS]
    expected += [(k, f, "ref") for k in ADDED for f in domain.LAYOUTS]
    require(plan["stage"] == "liftmap" and plan["direction"] == "diagnostic" and
            digest(plan["liftmap"]) == digest(SPEC) and plan["expected_calls"] == COUNT and
            all(s["liftmap"] and s["refinement"] for s in plan["slots"]) and
            [(s["block"], s["layout"], s["variant"]) for s in plan["slots"]] == expected,
            "Changed P0.14 protocol")


def references(raw, mode):
    result = {str(g["grid"])+"x5": g[mode] for g in raw["grids"]}
    result.update({g["grid"]: g[mode] for g in raw["refined"]})
    require(set(result) == {f"{n}x{c}" for n, c in GRIDS}, "Missing 8 degree grids")
    return result


def project(c, props):
    """Body-axis BEM forces to positive-up inertial force in the level diagnostic."""
    rotation = np.asarray(c.frames.body.transform_to_inertial, dtype=float)[0]
    require(rotation.shape == (3, 3) and np.allclose(rotation.T@rotation, np.eye(3)), "Invalid rotation")
    out = []
    for p in props:
        thrust = np.asarray(c.energy.converters[p.rotor.tag].thrust, dtype=float)
        if thrust.shape != (1, 3) or not np.isfinite(thrust).all():
            return None
        force = rotation@thrust[0]
        out.append(dict(tag=p.tag, forward_N=float(force[0]), up_N=float(-force[2])))
    return out


def controlled(pair, main, aux, cap):
    """Keep both 8-degree RPM fractions unless an electrical bound requires reducing both."""
    from problems.x57.simplified_powered_lift import choose_operating_point
    point, _ = choose_operating_point(lambda scale: pair(main*scale, aux*scale), cap)
    return point


def collect(native, candidate, evaluator, diag, settings, official, dual):
    raw = diag["shadow_current" if dual else "survey_common"]
    if raw["status"] != "ok":
        return dict(status="no_reference", samples=[])
    samples = []
    for mode in (("common", "current") if dual else ("common",)):
        baseline = references(raw, mode)
        ref = baseline["48x5"]
        cap = ref["terminal_W"]
        # Use the logged controller speeds before the compact grid format's ratio conversion.
        control = raw["control"] if mode == "current" else ref
        for alpha in ANGLES:
            local = dict(settings, reference_alpha_deg=alpha)
            pair, props, _ = allocation.operating_model(candidate, evaluator, diag, local, cap, der_weights=False)
            point = controlled(pair, control["main_fraction"], control["aux_fraction"], cap)
            record = dict(mode=mode, alpha_deg=alpha, cap_W=cap, available=point is not None)
            samples.append(record)
            if point is None:
                continue
            scale = point["rpm_ratio"]
            record.update(scale=scale, main_fraction=scale*control["main_fraction"],
                          aux_fraction=scale*control["aux_fraction"], electrical=point["electrical"],
                          forces=project(point["conditions"], props), grids={})
            if alpha == 8.:
                require(scale == 1. and math.isclose(point["electrical"]["terminal_power_W"], cap),
                        "Cannot reproduce reference power")
                record["grids"] = baseline
                continue
            point["rpm_ratio"] = record["main_fraction"]
            run, fixed = allocation.grid_runner(native, candidate, evaluator, diag, local, official, point)
            for n, chord in GRIDS:
                report = run(fixed, n, chord)
                factors = (1., record["aux_fraction"]/record["main_fraction"])
                record["grids"][f"{n}x{chord}"] = allocation.compact(report, factors)
    return dict(status="ok", samples=samples)


def install(task, audit, *, blocks=BLOCKS):
    from problems.x57 import simplified_powered_lift as lift
    slot = task["atlas_probe"]
    require(slot["liftmap"] and slot["variant"] in ("ref", "envelope"), "Unexpected lift task")
    native = lift.calculate
    q.install(task, audit, blocks=blocks)
    original = lift.calculate

    def calculate(candidate, evaluator, diag, settings, report):
        original(candidate, evaluator, diag, settings, report)
        before = candidate.summary.stall_speed, candidate.summary.cl_max_3d
        try:
            diag["angle_transfer"] = collect(native, candidate, evaluator, diag, settings, report,
                                             slot["layout"] == DUAL)
        except Exception as error:
            traceback.print_exc()
            diag["angle_transfer"] = dict(status="error", reason=str(error), samples=[])
        require(before == (candidate.summary.stall_speed, candidate.summary.cl_max_3d), "Official lift changed")
    lift.calculate = calculate


def close(x, y):
    return math.isclose(x, y, rel_tol=1.e-8, abs_tol=1.e-9)


def inspect_sample(r, item, refs):
    from .drive_audit import keyed, motor_ratio
    m = r["worker_result"]["metrics"]
    s = m["simplified_powered_lift"]
    dual = r["atlas_probe"]["layout"] == DUAL
    ref = refs["48x5"]
    cap = ref["terminal_W"]
    require(close(item["cap_W"], cap) and 0 < cap <= m["maximum_terminal_power_W"], "Changed cap")
    if not item["available"]:
        require(item["alpha_deg"] != 8., "Missing baseline")
        return None
    e = item["electrical"]
    scale = item["scale"]
    require(0 < scale <= 1 and e["within_reference_envelope"] is True and
            0 < e["terminal_power_W"] <= cap and e["soc"] == m["minimum_recorded_soc"] and
            0 < e["required_max_throttle"] <= 1 and
            all(close(item[k], ref[k]*scale) for k in ("main_fraction", "aux_fraction")),
            "Invalid power or RPM split")
    if item["alpha_deg"] == 8.:
        require(scale == 1. and item["grids"] == refs and close(e["terminal_power_W"], cap),
                "Modified nominal point")
    design = keyed(m["component_scaling"]["components"])
    drives = e["components"]
    require(all(0 < v["shaft_W"] < math.inf and 0 < v["torque_Nm"] < math.inf for v in drives)
            and close(sum(v["shaft_W"] for v in drives), e["shaft_power_W"]), "Invalid drive data")
    main_ratio = motor_ratio(e, design, False)
    aux_ratio = motor_ratio(e, design, True) if dual else None
    aux = [v for v in drives if v["tag"].startswith("lift_prop_")]
    power = sum(v["esc_input_W"] for v in aux)
    load = None
    if dual:
        h = r["hardware_probe"]
        load = max(max(v["shaft_W"]/h["screen_W"], v["torque_Nm"]/h["screen_Nm"]) for v in aux)
    forces = item["forces"]
    up = forward = projection = None
    if forces is not None:
        require(keyed(forces).keys() == design.keys() and all(
            math.isfinite(v["forward_N"]+v["up_N"]) for v in forces), "Invalid force ledger")
        up = sum(v["up_N"] for v in forces)
        forward = sum(v["forward_N"] for v in forces)
        projection = up/(.5*1.225*SPEC["limit_mps"]**2*s["wing_area_m2"])
    values = item["grids"]
    require(values.keys() == refs.keys(), "Grid set mismatch")
    for v in values.values():
        require(v["available"] and close(v["cl_on"]-v["cl_off"], v["delta_cl"]) and
                close(v["stall_mps"], s["dry_stall_speed_mps"]*math.sqrt(
                    s["dry_clmax"]/(s["dry_clmax"]+v["delta_cl"]))) and
                close(v["terminal_W"], e["terminal_power_W"]) and close(v["aux_W"], power)
                and all(close(v[k], item[k]) for k in ("main_fraction", "aux_fraction")),
                "Grid power, lift or RPM mismatch")
    verdict = allocation.decision([dict(grid=g, point=v) for g, v in values.items()], "point", list(refs))
    return dict(terminal_W=e["terminal_power_W"], aux_W=power, scale=scale, main_I_ratio=main_ratio,
                aux_I_ratio=aux_ratio, aux_load=load, forward_N=forward, up_N=up, projection_cl=projection,
                grid_verdict=verdict, margin_mps=31.4-max(v["stall_mps"] for v in values.values()),
                drive_screen=max(main_ratio, aux_ratio or 0., load or 0.) <= 1.)


def analyze(r, cell):
    """Compare matched grids, without fitting any gain to feasibility or energy."""
    m = r["worker_result"]["metrics"]
    transfer = m["angle_transfer"]
    require(transfer["status"] == "ok", "Angle probe failed: "+str(transfer.get("reason")))
    dual = cell["layout"] == DUAL
    raw = m["shadow_current" if dual else "survey_common"]
    modes = ("common", "current") if dual else ("common",)
    samples = transfer["samples"]
    require([(v["mode"], v["alpha_deg"]) for v in samples] == [(x, a) for x in modes for a in ANGLES],
            "Incomplete angle matrix")
    detail, summary = [], []
    for mode in modes:
        refs = references(raw, mode)
        subset = [v for v in samples if v["mode"] == mode]
        readings = [inspect_sample(r, v, refs) for v in subset]
        identity = dict(i=cell["i"], block=cell["block"], layout=cell["layout"], variant=cell["variant"],
                        control=mode, primary=mode == cell["mode"])
        valid = all(v is not None and v["grid_verdict"] != "quarantined" for v in readings)
        other_ok = cell["other_violations"] == "" and not cell["quarantined"] and (
            not dual or (cell["max_aux_load_fraction"] is not None and cell["max_aux_load_fraction"] <= 1))
        valid = bool(valid and other_ok and all(v["drive_screen"] for v in readings))
        complete = all(v is not None for v in readings)
        gains, errors = [], []
        for g, ref in refs.items():
            if complete:
                a, b, c = [v["grids"][g]["delta_cl"] for v in subset]
                gains.append(c-a)
                errors.append(abs(b-(a+c)/2))
            for v, read in zip(subset, readings):
                if read is None:
                    continue
                value = v["grids"][g]
                detail.append(dict(**identity, alpha_deg=v["alpha_deg"], grid=g, cap_W=v["cap_W"],
                                   delta_cl=value["delta_cl"], delta_from_8=value["delta_cl"]-ref["delta_cl"],
                                   stall_proxy_mps=value["stall_mps"], **read))
        item = dict(**identity, complete=complete, comparable=valid, min_change_12=None, max_change_12=None,
                    midpoint_max_error=None, same_rpm=None, margin_8=None, margin_10=None, margin_12=None,
                    pass_8=None, pass_10=None, pass_12=None, robust_new=None, lost=None)
        if complete:
            item.update(min_change_12=min(gains), max_change_12=max(gains), midpoint_max_error=max(errors),
                        same_rpm=all(v["scale"] == 1. for v in readings))
            if valid:
                for a, read in zip(ANGLES, readings):
                    item[f"margin_{int(a)}"] = read["margin_mps"]
                    item[f"pass_{int(a)}"] = read["grid_verdict"] == "pass"
                item.update(robust_new=not item["pass_8"] and item["pass_10"] and item["pass_12"],
                            lost=item["pass_8"] and not (item["pass_10"] and item["pass_12"]))
        summary.append(item)
    return detail, summary


def summarize(plan, p, base, rows):
    check_plan(plan)
    report, files = q.summarize(plan, p, base, rows, blocks=BLOCKS, source="P0.14")
    details, results, missing = [], [], []
    for r, cell in zip(rows, files["matrix.csv"]):
        if cell["status"] != "ok":
            missing.append(cell["i"])
            continue
        if r["worker_result"]["metrics"].get("angle_transfer", {}).get("status") != "ok":
            report["errors"].append(cell["i"])
            continue
        detail, summary = analyze(r, cell)
        details.extend(detail)
        results.extend(summary)
    families = {}
    for f in domain.LAYOUTS:
        selected = [v for v in results if v["primary"] and v["variant"] == "ref" and v["layout"] == f
                    and v["comparable"] and v["i"] not in report["replay_drift"]]
        families[f] = dict(comparable=len(selected), planned=len(BLOCKS),
                           **{k: [v["block"] for v in selected if v[k]]
                              for k in ("pass_8", "pass_10", "pass_12", "robust_new", "lost")})
    # Compare on the same verified blocks. Missing/overloaded controls cannot become losses.
    valid = {(v["block"], v["layout"]): v for v in results if v["primary"] and v["variant"] == "ref"
             and v["comparable"] and v["i"] not in report["replay_drift"]}
    nominal = {(v["block"], v["layout"]): v for v in files["matrix.csv"] if v["variant"] == "ref"}
    comparisons = []
    for block in BLOCKS:
        for alpha in ANGLES:
            item = dict(block=block, alpha_deg=alpha, payload_kg=nominal[block, DUAL]["payload_kg"])
            for f in domain.LAYOUTS:
                value = valid.get((block, f))
                passed = value[f"pass_{int(alpha)}"] if value else None
                item[f+"_pass"] = passed
                item[f+"_kg_per_kWh"] = nominal[block, f]["kg_per_kWh"] if passed else None
            item["comparable_triple"] = all((block, f) in valid for f in domain.LAYOUTS)
            winners = [f for f in domain.LAYOUTS if item[f+"_pass"]] if item["comparable_triple"] else []
            item["best"] = max(winners, key=lambda f: item[f+"_kg_per_kWh"], default=None)
            comparisons.append(item)
    files["paired_angles.csv"] = comparisons
    report.update(transfer=SPEC, nominal=families, unavailable=missing,
                  missing_projection=sorted({v["i"] for v in details if v["projection_cl"] is None}),
                  incomplete_sweeps=sorted({v["i"] for v in results if not v["complete"]}))
    files.update({"angles.csv": details, "transfer.csv": results})
    return report, files


def launch(campaign, verified):
    def batch(first, last):
        campaign.jobs([(f"liftmap/{i}", campaign.init_point, (0, i)) for i in range(first, last+1)])
        return [verified(campaign.out, campaign.p, campaign.plan, 0, "shared", i) for i in range(first, last+1)]
    rows = batch(1, 3)
    cells, _, _ = q.atlas.observe(campaign.plan, campaign.p, rows)
    for r, cell in zip(rows, cells):
        q.installation(r)
        require(cell["status"] == "ok", "Inspect first three workers before continuing")
        _, checks = analyze(r, cell)
        require(all(v["complete"] for v in checks), "Incomplete first angle sweep")
    print("VERIFIED_P014_PILOT", 3, flush=True)
    rows.extend(batch(4, COUNT))
    report, files = summarize(campaign.plan, campaign.p, campaign.source_rows, rows)
    campaign.save(COUNT, report, rows, {**files, **recheck.diagnostics(rows)})
    print("P0.14", report, flush=True)
    require(not report["errors"], "Check archived lift diagnostics")
